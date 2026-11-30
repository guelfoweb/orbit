from contextlib import redirect_stderr
from dataclasses import replace
from io import StringIO
import math
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from orbit.native_llama.client import NativeClientConfig, NativeLlamaClient
from orbit.native_llama.lab_activations import DIGEST_ENV, PAPER_PLANE_PROMPT, SYNTHETIC_CONTACT_PROMPT, TOY_DIALOGUE, request_digest, sampling_enabled, sampling_scope, validated_sample
from orbit.native_server.app import _sample_lab_request
from orbit.native_server.protocol import parse_chat_request
from orbit.runtime.messages import with_chat_system_prompt
from orbit.native_llama.directional_steering import (
    MODEL_ID,
    NativeDirectionalSteering,
    SteeringDirection,
    _read_prompts,
    build_bank,
    checked_scale,
    verify_model,
)
from orbit.native_server.app import build_parser, run_server


class DirectionalSteeringTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup((directory := TemporaryDirectory()).cleanup)
        self.path = Path(directory.name) / "test.direction"
        self.bank = build_bank("attn_out", 2, 2, [3.0, 4.0, 0.0, -8.0])

    def read(self, data):
        self.path.write_bytes(data)
        return SteeringDirection.read(self.path)

    def test_build_bank_preserves_direction_and_normalizes_each_layer(self):
        result = self.read(self.bank)
        self.assertEqual((result.component, result.layers, result.width), ("attn_out", 2, 2))
        a, b, c, d = struct.unpack("<4f", result.payload)
        self.assertAlmostEqual(a, 0.6)
        self.assertAlmostEqual(b, 0.8)
        self.assertEqual((c, d), (0, -1))
        self.assertNotEqual(result.sha256, self.read(self.bank[:-4] + struct.pack("<f", 1)).sha256)

    def test_rejects_invalid_format_model_shape_payload_and_norm(self):
        corrupted_model = self.bank[:8] + bytes(32) + self.bank[40:]
        corrupted_shape = self.bank[:41] + struct.pack("<I", 0) + self.bank[45:]
        for data in [
            b"", b"X" + self.bank[1:], corrupted_model, corrupted_shape,
            self.bank[:-1], self.bank + b"\0", self.bank[:-4] + struct.pack("<f", 0),
            self.bank[:-4] + struct.pack("<f", math.nan),
        ]:
            with self.subTest(data=data[:49]), self.assertRaises(ValueError):
                self.read(data)

    def test_rejects_degenerate_training_pairs(self):
        with self.assertRaises(ValueError):
            build_bank("ffn_out", 1, 2, [0.0, 0.0])

    def test_prompt_files_are_bounded_before_decoding(self):
        self.path.write_bytes(b"prompt\n" * 257)
        with self.assertRaisesRegex(ValueError, "256"):
            _read_prompts(self.path)
        self.path.write_bytes(b"\xff" * (1024 * 1024 + 1))
        with self.assertRaisesRegex(ValueError, "1 MiB"):
            _read_prompts(self.path)
        self.path.write_bytes("  Spiega la gravità.  \n\n".encode())
        self.assertEqual(_read_prompts(self.path), ["Spiega la gravità."])

    def test_scale_is_validated_before_enablement(self):
        self.assertEqual(checked_scale(-0.5), -0.5)
        self.assertEqual(checked_scale(-0.0), 0.0)
        for value in (math.nan, math.inf, -2.5, 2.5):
            with self.assertRaises(ValueError):
                checked_scale(value)

    def test_model_verification_uses_artifact_content(self):
        self.path.write_bytes(b"same name is insufficient")
        with self.assertRaisesRegex(ValueError, "exact Inkling"):
            verify_model(self.path)

    def test_admission_excludes_other_model_gpu_and_unbacked_scale(self):
        bank = self.read(self.bank)
        config = NativeClientConfig(directional_steering=bank, directional_steering_scale=-0.5)
        for model, device, profile in [
            ("other", "cpu", "mainline-b12611"),
            (MODEL_ID, "intel-gpu", "mainline-b12611"),
            (MODEL_ID, "cpu", "legacy"),
        ]:
            paths = SimpleNamespace(model_id=model, accelerator=device, abi_profile=profile)
            with self.assertRaisesRegex(ValueError, "registered CPU"):
                NativeLlamaClient(paths, config)
        with self.assertRaisesRegex(ValueError, "invalid directional steering configuration"):
            NativeLlamaClient(SimpleNamespace(), NativeClientConfig(directional_steering_scale=1))

    def test_server_parses_explicit_configuration(self):
        args = build_parser().parse_args(["--dir-steering-file", str(self.path), "--dir-steering-scale", "-0.5"])
        self.assertEqual(args.dir_steering_file, self.path)
        self.assertEqual(args.dir_steering_scale, -0.5)

    def test_server_reports_incompatible_direction_as_controlled_startup_error(self):
        self.path.write_bytes(self.bank)
        output = StringIO()
        with patch("orbit.native_server.app.resolve_bootstrap_paths", side_effect=ValueError("incompatible direction")), redirect_stderr(output):
            result = run_server(["--model-id", MODEL_ID, "--dir-steering-file", str(self.path)])
        self.assertEqual(result, 1)
        self.assertIn("incompatible direction", output.getvalue())

    def test_native_decode_checks_every_row_and_discards_invalid_state(self):
        client = NativeLlamaClient.__new__(NativeLlamaClient)
        client.lib = SimpleNamespace(lib=SimpleNamespace(llama_decode=Mock(return_value=0)))
        client._session = SimpleNamespace(ctx_tgt=1, continuation_ready=True)
        directions = Mock()
        client._directional_steering = directions
        self.assertEqual(client._decode_target("batch", 10), 0)
        directions.begin.assert_called_once()
        directions.arm_sample.assert_not_called()
        directions.check.assert_called_once_with(10)
        self.assertEqual(client._decode_target("batch", 1, measure_activations=True), 0)
        directions.arm_sample.assert_called_once_with()
        directions.check.side_effect = RuntimeError("shape mismatch")
        with patch.object(client, "_invalidate_aligned_prefix") as invalidate, patch.object(
            client, "_clear_target_memory"
        ) as clear, self.assertRaisesRegex(RuntimeError, "shape mismatch"):
            client._decode_target("batch", 1)
        invalidate.assert_called_once_with("directional_steering_failed")
        clear.assert_called_once()
        self.assertFalse(client._session.continuation_ready)

    def test_lab_sampling_is_scoped_to_the_exact_guided_request(self):
        messages = with_chat_system_prompt([{"role": "user", "content": TOY_DIALOGUE[0][1]}])
        request = parse_chat_request({"messages": messages, "stream": True, "thinking": False,
                                      "reasoning_effort": "none", "temperature": 0, "max_tokens": 480})
        with patch.dict(os.environ, {DIGEST_ENV: request_digest(messages)}):
            self.assertTrue(_sample_lab_request(request))
            self.assertFalse(_sample_lab_request(replace(request, stream=False)))
            self.assertFalse(_sample_lab_request(replace(request, tools=[{"name": "read"}])))
            self.assertFalse(_sample_lab_request(replace(request, messages=with_chat_system_prompt(
                [{"role": "user", "content": TOY_DIALOGUE[1][1]}]))))
        for changed in ([messages[0], {"role": "user", "content": "Count the windows."}],
                        [messages[0], {"role": "user", "content": PAPER_PLANE_PROMPT + " Add a second sentence."}],
                        [messages[0], {"role": "user", "content": SYNTHETIC_CONTACT_PROMPT + " Add a second sentence."}],
                        [{"role": "system", "content": "Write a poem."}, messages[1]]):
            with patch.dict(os.environ, {DIGEST_ENV: request_digest(changed)}):
                self.assertFalse(_sample_lab_request(replace(request, messages=changed)))
        for prompt in (PAPER_PLANE_PROMPT, SYNTHETIC_CONTACT_PROMPT):
            with self.subTest(prompt=prompt):
                guided = with_chat_system_prompt([{"role": "user", "content": prompt}])
                with patch.dict(os.environ, {DIGEST_ENV: request_digest(guided)}):
                    self.assertTrue(_sample_lab_request(replace(request, messages=guided)))
        with self.assertRaises(RuntimeError), sampling_scope(True):
            self.assertTrue(sampling_enabled.get())
            raise RuntimeError("sampling request ended")
        self.assertFalse(sampling_enabled.get())

    def test_sample_rejects_nonfinite_invalid_and_duplicate_hidden_values(self):
        row = [1.25, 0.0, 3.5, 3.2]
        for index in range(8):
            row.extend((index, -1.0, 2.0))
        sample = [row.copy() for _ in range(48)]
        self.assertIs(validated_sample(sample), sample)
        self.assertIsNone(validated_sample(sample[:-1]))
        for slot, value in ((1, math.nan), (0, 10**400), (2, -1), (4, 2304), (7, 0), (4, 0.5)):
            invalid = [row.copy(), *sample[1:]]
            invalid[0][slot] = value
            self.assertIsNone(validated_sample(invalid))

    def test_partial_optional_sample_abi_is_disabled(self):
        normal = ("create", "callback", "free", "begin", "check", "width", "capture")
        for supplied in ((), ("read_sample",), ("arm_sample",)):
            bridge = SimpleNamespace(**{f"orbit_direction_{name}": Mock() for name in (*normal, *supplied)})
            with self.subTest(supplied=supplied):
                steering = NativeDirectionalSteering(bridge, None, None, "ffn_out", 0)
                self.assertFalse(steering.arm_sample())
                self.assertIsNone(steering.sample())
                for name in supplied:
                    getattr(bridge, f"orbit_direction_{name}").assert_not_called()
