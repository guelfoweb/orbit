import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import gui.server as gui
from gui.model_launch import ModelLaunch, cgroup_memory_budget, cpu_model_memory_error, release_model_pages
from orbit.native_llama.directional_steering import build_bank
from orbit.native_server.app import build_parser


class ModelLaunchTests(unittest.TestCase):
    def setUp(self):
        limit = patch("gui.model_launch.available_threads", return_value=6)
        limit.start()
        self.addCleanup(limit.stop)
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.file = self.root / "paired prompts.direction"
        self.file.write_bytes(build_bank("ffn_out", 2, 2, [1, 2, 2, 1]))
        self.model = "inkling2-mini-ud-iq1-s"

    def parse(self, payload, *, model=None, device="cpu"):
        return ModelLaunch.parse(payload, workdir=self.root, model_id=model or self.model, accelerator=device)

    def test_cgroup_budget_includes_parent_throttling_and_hard_caps(self):
        membership = self.root / "cgroup"
        membership.write_text("0::/slice/app\n")
        mount = self.root / "mount"
        (mount / "slice/app").mkdir(parents=True)
        (mount / "slice/memory.high").write_text("12\n")
        (mount / "slice/app/memory.max").write_text("15\n")
        (mount / "slice/app/memory.high").write_text("max\n")
        self.assertEqual(cgroup_memory_budget(membership, mount), 12)
        (mount / "slice/app/memory.max").write_text("8\n")
        self.assertEqual(cgroup_memory_budget(membership, mount), 8)
        membership.write_text("0::/../elsewhere\n")
        self.assertIsNone(cgroup_memory_budget(membership, mount))

    def test_model_footprint_sums_split_files(self):
        first = self.root / "test-00001-of-00002.gguf"
        second = self.root / "test-00002-of-00002.gguf"
        first.write_bytes(b"one")
        second.write_bytes(b"two")
        self.assertIsNotNone(cpu_model_memory_error(first, 5))
        self.assertIsNone(cpu_model_memory_error(first, 6))

    @unittest.skipUnless(hasattr(os, "posix_fadvise"), "requires posix_fadvise")
    def test_release_model_pages_advises_every_split_shard(self):
        first = self.root / "model-00001-of-00003.gguf"
        third = self.root / "model-00003-of-00003.gguf"
        first.write_bytes(b"first")
        third.write_bytes(b"third")
        contents = []

        def advise(fd, offset, length, advice):
            self.assertEqual((offset, length, advice), (0, 0, os.POSIX_FADV_DONTNEED))
            contents.append(os.read(fd, 8))

        with patch("gui.model_launch.os.posix_fadvise", side_effect=advise):
            release_model_pages(first)
            release_model_pages(self.root / "model-00000-of-00000.gguf")
        self.assertEqual(contents, [b"first", b"third"])

    def test_flags_and_fingerprint_bind_the_actual_startup(self):
        launch = self.parse({
            "threads": 2, "threads_batch": 3, "repack": "off",
            "direction_file": self.file.name, "direction_scale": -0.5,
        })
        self.assertEqual(launch.flags(), [
            "--threads", "2", "--threads-batch", "3", "--repack", "off",
            "--dir-steering-file", str(self.file), "--dir-steering-scale", "-0.5",
        ])
        props = {
            "threads": 2, "threads_batch": 3, "native_threads": 2, "native_threads_batch": 3,
            "cpu_repack": False, "directional_steering": {
                "component": "ffn_out", "direction_sha256": launch.direction_sha256, "scale": -0.5,
            },
        }
        self.assertTrue(launch.matches(props))
        self.assertFalse(launch.matches({**props, "native_threads": 1}))
        self.assertFalse(launch.matches({**props, "cpu_repack": True}))
        self.assertFalse(launch.matches({**props, "directional_steering": None}))
        self.file.write_bytes(build_bank("ffn_out", 2, 2, [2, 1, 2, 1]))
        replaced = self.parse(launch.payload())
        self.assertNotEqual(launch, replaced)
        self.assertFalse(replaced.matches(props))

    def test_small_negative_scale_round_trips_through_the_server_parser(self):
        for scale in (-0.00001, -1e-40):
            with self.subTest(scale=scale):
                launch = self.parse({"direction_file": self.file.name, "direction_scale": scale})
                args = build_parser().parse_args(launch.flags())
                self.assertEqual(args.dir_steering_scale, launch.direction_scale)

    def test_rejects_unsupported_or_invalid_launch_settings(self):
        for payload, model, accelerator in [
            ([], self.model, "cpu"),
            ({"shell": "unsupported"}, self.model, "cpu"),
            ({"threads": True}, self.model, "cpu"),
            ({"threads": 7}, self.model, "cpu"),
            ({"threads_batch": 0}, self.model, "cpu"),
            ({"repack": "invalid"}, self.model, "cpu"),
            ({"direction_scale": -0.5}, self.model, "cpu"),
            ({"direction_file": "/missing/anything.direction"}, self.model, "cpu"),
            ({"direction_file": self.file.name, "direction_scale": float("nan")}, self.model, "cpu"),
            ({"direction_file": self.file.name}, "other-model", "cpu"),
            ({"direction_file": self.file.name}, self.model, "intel-gpu"),
        ]:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                self.parse(payload, model=model, device=accelerator)
        self.assertIsNone(self.parse({}, device="intel-gpu").threads)

    def test_reuse_requires_the_same_settings_on_the_same_owned_context(self):
        manager = gui.ServerManager(base_url="http://127.0.0.1:15321", manages=True)
        manager._process = Mock()
        manager._process.poll.return_value = None
        manager._expected_launch = self.parse({"threads": 2, "repack": "off"})
        props = {"model_id": self.model, "acceleration": {"active": "cpu"}, "threads": 2, "cpu_repack": False}
        with patch.object(manager, "_owns_listener", return_value=True), patch.object(manager, "_read_props", return_value=props):
            self.assertTrue(manager.matches_loaded(self.model, None, "cpu", manager._expected_launch))
            self.assertFalse(manager.matches_loaded(self.model, None, "cpu", self.parse({"threads": 3})))
            self.assertFalse(manager.matches_loaded(self.model, None, "cpu", self.parse({})))

    def test_failed_readiness_rolls_back_the_previous_configuration(self):
        manager = gui.ServerManager(base_url="http://127.0.0.1:15321", manages=True)
        launch = self.parse({"threads": 2})
        old = self.parse({"threads": 3, "repack": "off"})
        selection = ["--model-id", self.model, "--accelerator", "cpu"]
        manager._expected_selection = selection + old.flags()
        manager._expected_launch = old
        with patch.object(manager, "_server_reachable", return_value=False), patch.object(
            manager, "_spawn"
        ) as spawn, patch.object(manager, "stop_locked"), patch.object(
            manager, "wait_ready", side_effect=[False, True]
        ), patch.object(gui, "_RUNTIME_ROOT", None):
            self.assertFalse(manager.restart(selection, launch=launch))
        self.assertEqual([call.args[0] for call in spawn.call_args_list], [
            selection + launch.flags(), selection + old.flags(),
        ])
        self.assertEqual(manager._expected_launch, old)

    def test_invalid_path_is_rejected_before_restarting_a_live_model(self):
        manager = Mock(manages=True, adopted=False)
        state = gui.GuiState(base_url="http://127.0.0.1:15321", workdir=self.root, manager=manager)
        handler = object.__new__(gui.GuiRequestHandler)
        handler.server = Mock(state=state)
        handler._send_json = Mock()
        rows = [{"available": True, "verified": True, "backend_ready": True, "model_id": self.model, "path": None}]
        with patch.object(gui, "discover_model_rows", return_value=rows):
            handler._handle_model_switch(state, self.model, None, "cpu", {"direction_file": "missing.direction"})
        self.assertEqual(handler._send_json.call_args.kwargs["status"], 400)
        manager.matches_loaded.assert_not_called()
        manager.restart.assert_not_called()
        self.assertFalse(state.busy.locked())

    def test_snapshot_keeps_validated_file_bytes_after_source_replacement(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        manager = gui.ServerManager(base_url=f"http://127.0.0.1:{port}", manages=True)
        manager._log_path = self.root / "server.log"
        launch = self.parse({"direction_file": self.file.name})
        original = self.file.read_bytes()
        self.file.write_bytes(b"this file was edited")
        process = Mock()
        process.poll.return_value = 0
        with patch.object(gui.subprocess, "Popen", return_value=process) as spawn, patch.object(
            gui, "_RUNTIME_ROOT", None
        ), patch.object(gui, "_wait_for_port_free"):
            manager._expected_launch = launch
            manager._spawn(["--model-id", self.model, "--accelerator", "cpu", *launch.flags()])
            command = spawn.call_args.args[0]
            copy = Path(command[command.index("--dir-steering-file") + 1])
            self.assertNotEqual(copy, self.file)
            self.assertEqual(copy.read_bytes(), original)
            manager.stop_locked()
            self.assertFalse(copy.exists())

    def test_spawn_error_attempts_to_restore_the_prior_settings(self):
        manager = gui.ServerManager(base_url="http://127.0.0.1:15321", manages=True)
        launch = self.parse({"threads": 2})
        manager._expected_launch = self.parse({"threads": 3})
        old = ["--model-id", self.model, "--threads", "3"]
        manager._expected_selection = old.copy()
        with patch.object(manager, "_server_reachable", return_value=False), patch.object(
            manager, "_spawn", side_effect=[RuntimeError("process refused"), None]
        ) as spawn, patch.object(manager, "stop_locked"), patch.object(
            manager, "wait_ready", return_value=True
        ), patch.object(gui, "_RUNTIME_ROOT", None):
            with self.assertRaisesRegex(RuntimeError, "process refused"):
                manager.restart(["--model-id", self.model], launch)
        self.assertEqual(spawn.call_args_list[-1].args[0], old)
        self.assertEqual(manager._expected_launch.threads, 3)

    def test_disconnect_discards_rollback_target_and_external_servers_are_read_only(self):
        manager = gui.ServerManager(base_url="http://127.0.0.1:15321", manages=True)
        manager._expected_selection = ["--model-id", self.model]
        manager._expected_launch = self.parse({"threads": 2})
        with patch.object(manager, "_server_reachable", return_value=False):
            manager.disconnect_owned()
        self.assertEqual(manager._expected_selection, [])
        self.assertIsNone(manager._expected_launch)
        self.assertTrue(manager.can_switch_model(connected=False))
        self.assertFalse(manager.can_switch_model(connected=True))

    def test_displayed_defaults_follow_the_launcher_and_cpu_profile(self):
        manager = gui.ServerManager(base_url="http://127.0.0.1:15321", manages=True, server_args=[
            "--threads", "3", "--threads-batch", "5", "--repack", "off",
        ])
        with patch.object(gui, "local_profile", None):
            self.assertEqual(manager.cpu_launch_defaults(self.model), {
                "threads": 3, "threads_batch": 5, "repack": "off",
            })
        policy = Mock()
        policy.native_launch_profile.return_value = ({"threads": 4, "threads_batch": 2, "repack": "on"}, None, None)
        with patch.object(gui, "local_profile", policy):
            self.assertEqual(manager.cpu_launch_defaults(self.model), {
                "threads": 4, "threads_batch": 2, "repack": "off",
            })
