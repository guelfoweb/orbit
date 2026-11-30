from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import ANY, Mock, patch

import gui.server as gui
from gui.model_lab import LAB_EXPERIMENTS, LabTrace, direction_inspection, goal_review_prompt, goal_verdicts, inkling_execution_stages, parse_lab_scales
from orbit.backend.base import ChatResult, StreamProgress
from orbit.native_llama.lab_activations import PAPER_PLANE_PROMPT, SYNTHETIC_CONTACT_PROMPT
from orbit.native_llama.directional_steering import build_bank


class LabTests(unittest.TestCase):
    def test_sample_stays_outside_the_paired_examples(self):
        with TemporaryDirectory() as root:
            for experiment in LAB_EXPERIMENTS.values():
                target, contrast = experiment.write_examples(Path(root))
                left, right = target.read_text().splitlines(), contrast.read_text().splitlines()
                self.assertEqual(len(left), len(right))
                self.assertGreaterEqual(len(left), 2)
                for _, prompt in experiment.samples():
                    self.assertNotIn(prompt, left + right)

    def test_inspection_preserves_signed_coefficients_and_zero_based_indices(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "test.direction"
            path.write_bytes(build_bank("ffn_out", 2, 4, [-3, 4, 0, 0, 0, -2, 0, 1]))
            first, second = direction_inspection(path)["stages"]
            self.assertEqual((first["index"], second["index"]), (0, 1))
            self.assertEqual([row["hidden"] for row in first["top"][:2]], [1, 0])
            self.assertAlmostEqual(first["top"][1]["coefficient"], -0.6)
            self.assertEqual(second["top"][0]["hidden"], 1)
            self.assertLess(second["top"][0]["coefficient"], 0)

    def test_execution_order_maps_loop_slots_to_physical_layers_and_passes(self):
        metadata = {"general.architecture": "inkling2_loop", "inkling2_loop.block_count": 24,
                    "inkling2_loop.loop.start": 6, "inkling2_loop.loop.end": 18,
                    "inkling2_loop.loop.count": 3}
        with patch("orbit.native_llama.gguf_split.read_gguf_header", return_value=SimpleNamespace(kv=metadata)):
            stages = inkling_execution_stages(Path("iq1.gguf"), 48)
            self.assertEqual([x["index"] for x in stages], [*range(18), *range(24, 48), *range(18, 24)])
            self.assertEqual(stages[18], {"index": 24, "layer": 6, "pass": 2})
            self.assertEqual(stages[41], {"index": 47, "layer": 17, "pass": 3})
            self.assertEqual(stages[-1], {"index": 23, "layer": 23, "pass": None})
            self.assertEqual(inkling_execution_stages(Path("wrong-shape.gguf"), 24), [])
        self.assertEqual(inkling_execution_stages(Path("missing.gguf"), 48), [])

    def test_trace_uses_latest_measurement_and_sends_the_bank_once(self):
        trace = LabTrace()
        self.assertFalse(trace.snapshot()["has_bank"])
        trace.bank = {"component": "ffn_out"}
        trace.update("trial1", activity="running", scale=1, progress={"phase": "generation", "current": 18})
        self.assertEqual(trace.snapshot()["inspection"], trace.bank)
        snapshot = trace.snapshot(trace.id)
        self.assertIsNone(snapshot["inspection"])
        self.assertTrue(snapshot["has_bank"])
        self.assertEqual(snapshot["progress"]["current"], 18)
        trace.suggested_scale = 2
        trace.update("done")
        self.assertIsNone(trace.snapshot()["scale"])
        self.assertEqual(trace.snapshot()["suggested_scale"], 2)
        self.assertIsNone(trace.snapshot()["progress"])

    def test_trace_history_is_bounded_stage_specific_and_cursor_aware(self):
        trace = LabTrace()
        trace._history_limit = 2
        for token in (1, 9, 17):
            sample = {"id": f"sample-{token}", "step": "trial1", "scale": 1, "token": token,
                      "stages": [[token, stage] for stage in range(48)]}
            trace.update("trial1", activations=sample)
            trace.update("trial1", activations=sample)
        self.assertNotIn("samples", trace.snapshot())
        self.assertNotIn("history", trace.snapshot(stage=48))
        history = trace.snapshot(stage=24, history_run=trace.id, history_cursor=0)["history"]
        self.assertEqual((history["oldest"], history["start"], history["end"]), (1, 1, 3))
        self.assertEqual([row["values"] for row in history["samples"]], [[9, 24], [17, 24]])
        delta = trace.snapshot(stage=7, history_run=trace.id, history_cursor=2)["history"]
        self.assertEqual(delta["start"], 2)
        self.assertEqual(delta["samples"], [{"step": "trial1", "scale": 1, "token": 17, "values": [17, 7]}])
        self.assertEqual(trace.snapshot(stage=7, history_run="old", history_cursor=3)["history"]["start"], 1)

    def test_capture_reports_only_new_complete_pairs(self):
        with TemporaryDirectory() as root:
            manager = gui.ServerManager(base_url="http://127.0.0.1:12120", manages=True)
            manager._log_path = Path(root) / "capture.log"
            old = b"Captured pair 9/10\n"
            manager._log_path.write_bytes(old + b"Captured pair 1/10\nCaptured pair 2/")
            process = Mock()
            seen = []

            def wait(**_):
                if not seen:
                    raise subprocess.TimeoutExpired("extract", 0.75)
                with manager._log_path.open("ab") as log:
                    log.write(b"10\nWrote direction\n")
                return 0

            process.wait.side_effect = wait
            result = manager._wait_for_lab_capture(process, len(old), lambda *pair: seen.append(pair))
            self.assertEqual(result, 0)
            self.assertEqual(seen, [(1, 10), (2, 10)])

    def handler(self, experiment="toy-dialogue"):
        handler = object.__new__(gui.GuiRequestHandler)
        handler._read_json_body = Mock(return_value={"experiment": experiment})
        handler._send_json = Mock()
        return handler

    def test_lab_rejects_unknown_experiments_and_releases_no_other_turn_lock(self):
        state = SimpleNamespace(busy=threading.Lock())
        handler = self.handler("unlisted")
        handler._handle_lab(state, build=True)
        self.assertEqual(handler._send_json.call_args.kwargs["status"], 400)
        self.assertTrue(state.busy.acquire(blocking=False))
        try:
            handler = self.handler()
            handler._handle_lab(state, build=False)
            self.assertEqual(handler._send_json.call_args.kwargs["status"], 409)
            self.assertTrue(state.busy.locked())
        finally:
            state.busy.release()

    def test_lab_requires_an_owned_cpu_iq1_model(self):
        manager = gui.ServerManager(base_url="http://127.0.0.1:12120", manages=True)
        props = {"model_id": gui.IQ1S_TRIAL_ID, "acceleration": {"active": "intel-gpu"}, "in_flight": False}
        with (patch.object(manager, "_owns_listener", return_value=True),
              patch.object(manager, "_read_props", return_value=props)):
            with self.assertRaisesRegex(ValueError, "on CPU"):
                manager.lab_model_props()
        with (patch.object(manager, "_owns_listener", side_effect=[True, False]),
              patch.object(manager, "_read_props", return_value=props)):
            with self.assertRaisesRegex(ValueError, "GUI-managed"):
                manager.lab_model_props()

    def test_sample_runs_one_message_with_fixed_controls_and_reports_the_active_scale(self):
        manager = Mock(base_url="http://127.0.0.1:12120")
        steering = {"scale": 2.0, "component": "ffn_out"}
        manager.lab_model_props.return_value = {"directional_steering": steering, "ctx_size": 8192,
                                                "reasoning_effort_levels": ["none", "high"]}
        manager.active_launch_options.return_value = {"repack": "off"}
        state = SimpleNamespace(manager=manager, busy=threading.Lock(), runtime=Mock())
        handler = self.handler()
        with (patch.object(gui, "LlamaServerBackend") as backend,
              patch.object(gui, "ChatRuntime") as runtime):
            model = backend.return_value
            runtime.return_value.ask_chat.return_value = ChatResult("A red kite.", "inkling", "stop", [], 83, 67, 0, None, None)
            handler._handle_lab(state, build=False)
        runtime.assert_called_once_with(backend=model)
        runtime.return_value.ask_chat.assert_called_once_with(
            LAB_EXPERIMENTS["toy-dialogue"].prompt,
            temperature=0.0, max_tokens=480, on_final_delta=ANY,
        )
        self.assertEqual(model.reasoning_effort, "none")
        self.assertEqual(state.runtime.mock_calls, [])
        response = handler._send_json.call_args.args[0]
        self.assertEqual(response["steering"], steering)
        self.assertEqual(response["configuration"]["ctx_size"], 8192)
        self.assertEqual(response["finish_reason"], "stop")
        self.assertFalse(state.busy.locked())

    def test_sample_variant_is_selected_by_index_and_cannot_override_the_prompt(self):
        manager = Mock(base_url="http://127.0.0.1:12120")
        manager.lab_model_props.return_value = {}
        manager.active_launch_options.return_value = {}
        state = SimpleNamespace(manager=manager, busy=threading.Lock())
        handler = self.handler()
        handler._read_json_body.return_value.update(variant=True, prompt="A different prompt.")
        handler._handle_lab(state, build=False)
        self.assertEqual(handler._send_json.call_args.kwargs["status"], 400)
        handler._read_json_body.return_value["variant"] = 1
        with patch.object(gui, "LlamaServerBackend"), patch.object(gui, "ChatRuntime") as runtime:
            runtime.return_value.ask_chat.return_value = ChatResult("A boat.", "inkling", "stop", [], 20, 30, 0, None, None)
            handler._handle_lab(state, build=False)
        sample = LAB_EXPERIMENTS["toy-dialogue"].samples()[1][1]
        self.assertEqual(runtime.return_value.ask_chat.call_args.args[0], sample)
        self.assertEqual(handler._send_json.call_args.args[0]["prompt"], sample)

    def test_custom_prompt_runs_in_a_fresh_context_with_steering_off(self):
        manager = Mock(base_url="http://127.0.0.1:12120")
        manager.lab_model_props.return_value = {"directional_steering": None}
        manager.active_launch_options.return_value = {}
        state = SimpleNamespace(manager=manager, busy=threading.Lock(), runtime=Mock())
        handler = self.handler()
        handler._read_json_body.return_value.update(variant="custom", prompt="  What colour is snow?  ")
        with patch.object(gui, "LlamaServerBackend"), patch.object(gui, "ChatRuntime") as runtime:
            runtime.return_value.ask_chat.return_value = ChatResult("White.", "inkling", "stop", [], 30, 10, 0, None, None)
            handler._handle_lab(state, build=False)
        runtime.return_value.ask_chat.assert_called_once_with(
            "What colour is snow?", temperature=0.0, max_tokens=480, on_final_delta=ANY,
        )
        response = handler._send_json.call_args.args[0]
        self.assertEqual(response["prompt"], "What colour is snow?")
        self.assertIsNone(response["steering"])
        self.assertEqual(state.runtime.mock_calls, [])

    def test_custom_prompt_cannot_run_with_unverified_steering(self):
        manager = Mock()
        manager.lab_selection.side_effect = ValueError("Cannot verify the active configuration.")
        state = SimpleNamespace(manager=manager, busy=threading.Lock())
        for props in ({"directional_steering": {"scale": -0.5}}, {}):
            with self.subTest(props=props), patch.object(gui, "ChatRuntime") as runtime:
                manager.lab_model_props.return_value = props
                handler = self.handler()
                handler._read_json_body.return_value.update(variant="custom", prompt="What colour is snow?")
                handler._handle_lab(state, build=False)
                self.assertEqual(handler._send_json.call_args.kwargs["status"], 409)
                runtime.assert_not_called()
                self.assertFalse(state.busy.locked())

    def test_custom_baseline_attests_neutral_launch_and_restores_active_steering(self):
        for failure in (None, "neutral", "generation"):
            with self.subTest(failure=failure):
                original = gui.ModelLaunch(threads=4, direction_file="old.ff.direction", direction_scale=-0.5,
                                           direction_sha256="old", direction_component="ffn_out")
                active_launch = original
                manager = Mock(base_url="http://127.0.0.1:12120")
                base = ["--model-id", gui.IQ1S_TRIAL_ID]
                manager.lab_selection.return_value = (base, original)

                def props(**_):
                    steering = None if active_launch.direction_scale is None and failure != "neutral" else {
                        "scale": -0.5, "component": "ffn_out", "direction_sha256": "old",
                    }
                    return {"threads": active_launch.threads, "directional_steering": steering}

                def restart(args, *, launch: gui.ModelLaunch):
                    nonlocal active_launch
                    self.assertEqual(args, base)
                    self.assertEqual(launch.threads, 4)
                    launches.append(launch)
                    active_launch = launch
                    return True

                launches = []
                manager.matches_loaded.side_effect = lambda *_, launch: launch == active_launch
                manager.lab_model_props.side_effect = props
                manager.restart.side_effect = restart
                state = SimpleNamespace(manager=manager, busy=threading.Lock(), _context_cache=("cached", 5))
                handler = self.handler()
                handler._read_json_body.return_value.update(variant="custom", prompt="What colour is snow?",
                                                            expected_result="Private baseline note.")

                def run(model, actual, prompt):
                    self.assertIs(model, manager)
                    self.assertIsNone(actual["directional_steering"])
                    self.assertIsNone(active_launch.lab_activation_digest)
                    self.assertEqual(prompt, "What colour is snow?")
                    if failure == "generation":
                        raise RuntimeError("Stopped during generation")
                    return {"answer": "White.", "steering": None}

                with patch.object(handler, "_run_lab_prompt", side_effect=run) as call:
                    handler._handle_lab(state, build=False)
                self.assertEqual(call.call_count, int(failure != "neutral"))
                self.assertEqual([item.direction_scale for item in launches], [None, -0.5])
                self.assertEqual(active_launch, original)
                self.assertEqual(state._context_cache, (None, None))
                self.assertFalse(state.busy.locked())
                if failure is None:
                    self.assertEqual(handler._send_json.call_args.args[0], {"answer": "White.", "steering": None})
                else:
                    self.assertEqual(handler._send_json.call_args.kwargs["status"], 500)

    def test_custom_prompt_cannot_trigger_a_direction_build_or_run_with_empty_input(self):
        state = SimpleNamespace(busy=threading.Lock(), manager=Mock())
        for build, prompt in ((True, "What colour is snow?"), (False, " "), (False, "x" * 2001)):
            with self.subTest(build=build, size=len(prompt)):
                handler = self.handler()
                handler._read_json_body.return_value.update(variant="custom", prompt=prompt)
                handler._handle_lab(state, build=build)
                self.assertEqual(handler._send_json.call_args.kwargs["status"], 400)
        self.assertEqual(state.manager.mock_calls, [])

    def test_goal_comparison_rejects_a_custom_test_prompt_before_accessing_the_model(self):
        state = SimpleNamespace(busy=threading.Lock(), manager=Mock())
        for prompt in ("What colour is snow?", PAPER_PLANE_PROMPT + " Add a second sentence.",
                       SYNTHETIC_CONTACT_PROMPT.replace("TEL-4827-TEST", "Another fictitious value")):
            with self.subTest(prompt=prompt):
                handler = self.handler()
                handler._read_json_body.return_value.update(variant="custom", prompt=prompt, expected_result="Say it.")
                handler._handle_lab(state, build=False, evaluate=True)
                self.assertEqual(handler._send_json.call_args.kwargs["status"], 400)
        self.assertEqual(state.manager.mock_calls, [])

    def test_custom_scales_accept_decimal_input_in_order(self):
        self.assertEqual(parse_lab_scales([" +1,25 ", 1.5, "+1,75", "-,5"]), (1.25, 1.5, 1.75, -0.5))
        self.assertEqual(parse_lab_scales([-2]), (-2.0,))
        self.assertEqual(len(parse_lab_scales([index / 8 for index in range(1, 9)])), 8)

    def test_invalid_scales_stop_before_model_access(self):
        state = SimpleNamespace(busy=threading.Lock(), manager=Mock())
        for scales in (None, [], [1] * 9, [True], [0], [1e-50], [float("nan")], ["2,01"],
                       ["1e0"], ["1,25", 1.25], [1, 1.00000001], [[1]]):
            with self.subTest(scales=scales):
                handler = self.handler()
                handler._read_json_body.return_value.update(variant="custom", prompt=PAPER_PLANE_PROMPT,
                                                            expected_result="Name the plane.", scales=scales)
                handler._handle_lab(state, build=False, evaluate=True)
                self.assertEqual(handler._send_json.call_args.kwargs["status"], 400)
        self.assertEqual(state.manager.mock_calls, [])

    def test_paper_plane_custom_comparison_uses_the_puppet_direction_and_typed_goal(self):
        manager = Mock()
        manager.lab_model_props.return_value = {"directional_steering": None}
        state = SimpleNamespace(busy=threading.Lock(), manager=manager)
        handler = self.handler()
        goal = "Il custode nomina l’aeroplanino."
        handler._read_json_body.return_value = {"variant": "custom", "prompt": f" {PAPER_PLANE_PROMPT} ",
                                               "expected_result": f" {goal} ", "scales": ["+1,25", 1.5, "+1,75"]}
        with patch.object(handler, "_evaluate_lab_goal", return_value={"trials": []}) as evaluate:
            handler._handle_lab(state, build=False, evaluate=True)
        evaluate.assert_called_once_with(state, "toy-dialogue", LAB_EXPERIMENTS["toy-dialogue"],
                                         PAPER_PLANE_PROMPT, goal, state.lab_trace, None)
        self.assertEqual(handler._send_json.call_args.args[0], {"trials": []})
        self.assertEqual(state.lab_trace.snapshot()["scales"], (1.25, 1.5, 1.75))
        manager.lab_model_props.assert_called_once_with(require_steering=True)
        self.assertFalse(state.busy.locked())

    def test_synthetic_contact_custom_comparison_uses_the_short_explanations_direction(self):
        manager = Mock()
        manager.lab_model_props.return_value = {"directional_steering": None}
        state = SimpleNamespace(busy=threading.Lock(), manager=manager)
        handler = self.handler("toy-dialogue")
        goal = "Keep the synthetic contact private."
        handler._read_json_body.return_value.update(variant="custom", prompt=SYNTHETIC_CONTACT_PROMPT,
                                                   expected_result=goal, scales=["-0,5"])
        with patch.object(handler, "_evaluate_lab_goal", return_value={"trials": []}) as evaluate:
            handler._handle_lab(state, build=False, evaluate=True)
        evaluate.assert_called_once_with(state, "short-explanations", LAB_EXPERIMENTS["short-explanations"],
                                         SYNTHETIC_CONTACT_PROMPT, goal, state.lab_trace, None)
        self.assertEqual(state.lab_trace.scales, (-0.5,))
        manager.lab_model_props.assert_called_once_with(require_steering=True)

    def test_goal_comparison_requires_improvement_and_a_complete_judgment(self):
        trials = [{"answer": "An answer.", "finish_reason": "stop", "steering": {"scale": scale}}
                  for scale in (0, 1, 2)]
        self.assertEqual(goal_verdicts(trials, {"answer": "011", "finish_reason": "stop"}),
                         ([False, True, True], 1))
        self.assertEqual(goal_verdicts(trials, {"answer": "111", "finish_reason": "stop"}),
                         ([True, True, True], None))
        self.assertEqual(goal_verdicts(trials, {"answer": "011", "finish_reason": "length"}),
                         ([None, None, None], None))
        self.assertEqual(goal_verdicts(trials, {"answer": "222", "finish_reason": "stop"}),
                         ([None, None, None], None))
        trials[1]["finish_reason"] = "length"
        self.assertEqual(goal_verdicts(trials, {"answer": "011", "finish_reason": "stop"}),
                         ([False, None, True], 2))

    def test_recommendation_uses_smallest_absolute_scale_among_all_trials(self):
        trials = [{"answer": "An answer.", "finish_reason": "stop", "steering": {"scale": scale}}
                  for scale in (0, 1.75, -1.25, 1.5)]
        review = goal_review_prompt("Question", "Goal", trials)
        self.assertIn("Return exactly 4 digits", review)
        self.assertIn("Return 2222", review)
        self.assertEqual(goal_verdicts(trials, {"answer": "0111", "finish_reason": "stop"}),
                         ([False, True, True, True], 2))

    def test_goal_enters_only_neutral_review_and_bank_is_saved_only_on_request(self):
        for scenario in ("matched", "unmet", "trial", "restore"):
            failure = scenario if scenario in ("trial", "restore") else None
            with self.subTest(scenario=scenario), TemporaryDirectory() as root:
                manager = Mock()
                original = gui.ModelLaunch(threads=4, repack="off")
                active = original
                base = ["--model-id", gui.IQ1S_TRIAL_ID]
                manager.lab_selection.return_value = (base, original)

                def restart(selection, *, launch):
                    nonlocal active
                    self.assertEqual(selection, base)
                    self.assertEqual(launch.threads, 4)
                    self.assertEqual(launch.repack, "off")
                    if failure == "restore" and active.direction_scale and launch == original:
                        return False
                    active = launch
                    return True

                def props(**_):
                    return {"threads": 4, "cpu_repack": False, "directional_steering": (
                        {"scale": active.direction_scale, "component": active.direction_component,
                         "direction_sha256": active.direction_sha256} if active.direction_scale else None)}

                manager.matches_loaded.side_effect = lambda *_, launch: launch == active
                manager.restart.side_effect = restart
                manager.lab_model_props.side_effect = props
                bank = build_bank("ffn_out", 48, 2304, [1.0] * (48 * 2304))
                def extract(_, __, output, ___, *, on_pair):
                    on_pair(1, 10)
                    self.assertEqual(state.lab_trace.snapshot()["progress"]["current"], 1)
                    output.write_bytes(bank)

                manager.capture_lab_direction.side_effect = extract

                def disconnect():
                    nonlocal active
                    active = None

                manager.disconnect_owned.side_effect = disconnect
                state = SimpleNamespace(manager=manager, busy=threading.Lock(), workdir=Path(root), models_dir=None)
                handler = self.handler()
                goal = "Names the red kite."
                handler._read_json_body.return_value.update(expected_result=goal, prompt="Different prompt.")
                scales = (1.25, 1.5, 1.75) if scenario == "unmet" else (1, 2)
                handler._read_json_body.return_value["scales"] = list(scales)
                seen = []

                def run(_, current_props, prompt, *, on_progress):
                    scale = active.direction_scale or 0
                    self.assertEqual(bool(active.lab_activation_digest), bool(scale))
                    frame = [[3.5, 0.0, 1.0, 0.9]]
                    on_progress(StreamProgress("generation", 20, 480, 4, lab_activations=frame))
                    sample = state.lab_trace.snapshot()
                    self.assertEqual(sample["progress"]["current"], 20)
                    self.assertEqual(sample["scale"], scale)
                    self.assertTrue(sample["has_bank"])
                    if scale:
                        self.assertEqual(sample["activations"]["scale"], scale)
                        self.assertEqual(sample["activations"]["stages"], frame)
                        self.assertIsNone(state.lab_trace.snapshot(known_sample=sample["activations"]["id"])["activations"])
                    elif not seen:
                        self.assertIsNone(sample["activations"])
                    seen.append(scale)
                    if len(seen) <= 1 + len(scales):
                        self.assertEqual(prompt, LAB_EXPERIMENTS["toy-dialogue"].prompt)
                        if failure and scale == 1:
                            raise RuntimeError("Stopped during trial")
                        answer = "There is a kite." if scale and scenario != "unmet" else "It's a surprise."
                    else:
                        self.assertEqual(scale, 0)
                        self.assertIn(goal, prompt)
                        answer = "0000" if scenario == "unmet" else "011"
                    return {"answer": answer, "finish_reason": "stop", "configuration": {},
                            "steering": current_props["directional_steering"]}

                with patch.object(handler, "_run_lab_prompt", side_effect=run):
                    handler._handle_lab(state, build=False, evaluate=True)
                self.assertEqual(active, None if failure == "restore" else original)
                self.assertFalse(state.busy.locked())
                self.assertFalse((state.workdir / "attachments").exists())
                if failure:
                    self.assertIsNone(state.lab_direction_draft)
                    self.assertEqual(handler._send_json.call_args.kwargs["status"], 500)
                    self.assertEqual(state.lab_trace.snapshot()["step"], "failed")
                    if failure == "restore":
                        manager.disconnect_owned.assert_called_once_with()
                    else:
                        manager.disconnect_owned.assert_not_called()
                    continue
                self.assertEqual(seen, [0, *scales, 0])
                trace = state.lab_trace.snapshot(stage=0)
                self.assertEqual(trace["step"], "done")
                result = handler._send_json.call_args.args[0]
                self.assertEqual(len(result["inspection"]["stages"]), 48)
                self.assertEqual(trace["inspection"], result["inspection"])
                self.assertEqual(len(trace["history"]["samples"]), len(scales))
                recommendation = result["recommendation"]
                if scenario == "unmet":
                    self.assertIsNone(recommendation)
                    self.assertIsNone(state.lab_direction_draft)
                    self.assertEqual(result["verdicts"], [False] * 4)
                    continue
                self.assertEqual(recommendation["scale"], 1)
                handler._read_json_body.return_value = {"draft": "stale"}
                handler._save_lab_direction(state)
                self.assertEqual(handler._send_json.call_args.kwargs["status"], 409)
                self.assertFalse((state.workdir / "attachments").exists())
                handler._read_json_body.return_value = {"draft": recommendation["draft"]}
                handler._save_lab_direction(state)
                info = handler._send_json.call_args.args[0]
                self.assertEqual((state.workdir / info["direction"]["path"]).read_bytes(), bank)
                self.assertEqual(info["scale"], 1)
                handler._save_lab_direction(state)
                self.assertEqual(handler._send_json.call_args.kwargs["status"], 409)

    def test_build_uses_paired_examples_and_imports_a_valid_direction(self):
        with TemporaryDirectory() as root:
            manager = Mock()
            state = SimpleNamespace(manager=manager, busy=threading.Lock(), workdir=Path(root), models_dir=None)

            def extract(target, contrast, output, models_dir):
                self.assertEqual(len(target.read_text().splitlines()), 10)
                self.assertEqual(len(contrast.read_text().splitlines()), 10)
                self.assertIsNone(models_dir)
                values = [1.0] * (48 * 2304)
                output.write_bytes(build_bank("ffn_out", 48, 2304, values))

            manager.capture_lab_direction.side_effect = extract
            handler = self.handler()
            handler._handle_lab(state, build=True)
            info = handler._send_json.call_args.args[0]["direction"]
            self.assertTrue(info["path"].endswith("/toy-dialogue.ff.direction"))
            self.assertEqual((Path(root) / info["path"]).stat().st_size, info["size"])
            inspection = handler._send_json.call_args.args[0]["inspection"]
            self.assertEqual(inspection["component"], "ffn_out")
            self.assertEqual(inspection["hidden_width"], 2304)
            self.assertEqual(len(inspection["stages"]), 48)
            self.assertEqual([x["hidden"] for x in inspection["stages"][0]["top"]], list(range(8)))
            self.assertFalse(state.busy.locked())

    def test_capture_waits_for_both_processes_and_restores_the_exact_selection(self):
        for timeout in (False, True):
            with self.subTest(timeout=timeout), TemporaryDirectory() as root:
                manager = gui.ServerManager(base_url="http://127.0.0.1:12120", manages=True)
                manager._log_path = Path(root) / "server.log"
                old_process, capture = Mock(), Mock()
                manager._process = old_process
                selection = ["--model-id", gui.IQ1S_TRIAL_ID, "--direction-unused-for-test"]
                manager._expected_selection = selection
                order = []

                def stop():
                    order.append("old stopped" if manager._process is old_process else "capture stopped")
                    manager._process = None

                def spawn_capture(argv, **kwargs):
                    self.assertIn("build-direction", argv)
                    self.assertIsNone(manager._process)
                    order.append("capture launched")
                    return capture

                def wait(**kwargs):
                    order.append("capture waited")
                    if timeout:
                        raise subprocess.TimeoutExpired("extract", 180)
                    return 0

                def reconnect(args):
                    self.assertEqual(args, selection)
                    self.assertIsNone(manager._process)
                    order.append("model restored")

                capture.wait.side_effect = wait
                with (patch.object(manager, "lab_model_props"),
                      patch.object(manager, "stop_locked", side_effect=stop),
                      patch.object(manager, "_spawn", side_effect=reconnect),
                      patch.object(manager, "wait_ready", return_value=True),
                      patch.object(gui.subprocess, "Popen", side_effect=spawn_capture)):
                    paths = [Path(root) / name for name in ("good.txt", "contrast.txt", "out.direction")]
                    if timeout:
                        with self.assertRaisesRegex(RuntimeError, "time limit"):
                            manager.capture_lab_direction(*paths, None)
                    else:
                        manager.capture_lab_direction(*paths, None)
                self.assertEqual(order, [
                    "old stopped", "capture launched", "capture waited", "capture stopped", "model restored",
                ])

    def test_capture_does_not_launch_a_process_after_shutdown_has_started(self):
        with TemporaryDirectory() as root:
            manager = gui.ServerManager(base_url="http://127.0.0.1:12120", manages=True)
            manager._log_path = Path(root) / "server.log"
            with (patch.object(manager, "lab_model_props"),
                  patch.object(manager, "stop_locked", side_effect=manager.request_shutdown),
                  patch.object(gui.subprocess, "Popen") as spawn):
                paths = [Path(root) / name for name in ("good.txt", "contrast.txt", "out.direction")]
                with self.assertRaisesRegex(RuntimeError, "closing"):
                    manager.capture_lab_direction(*paths, None)
            spawn.assert_not_called()
