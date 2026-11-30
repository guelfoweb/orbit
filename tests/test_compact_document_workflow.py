import json
import os
from pathlib import Path
from subprocess import TimeoutExpired
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from orbit.backend import ChatResult
from orbit.backend.base import StreamConsumerAbort
from orbit.native_llama.document_reasoning import ReasoningFrame
from orbit.runtime import ChatRuntime
from orbit.runtime.document_workflow import (
    ANSWER_PROMPT, CONTEXT_PLAN_PROMPT, FOLLOWUP_PROMPT, OBSERVATION_HEADER, PLAN_PROMPT, select_document,
)
from orbit.runtime.messages import DEFAULT_SYSTEM_PROMPT
from orbit.runtime import shell_guardrails


class DocumentBackend:
    thinking = False
    reasoning_effort = None

    def __init__(self, responses, *, supported=True):
        self.responses = iter(responses)
        self.supported = supported
        self.calls = []

    def supports_compact_document_workflow(self):
        return self.supported

    def chat(self, messages, **options):
        self.calls.append((messages, self.reasoning_effort))
        content, finish_reason = next(self.responses)
        return ChatResult(content, "test", finish_reason, [], 100, 20, 0, None, None)


class CompactDocumentTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.workdir = directory / "workdir"
        self.workdir.mkdir()
        self.archive = directory / "sessions"
        self.path = self.workdir / "inner folder" / "notes.docx"
        self.path.parent.mkdir()
        self.write_document("Opening cedar", "Closing amber")

    def write_document(self, opening, closing):
        namespace = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
        body = "".join(f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>" for text in (opening, closing))
        with ZipFile(self.path, "w") as archive:
            archive.writestr("word/document.xml", f'<w:document xmlns:w="{namespace}"><w:body>{body}</w:body></w:document>')

    def runtime(self, backend):
        return ChatRuntime(backend, system_prompt=DEFAULT_SYSTEM_PROMPT, evidence_root=self.archive)

    def ask(self, runtime, prompt, **options):
        return runtime.ask_auto(prompt, workdir=self.workdir, temperature=0, max_tokens=512, **options)

    def test_followup_reads_current_bytes_and_preserves_dialogue(self):
        relative = self.path.relative_to(self.workdir).as_posix()
        propose = json.dumps({"read": relative})
        backend = DocumentBackend([(propose, "stop"), ("Closing amber", "stop"),
                                   (propose, "stop"), ("Opening silver", "stop")])
        runtime = self.runtime(backend)
        self.assertEqual(self.ask(runtime, f'Read "{relative}". What is the closing text?').content, "Closing amber")
        first = runtime.messages[-2]["evidence_id"]
        self.write_document("Opening silver", "Closing olive")
        # A new client process has only the saved messages and the archive.
        reopened = ChatRuntime(backend, messages=runtime.persistent_messages(), evidence_root=self.archive)
        self.assertEqual(self.ask(reopened, "What is the opening text in the same document?").content, "Opening silver")
        second = reopened.messages[-2]["evidence_id"]
        self.assertNotEqual(first, second)
        self.assertEqual([messages[0]["content"] for messages, _ in backend.calls],
                         [PLAN_PROMPT, ANSWER_PROMPT, FOLLOWUP_PROMPT, ANSWER_PROMPT])
        self.assertTrue(all(effort == "none" for _, effort in backend.calls))
        self.assertIsNone(backend.reasoning_effort)
        payload = json.loads(backend.calls[-1][0][-1]["content"].removeprefix(OBSERVATION_HEADER))
        self.assertIn("Opening silver", payload["text"])
        self.assertNotIn("Closing amber", payload["text"])
        self.assertEqual(payload["prior_dialogue"][-1], {"role": "assistant", "content": "Closing amber"})

    def test_pdf_read_uses_shared_executor(self):
        path = self.workdir / "report.pdf"
        path.write_bytes(b"%PDF-1.7\n")
        backend = DocumentBackend([
            ('{"path":"report.pdf","edge":"end","lines":1}', "stop"), ("Closing gold", "stop"),
        ])
        runtime = self.runtime(backend)
        with patch("orbit.runtime.shell_guardrails.extract_pdf_text", return_value=("Opening\nClosing gold", "pdftotext")):
            self.assertEqual(self.ask(runtime, "Read report.pdf. What is the closing line?").content, "Closing gold")
        observation = runtime.evidence_store.reattest_exact(runtime.messages[-2]["evidence_id"])
        self.assertTrue(observation.endswith("Closing gold"))
        observation = json.loads(backend.calls[-1][0][-1]["content"].removeprefix(OBSERVATION_HEADER))
        self.assertEqual(observation["coverage"], "selectable PDF text excerpt")

    def test_new_attachment_after_chat_reads_one_complete_pdf_chunk(self):
        (self.workdir / "report.pdf").write_bytes(b"%PDF-1.7\n")
        backend = DocumentBackend([('{"read":"report.pdf"}', "stop"), ("Final assessment", "stop")])
        runtime = self.runtime(backend)
        dialogue = [{"role": "user", "content": "Reply in English."},
                    {"role": "assistant", "content": "Of course."}]
        runtime.messages.extend(dialogue)
        text = ("Introductory text. " * 105) + "\nFinal assessment."
        with patch("orbit.runtime.shell_guardrails.extract_pdf_text", return_value=(text, "pdftotext")):
            result = self.ask(runtime, "What does this contain?\n\nAttached workspace files (relative paths):\n- report.pdf")
        self.assertEqual(result.content, "Final assessment")
        plan = backend.calls[0][0]
        self.assertEqual(plan[0]["content"], CONTEXT_PLAN_PROMPT)
        self.assertEqual(json.loads(plan[-1]["content"].split("\n", 1)[1]), dialogue)
        observation = json.loads(backend.calls[-1][0][-1]["content"].removeprefix(OBSERVATION_HEADER))
        self.assertEqual(observation["coverage"], "selectable PDF text")
        self.assertEqual(observation["text"], text)

    def test_byte_truncated_pdf_chunk_is_an_excerpt(self):
        (self.workdir / "report.pdf").write_bytes(b"%PDF-1.7\n")
        backend = DocumentBackend([('{"read":"report.pdf"}', "stop"), ("Partial.", "stop")])
        text = "🏁" * 2995
        with patch("orbit.runtime.shell_guardrails.extract_pdf_text", return_value=(text, "pdftotext")):
            self.ask(self.runtime(backend), "Read report.pdf.")
        observation = json.loads(backend.calls[-1][0][-1]["content"].removeprefix(OBSERVATION_HEADER))
        self.assertTrue(observation["text"].endswith("\n[truncated]"))
        self.assertEqual(observation["coverage"], "selectable PDF text excerpt")

    def test_unadmitted_proposals_never_execute_the_compact_read(self):
        relative = self.path.relative_to(self.workdir).as_posix()
        for proposal, finish in ((json.dumps({"read": relative}), "length"),
                                 ('{"read":"../elsewhere.docx"}', "stop"),
                                 ('{"defer":true}', "stop")):
            with self.subTest(proposal=proposal, finish=finish):
                backend = DocumentBackend([(proposal, finish), ("A normal response.", "stop")])
                runtime = self.runtime(backend)
                with patch.object(runtime, "_run_tool_loop") as execute:
                    self.ask(runtime, f'Read "{relative}".')
                execute.assert_not_called()
                self.assertEqual(len(backend.calls), 2)

    def test_shell_disabled_or_backend_without_support_uses_regular_route(self):
        relative = self.path.relative_to(self.workdir).as_posix()
        for supported, allowed in ((True, ("system_info",)), (False, None)):
            with self.subTest(supported=supported):
                backend = DocumentBackend([("A normal response.", "stop")], supported=supported)
                self.ask(self.runtime(backend), f'Read "{relative}".', allowed_tool_names=allowed)
                self.assertNotEqual(backend.calls[0][0][0]["content"], PLAN_PROMPT)

    def test_relocated_document_never_falls_through_to_shell(self):
        source = self.workdir / "report.pdf"
        source.write_bytes(b"%PDF-1.7\n")
        messages = [{"role": "user", "content": "Read report.pdf."}]
        document = select_document(messages, None, 0, self.workdir)
        proposal = '{"read":"report.pdf"}'
        self.assertIsNotNone(document.admit(proposal, self.workdir))
        outside = self.workdir.parent / "outside.pdf"
        source.rename(outside)
        source.symlink_to(outside)
        self.assertIsNone(document.admit(proposal, self.workdir))
        with shell_guardrails.compact_document_read_scope("cat ./report.pdf"), patch.object(
            shell_guardrails, "_run_shell_command",
        ) as shell:
            self.assertIn("inside the workspace", shell_guardrails.execute_exec_shell_full_command(
                {"command": "cat ./report.pdf"}, workdir=self.workdir,
            ))
            shell.assert_not_called()


class DocumentReasoningFrameTests(unittest.TestCase):
    def test_budget_counts_only_the_owned_thought_frame_and_keeps_utf8(self):
        frame = ReasoningFrame((1, 2, 3, 4), [99, 1])
        self.assertIsNone(frame.next_forced(utf8_pending=False, remaining=100))
        frame.observe(2)
        for _ in range(64):
            frame.observe(7)
        self.assertIsNone(frame.next_forced(utf8_pending=True, remaining=100))
        self.assertIsNone(frame.next_forced(utf8_pending=False, remaining=2))
        self.assertEqual([frame.next_forced(utf8_pending=False, remaining=100) for _ in range(4)],
                         [3, 1, 4, None])

    def test_naturally_closed_and_unowned_frames_are_unmodified(self):
        for prompt in ([77], [1, 2]):
            frame = ReasoningFrame((1, 2, 3, 4), prompt)
            frame.observe(3)
            for _ in range(70):
                frame.observe(7)
            self.assertIsNone(frame.next_forced(utf8_pending=False, remaining=100))


class SharedShellCancellationTests(unittest.TestCase):
    def test_cancel_and_timeout_terminate_the_process(self):
        def interrupt():
            nonlocal checks
            checks += 1
            if checks > 1:
                raise StreamConsumerAbort()

        checks = 0
        with TemporaryDirectory() as directory:
            options = {"cwd": Path(directory), "env": dict(os.environ)}
            terminate = shell_guardrails._terminate_process_tree
            with patch.object(shell_guardrails, "_terminate_process_tree", wraps=terminate) as kill:
                with shell_guardrails.shell_interrupt_scope(interrupt), self.assertRaises(StreamConsumerAbort):
                    shell_guardrails._run_shell_command("sleep 5", timeout=2, **options)
                kill.assert_called_once()
                self.assertIsNotNone(kill.call_args.args[0].poll())
                kill.reset_mock()
                with self.assertRaises(TimeoutExpired):
                    shell_guardrails._run_shell_command("sleep 5", timeout=0, **options)
                kill.assert_called_once()
                self.assertIsNotNone(kill.call_args.args[0].poll())
