"""Regression tests for the unified streaming ASR protocol (#118)."""

from __future__ import annotations

import base64
import contextlib
import importlib.util
import io
import json
import os
import queue
import sys
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]

STREAMING_PROVIDERS = [
    "resources/providers/bailian/streaming/entry.py",
    "resources/providers/bailian/qwen-audio3-streaming/entry.py",
    "resources/providers/doubao/streaming/entry.py",
    "resources/providers/doubaoime/streaming/entry.py",
    "resources/providers/elevenlabs/streaming/entry.py",
    "resources/providers/iflyime/streaming/entry.py",
    "resources/providers/openai-compatible/streaming/entry.py",
    "resources/providers/soniox/streaming/entry.py",
    "resources/providers/vllm/streaming/entry.py",
    "resources/providers/xfyun/streaming/entry.py",
    "resources/providers/xfyun/iat/streaming/entry.py",
]


def load_provider(rel_path: str, module_name: str) -> Any:
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def audio_line(pcm: bytes = b"\x01\x00" * 160, *, legacy_commit: bool = False) -> str:
    payload: dict[str, Any] = {
        "type": "audio",
        "audio_base64": base64.b64encode(pcm).decode("ascii"),
    }
    if legacy_commit:
        payload["commit"] = True
    return json.dumps(payload) + "\n"


class UnifiedEmitFinalTests(unittest.TestCase):
    def test_all_streaming_providers_emit_minimal_final_payload(self) -> None:
        for idx, rel_path in enumerate(STREAMING_PROVIDERS):
            with self.subTest(provider=rel_path):
                mod = load_provider(rel_path, f"vinput_test_stream_{idx}")
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    mod.emit_final("hello world")
                event = json.loads(out.getvalue().strip())
                self.assertEqual(event, {"type": "final", "text": "hello world"})


class BailianStreamingProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = load_provider("resources/providers/bailian/streaming/entry.py", "test_bailian_streaming_mod")

    def run_session(
        self, stdin_text: str, messages: list[dict[str, Any] | None]
    ) -> tuple[int, list[dict[str, Any]], str, list[dict[str, Any]]]:
        sent: list[dict[str, Any]] = []
        msg_queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
        for item in messages:
            msg_queue.put(item)

        class FakeWS:
            def send_json(self, payload: dict[str, Any]) -> None:
                sent.append(payload)
                if payload.get("type") == "session.finish":
                    msg_queue.put({"type": "session.finished"})

            def recv_json(self) -> dict[str, Any] | None:
                return msg_queue.get(timeout=2)

            def close(self) -> None:
                msg_queue.put(None)

        out = io.StringIO()
        err = io.StringIO()
        with (
            patch.dict(
                os.environ, {"VINPUT_ASR_API_KEY": "test-key", "VINPUT_ASR_FINISH_GRACE_SECS": "0.5"}, clear=True
            ),
            patch.object(self.mod, "WebSocketClient", return_value=FakeWS()),
            patch.object(sys, "stdin", io.StringIO(stdin_text)),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            code = self.mod.run()
        events = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
        return code, events, err.getvalue(), sent

    def test_mid_utterance_completions_emit_partial_and_single_final_on_finish(self) -> None:
        messages: list[dict[str, Any] | None] = [
            {"type": "session.created", "session": {"id": "s1"}},
            {"type": "conversation.item.input_audio_transcription.text", "item_id": "1", "text": "First", "stash": ""},
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": "1",
                "transcript": "First sentence.",
            },
            {"type": "conversation.item.input_audio_transcription.text", "item_id": "2", "text": "Second", "stash": ""},
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": "2",
                "transcript": "Second sentence.",
            },
        ]
        stdin_text = audio_line(legacy_commit=True) + audio_line() + '{"type":"finish"}\n'
        code, events, err, sent = self.run_session(stdin_text, messages)
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertFalse(any(p.get("type") == "input_audio_buffer.commit" for p in sent))
        self.assertEqual(
            [e for e in events if e["type"] == "final"],
            [{"type": "final", "text": "First sentence. Second sentence."}],
        )
        self.assertEqual(events[-1], {"type": "closed"})
        self.assertTrue(any(e == {"type": "partial", "text": "First sentence."} for e in events))

    def test_cancel_and_eof_never_emit_final(self) -> None:
        for stdin_text in (audio_line() + '{"type":"cancel"}\n', audio_line()):
            messages: list[dict[str, Any] | None] = [
                {"type": "session.created", "session": {"id": "s1"}},
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": "1",
                    "transcript": "Partial only.",
                },
            ]
            code, events, _, _ = self.run_session(stdin_text, messages)
            self.assertEqual(code, 0)
            self.assertFalse(any(e["type"] == "final" for e in events))
            self.assertEqual(events[-1], {"type": "closed"})

    def test_upstream_error_reports_stderr_without_final(self) -> None:
        messages: list[dict[str, Any] | None] = [
            {"type": "session.created", "session": {"id": "s1"}},
            {"type": "conversation.item.input_audio_transcription.completed", "item_id": "1", "transcript": "First."},
            {"type": "error", "error": {"message": "Upstream failure"}},
        ]
        code, events, err, _ = self.run_session(audio_line() + '{"type":"finish"}\n', messages)
        self.assertEqual(code, self.mod.EXIT_RUNTIME_ERROR)
        self.assertIn("Upstream failure", json.loads(err.strip())["body"])
        self.assertFalse(any(e["type"] == "final" for e in events))


class QwenAudio3StreamingProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = load_provider(
            "resources/providers/bailian/qwen-audio3-streaming/entry.py",
            "test_qwen_audio3_streaming_mod",
        )

    def run_session(
        self,
        stdin_text: str,
        messages: list[dict[str, Any] | None],
        extra_env: dict[str, str] | None = None,
    ) -> tuple[int, list[dict[str, Any]], str]:
        msg_queue: queue.Queue[bytes | None] = queue.Queue()
        for item in messages:
            msg_queue.put(None if item is None else json.dumps(item).encode("utf-8"))

        class FakeWS:
            def send_text(self, text: str) -> None:
                payload = json.loads(text)
                if payload.get("header", {}).get("action") == "finish-task":
                    msg_queue.put(json.dumps({"header": {"event": "task-finished"}}).encode("utf-8"))

            def send_binary(self, payload: bytes) -> None:
                del payload

            def recv_message(self) -> bytes | None:
                return msg_queue.get(timeout=2)

            def close(self) -> None:
                msg_queue.put(None)

        env = {"VINPUT_ASR_API_KEY": "test-key", "VINPUT_ASR_FINISH_GRACE_SECS": "0.5"}
        if extra_env:
            env.update(extra_env)
        out = io.StringIO()
        err = io.StringIO()
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(self.mod, "WebSocketClient", return_value=FakeWS()),
            patch.object(sys, "stdin", io.StringIO(stdin_text)),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            code = self.mod.run()
        events = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
        return code, events, err.getvalue()

    def test_sentence_end_emits_partial_and_single_final_on_finish(self) -> None:
        messages: list[dict[str, Any] | None] = [
            {"header": {"event": "task-started"}},
            {
                "header": {"event": "result-generated"},
                "payload": {"output": {"sentence": {"text": "第一句。", "end_time": 1000}}},
            },
            {
                "header": {"event": "result-generated"},
                "payload": {"output": {"sentence": {"text": "第二句。", "end_time": 2000}}},
            },
        ]
        code, events, err = self.run_session(audio_line(legacy_commit=True) + '{"type":"finish"}\n', messages)
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertEqual(
            [e for e in events if e["type"] == "partial"],
            [
                {"type": "partial", "text": "第一句。"},
                {"type": "partial", "text": "第一句。第二句。"},
            ],
        )
        self.assertEqual(
            [e for e in events if e["type"] == "final"],
            [{"type": "final", "text": "第一句。第二句。"}],
        )
        self.assertEqual(events[-1], {"type": "closed"})

    def test_cancel_and_task_failed_never_emit_final(self) -> None:
        messages: list[dict[str, Any] | None] = [
            {"header": {"event": "task-started"}},
            {
                "header": {"event": "result-generated"},
                "payload": {"output": {"sentence": {"text": "第一句。", "end_time": 1000}}},
            },
        ]
        code, events, _ = self.run_session(audio_line() + '{"type":"cancel"}\n', messages)
        self.assertEqual(code, 0)
        self.assertFalse(any(e["type"] == "final" for e in events))

        fail_messages: list[dict[str, Any] | None] = [
            {"header": {"event": "task-started"}},
            {
                "header": {"event": "result-generated"},
                "payload": {"output": {"sentence": {"text": "第一句。", "end_time": 1000}}},
            },
            {"header": {"event": "task-failed", "error_code": "500", "error_message": "Task failed"}},
        ]
        code, events, err = self.run_session(audio_line() + '{"type":"finish"}\n', fail_messages)
        self.assertEqual(code, self.mod.EXIT_RUNTIME_ERROR)
        self.assertIn("Task failed", json.loads(err.strip())["body"])
        self.assertFalse(any(e["type"] == "final" for e in events))

    def test_token_timestamps_default_off_and_opt_in(self) -> None:
        messages: list[dict[str, Any] | None] = [
            {"header": {"event": "task-started"}},
            {
                "header": {"event": "result-generated"},
                "payload": {
                    "output": {
                        "sentence": {
                            "text": "欢迎使用阿里云。",
                            "end_time": 1700,
                            "words": [
                                {"begin_time": 120, "end_time": 520, "text": "欢迎", "punctuation": ""},
                                {"begin_time": 520, "end_time": 880, "text": "使用", "punctuation": ""},
                                {"begin_time": 880, "end_time": 1700, "text": "阿里云", "punctuation": "。"},
                            ],
                        }
                    }
                },
            },
            {
                "header": {"event": "result-generated"},
                "payload": {
                    "output": {
                        "sentence": {
                            "text": "OK",
                            "end_time": 2100,
                            "words": [{"begin_time": 1800, "end_time": 2100, "text": "OK", "punctuation": ""}],
                        }
                    }
                },
            },
        ]
        stdin = audio_line() + '{"type":"finish"}\n'
        code_off, events_off, _ = self.run_session(stdin, messages)
        self.assertEqual(code_off, 0)
        finals_off = [e for e in events_off if e["type"] == "final"]
        self.assertEqual(finals_off, [{"type": "final", "text": "欢迎使用阿里云。 OK"}])

        code_on, events_on, _ = self.run_session(stdin, messages, extra_env={"VINPUT_ASR_TOKEN_TIMESTAMPS": "true"})
        self.assertEqual(code_on, 0)
        finals_on = [e for e in events_on if e["type"] == "final"]
        self.assertEqual(len(finals_on), 1)
        expected_tokens = [
            {"text": "欢迎", "offset_ms": 120},
            {"text": "使用", "offset_ms": 520},
            {"text": "阿里云", "offset_ms": 880},
            {"text": "。"},
            {"text": " "},
            {"text": "OK", "offset_ms": 1800},
        ]
        self.assertEqual(finals_on[0]["tokens"], expected_tokens)
        self.assertEqual("".join(t["text"] for t in finals_on[0]["tokens"]), finals_on[0]["text"])

        mismatch_messages: list[dict[str, Any] | None] = [
            {"header": {"event": "task-started"}},
            {
                "header": {"event": "result-generated"},
                "payload": {
                    "output": {
                        "sentence": {
                            "text": "123",
                            "end_time": 900,
                            "words": [{"begin_time": 100, "end_time": 900, "text": "一二三", "punctuation": ""}],
                        }
                    }
                },
            },
        ]
        code_mismatch, events_mismatch, _ = self.run_session(
            stdin, mismatch_messages, extra_env={"VINPUT_ASR_TOKEN_TIMESTAMPS": "true"}
        )
        self.assertEqual(code_mismatch, 0)
        self.assertEqual([e for e in events_mismatch if e["type"] == "final"], [{"type": "final", "text": "123"}])

        # Empty/falsy values keep token timestamps disabled; on/1 enable them.
        for falsy in ("", "0", "off", "false"):
            with patch.dict(os.environ, {"VINPUT_ASR_API_KEY": "k", "VINPUT_ASR_TOKEN_TIMESTAMPS": falsy}, clear=True):
                self.assertFalse(self.mod.load_config().token_timestamps)
        for truthy in ("1", "on", "true"):
            with patch.dict(os.environ, {"VINPUT_ASR_API_KEY": "k", "VINPUT_ASR_TOKEN_TIMESTAMPS": truthy}, clear=True):
                self.assertTrue(self.mod.load_config().token_timestamps)


class ElevenLabsStreamingProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = load_provider("resources/providers/elevenlabs/streaming/entry.py", "test_elevenlabs_streaming_mod")

    def run_session(
        self,
        stdin_text: str,
        messages: list[dict[str, Any] | None],
        extra_env: dict[str, str] | None = None,
        on_commit_messages: list[dict[str, Any]] | None = None,
    ) -> tuple[int, list[dict[str, Any]], str, list[dict[str, Any]], list[str]]:
        sent: list[dict[str, Any]] = []
        urls: list[str] = []
        msg_queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
        for item in messages:
            msg_queue.put(item)

        commit_replies = (
            on_commit_messages
            if on_commit_messages is not None
            else [{"message_type": "committed_transcript", "text": "Second part."}]
        )

        class FakeWS:
            def __init__(self, url: str, headers: dict[str, str], timeout: int) -> None:
                del headers, timeout
                urls.append(url)

            def send_json(self, payload: dict[str, Any]) -> None:
                sent.append(payload)
                if payload.get("commit") is True:
                    for reply in commit_replies:
                        msg_queue.put(reply)

            def recv_json(self) -> dict[str, Any] | None:
                return msg_queue.get(timeout=2)

            def close(self) -> None:
                msg_queue.put(None)

        env = {"VINPUT_ASR_API_KEY": "test-key", "VINPUT_ASR_FINISH_GRACE_SECS": "0.5"}
        if extra_env:
            env.update(extra_env)
        out = io.StringIO()
        err = io.StringIO()
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(self.mod, "WebSocketClient", FakeWS),
            patch.object(sys, "stdin", io.StringIO(stdin_text)),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            code = self.mod.run()
        events = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
        return code, events, err.getvalue(), sent, urls

    def test_committed_transcripts_emit_partial_and_single_final_on_finish(self) -> None:
        messages: list[dict[str, Any] | None] = [
            {"message_type": "session_started", "session_id": "el-1"},
            {"message_type": "partial_transcript", "text": "First"},
            {
                "message_type": "committed_transcript_with_timestamps",
                "text": "First part.",
                "words": [{"text": "First"}],
            },
        ]
        code, events, err, sent, urls = self.run_session(
            audio_line(legacy_commit=True) + '{"type":"finish"}\n', messages
        )
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertEqual(len(urls), 1)
        self.assertNotIn("include_timestamps", urls[0])
        self.assertEqual([p["commit"] for p in sent], [False, True])
        self.assertFalse(any(e["type"] == "final_timestamps" for e in events))
        self.assertEqual(
            [e for e in events if e["type"] == "partial"],
            [
                {"type": "partial", "text": "First"},
                {"type": "partial", "text": "First part."},
                {"type": "partial", "text": "First part. Second part."},
            ],
        )
        self.assertEqual(
            [e for e in events if e["type"] == "final"],
            [{"type": "final", "text": "First part. Second part."}],
        )
        self.assertEqual(events[-1], {"type": "closed"})

    def test_opt_in_token_timestamps_deduplicates_and_awaits_timed_commit(self) -> None:
        messages: list[dict[str, Any] | None] = [
            {"message_type": "session_started", "session_id": "el-1"},
            {"message_type": "committed_transcript", "text": "Hello world."},
            {
                "message_type": "committed_transcript_with_timestamps",
                "text": "Hello world.",
                "words": [
                    {"text": "Hello", "start": 0.0, "end": 0.32, "type": "word"},
                    {"text": " ", "start": 0.32, "end": 0.35, "type": "spacing"},
                    {"text": "world.", "start": 0.40, "end": 0.72, "type": "word"},
                ],
            },
        ]
        commit_replies = [
            {"message_type": "committed_transcript", "text": "Next."},
            {
                "message_type": "committed_transcript_with_timestamps",
                "text": "Next.",
                "words": [{"text": "Next.", "start": 1.05, "end": 1.40, "type": "word"}],
            },
        ]
        code, events, err, _, urls = self.run_session(
            audio_line() + '{"type":"finish"}\n',
            messages,
            extra_env={"VINPUT_ASR_TOKEN_TIMESTAMPS": "true"},
            on_commit_messages=commit_replies,
        )
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertIn("include_timestamps=true", urls[0])
        finals = [e for e in events if e["type"] == "final"]
        self.assertEqual(len(finals), 1)
        self.assertEqual(finals[0]["text"], "Hello world. Next.")
        self.assertEqual(
            finals[0]["tokens"],
            [
                {"text": "Hello", "offset_ms": 0},
                {"text": " "},
                {"text": "world.", "offset_ms": 400},
                {"text": " "},
                {"text": "Next.", "offset_ms": 1050},
            ],
        )
        self.assertEqual("".join(t["text"] for t in finals[0]["tokens"]), finals[0]["text"])

        # Alias VINPUT_ASR_INCLUDE_TIMESTAMPS=true is honored; explicit VINPUT_ASR_TOKEN_TIMESTAMPS=false overrides.
        for truthy in ("true", "1", "on", "ON", "yes"):
            with patch.dict(os.environ, {"VINPUT_ASR_TOKEN_TIMESTAMPS": truthy}, clear=True):
                self.assertIn("include_timestamps=true", self.mod.build_url())
        for falsy in ("false", "0", "off", "OFF", "no", "", "   "):
            with patch.dict(os.environ, {"VINPUT_ASR_TOKEN_TIMESTAMPS": falsy}, clear=True):
                self.assertNotIn("include_timestamps", self.mod.build_url())
            with patch.dict(os.environ, {"VINPUT_ASR_INCLUDE_TIMESTAMPS": falsy}, clear=True):
                self.assertNotIn("include_timestamps", self.mod.build_url())
        with patch.dict(os.environ, {"VINPUT_ASR_INCLUDE_TIMESTAMPS": "on"}, clear=True):
            self.assertIn("include_timestamps=true", self.mod.build_url())
        with patch.dict(
            os.environ,
            {"VINPUT_ASR_INCLUDE_TIMESTAMPS": "true", "VINPUT_ASR_TOKEN_TIMESTAMPS": "off"},
            clear=True,
        ):
            self.assertNotIn("include_timestamps", self.mod.build_url())

    def test_opt_in_token_timestamps_grace_timeout_falls_back_to_plain_final(self) -> None:
        messages: list[dict[str, Any] | None] = [{"message_type": "session_started", "session_id": "el-1"}]
        commit_replies = [{"message_type": "committed_transcript", "text": "Only plain."}]
        code, events, err, _, _ = self.run_session(
            audio_line() + '{"type":"finish"}\n',
            messages,
            extra_env={"VINPUT_ASR_TOKEN_TIMESTAMPS": "true", "VINPUT_ASR_FINISH_GRACE_SECS": "0.1"},
            on_commit_messages=commit_replies,
        )
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertEqual([e for e in events if e["type"] == "final"], [{"type": "final", "text": "Only plain."}])

    def test_cancel_and_error_never_emit_final(self) -> None:
        messages: list[dict[str, Any] | None] = [
            {"message_type": "session_started", "session_id": "el-1"},
            {"message_type": "committed_transcript", "text": "First part."},
        ]
        code, events, _, _, _ = self.run_session(audio_line() + '{"type":"cancel"}\n', messages)
        self.assertEqual(code, 0)
        self.assertFalse(any(e["type"] == "final" for e in events))

        err_messages: list[dict[str, Any] | None] = [
            {"message_type": "session_started", "session_id": "el-1"},
            {"message_type": "committed_transcript", "text": "First part."},
            {"message_type": "scribe_error", "error": "Quota exceeded"},
        ]
        code, events, err, _, _ = self.run_session(audio_line() + '{"type":"finish"}\n', err_messages)
        self.assertEqual(code, self.mod.EXIT_RUNTIME_ERROR)
        self.assertIn("Quota exceeded", json.loads(err.strip())["body"])
        self.assertFalse(any(e["type"] == "final" for e in events))


class SonioxStreamingProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = load_provider("resources/providers/soniox/streaming/entry.py", "test_soniox_streaming_mod")

    def run_session(
        self,
        stdin_text: str,
        messages: list[dict[str, Any] | None],
        extra_env: dict[str, str] | None = None,
        finish_reply: dict[str, Any] | None = None,
    ) -> tuple[int, list[dict[str, Any]], str, list[dict[str, Any]], list[bool]]:
        sent_json: list[dict[str, Any]] = []
        end_of_stream: list[bool] = []
        msg_queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
        for item in messages:
            msg_queue.put(item)

        final_msg = finish_reply or {
            "tokens": [{"text": "world", "is_final": True, "start_ms": 420}, {"text": "<end>", "is_final": True}],
            "finished": True,
        }

        class FakeWS:
            def disable_read_timeout(self) -> None:
                pass

            def send_json(self, payload: dict[str, Any]) -> None:
                sent_json.append(payload)

            def send_binary(self, payload: bytes) -> None:
                del payload

            def send_end_of_stream(self) -> None:
                end_of_stream.append(True)
                msg_queue.put(final_msg)

            def recv_json(self) -> dict[str, Any] | None:
                return msg_queue.get(timeout=2)

            def close(self) -> None:
                msg_queue.put(None)

        env = {"VINPUT_ASR_API_KEY": "test-key", "VINPUT_ASR_FINISH_GRACE_SECS": "0.5"}
        if extra_env:
            env.update(extra_env)
        out = io.StringIO()
        err = io.StringIO()
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(self.mod, "WebSocketClient", return_value=FakeWS()),
            patch.object(sys, "stdin", io.StringIO(stdin_text)),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            code = self.mod.run()
        events = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
        return code, events, err.getvalue(), sent_json, end_of_stream

    def test_final_tokens_emit_partial_and_single_final_on_finish(self) -> None:
        messages: list[dict[str, Any] | None] = [
            {
                "tokens": [
                    {"text": "hello", "is_final": True},
                    {"text": "<fin>", "is_final": True},
                    {"text": "wor", "is_final": False},
                ]
            },
        ]
        code, events, err, sent_json, end_of_stream = self.run_session(
            audio_line(legacy_commit=True) + '{"type":"finish"}\n',
            messages,
        )
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertEqual(end_of_stream, [True])
        self.assertFalse(any(p.get("type") == "finalize" for p in sent_json))
        self.assertEqual(
            [e for e in events if e["type"] == "partial"],
            [
                {"type": "partial", "text": "hello wor"},
                {"type": "partial", "text": "hello world"},
            ],
        )
        self.assertEqual(
            [e for e in events if e["type"] == "final"],
            [{"type": "final", "text": "hello world"}],
        )
        self.assertEqual(events[-1], {"type": "closed"})

    def test_cancel_and_error_never_emit_final(self) -> None:
        messages: list[dict[str, Any] | None] = [
            {"tokens": [{"text": "hello", "is_final": True}]},
        ]
        code, events, _, _, _ = self.run_session(audio_line() + '{"type":"cancel"}\n', messages)
        self.assertEqual(code, 0)
        self.assertFalse(any(e["type"] == "final" for e in events))

        err_messages: list[dict[str, Any] | None] = [
            {"tokens": [{"text": "hello", "is_final": True}]},
            {"error_code": 401, "error_message": "Invalid Soniox key"},
        ]
        code, events, err, _, _ = self.run_session(audio_line() + '{"type":"finish"}\n', err_messages)
        self.assertEqual(code, self.mod.EXIT_RUNTIME_ERROR)
        self.assertIn("Invalid Soniox key", json.loads(err.strip())["body"])
        self.assertFalse(any(e["type"] == "final" for e in events))

    def test_token_timestamps_default_off_and_opt_in(self) -> None:
        messages: list[dict[str, Any] | None] = [
            {
                "tokens": [
                    {"text": "hello", "is_final": True, "start_ms": 100},
                    {"text": "translated", "is_final": True, "start_ms": 200, "translation_status": "translation"},
                ]
            },
        ]
        stdin = audio_line() + '{"type":"finish"}\n'
        code_off, events_off, _, _, _ = self.run_session(stdin, messages)
        self.assertEqual(code_off, 0)
        self.assertEqual(
            [e for e in events_off if e["type"] == "final"],
            [{"type": "final", "text": "hello translated world"}],
        )

        code_on, events_on, _, _, _ = self.run_session(
            stdin, messages, extra_env={"VINPUT_ASR_TOKEN_TIMESTAMPS": "true"}
        )
        self.assertEqual(code_on, 0)
        finals = [e for e in events_on if e["type"] == "final"]
        self.assertEqual(len(finals), 1)
        self.assertEqual(
            finals[0]["tokens"],
            [
                {"text": "hello", "offset_ms": 100},
                {"text": " "},
                {"text": "translated"},
                {"text": " "},
                {"text": "world", "offset_ms": 420},
            ],
        )
        self.assertEqual("".join(t["text"] for t in finals[0]["tokens"]), finals[0]["text"])


class DoubaoStreamingProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = load_provider("resources/providers/doubao/streaming/entry.py", "test_doubao_streaming_mod")

    def _build_server_packet(self, payload: dict[str, Any], *, final: bool) -> bytes:
        import gzip
        import struct

        compressed = gzip.compress(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        flags = 0x3 if final else 0x1
        header = self.mod.pack_protocol_header(
            self.mod.MESSAGE_TYPE_FULL_SERVER_RESPONSE,
            flags,
            self.mod.SERIALIZATION_JSON,
            self.mod.COMPRESSION_GZIP,
        )
        return header + struct.pack("!iI", -1 if final else 1, len(compressed)) + compressed

    def test_show_utterances_request_wiring(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            req = self.mod.build_request_payload("bigmodel", "u1")["request"]
            self.assertNotIn("show_utterances", req)
        with patch.dict(os.environ, {"VINPUT_ASR_TOKEN_TIMESTAMPS": "true"}, clear=True):
            req = self.mod.build_request_payload("bigmodel", "u1")["request"]
            self.assertTrue(req.get("show_utterances"))
        with patch.dict(
            os.environ,
            {"VINPUT_ASR_TOKEN_TIMESTAMPS": "true", "VINPUT_ASR_SHOW_UTTERANCES": "false"},
            clear=True,
        ):
            req = self.mod.build_request_payload("bigmodel", "u1")["request"]
            self.assertFalse(req.get("show_utterances"))

    def test_token_timestamps_default_off_and_opt_in_alignment(self) -> None:
        final_payload = {
            "audio_info": {"duration": 2200},
            "result": {
                "text": "您好，我是您的 AI 助手。",
                "utterances": [
                    {
                        "definite": True,
                        "start_time": 280,
                        "end_time": 2000,
                        "text": "您好，我是您的 AI 助手。",
                        "words": [
                            {"text": "您", "start_time": 280, "end_time": 360},
                            {"text": "好", "start_time": 360, "end_time": 680},
                            {"text": "我", "start_time": 680, "end_time": 880},
                            {"text": "是", "start_time": 880, "end_time": 1040},
                            {"text": "您", "start_time": 1040, "end_time": 1160},
                            {"text": "的", "start_time": 1160, "end_time": 1320},
                            {"text": "AI", "start_time": 1360, "end_time": 1520},
                            {"text": "助", "start_time": 1600, "end_time": 1800},
                            {"text": "手", "start_time": 1800, "end_time": 2000},
                        ],
                    }
                ],
            },
        }
        packet = self._build_server_packet(final_payload, final=True)
        mod = self.mod

        def run_once(extra_env: dict[str, str] | None = None) -> tuple[int, list[dict[str, Any]]]:
            msg_queue: queue.Queue[tuple[int, bytes] | None] = queue.Queue()

            class FakeWS:
                def __init__(self, url: str, headers: dict[str, str], timeout: int) -> None:
                    del url, headers, timeout
                    self.response_headers: dict[str, str] = {}

                def send_binary(self, payload: bytes) -> None:
                    if len(payload) >= 2 and (payload[1] & 0x0F) == mod.FLAGS_LAST_PACKET:
                        msg_queue.put((0x2, packet))

                def recv_message(self) -> tuple[int, bytes] | None:
                    return msg_queue.get(timeout=2)

                def close(self) -> None:
                    msg_queue.put(None)

            env = {
                "VINPUT_ASR_APP_ID": "app",
                "VINPUT_ASR_ACCESS_TOKEN": "tok",
                "VINPUT_ASR_FINISH_GRACE_SECS": "0.5",
            }
            if extra_env:
                env.update(extra_env)
            out = io.StringIO()
            err = io.StringIO()
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(self.mod, "WebSocketClient", FakeWS),
                patch.object(sys, "stdin", io.StringIO(audio_line() + '{"type":"finish"}\n')),
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(err),
            ):
                code = self.mod.run()
            self.assertEqual(err.getvalue(), "")
            return code, [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]

        code_off, events_off = run_once()
        self.assertEqual(code_off, 0)
        self.assertEqual(
            [e for e in events_off if e["type"] == "final"],
            [{"type": "final", "text": "您好，我是您的 AI 助手。"}],
        )

        code_on, events_on = run_once({"VINPUT_ASR_TOKEN_TIMESTAMPS": "true"})
        self.assertEqual(code_on, 0)
        finals = [e for e in events_on if e["type"] == "final"]
        self.assertEqual(len(finals), 1)
        self.assertEqual(
            finals[0]["tokens"],
            [
                {"text": "您", "offset_ms": 280},
                {"text": "好", "offset_ms": 360},
                {"text": "，"},
                {"text": "我", "offset_ms": 680},
                {"text": "是", "offset_ms": 880},
                {"text": "您", "offset_ms": 1040},
                {"text": "的", "offset_ms": 1160},
                {"text": " "},
                {"text": "AI", "offset_ms": 1360},
                {"text": " "},
                {"text": "助", "offset_ms": 1600},
                {"text": "手", "offset_ms": 1800},
                {"text": "。"},
            ],
        )
        self.assertEqual("".join(t["text"] for t in finals[0]["tokens"]), finals[0]["text"])
        self.assertIsNone(self.mod.align_word_tokens("123", [{"text": "一二三", "start_time": 100}]))


class RegistryTokenTimestampMetadataTests(unittest.TestCase):
    def test_providers_and_models_declare_expected_supports_token_timestamps(self) -> None:
        providers = json.loads((ROOT / "registry/providers.json").read_text(encoding="utf-8"))["items"]
        supported_providers = {item["id"] for item in providers if item["supports_token_timestamps"]}
        self.assertEqual(
            supported_providers,
            {
                "provider.soniox.streaming",
                "provider.bailian.qwen-audio3-streaming",
                "provider.doubao.streaming",
                "provider.elevenlabs.streaming",
            },
        )

        models = json.loads((ROOT / "registry/models.json").read_text(encoding="utf-8"))["items"]
        supported_models = {item["id"] for item in models if item["vinput_model"]["supports_token_timestamps"]}
        self.assertEqual(
            supported_models,
            {
                "model.sherpa-onnx.x-asr-zipformer-transducer-zh-en-punct-int8",
                "model.sherpa-onnx.x-asr-960ms-streaming-zipformer-transducer-zh-en-punct-int8",
                "model.sherpa-onnx.sense-voice-zh-en-ja-ko-yue-int8",
                "model.sherpa-onnx.streaming-zipformer-small-ctc-zh-int8",
            },
        )


class VllmStreamingProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = load_provider("resources/providers/vllm/streaming/entry.py", "test_vllm_streaming_mod")

    def test_legacy_commit_ignored_and_single_final_on_finish(self) -> None:
        sent: list[dict[str, Any]] = []
        msg_queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
        msg_queue.put({"type": "session.created"})

        class FakeWS:
            def send_json(self, payload: dict[str, Any]) -> None:
                sent.append(payload)
                if payload.get("type") == "input_audio_buffer.commit" and payload.get("final") is True:
                    msg_queue.put(
                        {
                            "type": "transcription.delta",
                            "delta": "<|startoftranscript|><|zh|><|transcribe|><|notimestamps|>你好",
                        }
                    )
                    msg_queue.put(
                        {
                            "type": "transcription.done",
                            "text": "<|startoftranscript|><|zh|><|transcribe|><|notimestamps|>你好世界",
                        }
                    )
                    threading.Timer(0.05, msg_queue.put, args=[None]).start()

            def recv_json(self) -> dict[str, Any] | None:
                return msg_queue.get(timeout=2)

            def close(self) -> None:
                msg_queue.put(None)

        out = io.StringIO()
        err = io.StringIO()
        with (
            patch.dict(os.environ, {"VINPUT_ASR_FINISH_GRACE_SECS": "0.5"}, clear=True),
            patch.object(self.mod, "WebSocketClient", return_value=FakeWS()),
            patch.object(sys, "stdin", io.StringIO(audio_line(legacy_commit=True) + '{"type":"finish"}\n')),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            code = self.mod.run()
        events = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
        self.assertEqual(code, 0)
        self.assertEqual(err.getvalue(), "")
        final_commits = [p for p in sent if p.get("type") == "input_audio_buffer.commit" and p.get("final") is True]
        self.assertEqual(len(final_commits), 1)
        self.assertEqual([e for e in events if e["type"] == "final"], [{"type": "final", "text": "你好世界"}])
        self.assertEqual(events[-1], {"type": "closed"})


if __name__ == "__main__":
    unittest.main()
