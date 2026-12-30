"""Doubao Realtime JSON protocol tests; no network or credentials required."""

import contextlib
import io
import json
import os
import queue
import sys
import unittest
from unittest.mock import patch

from resources.providers.doubao.streaming import entry as api

MODEL = "seed-asr-realtime-2.5-261225"


class RealtimeTest(unittest.TestCase):
    def config(self, **values):
        with patch.dict(os.environ, {"VINPUT_ASR_API_KEY": "app:key", **values}, clear=True):
            return api.load_config()

    def test_opt_in(self):
        self.assertEqual(self.config().url, api.DEFAULT_URL)
        cfg = self.config(VINPUT_ASR_MODEL=MODEL)
        self.assertTrue(cfg.url.endswith("/speech-to-text/realtime"))
        self.assertEqual(cfg.request_payload["session"]["audio"]["input"]["transcription"]["model"], MODEL)
        self.assertEqual(cfg.request_payload["extension"]["request"]["mode"], "transcribe")

    def test_session(self):
        with patch.object(api, "WebSocketClient") as ws, contextlib.redirect_stdout(io.StringIO()) as out:
            client = ws.return_value
            client.response_headers = {}
            client.recv_message.return_value = (1, b'{"type":"session.created","session":{"id":"test"}}')
            api.connect(self.config(VINPUT_ASR_MODEL=MODEL, VINPUT_ASR_REALTIME_MODE="smart"))
            self.addCleanup(api.cleanup)
            api.on_audio_chunk(bytes(3400))
            api.on_finish()
            api.on_finish()
            self.assertEqual(
                [c.args[0] for c in client.send_event.call_args_list],
                ["session.create", "input_audio_buffer.append", "input_audio_buffer.append", "session.close"],
            )

            def event(kind, **kw):
                api.on_upstream_message(json.dumps(dict(type=kind, **kw)))

            base = "conversation.item.input_audio_transcription."
            event(base + "partial", item_id="a", partial_transcript="周")
            event(base + "completed", item_id="a", transcript="周一")
            event(base + "completed", item_id="b", transcript="周一")
            self.assertEqual(api._STATE.latest_partial_text, "周一周一")
            event("conversation.transcript_edit.completed", source_item_ids=["a"], text="周三")
            event("conversation.transcript_edit.completed", source_item_ids=["a", "b"], text="周四")
            self.assertEqual(api._STATE.latest_partial_text, "周四")
            self.assertFalse(api._STATE.final_received)
            event("session.closed")
            self.assertTrue(api._STATE.final_received)
            self.assertIn("partial", out.getvalue())

    def test_error(self):
        with self.assertRaises(api.ConfigError):
            self.config(VINPUT_ASR_MODEL=MODEL, VINPUT_ASR_REALTIME_MODE="invalid")
        with patch.object(api, "WebSocketClient") as ws:
            ws.return_value.recv_message.return_value = (
                1,
                b'{"type":"session.failed","error":{"code":"model_not_found"}}',
            )
            self.addCleanup(api.cleanup)
            with self.assertRaisesRegex(RuntimeError, "model_not_found"):
                api.connect(self.config(VINPUT_ASR_MODEL=MODEL))

    def test_finish_timeout_emits_latest_partial_as_fallback_final(self):
        # Release the mocked reader when cleanup closes the socket.
        messages = queue.Queue()
        messages.put((1, b'{"type":"session.created","session":{"id":"test"}}'))
        messages.put(
            (
                1,
                json.dumps(
                    {
                        "type": "conversation.item.input_audio_transcription.completed",
                        "item_id": "a",
                        "transcript": "保留这句",
                    },
                    ensure_ascii=False,
                ).encode("utf-8"),
            )
        )

        class FakeWebSocketClient:
            def __init__(self, url, headers, timeout):
                del url, headers, timeout
                self.response_headers = {}

            def send_event(self, kind, **fields):
                del kind, fields

            def close(self):
                messages.put(None)

            def recv_message(self):
                return messages.get(timeout=2)

        out = io.StringIO()
        err = io.StringIO()
        env = {
            "VINPUT_ASR_API_KEY": "app:key",
            "VINPUT_ASR_MODEL": MODEL,
            "VINPUT_ASR_FINISH_GRACE_SECS": "0.05",
        }
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(api, "WebSocketClient", FakeWebSocketClient),
            patch.object(sys, "stdin", io.StringIO('{"type":"finish"}\n')),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            code = api.run()
        events = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(code, 0)
        self.assertEqual(err.getvalue(), "")
        self.assertIn({"type": "final", "text": "保留这句"}, events)
        self.assertEqual(events[-1], {"type": "closed"})
