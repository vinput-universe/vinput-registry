# providers.doubao.streaming

Cloud ASR provider script for the official Volcengine OpenSpeech bigmodel
streaming ASR API.

## Seed-ASR 2.5 (opt-in)

Keep the existing app ID, access token and matching Seed-ASR resource ID.
Unset `VINPUT_ASR_URL` and set `VINPUT_ASR_MODEL=seed-asr-realtime-2.5-261225`
to select the official `/api/v3/speech-to-text/realtime` JSON protocol.
Remove this model override to return to the binary protocol.

- `VINPUT_ASR_REALTIME_MODE=transcribe` (default): standard transcription.
- `VINPUT_ASR_REALTIME_MODE=smart`: allow spoken corrections to replace text
  within an editing window. This can change previously displayed words.

Realtime uses `high` delay and server VAD (`VINPUT_ASR_END_WINDOW_SIZE`,
800 ms by default). It waits for `session.closed` before emitting the final
text (`VINPUT_ASR_FINISH_GRACE_SECS` defaults to 8 seconds in this mode);
if that wait times out after `finish`, the latest recognized text is emitted
as a fallback final instead of being dropped.
Binary request options, including request JSON overrides, and token
timestamps do not apply in Realtime mode.

[Realtime guide](https://docs.volcengine.com/docs/doubao-voice/realtime-voice-access-guide?lang=zh)
· [Mode examples](https://docs.volcengine.com/docs/doubao-voice/real-time-speech-recognition-best-practice?lang=zh)

## Entry

- `entry.py`

## Runtime

- command: `python3`
- input: JSONL via stdin
- output: JSONL via stdout
- diagnostics: stderr only
- dependencies: Python standard library only

## Input Protocol

- `{"type":"audio","audio_base64":"..."}`
- `{"type":"finish"}`
- `{"type":"cancel"}`

`audio_base64` must contain mono `S16_LE` PCM at `16000 Hz`.

## Output Protocol

- `{"type":"session_started","session_id":"..."}`
- `{"type":"partial","text":"..."}`
- `{"type":"final","text":"..."}`
- `{"type":"closed"}`

Errors are written to stderr as JSONL desktop notifications.

## Environment Variables

- `VINPUT_ASR_APP_ID` required
  App key sent as `X-Api-App-Key`.
- `VINPUT_ASR_ACCESS_TOKEN` required
  Access key sent as `X-Api-Access-Key`.
- `VINPUT_ASR_API_KEY` optional
  Compatibility shortcut in `app_id:access_key` form. Used only when the two
  fields above are not both present.
- `VINPUT_ASR_URL` optional
  Full websocket URL. Defaults to
  `wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async`.
- `VINPUT_ASR_RESOURCE_ID` optional
  Official OpenSpeech resource id. Defaults to `volc.seedasr.sauc.duration`.
  Common values:
  `volc.bigasr.sauc.duration`, `volc.bigasr.sauc.concurrent`,
  `volc.seedasr.sauc.duration`, `volc.seedasr.sauc.concurrent`.
  If this does not match the service you activated, websocket upgrade may fail
  with `403 Forbidden`.
- `VINPUT_ASR_MODEL` optional
  Selects Realtime as described above, otherwise `request.model_name`. Defaults to `bigmodel`.
- `VINPUT_ASR_USER_ID` optional
  Forwarded as `user.uid`. Defaults to `VINPUT_ASR_APP_ID`.
- `VINPUT_ASR_LANGUAGE` optional
  Forwarded as `audio.language`. This is mainly useful when overriding the URL
  to the `bigmodel_nostream` path.
- `VINPUT_ASR_REQUEST_JSON` optional
  JSON object merged into the upstream `request` payload. Use this for advanced
  official parameters such as `corpus`, `enable_poi_fc`, or
  `enable_music_fc`.
- `VINPUT_ASR_ENABLE_NONSTREAM` optional
  Enables the official second-pass nonstream recognition mode.
- `VINPUT_ASR_ENABLE_ITN` optional
  Forwards `request.enable_itn`.
- `VINPUT_ASR_ENABLE_PUNC` optional
  Forwards `request.enable_punc`.
- `VINPUT_ASR_ENABLE_DDC` optional
  Forwards `request.enable_ddc`.
- `VINPUT_ASR_RESULT_TYPE` optional
  Forwards `request.result_type`. Accepts `full`, `single`, `0`, or `1`.
- `VINPUT_ASR_SHOW_UTTERANCES` optional
  Requests utterance timing data from the upstream API.
- `VINPUT_ASR_TOKEN_TIMESTAMPS` optional
  Set to `true` to request utterance word timestamps (`show_utterances=true`
  unless `VINPUT_ASR_SHOW_UTTERANCES=false`) and include aligned `tokens[]`
  with `offset_ms` on the `final` event. Defaults to `false`.
- `VINPUT_ASR_END_WINDOW_SIZE` optional
  Forwards `request.end_window_size`.
- `VINPUT_ASR_VAD_SEGMENT_DURATION` optional
  Forwards `request.vad_segment_duration`.
- `VINPUT_ASR_FORCE_TO_SPEECH_TIME` optional
  Forwards `request.force_to_speech_time`.
- `VINPUT_ASR_TIMEOUT` optional
  Network timeout in seconds.
- `VINPUT_ASR_FINISH_GRACE_SECS` optional
  Extra wait time after `finish` before closing the websocket.

## Notes

- This resource is intended to be materialized into local config and executed locally.
- Configuration guidance for users should be derived from the env list above.
- The legacy bigmodel connection uses the official OpenSpeech binary websocket
  protocol, not the edge AI Gateway realtime event API. Seed-ASR 2.5 Realtime
  uses the official `/api/v3/speech-to-text/realtime` JSON protocol.
