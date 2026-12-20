# VoiceAgent command reference

Complete [setup](setup.md) first.

## Interactive launcher
Launch the interactive `↑`/`↓` arrow-key menu:
```bash
uv run python scripts/run_agent.py
```

- **Option 1 (`Live Voice Agent`)** — Highlighted initially; starts full-duplex spoken conversation with startup `[1/4]–[4/4]` model pre-warming. Speak naturally through headphones or built-in speakers (hardware AEC is enabled by default).
- **Option 2 (`Audio File Transcription`)** — Press `↓` then `Enter`:
  - Press `Enter` on an empty prompt to open the native **macOS Finder** audio picker (`osascript`, with `tkinter` fallback), **or** drag-and-drop / paste any audio file path, **or** type `'back'`/`'cancel'`.
  - After progressive `[MM:SS / MM:SS]` transcription completes (or partial capture on `Ctrl+C`), formatted output and telemetry print to the terminal and ask `Save transcript to .txt file? [y/N]:` followed by `Index transcript for Voice Q&A? [y/N]:` before looping back to the launcher menu (switching directly to **Live Voice Agent** carries over an indexed recording).

### Direct CLI Shortcuts
```bash
# Bypass the menu and start Live Voice Agent directly
uv run python scripts/run_agent.py --live

# Live Voice Agent with wake-word gating, Push-to-Talk, or tools disabled
uv run python scripts/run_agent.py --live --wake-word "hey agent"
uv run python scripts/run_agent.py --live --ptt
uv run python scripts/run_agent.py --live --no-tools

# Open the file picker / drag-and-drop prompt directly
uv run python scripts/run_agent.py --transcribe

# Transcribe a specific file directly, optionally exporting subtitles, cleaning disfluencies, or summarizing
uv run python scripts/run_agent.py --transcribe "/path/to/recording.m4a"
uv run python scripts/run_agent.py --transcribe "/path/to/recording.m4a" --format srt --clean-disfluencies --summarize --no-save-prompt
uv run python scripts/transcribe_file.py "/path/to/recording.m4a" --no-save-prompt

# Talk to your recordings: ground Live Voice Agent in the latest indexed transcript or a specific KB/transcript file
uv run python scripts/run_agent.py --live --use-last-transcript
uv run python scripts/run_agent.py --live --kb "transcripts/meeting_transcript.txt"

# Inspect or search the local SQLite transcript index directly
uv run python scripts/transcript_rag.py --list
uv run python scripts/transcript_rag.py --search "echo cancellation"
```

### Graceful Shutdown & Resource Cleanup
- **Spoken Exit (Live Mode):** Say *"exit"*, *"quit"*, *"bye"*, or *"goodbye"* (tolerant of leading filler like *"Okay, done, exit"*, while ignoring negations such as *"Don't exit"*).
- **Keyboard Interrupt / Inactivity:** Press `Ctrl+C` at any prompt or allow the `--listen-timeout-sec` (`20.0 s` default) inactivity timer to expire. `VoiceAgentCoordinator` closes the persistent `AudioBackend`, shuts down active `TimerManager` daemon threads, and terminates any auto-started `whisper-server` process via `atexit`.
- **Releasing Resident Ollama Memory:** If you started `ollama serve` separately (or Ollama's background app kept the model pinned across `keep_alive: 10m`), unload just the model with:
  ```bash
  ollama stop qwen3:4b-instruct
  ```

### Reading live timings

The scorecard tracks endpoint delay, transcription, first model text and first synthesized audio. These stages can overlap. Live playback timing is a software estimate. A microphone or independent recorder is needed to measure physical onset.

## Command-Line Configuration

The coordinator supports granular tuning via flags:

```bash
uv run --frozen python scripts/run_agent.py --help
```

| Flag | Default | Description |
|---|---|---|
| `--piper-model PATH` | `models/piper/cori-med.onnx` | Reply voice with matching adjacent JSON configuration. |
| `--live` | `False` | Bypass the interactive launcher menu and start Live Voice Agent directly. |
| `--transcribe [PATH]` | `None` | Bypass the menu and transcribe `PATH` directly (or open Finder/path prompt if `PATH` omitted). |
| `--no-save-prompt` | `False` | Print file transcript + telemetry in terminal without prompting to save or index for Voice Q&A. |
| `--format` | `txt` | Transcript display/export format (`txt`, `srt`, or `vtt`) for audio file transcription. |
| `--clean-disfluencies` | `False` | Apply deterministic `DisfluencyParser` self-correction cleanup across transcribed file chunks. |
| `--summarize` | `False` | Generate an opt-in local Qwen summary alongside the file transcript (saved as companion `_summary.txt` on `.srt`/`.vtt`). |
| `--kb` | `None` | Ground Live Voice Agent turns in an indexed recording name, transcript `.txt`/`.md`/`.srt`/`.vtt`, or SQLite `.index.db`. |
| `--use-last-transcript` | `False` | Ground Live Voice Agent in the most recently indexed recording from `transcripts/.index.db`. |
| `--no-warm-llm` | `False` | Skip `[4/4]` Ollama startup auto-start and system-prompt KV cache pre-warming. |
| `--silence-ms` | `800.0` | Base silence duration (ms) to declare turn completion. |
| `--dynamic-endpointing` / `--no-dynamic-endpointing` | `True` | Fast 288ms turn prediction on complete clauses. |
| `--stream-tts` / `--no-stream-tts` | `True` | Pipelined sentence-chunked streaming TTS. |
| `--phrase-tts` / `--no-phrase-tts` | `True` | Split the first phrase at early punctuation or a word boundary (`TextChunker`). |
| `--stream-stt` / `--no-stream-stt` | `True` | Overlapped chunked speech-to-text recognition. |
| `--barge-in` / `--no-barge-in` | `True` | Live full-duplex interruption listening during playback. |
| `--interruption-watermark-ms` | `96.0` | Pre-playback speech threshold in ms. A non-default value also overrides the active barge-in threshold. |
| `--ducking` / `--no-ducking` | `True` | Begin lowering volume after one detected speech frame (32 ms) during playback. CoreAudio VPIO also attenuates queued audio. Other backends apply gain to future writes. |
| `--ducking-gain` | `0.25` | Playback volume multiplier while ducked (0.25 = 25% gain). |
| `--interruption-threshold` | `0.62` | Silero VAD probability threshold for barge-in detection during playback. |
| `--barge-in-watermark-ms` | `650.0` | Base sustained speech threshold in ms, rounded to 32 ms frames. A recognized acknowledgement can extend it by 320 ms. |
| `--max-history-turns` | `3` | Maximum conversation turns retained in working memory. |
| `--listen-timeout-sec` | `20.0` | Inactivity timeout (seconds) before ending an idle listening loop. |
| `--lexical-backchannel` / `--no-lexical-backchannel` | `True` | Micro-STT burst classification for continuers vs aborts. |
| `--anchor-word-count` | `3` | Words to rewind during conversational overlap resumption. |
| `--disfluency-mode` | `normalize` | Resolution mode: `normalize` (Mode A), `steering` (Mode B), `hybrid`, or `off`. |
| `--force-webrtc` | `False` | Force cross-platform WebRTC AEC3 + `miniaudio` backend instead of macOS CoreAudio VPIO. |
| `--persistent-audio` / `--no-persistent-audio` | `True` | Keep one initialized `AudioBackend` stream running across all conversational turns. |
| `--ambient-calibration` / `--no-ambient-calibration` | `True` | Measure ~300 ms room baseline at session start for adaptive RMS noise-floor gating. |
| `--min-rms` | `None` | Explicit minimum RMS energy floor gate alongside VAD (skips startup calibration). |
| `--wake-word` | `None` | Optional wake phrase (e.g., `"hey agent"`) gating idle listening before LLM turns. |
| `--ptt` | `False` | Enable `Space`/`Enter` Push-to-Talk activation instead of continuous idle listening. |
| `--tools` / `--no-tools` | `True` | Enable allowlisted local utility tools, background timers, and confirmation-gated macOS actions. |
| `--verbose`, `-v` | `False` | Display raw token metrics, chunk logs, and debug frames. |
| `--pre-roll-ms` | `300` | Audio retained before speech detection, in milliseconds. |
| `--ducking-ramp-ms` | `50` | Time to lower the volume, in milliseconds. |
| `--unducking-ramp-ms` | `100` | Time to restore the volume, in milliseconds. |
| `--inject-delay-ms` | `0` | Add a known delay to check timing instrumentation. |
| `--test-menu` | `False` | Run launcher and activation checks. |
