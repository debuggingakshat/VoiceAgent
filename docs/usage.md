# VoiceAgent command reference

Complete [setup](setup.md) first.

## Interactive launcher
Run the launcher from the project root.

```bash
uv run --offline --frozen python scripts/run_agent.py
```

Use ↑ or ↓ and Enter in a compatible POSIX terminal. Windows and other terminals without raw input use the numbered menu.

1. **Live Voice Agent** starts a microphone session. Use headphones if echo cancellation is unavailable.
2. **Audio File Transcription** opens a path prompt. After a successful transcription this becomes **Transcribe Another Audio File**.
3. **Quit** exits the launcher.

## Compact display

```bash
uv run --offline --frozen python scripts/run_agent.py --compact
uv run --offline --frozen python scripts/run_agent.py --compact --live --no-tools
uv run --offline --frozen python scripts/run_agent.py --compact --transcribe meeting.wav --no-save-prompt
```

The live view shows recognized speech and the assistant reply after playback. During streaming it uses the playback estimate so a cancelled response can omit its unspoken ending. Interruptions and acknowledgements appear after the turn. Errors and action confirmations remain visible. For file transcription, an interactive terminal shows the latest processed timestamp, then the assembled transcript and a short completion summary. Redirected output skips progress updates.

This flag changes presentation only. Audio, logs, tool permissions and storage choices still apply. File names, tool results and spoken content can appear on screen. Use the default view for latency scorecards or `--verbose` for diagnostics. The launcher rejects combining `--compact` with `--verbose`.

## File transcription

Paste a path, drag a file into the terminal or press Enter to open the file picker. The launcher tries Finder on macOS and Tk when Finder is unavailable. If Tk is missing, paste the path directly. Type `back` or `cancel` to return. The file stays local. Ordinary transcription requires Whisper and Silero. Summaries and spoken answers also need Ollama.

- **Formats.** A mono 16 kHz PCM16 WAV is read directly. Other WAVs may need conversion. On macOS, `afconvert` handles supported codecs in formats including M4A, MP3, AAC, AIFF and FLAC. Ogg, Opus and WebM require FFmpeg. On Windows and Linux, install FFmpeg for non-WAV inputs. A filename extension alone does not guarantee decoder support.
- **Duration.** A 30-minute synthetic WAV was tested end to end. There is no fixed 30-minute cutoff. Longer files require more processing time and may need extra memory and temporary disk space.
- **Output.** After scanning, recognized passages appear with timestamps. Ctrl+C during chunk transcription preserves completed chunks for review. The completion count includes filtered chunks. Review important names and numbers against the recording.
- **Storage.** Saving writes TXT, SRT or VTT under `transcripts/`. A numeric suffix protects existing exports. Indexing separately stores searchable text in `transcripts/.index.db`, even if you declined the file export. Choose Live Voice Agent next to query that index. Use `--no-save-prompt` to skip both prompts.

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

# Transcribe a specific file directly, optionally displaying subtitles, cleaning disfluencies, or summarizing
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

### Tool access and local records

Tools are on by default. The assistant can search supported note files in the workspace. Battery, Wi-Fi, clipboard, application, URL and Reminders tools are macOS-only. Search skips hidden files, symbolic links, local project notes and the recordings, models, transcripts, logs and local-data directories. This filter does not apply every Git ignore rule. Use `--no-tools` when working with sensitive material.

Live timing logs omit transcripts by default. The logger also removes corrected phrases and tool summaries from that metadata and records error flags without exception messages. The terminal, saved audio, explicitly exported files and earlier logs can still contain private information. Treat local records as private.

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
| `--transcribe [PATH]` | `None` | Bypass the menu and transcribe `PATH` directly (or open the file selection prompt if `PATH` omitted). |
| `--no-save-prompt` | `False` | Print file transcript + telemetry in terminal without prompting to save or index for Voice Q&A. |
| `--format` | `txt` | Transcript display/export format (`txt`, `srt`, or `vtt`) for audio file transcription. |
| `--clean-disfluencies` | `False` | Apply deterministic `DisfluencyParser` self-correction cleanup across transcribed file chunks. |
| `--summarize` | `False` | Generate an opt-in local Qwen summary alongside the file transcript (saved as companion `_summary.txt` on `.srt`/`.vtt`). |
| `--kb` | `None` | Ground Live Voice Agent turns in an indexed recording name, transcript `.txt`/`.md`/`.srt`/`.vtt`, or SQLite `.index.db`. |
| `--use-last-transcript` | `False` | Ground Live Voice Agent in the most recently indexed recording from `transcripts/.index.db`. |
| `--no-warm-llm` | `False` | Skip `[4/4]` Ollama startup auto-start and system-prompt KV cache pre-warming. |
| `--silence-ms` | `800.0` | Base silence duration (ms) to declare turn completion. |
| `--dynamic-endpointing` / `--no-dynamic-endpointing` | `True` | With streaming STT, shorten a pause to 288 ms when the thought appears complete. |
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
| `--anchor-word-count` | `5` | Fallback rewind in words (1–6) when no sentence or clause boundary fits the 12-word window. |
| `--disfluency-mode` | `normalize` | Resolution mode: `normalize` (Mode A), `steering` (Mode B), `hybrid`, or `off`. |
| `--force-webrtc` | `False` | Request WebRTC AEC3 and miniaudio. Check the selected backend because initialization can fall back to sounddevice. |
| `--persistent-audio` / `--no-persistent-audio` | `True` | Keep one initialized `AudioBackend` stream running across all conversational turns. |
| `--ambient-calibration` / `--no-ambient-calibration` | `True` | Measure ~300 ms room baseline at session start for adaptive RMS noise-floor gating. |
| `--min-rms` | `None` | Explicit minimum RMS energy floor gate alongside VAD (skips startup calibration). |
| `--wake-word` | `None` | Optional wake phrase (e.g., `"hey agent"`) gating idle listening before LLM turns. |
| `--ptt` | `False` | Enable `Space`/`Enter` Push-to-Talk activation instead of continuous idle listening. |
| `--tools` / `--no-tools` | `True` | Enable allowlisted local utility tools, background timers, and confirmation-gated macOS actions. |
| `--compact` | `False` | Reduce launcher, conversation and transcription output. |
| `--verbose`, `-v` | `False` | Display raw token metrics, chunk logs, and debug frames. |
| `--pre-roll-ms` | `300` | Audio retained before speech detection, in milliseconds. |
| `--ducking-ramp-ms` | `50` | Time to lower the volume, in milliseconds. |
| `--unducking-ramp-ms` | `100` | Time to restore the volume, in milliseconds. |
| `--inject-delay-ms` | `0` | Add a known delay to check timing instrumentation. |
| `--test-menu` | `False` | Run launcher and activation checks in a POSIX environment. |
