# VoiceAgent

[![Platform: Apple Silicon](https://img.shields.io/badge/Platform-Apple%20Silicon%20(M--Series)-black?logo=apple)](https://www.apple.com)
[![Python: 3.13](https://img.shields.io/badge/Python-3.13.1-blue?logo=python)](https://www.python.org/)
[![Package Manager: uv](https://img.shields.io/badge/Environment-uv-purple)](https://docs.astral.sh/uv/)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/License-GPL--3.0--or--later-blue.svg)](LICENSE)
[![Latency: Sub-Second](https://img.shields.io/badge/Turn--Latency-%3C%201000ms-brightgreen)](https://github.com/debuggingakshat/VoiceAgent)
[![Inference: 100% Local](https://img.shields.io/badge/Inference-100%25%20Local%20(%240.00)-orange)](https://github.com/debuggingakshat/VoiceAgent)

A high-performance, **100% local, zero-cost, full-duplex conversational voice agent, tool-calling assistant, and long-audio transcription + Voice RAG utility** engineered from scratch for Apple Silicon (macOS).

`VoiceAgent` delivers sub-second conversational turn-taking, headphone-free speaker playback via hardware Acoustic Echo Cancellation (AEC), click-free audio DSP, two-tier semantic backchannel discrimination (the *"Uh-huh"* vs *"Stop"* problem), Zero-LLM overlap resumption, sub-10µs cognitive disfluency self-correction, confirmation-gated local macOS tool execution, an interactive arrow-key launcher that transcribes 30-minute+ audio files at >30–40x real-time with `.srt`/`.vtt`/summary export, and local SQLite + hybrid BM25/vector **Talk to Your Recordings** Voice Q&A.

---

## Architecture Overview

```
                      ┌──────────────────────────────────────────────┐
                      │          Microphone Capture (16 kHz)         │
                      └──────────────────────┬───────────────────────┘
                                             │
                       ┌─────────────────────┴─────────────────────┐
                       ▼                                           ▼
         ┌───────────────────────────┐               ┌───────────────────────────┐
         │   Silero VAD v6.2.1       │               │  Apple CoreAudio VPIO AEC │
         │  Frame-level Voice Prob   │               │ Hardware Echo Rejection   │
         └─────────────┬─────────────┘               └─────────────┬─────────────┘
                       │                                           │
         ┌─────────────┴─────────────┐                             │
         │ Dynamic Turn Predictor    │                             │
         │ Prosodic/Syntactic (288ms)│                             │
         └─────────────┬─────────────┘                             │
                       │                                           │
         ┌─────────────┴───────────────────────────────────────────┴─────────────┐
         │                   whisper.cpp (base.en Loopback Server)               │
         │              Streaming Rolling-Chunk Speech-to-Text (STT)             │
         └───────────────────────────────────┬───────────────────────────────────┘
                                             │
         ┌───────────────────────────────────┴───────────────────────────────────┐
         │       Cognitive NLP: Deterministic Disfluency Repair (< 10µs)         │
         │   Prunes Retractions ("Paris... wait no, Tokyo" ➔ "Tokyo")            │
         └───────────────────────┬───────────────────────────────────────────────┘
                                 │
                 ┌───────────────┴───────────────┐
                 │                               │
                 ▼ (Normal Turn)                 ▼ (Resume Intent: "Continue")
   ┌───────────────────────────┐   ┌───────────────────────────┐
   │ Voice RAG (Optional --kb) │   │  Zero-LLM Resumption Engine│
   │ SQLite + BM25/Cosine <2ms │   │  3-Word Overlap Rewind    │
   └─────────────┬─────────────┘   └─────────────┬─────────────┘
                 ▼                               │
   ┌───────────────────────────┐                 │
   │    Ollama (Qwen 4B)       │                 │
   │ Streaming Tools & Chat    │                 │
   └─────────────┬─────────────┘                 │
                 │ (Allowlisted Tool Gate)       │ (Saved text)
                 ▼ (Read / Yes-No Confirm)       │
   ┌───────────────────────────┐                 │
   │  Local Tool & Timer Engine│                 │
   │ 10 Read + 3 Gated Actions │                 │
   └─────────────┬─────────────┘                 │
                 │ (Spoken Summary Chunk)        │
                 └───────────────┬───────────────┘
                                 │
         ┌───────────────────────┴───────────────────────────────────────────────┐
         │                  Piper Neural TTS (Cori Medium ONNX)                  │
         │               Pipelined Streaming Synthesis at 22,050 Hz              │
         └───────────────────────────────┬───────────────────────────────────────┘
                                         │
         ┌───────────────────────────────┴───────────────────────────────────────┐
         │       Full-Duplex Audio Engine & Interruption State Machine           │
         │  • Dynamic Raised-Cosine Ducking (25% Volume) on User Speech          │
         │  • Micro-STT Burst Classifier: Continuer ("Yeah") vs Abort ("Stop")   │
         │  • Click-Free 12ms Raised-Cosine Playback Fade-Out                    │
         └───────────────────────────────┬───────────────────────────────────────┘
                                         │
                      ┌──────────────────┴──────────────────┐
                      │    Speaker Playback (Headphone-Free)│
                      └─────────────────────────────────────┘
```

---

## Key Engineering Highlights

### 1. Sub-Second Conversational Turn-Taking
- **Dynamic Turn Prediction (288 ms)**: Uses syntactic completion cues and prosodic pitch tail-drop to drop silence endpointing delay from the standard 800 ms buffer down to **288 ms** on complete clauses, while protecting hesitations (*"Because..."*).
- **Streaming Sentence & Phrase Pipelining**: Early tokens from Ollama are dispatched to Piper TTS in 3–5 word semantic chunks, starting audio playback while the LLM is still generating downstream tokens (**Overlap Advantage: speech starts 150–400 ms before generation ends**).

### 2. Headphone-Free Operation via Apple CoreAudio Hardware AEC
- **Zero Acoustic Bleed**: Built-in native C wrapper ([src/audio/coreaudio_vpio.c](src/audio/coreaudio_vpio.c)) binding directly to Apple's `kAudioUnitSubType_VoiceProcessingIO` (VPIO).
- Eliminates speaker-to-mic feedback, echo loops, and self-transcription—allowing loud speaker playback through MacBook built-in speakers at 70%+ volume without headphones.

### 3. Click-Free Raised-Cosine Audio DSP
- **Pop-Free Playback Abortion**: Standard buffer truncation causes discontinuous DC step jumps, creating audible acoustic clicks. Our raised-cosine fade-out applies a Hann-windowed S-curve over 12 ms ($H(t) = 0.5 \cdot (1 + \cos(\pi t / T))$), completely suppressing spectral splatter.
- **Dynamic Sidechain Ducking**: Instantaneous speech detection ducks assistant audio to **25% volume** in 50 ms via an S-curve, providing natural auditory feedback without aggressively cutting off speech.

### 4. Two-Tier Semantic Backchannel vs. Barge-In Discrimination
- During playback, detected speech lowers the volume to 25%. A local transcription of the first 320 ms can trigger an early interruption.
- The default sustained-speech threshold rounds to 20 frames (640 ms). If the preview recognizes an acknowledgement such as “yeah” before that cutoff, the same burst gets up to 10 more frames (960 ms total). A completed burst can still trigger a lexical interruption. The next burst starts with the original threshold.
- During playback, an isolated “uh” shorter than 320 ms restores volume without counting as agreement. A longer hesitation or a distinct “huh?” can still interrupt.
- Short acknowledgements can be mistranscribed. A late or missing preview leaves the ordinary threshold in effect.

### 5. Zero-LLM Conversational Resumption & Overlap Rewind
- A short pause request such as “Yeah, but hold on” preserves the interrupted reply. A new question clears it.
- “Continue” or “Go on” sends the saved remainder directly to Piper, with up to three words of overlap. The cutoff is estimated from playback progress. Only text already generated can be resumed.
- Run `uv run python scripts/test_conversational_resumption.py` to measure warm synthesis time to first audio with playback disabled. This excludes device latency and does not measure time saved relative to an LLM request.

### 6. Cognitive NLP: Disfluency & False-Start Self-Correction
- Grounds spontaneous speech repairs in the Levelt/Shriberg linguistic model:
  $$\text{Utterance} = \text{Prefix} + \underbrace{\text{Reparandum}}_{\text{abandoned}} + \underbrace{\text{Interregnum}}_{\text{pivot marker}} + \underbrace{\text{Repair}}_{\text{intended amendment}}$$
- Deterministic regex parser executes in **$6.5\text{ }\mu\text{s}$** ($0.0065\text{ ms}$):
  - Retraction: *"What's the weather in Paris... wait no, Tokyo?"* $\implies$ *"What's the weather in Tokyo?"*.
  - Time/Numeric: *"Set meeting for 2 PM... actually make it 4 PM."* $\implies$ *"Set meeting for 4 PM."*.
  - Query Pivot: *"Explain gravity... scratch that, tell me a quick joke."* $\implies$ *"Tell me a quick joke."*.
- Sanitizes dialogue history to prevent abandoned entities from poisoning multi-turn context.

### 7. Session-Persistent Duplex Audio, Ambient Calibration & Activation Modes
- **Single-Session Hardware/WebRTC Stream Lifecycle ([scripts/audio_backend.py](scripts/audio_backend.py), [scripts/detect_speech.py](scripts/detect_speech.py))**: Opens one `CoreAudioVPIOBackend` or `WebRTCAEC3Backend` session for the entire conversation (`--persistent-audio`, enabled by default) and routes both turn listening (`listen_and_endpoint()`) and barge-in monitoring (`StreamingPipeline.monitor_mic()`) through the shared capture ring buffer—keeping AEC continuously converged across turns, eliminating per-turn `sd.InputStream` rebuilds, and preserving barge-in carryover syllables (`clear_playback(fade_ms=12.0)` / `clear_capture()`).
- **Startup ~300 ms Ambient Noise Calibration & RMS Gate**: Measures quiet-room baseline energy (`median + peak RMS` with startup outlier guard, clamped to `[0.002, 0.030]`) and enforces an adaptive `min_rms` energy floor alongside Silero VAD probabilities (`--ambient-calibration` / `--min-rms`) to reject HVAC hum and distant TV murmur without clipping close-talk speech.
- **Optional Wake-Word & Push-to-Talk Gating**: Keeps continuous hands-free listening as the default while supporting `--wake-word PHRASE` (including single-breath queries like *"Hey agent, what time is it?"*) and `--ptt` (`Space`/`Enter` start and optional early-send in raw POSIX terminals).

### 8. Local Tool Calling, Background Timers & Confirmation-Gated Actions
- **Zero-Shell Typed Registry ([scripts/local_tools.py](scripts/local_tools.py))**: Exports strict OpenAI/Ollama JSON schemas (`additionalProperties: false`, parameter type/bound/regex/enum checks, NUL/control-byte filtering, bool-as-int guard, and explicit `RiskTier.READ_ONLY` vs. `RiskTier.SIDE_EFFECT`), blocking unknown tools and isolating execution behind non-blocking worker timeouts (`5 s`). AST-verified with zero `eval`, `exec`, `os.system`, or `shell=True`.
- **Streaming Tool Loop & Non-Blocking Indicators ([scripts/chat_with_ollama.py](scripts/chat_with_ollama.py), [scripts/streaming_pipeline.py](scripts/streaming_pipeline.py))**: Streams bounded multi-step `tool_calls` from `qwen3:4b-instruct`, emits a gentle 75 ms audio chime + terminal status indicator during tool runs, preserves whole tool-call traces across multi-turn conversation history (`97.7%` prompt KV cache hit rate across follow-up turns), and streams the final spoken summary directly into Piper TTS.
- **13 Built-In macOS Utilities & Background Timers ([scripts/builtin_tools.py](scripts/builtin_tools.py))**:
  - `READ_ONLY` (10): `get_current_datetime`, `get_battery_status` (`pmset -g batt`), `get_wifi_status` (`ipconfig`/`networksetup` with honest macOS `<redacted>` SSID privacy reporting), `get_disk_space`, `read_clipboard` (`pbpaste`, bounded preview), `search_workspace_notes` (symlink-escape/traversal-safe lookup), plus `TimerManager` countdowns and alarms (`set_timer`, `set_alarm`, `list_timers`, `cancel_timer`) that wake idle or wake-word listening cleanly with a click-free 480 ms chime and spoken expiry notice.
  - `SIDE_EFFECT` (3): `open_macos_app` (strict desktop app allowlist via `/usr/bin/open -a`), `open_web_url` (`http://`/`https://`-validated `/usr/bin/open`), and `add_macos_reminder` (`osascript -e ... -- title notes` via `on run argv` without string interpolation).
- **Spoken Yes/No Confirmation Gate ([scripts/run_agent.py](scripts/run_agent.py))**: Temporarily pauses the barge-in mic monitor while asking aloud (`"Should I open Safari? Say yes to confirm, or no to cancel."`), requires explicit `"Yes"`/`"Confirm"`, cancels cleanly on `"No"`/`"Cancel"`/`"Stop"`/`"Wait no"` or timeout (fail-closed), and pairs with disfluency normalization (e.g., *"Set a timer for 10 minutes... wait no, 15 minutes"* schedules a 15-minute timer).

### 9. Long-Audio File Transcription Pipeline & Interactive Launcher
- **Arrow-Key POSIX Launcher (`termios`/`tty`)**: Running `scripts/run_agent.py` opens a zero-dependency interactive menu (`Live Voice Agent`, `Audio File Transcription`, `Quit`), handles non-TTY environments safely without a blind Enter default, and loops cleanly back as `Transcribe Another Audio File` after finishing.
- **Audio File Ingestion ([scripts/audio_ingest.py](scripts/audio_ingest.py))**: Normalizes multi-rate WAVs via SciPy polyphase resampling (`direct-pcm16-16k` pass-through when already 16 kHz mono PCM16) and compressed `.m4a`/`.mp3`/`.aac`/`.caf`/`.aiff`/`.flac` files via native macOS `/usr/bin/afconvert` (or `ffmpeg` fallback) with guaranteed temporary file cleanup.
- **Pause-Aware Silero VAD Chunker ([scripts/audio_chunker.py](scripts/audio_chunker.py))**: Uses a zero-allocation `SileroVAD` ring buffer and vectorized RMS to scan **30 minutes (`56,250` frames) in ~4.0 s**, segmenting along natural silence valleys ($\ge 300\text{ ms}$) with a hard `28 s` Whisper ceiling while skipping dead silences.
- **Progressive Transcription, Subtitle Export & Opt-In Save ([scripts/transcribe_file.py](scripts/transcribe_file.py))**: Streams chunks (`[MM:SS / MM:SS] ...`) through resident `whisper-server` (`30 s` HTTP timeout, `whisper-cli` fallback, `no_speech_prob >= 0.70` calibration, cross-chunk loop guard, and `Ctrl+C` partial preservation), assembles `> 2.5 s` pause paragraphs or non-overlapping `.srt`/`.vtt` cues (`--format txt|srt|vtt`), optionally cleans disfluencies (`--clean-disfluencies` via `DisfluencyParser`) and summarizes via local Qwen (`--summarize`), and writes files (`transcripts/<name>_transcript.<ext>` plus companion `_summary.txt` for subtitle formats) **only** when explicitly confirmed (`Save transcript to .<fmt> file? [y/N]:`).

### 10. Local "Talk to Your Recordings" Voice RAG
- **Portable SQLite Chunk Index ([scripts/transcript_rag.py](scripts/transcript_rag.py))**: Stores opt-in indexed transcripts (`Index transcript for Voice Q&A? [y/N]:`) inside Git-ignored `transcripts/.index.db` as a single portable `DELETE`-journal database (`source_file`, `chunk_index`, `start_sec`, `end_sec`, inspectable UTF-8 `text`, and optional packed `float32` vectors). Read and inspect operations perform zero disk writes until explicitly indexed.
- **Sub-20 ms Hybrid Vector Cosine + BM25 Search**: Auto-detects locally pulled Ollama embedding models via loopback `/api/tags` (`nomic-embed-text`, `all-minilm`, `mxbai-embed-large`, `bge-m3`, `snowflake-arctic-embed`), L2-normalizes vectors from `POST /api/embed`, and ranks chunks with vectorized NumPy cosine similarity blended with built-in Okapi BM25 + phrase scoring (`vector_weight=0.60`), falling back seamlessly to offline BM25 (`max 0.18 ms` BM25 / `max 0.63 ms` 768-d hybrid across 120 30-minute chunks).
- **Timestamp-Cited Live Voice Q&A ([scripts/run_agent.py](scripts/run_agent.py))**: Ground Live Voice Agent turns directly in an indexed recording, `.index.db`, or `.txt`/`.md`/`.srt`/`.vtt` transcript via `--kb PATH`, `--use-last-transcript`, or interactive launcher carry-over. Retrieves top-$k$ matching excerpts in milliseconds (`Voice RAG` telemetry badge in scorecard) and constrains Qwen to answer strictly from grounded chunks with spoken timestamp citations (*"Around 14 minutes 20 seconds..."*) while refusing ungrounded questions without hallucination.

---

## Hardware & Software Stack

| Component | Technology | Role / Latency |
|---|---|---|
| **Platform** | macOS on Apple Silicon (primary verified target); Linux/Windows HAL bridge ready (pending physical hardware test) | Cross-platform HAL (`AudioBackend`) |
| **Language & Tooling** | Python 3.13.1 + [`uv`](https://docs.astral.sh/uv/) | Fast package resolution and execution |
| **Echo Cancellation (AEC)** | Apple CoreAudio VPIO (macOS) / WebRTC AEC3 + miniaudio (Linux/Windows/`--force-webrtc`) | Hardware VPIO or native C++ software AEC3 |
| **Speech Detection (VAD)** | [Silero VAD v6.2.1](https://github.com/snakers4/silero-vad/tree/v6.2.1) ONNX | 0.068 ms frame inference (< 0.25% CPU) |
| **Speech-to-Text (STT)** | [whisper.cpp](https://github.com/ggml-org/whisper.cpp) `base.en` | Persistent whisper-server process on localhost (~150 ms) |
| **Language Model (LLM)** | [Ollama](https://ollama.ai) (`qwen3:4b-instruct`) | Streaming token generator (~45 tok/sec) |
| **Speech Synthesis (TTS)** | [Piper TTS](https://github.com/OHF-Voice/piper1-gpl) (`cori-med.onnx`) | Local British English synthesis at 22,050 Hz |

---

## Installation & Setup

### Prerequisites
1. **Apple Silicon Mac** running macOS Sonoma or Sequoia.
2. **Xcode Command Line Tools**: `xcode-select --install`
3. **CMake** (for whisper.cpp build): `brew install cmake`
4. **uv** (Python package manager): `curl -LsSf https://astral.sh/uv/install.sh | sh`
5. **Ollama**: Download from [ollama.com](https://ollama.com) or install via `brew install ollama`.

### Step 1: Clone Repository & Sync Dependencies
```bash
git clone https://github.com/debuggingakshat/VoiceAgent.git
cd VoiceAgent
uv sync
```

### Step 2: Build whisper.cpp & Download Base Model
```bash
mkdir -p external
git clone https://github.com/ggml-org/whisper.cpp.git external/whisper.cpp
cd external/whisper.cpp
git switch --detach v1.9.5
cmake -B build
cmake --build build -j --config Release
sh ./models/download-ggml-model.sh base.en
echo 'a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002  models/ggml-base.en.bin' | shasum -a 256 -c -
cd ../..
```

### Step 2b (Optional on macOS; Required for `--force-webrtc` / Linux / Windows): WebRTC AEC3 Software Bridge
On Apple Silicon macOS, `VoiceAgent` uses built-in Apple CoreAudio VPIO hardware AEC by default (`src/audio/coreaudio_vpio.c`). For Linux/Windows systems or to test WebRTC AEC3 on macOS via `--force-webrtc`, stage the standalone WebRTC AEC3 and `miniaudio` C/C++ sources under `external/` (`scripts/webrtc_aec3.py` compiles `src/audio/CMakeLists.txt` automatically on first use):

```bash
mkdir -p external/miniaudio
curl -sSLf -o external/miniaudio/miniaudio.h \
  https://raw.githubusercontent.com/mackron/miniaudio/0.11.26/miniaudio.h
curl -sSLf -o external/miniaudio/LICENSE \
  https://raw.githubusercontent.com/mackron/miniaudio/0.11.26/LICENSE

git clone https://github.com/Enaium/webrtc-aec3.git external/webrtc-aec3
git -C external/webrtc-aec3 switch --detach 4252234fc2101396d30820ada8c9fc28050cc697

# Build and run non-hardware verification checks
cmake -S src/audio -B src/audio/build -DCMAKE_BUILD_TYPE=Release
cmake --build src/audio/build -j
uv run python scripts/test_webrtc_aec3.py
```

### Step 3: Download Neural TTS & VAD Models
```bash
mkdir -p models/piper models/vad

# Silero VAD v6.2.1 ONNX model
curl -fL -o models/vad/silero_vad.onnx \
  https://raw.githubusercontent.com/snakers4/silero-vad/v6.2.1/src/silero_vad/data/silero_vad.onnx
echo '1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3  models/vad/silero_vad.onnx' | shasum -a 256 -c -
```

Download [Bryce Beattie’s original Cori Medium](#cori-medium) and its matching configuration. Keep both files together. The checksums below identify the pair tested with VoiceAgent.

```bash
curl -fL -o models/piper/cori-med.onnx https://sfo3.digitaloceanspaces.com/bkmdls/cori-med.onnx
curl -fL -o models/piper/cori-med.onnx.json https://sfo3.digitaloceanspaces.com/bkmdls/cori-med.onnx.json
shasum -a 256 -c - <<'EOF'
1899f98e5fb8310154f3c2973f4b8a929ba7245e722b3d3a85680b833d95f10d  models/piper/cori-med.onnx
4e4e862c06be95e268cb2edeb18eed39b4fc51c515d808ed3c51404f20e96fea  models/piper/cori-med.onnx.json
EOF
```

Both files should report `OK`. Test synthesis locally without playing audio.

```bash
uv run --frozen python scripts/synthesize_speech.py --no-play "Hello from Cori."
```

At voice startup, the loader checks both files and validates the configuration. For Cori, it also compares both SHA-256 checksums above. A mismatch can mean an incomplete download, a modified configuration or a different release. Restore the matching pair using the URLs above. Keep custom voices under distinct filenames with the JSON next to the model (for example, `custom.onnx` and `custom.onnx.json`). For other voices, the loader checks the model interface and configuration, but cannot establish that two structurally compatible files came from the same release.

To select another reply voice, pass `--piper-model PATH` to `run_agent.py` or `run_benchmark.py`. Standalone synthesis uses `--model PATH`. For paired benchmarks, reuse the same input WAVs when changing the reply voice.

### Step 4: Pull Local LLM Model
Pull the quantized local Qwen model cleanly once (live mode auto-starts `ollama serve` on loopback and pre-warms the KV cache at startup unless `--no-warm-llm` is passed):
```bash
ollama pull qwen3:4b-instruct
```
*(You can also run `ollama serve` manually in a dedicated terminal tab to keep the model warm across restarts.)*

### Step 5: Verify Environment
```bash
uv run python scripts/check_environment.py
```

---

## Running VoiceAgent

### Offline startup

Complete setup once while online, including Python dependencies, native builds and all model downloads. From the project root, start a local conversation with:

```bash
OLLAMA_NO_CLOUD=1 uv run --offline --frozen python scripts/run_agent.py --live
```

Keep loopback available for Whisper (port 8080) and Ollama (port 11434). The flag `--offline` applies to uv. The environment variable applies to an Ollama server started by this command. It does not reconfigure an existing server or block network access for other tools. If model warm-up fails, check `ollama list` for `qwen3:4b-instruct` and inspect the startup message before relying on live replies.

### Interactive Launcher Menu (Recommended)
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
- **Releasing Resident Ollama Memory:** If you started `ollama serve` separately (or Ollama's background app kept the model pinned across `keep_alive: 10m`), unload the model or stop the daemon cleanly with:
  ```bash
  ollama stop qwen3:4b-instruct
  # Or stop a headless CLI daemon:
  pkill -x ollama
  ```

### Example Terminal Turn Scorecard

At the conclusion of each turn, a unified latency and telemetry box is displayed:

```text
┌──────────────────────── Turn-1 Latency Scorecard ────────────────────────┐
│  1. Endpointing Silence Delay:     288.0 ms   ⚡ [FAST 288ms PATH]
│  2. Speech-to-Text (STT):          148.2 ms   (whisper-streaming (overlapped))
│  3. LLM First Token (TTFT):        194.5 ms   (qwen3:4b-instruct)
│  4. First Audio TTS (TTFA):         28.4 ms   (phrase streaming onset)
├──────────────────────────────────────────────────────────────────────────┤
│  ⚡ Total Time to Audible Speech:   659.1 ms (0.66 s)  🚀 [SUB-SECOND!]
│  ✨ Overlap Advantage: Speech began 284.1 ms before LLM finished generating!
├──────────────────────────────────────────────────────────────────────────┤
│  📊 System & Model Telemetry:
│  • Cognitive NLP: Disfluency Repaired (entity_correction) | Pruned 'Paris' -> 'Tokyo' (6.5µs)
│  • Tokens:  38 output tokens (46.2 tok/s) | LLM gen: 822.5 ms (load: 12.0 ms)
│  • Context: 42 / 42 prompt tokens cached (100.0% cache hit rate)
│  • Audio:   User: 2.14s (67 frames) | Assistant: 2.85s (3 chunks)
└──────────────────────────────────────────────────────────────────────────┘
```

---

## Command-Line Configuration

The coordinator supports granular tuning via flags:

```bash
uv run python scripts/run_agent.py [OPTIONS]
```

| Flag | Default | Description |
|---|---|---|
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
| `--phrase-tts` / `--no-phrase-tts` | `True` | Ultra-low latency 3–5 word Chunk-1 phrase streaming (`TextChunker`). |
| `--stream-stt` / `--no-stream-stt` | `True` | Overlapped chunked speech-to-text recognition. |
| `--barge-in` / `--no-barge-in` | `True` | Live full-duplex interruption listening during playback. |
| `--interruption-watermark-ms` | `96.0` | Pre-playback speech threshold in ms. A non-default value also overrides the active barge-in threshold. |
| `--ducking` / `--no-ducking` | `True` | Begin lowering volume after one detected speech frame (32 ms) during playback. CoreAudio VPIO also attenuates queued audio. Other backends apply gain to future writes. |
| `--ducking-gain` | `0.25` | Playback volume multiplier while ducked (0.25 = 25% gain). |
| `--interruption-threshold` | `0.62` | Silero VAD probability threshold for barge-in detection during playback. |
| `--barge-in-watermark-ms` | `650.0` | Base sustained speech threshold in ms, rounded to 32 ms frames. A recognized acknowledgement can extend it by 320 ms. |
| `--max-history-turns` | `3` | Maximum conversation turns retained in working memory. |
| `--listen-timeout-sec` | `20.0` | Inactivity timeout (seconds) before ending an idle listening loop. |
| `--lexical-backchannel` | `True` | Micro-STT burst classification for continuers vs aborts. |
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

---

## Verification & Test Battery Suite

All architectural components feature standalone, adversarial verification suites:

```bash
# Acoustic ducking & two-tier interruption state machine
uv run python scripts/test_audio_ducking.py

# Micro-STT continuer vs. abort command classification
uv run python scripts/test_backchannel_classification.py

# Full-duplex continuer recovery, abort & 3-word overlap rewind
uv run python scripts/test_backchannel_discrimination.py

# Conversational disfluency self-correction & sub-10µs latency benchmark
uv run python scripts/test_disfluency_repair.py

# Apple CoreAudio VPIO hardware echo cancellation
uv run python scripts/test_aec_hardware.py

# Cross-platform WebRTC AEC3 room simulation & HAL verification
uv run python scripts/test_webrtc_aec3.py

# Raised-cosine click-free audio fade-out & pop elimination
uv run python scripts/test_click_free_fade.py

# Pre-playback turn collision & carryover buffer
uv run python scripts/test_turn_collision.py

# Persistent duplex stream lifecycle, ~300ms ambient RMS gate, wake-word & PTT modes
uv run python scripts/test_persistent_audio.py
uv run python scripts/detect_speech.py --test-dsp
uv run python scripts/run_agent.py --test-menu

# Runaway LLM repetition detector & socket stall watchdog
uv run python scripts/test_runaway_defense.py

# Allowlisted local tool schemas, macOS utilities, confirmation gate & disfluency dispatch
uv run python scripts/local_tools.py --test
uv run python scripts/builtin_tools.py --test
uv run python scripts/chat_with_ollama.py --test-tools
uv run python scripts/test_local_tools.py

# Audio file transcription pipeline, 30-min Silero scan (< 5s), opt-in export, subtitles & PTY menu
uv run python scripts/test_transcribe_file.py
uv run python scripts/transcribe_file.py --test

# Local SQLite transcript RAG index, hybrid BM25+vector latency (< 20 ms), subtitles & live Voice Q&A citations
uv run python scripts/transcript_rag.py --test
uv run python scripts/test_transcript_rag.py
```

---

## Reproducible Benchmarks & Sanitized Timing Results

Sanitized raw JSON Lines datasets and methodology notes for both tasks live under [benchmark/results/](benchmark/results/SUMMARY.md).

### Reproduce Offline Comparison & Live Benchmarks

A fixture is a saved WAV that plays the user's part. Keep the same files for both runs. Historical Task 1 results used Lessac Medium for replies. The original fixture generator also defaulted to Lessac, but it allowed overrides and saved no per-file voice record. Legacy inputs are therefore labeled unknown.

New sets default to Cori Medium. The generator records the input model, configuration, prompt manifest and WAV hashes in a local `fixtures.json`. The runner checks the manifest and audio against that record and logs reply identity separately. Use `--model` during generation to select the input voice and `--piper-model` during benchmarking to select the reply voice. To create a separate set, supply a fresh `--output-dir` under `recordings/` and pass that same directory as `--audio-dir` to both runs.

```bash
# Reproduce Task 1 baseline vs. streaming comparison directly from tracked sanitized records
uv run python scripts/compare_benchmarks.py \
  --baseline benchmark/results/task1_baseline.jsonl \
  --optimized benchmark/results/task1_streaming_optimized.jsonl

# Generate once on a fresh checkout. Skip generation when reusing existing inputs.
uv run python scripts/prepare_benchmark_audio.py
uv run python scripts/run_benchmark.py --no-stream-tts
uv run python scripts/run_benchmark.py --stream-tts
uv run python scripts/compare_benchmarks.py

# Component ablation & Task 2 interruption benchmarks
uv run python scripts/compare_stt_engines.py
uv run python scripts/benchmark_streaming_stt.py
uv run python scripts/compare_chunking_modes.py
uv run python scripts/benchmark_turn_prediction.py
uv run python scripts/benchmark_interruption.py --volume 0
```

### Summary of Measured Results (Apple Silicon M3)

| Benchmark Suite | Sample Size | Baseline | Optimized / Measured | Improvement / Outcome | Raw Record |
|---|---:|---:|---:|---:|---|
| **Task 1: Turn-1 Cold Start** | `1` | `4,602.6 ms` | `1,497.8 ms` | **`-67.5%`** (`-3,104.8 ms`) | [`task1_baseline.jsonl`](benchmark/results/task1_baseline.jsonl) |
| **Task 1: Warm `800 ms` Cutoff** | `19` | `1.76 s` $p50$ / `2.21 s` $p95$ | `1.72 s` $p50$ / `1.86 s` $p95$ | **`-350.0 ms` ($p95$ `-15.8%`)** | [`task1_streaming_optimized.jsonl`](benchmark/results/task1_streaming_optimized.jsonl) |
| **Opt 1: Persistent `whisper-server`** | `10` | `507.5 ms` $p50$ | `205.4 ms` $p50$ | **`-59.5%`** (`10/10` exact match) | [`ablation_stt_cli_vs_server.jsonl`](benchmark/results/ablation_stt_cli_vs_server.jsonl) |
| **Opt 2: Overlapped `StreamingSTT`** | `10` | `146.4 ms` $p50$ | `0.01 ms` $p50$ (`0.02` $p95$) | **`-100%`** post-endpoint wait | [`ablation_streaming_stt.jsonl`](benchmark/results/ablation_streaming_stt.jsonl) |
| **Opt 3: Phrase TTS (Chunk 1)** | `10` | `877.4 ms` $p50$ | `353.3 ms` $p50$ (`402.0` $p95$) | **`-59.7%`** TTFA (`3.2` words) | [`ablation_phrase_tts.jsonl`](benchmark/results/ablation_phrase_tts.jsonl) |
| **Opt 4: Dynamic `TurnPredictor`** | `20` | `800.0 ms` static | `288.0 ms` $p50$ (`430.4` mean) | **`-64.0%`** $p50$ (`5/5` pause-safe) | [`ablation_turn_prediction.jsonl`](benchmark/results/ablation_turn_prediction.jsonl) |
| **Task 2: Cori, muted PortAudio callback** | `12` | `—` | **`266.33 ms` median** (`275.13 ms` p95), VAD decision to abort return | **`10/10` aborts, `2/2` noise bursts ignored** | [Trials](benchmark/results/task2_cori_callback.jsonl) · [Method and limits](benchmark/results/SUMMARY.md) |

The [historical Lessac measurements](benchmark/results/SUMMARY.md) include selected live turns of 832.7–981.0 ms. For “Continue”, the automated median synthesis TTFA was 27.8 ms. Live resumption took 953.9–1,101.7 ms end to end, including speech endpointing and transcription. Remeasure with Cori before comparing voices.

---

## Platform Scope & Known Limits

- **Primary Target (macOS Apple Silicon):** Full end-to-end live hardware capture, `CoreAudio VPIO` acoustic echo cancellation (`src/audio/coreaudio_vpio.c`), Metal-accelerated `whisper.cpp`, and `/usr/bin/afconvert` multi-format ingest are built and live-tested on macOS Sonoma / Sequoia (Apple Silicon M-Series).
- **Linux / Windows HAL Bridge:** Cross-platform `WebRTC AEC3 + miniaudio` (`src/audio/webrtc_aec3.cpp`, activated automatically on non-macOS hosts or via `--force-webrtc`) and `ffmpeg` ingest (`scripts/audio_ingest.py`) compile cleanly and pass synthetic room simulation on macOS (`39.2 dB` ERLE), while physical Linux (ALSA/PipeWire) and Windows (WASAPI) microphone hardware paths remain untested.
- **macOS-Scoped Utilities:** Local tools `open_macos_app`, `add_macos_reminder` (`osascript`), `get_battery_status` (`pmset`), `get_wifi_status` (`ipconfig`/`networksetup`), and the native Finder file dialog assume `darwin`.
- **Wireless Headsets:** Built-in DAC/wired headphones add `~5–20 ms` hardware ring latency; Bluetooth A2DP/HFP headsets add `~50–150+ ms` wireless codec framing latency outside software timers and trigger profile switching during simultaneous mic + speaker access.

---

## Repository Structure

```text
VoiceAgent/
├── benchmark/
│   ├── prompts.json                      # 20-interaction canonical evaluation manifest
│   └── results/                          # Sanitized Task 1 & Task 2 JSONL logs + SUMMARY.md
├── scripts/
│   ├── run_agent.py                      # Interactive launcher, full-duplex coordinator, wake-word & PTT modes
│   ├── streaming_pipeline.py             # Pipelined STT/LLM/TTS worker engine
│   ├── audio_backend.py                  # Cross-platform HAL (CoreAudio VPIO / WebRTC AEC3)
│   ├── coreaudio_vpio.py                 # Apple CoreAudio VPIO hardware AEC bindings
│   ├── webrtc_aec3.py                    # Cross-platform WebRTC AEC3 + miniaudio bindings
│   ├── audio_dsp.py                      # Raised-cosine click-free fade & ducking DSP
│   ├── audio_ingest.py                   # Multi-format WAV & macOS afconvert 16 kHz normalizer
│   ├── audio_chunker.py                  # Pause-aware Silero VAD long-audio chunker (<= 28s)
│   ├── transcribe_file.py                # Long-audio Whisper runner, .srt/.vtt/summary export & Finder UX
│   ├── transcript_rag.py                 # Local SQLite transcript index, Ollama embeddings & hybrid BM25 search
│   ├── backchannel_detector.py           # Micro-STT burst continuer classifier
│   ├── conversational_resumption.py      # 3-word overlap rewind engine
│   ├── disfluency_repair.py              # Cognitive disfluency & self-correction parser
│   ├── detect_speech.py                  # Silero VAD endpointing, ambient calibration & RMS energy gate
│   ├── turn_predictor.py                 # Dynamic 288ms prosodic/syntactic turn predictor
│   ├── transcribe_audio.py               # Whisper.cpp persistent server interface
│   ├── chat_with_ollama.py               # Streaming Ollama client, tool-call loop & KV cache pre-warm
│   ├── local_tools.py                    # Zero-shell allowlisted ToolRegistry & Ollama JSON schema contract
│   ├── builtin_tools.py                  # Built-in macOS utility tools & background TimerManager
│   ├── synthesize_speech.py              # Piper neural speech synthesis
│   ├── test_transcript_rag.py            # End-to-end Voice RAG recall, latency, citation & subtitle battery
│   └── test_*.py                         # Security, disfluency, tool-call & audio verification suites
├── src/
│   └── audio/
│       ├── CMakeLists.txt                # Cross-platform CMake build for WebRTC AEC3 bridge
│       ├── coreaudio_vpio.c              # Native C AudioUnit VoiceProcessingIO implementation
│       ├── miniaudio_impl.c              # Isolated C11 miniaudio translation unit
│       └── webrtc_aec3.cpp               # Native C++ WebRTC AEC3 + miniaudio duplex bridge
├── models/                               # Local model weights (Git-ignored)
│   ├── piper/                            # Piper ONNX voices
│   └── vad/                              # Silero VAD ONNX model
├── pyproject.toml                        # Project configuration and pinned dependencies
└── uv.lock                               # Deterministic dependency lockfile
```

---

## License & Attribution

Copyright (C) 2026 Akshat

You may redistribute and modify VoiceAgent’s own source code under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 or, at your option, any later version (**GPL-3.0-or-later**).

VoiceAgent is distributed without any warranty, including implied warranties of merchantability or fitness for a particular purpose. See the [full license](LICENSE) for details.

### Third-Party Components, Models & Redistribution Notes

This repository distributes VoiceAgent source code. Setup installs Python dependencies and downloads models separately. Third-party components retain their own licenses.

The [GPLv3 (§§4–6)](https://opensource.org/license/gpl-3.0) permits commercial distribution. If you redistribute a bundled application, preserve applicable third-party notices and provide the corresponding source for covered binaries as required by §6. For a binary release, identify the exact sources and build scripts used. The upstream links below are references.

- **[whisper.cpp v1.9.5](https://github.com/ggml-org/whisper.cpp/blob/v1.9.5/LICENSE)** (MIT, the ggml authors) runs speech recognition locally.
- **[OpenAI Whisper base.en](https://github.com/openai/whisper#license)** (MIT) supplies the English recognition weights. Setup downloads the [converted GGML file](https://huggingface.co/ggerganov/whisper.cpp/blob/main/ggml-base.en.bin) separately.
- **[Silero VAD v6.2.1](https://github.com/snakers4/silero-vad/blob/v6.2.1/LICENSE)** (MIT, Silero Team) supplies the ONNX model for speech detection.
- **[Piper TTS](https://github.com/OHF-Voice/piper1-gpl)** (`piper-tts` 1.8.0, `GPL-3.0-or-later`). VoiceAgent imports Piper directly. The reviewed package embeds [eSpeak NG](https://github.com/espeak-ng/espeak-ng#license-information) (GPL-3.0-or-later) to convert text into speech sounds and includes an Apache-2.0 notice for g2pW. Voice models are separate downloads with their own terms.
- **[Ollama](https://github.com/ollama/ollama/blob/main/LICENSE)** (MIT) runs separately. VoiceAgent uses its local HTTP API. Check bundled backend licenses before redistributing a runtime build.
- **[Qwen3 4B Instruct](https://ollama.com/library/qwen3:4b-instruct)** (`qwen3:4b-instruct`, Apache-2.0) is downloaded separately. The reviewed model ID was `0edcdef34593`. If redistributing the model, include the [Apache 2.0 license](https://www.apache.org/licenses/LICENSE-2.0), preserve applicable notices including relevant upstream NOTICE attributions, and mark modified files. Check other model tags separately.
- **[WebRTC AEC3](https://github.com/Enaium/webrtc-aec3/blob/4252234fc2101396d30820ada8c9fc28050cc697/LICENSE)** (BSD-3-Clause, WebRTC project authors). The pinned extraction also includes Ooura FFT and JsonCpp with separate notices.
- **[miniaudio 0.11.26](https://github.com/mackron/miniaudio/blob/0.11.26/LICENSE)** (David Reid) offers a choice of the Unlicense or MIT No Attribution (`MIT-0`).

#### Python dependencies

[uv.lock](uv.lock) records the resolved versions. In addition to Piper, VoiceAgent uses these direct runtime dependencies.

| Dependency | License and bundled components |
|---|---|
| NumPy | The installed 2.5.4 distribution declares `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` across its components. |
| SciPy | BSD-3-Clause. The reviewed macOS wheel (1.18.1) includes `libgcc_s` and `libgfortran` (GPL-3.0-or-later with GCC Runtime Library Exception 3.1) and `libquadmath` (LGPL-2.1-or-later). |
| ONNX Runtime | MIT. See the installed `onnxruntime/ThirdPartyNotices.txt` for additional components. |
| sounddevice | MIT. The reviewed macOS installation includes [PortAudio](https://www.portaudio.com/license.html) (MIT). |

Run `uv tree --frozen --no-dev` to inspect indirect runtime dependencies. Before bundling packages, review the license files and native libraries in each target platform’s wheels, including indirect dependencies. This repository does not distribute wheels.

#### Optional tools and models

- **Audio decoding.** VoiceAgent can call macOS `afconvert` or an externally installed [FFmpeg](https://ffmpeg.org/legal.html). FFmpeg’s license depends on its build configuration. Check the specific build before redistributing it.
- **Transcript search.** [Transcript retrieval](scripts/transcript_rag.py) can use a locally installed Ollama embedding model. Check the selected model’s own license and revision separately from Qwen. Keyword search (BM25) works without an embedding model.

#### Native echo cancellation

The optional CMake build compiles WebRTC AEC3 and miniaudio into the same shared library. This repository ships the bridge source and build instructions. If distributing the compiled library, include the WebRTC copyright, conditions and disclaimer in accompanying materials, respect the non-endorsement clause and review the Ooura FFT and JsonCpp notices. The pinned extraction references a missing `PATENTS` file. Verify which [upstream patent grant](https://webrtc.googlesource.com/src/+/refs/heads/main/PATENTS) applies to that revision before shipping binaries.

#### Cori Medium

VoiceAgent uses [Bryce Beattie’s original Cori Medium](https://brycebeattie.com/files/tts/), trained for 640 epochs on approximately 24 hours of LibriVox recordings. The creator lists the voice as public domain. The model and configuration are downloaded separately. The [newer Cori Medium release](https://huggingface.co/rhasspy/piper-voices/blob/main/en/en_GB/cori/medium/MODEL_CARD) has different training provenance.

#### Lessac Medium

The [historical benchmarks](benchmark/results/SUMMARY.md) used `en_US-lessac-medium` from `piper-voices` v1.0.0. The [voice-specific model card](https://huggingface.co/rhasspy/piper-voices/blob/v1.0.0/en/en_US/lessac/medium/MODEL_CARD) links to the [Blizzard 2013 agreement](https://www.cstr.ed.ac.uk/projects/blizzard/2013/lessac_blizzard2013/license.html). Section 1.1 limits use of the original recordings and associated materials to research and excludes commercial use.

The collection’s MIT label and the dataset agreement leave the terms for redistributing this trained model or publishing synthesized audio unclear. Verify permissions for your intended use before sharing either. VoiceAgent’s GPL grant covers its own code.
