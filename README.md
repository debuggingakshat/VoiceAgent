# VoiceAgent

[![Benchmarks](https://img.shields.io/badge/Benchmarks-A35115?style=flat)](#performance-benchmarks)
[![Architecture](https://img.shields.io/badge/Architecture-305E9C?style=flat)](#system-architecture)
[![Quick start](https://img.shields.io/badge/Quick%20start-217343?style=flat)](#quick-start)
[![Examples](https://img.shields.io/badge/Examples-7050A5?style=flat)](#usage-examples)
[![Privacy](https://img.shields.io/badge/Privacy-914C64?style=flat)](#privacy-and-operational-limits)
[![Testing](https://img.shields.io/badge/Testing-08756F?style=flat)](#development-and-testing)
[![License](https://img.shields.io/badge/License-505B69?style=flat)](#license--attribution)

**Talk to a local English voice assistant, interrupt it mid-sentence, or ask questions about a recording.** VoiceAgent runs Whisper, Qwen and Piper locally. After setup, conversation and transcription work offline without API keys.

**Tested on macOS with Apple Silicon.** [Windows and Linux](docs/setup.md#windows-and-linux-validation) are experimental. Native builds and live audio still need testing on both platforms.

## Performance benchmarks

Phrase streaming produced the first output signal earlier in **19 of 20** paired replays on an Apple M3. The median time saved per prompt was **316.6 ms**.

### Response latency

The sequential pipeline sends Qwen’s complete reply to Piper. Phrase streaming sends a shorter first request, so Piper can start speaking while Qwen generates the rest.

| Metric | Sequential | Phrase streaming | Reduction |
|---|---:|---:|---:|
| Response onset · median | 2,119 ms | 1,765 ms | **16.7%** |
| Response onset · p95 | 2,443 ms | 1,875 ms | **23.3%** |
| Transcription end to synthesis request · median | 528.42 ms | 253.68 ms | **52.0%** |
| Synthesis request to first audio chunk · median | 109.19 ms | 48.20 ms | **55.9%** |

In each [warm replay pair](benchmark/results/task1_cori_1216.jsonl), both pipelines used the same recording and a fixed 1,216 ms silence threshold. Response onset measures time from the estimated end of speech to the first signal in a muted audio callback. It excludes speaker delay. Live conversations use adaptive timing and rolling speech recognition.

### Interruption handling

| Measure | Result |
|---|---:|
| Scripted interruptions that triggered an abort | **10/10** |
| Noise bursts ignored | **2/2** |
| Interruption handling · median | **266 ms** |
| Interruption handling · p95 (slowest of 10) | 275 ms |

The [isolated playback test](benchmark/results/task2_cori_callback.jsonl) injected two speech clips at different points during playback and repeated one noise burst at two offsets. Timing runs from the first qualifying speech detection until the playback abort call returns. Audible silence can follow later. The [live agent](docs/architecture.md#4-acknowledgements-and-interruptions) also classifies acknowledgements before deciding whether to stop.

### Speech recognition and file transcription

- **Whisper transcription.** In a [separate 10-clip comparison](benchmark/results/ablation_stt_cli_vs_server.jsonl), a warm local Whisper server reduced median transcription time by **59.5%** (507.51 ms to 205.42 ms) versus launching the CLI for each clip.
- **Long recordings.** The [file transcription pipeline](docs/usage.md#file-transcription) processed a **30-minute synthetic WAV** end to end. Longer files may need more time, memory and temporary storage.

<details>
<summary><strong>Verify the published numbers</strong></summary>

Run these commands with Python 3.13 to recompute the response latency percentiles from the saved records without models or audio hardware.

```bash
python3 scripts/report_pairs.py benchmark/results/task1_cori_1216.jsonl
python3 scripts/report_pairs.py benchmark/results/task1_cori_800.jsonl
```

The [initial 800 ms run](benchmark/results/task1_cori_800.jsonl) yielded 17 usable pairs. The detector ended two turns early and one transcript was rejected. See [methodology and exclusions](benchmark/results/SUMMARY.md) for details.

For a new run, follow the [replay instructions](docs/testing.md). New fixtures use Cori by default. The original fixture metadata did not identify the input voice, so new audio may differ.

</details>

## System architecture

The microphone stays active while the assistant speaks. The [coordinator](scripts/run_agent.py) decides when to answer, while the [streaming pipeline](scripts/streaming_pipeline.py) monitors incoming speech and can change playback before the next turn begins.

```mermaid
flowchart TD
    Mic["Microphone"] --> IO["Duplex audio<br/>Optional echo<br/>cancellation"]
    IO --> VAD["Silero VAD<br/>16 kHz"]
    VAD --> STT["Local Whisper<br/>Rolling STT"]
    VAD --> End["Predict turn end<br/>Track silence"]
    STT --> End
    End --> Turn["Correct and<br/>finalize text"]
    Turn --> Chat["Local Qwen<br/>via Ollama"]
    Turn --> KB["Optional<br/>transcript<br/>retrieval"]
    KB --> Chat
    Chat --> Tools["Validate<br/>tool requests"]
    Tools -->|Local queries and timers| Dispatch["Check for<br/>cancellation<br/>then dispatch"]
    Tools -->|App, URL or reminder| Gate{"Spoken<br/>approval?"}
    Gate -->|Yes| Dispatch
    Gate -->|Refused or unclear| EndTools["Disable tools<br/>for this turn"]
    EndTools --> Chat
    Dispatch --> Chat
    Turn --> Resume["Resume<br/>saved reply"]
    Resume --> Piper
    Chat --> Piper["Piper TTS<br/>Cori Medium<br/>22.05 kHz"]
    Piper --> Queue["Resample and<br/>queue audio"]
    Queue --> IO
    IO --> Speakers["Speakers"]
    VAD --> Monitor["Classify speech<br/>during playback"]
    Monitor -->|Duck, restore or stop| Queue
```

[Detailed architecture](docs/architecture.md) · [Simplified view](docs/architecture.md#how-a-turn-works) · [File transcription](docs/architecture.md#9-file-transcription) · [Transcript retrieval](docs/architecture.md#10-transcript-questions)

## Quick start

Follow the [Apple Silicon setup guide](docs/setup.md) to install the locked dependencies, build whisper.cpp and download the models. Then open the terminal launcher from the repository root.

```bash
uv run --offline --frozen python scripts/run_agent.py
```

| Choose | Try it |
|---|---|
| **Live Voice Agent** | Ask a question, interrupt the reply and say “Continue” to resume. |
| **Audio File Transcription** | Pick a local file, export text or subtitles, and optionally index it for spoken questions. |
| **Quit** | Close the launcher. |

Use ↑ and ↓, then Enter, or type a number when the terminal shows a numbered menu. Add [`--compact`](docs/usage.md#compact-display) for a shorter launcher, conversation without latency scorecards and a single transcript at the end of file processing.

## Usage examples

These examples use a POSIX shell. See the [command reference](docs/usage.md) for all options.

### Try an interruption

Start a live session with local tools disabled.

```bash
OLLAMA_NO_CLOUD=1 uv run --offline --frozen python scripts/run_agent.py --live --no-tools
```

1. Ask **“How do tides work?”** and wait for speech to begin.
2. Say **“Hold on”** while the assistant is speaking. Once it stops, say **“Continue.”**
3. Say **“Goodbye”** or press **Ctrl+C** to end the session.

On resumption, the agent normally repeats at most 12 words. If the agent hears its own voice, check the selected audio backend and try headphones.

### Transcribe a recording

Choose **Audio File Transcription** and press Enter at the empty path prompt to open the file picker. You can also drag a recording into the terminal or pass a path directly.

```bash
uv run --offline --frozen python scripts/run_agent.py --transcribe "$HOME/Downloads/meeting.m4a"
```

The transcript prints as speech is recognized. Use `--format srt` or `--format vtt` for subtitles and `--no-save-prompt` for terminal-only transcription. See [formats, duration and exports](docs/usage.md#file-transcription) before processing long recordings.

### Ask questions about a recording

After transcribing a meeting, answer **yes** to `Index transcript for Voice Q&A? [y/N]`. This saves timestamped text in a local **SQLite** database at `transcripts/.index.db`. Indexing is optional and separate from exporting a transcript file.

Start a voice session with the most recently indexed recording and ask “What did the speakers decide about the launch date?”

```bash
uv run --offline --frozen python scripts/run_agent.py --live --use-last-transcript --no-tools
```

VoiceAgent uses **retrieval-augmented generation (RAG)** to answer. It searches the transcript with BM25 keyword ranking and gives Qwen the most relevant excerpts. A supported local Ollama embedding model can add semantic search. Keyword search works on its own.

Use [`--kb`](docs/usage.md) to choose a different source. See [how transcript retrieval works](docs/architecture.md#10-transcript-questions).

## Privacy and operational limits

- Short speech can trigger the wrong action. For example, Whisper sometimes heard “shop” as “stop”. See [short-utterance tests](docs/testing.md#short-utterance-tests) for observed failures and retry costs.
- Local inference needs no paid API after setup. Initial installation and model downloads require network access. An already-running Ollama server retains its own settings.
- Live sessions can write audio under `recordings/` and telemetry under `logs/`. Saved transcripts and the local search index live under `transcripts/`. These directories are Git-ignored. Review files before sharing them.
- Tools are enabled by default and can search workspace notes. On macOS they can also read the clipboard. Opening URLs or apps and creating reminders on macOS require confirmation. Use `--no-tools` to disable them.
- On Windows and Linux, VoiceAgent attempts to use WebRTC AEC3 and miniaudio for echo cancellation. We tested this bridge on macOS only. If the agent falls back to sounddevice, use headphones because that path lacks echo cancellation.

## Development and testing

After installing the locked dependencies, run the unit suite and check the launcher options from the repository root.

```bash
uv run --offline --frozen python -m unittest discover -s scripts
uv run --offline --frozen python scripts/run_agent.py --help
```

Start with the [audio backend](scripts/audio_backend.py), [native audio bridges](src/audio/), [transcription client](scripts/transcribe_audio.py), [Ollama client](scripts/chat_with_ollama.py) or [paired benchmark runner](scripts/benchmark_pairs.py). Some standalone tests use real audio devices. See the [testing guide](docs/testing.md) before running them.

## License & Attribution

Copyright (C) 2026 Akshat

You may redistribute and modify VoiceAgent’s own source code under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 or, at your option, any later version (**GPL-3.0-or-later**).

VoiceAgent is distributed without any warranty, including implied warranties of merchantability or fitness for a particular purpose. See the [full license](LICENSE) for details.

### Third-Party Components, Models & Redistribution Notes

This checkout contains source, build instructions, documentation, benchmark prompts and measurement records. Setup obtains dependencies and model files separately. The repository includes no model weights, voice recordings, Python wheels or compiled audio bridges. Third-party components retain their own licenses.

For older revisions, consult the license in that checkout. The [license change](https://github.com/debuggingakshat/VoiceAgent/commit/5b17fd175e241865df3ad0977250611a4aee00fe) replaced the earlier MIT notice for VoiceAgent code.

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

The locked indirect runtime packages declare the following licenses in the reviewed environment.

| Packages | Declared license |
|---|---|
| cffi | MIT-0 |
| flatbuffers | Apache-2.0 |
| packaging | Apache-2.0 OR BSD-2-Clause |
| pathvalidate | MIT |
| protobuf, pycparser | BSD-3-Clause |

The development group adds scipy-stubs, numpy-typing-compat and optype (BSD-3-Clause). Package declarations describe the reviewed versions. Bundled native components can carry additional notices.

Run `uv tree --frozen --no-dev` to inspect indirect runtime dependencies. Before bundling packages, review the license files and native libraries in each target platform’s wheels, including indirect dependencies. This repository does not distribute wheels.

#### Optional tools and models

- **Audio decoding.** VoiceAgent can call macOS `afconvert` or an externally installed [FFmpeg](https://ffmpeg.org/legal.html). FFmpeg’s license depends on its build configuration. Check the specific build before redistributing it.
- **Transcript search.** [Transcript retrieval](scripts/transcript_rag.py) can use a locally installed Ollama embedding model. Check the selected model’s own license and revision separately from Qwen. Keyword search (BM25) works without an embedding model.

#### Native echo cancellation

The optional CMake build compiles WebRTC AEC3 and miniaudio into the same shared library. This repository ships the bridge source and build instructions. If distributing the compiled library, include the WebRTC copyright, conditions and disclaimer in accompanying materials, respect the non-endorsement clause and review the Ooura FFT and JsonCpp notices. The pinned extraction references a missing `PATENTS` file. Verify which [upstream patent grant](https://webrtc.googlesource.com/src/+/refs/heads/main/PATENTS) applies to that revision before shipping binaries.

#### Cori Medium

VoiceAgent uses [Bryce Beattie’s original Cori Medium](https://brycebeattie.com/files/tts/), trained for 640 epochs on approximately 24 hours of LibriVox recordings. The creator lists the voice as public domain. The model and configuration are downloaded separately. The [newer Cori Medium release](https://huggingface.co/rhasspy/piper-voices/blob/main/en/en_GB/cori/medium/MODEL_CARD) has different training provenance.

The published Cori replay uses Cori for output. Its frozen input voice was not recorded in the fixture metadata. The repository contains measurement records only for these runs.
