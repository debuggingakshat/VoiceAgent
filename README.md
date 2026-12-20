# VoiceAgent

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB)](pyproject.toml)
[![Tested on macOS with Apple Silicon](https://img.shields.io/badge/tested-macOS%20%C2%B7%20Apple%20Silicon-353535)](docs/setup.md)
[![GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-276749)](LICENSE)

**Talk to a local English voice assistant, interrupt it mid-sentence, or ask questions about a recording.** VoiceAgent runs Whisper, Qwen and Piper locally. After setup, conversation and transcription work offline without API keys.

**Tested on macOS with Apple Silicon.** [Windows and Linux](docs/setup.md#windows-and-linux-validation) are experimental. Native builds and live audio still need testing on both platforms.

[Architecture](#system-architecture) · [Quick start](#quick-start) · [Examples](#usage-examples) · [Benchmarks](#performance-benchmarks) · [Testing](#development-and-testing) · [License](#license--attribution)

## System architecture

The microphone stays active while the assistant speaks. The [coordinator](scripts/run_agent.py) decides when to answer, while the [streaming pipeline](scripts/streaming_pipeline.py) monitors incoming speech and can change playback before the next turn begins.

```mermaid
flowchart TD
    Mic[Microphone] --> IO[Duplex backend with echo cancellation when available]
    IO --> VAD[Silero speech detection at 16 kHz]
    VAD --> STT[Rolling Whisper requests on localhost]
    VAD --> End[Turn prediction and silence timer]
    STT --> End
    End --> Turn[Finalize transcript and handle corrections]
    Turn --> Chat[Local Qwen via Ollama]
    Turn --> KB[Optional transcript retrieval]
    KB --> Chat
    Chat --> Tools[Validate optional tool requests]
    Tools -->|Local queries and timers| Dispatch[Check cancellation and dispatch]
    Tools -->|App, URL or reminder| Gate{Spoken approval}
    Gate -->|Yes| Dispatch
    Gate -->|Refused or unclear| EndTools[Disable tools for the rest of this turn]
    EndTools --> Chat
    Dispatch --> Chat
    Turn --> Resume[Resume saved reply on request]
    Resume --> Piper
    Chat --> Piper[Cori Medium in process at 22050 Hz]
    Piper --> Queue[Resample and queue output at 48 kHz on preferred VPIO route]
    Queue --> IO
    IO --> Speakers[Speakers]
    VAD --> Monitor[During playback classify user speech]
    Monitor -->|Lower volume, restore or cancel| Queue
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

## Performance benchmarks

On an Apple M3, streaming reached the first output signal earlier in **19 of 20** warm paired replays. Each pair used the same recorded input and a fixed 1,216 ms silence threshold. The sequential path waited for a complete response before playback. The streaming path overlapped generation and synthesis.

| Estimated response onset | Median | p95 |
|---|---:|---:|
| Sequential | 2,119 ms | 2,443 ms |
| Phrase streaming | 1,765 ms | 1,875 ms |

In this recorded run the median saving **within a pair** was 316.6 ms. Individual runs vary with model load, caching and generated reply length. Timing starts at the last active input window and ends at the first signal in a muted output callback. Speaker latency is excluded. Live mode uses adaptive endpointing and rolling recognition, so these numbers describe the replay configuration only.

The [initial 800 ms run](benchmark/results/task1_cori_800.jsonl) yielded 17 usable pairs. Two endpoints cut speech short and one transcript was rejected. Both runs and their exclusions are in the [methodology and results](benchmark/results/SUMMARY.md).

In a [separate interruption test](benchmark/results/task2_cori_callback.jsonl), all ten scripted interruptions triggered an abort and both noise bursts were ignored. Median time from the first qualifying speech decision to the abort call returning was **266 ms**. Physical silence can occur later.

### Verify the published numbers

From the project root, Python 3.13 can summarize the checked-in records without models or audio hardware.

```bash
python3 scripts/report_pairs.py benchmark/results/task1_cori_1216.jsonl
python3 scripts/report_pairs.py benchmark/results/task1_cori_800.jsonl
```

For a new run, follow the [replay instructions](docs/testing.md). New fixtures use Cori by default. The original input voice was unrecorded, so new audio will differ.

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

#### Lessac Medium

The [historical Lessac runs](benchmark/results/SUMMARY.md#2-historical-lessac-report) used `en_US-lessac-medium` from `piper-voices` v1.0.0. The [voice-specific model card](https://huggingface.co/rhasspy/piper-voices/blob/v1.0.0/en/en_US/lessac/medium/MODEL_CARD) links to the [Blizzard 2013 agreement](https://www.cstr.ed.ac.uk/projects/blizzard/2013/lessac_blizzard2013/license.html). Section 1.1 limits use of the original recordings and associated materials to research and excludes commercial use.

The collection’s MIT label and the dataset agreement leave the terms for redistributing this trained model or publishing synthesized audio unclear. Verify permissions for your intended use before sharing either. VoiceAgent’s GPL grant covers its own code.
