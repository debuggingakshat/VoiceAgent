# VoiceAgent

A local voice-agent project focused on measuring and reducing conversational response latency.

**Status:** Local recording, WAV inspection, playback, filtered 48 kHz-to-16 kHz resampling, and local English transcription are verified on the initial macOS target. Speech detection, response generation, synthesis, and formal end-to-end benchmarks are not yet implemented. The architecture below describes the intended system.

## Objective

Build a voice agent that receives spoken input, detects the end of a turn, transcribes speech, generates a response, and plays synthesized audio. Instrument each stage to identify bottlenecks and evaluate an optimization using reproducible before-and-after measurements.

The initial scope is a single-user, English-language conversation running locally without paid inference APIs or hosted infrastructure.

## Proposed architecture

```text
Microphone → Speech detection / endpointing → Speech-to-text
                                                    ↓
Speaker / headphones ← Text-to-speech ← Language model
```

A Python coordinator will manage conversation state, component execution, and timing events. The initial baseline will process each turn sequentially. Streaming and sentence-level synthesis are candidate optimizations, subject to baseline measurements.

| Component | Proposed implementation |
| --- | --- |
| Audio capture and playback | sounddevice and NumPy |
| Voice activity detection | Silero VAD |
| Speech recognition | whisper.cpp v1.9.5 with the local `base.en` model |
| Local language-model inference | Ollama with a small Qwen model |
| Speech synthesis | Piper |
| Instrumentation | Monotonic timestamps and structured event logs |

Component versions and model selections will be documented after compatibility testing. The initial development target is macOS on Apple Silicon. Support for other platforms has not been validated.

## Evaluation plan

Measure the following intervals:

- End of user speech to turn-completion decision.
- Speech-to-text processing time.
- Language-model time to first usable response text and total generation time.
- Text-to-speech time to first available audio.
- End of user speech to response playback onset.

The comparison will include at least 20 interactions per condition, matched inputs and conversation context, separate cold-start measurements, and recorded failures. Results will report median and p95 response latency, stage-level timings, sample counts, and success rates.

Playback timing will distinguish software estimates from independently verified audible onset. Overlapping pipeline stages will be analyzed using their event timeline rather than summed as sequential durations.

No formal end-to-end voice-agent latency results are available yet. Preliminary local STT observations are documented below and will be replaced by the controlled benchmark protocol described above.

## Initial scope and limitations

- Local inference is the default; cloud providers are not required.
- Initial conversations will use headphones and half-duplex operation: the agent will accept a turn and then speak its response.
- Interruptions during playback, echo cancellation, telephony, and multi-user hosting are outside the initial implementation.
- Model and voice licenses will be reviewed before distribution. Model weights and private recordings will not be committed.

## Setup and usage

Prerequisites: Git, [uv](https://docs.astral.sh/uv/), and Python 3.13.16 (uv can provision the pinned interpreter if needed).

```sh
git clone https://github.com/debuggingakshat/VoiceAgent.git
cd VoiceAgent
uv sync --locked
uv run python scripts/check_environment.py
```

Access to this private repository is required to clone it. For an existing checkout, run the last two commands from the project folder.

Expected output reports Python 3.13.16, an active virtual environment, NumPy and sounddevice versions, and the loaded PortAudio version. The check creates a small in-memory sample array; it does not record or play audio. Model integration is not yet verified, and there is no voice-agent demo yet.

`pyproject.toml` declares the project and dependencies; `uv.lock` records the resolved environment. `.python-version` pins the interpreter. The current audio foundation is verified on Python 3.13.16 with NumPy 2.5.4 and sounddevice 0.5.6. Model dependencies will be validated during their respective component stages.

## Audio tools

Record five seconds of mono audio using the current default input:

```sh
uv run python scripts/record_audio.py
```

Select a specific input by unique name fragment or numeric device index:

```sh
uv run python scripts/record_audio.py --input-device "MacBook Air Microphone"
```

The recorder uses the selected device's native sample rate, processes samples as `float32`, and saves a timestamped PCM 16-bit WAV under `recordings/raw/`. It prints the captured shape, peak amplitude, and RMS amplitude after completion.

Inspect a recording without producing sound:

```sh
uv run python scripts/play_audio.py recordings/raw/<recording>.wav --inspect-only
```

Play the same file through the current default output:

```sh
uv run python scripts/play_audio.py recordings/raw/<recording>.wav
```

Create private examples demonstrating excessive gain/clipping and incorrect sample-rate metadata:

```sh
uv run python scripts/create_audio_examples.py recordings/raw/<recording>.wav
```

Recordings and derived audio are excluded from Git. Begin playback at a modest system volume, especially for deliberately amplified diagnostic files. The diagnostic examples do not perform real resampling.

Create a filtered 16 kHz speech-processing copy while preserving the source:

```sh
uv run python scripts/resample_audio.py recordings/raw/<recording>.wav
```

The converter uses SciPy's polyphase resampler to apply anti-alias filtering before changing the sample rate. A five-second 48 kHz mono input contains 240,000 frames; its corresponding 16 kHz output contains 80,000 frames and remains five seconds long. Processed files are written under the ignored `recordings/processed/` directory by default.

## Local speech-to-text setup

Speech recognition uses the official [whisper.cpp](https://github.com/ggml-org/whisper.cpp) runtime and its English-only `base.en` model. The third-party source, generated build files, model weights, and recordings remain local under the ignored `external/` and `recordings/` directories.

On macOS, install Xcode Command Line Tools and CMake first. With Homebrew, CMake can be installed with `brew install cmake`.

Clone and pin the external runtime from the project root:

```sh
mkdir -p external
git clone https://github.com/ggml-org/whisper.cpp.git external/whisper.cpp
cd external/whisper.cpp
git switch --detach v1.9.5
cmake -B build
cmake --build build -j --config Release
```

Download the selected model from the pinned runtime directory:

```sh
sh ./models/download-ggml-model.sh base.en
```

For reproducibility, the selected source revision is `v1.9.5` at commit `d1be6fde11ac6e0407606b4e42fe72d34add8037`. The expected SHA-256 for `models/ggml-base.en.bin` is:

```text
a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002
```

Return to the project root and transcribe a private processed WAV:

```sh
cd ../..
./external/whisper.cpp/build/bin/whisper-cli \
  --model ./external/whisper.cpp/models/ggml-base.en.bin \
  --file recordings/processed/<recording>_16000hz.wav \
  --language en
```

For repeated turns, keep the model loaded in a loopback-only server:

```sh
./external/whisper.cpp/build/bin/whisper-server \
  --host 127.0.0.1 \
  --port 8080 \
  --model ./external/whisper.cpp/models/ggml-base.en.bin \
  --language en \
  --threads 4
```

`127.0.0.1` makes the server reachable only from the same machine. It is a local development service, not an authenticated production API. A future coordinator will start it, check readiness, send requests with timeouts, and terminate it cleanly.

### Preliminary STT observations

The following are single warm-run observations on the initial Apple Silicon development target, using the same local `base.en` model and controlled 16 kHz WAV inputs. They are not median, p95, or full-agent results.

| Audio duration | Fresh CLI process | Persistent local server request |
| --- | ---: | ---: |
| 5 seconds | 0.41 s | 0.20 s |
| 15 seconds | 0.69 s | 0.32 s |

The persistent service avoided repeated process and model-loading overhead. Model startup remains a distinct cold-start cost. A formal benchmark will use at least 20 matched interactions, define warm-up and percentile calculations in advance, and measure the complete speech-to-response pipeline.

## Development

Changes are organized into focused commits and pushed at verified functional milestones. Relevant checks and documentation updates accompany each milestone. Benchmark results will identify the code revision, model configuration, and measurement protocol used.
