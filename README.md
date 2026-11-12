# VoiceAgent

A local voice-agent project focused on measuring and reducing conversational response latency.

**Status:** Local recording, WAV inspection, playback, and filtered 48 kHz-to-16 kHz resampling are verified on the initial macOS target. Speech detection, transcription, response generation, synthesis, and benchmarks are not yet implemented. The architecture below describes the intended system.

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
| Speech recognition | whisper.cpp |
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

No latency results are available yet.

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

## Development

Changes are organized into focused commits and pushed at verified functional milestones. Relevant checks and documentation updates accompany each milestone. Benchmark results will identify the code revision, model configuration, and measurement protocol used.
