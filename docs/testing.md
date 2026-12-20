# Verification and replay

Complete [setup](setup.md) before running local models. All commands run from the repository root.

## Platform coverage

Development and live audio testing use macOS on Apple Silicon. [Windows and Linux validation](setup.md#windows-and-linux-validation) is still pending. `scripts/test_platforms.py` checks platform selection with simulated inputs. It cannot establish driver compatibility, microphone access or echo performance. The standalone POSIX terminal, CoreAudio and macOS integration tests require their respective environments.

## Tests

Run unit tests first. Some standalone scripts below require local models, microphone access or speakers and may play audio.

```bash
uv run --offline --frozen python -m unittest discover -s scripts
```

```bash
# PortAudio abort and duplex checks (plays tones and opens the microphone)
uv run python scripts/test_audio_abort.py

# Device selection and simulated disconnects
uv run python scripts/test_device_switching.py

# Acoustic ducking & two-tier interruption state machine
uv run python scripts/test_audio_ducking.py

# Micro-STT continuer vs. abort command classification
uv run python scripts/test_backchannel_classification.py

# Full-duplex continuer recovery, abort & bounded sentence and clause rewind
uv run python scripts/test_backchannel_discrimination.py

# Conversational disfluency self-correction & latency benchmark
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

# Audio file transcription pipeline, Silero scan, opt-in export, subtitles & PTY menu
uv run python scripts/test_transcribe_file.py
uv run python scripts/transcribe_file.py --test

# Local SQLite transcript RAG index, hybrid BM25+vector latency, subtitles & live Voice Q&A citations
uv run python scripts/transcript_rag.py --test
uv run python scripts/test_transcript_rag.py
```

---

## Additional checks

Discovery runs unittest cases. Standalone scripts above exercise additional paths. The PortAudio abort timer measures how long the call takes to return. Physical speaker cutoff requires a separate acoustic measurement. The WebRTC test uses a simulated room unless you pass `--live`.

For a focused check without hardware or model inference, run the following commands.

```bash
uv run --offline --frozen python -m unittest discover -s scripts -p test_audio_concurrency.py
uv run --offline --frozen python -m unittest discover -s scripts -p test_standard_playback.py
```

These inject capture and decoder timeouts, stalled playback, device loss during cancellation, recognition failures and a stop during resampling. The separate persistent audio test checks sample continuity from the opening word through the capture handoff. It reports a missing “Wait” with the uncut Whisper result for comparison. Inspect that diagnostic when evaluating recognition accuracy. A passing transport test alone cannot establish word accuracy.

On macOS, exercise the native gain ramp and cancellation without opening an audio device. The optional type checkers run in isolated tool environments and may require a first download. Run from a checkout with the project environment at `.venv`.

```bash
mkdir -p local-data
clang -fsanitize=address,undefined scripts/test_vpio_gain.c -framework AudioToolbox -framework CoreAudio -o local-data/test_vpio_gain
./local-data/test_vpio_gain
uvx pyright@1.1.414 --pythonpath .venv/bin/python scripts
uvx pyrefly@1.5.3 check --python-interpreter-path "$PWD/.venv/bin/python" scripts
```

## Conversation and data checks

```bash
uv run --offline --frozen python -m unittest discover -s scripts -p test_conversation_data.py
uv run --offline --frozen python -m unittest discover -s scripts -p test_mic_monitor.py
uv run --offline --frozen python scripts/turn_predictor.py --test
```

These checks use synthetic frames, temporary files and fake actions. They cover pause resets, history, declined and interrupted tool calls, timer cleanup, metadata filtering and SQLite rollback. The index tests verify that each operation closes its connection, including after failed writes and schema initialization errors. The built-in utility self-test uses sample clipboard text. The standalone tool and retrieval suites use local models and run their optional Pyrefly step only when it is on PATH. Use the pinned command above for a separate type check.

The 30-minute fixture checks chunking and memory use. Shorter recordings exercise end-to-end transcription. Neither check measures word accuracy on a full 30-minute conversation.

## Terminal output

`test_compact.py` uses simulated model output and playback to check token delivery, interruption, resumption, telemetry and confirmation failures. The standalone file suite checks both default and compact CLI routing with local speech recognition.

## File transcription checks

The 30-minute endurance case in `test_transcribe_file.py` measures speech detection and chunk planning. Its five-second target applies to the scan on the development Mac. The suite exercises Whisper separately on a shorter recording. The picker tests simulate selection and cancellation.

For a separate end-to-end check, a 30-minute WAV contained 90 repetitions of a two-sentence Cori passage spaced 20 seconds apart. Replaying the same file through `--transcribe` retained 3 passages before the pause reset and all 90 after it. This checks passage retention. The file contains substantial silence and does not establish accuracy or speed for a continuous meeting.

## Benchmarks

Sanitized JSON Lines datasets and methodology notes for both tasks live under [benchmark/results/](../benchmark/results/SUMMARY.md).

### Compare saved runs and generate a fresh replay

A fixture is a saved WAV that plays the user's part. Keep the same files for both runs. Historical Task 1 results used Lessac Medium for replies. The original fixture generator also defaulted to Lessac, but it allowed overrides and saved no per-file voice record. Legacy inputs are therefore labeled unknown.

New sets default to Cori Medium. The generator records the input model, configuration, prompt manifest and WAV hashes in a local `fixtures.json`. The runner checks the manifest and audio against that record and logs reply identity separately. Use `--model` during generation to select the input voice. The paired runner uses Cori for replies. Only the older `run_benchmark.py` accepts `--piper-model`. To create a separate set, supply a fresh `--output-dir` under `recordings/` and pass that same directory as `--audio-dir` to both runs.

```bash
# Report warm Cori trials from sanitized records
uv run python scripts/report_pairs.py benchmark/results/task1_cori_1216.jsonl
uv run python scripts/report_pairs.py benchmark/results/task1_cori_800.jsonl

# Historical Lessac comparison
uv run python scripts/compare_benchmarks.py \
  --baseline benchmark/results/task1_baseline.jsonl \
  --optimized benchmark/results/task1_streaming_optimized.jsonl

# Start Ollama with Qwen installed. The replay needs a working output device.
# Generate once on a fresh checkout. Skip generation when reusing existing inputs.
uv run python scripts/prepare_benchmark_audio.py
# Use fresh log names. Private logs include transcripts and responses.
uv run python scripts/benchmark_pairs.py --silence-ms 1216 --log local-data/replay1216.jsonl
uv run python scripts/report_pairs.py local-data/replay1216.jsonl

# Component ablation & Task 2 interruption benchmarks
uv run python scripts/compare_stt_engines.py
uv run python scripts/benchmark_streaming_stt.py
uv run python scripts/compare_chunking_modes.py
uv run python scripts/benchmark_turn_prediction.py
uv run python scripts/benchmark_interruption.py --volume 0
```

The paired runner and the five component and interruption commands above refuse to overwrite a log. Use a new `--log` for paired runs or a new `--log-file` for each component and interruption rerun. The older `run_benchmark.py` appends telemetry, so choose a fresh `--log` for each session. Its comparison requires a single session per file with matching ordered turn IDs, prompts and settings. Check the reported early cutoffs before interpreting the historical totals.

On private paired logs the report lists prompt IDs with differing transcripts or replies without printing the text. These pairs stay in the timing sample. A difference can affect later turns that share history. Sanitized logs cannot establish text parity. Do not concatenate independent runs, even if they have the same settings.

Check the complete pair count and exclusions before comparing timings. The interruption test uses synthetic input and a muted output stream at `--volume 0`. Other tests may produce sound.

### Review a paired export

Keep raw logs under the ignored `local-data/` directory. They can include transcripts, replies and error messages. For the paired replay above, create a separate review copy with a new filename.

```bash
uv run --offline --frozen python scripts/report_pairs.py local-data/replay1216.jsonl --export local-data/review1216.jsonl
```

The exporter checks pair consistency before masking custom voice filenames as `custom`. It omits transcripts and replies, replaces errors with categories and accepts only the reviewed Qwen and loopback Whisper identifiers. Review the output before sharing. SHA-256 fingerprints can link runs to known inputs and models. Check exclusions and use synthetic fixtures for public comparisons.

This command only covers paired replays. Older benchmark formats can contain sample prompts, text fragments and filenames. Review those separately and keep personal recordings and live telemetry private.

## Short-utterance tests

The scripted interruption benchmark measures cancellation under controlled conditions. A separate diagnostic asked how reliably Whisper base.en recognizes brief speech during playback. The recordings came from one speaker and remain private. The following observations cannot be reproduced from the public benchmark fixtures alone.

At one frame alignment, 33 of 43 complete utterances matched the prompt after case and punctuation normalization. Joining transcripts from detected speech bursts gave 24 matches. All five standalone “stop” recordings matched in full and none matched after cropping. Adding 160 ms of preceding audio recovered all five but increased false interruption flags on acknowledgements from 3 to 5 out of 15. Adding silence alone recovered none of the five.

We shifted each recording by 0 through 28 ms in 4 ms steps relative to the 32 ms speech detector frames. Each shift reuses the same speech. The first set contained 43 spoken takes and one silent control. A second set contained 17 new spoken takes and one silent control. The baseline classified each qualifying burst independently. Broad recovery tried every burst again with context and accepted explicit commands. Targeted recovery retried selected short single words and “oh” with 160 ms of preceding audio, or joined an empty fragment to a nearby acknowledgement.

| Set and policy | Exact spoken matches | Missed interruptions | False interruptions on acknowledgements | Median / p95 per burst |
|---|---:|---:|---:|---:|
| Initial baseline | 194/344 | 8/224 | 17/120 | 79.5 / 90.6 ms |
| Initial broad | 238/344 | 1/224 | 17/120 | 159.1 / 179.4 ms |
| Initial targeted | 222/344 | 0/224 | 17/120 | 81.4 / 158.7 ms |
| Fresh baseline | 89/136 | 1/64 | 4/40 | 83.2 / 93.2 ms |
| Fresh targeted | 90/136 | 0/64 | 4/40 | 83.8 / 164.2 ms |

An interruption means at least one burst was classified as taking the floor. A wrong transcript can still trigger that action. Timing sums classifier calls including retries and excludes live scheduling, speaker cutoff and resumption. Both silent controls stayed quiet across all shifts.

Broad recovery overwrote a correct “but hold on” twice. Preserving existing explicit commands avoided those losses but reduced exact matches to 223/344. Targeted recovery retried 72 of 471 initial bursts and 20 of 192 fresh bursts. On the fresh set all three changed decisions came from one “yeah … stop” recording. Both policies heard “shop” as “stop” at five offsets and “weight” as “wait” at all eight. “Uh-huh” accounted for three false interruptions and “oh” for one.

The live policy remains unchanged. The small fresh gain and higher tail latency do not justify expanding retries. These replays omit concurrent playback, echo, asynchronous previews and sustained-speech handling. They cannot establish general accuracy across speakers, devices or rooms. No larger recognition model was compared.
