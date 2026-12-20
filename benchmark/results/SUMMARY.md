# Sanitized Benchmark Records, Summaries & Methodology (Task 1 & Task 2)

This directory contains sanitized, reproducible JSON Lines telemetry from local experiments alongside raw methodology notes so external reviewers can inspect turn-level data and re-run comparison summaries locally.

The Cori exports omit transcripts, replies, absolute paths and clock timestamps. Historical records include scripted prompt labels and fragments of synthetic speech.

---

## Cori Medium paired replay

Run `uv run python scripts/report_pairs.py benchmark/results/task1_cori_1216.jsonl` to recompute the main comparison. Use `task1_cori_800.jsonl` for the initial run. Each file contains two excluded warm-up rows and 20 measured pairs. These are warm tests. Neither measures cold start.

| Stage in ms, 1,216 ms silence | Sequential median / p95 | Phrase streaming median / p95 |
|---|---:|---:|
| Estimated end of speech to decision | 1272 / 1304 | 1272 / 1304 |
| Whisper request | 141 / 251 | 145 / 209 |
| Qwen first text | 62 / 156 | 75 / 156 |
| Qwen full generation | 528 / 742 | 521 / 810 |
| End of transcription to synthesis request | 528 / 742 | 254 / 306 |
| Piper request to first audio | 109 / 143 | 48 / 81 |
| First audio to output signal | 46 / 54 | 43 / 50 |
| **Estimated end of speech to output signal** | **2119 / 2443** | **1765 / 1875** |

Streaming won 19/20 pairs. The one-word greeting was 1.8 ms slower. Median within-prompt saving was 316.6 ms. The difference between group medians was 353.7 ms. Percentiles use nearest rank for p95 (19th of 20). Compute totals per turn because generation overlaps synthesis and medians do not add.

- Replayed identical frozen 16 kHz WAVs with unknown input voice, matching hashes across runs. Silero decisions use a simulated 32 ms frame clock. Estimate speech end from the last active 20 ms RMS window using a floor of 0.005 and three times estimated noise. Neither configuration streams STT. Both use persistent Whisper base.en, local Qwen3 4B Instruct (temperature zero, seed 42) and Cori Medium. Piper audio can vary.
- Sequential waits for the full reply and synthesis. Streaming starts Piper on phrases. Both use the standard 16 kHz output backend. Timestamp the first sample of magnitude at least 0.005 using callback entry plus sample offset, then mute the buffer. This excludes device and acoustic delay. It does not measure live VPIO latency.
- Independent histories, alternating order, ten pairs each way. Median savings were 307 ms streaming first and 320 ms streaming second. Prompt caching remains possible. Both modes returned matching transcripts and replies in the complete run. This checks parity, not transcription accuracy.
- Initial 800 ms experiment completed 17/20 pairs. Sequential median/p95 were 1679/1917 ms and streamed 1327/1626 ms. ID 3 was filtered as a possible silence artifact. IDs 12 and 13 ended mid-question. Both sides of each failed pair remain in the records and are excluded from statistics.
- Follow-up added a confirmed-speech check for short courtesies and waited 1,216 ms, retaining only 800 ms trailing silence for Whisper. All pairs completed. The longer wait is experimental. Compare modes within each run because both the input handling and eligible sample changed. A fresh 800 ms run uses the corrected filter.

## 1. Historical environment and model manifest

| Item | Configuration Used in Measured Runs |
|---|---|
| **Hardware** | Apple Silicon MacBook Air (M-Series, Unified Memory) |
| **OS / Python** | macOS + Python 3.13 (`uv`) |
| **VAD** | Silero VAD ONNX (original tag unrecorded, setup checksum matches v6.2.1), `512` samples / `32 ms` frames @ `16 kHz` |
| **STT** | `whisper.cpp` `base.en` (`ggml-base.en.bin`, `whisper-cli` vs persistent loopback `whisper-server` @ `127.0.0.1:8080`) |
| **LLM** | Ollama local server (`qwen3:4b-instruct`, `127.0.0.1:11434`, `think: False`) |
| **TTS** | Piper ONNX (`en_US-lessac-medium.onnx`, `22.05 kHz`) via persistent `sounddevice` / CoreAudio stream |

---

## 2. Historical Lessac report

VoiceAgent now uses Cori Medium. You can compare the saved results below without installing Lessac or generating audio.

```bash
uv run python scripts/compare_benchmarks.py \
  --baseline benchmark/results/task1_baseline.jsonl \
  --optimized benchmark/results/task1_streaming_optimized.jsonl
```

For new Cori measurements follow the [paired replay instructions](../../docs/testing.md#compare-saved-runs-and-generate-a-fresh-replay). New fixtures use the current voice and cannot recreate the historical inputs exactly. The older comparison uses a reconstructed sequential estimate, detailed in section 5.

### Historical voice and licensing

These historical runs used `en_US-lessac-medium` from `piper-voices` v1.0.0. The [voice-specific model card](https://huggingface.co/rhasspy/piper-voices/blob/v1.0.0/en/en_US/lessac/medium/MODEL_CARD) links to the [Blizzard 2013 agreement](https://www.cstr.ed.ac.uk/projects/blizzard/2013/lessac_blizzard2013/license.html). Section 1.1 limits use of the original recordings and associated materials to research and excludes commercial use.

The collection’s MIT label and the dataset agreement leave the terms for redistributing this trained model or publishing synthesized audio unclear. Verify permissions for your intended use before sharing either. VoiceAgent’s GPL grant covers its own code.

## 3. Historical Lessac Task 1 Summary — Turn-Taking Latency (20-Turn Frozen Audio Suite)

### 3.1 Baseline Sequential vs. Pipelined Streaming (Matched 800 ms VAD Cutoff)

Files: [`task1_baseline.jsonl`](task1_baseline.jsonl) vs [`task1_streaming_optimized.jsonl`](task1_streaming_optimized.jsonl)  
Dataset: `20` scripted prompts (`benchmark/prompts.json`) spanning Short Snappy, Medium Informational, Long Complex, Pause Stress, Multi-Turn Context, and Acoustic/Phonetic Challenges. Turn 1 (`"Hello."`) is shown separately because initial model residency was unverified; Turns 2–20 (`N = 19`) measure **Steady-State Warm** latency.

| Condition | First turn | Warm Min ($N=19$) | Warm Median ($p50$) | Warm Mean | Warm $p95$ (Nearest Rank) |
|---|---:|---:|---:|---:|---:|
| **Sequential Baseline** | `4,602.6 ms` (`4.60 s`) | `1,501.3 ms` (`1.50 s`) | `1,761.2 ms` (`1.76 s`) | `1,766.6 ms` (`1.77 s`) | `2,213.1 ms` (`2.21 s`) |
| **Streaming Pipelined** | `1,497.8 ms` (`1.50 s`) | `1,268.8 ms` (`1.27 s`) | `1,723.5 ms` (`1.72 s`) | `1,681.5 ms` (`1.68 s`) | `1,863.2 ms` (`1.86 s`) |
| **Delta ($\Delta$)** | **`-3,104.8 ms` (`-67.5%`)** | **`-232.5 ms` (`-15.5%`)** | **`-37.6 ms` (`-2.1%`)** | **`-85.1 ms` (`-4.8%`)** | **`-350.0 ms` (`-15.8%`)** |

Both historical logs flag turns 12 and 13 as truncated. The table retains them to reproduce the original report. Excluding those two from turns 2–20 leaves 17 pairs with medians of 1,813.01 ms sequential and 1,763.55 ms streaming. Neither p95 changes. The legacy sequential estimate adds endpoint delay, recognition, full generation and first-chunk synthesis. It cannot be compared directly with the Cori callback measurement. These files lack input hashes.

**Warm Component Medians (800 ms Static Cutoff):**
- Endpointing silence delay: `800.0 ms` vs `800.0 ms` (`+0.0 ms`)
- Whisper STT (`base.en`): `289.0 ms` vs `252.7 ms`
- LLM TTFT (`qwen3:4b-instruct`): `104.9 ms` vs `95.1 ms`
- LLM Total Generation: `551.2 ms` vs `544.6 ms` (overlapped behind playback in streaming mode)
- Piper TTS First Chunk (TTFA): `116.2 ms` vs `108.5 ms`

Streaming can overlap generation and synthesis on longer replies. With 19 subsequent turns, each p95 here is the maximum. One slow result can change the comparison substantially.

### 3.2 Historical component experiments

The two archived STT logs record 10 affirmative match flags each. The original checks could accept substrings or empty text. The sanitized records omit the transcripts, so exact agreement cannot be reconstructed. The current scripts require nonempty normalized equality and report the observed percentage. Agreement between two outputs cannot establish correctness against the spoken words.

Streaming STT measures residual wait after endpointing. Whisper already processed audio while the user was speaking. The phrase experiment adds modeled token arrival time to measured first-chunk synthesis. Neither metric is directly comparable to the paired Cori request timings. Keeping the full silence wait does not establish that all speech was captured. The older streaming test fed 32 ms speech frames every 15 ms. Current runs pace them by sample count. The turn-prediction experiment still accelerates speech and counts simulated silence frames. It now ignores leading silence and resets its decision when speech resumes.

| Optimization Module | Sanitized Log | Sample Size | Baseline Metric | Optimized Metric | Measured Gain | Recorded observations |
|---|---|---:|---|---|---|---:|
| **1. Persistent `whisper-server`** | [`ablation_stt_cli_vs_server.jsonl`](ablation_stt_cli_vs_server.jsonl) | `10` | `507.51 ms` $p50$ (`979.22 ms` $p95$) | `205.42 ms` $p50$ (`434.27 ms` $p95$) | **`-302.1 ms` ($-59.5\%$ $p50$)** | 10/10 historical flags |
| **2. Overlapped `StreamingSTT`** | [`ablation_streaming_stt.jsonl`](ablation_streaming_stt.jsonl) | `10` | `146.36 ms` $p50$ (`357.97 ms` $p95$) | `0.01 ms` $p50$ (`0.02 ms` $p95$) | **`-146.3 ms` (over 99.9% less residual wait)** | 10/10 historical flags |
| **3. Phrase-Level TTS Chunk 1** | [`ablation_phrase_tts.jsonl`](ablation_phrase_tts.jsonl) | `10` | `877.35 ms` $p50$ (`1,585.12 ms` $p95$) | `353.25 ms` $p50$ (`401.97 ms` $p95$) | **`-524.1 ms` ($-59.7\%$ TTFA)** | `3.2` vs `10.8` words chunk 1 |
| **4. Dynamic `TurnPredictor`** | [`ablation_turn_prediction.jsonl`](ablation_turn_prediction.jsonl) | `20` | `800.0 ms` $p50$ (`800.0 ms` mean) | `288.0 ms` $p50$ (`430.4 ms` mean) | **`-512.0 ms` ($-64.0\%$ $p50$)** | `15/20` fast; `5/20` retained full wait |

### 3.3 Live Full-Stack Session & Resumption Telemetry (Observed Live Checks)

Selected historical live turns on a MacBook Air M3 reported 832.7–981.0 ms to software playback handoff. For “Continue”, the isolated median time to first synthesized audio was 27.8 ms. Live resumption including endpointing and transcription took 953.9–1,101.7 ms. These examples lack a published turn-level distribution and do not establish typical Cori performance.

## 4. Task 2 interruption and recovery

[Current Cori Medium trials](task2_cori_callback.jsonl) use a muted PortAudio callback stream with 1,024-frame output buffers. Two synthesized interruption clips are injected into Silero at 16 kHz across ten passage and timing combinations. Two controls reuse one seeded 64 ms uniform noise burst at different offsets. The public log omits text estimates.

| Measure | Result |
|---|---:|
| Expected aborts | 10/10 |
| Noise bursts ignored | 2/2 |
| First qualifying VAD decision to abort return, median | 266.33 ms |
| Same interval, nearest-rank p95 (maximum of ten) | 275.13 ms |
| Mean qualification interval | 145.59 ms |
| Mean abort call | 119.32 ms |

This isolated test requires five consecutive 32 ms frames at probability ≥ 0.80. Timing starts after the first positive frame in the qualifying run, so the interval spans four further frame arrivals plus scheduling and abort time. It excludes speech before detection and cannot establish when a listener hears silence. The ten successful trials averaged 264.91 ms, above the earlier 250 ms target. One of ten interruptions in an earlier blocking-write run failed worker cleanup. The callback run uses a different output method and is reported separately.

The agent uses a different decision path with a 0.62 threshold, volume ducking and speech classification. In a separate six-clip replay through that path, four commands interrupted and two acknowledgements restored volume. Output was simulated. Five cancellation cycles left no queued speech. Three warm direct resumption trials produced a median first synthesis chunk in 28.8 ms with playback disabled. These small checks do not estimate population accuracy or audible cutoff latency.

### Historical blocking-write results

File: [`task2_interruption.jsonl`](task2_interruption.jsonl) (`12` trials: `10` spoken interruptions + `2` transient noise clicks @ `64 ms` uniform noise)
Executed against live PortAudio / CoreAudio output stream using `PiperVoice` passages + resampled `16 kHz` interruption stimuli (`5`-frame `160.0 ms` sustained Silero watermark @ `prob >= 0.80`).

| Metric | Value | Notes |
|---|---:|---|
| **Barge-In Detection Rate** | **`10 / 10 (100.0%)`** | Short, medium, and long passages at early/mid/late injection offsets |
| **Transient Noise Rejection** | **`2 / 2 (100.0%)`** | Both `64 ms` noise bursts rejected without false abort |
| **Minimum $T_{\text{interrupt}}$** | **`244.32 ms`** | First qualifying VAD decision to abort return |
| **Median $T_{\text{interrupt}}$ ($p50$)** | **`255.23 ms`** | Median of per-trial totals |
| **Mean $T_{\text{interrupt}}$** | **`254.36 ms`** | Watermark `141.04 ms` + HAL abort `113.31 ms` |
| **95th Percentile / Max $T_{\text{interrupt}}$** | **`264.19 ms`** | $N=10$ nearest-rank $p95$ equals max |

## 5. Timing limits

- Live software timestamps use a monotonic clock. In replay, speech and endpoint times come from audio frames, even where older records label them observed. A software handoff or callback cannot establish acoustic onset.
- The historical sequential replay mixed simulated and wall-clock timestamps. Some totals are negative. The legacy comparison reconstructs an estimate from endpoint delay, STT, full generation and time to first synthesized chunk. It omits subsequent synthesis and device buffering. Historical streaming uses its logged onset estimate. Treat the difference as indicative. The Cori comparison uses a shared callback definition for both paths.
- Nearest-rank p95 equals the maximum for 10, 17 or 19 trials and the second largest for 20. These small scripted samples do not represent a range of rooms, speakers or hardware.
