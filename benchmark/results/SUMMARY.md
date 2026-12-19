# Sanitized Benchmark Records, Summaries & Methodology (Task 1 & Task 2)

This directory contains sanitized, reproducible JSON Lines telemetry from local experiments alongside raw methodology notes so external reviewers can inspect turn-level data and re-run comparison summaries locally.

All user-specific machine identifiers, OS uptime clocks (`timestamps_mono`), wall-clock timestamps, raw free-form audio transcripts, and free-form model response strings have been stripped (`benchmark/prompts.json` scripted prompt labels are retained for traceability).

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

Compare the sanitized Task 1 baseline and streaming-optimized datasets directly without needing microphone hardware or re-synthesizing audio:

```bash
uv run python scripts/compare_benchmarks.py \
  --baseline benchmark/results/task1_baseline.jsonl \
  --optimized benchmark/results/task1_streaming_optimized.jsonl
```

To re-run live/automated benchmarks on your own machine after completing Setup Steps 1–4 in [README.md](../../README.md):

```bash
# 1. Generate frozen 20-interaction benchmark WAV suite (recordings/benchmark/)
uv run python scripts/prepare_benchmark_audio.py

# 2. Task 1: Sequential baseline vs. streaming-pipelined benchmark
uv run python scripts/run_benchmark.py --no-stream-tts
uv run python scripts/run_benchmark.py --stream-tts
uv run python scripts/compare_benchmarks.py

# 3. Individual Optimization Ablations (Task 1)
uv run python scripts/compare_stt_engines.py
uv run python scripts/benchmark_streaming_stt.py
uv run python scripts/compare_chunking_modes.py
uv run python scripts/benchmark_turn_prediction.py

# 4. Task 2: Automated Barge-In & Transient Click Immunity Benchmark (12 Trials)
uv run python scripts/benchmark_interruption.py --volume 0
```

---

## 3. Historical Lessac Task 1 Summary — Turn-Taking Latency (20-Turn Frozen Audio Suite)

### 3.1 Baseline Sequential vs. Pipelined Streaming (Matched 800 ms VAD Cutoff)

Files: [`task1_baseline.jsonl`](task1_baseline.jsonl) vs [`task1_streaming_optimized.jsonl`](task1_streaming_optimized.jsonl)  
Dataset: `20` scripted prompts (`benchmark/prompts.json`) spanning Short Snappy, Medium Informational, Long Complex, Pause Stress, Multi-Turn Context, and Acoustic/Phonetic Challenges. Turn 1 (`"Hello."`) is isolated as **Cold Start**; Turns 2–20 (`N = 19`) measure **Steady-State Warm** latency.

| Condition | Cold Turn 1 | Warm Min ($N=19$) | Warm Median ($p50$) | Warm Mean | Warm $p95$ (Nearest Rank) |
|---|---:|---:|---:|---:|---:|
| **Sequential Baseline** | `4,602.6 ms` (`4.60 s`) | `1,501.3 ms` (`1.50 s`) | `1,761.2 ms` (`1.76 s`) | `1,766.6 ms` (`1.77 s`) | `2,213.1 ms` (`2.21 s`) |
| **Streaming Pipelined** | `1,497.8 ms` (`1.50 s`) | `1,268.8 ms` (`1.27 s`) | `1,723.5 ms` (`1.72 s`) | `1,681.5 ms` (`1.68 s`) | `1,863.2 ms` (`1.86 s`) |
| **Delta ($\Delta$)** | **`-3,104.8 ms` (`-67.5%`)** | **`-232.5 ms` (`-15.5%`)** | **`-37.6 ms` (`-2.1%`)** | **`-85.1 ms` (`-4.8%`)** | **`-350.0 ms` (`-15.8%`)** |

**Warm Component Medians (800 ms Static Cutoff):**
- Endpointing silence delay: `800.0 ms` vs `800.0 ms` (`+0.0 ms`)
- Whisper STT (`base.en`): `289.0 ms` vs `252.7 ms`
- LLM TTFT (`qwen3:4b-instruct`): `104.9 ms` vs `95.1 ms`
- LLM Total Generation: `551.2 ms` vs `544.6 ms` (overlapped behind playback in streaming mode)
- Piper TTS First Chunk (TTFA): `116.2 ms` vs `108.5 ms`

**Why pipelining compresses $p95$ more than median:** Short queries finish generating in ~200–400 ms, leaving little LLM remainder to overlap. Multi-sentence answers (`p95`) take 750–1,200+ ms to decode; sentence streaming begins playback after Sentence 1 and hides the remaining tokens behind speaker playback.

### 3.2 Post-Baseline Optimization Ablations (Cumulative Architecture)

| Optimization Module | Sanitized Log | Sample Size | Baseline Metric | Optimized Metric | Measured Gain | Accuracy / Safety |
|---|---|---:|---|---|---|---:|
| **1. Persistent `whisper-server`** | [`ablation_stt_cli_vs_server.jsonl`](ablation_stt_cli_vs_server.jsonl) | `10` | `507.51 ms` $p50$ (`979.22 ms` $p95$) | `205.42 ms` $p50$ (`434.27 ms` $p95$) | **`-302.1 ms` ($-59.5\%$ $p50$)** | `10 / 10` (`100%`) match |
| **2. Overlapped `StreamingSTT`** | [`ablation_streaming_stt.jsonl`](ablation_streaming_stt.jsonl) | `10` | `146.36 ms` $p50$ (`357.97 ms` $p95$) | `0.01 ms` $p50$ (`0.02 ms` $p95$) | **`-146.3 ms` ($-100\%$ wait)** | `10 / 10` (`100%`) match |
| **3. Phrase-Level TTS Chunk 1** | [`ablation_phrase_tts.jsonl`](ablation_phrase_tts.jsonl) | `10` | `877.35 ms` $p50$ (`1,585.12 ms` $p95$) | `353.25 ms` $p50$ (`401.97 ms` $p95$) | **`-524.1 ms` ($-59.7\%$ TTFA)** | `3.2` vs `10.8` words chunk 1 |
| **4. Dynamic `TurnPredictor`** | [`ablation_turn_prediction.jsonl`](ablation_turn_prediction.jsonl) | `20` | `800.0 ms` $p50$ (`800.0 ms` mean) | `288.0 ms` $p50$ (`430.4 ms` mean) | **`-512.0 ms` ($-64.0\%$ $p50$)** | `15/20` fast; `5/20` pause-safe |

### 3.3 Live Full-Stack Session & Resumption Telemetry (Observed Live Checks)

With all four optimizations active plus `[4/4]` startup KV pre-warm (`qwen3:4b-instruct`) and Apple CoreAudio `AUVoiceProcessing` hardware AEC on MacBook Air M3:
- **Live sub-second turns:** Observed `832.7 ms – 981.0 ms` Total Time to Audible Speech on complete queries (e.g., Turn 2 `"What is the capital of Japan?"`: `278.5 ms` fast endpoint + `125.0 ms` overlapped STT + `188.6 ms` TTFT + `105.2 ms` TTFA + `99.0%` KV cache hit = **`881.3 ms`**; `139.7 ms` overlap advantage).
- **Zero-LLM Overlap Resumption (`"Continue."`):** Automated suite median TTFA **`27.8 ms`** (`100%` LLM bypass); live microphone sessions observed **`953.9 ms – 1,101.7 ms`** end-to-end (`795–798 ms` safe endpoint + `92–97 ms` STT + `0.0 ms` TTFT + `53.9–208.5 ms` TTFA).

---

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
| **Median $T_{\text{interrupt}}$ ($p50$)** | **`255.23 ms`** | Sustained watermark (`141.11 ms` med) + CoreAudio HAL abort (`112.14 ms` med) |
| **Mean $T_{\text{interrupt}}$** | **`254.36 ms`** | Watermark `141.04 ms` + HAL abort `113.31 ms` |
| **95th Percentile / Max $T_{\text{interrupt}}$** | **`264.19 ms`** | $N=10$ nearest-rank $p95$ equals max |

**Hardware-Coupled & Post-Stage 17 Enhancements:**
- **Raised-cosine click-free abort:** `12.0 ms` half-Hanning fade truncates hardware buffer in `0.08 ms` (`CoreAudioVPIO` C taper `8.25 µs`), reducing high-frequency (`3–8 kHz`) click harmonic splatter by `82.6 dB`.
- **Two-tier backchannel discrimination (`0.62` Silero threshold, `150 ms`-padded micro-STT, `320 ms` progressive peek / `650 ms` ceiling):** Live speaker tests demonstrated `258–451 ms` volume duck & full recovery with `0` dropped syllables on *"Yeah."* / *"Right."*, `71.3 ms` lexical barge-in abort on *"and"*, `38.8 ms` pre-playback turn collision abort, and `42/42` continuer vs `21/21` abort classification accuracy.

---

## 5. Methodology, Definitions & Honest Limitations

1. **Clock Certainty Taxonomy (`timestamp_certainty`):**
   - `observed`: Direct `time.perf_counter()` CPU monotonic timestamps (`speech_start`, `last_speech_sample`, `endpoint_decision`, `stt_*`, `llm_*`, `tts_*`, `playback_finished`).
   - `estimated`: Software handoff into PortAudio / CoreAudio rings (`playback_onset`); physical acoustic emission trails ring submission by OS mixer / DAC / Bluetooth A2DP latency (~5–20 ms wired/built-in, ~50–150 ms Bluetooth).
   - `manually_annotated`: Offline waveform RMS verification via `scripts/analyze_waveform_timing.py`.
2. **Legacy Field Note in `task1_baseline.jsonl`:** In the Stage 9 sequential baseline log (`task1_baseline.jsonl`), the logger field `durations_ms.total_time_to_audible_speech_ms` recorded negative/shifted differences (e.g., `-167.37 ms` on Turn 2) because early replay anchored simulated `t_last_speech` after `simulate_vad_stream()` relative to wall `perf_counter()`. `scripts/compare_benchmarks.py` explicitly computes true sequential latency as `endpointing_delay_ms + stt_latency_ms + llm_total_ms + tts_ttfa_ms`. Raw `durations_ms` values are preserved unedited in `task1_baseline.jsonl` for transparency.
3. **Small Sample Statistical Limits ($N=19$, $N=10$):** Under nearest-rank $p95 = \lceil 0.95 N \rceil$, both $N=19$ and $N=10$ evaluate $p95$ at rank $N$ (equal to the sample maximum). Median ($p50$) and mean values reflect central tendency cleanly, while formal production tail SLAs require $N \ge 100$ diverse speakers and real-room noise conditions.
4. **Statistical Stimulus Domain:** Automated benchmarks use synthetic Piper speech and fixed prompts (`benchmark/prompts.json`) for apples-to-apples repeatability; hardware acoustic coupling, prosody variations, and natural human pauses were additionally validated via live microphone/speaker test runs on Apple Silicon M3.
