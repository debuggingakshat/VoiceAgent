# Verification and replay

Complete [setup](setup.md) before running local models. All commands run from the repository root.

## Tests

Run unit tests first. Some standalone scripts below require local models, microphone access or speakers and may play audio.

```bash
uv run --offline --frozen python -m unittest discover -s scripts
```

```bash
# Acoustic ducking & two-tier interruption state machine
uv run python scripts/test_audio_ducking.py

# Micro-STT continuer vs. abort command classification
uv run python scripts/test_backchannel_classification.py

# Full-duplex continuer recovery, abort & 3-word overlap rewind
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

A paired run reserves a new log for each attempt. Use a different filename on subsequent runs. Check the complete pair count and exclusions before comparing timings. The interruption test uses synthetic input and a muted output stream at `--volume 0`. Other tests may produce sound.
