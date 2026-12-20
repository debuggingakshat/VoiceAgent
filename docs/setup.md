# Set up VoiceAgent on Apple Silicon

Start in the directory where you want to clone the project. Run later steps from the VoiceAgent directory. Stop if a checksum fails. The default path uses CoreAudio and runs Piper inside Python.

## Prerequisites
1. **Apple Silicon Mac** running macOS. Allow microphone access for your terminal or IDE when prompted.
2. **Xcode Command Line Tools**: `xcode-select --install`
3. **CMake** (for whisper.cpp build): `brew install cmake`
4. **uv** (Python package manager): `brew install uv`
5. **Ollama**: Download from [ollama.com](https://ollama.com) or install via `brew install ollama`.

## 1. Clone and install locked dependencies
```bash
git clone https://github.com/debuggingakshat/VoiceAgent.git
cd VoiceAgent
uv sync --locked
```

## 2. Build whisper.cpp and download Whisper base.en
```bash
mkdir -p external
git clone https://github.com/ggml-org/whisper.cpp.git external/whisper.cpp
cd external/whisper.cpp
git switch --detach v1.9.5
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --config Release
sh ./models/download-ggml-model.sh base.en
echo 'a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002  models/ggml-base.en.bin' | shasum -a 256 -c -
cd ../..
```

## 3. Download Silero and Cori
```bash
mkdir -p models/piper models/vad

# Silero VAD v6.2.1 ONNX model
curl -fL -o models/vad/silero_vad.onnx \
  https://raw.githubusercontent.com/snakers4/silero-vad/v6.2.1/src/silero_vad/data/silero_vad.onnx
echo '1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3  models/vad/silero_vad.onnx' | shasum -a 256 -c -
```

Download [Bryce Beattie’s original Cori Medium](../README.md#cori-medium) and its matching configuration. Keep both files together. The checksums below identify the pair tested with VoiceAgent.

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

## 4. Start Ollama and download Qwen
Open the Ollama app or run `ollama serve` in a separate terminal. With the server running, download and verify the local model.
```bash
ollama pull qwen3:4b-instruct
ollama list
```
Live mode attempts to start and warm Ollama unless you pass `--no-warm-llm`.

## 5. Check the environment

The environment check imports Python audio dependencies. It does not verify models or open a device. Check the hashes above, confirm Qwen appears in the model list and run the muted synthesis check before live use.
```bash
uv run --offline --frozen python scripts/check_environment.py
uv run --offline --frozen python scripts/run_agent.py --help
```

## Offline startup

Complete setup once while online, including Python dependencies, native builds and all model downloads. From the project root, start a local conversation with:

```bash
OLLAMA_NO_CLOUD=1 uv run --offline --frozen python scripts/run_agent.py --live
```

The startup banner names the requested audio backend. Check the selected backend when the session opens. If it falls back to standard sounddevice, use headphones.

If speech recognition falls back to the CLI, check the Whisper build and base.en checksum. With the server running, `curl -fsS http://127.0.0.1:8080/health` should return `{"status":"ok"}`. An HTTP error on the inference route does not confirm readiness.

Keep loopback available for Whisper (port 8080) and Ollama (port 11434). The flag `--offline` applies to uv. The environment variable applies to an Ollama server started by this command. It does not reconfigure an existing server or block network access for other tools. If model warm-up fails, check `ollama list` for `qwen3:4b-instruct` and inspect the startup message before relying on live replies.

## Optional WebRTC echo cancellation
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
