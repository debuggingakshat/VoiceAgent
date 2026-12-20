# Audio and conversation architecture

[Live conversation](#live-conversation) · [System overview](#system-overview) · [Paired replay](#paired-replay) · [Design decisions](#design-decisions) · [File transcription](#9-file-transcription)

## How a turn works

This simplified view follows one spoken question from microphone to speakers. The interruption monitor listens throughout playback.

```mermaid
flowchart TD
    Mic[Microphone] --> VAD[Silero speech detection]
    VAD --> STT[Whisper transcription]
    STT --> Turn[Turn coordinator]
    Turn --> LLM[Qwen via Ollama]
    LLM --> TTS[Stream phrases to Piper]
    TTS --> Audio[Playback queue]
    VAD --> Monitor[Interruption monitor]
    Monitor -->|Lower volume, restore or stop| Audio
    Audio --> Speakers[Speakers]
```

## Live conversation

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

## Paired replay

```mermaid
flowchart TD
    WAV[Frozen WAV] --> Gate[Fixed silence decision]
    Gate --> ASR[Batch Whisper request]
    ASR --> LLM[Qwen]
    LLM --> Full[Wait for the full reply and synthesize all audio]
    LLM --> Stream[Synthesize phrases during generation]
    Full --> Output[Standard output callback]
    Stream --> Output
    Output --> Measure[Timestamp first signal and mute buffer]
```

Each replay runs the two paths separately in alternating order. The [report](../benchmark/results/SUMMARY.md) explains the timing boundaries, excluded trials and cache effects.

## Design decisions

[Streaming](#1-turn-prediction-and-streaming) · [Echo cancellation](#2-echo-cancellation) · [Interruption handling](#4-acknowledgements-and-interruptions) · [Resumption](#5-resuming-an-interrupted-reply) · [Transcript retrieval](#10-transcript-questions)

## 1. Turn prediction and streaming
Live mode uses an 800 ms base silence threshold. When speech patterns and partial text suggest a complete thought, the predictor can shorten the wait to 288 ms. The shorter cutoff applies to one pause. Resumed speech or discarded noise restores the base cutoff. Dynamic prediction requires streaming recognition.

Whisper and Ollama run as local services. The [phrase chunker](../scripts/text_chunker.py) sends the first complete phrase to Piper inside the agent process so synthesis can begin while Qwen generates the rest of the reply.

## 2. Echo cancellation
On macOS the default [CoreAudio VPIO bridge](../src/audio/coreaudio_vpio.c) reduces speaker audio captured by the microphone. The standard sounddevice fallback lacks this processing. Use headphones if the agent hears itself.

On Windows and Linux, the [audio backend](../scripts/audio_backend.py) tries the [WebRTC AEC3 bridge](../scripts/webrtc_aec3.py) with miniaudio. The bridge runs mono capture and playback at 16 kHz. The initial echo delay estimate uses one period per direction at each device’s negotiated sample rate. This estimate does not measure physical speaker latency. The [CMake configuration](../src/audio/CMakeLists.txt) enables AVX2 only for the specialized x86 kernels. The Python loader expects `webrtc_aec3.dll` on Windows and `libwebrtc_aec3.so` on Linux. If initialization fails, the agent falls back to sounddevice without echo cancellation. We developed and tested VoiceAgent on Apple Silicon Macs. Native Windows and Linux builds and live audio remain unverified. See the [validation steps](setup.md#windows-and-linux-validation).

VPIO requests 48 kHz for both directions. If initialization fails, the factory retries VPIO at 16 kHz. The 48 kHz path converts Cori speech in blocks of 1,029 source samples (2,240 output frames). Each block includes up to 147 neighboring samples on either side for filtering. Discarding that overlap keeps the waveform continuous and lets playback start before the whole phrase is converted. Playback queues count native frames, while resumption tracks the original Cori samples. At 48 kHz the 256 ms queue threshold is 12,288 frames and a 12 ms fade is 576 frames.

The microphone path filters the 48 kHz signal before keeping every third sample. Filter history carries across reads and resets when capture is cleared. This supplies 512 samples per 32 ms to Silero and keeps Whisper input at 16 kHz. The filter adds 1 ms of signal delay.

## 3. Volume and cancellation
When the listener speaks, the agent lowers playback gain toward 25% over 50 ms by default. VPIO applies the change as it renders queued audio. On the WebRTC path the change affects new writes, so audio already in the queue can delay the audible response. A confirmed interruption requests a 12 ms fade to reduce clicks. Queued samples and device buffering affect when the listener hears silence.

## 4. Acknowledgements and interruptions
- During playback, the [interruption monitor](../scripts/streaming_pipeline.py) lowers the volume to 25% when it detects speech. A local transcription of the first 320 ms can trigger an early interruption.
- The default sustained-speech threshold rounds to 20 frames (640 ms). If the preview recognizes an acknowledgement such as “yeah” before that cutoff, the same burst gets up to 10 more frames (960 ms total). A completed burst can still trigger a lexical interruption. The next burst starts with the original threshold.
- During playback, an isolated “uh” shorter than 320 ms restores volume without counting as agreement. A longer hesitation or a distinct “huh?” can still interrupt.
- Short acknowledgements can be mistranscribed. A late or missing preview leaves the ordinary threshold in effect.

The classifier can retry a short “oh” with up to 192 ms of preceding audio when enough history is available. It can also join a previously empty fragment to a nearby burst. Only an explicit command from that retry can replace the fragment decision. Recovery depends on the earlier decision arriving in time. The [160 ms retry experiment](testing.md#short-utterance-tests) remains separate from live playback.

## 5. Resuming an interrupted reply
- A short pause request such as “Yeah, but hold on” preserves the interrupted reply. A new question clears it.
- When you say “Continue” or “Go on”, the [resumption engine](../scripts/conversational_resumption.py) sends saved text directly to Piper without calling Qwen again. Within a 12-word rewind window the agent prefers the current sentence start, then a nearby clause marked by punctuation. Otherwise it rewinds five words by default. Punctuation is a heuristic, so lists and abbreviations can still produce awkward restarts. If the spoken prefix cannot be aligned, the agent replays the saved reply from the beginning to avoid skipping content. Repeated interruptions advance the original answer in memory without adding the spoken introduction or repeated context. The cutoff is estimated from playback progress. Only text already generated can be resumed.
- Run `uv run python scripts/test_conversational_resumption.py` to measure warm synthesis time to first audio with playback disabled. This excludes device latency and does not measure time saved relative to an LLM request.

## 6. Spoken corrections
The rule-based parser handles patterns such as “Paris ... wait no, Tokyo” before sending the request to Qwen. Use `--disfluency-mode off` to keep the original text.

## 7. Persistent audio
The default session reuses the audio backend across turns. Startup calibration estimates the room noise floor. Use `--min-rms` to override it, or choose wake-word or push-to-talk activation.

The native bridges serialize access to each handle and release the lock between capture polls. A blocking read has the requested audio duration plus 400 ms to collect samples. The standard output backend invalidates writes still resampling when a queue is cleared. Device startup and shutdown use a separate lock from the render callback.

The streaming pipeline stops waiting after two seconds without playback queue progress. Cancellation attempts to clear pending audio and wakes waiting workers even if the device disconnects. A new turn cannot reuse the queues while an earlier worker is alive. These checks bound application waits. Driver calls and samples already submitted to the device can still affect physical cutoff.

Streaming recognition distinguishes a completed empty result from an incomplete one. If the final segment fails or times out, the coordinator can transcribe the full captured turn. Resetting a turn invalidates earlier recognition work.

## 8. Tools and timers
The [tool registry](../scripts/local_tools.py) checks arguments before dispatch. The platform-independent tools cover time, disk space, workspace notes, timers and alarms. Only macOS registers battery, Wi-Fi and clipboard queries and the three actions that require spoken confirmation (opening an application, opening a URL and adding a reminder). Use `--no-tools` to disable tools.

During monitored playback the microphone monitor must acknowledge a pause within 250 ms before the confirmation prompt can start. The tool loop checks cancellation after approval, after the indicator and at worker entry. A refusal ends tool use for the turn. Only requests with matching results enter history. A timeout or interruption cannot undo an action already started by macOS.

Countdown timers and alarms run in memory. Cancelling, firing or failing to start removes the active entry. Shutdown cancels pending timers and discards unannounced alerts.

## 9. File transcription
[Audio ingestion](../scripts/audio_ingest.py) converts recordings to mono 16 kHz audio. The [chunker](../scripts/audio_chunker.py) splits long recordings near pauses for Whisper. The launcher offers transcript export and indexing separately.

```mermaid
flowchart TD
    File[Local file] --> Decode[Decode to mono 16 kHz]
    Decode --> Scan[Silero speech scan]
    Scan --> Plan[Plan chunks near pauses]
    Plan --> Whisper[Local whisper.cpp]
    Whisper --> Filter[Filter silence and repetition]
    Filter --> View[Terminal transcript]
    View -->|Opt in| Save[TXT, SRT or VTT]
    View -->|Opt in| Index[Local SQLite index]
```

A pause longer than 2.5 seconds starts a new repetition history. Within a passage the filter can still suppress intentional repetition. The 28-second chunk target ceiling applies to individual Whisper requests, independently of file duration.

## 10. Transcript questions
[Transcript retrieval](../scripts/transcript_rag.py) searches an opt-in local SQLite index. BM25 ranks keyword matches without an embedding model. A supported embedding model adds vector similarity search. Each index operation closes its database connection after committing or rolling back changes. Qwen receives matching excerpts. Check generated answers and timestamps against the original recording.

## System overview

This view connects live conversation with file transcription and the optional SQLite index. Solid arrows trace audio, text and tool results. Dashed arrows show how interruptions and resume requests change playback.

[![VoiceAgent architecture showing live and file audio, speech recognition, SQLite retrieval, Qwen, local tools, interruption control and Piper playback](system-architecture.svg)](system-architecture.svg)
