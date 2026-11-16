"""VoiceAgent Baseline Conversational Coordinator (Sequential Pipeline).

Connects: Microphone -> Silero VAD -> Whisper STT -> Ollama Qwen -> Piper TTS -> Playback.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
import time
from typing import Any

# Ensure scripts directory is in sys.path so sibling imports resolve cleanly
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np
import sounddevice as sd
from piper.voice import PiperVoice

from chat_with_ollama import (
    DEFAULT_ENDPOINT as DEFAULT_OLLAMA_ENDPOINT,
    DEFAULT_MODEL as DEFAULT_OLLAMA_MODEL,
    DEFAULT_SYSTEM_PROMPT,
    stream_chat,
)
from detect_speech import (
    DEFAULT_VAD_MODEL,
    FRAME_SIZE,
    SAMPLE_RATE,
    SileroVAD,
    listen_and_endpoint,
)
from latency_logger import EventName, LatencyLogger
from streaming_pipeline import StreamingPipeline
from streaming_stt import StreamingSTT
from text_chunker import is_stall_phrase
from turn_predictor import TurnPredictor
from synthesize_speech import (
    DEFAULT_MODEL_PATH as DEFAULT_PIPER_MODEL,
    sanitize_text_for_tts,
    synthesize_and_play,
)
from transcribe_audio import transcribe


class VoiceAgentCoordinator:
    """Manages the full sequential conversational loop and state machine."""

    def __init__(
        self,
        vad_model_path: Path = DEFAULT_VAD_MODEL,
        piper_model_path: Path = DEFAULT_PIPER_MODEL,
        ollama_model: str = DEFAULT_OLLAMA_MODEL,
        ollama_endpoint: str = DEFAULT_OLLAMA_ENDPOINT,
        silence_threshold_ms: float = 800.0,
        pre_roll_ms: float = 300.0,
        max_history_turns: int = 3,
        inject_delay_ms: float = 0.0,
        stream_tts: bool = True,
        stream_stt: bool = True,
        phrase_tts: bool = True,
        dynamic_turn_prediction: bool = True,
        listen_timeout_sec: float = 20.0,
        enable_barge_in: bool = True,
        interruption_watermark_ms: float = 160.0,
    ) -> None:
        self.silence_threshold_ms = silence_threshold_ms
        self.pre_roll_ms = pre_roll_ms
        self.max_history_turns = max_history_turns
        self.inject_delay_ms = inject_delay_ms
        self.stream_tts = stream_tts
        self.stream_stt = stream_stt
        self.phrase_tts = phrase_tts
        self.dynamic_turn_prediction = dynamic_turn_prediction
        self.listen_timeout_sec = listen_timeout_sec
        self.enable_barge_in = enable_barge_in
        self.interruption_watermark_ms = interruption_watermark_ms
        self.history: list[dict[str, str]] = []
        self.turn_counter = 0
        self.logger = LatencyLogger()
        self.streaming_stt = StreamingSTT() if stream_stt else None
        self.turn_predictor = TurnPredictor(base_silence_ms=silence_threshold_ms, fast_silence_ms=288.0) if dynamic_turn_prediction else None

        # LLM Arguments namespace
        self.llm_args = argparse.Namespace(
            model=ollama_model,
            system=DEFAULT_SYSTEM_PROMPT,
            keep_alive="10m",
            endpoint=ollama_endpoint,
            timeout=30.0,
        )

        print("Initializing local voice agent components...")

        # 1. Load VAD
        t0 = time.perf_counter()
        self.vad = SileroVAD(vad_model_path)
        print(f"  [1/3] Silero VAD loaded ({(time.perf_counter() - t0)*1000:.1f} ms)")

        # 2. Check Whisper availability
        t0 = time.perf_counter()
        # Quick test audio array to verify STT engine
        dummy_audio = np.zeros(16000, dtype=np.float32)
        _, _, stt_engine = transcribe(dummy_audio)
        print(f"  [2/3] Whisper STT engine ready: {stt_engine} ({(time.perf_counter() - t0)*1000:.1f} ms)")

        # 3. Load Piper TTS voice into RAM
        t0 = time.perf_counter()
        self.piper_voice = PiperVoice.load(str(piper_model_path))
        print(f"  [3/3] Piper TTS voice loaded: {piper_model_path.name} ({(time.perf_counter() - t0)*1000:.1f} ms)")

        # 4. Initialize StreamingPipeline if enabled
        if self.stream_tts:
            self.streaming_pipeline = StreamingPipeline(
                piper_voice=self.piper_voice,
                play_audio=True,
                enable_phrase_streaming=self.phrase_tts,
            )

        print("\nAll components ready! Starting conversational loop.")
        mode_parts = []
        if self.stream_stt:
            mode_parts.append("Overlapped STT")
        if self.dynamic_turn_prediction:
            mode_parts.append("Dynamic Turn Prediction (288ms)")
        if self.stream_tts:
            mode_parts.append("Phrase-Pipelined TTS" if self.phrase_tts else "Sentence-Pipelined TTS")
        mode_str = " + ".join(mode_parts) if mode_parts else "Sequential Baseline"
        print(f"Mode: {mode_str}")
        print(
            f"Settings: Silence cutoff={self.silence_threshold_ms}ms, Pre-roll={self.pre_roll_ms}ms, "
            f"History limit={self.max_history_turns} turns, Inactivity timeout={self.listen_timeout_sec:.0f}s."
        )
        print("Tip: Use headphones for the best experience. Press Ctrl+C at any time to exit.\n")

    def reset_history(self) -> None:
        """Clear conversational context from process memory."""
        self.history.clear()
        print("\n[Coordinator] Conversation history cleared.")

    def run_turn(self) -> bool:
        """Execute one complete conversational turn sequentially. Returns False if exiting."""
        self.turn_counter += 1
        turn_id = f"Turn-{self.turn_counter}"
        collector = self.logger.new_turn(self.turn_counter)
        print(f"\n{'='*25} {turn_id} {'='*25}")

        # ----------------------------------------------------
        # STATE 1: LISTENING & ENDPOINTING (VAD)
        # ----------------------------------------------------
        print("[State: LISTENING] Speak into your microphone...")
        endpoint_result = listen_and_endpoint(
            vad=self.vad,
            output_path=Path(f"recordings/processed/turn_{self.turn_counter}_user.wav"),
            threshold=0.5,
            silence_threshold_ms=self.silence_threshold_ms,
            pre_roll_ms=self.pre_roll_ms,
            listen_timeout_sec=self.listen_timeout_sec,
            streaming_stt=self.streaming_stt if self.stream_stt else None,
            turn_predictor=self.turn_predictor if self.dynamic_turn_prediction else None,
        )

        if endpoint_result is None:
            print(f"\n[State: IDLE] No speech detected within {self.listen_timeout_sec:.0f} seconds. Exiting cleanly.")
            return False

        captured_audio, vad_metrics = endpoint_result
        vad_delay_ms = vad_metrics["endpoint_delay_ms"]
        audio_dur_sec = vad_metrics["audio_duration_sec"]

        # Record VAD timing events
        collector.record_event(EventName.SPEECH_START, vad_metrics.get("t_speech_start"))
        collector.record_event(EventName.LAST_SPEECH_SAMPLE, vad_metrics.get("t_last_speech"))
        collector.record_event(EventName.ENDPOINT_DECISION, vad_metrics.get("t_decision"))
        collector.set_metadata("audio_duration_sec", audio_dur_sec)
        collector.set_metadata("speech_frames", vad_metrics.get("speech_frames"))

        # ----------------------------------------------------
        # STATE 2: TRANSCRIBING (Whisper STT)
        # ----------------------------------------------------
        t_stt_start = time.perf_counter()
        collector.record_event(EventName.STT_START, t_stt_start)

        if self.stream_stt and vad_metrics.get("stream_text") is not None:
            transcript = str(vad_metrics["stream_text"])
            stt_latency_ms = float(vad_metrics.get("stream_stt_lat_ms") or 0.0)
            stt_engine = "whisper-streaming (overlapped)"
        else:
            print(f"[State: TRANSCRIBING] Transcribing {audio_dur_sec:.2f}s audio with Whisper...")
            transcript, stt_latency_ms, stt_engine = transcribe(captured_audio)

        t_stt_end = time.perf_counter()
        collector.record_event(EventName.STT_END, t_stt_end)
        collector.set_metadata("stt_engine", stt_engine)
        
        if not transcript:
            print("[STT] No intelligible speech recognized (audio was silence or inaudible). Skipping turn.")
            collector.set_metadata("empty_stt", True)
            collector.finish(include_transcripts=False)
            return True

        print(f"User Said: \"{transcript}\" ({stt_latency_ms:.1f} ms via {stt_engine})")

        # Check for user voice commands (strip punctuation and normalize)
        norm_transcript = re.sub(r"[^\w\s]", "", transcript.lower()).strip()
        words = norm_transcript.split()

        is_exit = (
            norm_transcript in ("exit", "quit", "goodbye", "bye", "bye bye")
            or (len(words) <= 3 and any(w in ("exit", "quit", "goodbye", "bye") for w in words))
            or norm_transcript.endswith(" goodbye")
            or norm_transcript.endswith(" bye")
        )
        if is_exit:
            print("\n[Coordinator] Exit command detected. Shutting down gracefully.")
            collector.set_transcripts(transcript, "Goodbye.")
            collector.finish(include_transcripts=False)
            return False

        is_reset = (
            "reset conversation" in norm_transcript
            or norm_transcript in ("reset", "clear history", "reset history")
        )
        if is_reset:
            self.reset_history()
            collector.set_transcripts(transcript, "Conversation history reset.")
            collector.finish(include_transcripts=False)
            return True

        if is_stall_phrase(transcript):
            print(f"\n[Coordinator] Short stall/hold phrase detected (\"{transcript}\"). Acknowledging immediately...")
            ack_text = "I'm listening, go ahead."
            synthesize_and_play(
                voice=self.piper_voice,
                text=ack_text,
                output_path=Path(f"recordings/derived/turn_{self.turn_counter}_assistant.wav"),
                play_audio=True,
            )
            collector.set_transcripts(transcript, ack_text)
            collector.finish(include_transcripts=False)
            self.history.extend([
                {"role": "user", "content": transcript},
                {"role": "assistant", "content": ack_text},
            ])
            self.history = self.history[-(self.max_history_turns * 2):]
            print(f"[Telemetry] Saved turn {self.turn_counter} metrics to {self.logger.log_file}")
            return True

        # ----------------------------------------------------
        # STATE 3: GENERATING RESPONSE (Ollama Qwen LLM)
        # ----------------------------------------------------
        if self.inject_delay_ms > 0:
            print(f"[Timing Validation] Injecting {self.inject_delay_ms:.0f} ms artificial delay before LLM request...")
            time.sleep(self.inject_delay_ms / 1000.0)

        print("[State: GENERATING] Requesting response from local Qwen...")
        messages = [*self.history, {"role": "user", "content": transcript}]

        stream_metrics: dict[str, Any] = {}
        clean_reply: str = ""

        if self.stream_tts:
            # ----------------------------------------------------
            # STATE 3 & 4: STREAMING GENERATION & PIPELINED SYNTHESIS
            # ----------------------------------------------------
            print("[State: GENERATING & VOCALIZING] Streaming response with pipelined TTS...")
            output_wav = Path(f"recordings/derived/turn_{self.turn_counter}_assistant.wav")
            self.streaming_pipeline.output_path = output_wav

            try:
                stream_metrics = self.streaming_pipeline.execute_turn(
                    self.llm_args,
                    messages,
                    vad=self.vad,
                    enable_barge_in=self.enable_barge_in,
                    interruption_watermark_ms=self.interruption_watermark_ms,
                )
            except Exception as error:
                print(f"[Streaming Error] Failed during turn execution: {error}")
                collector.set_metadata("stream_error", str(error))
                collector.finish(include_transcripts=False)
                return True

            assistant_reply = stream_metrics["assistant_reply"].strip()
            clean_reply = sanitize_text_for_tts(assistant_reply)
            llm_meta = stream_metrics.get("llm_meta", {})

            # Record telemetry events
            collector.record_event(EventName.LLM_REQUEST_START, stream_metrics["t_llm_start"])
            if stream_metrics.get("t_llm_first_token"):
                collector.record_event(EventName.LLM_FIRST_TOKEN, stream_metrics["t_llm_first_token"])
            collector.record_event(EventName.LLM_STREAM_END, stream_metrics["t_llm_stream_end"])
            collector.record_event(EventName.TTS_REQUEST_START, stream_metrics["t_tts_request_start"])
            collector.record_event(EventName.TTS_FIRST_CHUNK, stream_metrics["t_tts_first_chunk"])
            collector.record_event(EventName.TTS_SYNTH_END, stream_metrics["t_tts_synth_end"])
            collector.record_event(EventName.PLAYBACK_ONSET, stream_metrics["t_playback_onset"])
            collector.record_event(EventName.PLAYBACK_FINISHED, stream_metrics["t_playback_finished"])

            collector.set_metadata("pipeline_mode", "streaming_pipelined")
            collector.set_metadata("prompt_tokens", llm_meta.get("prompt_tokens"))
            collector.set_metadata("output_tokens", llm_meta.get("output_tokens"))
            collector.set_metadata("ollama_load_ms", llm_meta.get("load_duration_ms"))
            collector.set_metadata("tts_audio_duration_sec", stream_metrics.get("audio_duration_sec"))
            collector.set_metadata("chunks_synthesized", stream_metrics.get("chunks_synthesized"))
            collector.set_metadata("chunks_played", stream_metrics.get("chunks_played"))
            if stream_metrics.get("interrupted"):
                interrupt_lat = stream_metrics.get("interruption_latency_ms", 0.0)
                sustained_ms = stream_metrics.get("interruption_sustained_ms", 0.0)
                collector.set_metadata("interrupted", True)
                collector.set_metadata("interruption_latency_ms", interrupt_lat)
                collector.set_metadata("interruption_sustained_ms", sustained_ms)
                spoken_reply = stream_metrics.get("spoken_reply", clean_reply)
                print(
                    f"\n>>> [BARGE-IN DETECTED] Playback halted by user interruption! "
                    f"Latency: {interrupt_lat:.1f} ms (Sustained speech: {sustained_ms:.1f} ms) <<<\n"
                    f"[Context Preservation] Assistant speech truncated to: \"{spoken_reply}\""
                )

            # Calculate pipelined timing
            t_first_audio = stream_metrics.get("t_playback_onset")
            t_last_speech = vad_metrics.get("t_last_speech")
            if t_first_audio and t_last_speech:
                total_time_to_first_audio_ms = (t_first_audio - t_last_speech) * 1000.0
            else:
                total_time_to_first_audio_ms = 0.0

            ttft_ms = (stream_metrics["t_llm_first_token"] - stream_metrics["t_llm_start"]) * 1000.0 if (stream_metrics.get("t_llm_first_token") and stream_metrics.get("t_llm_start")) else 0.0
            ttfa_ms = stream_metrics.get("ttfa_ms", 0.0) or 0.0
            llm_latency_ms = (stream_metrics["t_llm_stream_end"] - stream_metrics["t_llm_start"]) * 1000.0 if (stream_metrics.get("t_llm_stream_end") and stream_metrics.get("t_llm_start")) else 0.0
            overlap_ms = (stream_metrics["t_llm_stream_end"] - stream_metrics["t_playback_onset"]) * 1000.0 if (stream_metrics.get("t_llm_stream_end") and stream_metrics.get("t_playback_onset")) else 0.0

            print(f"\n--- {turn_id} Pipelined Latency Breakdown ---")
            print(f"1. Endpointing Silence Delay:   {vad_delay_ms:>8.1f} ms")
            print(f"2. Speech-to-Text (STT):        {stt_latency_ms:>8.1f} ms")
            print(f"3. LLM Time to First Token:     {ttft_ms:>8.1f} ms")
            print(f"4. First Sentence TTS (TTFA):   {ttfa_ms:>8.1f} ms")
            print(f"---------------------------------------------")
            print(f"Total Time to Audible Speech:   {total_time_to_first_audio_ms:>8.1f} ms ({total_time_to_first_audio_ms/1000.0:.2f} s)")
            print(f"   (LLM total generation:       {llm_latency_ms:>8.1f} ms)")
            if overlap_ms > 0:
                print(f"   >>> Overlap Advantage: Speech began {overlap_ms:.1f} ms before LLM finished generating! <<<")
            print(f"{'='*59}")

        else:
            # ----------------------------------------------------
            # STATE 3: GENERATING RESPONSE (Sequential Baseline)
            # ----------------------------------------------------
            print("[State: GENERATING] Requesting response from local Qwen...")
            t_llm_start = time.perf_counter()
            collector.record_event(EventName.LLM_REQUEST_START, t_llm_start)
            try:
                llm_result = stream_chat(self.llm_args, messages, return_metadata=True)
                if isinstance(llm_result, tuple):
                    assistant_reply, llm_meta = llm_result
                else:
                    assistant_reply, llm_meta = llm_result, {}
                assistant_reply = assistant_reply.strip()
            except Exception as error:
                print(f"[LLM Error] Failed to generate response: {error}")
                collector.set_metadata("llm_error", str(error))
                collector.finish(include_transcripts=False)
                return True
            t_llm_end = time.perf_counter()
            llm_latency_ms = (t_llm_end - t_llm_start) * 1000.0

            if llm_meta.get("t_first_token"):
                collector.record_event(EventName.LLM_FIRST_TOKEN, llm_meta["t_first_token"])
            collector.record_event(EventName.LLM_STREAM_END, llm_meta.get("t_stream_end", t_llm_end))
            collector.set_metadata("pipeline_mode", "sequential_baseline")
            collector.set_metadata("prompt_tokens", llm_meta.get("prompt_tokens"))
            collector.set_metadata("output_tokens", llm_meta.get("output_tokens"))
            collector.set_metadata("ollama_load_ms", llm_meta.get("load_duration_ms"))

            if not assistant_reply:
                print("[LLM] Empty response returned; skipping synthesis.")
                collector.set_metadata("empty_llm", True)
                collector.finish(include_transcripts=False)
                return True

            # ----------------------------------------------------
            # STATE 4: SYNTHESIZING & PLAYING (Sequential Baseline)
            # ----------------------------------------------------
            clean_reply = sanitize_text_for_tts(assistant_reply)
            if not clean_reply:
                print("[TTS] Reply contained only emojis/symbols; skipping synthesis.")
                collector.set_metadata("empty_clean_reply", True)
                collector.finish(include_transcripts=False)
                return True

            print("[State: SYNTHESIZING & PLAYING] Vocalizing answer through headphones...")
            tts_metrics = synthesize_and_play(
                voice=self.piper_voice,
                text=clean_reply,
                output_path=Path(f"recordings/derived/turn_{self.turn_counter}_assistant.wav"),
                play_audio=True,
            )

            if tts_metrics:
                collector.record_event(EventName.TTS_REQUEST_START, tts_metrics.get("t_synth_start"))
                collector.record_event(EventName.TTS_FIRST_CHUNK, tts_metrics.get("t_first_chunk"))
                collector.record_event(EventName.TTS_SYNTH_END, tts_metrics.get("t_synth_end"))
                collector.record_event(EventName.PLAYBACK_ONSET, tts_metrics.get("t_play_start"))
                collector.record_event(EventName.PLAYBACK_FINISHED, tts_metrics.get("t_play_end"))
                collector.set_metadata("tts_audio_duration_sec", tts_metrics.get("audio_duration_sec"))
                collector.set_metadata("tts_rtf", tts_metrics.get("rtf"))

            # Calculate sequential timeline to first audible sound
            ttfa_ms = tts_metrics.get("ttfa_ms", 0.0)
            total_time_to_first_audio_ms = vad_delay_ms + stt_latency_ms + llm_latency_ms + ttfa_ms

            print(f"\n--- {turn_id} Latency Breakdown ---")
            print(f"1. Endpointing Silence Delay:   {vad_delay_ms:>8.1f} ms")
            print(f"2. Speech-to-Text (STT):        {stt_latency_ms:>8.1f} ms")
            print(f"3. Language Model (LLM Total):  {llm_latency_ms:>8.1f} ms")
            print(f"4. Text-to-Speech (TTFA):       {ttfa_ms:>8.1f} ms")
            print(f"---------------------------------------------")
            print(f"Total Time to Audible Speech:   {total_time_to_first_audio_ms:>8.1f} ms ({total_time_to_first_audio_ms/1000.0:.2f} s)")
            print(f"{'='*59}")

        # Determine actual spoken reply to record in telemetry and dialogue history
        if self.stream_tts:
            recorded_reply = stream_metrics.get("spoken_reply") or clean_reply
        else:
            recorded_reply = clean_reply

        # Finalize and log structured telemetry record
        collector.set_transcripts(transcript, recorded_reply)
        record = collector.finish(include_transcripts=False)
        print(f"[Telemetry] Saved turn {self.turn_counter} metrics to {self.logger.log_file}")

        # Update bounded conversational history
        if transcript and recorded_reply:
            self.history.extend([
                {"role": "user", "content": transcript},
                {"role": "assistant", "content": recorded_reply},
            ])
            self.history = self.history[-(self.max_history_turns * 2):]

        # Timing validation: assert monotonic forward progression
        timestamps = record.timestamps_mono
        if self.stream_tts:
            # In streaming mode, playback onset can precede LLM stream completion
            ordered_events = [
                EventName.SPEECH_START,
                EventName.LAST_SPEECH_SAMPLE,
                EventName.ENDPOINT_DECISION,
                EventName.STT_START,
                EventName.STT_END,
                EventName.LLM_REQUEST_START,
                EventName.TTS_REQUEST_START,
                EventName.TTS_FIRST_CHUNK,
                EventName.PLAYBACK_ONSET,
                EventName.PLAYBACK_FINISHED,
            ]
        else:
            ordered_events = [
                EventName.SPEECH_START,
                EventName.LAST_SPEECH_SAMPLE,
                EventName.ENDPOINT_DECISION,
                EventName.STT_START,
                EventName.STT_END,
                EventName.LLM_REQUEST_START,
                EventName.LLM_FIRST_TOKEN,
                EventName.LLM_STREAM_END,
                EventName.TTS_REQUEST_START,
                EventName.TTS_FIRST_CHUNK,
                EventName.TTS_SYNTH_END,
                EventName.PLAYBACK_ONSET,
                EventName.PLAYBACK_FINISHED,
            ]
        present_events = [e for e in ordered_events if e in timestamps]
        is_strictly_ordered = all(
            timestamps[present_events[i]] <= timestamps[present_events[i + 1]]
            for i in range(len(present_events) - 1)
        )
        if is_strictly_ordered:
            print(f"[Timing Validation] Monotonic order verified ({len(present_events)} events in forward progression).")
        else:
            print("[Timing Warning] Monotonic ordering anomaly detected!")

        if self.inject_delay_ms > 0:
            measured_queue = record.durations_ms.get("queue_stt_to_llm_ms", 0.0)
            delta_err = abs(measured_queue - self.inject_delay_ms)
            print(
                f"[Timing Validation] Injected delay: {self.inject_delay_ms:.1f} ms | "
                f"Measured queue: {measured_queue:.1f} ms (Delta: {delta_err:.2f} ms)"
            )

        # Half-duplex buffer flush: small pause to ensure audio devices settle
        time.sleep(0.1)
        return True

    def loop(self) -> None:
        """Run the interactive conversation until interrupted or exited."""
        try:
            while True:
                continue_loop = self.run_turn()
                if not continue_loop:
                    break
        except KeyboardInterrupt:
            print("\n\n[Coordinator] Keyboard interrupt received. Exiting.")
        finally:
            print("Voice Agent session ended cleanly. Goodbye!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local conversational VoiceAgent.")
    parser.add_argument(
        "--silence-ms",
        type=float,
        default=800.0,
        help="silence duration in milliseconds to declare turn completion (default: 800 ms)",
    )
    parser.add_argument(
        "--pre-roll-ms",
        type=float,
        default=300.0,
        help="audio pre-roll in milliseconds (default: 300 ms)",
    )
    parser.add_argument(
        "--max-history-turns",
        type=int,
        default=3,
        help="maximum dialogue turns retained in memory (default: 3)",
    )
    parser.add_argument(
        "--inject-delay-ms",
        type=float,
        default=0.0,
        help="inject artificial queue delay in milliseconds to validate timing instrumentation",
    )
    parser.add_argument(
        "--stream-tts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable overlapped streaming sentence-chunked TTS (default: True; pass --no-stream-tts for baseline sequential mode)",
    )
    parser.add_argument(
        "--stream-stt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable overlapped rolling chunked STT during speech capture (default: True; pass --no-stream-stt for batch mode)",
    )
    parser.add_argument(
        "--phrase-tts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable ultra-low latency phrase-level TTS streaming (3-5 words) (default: True; pass --no-phrase-tts for sentence chunking)",
    )
    parser.add_argument(
        "--dynamic-endpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable dynamic syntactic/prosodic turn prediction to reduce silence cutoff to 288 ms (default: True)",
    )
    parser.add_argument(
        "--listen-timeout-sec",
        type=float,
        default=20.0,
        help="inactivity timeout in seconds before ending session if no speech is detected (default: 20s)",
    )
    parser.add_argument(
        "--barge-in",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable full-duplex live barge-in / interruption detection during speech playback (default: True)",
    )
    parser.add_argument(
        "--interruption-watermark-ms",
        type=float,
        default=160.0,
        help="minimum contiguous speech duration in milliseconds to qualify an interruption and reject transient clicks (default: 160 ms)",
    )
    args = parser.parse_args()

    agent = VoiceAgentCoordinator(
        silence_threshold_ms=args.silence_ms,
        pre_roll_ms=args.pre_roll_ms,
        max_history_turns=args.max_history_turns,
        inject_delay_ms=args.inject_delay_ms,
        stream_tts=args.stream_tts,
        stream_stt=args.stream_stt,
        phrase_tts=args.phrase_tts,
        dynamic_turn_prediction=args.dynamic_endpointing,
        listen_timeout_sec=args.listen_timeout_sec,
        enable_barge_in=args.barge_in,
        interruption_watermark_ms=args.interruption_watermark_ms,
    )
    agent.loop()


if __name__ == "__main__":
    main()
