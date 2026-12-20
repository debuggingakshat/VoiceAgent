// Copyright (C) 2026 Akshat
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Cross-Platform WebRTC AEC3 + miniaudio Native C++ Bridge.
 *
 * Mirrors src/audio/coreaudio_vpio.c ABI and DSP invariants so Linux and Windows
 * achieve zero-GIL, click-free, full-duplex acoustic echo cancellation:
 *  - Thread-safe playback & capture ring buffers (64K samples @ 16 kHz)
 *  - Synchronized 10 ms (160-sample @ 16 kHz) WebRTC EchoCanceller3 render/capture loop
 *  - High-pass rumble/DC filtering prior to echo estimation
 *  - 12 ms Hann raised-cosine fade-out on barge-in playback abort
 *  - Deterministic offline processing hook for CI & synthetic ERLE tests
 */

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>

#include "api/echo_canceller3_config.h"
#include "api/echo_canceller3_factory.h"
#include "api/echo_control.h"
#include "api/environment.h"
#include "audio_processing/audio_buffer.h"
#include "audio_processing/high_pass_filter.h"
#include "miniaudio.h"

#if defined(_WIN32) || defined(_WIN64)
#define VA_AEC3_EXPORT __declspec(dllexport)
#else
#define VA_AEC3_EXPORT __attribute__((visibility("default")))
#endif

namespace {

constexpr int kDefaultSampleRate = 16000;
constexpr int kRingBufferCapacity = 64 * 1024;  // ~4.096s at 16 kHz
constexpr int kStageCapacity = 16384;           // Zero-allocation callback staging buffer
constexpr float kPcm16Scale = 32768.0f;
constexpr float kPi = 3.14159265358979323846f;

struct RingBuffer {
    float data[kRingBufferCapacity]{};
    int head = 0;
    int tail = 0;
    int count = 0;
    std::mutex lock;

    void clear() {
        std::lock_guard<std::mutex> guard(lock);
        head = 0;
        tail = 0;
        count = 0;
    }

    void fade_and_clear(int fade_samples) {
        std::lock_guard<std::mutex> guard(lock);
        int available = count;
        if (available <= 0 || fade_samples <= 0) {
            head = 0;
            tail = 0;
            count = 0;
            return;
        }

        int n = available < fade_samples ? available : fade_samples;
        if (n > 1) {
            for (int i = 0; i < n; ++i) {
                float phase = (kPi * static_cast<float>(i)) / static_cast<float>(n - 1);
                float w = 0.5f * (1.0f + std::cos(phase));
                int idx = (tail + i) % kRingBufferCapacity;
                data[idx] *= w;
            }
        } else {
            data[tail] = 0.0f;
        }

        count = n;
        head = (tail + n) % kRingBufferCapacity;
    }

    int write(const float* src, int num_samples) {
        if (!src || num_samples <= 0) {
            return 0;
        }
        std::lock_guard<std::mutex> guard(lock);
        int written = 0;
        while (written < num_samples && count < kRingBufferCapacity) {
            data[head] = src[written++];
            head = (head + 1) % kRingBufferCapacity;
            ++count;
        }
        return written;
    }

    int read(float* dst, int num_samples) {
        if (!dst || num_samples <= 0) {
            return 0;
        }
        std::lock_guard<std::mutex> guard(lock);
        int read_cnt = 0;
        while (read_cnt < num_samples && count > 0) {
            dst[read_cnt++] = data[tail];
            tail = (tail + 1) % kRingBufferCapacity;
            --count;
        }
        return read_cnt;
    }

    int available() {
        std::lock_guard<std::mutex> guard(lock);
        return count;
    }
};

// Single-thread lock-free staging FIFO owned exclusively by the audio callback
struct StageFifo {
    float data[kStageCapacity]{};
    int head = 0;
    int tail = 0;
    int count = 0;

    void clear() {
        head = 0;
        tail = 0;
        count = 0;
    }

    void push(const float* src, int num_samples) {
        for (int i = 0; i < num_samples; ++i) {
            if (count == kStageCapacity) {
                // Drop oldest sample to preserve real-time continuity under extreme overrun
                tail = (tail + 1) % kStageCapacity;
                --count;
            }
            data[head] = src[i];
            head = (head + 1) % kStageCapacity;
            ++count;
        }
    }

    void pop(float* dst, int num_samples) {
        for (int i = 0; i < num_samples; ++i) {
            dst[i] = data[tail];
            tail = (tail + 1) % kStageCapacity;
            --count;
        }
    }
};

struct Aec3Context {
    int sample_rate = kDefaultSampleRate;
    int frame_samples = 160;  // 10 ms at 16 kHz
    bool enable_hpf = true;
    bool offline_only = false;
    bool device_initialized = false;
    std::atomic<int> is_running{0};

    RingBuffer playback_ring;
    RingBuffer capture_ring;
    StageFifo render_stage;
    StageFifo capture_stage;

    float temp_render_frame[1024]{};
    float temp_capture_frame[1024]{};
    float temp_out_frame[1024]{};

    webrtc::Environment env;
    std::unique_ptr<webrtc::EchoControl> echo_control;
    std::unique_ptr<webrtc::HighPassFilter> hpf;
    std::unique_ptr<webrtc::AudioBuffer> render_audio;
    std::unique_ptr<webrtc::AudioBuffer> capture_audio;
    std::mutex aec_lock;

    ma_device device{};
};

void float_to_webrtc_buffer(const float* src, webrtc::AudioBuffer* dst_buf, int n) {
    float* const* ch = dst_buf->channels();
    for (int i = 0; i < n; ++i) {
        float scaled = src[i] * kPcm16Scale;
        if (scaled > 32767.0f) {
            scaled = 32767.0f;
        } else if (scaled < -32768.0f) {
            scaled = -32768.0f;
        }
        ch[0][i] = scaled;
    }
}

void webrtc_buffer_to_float(const webrtc::AudioBuffer* src_buf, float* dst, int n) {
    const float* const* ch = src_buf->channels_const();
    for (int i = 0; i < n; ++i) {
        float norm = ch[0][i] / kPcm16Scale;
        if (norm > 1.0f) {
            norm = 1.0f;
        } else if (norm < -1.0f) {
            norm = -1.0f;
        }
        dst[i] = norm;
    }
}

void process_10ms_locked(
    Aec3Context* ctx,
    const float* far_frame,
    const float* near_frame,
    float* out_frame
) {
    const int n = ctx->frame_samples;
    float_to_webrtc_buffer(far_frame, ctx->render_audio.get(), n);
    float_to_webrtc_buffer(near_frame, ctx->capture_audio.get(), n);

    if (ctx->enable_hpf && ctx->hpf) {
        ctx->hpf->Process(ctx->capture_audio.get(), false);
    }

    ctx->echo_control->AnalyzeRender(ctx->render_audio.get());
    ctx->echo_control->AnalyzeCapture(ctx->capture_audio.get());
    ctx->echo_control->ProcessCapture(ctx->capture_audio.get(), /*level_change=*/false);

    webrtc_buffer_to_float(ctx->capture_audio.get(), out_frame, n);
}

void ma_duplex_callback(
    ma_device* pDevice,
    void* pOutput,
    const void* pInput,
    ma_uint32 frameCount
) {
    auto* ctx = static_cast<Aec3Context*>(pDevice->pUserData);
    auto* out = static_cast<float*>(pOutput);
    const auto* in = static_cast<const float*>(pInput);
    const int frames = static_cast<int>(frameCount);

    if (!ctx || !ctx->is_running.load(std::memory_order_acquire)) {
        if (out && frames > 0) {
            std::memset(out, 0, static_cast<size_t>(frames) * sizeof(float));
        }
        return;
    }

    // 1. Render path: read queued speaker audio into hardware output buffer
    if (out && frames > 0) {
        int read_cnt = ctx->playback_ring.read(out, frames);
        if (read_cnt < frames) {
            std::memset(out + read_cnt, 0, static_cast<size_t>(frames - read_cnt) * sizeof(float));
        }
        ctx->render_stage.push(out, frames);
    }

    // 2. Capture path: stage raw microphone input
    if (in && frames > 0) {
        ctx->capture_stage.push(in, frames);
    }

    // 3. Process synchronized 10 ms frames through WebRTC AEC3
    const int f_len = ctx->frame_samples;
    while (ctx->render_stage.count >= f_len && ctx->capture_stage.count >= f_len) {
        ctx->render_stage.pop(ctx->temp_render_frame, f_len);
        ctx->capture_stage.pop(ctx->temp_capture_frame, f_len);
        {
            std::lock_guard<std::mutex> aec_guard(ctx->aec_lock);
            process_10ms_locked(
                ctx,
                ctx->temp_render_frame,
                ctx->temp_capture_frame,
                ctx->temp_out_frame
            );
        }
        ctx->capture_ring.write(ctx->temp_out_frame, f_len);
    }
}

// Device periods count frames at the negotiated hardware rate, even when
// miniaudio resamples to the 16 kHz callback format.
constexpr int period_ms(ma_uint32 frames, ma_uint32 device_rate, int callback_rate) {
    return static_cast<int>(frames * 1000ULL / (device_rate ? device_rate : callback_rate));
}
static_assert(period_ms(480, 48000, 16000) == 10);
static_assert(period_ms(441, 44100, 16000) == 10);
static_assert(period_ms(160, 0, 16000) == 10);

Aec3Context* create_common(int sample_rate, int enable_hpf, int initial_delay_ms, bool offline_only) {
    int rate = sample_rate > 0 ? sample_rate : kDefaultSampleRate;
    if (rate != 16000 && rate != 32000 && rate != 48000) {
        return nullptr;
    }
    int frame_len = rate / 100;
    if (frame_len > 1024) {
        return nullptr;
    }

    auto ctx = std::make_unique<Aec3Context>();
    ctx->sample_rate = rate;
    ctx->frame_samples = frame_len;
    ctx->enable_hpf = (enable_hpf != 0);
    ctx->offline_only = offline_only;

    webrtc::EchoCanceller3Config config;
    if (initial_delay_ms > 0) {
        // 1 block = 4 ms; set sensible initial search delay
        config.delay.default_delay = static_cast<size_t>(std::max(1, initial_delay_ms / 4));
    }
    config.filter.initial_state_seconds = 0.5f;
    config.filter.conservative_initial_phase = false;

    webrtc::EchoCanceller3Factory factory(config);
    ctx->echo_control = factory.Create(ctx->env, rate, 1, 1);
    if (!ctx->echo_control) {
        return nullptr;
    }
    if (initial_delay_ms >= 0) {
        ctx->echo_control->SetAudioBufferDelay(initial_delay_ms);
    }

    if (ctx->enable_hpf) {
        ctx->hpf = std::make_unique<webrtc::HighPassFilter>(rate, 1);
    }
    ctx->render_audio = std::make_unique<webrtc::AudioBuffer>(rate, 1, rate, 1, rate, 1);
    ctx->capture_audio = std::make_unique<webrtc::AudioBuffer>(rate, 1, rate, 1, rate, 1);

    if (!offline_only) {
        ma_device_config dev_cfg = ma_device_config_init(ma_device_type_duplex);
        dev_cfg.sampleRate = static_cast<ma_uint32>(rate);
        dev_cfg.periodSizeInFrames = static_cast<ma_uint32>(frame_len);
        dev_cfg.periods = 2;
        dev_cfg.performanceProfile = ma_performance_profile_low_latency;
        dev_cfg.capture.format = ma_format_f32;
        dev_cfg.capture.channels = 1;
        dev_cfg.playback.format = ma_format_f32;
        dev_cfg.playback.channels = 1;
        dev_cfg.dataCallback = ma_duplex_callback;
        dev_cfg.pUserData = ctx.get();

        if (ma_device_init(nullptr, &dev_cfg, &ctx->device) != MA_SUCCESS) {
            return nullptr;
        }
        ctx->device_initialized = true;

        // Estimate nominal audio buffer delay from miniaudio negotiated period sizes
        if (initial_delay_ms <= 0) {
            const auto& capture = ctx->device.capture;
            const auto& playback = ctx->device.playback;
            const int cap_ms = period_ms(capture.internalPeriodSizeInFrames, capture.internalSampleRate, rate);
            const int pb_ms = period_ms(playback.internalPeriodSizeInFrames, playback.internalSampleRate, rate);
            int est_delay = std::max(10, cap_ms + pb_ms);
            ctx->echo_control->SetAudioBufferDelay(est_delay);
        }
    }

    return ctx.release();
}

}  // namespace

extern "C" {

VA_AEC3_EXPORT void* aec3_create(int sample_rate, int enable_hpf, int initial_delay_ms) {
    return create_common(sample_rate, enable_hpf, initial_delay_ms, /*offline_only=*/false);
}

VA_AEC3_EXPORT void* aec3_create_offline(int sample_rate, int enable_hpf, int initial_delay_ms) {
    return create_common(sample_rate, enable_hpf, initial_delay_ms, /*offline_only=*/true);
}

VA_AEC3_EXPORT int aec3_start(void* handle) {
    auto* ctx = static_cast<Aec3Context*>(handle);
    if (!ctx) {
        return -1;
    }
    if (ctx->offline_only) {
        ctx->is_running.store(1, std::memory_order_release);
        return 0;
    }
    if (!ctx->device_initialized) {
        return -2;
    }
    if (ctx->is_running.load(std::memory_order_acquire)) {
        return 0;
    }
    ctx->render_stage.clear();
    ctx->capture_stage.clear();
    ctx->is_running.store(1, std::memory_order_release);
    if (ma_device_start(&ctx->device) != MA_SUCCESS) {
        ctx->is_running.store(0, std::memory_order_release);
        return -3;
    }
    return 0;
}

VA_AEC3_EXPORT int aec3_stop(void* handle) {
    auto* ctx = static_cast<Aec3Context*>(handle);
    if (!ctx) {
        return -1;
    }
    ctx->is_running.store(0, std::memory_order_release);
    if (!ctx->offline_only && ctx->device_initialized) {
        ma_device_stop(&ctx->device);
    }
    ctx->playback_ring.clear();
    ctx->capture_ring.clear();
    return 0;
}

VA_AEC3_EXPORT int aec3_write_speaker(void* handle, const float* samples, int num_samples) {
    auto* ctx = static_cast<Aec3Context*>(handle);
    if (!ctx || !samples || num_samples <= 0) {
        return 0;
    }
    return ctx->playback_ring.write(samples, num_samples);
}

VA_AEC3_EXPORT int aec3_read_mic(void* handle, float* dst, int num_samples) {
    auto* ctx = static_cast<Aec3Context*>(handle);
    if (!ctx || !dst || num_samples <= 0) {
        return 0;
    }
    return ctx->capture_ring.read(dst, num_samples);
}

VA_AEC3_EXPORT int aec3_mic_available(void* handle) {
    auto* ctx = static_cast<Aec3Context*>(handle);
    if (!ctx) {
        return 0;
    }
    return ctx->capture_ring.available();
}

VA_AEC3_EXPORT int aec3_playback_queued(void* handle) {
    auto* ctx = static_cast<Aec3Context*>(handle);
    if (!ctx) {
        return 0;
    }
    return ctx->playback_ring.available();
}

VA_AEC3_EXPORT void aec3_clear_playback(void* handle, int fade_samples) {
    auto* ctx = static_cast<Aec3Context*>(handle);
    if (!ctx) {
        return;
    }
    ctx->playback_ring.fade_and_clear(fade_samples);
}

VA_AEC3_EXPORT void aec3_clear_capture(void* handle) {
    auto* ctx = static_cast<Aec3Context*>(handle);
    if (!ctx) {
        return;
    }
    ctx->capture_ring.clear();
}

VA_AEC3_EXPORT int aec3_is_running(void* handle) {
    auto* ctx = static_cast<Aec3Context*>(handle);
    if (!ctx) {
        return 0;
    }
    return ctx->is_running.load(std::memory_order_acquire);
}

VA_AEC3_EXPORT void aec3_set_stream_delay_ms(void* handle, int delay_ms) {
    auto* ctx = static_cast<Aec3Context*>(handle);
    if (!ctx || !ctx->echo_control || delay_ms < 0) {
        return;
    }
    std::lock_guard<std::mutex> aec_guard(ctx->aec_lock);
    ctx->echo_control->SetAudioBufferDelay(delay_ms);
}

VA_AEC3_EXPORT int aec3_get_metrics(void* handle, double* erl_db, double* erle_db, int* delay_ms) {
    auto* ctx = static_cast<Aec3Context*>(handle);
    if (!ctx || !ctx->echo_control) {
        return -1;
    }
    webrtc::EchoControl::Metrics m{};
    {
        std::lock_guard<std::mutex> aec_guard(ctx->aec_lock);
        m = ctx->echo_control->GetMetrics();
    }
    if (erl_db) {
        *erl_db = m.echo_return_loss;
    }
    if (erle_db) {
        *erle_db = m.echo_return_loss_enhancement;
    }
    if (delay_ms) {
        *delay_ms = m.delay_ms;
    }
    return 0;
}

VA_AEC3_EXPORT int aec3_process_frame_offline(
    void* handle,
    const float* far_samples,
    const float* near_samples,
    float* out_samples,
    int num_samples
) {
    auto* ctx = static_cast<Aec3Context*>(handle);
    if (!ctx || !far_samples || !near_samples || !out_samples || num_samples <= 0) {
        return -1;
    }
    const int step = ctx->frame_samples;
    int processed = 0;
    std::lock_guard<std::mutex> aec_guard(ctx->aec_lock);
    while (processed + step <= num_samples) {
        process_10ms_locked(
            ctx,
            far_samples + processed,
            near_samples + processed,
            out_samples + processed
        );
        processed += step;
    }
    return processed;
}

VA_AEC3_EXPORT void aec3_destroy(void* handle) {
    auto* ctx = static_cast<Aec3Context*>(handle);
    if (!ctx) {
        return;
    }
    aec3_stop(handle);
    if (ctx->device_initialized) {
        ma_device_uninit(&ctx->device);
        ctx->device_initialized = false;
    }
    delete ctx;
}

}  // extern "C"
