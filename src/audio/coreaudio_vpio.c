// Copyright (C) 2026 Akshat
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Apple Silicon CoreAudio VoiceProcessingIO (VPIO) Native C Bridge.
 *
 * Harnesses macOS kernel-level AudioUnit (kAudioUnitSubType_VoiceProcessingIO)
 * for hardware-accelerated Acoustic Echo Cancellation (AEC), Automatic Gain Control (AGC),
 * and full-duplex double-talk barge-in on built-in MacBook speakers and microphone.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <AudioToolbox/AudioToolbox.h>

#define RING_BUFFER_CAPACITY (64 * 1024) // 1.37 s at 48 kHz, 4.10 s at 16 kHz

typedef struct {
    float data[RING_BUFFER_CAPACITY];
    int head;
    int tail;
    int count;
    // Speaker gain is applied when reading so it also affects queued samples.
    float gain, target_gain, start_gain;
    int ramp_length, ramp_position;
    pthread_mutex_t lock;
} RingBuffer;

static void ring_buffer_init(RingBuffer *rb) {
    memset(rb->data, 0, sizeof(rb->data));
    rb->head = 0;
    rb->tail = 0;
    rb->count = 0;
    rb->gain = rb->target_gain = rb->start_gain = 1.0f;
    rb->ramp_position = rb->ramp_length = 0;
    pthread_mutex_init(&rb->lock, NULL);
}

static void ring_buffer_destroy(RingBuffer *rb) {
    pthread_mutex_destroy(&rb->lock);
}

static void ring_buffer_clear(RingBuffer *rb) {
    pthread_mutex_lock(&rb->lock);
    rb->head = 0;
    rb->tail = 0;
    rb->count = 0;
    pthread_mutex_unlock(&rb->lock);
}

static void ring_buffer_fade_and_clear(RingBuffer *rb, int fade_samples) {
    pthread_mutex_lock(&rb->lock);
    // Bake the current volume into the tail before resetting for the next turn.
    float fade_gain = rb->gain;
    rb->gain = rb->target_gain = rb->start_gain = 1.0f;
    rb->ramp_position = rb->ramp_length = 0;
    int available = rb->count;
    if (available <= 0 || fade_samples <= 0) {
        rb->head = 0;
        rb->tail = 0;
        rb->count = 0;
        pthread_mutex_unlock(&rb->lock);
        return;
    }

    int N = available < fade_samples ? available : fade_samples;
    if (N > 1) {
        const float pi_val = 3.14159265358979323846f;
        for (int i = 0; i < N; i++) {
            float phase = (pi_val * (float)i) / (float)(N - 1);
            float w = 0.5f * (1.0f + cosf(phase));
            int idx = (rb->tail + i) % RING_BUFFER_CAPACITY;
            rb->data[idx] *= w * fade_gain;
        }
    } else {
        rb->data[rb->tail] = 0.0f;
    }

    rb->count = N;
    rb->head = (rb->tail + N) % RING_BUFFER_CAPACITY;
    pthread_mutex_unlock(&rb->lock);
}

static int ring_buffer_write(RingBuffer *rb, const float *src, int num_samples) {
    pthread_mutex_lock(&rb->lock);
    int written = 0;
    while (written < num_samples && rb->count < RING_BUFFER_CAPACITY) {
        rb->data[rb->head] = src[written++];
        rb->head = (rb->head + 1) % RING_BUFFER_CAPACITY;
        rb->count++;
    }
    pthread_mutex_unlock(&rb->lock);
    return written;
}

static int ring_buffer_read(RingBuffer *rb, float *dst, int num_samples) {
    pthread_mutex_lock(&rb->lock);
    int read = 0;
    while (read < num_samples && rb->count > 0) {
        dst[read++] = rb->data[rb->tail];
        rb->tail = (rb->tail + 1) % RING_BUFFER_CAPACITY;
        rb->count--;
    }
    if (rb->gain != 1.0f || rb->ramp_position < rb->ramp_length) {
        for (int i = 0; i < read; ++i) {
            if (rb->ramp_position < rb->ramp_length) {
                float phase = 3.14159265f * ++rb->ramp_position / rb->ramp_length;
                rb->gain = rb->target_gain + (rb->start_gain - rb->target_gain)
                         * (0.5f + 0.5f * cosf(phase));
            }
            dst[i] *= rb->gain;
        }
    }
    pthread_mutex_unlock(&rb->lock);
    return read;
}

static int ring_buffer_available(RingBuffer *rb) {
    pthread_mutex_lock(&rb->lock);
    int count = rb->count;
    pthread_mutex_unlock(&rb->lock);
    return count;
}

/* ----------------- CoreAudio VPIO Context ----------------- */

typedef struct {
    AudioComponentInstance audio_unit;
    RingBuffer playback_ring;
    RingBuffer capture_ring;
    float *temp_input_buffer;
    int temp_input_capacity;
    int sample_rate;
    atomic_int is_running;
    int is_initialized;
    pthread_mutex_t state_lock;
} VPIOContext;

static VPIOContext g_vpio = { .state_lock = PTHREAD_MUTEX_INITIALIZER };

/* CoreAudio Input Callback (Microphone Capture with AEC) */
static OSStatus InputCallbackProc(
    void *inRefCon,
    AudioUnitRenderActionFlags *ioActionFlags,
    const AudioTimeStamp *inTimeStamp,
    UInt32 inBusNumber,
    UInt32 inNumberFrames,
    AudioBufferList *ioData)
{
    VPIOContext *ctx = (VPIOContext *)inRefCon;
    if (!ctx->is_running) {
        return noErr;
    }

    if (inNumberFrames > ctx->temp_input_capacity) {
        return noErr;
    }

    AudioBufferList bufferList;
    bufferList.mNumberBuffers = 1;
    bufferList.mBuffers[0].mNumberChannels = 1;
    bufferList.mBuffers[0].mDataByteSize = inNumberFrames * sizeof(float);
    bufferList.mBuffers[0].mData = ctx->temp_input_buffer;

    OSStatus status = AudioUnitRender(
        ctx->audio_unit,
        ioActionFlags,
        inTimeStamp,
        1, // Bus 1 = Input
        inNumberFrames,
        &bufferList
    );

    if (status == noErr) {
        ring_buffer_write(&ctx->capture_ring, (const float *)ctx->temp_input_buffer, (int)inNumberFrames);
    }
    return status;
}

/* CoreAudio Render Callback (Speaker Output) */
static OSStatus RenderCallbackProc(
    void *inRefCon,
    AudioUnitRenderActionFlags *ioActionFlags,
    const AudioTimeStamp *inTimeStamp,
    UInt32 inBusNumber,
    UInt32 inNumberFrames,
    AudioBufferList *ioData)
{
    VPIOContext *ctx = (VPIOContext *)inRefCon;
    if (!ioData || !ioData->mNumberBuffers || !ioData->mBuffers[0].mData ||
        inNumberFrames > ioData->mBuffers[0].mDataByteSize / sizeof(float)) {
        return kAudio_ParamError;
    }
    float *outBuffer = (float *)ioData->mBuffers[0].mData;

    if (!ctx->is_running) {
        memset(outBuffer, 0, inNumberFrames * sizeof(float));
        return noErr;
    }

    int read = ring_buffer_read(&ctx->playback_ring, outBuffer, (int)inNumberFrames);
    if (read < (int)inNumberFrames) {
        // Underrun or assistant silent: zero-fill remaining frames
        memset(outBuffer + read, 0, (inNumberFrames - read) * sizeof(float));
    }
    return noErr;
}

/* ----------------- Exported C API Functions ----------------- */

int vpio_init(int sample_rate) {
    pthread_mutex_lock(&g_vpio.state_lock);
    if (g_vpio.is_initialized) {
        pthread_mutex_unlock(&g_vpio.state_lock);
        return -11; // The singleton already has an owner.
    }

    g_vpio.sample_rate = sample_rate > 0 ? sample_rate : 16000;
    g_vpio.temp_input_capacity = 4096;
    g_vpio.temp_input_buffer = (float *)malloc(g_vpio.temp_input_capacity * sizeof(float));
    if (!g_vpio.temp_input_buffer) {
        pthread_mutex_unlock(&g_vpio.state_lock);
        return -1;
    }

    AudioComponentDescription desc;
    desc.componentType = kAudioUnitType_Output;
    desc.componentSubType = kAudioUnitSubType_VoiceProcessingIO;
    desc.componentManufacturer = kAudioUnitManufacturer_Apple;
    desc.componentFlags = 0;
    desc.componentFlagsMask = 0;

    AudioComponent comp = AudioComponentFindNext(NULL, &desc);
    if (!comp) {
        free(g_vpio.temp_input_buffer);
        pthread_mutex_unlock(&g_vpio.state_lock);
        return -2;
    }

    OSStatus status = AudioComponentInstanceNew(comp, &g_vpio.audio_unit);
    if (status != noErr) {
        free(g_vpio.temp_input_buffer);
        pthread_mutex_unlock(&g_vpio.state_lock);
        return -3;
    }

    // Enable Input on Bus 1
    UInt32 enableIO = 1;
    status = AudioUnitSetProperty(g_vpio.audio_unit, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Input, 1, &enableIO, sizeof(enableIO));
    if (status != noErr) {
        AudioComponentInstanceDispose(g_vpio.audio_unit);
        free(g_vpio.temp_input_buffer);
        pthread_mutex_unlock(&g_vpio.state_lock);
        return -4;
    }

    // Enable Output on Bus 0
    status = AudioUnitSetProperty(g_vpio.audio_unit, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Output, 0, &enableIO, sizeof(enableIO));
    if (status != noErr) {
        AudioComponentInstanceDispose(g_vpio.audio_unit);
        free(g_vpio.temp_input_buffer);
        pthread_mutex_unlock(&g_vpio.state_lock);
        return -5;
    }

    // Stream Format: Float32, Mono, Linear PCM at requested sample rate
    AudioStreamBasicDescription asbd = {0};
    asbd.mSampleRate = (Float64)g_vpio.sample_rate;
    asbd.mFormatID = kAudioFormatLinearPCM;
    asbd.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked | kAudioFormatFlagsNativeEndian;
    asbd.mBitsPerChannel = 32;
    asbd.mChannelsPerFrame = 1;
    asbd.mBytesPerFrame = 4;
    asbd.mFramesPerPacket = 1;
    asbd.mBytesPerPacket = 4;

    // Set format for input scope of Bus 0 (Speaker playback)
    status = AudioUnitSetProperty(g_vpio.audio_unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, &asbd, sizeof(asbd));
    if (status != noErr) {
        AudioComponentInstanceDispose(g_vpio.audio_unit);
        free(g_vpio.temp_input_buffer);
        pthread_mutex_unlock(&g_vpio.state_lock);
        return -6;
    }

    // Set format for output scope of Bus 1 (Microphone capture)
    status = AudioUnitSetProperty(g_vpio.audio_unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 1, &asbd, sizeof(asbd));
    if (status != noErr) {
        AudioComponentInstanceDispose(g_vpio.audio_unit);
        free(g_vpio.temp_input_buffer);
        pthread_mutex_unlock(&g_vpio.state_lock);
        return -7;
    }

    // Register Input Callback (Global scope for input proc)
    AURenderCallbackStruct inputCallback;
    inputCallback.inputProc = InputCallbackProc;
    inputCallback.inputProcRefCon = &g_vpio;
    status = AudioUnitSetProperty(g_vpio.audio_unit, kAudioOutputUnitProperty_SetInputCallback, kAudioUnitScope_Global, 0, &inputCallback, sizeof(inputCallback));
    if (status != noErr) {
        AudioComponentInstanceDispose(g_vpio.audio_unit);
        free(g_vpio.temp_input_buffer);
        pthread_mutex_unlock(&g_vpio.state_lock);
        return -8;
    }

    // Register Render Callback (Input scope of Bus 0 for speaker)
    AURenderCallbackStruct renderCallback;
    renderCallback.inputProc = RenderCallbackProc;
    renderCallback.inputProcRefCon = &g_vpio;
    status = AudioUnitSetProperty(g_vpio.audio_unit, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0, &renderCallback, sizeof(renderCallback));
    if (status != noErr) {
        AudioComponentInstanceDispose(g_vpio.audio_unit);
        free(g_vpio.temp_input_buffer);
        pthread_mutex_unlock(&g_vpio.state_lock);
        return -9;
    }

    // Ensure Voice Processing (AEC) is active
    UInt32 bypassAEC = 0;
    AudioUnitSetProperty(g_vpio.audio_unit, kAUVoiceIOProperty_BypassVoiceProcessing, kAudioUnitScope_Global, 0, &bypassAEC, sizeof(bypassAEC));

    // Disable Automatic Gain Control (AGC) to prevent boosting residual echo into false triggers
    UInt32 enableAGC = 0;
    AudioUnitSetProperty(g_vpio.audio_unit, kAUVoiceIOProperty_VoiceProcessingEnableAGC, kAudioUnitScope_Global, 0, &enableAGC, sizeof(enableAGC));

    status = AudioUnitInitialize(g_vpio.audio_unit);
    if (status != noErr) {
        AudioComponentInstanceDispose(g_vpio.audio_unit);
        free(g_vpio.temp_input_buffer);
        pthread_mutex_unlock(&g_vpio.state_lock);
        return -10;
    }

    ring_buffer_init(&g_vpio.playback_ring);
    ring_buffer_init(&g_vpio.capture_ring);
    g_vpio.is_initialized = 1;
    g_vpio.is_running = 0;
    pthread_mutex_unlock(&g_vpio.state_lock);
    return 0; // Success
}

int vpio_start(void) {
    pthread_mutex_lock(&g_vpio.state_lock);
    if (!g_vpio.is_initialized) {
        pthread_mutex_unlock(&g_vpio.state_lock);
        return -1;
    }
    if (g_vpio.is_running) {
        pthread_mutex_unlock(&g_vpio.state_lock);
        return 0;
    }

    OSStatus status = AudioOutputUnitStart(g_vpio.audio_unit);
    if (status == noErr) {
        g_vpio.is_running = 1;
    }
    pthread_mutex_unlock(&g_vpio.state_lock);
    return (status == noErr) ? 0 : (int)status;
}

int vpio_stop(void) {
    pthread_mutex_lock(&g_vpio.state_lock);
    if (!g_vpio.is_initialized) {
        pthread_mutex_unlock(&g_vpio.state_lock);
        return 0;
    }

    OSStatus status = noErr;
    if (g_vpio.is_running) {
        status = AudioOutputUnitStop(g_vpio.audio_unit);
        g_vpio.is_running = 0;
    }
    ring_buffer_fade_and_clear(&g_vpio.playback_ring, 0);
    ring_buffer_clear(&g_vpio.capture_ring);
    pthread_mutex_unlock(&g_vpio.state_lock);
    return (status == noErr) ? 0 : (int)status;
}

void vpio_set_playback_gain(float gain, int frames) {
    if (!g_vpio.is_initialized || !isfinite(gain)) return;
    RingBuffer *rb = &g_vpio.playback_ring;
    pthread_mutex_lock(&rb->lock);
    rb->start_gain = rb->gain;
    rb->target_gain = fminf(1.0f, fmaxf(0.0f, gain));
    rb->ramp_position = 0;
    rb->ramp_length = frames;
    if (frames <= 0) rb->gain = rb->target_gain;
    pthread_mutex_unlock(&rb->lock);
}

int vpio_write_speaker(const float *samples, int num_samples) {
    if (!g_vpio.is_initialized || samples == NULL || num_samples <= 0) {
        return 0;
    }
    return ring_buffer_write(&g_vpio.playback_ring, samples, num_samples);
}

int vpio_read_mic(float *dst, int num_samples) {
    if (!g_vpio.is_initialized || dst == NULL || num_samples <= 0) {
        return 0;
    }
    return ring_buffer_read(&g_vpio.capture_ring, dst, num_samples);
}

int vpio_get_mic_available(void) {
    if (!g_vpio.is_initialized) {
        return 0;
    }
    return ring_buffer_available(&g_vpio.capture_ring);
}

int vpio_get_playback_queued(void) {
    if (!g_vpio.is_initialized) {
        return 0;
    }
    return ring_buffer_available(&g_vpio.playback_ring);
}

void vpio_fade_and_clear_playback(int fade_samples) {
    if (g_vpio.is_initialized) {
        ring_buffer_fade_and_clear(&g_vpio.playback_ring, fade_samples);
    }
}

void vpio_clear_playback(void) {
    vpio_fade_and_clear_playback(g_vpio.sample_rate * 12 / 1000);
}

void vpio_clear_capture(void) {
    if (g_vpio.is_initialized) {
        ring_buffer_clear(&g_vpio.capture_ring);
    }
}

int vpio_is_running(void) {
    return g_vpio.is_running;
}

void vpio_destroy(void) {
    pthread_mutex_lock(&g_vpio.state_lock);
    if (g_vpio.is_initialized) {
        if (g_vpio.is_running) {
            AudioOutputUnitStop(g_vpio.audio_unit);
            g_vpio.is_running = 0;
        }
        AudioUnitUninitialize(g_vpio.audio_unit);
        AudioComponentInstanceDispose(g_vpio.audio_unit);

        ring_buffer_destroy(&g_vpio.playback_ring);
        ring_buffer_destroy(&g_vpio.capture_ring);

        if (g_vpio.temp_input_buffer) {
            free(g_vpio.temp_input_buffer);
            g_vpio.temp_input_buffer = NULL;
        }
        g_vpio.is_initialized = 0;
    }
    pthread_mutex_unlock(&g_vpio.state_lock);
}
