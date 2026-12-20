// Copyright (C) 2026 Akshat
// SPDX-License-Identifier: GPL-3.0-or-later

// macOS, no audio device needed. Link AudioToolbox and CoreAudio.
#include "../src/audio/coreaudio_vpio.c"
#include <assert.h>

int main(void) {
    RingBuffer *speaker = &g_vpio.playback_ring;
    ring_buffer_init(speaker);
    g_vpio.is_initialized = 1;
    float in[4096], out[4096];
    for (int i = 0; i < 4096; ++i) in[i] = 1.0f;
    assert(ring_buffer_write(speaker, in, 4096) == 4096);
    vpio_set_playback_gain(0.25f, 800);
    assert(ring_buffer_read(speaker, out, 400) == 400);
    assert(fabsf(out[399] - 0.625f) < 1e-5f);
    assert(ring_buffer_read(speaker, out, 400) == 400);
    assert(out[399] == 0.25f);
    vpio_set_playback_gain(1.0f, 1600);
    assert(ring_buffer_read(speaker, out, 1600) == 1600);
    assert(out[1599] == 1.0f);
    vpio_set_playback_gain(0.25f, 800);
    assert(ring_buffer_read(speaker, out, 800) == 800);
    vpio_fade_and_clear_playback(192);
    vpio_set_playback_gain(1.0f, 0);
    assert(ring_buffer_read(speaker, out, 4096) == 192);
    assert(out[0] == 0.25f && out[191] == 0.0f);
    for (int i = 1; i < 192; ++i) assert(out[i] <= out[i - 1]);
    assert(ring_buffer_write(speaker, in, 1) == 1);
    assert(ring_buffer_read(speaker, out, 1) == 1 && out[0] == 1.0f);
    g_vpio.sample_rate = 48000;
    assert(ring_buffer_write(speaker, in, 4096) == 4096);
    vpio_clear_playback();
    assert(ring_buffer_read(speaker, out, 4096) == 576);
    assert(out[575] == 0.0f);
    assert(vpio_init(16000) != 0);
    assert(RenderCallbackProc(&g_vpio, NULL, NULL, 0, 1, NULL) == kAudio_ParamError);
    ring_buffer_init(&g_vpio.capture_ring);
    assert(ring_buffer_write(&g_vpio.capture_ring, in, 16) == 16);
    assert(vpio_stop() == 0);
    assert(vpio_get_mic_available() == 0 && vpio_get_playback_queued() == 0);
    ring_buffer_destroy(&g_vpio.capture_ring);
    ring_buffer_destroy(speaker);
    return 0;
}
