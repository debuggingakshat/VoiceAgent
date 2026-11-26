/**
 * Dedicated C11 compilation unit for miniaudio.
 *
 * Isolates miniaudio macros and platform headers from WebRTC C++20 headers.
 */
#ifdef __APPLE__
#define MA_NO_RUNTIME_LINKING
#endif

#define MINIAUDIO_IMPLEMENTATION
#include "miniaudio.h"
