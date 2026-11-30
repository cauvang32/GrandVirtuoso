#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>
#include <type_traits>
#include <vector>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <mmsystem.h>
#  define GV_API __declspec(dllexport)
#else
#  include <dlfcn.h>
#  define GV_API __attribute__((visibility("default")))
#endif

// Dynamic ABI bindings for FluidSynth + native audio output (PulseAudio on Linux, WinMM on Windows).
// Allows compiling without requiring libfluidsynth-dev headers.

inline void* gv_dlopen(const char* path) {
    if (!path || !path[0]) return nullptr;
#ifdef _WIN32
    return reinterpret_cast<void*>(LoadLibraryA(path));
#else
    return dlopen(path, RTLD_LOCAL | RTLD_LAZY);
#endif
}

inline void* gv_dlsym(void* handle, const char* sym) {
    if (!handle || !sym) return nullptr;
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(handle), sym));
#else
    return dlsym(handle, sym);
#endif
}

inline void gv_dlclose(void* handle) {
    if (!handle) return;
#ifdef _WIN32
    FreeLibrary(reinterpret_cast<HMODULE>(handle));
#else
    dlclose(handle);
#endif
}

extern "C" {

typedef void fluid_settings_t;
typedef void fluid_synth_t;

struct pa_sample_spec {
    int32_t format;
    uint32_t rate;
    uint8_t channels;
};

struct pa_buffer_attr {
    uint32_t maxlength;
    uint32_t tlength;
    uint32_t prebuf;
    uint32_t minreq;
    uint32_t fragsize;
};

typedef void pa_simple;

constexpr int32_t GV_PA_SAMPLE_FLOAT32LE = 5;
constexpr int32_t GV_PA_STREAM_PLAYBACK = 1;

} // extern "C"

struct FluidPulseABI {
    void* fluid_handle = nullptr;
    void* pulse_handle = nullptr;
    bool loaded = false;

    // FluidSynth symbols
    fluid_settings_t* (*new_fluid_settings)() = nullptr;
    void (*delete_fluid_settings)(fluid_settings_t*) = nullptr;
    int (*fluid_settings_setint)(fluid_settings_t*, const char*, int) = nullptr;
    int (*fluid_settings_setnum)(fluid_settings_t*, const char*, double) = nullptr;
    int (*fluid_settings_setstr)(fluid_settings_t*, const char*, const char*) = nullptr;

    fluid_synth_t* (*new_fluid_synth)(fluid_settings_t*) = nullptr;
    void (*delete_fluid_synth)(fluid_synth_t*) = nullptr;

    int (*fluid_synth_sfload)(fluid_synth_t*, const char*, int) = nullptr;
    int (*fluid_synth_sfunload)(fluid_synth_t*, int, int) = nullptr;

    int (*fluid_synth_noteon)(fluid_synth_t*, int, int, int) = nullptr;
    int (*fluid_synth_noteoff)(fluid_synth_t*, int, int) = nullptr;
    int (*fluid_synth_cc)(fluid_synth_t*, int, int, int) = nullptr;
    int (*fluid_synth_program_change)(fluid_synth_t*, int, int) = nullptr;
    int (*fluid_synth_program_select)(fluid_synth_t*, int, int, int, int) = nullptr;
    int (*fluid_synth_bank_select)(fluid_synth_t*, int, int) = nullptr;
    int (*fluid_synth_sfont_select)(fluid_synth_t*, int, int) = nullptr;
    int (*fluid_synth_pitch_bend)(fluid_synth_t*, int, int) = nullptr;
    int (*fluid_synth_all_notes_off)(fluid_synth_t*, int) = nullptr;
    int (*fluid_synth_all_sounds_off)(fluid_synth_t*, int) = nullptr;
    int (*fluid_synth_system_reset)(fluid_synth_t*) = nullptr;

    int (*fluid_synth_write_float)(fluid_synth_t*, int, void*, int, int, void*, int, int) = nullptr;
    int (*fluid_synth_set_interp_method)(fluid_synth_t*, int, int) = nullptr;
    int (*fluid_synth_set_polyphony)(fluid_synth_t*, int) = nullptr;
    void (*fluid_synth_set_gain)(fluid_synth_t*, float) = nullptr;
    int (*fluid_synth_reverb_on)(fluid_synth_t*, int, int) = nullptr;
    int (*fluid_synth_chorus_on)(fluid_synth_t*, int, int) = nullptr;
    int (*fluid_synth_get_active_voice_count)(fluid_synth_t*) = nullptr;
    int (*fluid_synth_set_channel_type)(fluid_synth_t*, int, int) = nullptr;

    // PulseAudio Simple symbols (Linux)
    pa_simple* (*pa_simple_new)(const char*, const char*, int32_t, const char*,
                                const char*, const pa_sample_spec*, const void*,
                                const pa_buffer_attr*, int*) = nullptr;
    int (*pa_simple_write)(pa_simple*, const void*, unsigned long, int*) = nullptr;
    int (*pa_simple_drain)(pa_simple*, int*) = nullptr;
    int (*pa_simple_flush)(pa_simple*, int*) = nullptr;
    void (*pa_simple_free)(pa_simple*) = nullptr;
    uint64_t (*pa_simple_get_latency)(pa_simple*, int*) = nullptr;

    bool init() {
        if (loaded) return true;
#ifdef _WIN32
        const char* fluid_candidates[] = {
            "libfluidsynth-3.dll",
            "fluidsynth-3.dll",
            "libfluidsynth.dll",
            "fluidsynth.dll",
        };
        for (const char* cand : fluid_candidates) {
            fluid_handle = gv_dlopen(cand);
            if (fluid_handle) break;
        }
#else
        fluid_handle = gv_dlopen("libfluidsynth.so.3");
        if (!fluid_handle) {
            fluid_handle = gv_dlopen("libfluidsynth.so");
        }
#endif
        if (!fluid_handle) return false;

        auto load_f = [&](auto& fn, const char* name) -> bool {
            using FnType = std::remove_reference_t<decltype(fn)>;
            fn = reinterpret_cast<FnType>(gv_dlsym(fluid_handle, name));
            return fn != nullptr;
        };

        bool ok = true;
        ok &= load_f(new_fluid_settings, "new_fluid_settings");
        ok &= load_f(delete_fluid_settings, "delete_fluid_settings");
        ok &= load_f(fluid_settings_setint, "fluid_settings_setint");
        ok &= load_f(fluid_settings_setnum, "fluid_settings_setnum");
        ok &= load_f(fluid_settings_setstr, "fluid_settings_setstr");
        ok &= load_f(new_fluid_synth, "new_fluid_synth");
        ok &= load_f(delete_fluid_synth, "delete_fluid_synth");
        ok &= load_f(fluid_synth_sfload, "fluid_synth_sfload");
        ok &= load_f(fluid_synth_sfunload, "fluid_synth_sfunload");
        ok &= load_f(fluid_synth_noteon, "fluid_synth_noteon");
        ok &= load_f(fluid_synth_noteoff, "fluid_synth_noteoff");
        ok &= load_f(fluid_synth_cc, "fluid_synth_cc");
        ok &= load_f(fluid_synth_program_change, "fluid_synth_program_change");
        ok &= load_f(fluid_synth_program_select, "fluid_synth_program_select");
        ok &= load_f(fluid_synth_bank_select, "fluid_synth_bank_select");
        ok &= load_f(fluid_synth_sfont_select, "fluid_synth_sfont_select");
        ok &= load_f(fluid_synth_pitch_bend, "fluid_synth_pitch_bend");
        ok &= load_f(fluid_synth_all_notes_off, "fluid_synth_all_notes_off");
        ok &= load_f(fluid_synth_all_sounds_off, "fluid_synth_all_sounds_off");
        ok &= load_f(fluid_synth_system_reset, "fluid_synth_system_reset");
        ok &= load_f(fluid_synth_write_float, "fluid_synth_write_float");
        ok &= load_f(fluid_synth_set_interp_method, "fluid_synth_set_interp_method");
        ok &= load_f(fluid_synth_set_polyphony, "fluid_synth_set_polyphony");
        ok &= load_f(fluid_synth_set_gain, "fluid_synth_set_gain");
        ok &= load_f(fluid_synth_reverb_on, "fluid_synth_reverb_on");
        ok &= load_f(fluid_synth_chorus_on, "fluid_synth_chorus_on");
        ok &= load_f(fluid_synth_get_active_voice_count, "fluid_synth_get_active_voice_count");
        ok &= load_f(fluid_synth_set_channel_type, "fluid_synth_set_channel_type");

#ifndef _WIN32
        pulse_handle = gv_dlopen("libpulse-simple.so.0");
        if (pulse_handle) {
            auto load_p = [&](auto& fn, const char* name) {
                using FnType = std::remove_reference_t<decltype(fn)>;
                fn = reinterpret_cast<FnType>(gv_dlsym(pulse_handle, name));
            };
            load_p(pa_simple_new, "pa_simple_new");
            load_p(pa_simple_write, "pa_simple_write");
            load_p(pa_simple_drain, "pa_simple_drain");
            load_p(pa_simple_flush, "pa_simple_flush");
            load_p(pa_simple_free, "pa_simple_free");
            load_p(pa_simple_get_latency, "pa_simple_get_latency");
        }
#endif

        loaded = ok;
        return ok;
    }
};

class GvAudioOut {
public:
    bool open(FluidPulseABI* abi, uint32_t sample_rate, int block_frames) {
        close();
        abi_ = abi;
        sample_rate_ = sample_rate;
        block_frames_ = block_frames;

#ifdef _WIN32
        constexpr WORD GV_WAVE_FMT_IEEE_FLOAT = 0x0003;
        WAVEFORMATEX wfx{};
        wfx.wFormatTag = GV_WAVE_FMT_IEEE_FLOAT;
        wfx.nChannels = 2;
        wfx.nSamplesPerSec = sample_rate;
        wfx.wBitsPerSample = 32;
        wfx.nBlockAlign = 8;
        wfx.nAvgBytesPerSec = sample_rate * 8;
        use_float_ = true;

        MMRESULT res = waveOutOpen(&hwo_, WAVE_MAPPER, &wfx, 0, 0, CALLBACK_NULL);
        if (res != MMSYSERR_NOERROR) {
            // Fallback to 16-bit PCM for legacy drivers
            use_float_ = false;
            std::memset(&wfx, 0, sizeof(wfx));
            wfx.wFormatTag = WAVE_FORMAT_PCM;
            wfx.nChannels = 2;
            wfx.nSamplesPerSec = sample_rate;
            wfx.wBitsPerSample = 16;
            wfx.nBlockAlign = 4;
            wfx.nAvgBytesPerSec = sample_rate * 4;
            res = waveOutOpen(&hwo_, WAVE_MAPPER, &wfx, 0, 0, CALLBACK_NULL);
        }
        if (res != MMSYSERR_NOERROR) {
            hwo_ = nullptr;
            return false;
        }

        size_t bytes_per_buf = static_cast<size_t>(block_frames) * 2 * (use_float_ ? sizeof(float) : sizeof(int16_t));
        for (int i = 0; i < kNumRingBufs; ++i) {
            ring_[i].assign(bytes_per_buf, 0);
            std::memset(&hdrs_[i], 0, sizeof(WAVEHDR));
            hdrs_[i].lpData = reinterpret_cast<LPSTR>(ring_[i].data());
            hdrs_[i].dwBufferLength = static_cast<DWORD>(bytes_per_buf);
            waveOutPrepareHeader(hwo_, &hdrs_[i], sizeof(WAVEHDR));
            hdrs_[i].dwFlags |= WHDR_DONE;
        }
        ring_idx_ = 0;
        return true;
#else
        if (!abi_ || !abi_->pa_simple_new) return false;
        pa_sample_spec spec{};
        spec.format = GV_PA_SAMPLE_FLOAT32LE;
        spec.rate = sample_rate;
        spec.channels = 2;

        pa_buffer_attr attr{};
        attr.maxlength = static_cast<uint32_t>(-1);
        attr.tlength = static_cast<uint32_t>(block_frames * 6 * 2 * sizeof(float));
        attr.prebuf = static_cast<uint32_t>(-1);
        attr.minreq = static_cast<uint32_t>(-1);
        attr.fragsize = static_cast<uint32_t>(-1);

        int err = 0;
        pa_ = abi_->pa_simple_new(
            nullptr, "GrandVirtuoso", GV_PA_STREAM_PLAYBACK, nullptr,
            "Concert Piano Audio", &spec, nullptr, &attr, &err);
        return pa_ != nullptr;
#endif
    }

    bool is_open() const {
#ifdef _WIN32
        return hwo_ != nullptr;
#else
        return pa_ != nullptr;
#endif
    }

    bool write_interleaved(const float* interleaved, int frames) {
#ifdef _WIN32
        if (!hwo_) return false;
        WAVEHDR& hdr = hdrs_[ring_idx_];
        while ((hdr.dwFlags & WHDR_DONE) == 0 && hwo_ != nullptr) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (use_float_) {
            size_t bytes = static_cast<size_t>(frames) * 2 * sizeof(float);
            std::memcpy(ring_[ring_idx_].data(), interleaved, std::min(bytes, ring_[ring_idx_].size()));
        } else {
            auto* dst = reinterpret_cast<int16_t*>(ring_[ring_idx_].data());
            int total = std::min(frames * 2, static_cast<int>(ring_[ring_idx_].size() / sizeof(int16_t)));
            for (int i = 0; i < total; ++i) {
                float s = std::clamp(interleaved[i], -1.0f, 1.0f);
                dst[i] = static_cast<int16_t>(s * 32767.0f);
            }
        }
        MMRESULT res = waveOutWrite(hwo_, &hdr, sizeof(WAVEHDR));
        ring_idx_ = (ring_idx_ + 1) % kNumRingBufs;
        return res == MMSYSERR_NOERROR;
#else
        if (!pa_ || !abi_ || !abi_->pa_simple_write) return false;
        int err = 0;
        return abi_->pa_simple_write(pa_, interleaved, static_cast<unsigned long>(frames * 2 * sizeof(float)), &err) >= 0;
#endif
    }

    void close() {
#ifdef _WIN32
        if (hwo_) {
            waveOutReset(hwo_);
            for (int i = 0; i < kNumRingBufs; ++i) {
                if (hdrs_[i].dwFlags & WHDR_PREPARED) {
                    waveOutUnprepareHeader(hwo_, &hdrs_[i], sizeof(WAVEHDR));
                }
            }
            waveOutClose(hwo_);
            hwo_ = nullptr;
        }
#else
        if (pa_ && abi_) {
            int err = 0;
            if (abi_->pa_simple_drain) abi_->pa_simple_drain(pa_, &err);
            if (abi_->pa_simple_free) abi_->pa_simple_free(pa_);
            pa_ = nullptr;
        }
#endif
    }

private:
    FluidPulseABI* abi_ = nullptr;
    uint32_t sample_rate_ = 48000;
    int block_frames_ = 256;
#ifdef _WIN32
    static constexpr int kNumRingBufs = 6;
    HWAVEOUT hwo_ = nullptr;
    bool use_float_ = true;
    std::array<WAVEHDR, kNumRingBufs> hdrs_{};
    std::array<std::vector<uint8_t>, kNumRingBufs> ring_{};
    int ring_idx_ = 0;
#else
    pa_simple* pa_ = nullptr;
#endif
};
