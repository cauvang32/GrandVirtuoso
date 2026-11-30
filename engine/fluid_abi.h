#pragma once

#include <cstdint>
#include <dlfcn.h>
#include <type_traits>

// Dynamic ABI bindings for libfluidsynth.so.3 and libpulse-simple.so.0
// Allows compiling with standard g++ without requiring -dev header packages.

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

    // PulseAudio Simple symbols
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
        fluid_handle = dlopen("libfluidsynth.so.3", RTLD_LAZY);
        if (!fluid_handle) return false;
        pulse_handle = dlopen("libpulse-simple.so.0", RTLD_LAZY);
        if (!pulse_handle) return false;

        auto load_f = [&](auto& fn, const char* name) -> bool {
            using FnType = std::remove_reference_t<decltype(fn)>;
            fn = reinterpret_cast<FnType>(dlsym(fluid_handle, name));
            return fn != nullptr;
        };
        auto load_p = [&](auto& fn, const char* name) -> bool {
            using FnType = std::remove_reference_t<decltype(fn)>;
            fn = reinterpret_cast<FnType>(dlsym(pulse_handle, name));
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

        ok &= load_p(pa_simple_new, "pa_simple_new");
        ok &= load_p(pa_simple_write, "pa_simple_write");
        ok &= load_p(pa_simple_drain, "pa_simple_drain");
        ok &= load_p(pa_simple_flush, "pa_simple_flush");
        ok &= load_p(pa_simple_free, "pa_simple_free");
        ok &= load_p(pa_simple_get_latency, "pa_simple_get_latency");

        loaded = ok;
        return ok;
    }
};
