#include "fluid_abi.h"
#include "dsp_chain.hpp"
#include "vst3_host.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

extern "C" {

struct GvMidiEvent {
    double time_sec;
    int32_t track;
    uint8_t status;
    uint8_t d1;
    uint8_t d2;
    uint8_t pad;
};

struct GvEngineState {
    int32_t is_playing;
    double current_time;
    double duration;
    float peak_l;
    float peak_r;
    float rms_l;
    float rms_r;
    int32_t active_voices;
    int32_t sustain_down;
    uint8_t active_keys[128];
    int8_t key_tracks[128];
};

typedef void (*GvProgressCb)(double progress, void* user_data);

} // extern "C"

static constexpr int GV_MAX_TRACKS = 128;
static constexpr int GV_MIDI_CHANNELS = 16;
static constexpr int GV_LIVE_CHANNEL = 16;
static constexpr int GV_TOTAL_CHANNELS = 32;
static constexpr int GV_SUBBLOCK_FRAMES = 64;
static constexpr int GV_AUDIO_BLOCK_FRAMES = 256;

static inline uint8_t apply_velocity_curve(uint8_t raw_vel, int curve_id, float humanize, uint32_t& rng_state) {
    if (raw_vel == 0) return 0;
    float x = static_cast<float>(raw_vel) / 127.0f;
    float y = x;
    switch (curve_id) {
        case 0: // Natural Concert
            y = 0.04f + 0.96f * std::pow(x, 0.92f);
            break;
        case 1: // Expressive Soft
            y = std::pow(x, 1.25f);
            break;
        case 2: // Dynamic Pop / Anime
            y = x * x * (3.0f - 2.0f * x);
            y = 0.35f * x + 0.65f * y;
            break;
        case 3: // Soft Night / Intimate
            y = 0.06f + 0.70f * std::pow(x, 1.05f);
            break;
        case 4: // Linear Raw
        default:
            y = x;
            break;
    }

    float vel_f = y * 127.0f;
    if (humanize > 0.001f) {
        rng_state = rng_state * 1664525u + 1013904223u;
        float r1 = static_cast<float>((rng_state >> 16) & 0xFFFF) / 65535.0f;
        rng_state = rng_state * 1664525u + 1013904223u;
        float r2 = static_cast<float>((rng_state >> 16) & 0xFFFF) / 65535.0f;
        float tri = (r1 + r2) - 1.0f;
        vel_f += tri * (humanize * 7.5f);
    }
    int v = static_cast<int>(std::lround(vel_f));
    return static_cast<uint8_t>(std::clamp(v, 1, 127));
}

struct SynthSession {
    FluidPulseABI* abi = nullptr;
    fluid_settings_t* settings = nullptr;
    fluid_synth_t* synth = nullptr;
    int gm_sfont_id = -1;
    int piano_sfont_id = -1;
    bool piano_shares_gm = false;
    bool piano_is_soft_master = false;

    static bool is_soft_master_piano_path(const char* path) {
        if (!path || path[0] == '\0') return false;
        std::string low = path;
        for (auto& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return (low.find("baldwin") != std::string::npos) || (low.find("balwin") != std::string::npos);
    }

    bool init(FluidPulseABI* shared_abi) {
        abi = shared_abi;
        settings = abi->new_fluid_settings();
        if (!settings) return false;
        abi->fluid_settings_setnum(settings, "synth.sample-rate", static_cast<double>(GV_SAMPLE_RATE));
        abi->fluid_settings_setint(settings, "synth.polyphony", 512);
        abi->fluid_settings_setint(settings, "synth.midi-channels", GV_TOTAL_CHANNELS);
        abi->fluid_settings_setint(settings, "synth.reverb.active", 0);
        abi->fluid_settings_setint(settings, "synth.chorus.active", 0);
        abi->fluid_settings_setint(settings, "synth.cpu-cores", 1);
        abi->fluid_settings_setnum(settings, "synth.gain", 1.15);

        synth = abi->new_fluid_synth(settings);
        if (!synth) return false;
        abi->fluid_synth_reverb_on(synth, -1, 0);
        abi->fluid_synth_chorus_on(synth, -1, 0);
        abi->fluid_synth_set_polyphony(synth, 512);
        abi->fluid_synth_set_gain(synth, 1.15f);
        abi->fluid_synth_set_interp_method(synth, -1, 7); // 7th-order sinc
        abi->fluid_synth_set_channel_type(synth, 9, 1);
        return true;
    }

    void destroy() {
        if (synth && abi) {
            abi->delete_fluid_synth(synth);
            synth = nullptr;
        }
        if (settings && abi) {
            abi->delete_fluid_settings(settings);
            settings = nullptr;
        }
        gm_sfont_id = -1;
        piano_sfont_id = -1;
        piano_shares_gm = false;
    }

    bool load_soundfonts(const char* gm_path, const char* piano_path) {
        if (!synth || !abi) return false;
        if (piano_sfont_id > 0 && !piano_shares_gm) {
            abi->fluid_synth_sfunload(synth, piano_sfont_id, 0);
        }
        piano_sfont_id = -1;
        piano_shares_gm = false;
        piano_is_soft_master = false;

        if (gm_sfont_id > 0) {
            abi->fluid_synth_sfunload(synth, gm_sfont_id, 0);
            gm_sfont_id = -1;
        }
        if (gm_path && gm_path[0] != '\0') {
            int id = abi->fluid_synth_sfload(synth, gm_path, 0);
            if (id > 0) gm_sfont_id = id;
        }
        if (piano_path && piano_path[0] != '\0') {
            if (gm_sfont_id > 0 && gm_path && std::strcmp(gm_path, piano_path) == 0) {
                piano_sfont_id = gm_sfont_id;
                piano_shares_gm = true;
            } else {
                int id = abi->fluid_synth_sfload(synth, piano_path, 0);
                if (id > 0) {
                    piano_sfont_id = id;
                    piano_is_soft_master = is_soft_master_piano_path(piano_path);
                }
            }
        }
        return (gm_sfont_id > 0 || piano_sfont_id > 0);
    }

    bool set_piano_soundfont(const char* piano_path, const char* gm_path) {
        if (!synth || !abi || !piano_path || piano_path[0] == '\0') return false;
        if (piano_sfont_id > 0 && !piano_shares_gm) {
            abi->fluid_synth_sfunload(synth, piano_sfont_id, 0);
        }
        piano_sfont_id = -1;
        piano_shares_gm = false;
        piano_is_soft_master = false;

        if (gm_sfont_id > 0 && gm_path && std::strcmp(gm_path, piano_path) == 0) {
            piano_sfont_id = gm_sfont_id;
            piano_shares_gm = true;
            return true;
        }
        int id = abi->fluid_synth_sfload(synth, piano_path, 0);
        if (id > 0) {
            piano_sfont_id = id;
            piano_is_soft_master = is_soft_master_piano_path(piano_path);
            return true;
        }
        return false;
    }

    bool set_gm_soundfont(const char* gm_path, const char* piano_path) {
        if (!synth || !abi || !gm_path || gm_path[0] == '\0') return false;
        bool was_shared = piano_shares_gm;
        if (gm_sfont_id > 0) {
            abi->fluid_synth_sfunload(synth, gm_sfont_id, 0);
            gm_sfont_id = -1;
        }
        if (was_shared) {
            piano_sfont_id = -1;
            piano_shares_gm = false;
            piano_is_soft_master = false;
            if (piano_path && piano_path[0] != '\0') {
                int pid = abi->fluid_synth_sfload(synth, piano_path, 0);
                if (pid > 0) {
                    piano_sfont_id = pid;
                    piano_is_soft_master = is_soft_master_piano_path(piano_path);
                }
            }
        }
        if (piano_sfont_id > 0 && piano_path && std::strcmp(gm_path, piano_path) == 0) {
            gm_sfont_id = piano_sfont_id;
            piano_shares_gm = true;
            piano_is_soft_master = false;
            return true;
        }
        int gid = abi->fluid_synth_sfload(synth, gm_path, 0);
        if (gid > 0) {
            gm_sfont_id = gid;
            return true;
        }
        return false;
    }

    void route_channel(int ch, int prog, int bank, bool has_prog, bool force_piano) {
        if (!synth || !abi) return;
        if (ch == GV_LIVE_CHANNEL) {
            int sf = (piano_sfont_id > 0) ? piano_sfont_id : gm_sfont_id;
            if (sf > 0) abi->fluid_synth_program_select(synth, ch, sf, 0, 0);
            return;
        }
        if (ch == 9) {
            if (!force_piano && gm_sfont_id > 0) {
                abi->fluid_synth_set_channel_type(synth, 9, 1);
                abi->fluid_synth_program_select(synth, 9, gm_sfont_id, 128, prog);
            }
            return;
        }
        bool use_piano = (piano_sfont_id > 0) && (force_piano || !has_prog || (prog >= 0 && prog <= 1));
        if (use_piano) {
            abi->fluid_synth_program_select(synth, ch, piano_sfont_id, 0, 0);
        } else if (gm_sfont_id > 0) {
            abi->fluid_synth_program_select(synth, ch, gm_sfont_id, bank, prog);
        } else if (piano_sfont_id > 0) {
            abi->fluid_synth_program_select(synth, ch, piano_sfont_id, 0, 0);
        }
    }
};

struct NoteInstance {
    int32_t track;
    uint8_t channel;
    uint8_t orig_pitch;
    uint8_t sounding_pitch;
    uint8_t velocity;
};

struct SequencerState {
    std::vector<GvMidiEvent> events;
    double duration_sec = 0.0;
    size_t next_idx = 0;
    double play_time = 0.0;

    std::array<int, GV_MIDI_CHANNELS> ch_prog{};
    std::array<int, GV_MIDI_CHANNELS> ch_bank{};
    std::array<bool, GV_MIDI_CHANNELS> ch_has_prog{};
    std::array<uint8_t, GV_MIDI_CHANNELS> ch_cc7{};
    std::array<int32_t, GV_MIDI_CHANNELS> ch_track{};
    std::array<bool, GV_MIDI_CHANNELS> ch_sustain{};
    bool any_sustain = false;
    bool is_multitrack_gm = false;

    std::vector<NoteInstance> active_notes;
    uint32_t rng_state = 0x9E3779B9u;

    void detect_multitrack_gm() {
        std::array<bool, GV_MIDI_CHANNELS> seen_note_ch{};
        int distinct_ch = 0;
        bool has_drums = false;
        bool has_non_piano_prog = false;
        for (const auto& ev : events) {
            uint8_t st = ev.status & 0xF0;
            uint8_t ch = ev.status & 0x0F;
            if (st == 0x90 && (ev.d2 & 0x7F) > 0) {
                if (ch == 9) has_drums = true;
                if (ch < GV_MIDI_CHANNELS && !seen_note_ch[ch]) {
                    seen_note_ch[ch] = true;
                    distinct_ch++;
                }
            } else if (st == 0xC0 && ch != 9) {
                if ((ev.d1 & 0x7F) >= 6) has_non_piano_prog = true;
            }
        }
        is_multitrack_gm = has_drums || has_non_piano_prog || (distinct_ch >= 2);
    }

    void clear_active() {
        active_notes.clear();
        ch_sustain.fill(false);
        any_sustain = false;
    }

    void reset_channels(SynthSession& sess, bool force_piano) {
        ch_prog.fill(0);
        ch_bank.fill(0);
        ch_has_prog.fill(false);
        ch_cc7.fill(100);
        ch_track.fill(-1);
        clear_active();
        if (!sess.synth) return;
        for (int ch = 0; ch < GV_MIDI_CHANNELS; ++ch) {
            sess.abi->fluid_synth_all_sounds_off(sess.synth, ch);
            sess.abi->fluid_synth_cc(sess.synth, ch, 121, 0);
            sess.abi->fluid_synth_cc(sess.synth, ch, 64, 0);
            sess.abi->fluid_synth_cc(sess.synth, ch, 7, 100);
            sess.abi->fluid_synth_cc(sess.synth, ch, 11, 127);
            sess.abi->fluid_synth_cc(sess.synth, ch, 10, 64);
            sess.abi->fluid_synth_pitch_bend(sess.synth, ch, 8192);
            sess.route_channel(ch, 0, 0, false, force_piano);
        }
        sess.route_channel(GV_LIVE_CHANNEL, 0, 0, false, true);
    }

    void refresh_sustain_flag() {
        bool s = false;
        for (int ch = 0; ch < GV_MIDI_CHANNELS; ++ch) {
            if (ch_sustain[ch]) {
                s = true;
                break;
            }
        }
        any_sustain = s;
    }
};

struct TrackPluginEntry {
    int32_t track = -1;
    std::unique_ptr<PluginSlot> slot;
};

struct PluginRoutingProxy {
    bool force_piano = false;
    int transpose = 0;
    GvDspParams dsp_params{};
    std::array<bool, GV_MAX_TRACKS> track_mute{};
    std::array<bool, GV_MAX_TRACKS> track_solo{};
    std::array<float, GV_MAX_TRACKS> track_gain{};
    std::array<int, GV_MAX_TRACKS> track_program{};
    bool any_solo = false;
    PluginSlot* global_inst = nullptr;
    std::vector<TrackPluginEntry>* track_insts = nullptr;

    PluginRoutingProxy() {
        track_gain.fill(1.0f);
        track_program.fill(-1);
    }

    PluginSlot* resolve_slot(int32_t track, uint8_t ch) const {
        if (track >= 0 && track_insts) {
            for (const auto& tp : *track_insts) {
                if (tp.track == track && tp.slot && tp.slot->is_loaded()) {
                    return tp.slot.get();
                }
            }
        }
        if (global_inst && global_inst->is_loaded() && ch != 9) {
            return global_inst;
        }
        return nullptr;
    }

    bool is_track_audible(int32_t track) const {
        if (track < 0 || track >= GV_MAX_TRACKS) return true;
        if (track_mute[track]) return false;
        if (any_solo && !track_solo[track]) return false;
        return true;
    }

    float get_track_gain(int32_t track) const {
        if (track < 0 || track >= GV_MAX_TRACKS) return 1.0f;
        return track_gain[track];
    }

    int get_track_program(int32_t track, uint8_t ch) const {
        if (ch == 9 || track < 0 || track >= GV_MAX_TRACKS) return -1;
        return track_program[track];
    }
};

struct GvEngine {
    FluidPulseABI abi;
    SynthSession live_sess;
    StudioDspChain live_dsp;
    SequencerState seq;

    PluginSlot master_fx;
    PluginSlot global_inst;
    std::vector<TrackPluginEntry> track_insts;

    std::mutex mu;
    std::thread audio_thread;
    std::atomic<bool> quit_flag{false};
    std::atomic<bool> playing{false};

    std::string gm_sf_path;
    std::string piano_sf_path;

    bool force_piano = false;
    bool loop_enabled = false;
    bool ab_enabled = false;
    double ab_start = 0.0;
    double ab_end = 0.0;
    double tempo_scale = 1.0;
    int transpose = 0;

    std::array<bool, GV_MAX_TRACKS> track_mute{};
    std::array<bool, GV_MAX_TRACKS> track_solo{};
    std::array<float, GV_MAX_TRACKS> track_gain{};
    std::array<int, GV_MAX_TRACKS> track_program{};
    bool any_solo = false;

    GvDspParams dsp_params{};

    std::array<uint8_t, 128> live_keys{};
    bool live_sustain = false;

    std::mutex state_mu;
    GvEngineState telemetry{};
};

static PluginRoutingProxy make_proxy(GvEngine* eng) {
    PluginRoutingProxy p;
    p.force_piano = eng->force_piano;
    p.transpose = eng->transpose;
    p.dsp_params = eng->dsp_params;
    p.track_mute = eng->track_mute;
    p.track_solo = eng->track_solo;
    p.track_gain = eng->track_gain;
    p.track_program = eng->track_program;
    p.any_solo = eng->any_solo;
    p.global_inst = &eng->global_inst;
    p.track_insts = &eng->track_insts;
    return p;
}

static float compute_channel_amp_gain(const SynthSession& sess, const SequencerState& seq,
                                      const PluginRoutingProxy& proxy, int ch, int32_t track) {
    int32_t eff_trk = (track >= 0) ? track : ((ch >= 0 && ch < GV_MIDI_CHANNELS) ? seq.ch_track[ch] : -1);
    float g = (eff_trk >= 0) ? proxy.get_track_gain(eff_trk) : 1.0f;
    if (eff_trk >= 0 && !proxy.is_track_audible(eff_trk)) {
        return 0.0f;
    }
    if (!proxy.force_piano && seq.is_multitrack_gm && ch != 9 && ch >= 0 && ch < GV_MIDI_CHANNELS &&
        sess.piano_is_soft_master && !sess.piano_shares_gm) {
        int ov_p = proxy.get_track_program(eff_trk, static_cast<uint8_t>(ch));
        int prog = (ov_p >= 0) ? ov_p : (seq.ch_has_prog[ch] ? seq.ch_prog[ch] : 0);
        if (prog >= 0 && prog <= 1) {
            g *= 1.78f;  // +5.0 dB makeup when soft-mastered Baldwin Piano plays alongside louder GM banks
        }
    }
    return g;
}

static float sync_channel_cc7(SynthSession& sess, const SequencerState& seq,
                              const PluginRoutingProxy& proxy, int ch, int32_t track) {
    if (!sess.synth || !sess.abi || ch < 0 || ch >= GV_MIDI_CHANNELS) return 1.0f;
    float amp = compute_channel_amp_gain(sess, seq, proxy, ch, track);
    int base = static_cast<int>(seq.ch_cc7[ch]);
    if (amp <= 0.005f || base <= 0) {
        sess.abi->fluid_synth_cc(sess.synth, ch, 7, 0);
        return 0.0f;
    }
    int eff = std::clamp(static_cast<int>(std::lround(static_cast<float>(base) * std::sqrt(amp))), 1, 127);
    sess.abi->fluid_synth_cc(sess.synth, ch, 7, eff);
    float ratio = static_cast<float>(eff) / static_cast<float>(base);
    float achieved = ratio * ratio;
    return (amp > achieved * 1.01f) ? (amp / std::max(0.01f, achieved)) : 1.0f;
}

static void refresh_live_mix_locked(GvEngine* eng) {
    if (!eng->live_sess.synth) return;
    auto proxy = make_proxy(eng);
    for (int ch = 0; ch < GV_MIDI_CHANNELS; ++ch) {
        if (eng->seq.ch_track[ch] >= 0) {
            sync_channel_cc7(eng->live_sess, eng->seq, proxy, ch, eng->seq.ch_track[ch]);
        }
    }
    for (size_t i = eng->seq.active_notes.size(); i > 0; --i) {
        const auto& n = eng->seq.active_notes[i - 1];
        if (!proxy.is_track_audible(n.track) || proxy.get_track_gain(n.track) <= 0.005f) {
            PluginSlot* rel_slot = proxy.resolve_slot(n.track, n.channel);
            if (rel_slot) {
                rel_slot->push_note_off(n.channel, n.sounding_pitch);
            } else {
                eng->abi.fluid_synth_noteoff(eng->live_sess.synth, n.channel, n.sounding_pitch);
            }
            eng->seq.active_notes.erase(eng->seq.active_notes.begin() + (i - 1));
        }
    }
}

static void dispatch_midi_event(SynthSession& sess, SequencerState& seq, const GvMidiEvent& ev,
                                const PluginRoutingProxy& proxy, bool notes_enabled) {
    uint8_t status_type = ev.status & 0xF0;
    uint8_t ch = ev.status & 0x0F;
    PluginSlot* slot = proxy.resolve_slot(ev.track, ch);
    if (ev.track >= 0 && ch < GV_MIDI_CHANNELS) {
        seq.ch_track[ch] = ev.track;
    }

    switch (status_type) {
        case 0x90: {
            uint8_t pitch = ev.d1 & 0x7F;
            uint8_t raw_vel = ev.d2 & 0x7F;
            if (raw_vel > 0) {
                if (!notes_enabled) return;
                if (ch == 9 && proxy.force_piano && !slot) return;
                if (!proxy.is_track_audible(ev.track)) return;

                float tgain = proxy.get_track_gain(ev.track);
                if (tgain <= 0.005f) return;

                int ov_prog = proxy.get_track_program(ev.track, ch);
                if (ov_prog >= 0) {
                    uint8_t ov = static_cast<uint8_t>(ov_prog & 0x7F);
                    if (!seq.ch_has_prog[ch] || seq.ch_prog[ch] != ov) {
                        seq.ch_prog[ch] = ov;
                        seq.ch_has_prog[ch] = true;
                        sess.route_channel(ch, ov, seq.ch_bank[ch], true, proxy.force_piano);
                    }
                }

                int tr = (ch == 9) ? 0 : proxy.transpose;
                int sp = std::clamp(static_cast<int>(pitch) + tr, 0, 127);
                uint8_t shaped_vel = apply_velocity_curve(
                    raw_vel, proxy.dsp_params.velocity_curve, proxy.dsp_params.humanize, seq.rng_state);

                if (slot) {
                    slot->push_note_on(ch, static_cast<uint8_t>(sp), shaped_vel);
                } else {
                    float res_g = sync_channel_cc7(sess, seq, proxy, ch, ev.track);
                    if (res_g > 1.01f) {
                        int gained = static_cast<int>(std::lround(static_cast<float>(shaped_vel) * res_g));
                        shaped_vel = static_cast<uint8_t>(std::clamp(gained, 1, 127));
                    }
                    sess.abi->fluid_synth_noteon(sess.synth, ch, sp, shaped_vel);
                }
                seq.active_notes.push_back(NoteInstance{
                    ev.track, ch, pitch, static_cast<uint8_t>(sp), raw_vel
                });
                return;
            }
            [[fallthrough]];
        }
        case 0x80: {
            uint8_t pitch = ev.d1 & 0x7F;
            for (size_t i = seq.active_notes.size(); i > 0; --i) {
                auto& n = seq.active_notes[i - 1];
                if (n.channel == ch && n.orig_pitch == pitch &&
                    (ev.track < 0 || n.track == ev.track || ch == 9)) {
                    PluginSlot* rel_slot = proxy.resolve_slot(n.track, ch);
                    if (rel_slot) {
                        rel_slot->push_note_off(ch, n.sounding_pitch);
                    } else {
                        sess.abi->fluid_synth_noteoff(sess.synth, ch, n.sounding_pitch);
                    }
                    seq.active_notes.erase(seq.active_notes.begin() + (i - 1));
                    return;
                }
            }
            for (size_t i = seq.active_notes.size(); i > 0; --i) {
                auto& n = seq.active_notes[i - 1];
                if (n.channel == ch && n.orig_pitch == pitch) {
                    PluginSlot* rel_slot = proxy.resolve_slot(n.track, ch);
                    if (rel_slot) {
                        rel_slot->push_note_off(ch, n.sounding_pitch);
                    } else {
                        sess.abi->fluid_synth_noteoff(sess.synth, ch, n.sounding_pitch);
                    }
                    seq.active_notes.erase(seq.active_notes.begin() + (i - 1));
                    return;
                }
            }
            if (notes_enabled) {
                int tr = (ch == 9) ? 0 : proxy.transpose;
                int sp = std::clamp(static_cast<int>(pitch) + tr, 0, 127);
                if (slot) {
                    slot->push_note_off(ch, static_cast<uint8_t>(sp));
                } else {
                    sess.abi->fluid_synth_noteoff(sess.synth, ch, sp);
                }
            }
            break;
        }
        case 0xB0: {
            uint8_t cc = ev.d1 & 0x7F;
            uint8_t val = ev.d2 & 0x7F;
            if (cc == 0) {
                seq.ch_bank[ch] = val;
            } else if (cc == 7) {
                seq.ch_cc7[ch] = val;
                if (!slot && ev.track >= 0) {
                    sync_channel_cc7(sess, seq, proxy, ch, ev.track);
                    break;
                }
            } else if (cc == 64) {
                seq.ch_sustain[ch] = (val >= 64);
                seq.refresh_sustain_flag();
            } else if (cc == 120 || cc == 123) {
                seq.active_notes.erase(
                    std::remove_if(seq.active_notes.begin(), seq.active_notes.end(),
                                   [ch](const NoteInstance& n) { return n.channel == ch; }),
                    seq.active_notes.end());
            }
            if (ev.track < 0) {
                // Global CC (e.g. Smart Auto-Pedal): forward to FluidSynth & any active instrument plugins
                sess.abi->fluid_synth_cc(sess.synth, ch, cc, val);
                if (proxy.global_inst && proxy.global_inst->is_loaded()) {
                    proxy.global_inst->push_midi(ev.status, cc, val);
                }
                if (proxy.track_insts) {
                    for (const auto& tp : *proxy.track_insts) {
                        if (tp.slot && tp.slot->is_loaded()) {
                            tp.slot->push_midi(ev.status, cc, val);
                        }
                    }
                }
            } else if (slot) {
                slot->push_midi(ev.status, cc, val);
            } else {
                sess.abi->fluid_synth_cc(sess.synth, ch, cc, val);
            }
            break;
        }
        case 0xC0: {
            uint8_t prog = ev.d1 & 0x7F;
            int ov_prog = proxy.get_track_program(ev.track, ch);
            if (ov_prog >= 0) {
                prog = static_cast<uint8_t>(ov_prog & 0x7F);
            }
            seq.ch_prog[ch] = prog;
            seq.ch_has_prog[ch] = true;
            sess.route_channel(ch, prog, seq.ch_bank[ch], true, proxy.force_piano);
            sync_channel_cc7(sess, seq, proxy, ch, ev.track);
            break;
        }
        case 0xE0: {
            int lsb = ev.d1 & 0x7F;
            int msb = ev.d2 & 0x7F;
            int bend = (msb << 7) | lsb;
            if (slot) {
                slot->push_midi(ev.status, ev.d1, ev.d2);
            } else {
                sess.abi->fluid_synth_pitch_bend(sess.synth, ch, bend);
            }
            break;
        }
        default:
            break;
    }
}

static void reset_all_plugins(GvEngine* eng) {
    if (eng->global_inst.is_loaded()) eng->global_inst.reset();
    for (auto& tp : eng->track_insts) {
        if (tp.slot && tp.slot->is_loaded()) tp.slot->reset();
    }
    if (eng->master_fx.is_loaded()) eng->master_fx.reset();
}

static void seek_internal(GvEngine* eng, double target_sec) {
    target_sec = std::clamp(target_sec, 0.0, eng->seq.duration_sec);
    eng->seq.reset_channels(eng->live_sess, eng->force_piano);
    reset_all_plugins(eng);
    eng->live_dsp.reset();
    eng->seq.play_time = target_sec;
    eng->seq.next_idx = 0;

    auto proxy = make_proxy(eng);
    const size_t total = eng->seq.events.size();
    while (eng->seq.next_idx < total && eng->seq.events[eng->seq.next_idx].time_sec < target_sec) {
        dispatch_midi_event(eng->live_sess, eng->seq, eng->seq.events[eng->seq.next_idx], proxy, false);
        eng->seq.next_idx++;
    }
}

static void update_telemetry(GvEngine* eng, float peak_l, float peak_r, float rms_l, float rms_r) {
    GvEngineState snap{};
    snap.is_playing = eng->playing.load() ? 1 : 0;
    snap.current_time = eng->seq.play_time;
    snap.duration = eng->seq.duration_sec;
    snap.peak_l = peak_l;
    snap.peak_r = peak_r;
    snap.rms_l = rms_l;
    snap.rms_r = rms_r;
    int fs_voices = eng->live_sess.synth
                        ? eng->abi.fluid_synth_get_active_voice_count(eng->live_sess.synth)
                        : 0;
    snap.active_voices = fs_voices + ((eng->global_inst.is_loaded() || !eng->track_insts.empty())
                                          ? static_cast<int>(eng->seq.active_notes.size())
                                          : 0);
    snap.sustain_down = (eng->seq.any_sustain || eng->live_sustain) ? 1 : 0;
    std::memset(snap.active_keys, 0, sizeof(snap.active_keys));
    std::memset(snap.key_tracks, -1, sizeof(snap.key_tracks));

    for (const auto& n : eng->seq.active_notes) {
        uint8_t p = n.sounding_pitch;
        if (n.velocity > snap.active_keys[p]) {
            snap.active_keys[p] = n.velocity;
            snap.key_tracks[p] = static_cast<int8_t>(std::clamp<int32_t>(n.track, 0, 127));
        }
    }
    for (int p = 0; p < 128; ++p) {
        if (eng->live_keys[p] > snap.active_keys[p]) {
            snap.active_keys[p] = eng->live_keys[p];
            snap.key_tracks[p] = 0;
        }
    }

    std::lock_guard<std::mutex> slk(eng->state_mu);
    eng->telemetry = snap;
}

static void sum_instrument_plugins(PluginSlot& global_inst, std::vector<TrackPluginEntry>& track_insts,
                                   const PluginRoutingProxy& proxy,
                                   float* out_l, float* out_r, int frames,
                                   float* tmp_l, float* tmp_r) {
    if (global_inst.is_loaded()) {
        global_inst.process_instrument(tmp_l, tmp_r, frames);
        for (int i = 0; i < frames; ++i) {
            out_l[i] += tmp_l[i];
            out_r[i] += tmp_r[i];
        }
    }
    for (auto& tp : track_insts) {
        if (tp.slot && tp.slot->is_loaded()) {
            tp.slot->process_instrument(tmp_l, tmp_r, frames);
            float g = proxy.is_track_audible(tp.track) ? proxy.get_track_gain(tp.track) : 0.0f;
            if (g > 0.005f) {
                for (int i = 0; i < frames; ++i) {
                    out_l[i] += tmp_l[i] * g;
                    out_r[i] += tmp_r[i] * g;
                }
            }
        }
    }
}

static void audio_thread_main(GvEngine* eng) {
    GvAudioOut audio_out;
    audio_out.open(&eng->abi, static_cast<uint32_t>(GV_SAMPLE_RATE), GV_AUDIO_BLOCK_FRAMES);

    std::array<float, GV_AUDIO_BLOCK_FRAMES> buf_l{};
    std::array<float, GV_AUDIO_BLOCK_FRAMES> buf_r{};
    std::array<float, GV_SUBBLOCK_FRAMES> plug_l{};
    std::array<float, GV_SUBBLOCK_FRAMES> plug_r{};
    std::array<float, GV_AUDIO_BLOCK_FRAMES * 2> interleaved{};

    while (!eng->quit_flag.load()) {
        float peak_l = 0.0f, peak_r = 0.0f, rms_l = 0.0f, rms_r = 0.0f;

        {
            std::lock_guard<std::mutex> lk(eng->mu);

            if (eng->live_sess.synth) {
                auto proxy = make_proxy(eng);
                int processed = 0;
                while (processed < GV_AUDIO_BLOCK_FRAMES) {
                    int chunk = std::min(GV_SUBBLOCK_FRAMES, GV_AUDIO_BLOCK_FRAMES - processed);

                    if (eng->playing.load() && !eng->seq.events.empty()) {
                        double dt = (static_cast<double>(chunk) / static_cast<double>(GV_SAMPLE_RATE)) *
                                    eng->tempo_scale;
                        double next_time = eng->seq.play_time + dt;

                        if (eng->ab_enabled && eng->ab_end > eng->ab_start + 0.05 &&
                            next_time >= eng->ab_end) {
                            while (eng->seq.next_idx < eng->seq.events.size() &&
                                   eng->seq.events[eng->seq.next_idx].time_sec < eng->ab_end) {
                                dispatch_midi_event(eng->live_sess, eng->seq,
                                                    eng->seq.events[eng->seq.next_idx], proxy, true);
                                eng->seq.next_idx++;
                            }
                            seek_internal(eng, eng->ab_start);
                            next_time = eng->seq.play_time;
                        } else {
                            while (eng->seq.next_idx < eng->seq.events.size() &&
                                   eng->seq.events[eng->seq.next_idx].time_sec <= next_time) {
                                dispatch_midi_event(eng->live_sess, eng->seq,
                                                    eng->seq.events[eng->seq.next_idx], proxy, true);
                                eng->seq.next_idx++;
                            }
                            eng->seq.play_time = next_time;

                            if (eng->seq.play_time >= eng->seq.duration_sec &&
                                eng->seq.next_idx >= eng->seq.events.size()) {
                                if (eng->loop_enabled) {
                                    seek_internal(eng, 0.0);
                                } else {
                                    eng->seq.play_time = eng->seq.duration_sec;
                                    eng->playing.store(false);
                                    for (int ch = 0; ch < GV_MIDI_CHANNELS; ++ch) {
                                        eng->abi.fluid_synth_all_notes_off(eng->live_sess.synth, ch);
                                    }
                                    for (const auto& n : eng->seq.active_notes) {
                                        if (auto* sl = proxy.resolve_slot(n.track, n.channel)) {
                                            sl->push_note_off(n.channel, n.sounding_pitch);
                                        }
                                    }
                                    eng->seq.clear_active();
                                }
                            }
                        }
                    }

                    eng->abi.fluid_synth_write_float(
                        eng->live_sess.synth, chunk,
                        buf_l.data() + processed, 0, 1,
                        buf_r.data() + processed, 0, 1);

                    sum_instrument_plugins(eng->global_inst, eng->track_insts, proxy,
                                           buf_l.data() + processed, buf_r.data() + processed,
                                           chunk, plug_l.data(), plug_r.data());

                    processed += chunk;
                }

                bool sus = eng->seq.any_sustain || eng->live_sustain;
                eng->live_dsp.process_pre_fx(buf_l.data(), buf_r.data(), GV_AUDIO_BLOCK_FRAMES, sus);
                if (eng->master_fx.is_loaded()) {
                    eng->master_fx.process_fx(buf_l.data(), buf_r.data(), GV_AUDIO_BLOCK_FRAMES);
                } else {
                    eng->live_dsp.process_internal_reverb(buf_l.data(), buf_r.data(), GV_AUDIO_BLOCK_FRAMES);
                }
                eng->live_dsp.process_post_fx(buf_l.data(), buf_r.data(), GV_AUDIO_BLOCK_FRAMES,
                                              peak_l, peak_r, rms_l, rms_r);
            } else {
                buf_l.fill(0.0f);
                buf_r.fill(0.0f);
            }

            update_telemetry(eng, peak_l, peak_r, rms_l, rms_r);
        }

        if (audio_out.is_open()) {
            for (int i = 0; i < GV_AUDIO_BLOCK_FRAMES; ++i) {
                interleaved[i * 2] = buf_l[i];
                interleaved[i * 2 + 1] = buf_r[i];
            }
            if (!audio_out.write_interleaved(interleaved.data(), GV_AUDIO_BLOCK_FRAMES)) {
                audio_out.open(&eng->abi, static_cast<uint32_t>(GV_SAMPLE_RATE), GV_AUDIO_BLOCK_FRAMES);
            }
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }

    audio_out.close();
}

extern "C" {

GV_API void* gv_create() {
    auto* eng = new GvEngine();
    if (!eng->abi.init()) {
        delete eng;
        return nullptr;
    }
    if (!eng->live_sess.init(&eng->abi)) {
        delete eng;
        return nullptr;
    }
    eng->dsp_params.volume = 0.92f;
    eng->dsp_params.reverb_mix = 0.28f;
    eng->dsp_params.reverb_decay = 2.40f;
    eng->dsp_params.reverb_size = 1.05f;
    eng->dsp_params.reverb_damp = 0.42f;
    eng->dsp_params.reverb_predelay_ms = 22.0f;
    eng->dsp_params.sympathetic = 0.45f;
    eng->dsp_params.warmth_db = 1.5f;
    eng->dsp_params.brilliance_db = 0.5f;
    eng->dsp_params.air_db = 1.0f;
    eng->dsp_params.stereo_width = 1.15f;
    eng->dsp_params.velocity_curve = 0;
    eng->dsp_params.humanize = 0.15f;
    eng->live_dsp.set_params(eng->dsp_params);
    eng->track_gain.fill(1.0f);
    eng->track_program.fill(-1);
    eng->seq.reset_channels(eng->live_sess, eng->force_piano);

    eng->audio_thread = std::thread(audio_thread_main, eng);
    return eng;
}

GV_API void gv_destroy(void* ctx) {
    if (!ctx) return;
    auto* eng = static_cast<GvEngine*>(ctx);
    eng->quit_flag.store(true);
    if (eng->audio_thread.joinable()) {
        eng->audio_thread.join();
    }
    eng->master_fx.unload();
    eng->global_inst.unload();
    eng->track_insts.clear();
    eng->live_sess.destroy();
    delete eng;
}

GV_API int gv_load_soundfonts(void* ctx, const char* gm_sf_path, const char* piano_sf_path) {
    if (!ctx) return -1;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    eng->gm_sf_path = gm_sf_path ? gm_sf_path : "";
    eng->piano_sf_path = piano_sf_path ? piano_sf_path : "";
    bool ok = eng->live_sess.load_soundfonts(eng->gm_sf_path.c_str(), eng->piano_sf_path.c_str());
    for (int ch = 0; ch < GV_MIDI_CHANNELS; ++ch) {
        eng->live_sess.route_channel(ch, eng->seq.ch_prog[ch], eng->seq.ch_bank[ch],
                                     eng->seq.ch_has_prog[ch], eng->force_piano);
    }
    eng->live_sess.route_channel(GV_LIVE_CHANNEL, 0, 0, false, true);
    return ok ? 0 : -1;
}

GV_API int gv_set_piano_soundfont(void* ctx, const char* piano_sf_path) {
    if (!ctx || !piano_sf_path) return -1;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    eng->piano_sf_path = piano_sf_path;
    bool ok = eng->live_sess.set_piano_soundfont(eng->piano_sf_path.c_str(), eng->gm_sf_path.c_str());
    for (int ch = 0; ch < GV_MIDI_CHANNELS; ++ch) {
        eng->live_sess.route_channel(ch, eng->seq.ch_prog[ch], eng->seq.ch_bank[ch],
                                     eng->seq.ch_has_prog[ch], eng->force_piano);
    }
    eng->live_sess.route_channel(GV_LIVE_CHANNEL, 0, 0, false, true);
    return ok ? 0 : -1;
}

GV_API int gv_set_gm_soundfont(void* ctx, const char* gm_sf_path) {
    if (!ctx || !gm_sf_path) return -1;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    eng->gm_sf_path = gm_sf_path;
    bool ok = eng->live_sess.set_gm_soundfont(eng->gm_sf_path.c_str(), eng->piano_sf_path.c_str());
    for (int ch = 0; ch < GV_MIDI_CHANNELS; ++ch) {
        eng->live_sess.route_channel(ch, eng->seq.ch_prog[ch], eng->seq.ch_bank[ch],
                                     eng->seq.ch_has_prog[ch], eng->force_piano);
    }
    eng->live_sess.route_channel(GV_LIVE_CHANNEL, 0, 0, false, true);
    return ok ? 0 : -1;
}

GV_API void gv_set_force_piano(void* ctx, int enabled) {
    if (!ctx) return;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    eng->force_piano = (enabled != 0);
    for (int ch = 0; ch < GV_MIDI_CHANNELS; ++ch) {
        eng->live_sess.route_channel(ch, eng->seq.ch_prog[ch], eng->seq.ch_bank[ch],
                                     eng->seq.ch_has_prog[ch], eng->force_piano);
    }
    if (eng->force_piano && eng->live_sess.synth) {
        eng->abi.fluid_synth_all_sounds_off(eng->live_sess.synth, 9);
    }
}

GV_API int gv_inspect_plugin(const char* path, GvPluginInfo* out_arr, int max_count) {
    if (!path || !out_arr || max_count <= 0) return 0;
    std::string low = path;
    for (auto& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (low.size() >= 5 && low.compare(low.size() - 5, 5, ".clap") == 0) {
        return gv_inspect_clap_file(path, out_arr, max_count);
    }
    if ((low.size() >= 5 && low.compare(low.size() - 5, 5, ".vst3") == 0) ||
        (low.size() >= 3 && low.compare(low.size() - 3, 3, ".so") == 0)) {
        return gv_inspect_vst3_file(path, out_arr, max_count);
    }
    return 0;
}

GV_API int gv_set_master_fx(void* ctx, const char* path, int plugin_index) {
    if (!ctx) return -1;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    if (!path || path[0] == '\0') {
        eng->master_fx.unload();
        return 0;
    }
    bool ok = eng->master_fx.load(path, plugin_index, static_cast<double>(GV_SAMPLE_RATE), 512, false);
    return ok ? 0 : -1;
}

GV_API int gv_master_fx_param_count(void* ctx) {
    if (!ctx) return 0;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    return eng->master_fx.get_param_count();
}

GV_API int gv_master_fx_param_info(void* ctx, int idx, GvParamInfo* out) {
    if (!ctx || !out) return -1;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    return eng->master_fx.get_param_info(idx, *out) ? 0 : -1;
}

GV_API void gv_master_fx_set_param(void* ctx, uint32_t param_id, double val) {
    if (!ctx) return;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    eng->master_fx.set_param_value(param_id, val);
}

static PluginSlot* find_track_slot_locked(GvEngine* eng, int track) {
    if (track < 0) return &eng->global_inst;
    for (auto& tp : eng->track_insts) {
        if (tp.track == track) return tp.slot.get();
    }
    return nullptr;
}

GV_API int gv_set_track_plugin(void* ctx, int track, const char* path, int plugin_index) {
    if (!ctx) return -1;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);

    // Silence active notes cleanly before swapping instrument
    if (eng->live_sess.synth) {
        for (int ch = 0; ch < GV_MIDI_CHANNELS; ++ch) {
            eng->abi.fluid_synth_all_notes_off(eng->live_sess.synth, ch);
        }
    }

    if (track < 0) {
        if (!path || path[0] == '\0') {
            eng->global_inst.unload();
            return 0;
        }
        bool ok = eng->global_inst.load(path, plugin_index, static_cast<double>(GV_SAMPLE_RATE), 512, true);
        return ok ? 0 : -1;
    }

    for (auto it = eng->track_insts.begin(); it != eng->track_insts.end(); ++it) {
        if (it->track == track) {
            if (!path || path[0] == '\0') {
                eng->track_insts.erase(it);
                return 0;
            }
            bool ok = it->slot->load(path, plugin_index, static_cast<double>(GV_SAMPLE_RATE), 512, true);
            if (!ok) {
                eng->track_insts.erase(it);
                return -1;
            }
            return 0;
        }
    }

    if (!path || path[0] == '\0') return 0;
    auto slot = std::make_unique<PluginSlot>();
    if (!slot->load(path, plugin_index, static_cast<double>(GV_SAMPLE_RATE), 512, true)) {
        return -1;
    }
    eng->track_insts.push_back(TrackPluginEntry{track, std::move(slot)});
    return 0;
}

GV_API int gv_track_plugin_param_count(void* ctx, int track) {
    if (!ctx) return 0;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    PluginSlot* sl = find_track_slot_locked(eng, track);
    return sl ? sl->get_param_count() : 0;
}

GV_API int gv_track_plugin_param_info(void* ctx, int track, int idx, GvParamInfo* out) {
    if (!ctx || !out) return -1;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    PluginSlot* sl = find_track_slot_locked(eng, track);
    return (sl && sl->get_param_info(idx, *out)) ? 0 : -1;
}

GV_API void gv_track_plugin_set_param(void* ctx, int track, uint32_t param_id, double val) {
    if (!ctx) return;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    PluginSlot* sl = find_track_slot_locked(eng, track);
    if (sl) sl->set_param_value(param_id, val);
}

GV_API int gv_load_events(void* ctx, const GvMidiEvent* events, int count, double duration_sec) {
    if (!ctx) return -1;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    eng->playing.store(false);
    eng->seq.events.clear();
    if (events && count > 0) {
        eng->seq.events.assign(events, events + count);
    }
    eng->seq.duration_sec = std::max(0.0, duration_sec);
    eng->seq.play_time = 0.0;
    eng->seq.next_idx = 0;
    eng->seq.detect_multitrack_gm();
    eng->seq.reset_channels(eng->live_sess, eng->force_piano);
    reset_all_plugins(eng);
    eng->live_dsp.reset();
    update_telemetry(eng, 0.0f, 0.0f, 0.0f, 0.0f);
    return 0;
}

GV_API void gv_play(void* ctx) {
    if (!ctx) return;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    if (eng->seq.play_time >= eng->seq.duration_sec && eng->seq.duration_sec > 0.0) {
        seek_internal(eng, 0.0);
    }
    eng->playing.store(true);
    update_telemetry(eng, 0.0f, 0.0f, 0.0f, 0.0f);
}

GV_API void gv_pause(void* ctx) {
    if (!ctx) return;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    eng->playing.store(false);
    if (eng->live_sess.synth) {
        for (int ch = 0; ch < GV_MIDI_CHANNELS; ++ch) {
            eng->abi.fluid_synth_all_notes_off(eng->live_sess.synth, ch);
        }
    }
    auto proxy = make_proxy(eng);
    for (const auto& n : eng->seq.active_notes) {
        if (auto* sl = proxy.resolve_slot(n.track, n.channel)) {
            sl->push_note_off(n.channel, n.sounding_pitch);
        }
    }
    eng->seq.clear_active();
    update_telemetry(eng, 0.0f, 0.0f, 0.0f, 0.0f);
}

GV_API void gv_stop(void* ctx) {
    if (!ctx) return;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    eng->playing.store(false);
    seek_internal(eng, 0.0);
    update_telemetry(eng, 0.0f, 0.0f, 0.0f, 0.0f);
}

GV_API void gv_seek(void* ctx, double sec) {
    if (!ctx) return;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    seek_internal(eng, sec);
    update_telemetry(eng, 0.0f, 0.0f, 0.0f, 0.0f);
}

GV_API void gv_set_loop(void* ctx, int enabled) {
    if (!ctx) return;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    eng->loop_enabled = (enabled != 0);
}

GV_API void gv_set_ab_loop(void* ctx, int enabled, double a_sec, double b_sec) {
    if (!ctx) return;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    eng->ab_enabled = (enabled != 0);
    eng->ab_start = std::max(0.0, a_sec);
    eng->ab_end = std::max(eng->ab_start, b_sec);
}

GV_API void gv_set_tempo_scale(void* ctx, double scale) {
    if (!ctx) return;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    eng->tempo_scale = std::clamp(scale, 0.25, 2.0);
}

GV_API void gv_set_transpose(void* ctx, int semitones) {
    if (!ctx) return;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    eng->transpose = std::clamp(semitones, -12, 12);
}

GV_API void gv_set_track_mute(void* ctx, int track, int muted) {
    if (!ctx || track < 0 || track >= GV_MAX_TRACKS) return;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    eng->track_mute[track] = (muted != 0);
    refresh_live_mix_locked(eng);
}

GV_API void gv_set_track_solo(void* ctx, int track, int soloed) {
    if (!ctx || track < 0 || track >= GV_MAX_TRACKS) return;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    eng->track_solo[track] = (soloed != 0);
    bool any = false;
    for (bool s : eng->track_solo) {
        if (s) { any = true; break; }
    }
    eng->any_solo = any;
    refresh_live_mix_locked(eng);
}

GV_API void gv_set_track_gain(void* ctx, int track, float gain) {
    if (!ctx || track < 0 || track >= GV_MAX_TRACKS) return;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    eng->track_gain[track] = std::clamp(gain, 0.0f, 2.0f);
    refresh_live_mix_locked(eng);
}

GV_API void gv_set_track_program(void* ctx, int track, int program) {
    if (!ctx || track < 0 || track >= GV_MAX_TRACKS) return;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    int ov = (program >= 0 && program <= 127) ? program : -1;
    eng->track_program[track] = ov;

    // Immediately re-route any non-drum MIDI channel associated with this track
    if (ov >= 0) {
        std::array<bool, GV_MIDI_CHANNELS> routed{};
        uint8_t prog_u8 = static_cast<uint8_t>(ov & 0x7F);
        auto proxy = make_proxy(eng);
        for (const auto& ev : eng->seq.events) {
            if (ev.track != track) continue;
            uint8_t ch = ev.status & 0x0F;
            if (ch == 9 || ch >= GV_MIDI_CHANNELS || routed[ch]) continue;
            routed[ch] = true;
            eng->seq.ch_prog[ch] = prog_u8;
            eng->seq.ch_has_prog[ch] = true;
            eng->live_sess.route_channel(ch, prog_u8, eng->seq.ch_bank[ch], true, eng->force_piano);
            sync_channel_cc7(eng->live_sess, eng->seq, proxy, ch, track);
        }
    }
}

GV_API void gv_clear_track_states(void* ctx) {
    if (!ctx) return;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    eng->track_mute.fill(false);
    eng->track_solo.fill(false);
    eng->track_gain.fill(1.0f);
    eng->track_program.fill(-1);
    eng->any_solo = false;
    refresh_live_mix_locked(eng);
}

GV_API void gv_set_dsp_params(void* ctx, const GvDspParams* params) {
    if (!ctx || !params) return;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    eng->dsp_params = *params;
    eng->live_dsp.set_params(*params);
}

GV_API void gv_live_note_on(void* ctx, int pitch, int vel) {
    if (!ctx || pitch < 0 || pitch > 127) return;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    if (!eng->live_sess.synth) return;
    int v = std::clamp(vel, 1, 127);
    if (eng->global_inst.is_loaded()) {
        eng->global_inst.push_note_on(0, static_cast<uint8_t>(pitch), static_cast<uint8_t>(v));
    } else {
        eng->abi.fluid_synth_noteon(eng->live_sess.synth, GV_LIVE_CHANNEL, pitch, v);
    }
    eng->live_keys[pitch] = static_cast<uint8_t>(v);
    update_telemetry(eng, 0.0f, 0.0f, 0.0f, 0.0f);
}

GV_API void gv_live_note_off(void* ctx, int pitch) {
    if (!ctx || pitch < 0 || pitch > 127) return;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    if (!eng->live_sess.synth) return;
    if (eng->global_inst.is_loaded()) {
        eng->global_inst.push_note_off(0, static_cast<uint8_t>(pitch));
    } else {
        eng->abi.fluid_synth_noteoff(eng->live_sess.synth, GV_LIVE_CHANNEL, pitch);
    }
    eng->live_keys[pitch] = 0;
    update_telemetry(eng, 0.0f, 0.0f, 0.0f, 0.0f);
}

GV_API void gv_live_sustain(void* ctx, int down) {
    if (!ctx) return;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> lk(eng->mu);
    if (!eng->live_sess.synth) return;
    eng->live_sustain = (down != 0);
    uint8_t val = eng->live_sustain ? 127 : 0;
    if (eng->global_inst.is_loaded()) {
        eng->global_inst.push_midi(0xB0, 64, val);
    } else {
        eng->abi.fluid_synth_cc(eng->live_sess.synth, GV_LIVE_CHANNEL, 64, val);
    }
    update_telemetry(eng, 0.0f, 0.0f, 0.0f, 0.0f);
}

GV_API void gv_get_state(void* ctx, GvEngineState* out) {
    if (!ctx || !out) return;
    auto* eng = static_cast<GvEngine*>(ctx);
    std::lock_guard<std::mutex> slk(eng->state_mu);
    *out = eng->telemetry;
}

GV_API int gv_render_wav(void* ctx, const char* out_wav_path, int bits_per_sample,
                         GvProgressCb cb, void* user_data) {
    if (!ctx || !out_wav_path) return -1;
    auto* eng = static_cast<GvEngine*>(ctx);

    std::vector<GvMidiEvent> events;
    double duration_sec = 0.0;
    std::string gm_path, piano_path;
    GvDspParams params{};
    double tempo_scale = 1.0;
    int transpose = 0;
    bool force_piano = false;
    std::array<bool, GV_MAX_TRACKS> mute_snap{};
    std::array<bool, GV_MAX_TRACKS> solo_snap{};
    std::array<float, GV_MAX_TRACKS> gain_snap{};
    std::array<int, GV_MAX_TRACKS> prog_snap{};
    bool any_solo = false;

    struct SlotSpec {
        int32_t track;
        std::string path;
        int idx;
        std::vector<std::pair<uint32_t, double>> param_snap;
    };
    SlotSpec master_spec{-2, "", 0, {}};
    SlotSpec global_spec{-1, "", 0, {}};
    std::vector<SlotSpec> track_specs;

    {
        std::lock_guard<std::mutex> lk(eng->mu);
        events = eng->seq.events;
        duration_sec = eng->seq.duration_sec;
        gm_path = eng->gm_sf_path;
        piano_path = eng->piano_sf_path;
        params = eng->dsp_params;
        tempo_scale = eng->tempo_scale;
        transpose = eng->transpose;
        force_piano = eng->force_piano;
        mute_snap = eng->track_mute;
        solo_snap = eng->track_solo;
        gain_snap = eng->track_gain;
        prog_snap = eng->track_program;
        any_solo = eng->any_solo;

        if (eng->master_fx.is_loaded()) {
            master_spec = {-2, eng->master_fx.path(), eng->master_fx.plugin_index(), eng->master_fx.snapshot_params()};
        }
        if (eng->global_inst.is_loaded()) {
            global_spec = {-1, eng->global_inst.path(), eng->global_inst.plugin_index(), eng->global_inst.snapshot_params()};
        }
        for (const auto& tp : eng->track_insts) {
            if (tp.slot && tp.slot->is_loaded()) {
                track_specs.push_back({tp.track, tp.slot->path(), tp.slot->plugin_index(), tp.slot->snapshot_params()});
            }
        }
    }

    if (events.empty() || duration_sec <= 0.0) return -2;

    SynthSession off_sess;
    if (!off_sess.init(&eng->abi)) return -3;
    if (!off_sess.load_soundfonts(gm_path.c_str(), piano_path.c_str())) {
        off_sess.destroy();
        return -4;
    }

    PluginSlot off_master_fx;
    if (!master_spec.path.empty() &&
        off_master_fx.load(master_spec.path, master_spec.idx, static_cast<double>(GV_SAMPLE_RATE), 256, false)) {
        off_master_fx.apply_param_snapshot(master_spec.param_snap);
    }

    PluginSlot off_global_inst;
    if (!global_spec.path.empty() &&
        off_global_inst.load(global_spec.path, global_spec.idx, static_cast<double>(GV_SAMPLE_RATE), 256, true)) {
        off_global_inst.apply_param_snapshot(global_spec.param_snap);
    }

    std::vector<TrackPluginEntry> off_track_insts;
    for (const auto& ts : track_specs) {
        auto sl = std::make_unique<PluginSlot>();
        if (sl->load(ts.path, ts.idx, static_cast<double>(GV_SAMPLE_RATE), 256, true)) {
            sl->apply_param_snapshot(ts.param_snap);
            off_track_insts.push_back(TrackPluginEntry{ts.track, std::move(sl)});
        }
    }

    StudioDspChain off_dsp;
    off_dsp.set_params(params);
    off_dsp.reset();

    SequencerState off_seq;
    off_seq.events = std::move(events);
    off_seq.duration_sec = duration_sec;
    off_seq.detect_multitrack_gm();
    off_seq.reset_channels(off_sess, force_piano);

    PluginRoutingProxy proxy;
    proxy.force_piano = force_piano;
    proxy.transpose = transpose;
    proxy.dsp_params = params;
    proxy.track_mute = mute_snap;
    proxy.track_solo = solo_snap;
    proxy.track_gain = gain_snap;
    proxy.track_program = prog_snap;
    proxy.any_solo = any_solo;
    proxy.global_inst = &off_global_inst;
    proxy.track_insts = &off_track_insts;

    std::ofstream out(out_wav_path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        off_sess.destroy();
        return -5;
    }

    int bps = (bits_per_sample == 16 || bits_per_sample == 24 || bits_per_sample == 32)
                  ? bits_per_sample
                  : 24;
    uint16_t audio_format = (bps == 32) ? 3 : 1;
    uint16_t num_channels = 2;
    uint32_t sample_rate = static_cast<uint32_t>(GV_SAMPLE_RATE);
    uint16_t block_align = static_cast<uint16_t>(num_channels * (bps / 8));
    uint32_t byte_rate = sample_rate * block_align;

    auto write_u16 = [&](uint16_t v) { out.write(reinterpret_cast<const char*>(&v), 2); };
    auto write_u32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };

    out.write("RIFF", 4);
    write_u32(0);
    out.write("WAVE", 4);
    out.write("fmt ", 4);
    write_u32(16);
    write_u16(audio_format);
    write_u16(num_channels);
    write_u32(sample_rate);
    write_u32(byte_rate);
    write_u16(block_align);
    write_u16(static_cast<uint16_t>(bps));
    out.write("data", 4);
    write_u32(0);

    uint64_t total_frames_written = 0;
    std::array<float, GV_SUBBLOCK_FRAMES> buf_l{};
    std::array<float, GV_SUBBLOCK_FRAMES> buf_r{};
    std::array<float, GV_SUBBLOCK_FRAMES> plug_l{};
    std::array<float, GV_SUBBLOCK_FRAMES> plug_r{};
    std::vector<uint8_t> pcm_bytes(GV_SUBBLOCK_FRAMES * block_align);

    double max_tail_sec = std::clamp(static_cast<double>(params.reverb_decay) * 1.4 + 2.0, 2.5, 6.5);
    double quiet_accum_sec = 0.0;
    double step_dt = (static_cast<double>(GV_SUBBLOCK_FRAMES) / static_cast<double>(GV_SAMPLE_RATE)) * tempo_scale;
    int cb_counter = 0;

    while (true) {
        bool events_done = (off_seq.next_idx >= off_seq.events.size()) &&
                           (off_seq.play_time >= off_seq.duration_sec);

        if (!events_done) {
            double next_t = off_seq.play_time + step_dt;
            while (off_seq.next_idx < off_seq.events.size() &&
                   off_seq.events[off_seq.next_idx].time_sec <= next_t) {
                dispatch_midi_event(off_sess, off_seq, off_seq.events[off_seq.next_idx], proxy, true);
                off_seq.next_idx++;
            }
            off_seq.play_time = next_t;
        } else {
            if (!off_seq.active_notes.empty()) {
                for (int ch = 0; ch < GV_MIDI_CHANNELS; ++ch) {
                    eng->abi.fluid_synth_all_notes_off(off_sess.synth, ch);
                    eng->abi.fluid_synth_cc(off_sess.synth, ch, 64, 0);
                }
                for (const auto& n : off_seq.active_notes) {
                    if (auto* sl = proxy.resolve_slot(n.track, n.channel)) {
                        sl->push_note_off(n.channel, n.sounding_pitch);
                    }
                }
                off_seq.clear_active();
            }
            off_seq.play_time += step_dt;
        }

        eng->abi.fluid_synth_write_float(
            off_sess.synth, GV_SUBBLOCK_FRAMES,
            buf_l.data(), 0, 1,
            buf_r.data(), 0, 1);

        sum_instrument_plugins(off_global_inst, off_track_insts, proxy,
                               buf_l.data(), buf_r.data(),
                               GV_SUBBLOCK_FRAMES, plug_l.data(), plug_r.data());

        float pk_l = 0.0f, pk_r = 0.0f, r_l = 0.0f, r_r = 0.0f;
        off_dsp.process_pre_fx(buf_l.data(), buf_r.data(), GV_SUBBLOCK_FRAMES, off_seq.any_sustain);
        if (off_master_fx.is_loaded()) {
            off_master_fx.process_fx(buf_l.data(), buf_r.data(), GV_SUBBLOCK_FRAMES);
        } else {
            off_dsp.process_internal_reverb(buf_l.data(), buf_r.data(), GV_SUBBLOCK_FRAMES);
        }
        off_dsp.process_post_fx(buf_l.data(), buf_r.data(), GV_SUBBLOCK_FRAMES, pk_l, pk_r, r_l, r_r);

        for (int i = 0; i < GV_SUBBLOCK_FRAMES; ++i) {
            float samples[2] = {
                std::clamp(buf_l[i], -1.0f, 1.0f),
                std::clamp(buf_r[i], -1.0f, 1.0f)
            };
            for (int c = 0; c < 2; ++c) {
                size_t offset = static_cast<size_t>(i * 2 + c) * (bps / 8);
                if (bps == 24) {
                    int32_t q = static_cast<int32_t>(std::lround(samples[c] * 8388607.0f));
                    q = std::clamp(q, -8388608, 8388607);
                    pcm_bytes[offset] = static_cast<uint8_t>(q & 0xFF);
                    pcm_bytes[offset + 1] = static_cast<uint8_t>((q >> 8) & 0xFF);
                    pcm_bytes[offset + 2] = static_cast<uint8_t>((q >> 16) & 0xFF);
                } else if (bps == 16) {
                    int32_t q = static_cast<int32_t>(std::lround(samples[c] * 32767.0f));
                    q = std::clamp(q, -32768, 32767);
                    pcm_bytes[offset] = static_cast<uint8_t>(q & 0xFF);
                    pcm_bytes[offset + 1] = static_cast<uint8_t>((q >> 8) & 0xFF);
                } else {
                    std::memcpy(&pcm_bytes[offset], &samples[c], sizeof(float));
                }
            }
        }
        out.write(reinterpret_cast<const char*>(pcm_bytes.data()), pcm_bytes.size());
        total_frames_written += GV_SUBBLOCK_FRAMES;

        if (cb && (++cb_counter % 150 == 0)) {
            double prog = std::clamp(off_seq.play_time / (off_seq.duration_sec + 1.5), 0.0, 0.99);
            cb(prog, user_data);
        }

        if (events_done) {
            double tail_elapsed = off_seq.play_time - off_seq.duration_sec;
            float max_pk = std::max(pk_l, pk_r);
            if (max_pk < 1.0e-4f) {
                quiet_accum_sec += (static_cast<double>(GV_SUBBLOCK_FRAMES) / GV_SAMPLE_RATE);
            } else {
                quiet_accum_sec = 0.0;
            }
            if (quiet_accum_sec >= 0.5 || tail_elapsed >= max_tail_sec) {
                break;
            }
        }
    }

    uint32_t data_bytes = static_cast<uint32_t>(
        std::min<uint64_t>(total_frames_written * block_align, 0xFFFFFF00ull));
    uint32_t riff_size = data_bytes + 36;
    out.seekp(4, std::ios::beg);
    write_u32(riff_size);
    out.seekp(40, std::ios::beg);
    write_u32(data_bytes);
    out.close();

    off_sess.destroy();
    if (cb) cb(1.0, user_data);
    return 0;
}

} // extern "C"
