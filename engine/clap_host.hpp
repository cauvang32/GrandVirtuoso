#pragma once

#include <clap/clap.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct GvPluginInfo {
    char path[512];
    int32_t plugin_index;
    char id[128];
    char name[128];
    char vendor[128];
    int32_t format;        // 1 = CLAP, 2 = VST3
    int32_t is_instrument; // 1 or 0
    int32_t is_fx;         // 1 or 0
};

struct GvParamInfo {
    uint32_t id;
    char name[128];
    double min_val;
    double max_val;
    double default_val;
    double current_val;
};

struct ClapSharedModule {
    void* handle = nullptr;
    const clap_plugin_entry_t* entry = nullptr;
    int refcount = 0;
};

inline std::mutex& gv_clap_mod_mutex() {
    static std::mutex m;
    return m;
}

inline std::unordered_map<std::string, ClapSharedModule>& gv_clap_modules() {
    static std::unordered_map<std::string, ClapSharedModule> mods;
    return mods;
}

inline const clap_plugin_entry_t* gv_clap_acquire(const std::string& path) {
    std::lock_guard<std::mutex> lk(gv_clap_mod_mutex());
    auto& mods = gv_clap_modules();
    auto it = mods.find(path);
    if (it != mods.end()) {
        it->second.refcount++;
        return it->second.entry;
    }
    void* h = dlopen(path.c_str(), RTLD_LOCAL | RTLD_LAZY);
    if (!h) return nullptr;
    auto* entry = reinterpret_cast<const clap_plugin_entry_t*>(dlsym(h, "clap_entry"));
    if (!entry || !entry->init || !entry->get_factory) {
        dlclose(h);
        return nullptr;
    }
    if (!entry->init(path.c_str())) {
        dlclose(h);
        return nullptr;
    }
    mods[path] = ClapSharedModule{h, entry, 1};
    return entry;
}

inline void gv_clap_release(const std::string& path) {
    std::lock_guard<std::mutex> lk(gv_clap_mod_mutex());
    auto& mods = gv_clap_modules();
    auto it = mods.find(path);
    if (it == mods.end()) return;
    it->second.refcount--;
    if (it->second.refcount <= 0) {
        if (it->second.entry && it->second.entry->deinit) {
            it->second.entry->deinit();
        }
        if (it->second.handle) {
            dlclose(it->second.handle);
        }
        mods.erase(it);
    }
}

inline bool gv_clap_has_feature(const char* const* features, const char* needle) {
    if (!features || !needle) return false;
    for (int i = 0; features[i] != nullptr; ++i) {
        if (std::strcmp(features[i], needle) == 0) return true;
    }
    return false;
}

inline int gv_inspect_clap_file(const char* path, GvPluginInfo* out_arr, int max_count) {
    if (!path || !out_arr || max_count <= 0) return 0;
    const clap_plugin_entry_t* entry = gv_clap_acquire(path);
    if (!entry) return 0;

    int written = 0;
    const auto* factory = reinterpret_cast<const clap_plugin_factory_t*>(
        entry->get_factory(CLAP_PLUGIN_FACTORY_ID));
    if (factory && factory->get_plugin_count && factory->get_plugin_descriptor) {
        uint32_t cnt = factory->get_plugin_count(factory);
        for (uint32_t i = 0; i < cnt && written < max_count; ++i) {
            const clap_plugin_descriptor_t* desc = factory->get_plugin_descriptor(factory, i);
            if (!desc) continue;
            GvPluginInfo info{};
            std::snprintf(info.path, sizeof(info.path), "%s", path);
            info.plugin_index = static_cast<int32_t>(i);
            std::snprintf(info.id, sizeof(info.id), "%s", desc->id ? desc->id : "");
            std::snprintf(info.name, sizeof(info.name), "%s", desc->name ? desc->name : "CLAP Plugin");
            std::snprintf(info.vendor, sizeof(info.vendor), "%s", desc->vendor ? desc->vendor : "");
            info.format = 1;
            bool is_inst = gv_clap_has_feature(desc->features, CLAP_PLUGIN_FEATURE_INSTRUMENT) ||
                           gv_clap_has_feature(desc->features, CLAP_PLUGIN_FEATURE_SYNTHESIZER) ||
                           gv_clap_has_feature(desc->features, CLAP_PLUGIN_FEATURE_SAMPLER);
            bool is_fx = gv_clap_has_feature(desc->features, CLAP_PLUGIN_FEATURE_AUDIO_EFFECT) ||
                         gv_clap_has_feature(desc->features, CLAP_PLUGIN_FEATURE_REVERB) ||
                         gv_clap_has_feature(desc->features, CLAP_PLUGIN_FEATURE_COMPRESSOR) ||
                         gv_clap_has_feature(desc->features, CLAP_PLUGIN_FEATURE_EQUALIZER) ||
                         gv_clap_has_feature(desc->features, CLAP_PLUGIN_FEATURE_FILTER) ||
                         gv_clap_has_feature(desc->features, CLAP_PLUGIN_FEATURE_DELAY) ||
                         gv_clap_has_feature(desc->features, CLAP_PLUGIN_FEATURE_MASTERING);
            if (!is_inst && !is_fx) is_fx = true;
            info.is_instrument = is_inst ? 1 : 0;
            info.is_fx = is_fx ? 1 : 0;
            out_arr[written++] = info;
        }
    }

    gv_clap_release(path);
    return written;
}

class ClapPluginInstance {
public:
    ClapPluginInstance() {
        host_.clap_version = CLAP_VERSION_INIT;
        host_.host_data = this;
        host_.name = "GrandVirtuoso Studio";
        host_.vendor = "GrandVirtuoso";
        host_.url = "https://grandvirtuoso.local";
        host_.version = "2.0.0";
        host_.get_extension = &ClapPluginInstance::host_get_extension;
        host_.request_restart = &ClapPluginInstance::host_noop;
        host_.request_process = &ClapPluginInstance::host_noop;
        host_.request_callback = &ClapPluginInstance::host_noop;

        in_events_.ctx = this;
        in_events_.size = &ClapPluginInstance::ev_size;
        in_events_.get = &ClapPluginInstance::ev_get;

        out_events_.ctx = this;
        out_events_.try_push = &ClapPluginInstance::out_ev_push;
    }

    ~ClapPluginInstance() { unload(); }

    ClapPluginInstance(const ClapPluginInstance&) = delete;
    ClapPluginInstance& operator=(const ClapPluginInstance&) = delete;

    bool load(const std::string& path, int plugin_index, double sample_rate, int max_frames) {
        unload();
        const clap_plugin_entry_t* entry = gv_clap_acquire(path);
        if (!entry) return false;
        path_ = path;
        plugin_index_ = plugin_index;

        const auto* factory = reinterpret_cast<const clap_plugin_factory_t*>(
            entry->get_factory(CLAP_PLUGIN_FACTORY_ID));
        if (!factory || !factory->get_plugin_count || !factory->get_plugin_descriptor || !factory->create_plugin) {
            unload();
            return false;
        }

        uint32_t cnt = factory->get_plugin_count(factory);
        if (plugin_index < 0 || static_cast<uint32_t>(plugin_index) >= cnt) {
            unload();
            return false;
        }
        const clap_plugin_descriptor_t* desc = factory->get_plugin_descriptor(factory, static_cast<uint32_t>(plugin_index));
        if (!desc || !desc->id) {
            unload();
            return false;
        }

        plugin_ = factory->create_plugin(factory, &host_, desc->id);
        if (!plugin_) {
            unload();
            return false;
        }
        if (!plugin_->init(plugin_)) {
            plugin_->destroy(plugin_);
            plugin_ = nullptr;
            unload();
            return false;
        }
        if (!plugin_->activate(plugin_, sample_rate, 1, static_cast<uint32_t>(max_frames))) {
            plugin_->destroy(plugin_);
            plugin_ = nullptr;
            unload();
            return false;
        }
        activated_ = true;

        if (plugin_->start_processing) {
            plugin_->start_processing(plugin_);
            processing_ = true;
        }

        params_ext_ = reinterpret_cast<const clap_plugin_params_t*>(
            plugin_->get_extension(plugin_, CLAP_EXT_PARAMS));
        refresh_params();

        silent_in_l_.assign(static_cast<size_t>(max_frames), 0.0f);
        silent_in_r_.assign(static_cast<size_t>(max_frames), 0.0f);
        sample_rate_ = sample_rate;
        max_frames_ = max_frames;
        steady_samples_ = 0;
        return true;
    }

    void unload() {
        if (plugin_) {
            if (processing_ && plugin_->stop_processing) {
                plugin_->stop_processing(plugin_);
            }
            processing_ = false;
            if (activated_ && plugin_->deactivate) {
                plugin_->deactivate(plugin_);
            }
            activated_ = false;
            if (plugin_->destroy) {
                plugin_->destroy(plugin_);
            }
            plugin_ = nullptr;
        }
        params_ext_ = nullptr;
        params_.clear();
        events_.clear();
        if (!path_.empty()) {
            gv_clap_release(path_);
            path_.clear();
        }
    }

    bool is_loaded() const { return plugin_ != nullptr; }
    const std::string& path() const { return path_; }
    int plugin_index() const { return plugin_index_; }

    void reset() {
        events_.clear();
        if (plugin_ && plugin_->reset) {
            plugin_->reset(plugin_);
        }
    }

    void push_note_on(uint8_t ch, uint8_t key, uint8_t vel) {
        EvSlot s{};
        s.note.header.size = sizeof(clap_event_note_t);
        s.note.header.time = 0;
        s.note.header.space_id = CLAP_CORE_EVENT_SPACE_ID;
        s.note.header.type = CLAP_EVENT_NOTE_ON;
        s.note.header.flags = 0;
        s.note.note_id = -1;
        s.note.port_index = 0;
        s.note.channel = static_cast<int16_t>(ch & 0x0F);
        s.note.key = static_cast<int16_t>(key & 0x7F);
        s.note.velocity = static_cast<double>(vel & 0x7F) / 127.0;
        events_.push_back(s);
    }

    void push_note_off(uint8_t ch, uint8_t key) {
        EvSlot s{};
        s.note.header.size = sizeof(clap_event_note_t);
        s.note.header.time = 0;
        s.note.header.space_id = CLAP_CORE_EVENT_SPACE_ID;
        s.note.header.type = CLAP_EVENT_NOTE_OFF;
        s.note.header.flags = 0;
        s.note.note_id = -1;
        s.note.port_index = 0;
        s.note.channel = static_cast<int16_t>(ch & 0x0F);
        s.note.key = static_cast<int16_t>(key & 0x7F);
        s.note.velocity = 0.0;
        events_.push_back(s);
    }

    void push_midi(uint8_t status, uint8_t d1, uint8_t d2) {
        EvSlot s{};
        s.midi.header.size = sizeof(clap_event_midi_t);
        s.midi.header.time = 0;
        s.midi.header.space_id = CLAP_CORE_EVENT_SPACE_ID;
        s.midi.header.type = CLAP_EVENT_MIDI;
        s.midi.header.flags = 0;
        s.midi.port_index = 0;
        s.midi.data[0] = status;
        s.midi.data[1] = d1;
        s.midi.data[2] = d2;
        events_.push_back(s);
    }

    void set_param_value(uint32_t param_id, double value) {
        for (auto& p : params_) {
            if (p.id == param_id) {
                value = std::clamp(value, p.min_val, p.max_val);
                p.current_val = value;
                break;
            }
        }
        EvSlot s{};
        s.param.header.size = sizeof(clap_event_param_value_t);
        s.param.header.time = 0;
        s.param.header.space_id = CLAP_CORE_EVENT_SPACE_ID;
        s.param.header.type = CLAP_EVENT_PARAM_VALUE;
        s.param.header.flags = 0;
        s.param.param_id = param_id;
        s.param.cookie = nullptr;
        for (const auto& p : params_) {
            if (p.id == param_id) {
                s.param.cookie = p.cookie;
                break;
            }
        }
        s.param.note_id = -1;
        s.param.port_index = -1;
        s.param.channel = -1;
        s.param.key = -1;
        s.param.value = value;
        events_.push_back(s);
    }

    int get_param_count() const { return static_cast<int>(params_.size()); }

    bool get_param_info(int idx, GvParamInfo& out) const {
        if (idx < 0 || idx >= static_cast<int>(params_.size())) return false;
        const auto& p = params_[idx];
        out.id = p.id;
        std::snprintf(out.name, sizeof(out.name), "%s", p.name.c_str());
        out.min_val = p.min_val;
        out.max_val = p.max_val;
        out.default_val = p.default_val;
        out.current_val = p.current_val;
        return true;
    }

    std::vector<std::pair<uint32_t, double>> snapshot_params() const {
        std::vector<std::pair<uint32_t, double>> res;
        for (const auto& p : params_) {
            if (std::fabs(p.current_val - p.default_val) > 1e-6) {
                res.emplace_back(p.id, p.current_val);
            }
        }
        return res;
    }

    void process_instrument(float* out_l, float* out_r, int frames) {
        if (!plugin_ || frames <= 0) return;
        std::fill(out_l, out_l + frames, 0.0f);
        std::fill(out_r, out_r + frames, 0.0f);

        float* out_ptrs[2] = {out_l, out_r};
        clap_audio_buffer_t out_buf{};
        out_buf.data32 = out_ptrs;
        out_buf.channel_count = 2;

        clap_process_t proc{};
        proc.steady_time = steady_samples_;
        proc.frames_count = static_cast<uint32_t>(frames);
        proc.audio_inputs = nullptr;
        proc.audio_inputs_count = 0;
        proc.audio_outputs = &out_buf;
        proc.audio_outputs_count = 1;
        proc.in_events = &in_events_;
        proc.out_events = &out_events_;

        plugin_->process(plugin_, &proc);
        events_.clear();
        steady_samples_ += frames;
    }

    void process_fx(float* io_l, float* io_r, int frames) {
        if (!plugin_ || frames <= 0) return;
        float* in_ptrs[2] = {io_l, io_r};
        float* out_ptrs[2] = {io_l, io_r};

        clap_audio_buffer_t in_buf{};
        in_buf.data32 = in_ptrs;
        in_buf.channel_count = 2;

        clap_audio_buffer_t out_buf{};
        out_buf.data32 = out_ptrs;
        out_buf.channel_count = 2;

        clap_process_t proc{};
        proc.steady_time = steady_samples_;
        proc.frames_count = static_cast<uint32_t>(frames);
        proc.audio_inputs = &in_buf;
        proc.audio_inputs_count = 1;
        proc.audio_outputs = &out_buf;
        proc.audio_outputs_count = 1;
        proc.in_events = &in_events_;
        proc.out_events = &out_events_;

        plugin_->process(plugin_, &proc);
        events_.clear();
        steady_samples_ += frames;
    }

private:
    union EvSlot {
        clap_event_header_t header;
        clap_event_note_t note;
        clap_event_midi_t midi;
        clap_event_param_value_t param;
    };

    struct ParamCache {
        uint32_t id = 0;
        void* cookie = nullptr;
        std::string name;
        double min_val = 0.0;
        double max_val = 1.0;
        double default_val = 0.0;
        double current_val = 0.0;
    };

    void refresh_params() {
        params_.clear();
        if (!params_ext_ || !params_ext_->count || !params_ext_->get_info) return;
        uint32_t cnt = params_ext_->count(plugin_);
        for (uint32_t i = 0; i < cnt; ++i) {
            clap_param_info_t info{};
            if (!params_ext_->get_info(plugin_, i, &info)) continue;
            if (info.flags & CLAP_PARAM_IS_HIDDEN) continue;
            ParamCache pc{};
            pc.id = info.id;
            pc.cookie = info.cookie;
            pc.name = info.name;
            pc.min_val = info.min_value;
            pc.max_val = info.max_value;
            pc.default_val = info.default_value;
            double cur = info.default_value;
            if (params_ext_->get_value) {
                params_ext_->get_value(plugin_, info.id, &cur);
            }
            pc.current_val = cur;
            params_.push_back(std::move(pc));
        }
    }

    static const void* CLAP_ABI host_get_extension(const clap_host_t*, const char*) { return nullptr; }
    static void CLAP_ABI host_noop(const clap_host_t*) {}

    static uint32_t CLAP_ABI ev_size(const clap_input_events_t* list) {
        auto* self = static_cast<const ClapPluginInstance*>(list->ctx);
        return static_cast<uint32_t>(self->events_.size());
    }

    static const clap_event_header_t* CLAP_ABI ev_get(const clap_input_events_t* list, uint32_t index) {
        auto* self = static_cast<const ClapPluginInstance*>(list->ctx);
        if (index >= self->events_.size()) return nullptr;
        return &self->events_[index].header;
    }

    static bool CLAP_ABI out_ev_push(const clap_output_events_t*, const clap_event_header_t*) {
        return true;
    }

    std::string path_;
    int plugin_index_ = 0;
    clap_host_t host_{};
    const clap_plugin_t* plugin_ = nullptr;
    const clap_plugin_params_t* params_ext_ = nullptr;
    bool activated_ = false;
    bool processing_ = false;
    double sample_rate_ = 48000.0;
    int max_frames_ = 512;
    int64_t steady_samples_ = 0;

    clap_input_events_t in_events_{};
    clap_output_events_t out_events_{};
    std::vector<EvSlot> events_;
    std::vector<ParamCache> params_;
    std::vector<float> silent_in_l_;
    std::vector<float> silent_in_r_;
};
