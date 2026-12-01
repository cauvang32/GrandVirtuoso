#pragma once

#include "clap_host.hpp"

#include "pluginterfaces/base/funknown.h"
#include "pluginterfaces/base/ipluginbase.h"
#include "pluginterfaces/vst/ivstaudioprocessor.h"
#include "pluginterfaces/vst/ivstcomponent.h"
#include "pluginterfaces/vst/ivsteditcontroller.h"
#include "pluginterfaces/vst/ivstevents.h"
#include "pluginterfaces/vst/ivsthostapplication.h"
#include "pluginterfaces/vst/ivstmessage.h"
#include "pluginterfaces/vst/ivstmidicontrollers.h"
#include "pluginterfaces/vst/ivstparameterchanges.h"
#include "pluginterfaces/vst/ivstprocesscontext.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace Steinberg {
namespace Vst {
DEF_CLASS_IID(IComponent)
DEF_CLASS_IID(IAudioProcessor)
DEF_CLASS_IID(IEditController)
DEF_CLASS_IID(IComponentHandler)
DEF_CLASS_IID(IHostApplication)
DEF_CLASS_IID(IEventList)
DEF_CLASS_IID(IParameterChanges)
DEF_CLASS_IID(IParamValueQueue)
DEF_CLASS_IID(IConnectionPoint)
DEF_CLASS_IID(IMidiMapping)
} // namespace Vst
} // namespace Steinberg

inline std::string gv_vst3_resolve_so(const std::string& bundle_or_so) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path p(bundle_or_so);
#ifdef _WIN32
    if (fs::is_regular_file(p, ec)) {
        return bundle_or_so;
    }
    fs::path win_dir = p / "Contents" / "x86_64-win";
    if (fs::is_directory(win_dir, ec)) {
        for (const auto& entry : fs::directory_iterator(win_dir, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            std::string ext = entry.path().extension().string();
            for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (ext == ".vst3") return entry.path().string();
        }
        for (const auto& entry : fs::directory_iterator(win_dir, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            std::string ext = entry.path().extension().string();
            for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (ext == ".dll") return entry.path().string();
        }
    }
    return "";
#else
    if (bundle_or_so.size() >= 3 &&
        bundle_or_so.compare(bundle_or_so.size() - 3, 3, ".so") == 0) {
        return bundle_or_so;
    }
    fs::path lin_dir = p / "Contents" / "x86_64-linux";
    if (fs::is_directory(lin_dir, ec)) {
        for (const auto& entry : fs::directory_iterator(lin_dir, ec)) {
            if (entry.is_regular_file(ec) && entry.path().extension() == ".so") {
                return entry.path().string();
            }
        }
    }
    return "";
#endif
}

inline std::string gv_tchar_to_utf8(const Steinberg::Vst::TChar* str, int max_chars = 128) {
    std::string out;
    if (!str) return out;
    for (int i = 0; i < max_chars && str[i] != 0; ++i) {
        uint16_t ch = static_cast<uint16_t>(str[i]);
        if (ch < 0x80) {
            out.push_back(static_cast<char>(ch));
        } else if (ch < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (ch >> 6)));
            out.push_back(static_cast<char>(0x80 | (ch & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xE0 | (ch >> 12)));
            out.push_back(static_cast<char>(0x80 | ((ch >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (ch & 0x3F)));
        }
    }
    return out;
}

struct Vst3SharedModule {
    void* handle = nullptr;
    bool (*module_exit)() = nullptr;
    Steinberg::IPluginFactory* factory = nullptr;
    int refcount = 0;
};

inline std::mutex& gv_vst3_mod_mutex() {
    static std::mutex m;
    return m;
}

inline std::unordered_map<std::string, Vst3SharedModule>& gv_vst3_modules() {
    static std::unordered_map<std::string, Vst3SharedModule> mods;
    return mods;
}

inline Steinberg::IPluginFactory* gv_vst3_acquire(const std::string& so_path) {
    if (so_path.empty()) return nullptr;
    std::lock_guard<std::mutex> lk(gv_vst3_mod_mutex());
    auto& mods = gv_vst3_modules();
    auto it = mods.find(so_path);
    if (it != mods.end()) {
        it->second.refcount++;
        return it->second.factory;
    }

    void* h = gv_dlopen(so_path.c_str());
    if (!h) return nullptr;

#ifdef _WIN32
    auto init_dll = reinterpret_cast<bool (*)()>(gv_dlsym(h, "InitDll"));
    auto exit_dll = reinterpret_cast<bool (*)()>(gv_dlsym(h, "ExitDll"));
#endif
    auto mod_entry = reinterpret_cast<bool (*)(void*)>(gv_dlsym(h, "ModuleEntry"));
    auto mod_exit = reinterpret_cast<bool (*)()>(gv_dlsym(h, "ModuleExit"));
    auto get_factory = reinterpret_cast<Steinberg::IPluginFactory* (*)()>(
        gv_dlsym(h, "GetPluginFactory"));

    if (!get_factory) {
        gv_dlclose(h);
        return nullptr;
    }
    if (mod_entry) {
        if (!mod_entry(h)) {
            gv_dlclose(h);
            return nullptr;
        }
    }
#ifdef _WIN32
    else if (init_dll) {
        if (!init_dll()) {
            gv_dlclose(h);
            return nullptr;
        }
        if (!mod_exit) mod_exit = exit_dll;
    }
#endif

    Steinberg::IPluginFactory* factory = get_factory();
    if (!factory) {
        if (mod_exit) mod_exit();
        gv_dlclose(h);
        return nullptr;
    }

    mods[so_path] = Vst3SharedModule{h, mod_exit, factory, 1};
    return factory;
}

inline void gv_vst3_release(const std::string& so_path) {
    if (so_path.empty()) return;
    std::lock_guard<std::mutex> lk(gv_vst3_mod_mutex());
    auto& mods = gv_vst3_modules();
    auto it = mods.find(so_path);
    if (it == mods.end()) return;
    it->second.refcount--;
    if (it->second.refcount <= 0) {
        if (it->second.factory) {
            it->second.factory->release();
        }
        if (it->second.module_exit) {
            it->second.module_exit();
        }
        if (it->second.handle) {
            gv_dlclose(it->second.handle);
        }
        mods.erase(it);
    }
}

inline int gv_inspect_vst3_file(const char* path, GvPluginInfo* out_arr, int max_count) {
    if (!path || !out_arr || max_count <= 0) return 0;
    std::string so_path = gv_vst3_resolve_so(path);
    if (so_path.empty()) return 0;
    Steinberg::IPluginFactory* factory = gv_vst3_acquire(so_path);
    if (!factory) return 0;

    Steinberg::IPluginFactory2* factory2 = nullptr;
    factory->queryInterface(Steinberg::IPluginFactory2::iid, reinterpret_cast<void**>(&factory2));

    Steinberg::PFactoryInfo finfo{};
    factory->getFactoryInfo(&finfo);

    int written = 0;
    int audio_idx = 0;
    int32_t cnt = factory->countClasses();
    for (int32_t i = 0; i < cnt && written < max_count; ++i) {
        Steinberg::PClassInfo ci{};
        if (factory->getClassInfo(i, &ci) != Steinberg::kResultOk) continue;
        if (std::strcmp(ci.category, "Audio Module Class") != 0) continue;

        std::string subcats;
        std::string vendor = finfo.vendor;
        if (factory2) {
            Steinberg::PClassInfo2 ci2{};
            if (factory2->getClassInfo2(i, &ci2) == Steinberg::kResultOk) {
                subcats = ci2.subCategories;
                if (ci2.vendor[0] != '\0') vendor = ci2.vendor;
            }
        }

        GvPluginInfo info{};
        std::snprintf(info.path, sizeof(info.path), "%s", path);
        info.plugin_index = audio_idx++;
        Steinberg::FUID uid;
        uid.fromTUID(ci.cid);
        char uid_str[64]{};
        uid.toString(uid_str);
        std::snprintf(info.id, sizeof(info.id), "%s", uid_str);
        std::snprintf(info.name, sizeof(info.name), "%s", ci.name);
        std::snprintf(info.vendor, sizeof(info.vendor), "%s", vendor.c_str());
        info.format = 2;

        bool is_inst = (subcats.find("Instrument") != std::string::npos);
        bool is_fx = (subcats.find("Fx") != std::string::npos);
        if (!is_inst && !is_fx) is_fx = true;
        info.is_instrument = is_inst ? 1 : 0;
        info.is_fx = is_fx ? 1 : 0;
        out_arr[written++] = info;
    }

    if (factory2) factory2->release();
    gv_vst3_release(so_path);
    return written;
}

class GvVst3HostApp : public Steinberg::Vst::IHostApplication {
public:
    Steinberg::tresult PLUGIN_API queryInterface(const Steinberg::TUID _iid, void** obj) override {
        if (Steinberg::FUnknownPrivate::iidEqual(_iid, Steinberg::FUnknown::iid) ||
            Steinberg::FUnknownPrivate::iidEqual(_iid, Steinberg::Vst::IHostApplication::iid)) {
            addRef();
            *obj = static_cast<Steinberg::Vst::IHostApplication*>(this);
            return Steinberg::kResultOk;
        }
        *obj = nullptr;
        return Steinberg::kNoInterface;
    }
    Steinberg::uint32 PLUGIN_API addRef() override { return 1; }
    Steinberg::uint32 PLUGIN_API release() override { return 1; }

    Steinberg::tresult PLUGIN_API getName(Steinberg::Vst::String128 name) override {
        static constexpr const char kHostName[] = "GrandVirtuoso Studio";
        int i = 0;
        for (; i < 127 && kHostName[i] != '\0'; ++i) {
            name[i] = static_cast<Steinberg::Vst::TChar>(static_cast<unsigned char>(kHostName[i]));
        }
        name[i] = 0;
        return Steinberg::kResultOk;
    }
    Steinberg::tresult PLUGIN_API createInstance(Steinberg::TUID, Steinberg::TUID, void** obj) override {
        *obj = nullptr;
        return Steinberg::kNotImplemented;
    }
};

class GvVst3ComponentHandler : public Steinberg::Vst::IComponentHandler {
public:
    Steinberg::tresult PLUGIN_API queryInterface(const Steinberg::TUID _iid, void** obj) override {
        if (Steinberg::FUnknownPrivate::iidEqual(_iid, Steinberg::FUnknown::iid) ||
            Steinberg::FUnknownPrivate::iidEqual(_iid, Steinberg::Vst::IComponentHandler::iid)) {
            addRef();
            *obj = static_cast<Steinberg::Vst::IComponentHandler*>(this);
            return Steinberg::kResultOk;
        }
        *obj = nullptr;
        return Steinberg::kNoInterface;
    }
    Steinberg::uint32 PLUGIN_API addRef() override { return 1; }
    Steinberg::uint32 PLUGIN_API release() override { return 1; }

    Steinberg::tresult PLUGIN_API beginEdit(Steinberg::Vst::ParamID) override { return Steinberg::kResultOk; }
    Steinberg::tresult PLUGIN_API performEdit(Steinberg::Vst::ParamID, Steinberg::Vst::ParamValue) override { return Steinberg::kResultOk; }
    Steinberg::tresult PLUGIN_API endEdit(Steinberg::Vst::ParamID) override { return Steinberg::kResultOk; }
    Steinberg::tresult PLUGIN_API restartComponent(Steinberg::int32) override { return Steinberg::kResultOk; }
};

class GvVst3EventList : public Steinberg::Vst::IEventList {
public:
    Steinberg::tresult PLUGIN_API queryInterface(const Steinberg::TUID _iid, void** obj) override {
        if (Steinberg::FUnknownPrivate::iidEqual(_iid, Steinberg::FUnknown::iid) ||
            Steinberg::FUnknownPrivate::iidEqual(_iid, Steinberg::Vst::IEventList::iid)) {
            addRef();
            *obj = static_cast<Steinberg::Vst::IEventList*>(this);
            return Steinberg::kResultOk;
        }
        *obj = nullptr;
        return Steinberg::kNoInterface;
    }
    Steinberg::uint32 PLUGIN_API addRef() override { return 1; }
    Steinberg::uint32 PLUGIN_API release() override { return 1; }

    Steinberg::int32 PLUGIN_API getEventCount() override {
        return static_cast<Steinberg::int32>(events.size());
    }
    Steinberg::tresult PLUGIN_API getEvent(Steinberg::int32 index, Steinberg::Vst::Event& e) override {
        if (index < 0 || index >= static_cast<Steinberg::int32>(events.size())) {
            return Steinberg::kInvalidArgument;
        }
        e = events[index];
        return Steinberg::kResultOk;
    }
    Steinberg::tresult PLUGIN_API addEvent(Steinberg::Vst::Event& e) override {
        events.push_back(e);
        return Steinberg::kResultOk;
    }

    std::vector<Steinberg::Vst::Event> events;
};

class GvVst3ParamQueue : public Steinberg::Vst::IParamValueQueue {
public:
    Steinberg::tresult PLUGIN_API queryInterface(const Steinberg::TUID _iid, void** obj) override {
        if (Steinberg::FUnknownPrivate::iidEqual(_iid, Steinberg::FUnknown::iid) ||
            Steinberg::FUnknownPrivate::iidEqual(_iid, Steinberg::Vst::IParamValueQueue::iid)) {
            addRef();
            *obj = static_cast<Steinberg::Vst::IParamValueQueue*>(this);
            return Steinberg::kResultOk;
        }
        *obj = nullptr;
        return Steinberg::kNoInterface;
    }
    Steinberg::uint32 PLUGIN_API addRef() override { return 1; }
    Steinberg::uint32 PLUGIN_API release() override { return 1; }

    Steinberg::Vst::ParamID PLUGIN_API getParameterId() override { return param_id; }
    Steinberg::int32 PLUGIN_API getPointCount() override {
        return static_cast<Steinberg::int32>(points.size());
    }
    Steinberg::tresult PLUGIN_API getPoint(Steinberg::int32 index, Steinberg::int32& sampleOffset,
                                          Steinberg::Vst::ParamValue& value) override {
        if (index < 0 || index >= static_cast<Steinberg::int32>(points.size())) {
            return Steinberg::kInvalidArgument;
        }
        sampleOffset = points[index].first;
        value = points[index].second;
        return Steinberg::kResultOk;
    }
    Steinberg::tresult PLUGIN_API addPoint(Steinberg::int32 sampleOffset, Steinberg::Vst::ParamValue value,
                                          Steinberg::int32& index) override {
        index = static_cast<Steinberg::int32>(points.size());
        points.emplace_back(sampleOffset, value);
        return Steinberg::kResultOk;
    }

    Steinberg::Vst::ParamID param_id = 0;
    std::vector<std::pair<Steinberg::int32, Steinberg::Vst::ParamValue>> points;
};

class GvVst3ParamChanges : public Steinberg::Vst::IParameterChanges {
public:
    Steinberg::tresult PLUGIN_API queryInterface(const Steinberg::TUID _iid, void** obj) override {
        if (Steinberg::FUnknownPrivate::iidEqual(_iid, Steinberg::FUnknown::iid) ||
            Steinberg::FUnknownPrivate::iidEqual(_iid, Steinberg::Vst::IParameterChanges::iid)) {
            addRef();
            *obj = static_cast<Steinberg::Vst::IParameterChanges*>(this);
            return Steinberg::kResultOk;
        }
        *obj = nullptr;
        return Steinberg::kNoInterface;
    }
    Steinberg::uint32 PLUGIN_API addRef() override { return 1; }
    Steinberg::uint32 PLUGIN_API release() override { return 1; }

    Steinberg::int32 PLUGIN_API getParameterCount() override {
        return static_cast<Steinberg::int32>(queues.size());
    }
    Steinberg::Vst::IParamValueQueue* PLUGIN_API getParameterData(Steinberg::int32 index) override {
        if (index < 0 || index >= static_cast<Steinberg::int32>(queues.size())) return nullptr;
        return &queues[index];
    }
    Steinberg::Vst::IParamValueQueue* PLUGIN_API addParameterData(
        const Steinberg::Vst::ParamID& id, Steinberg::int32& index) override {
        for (size_t i = 0; i < queues.size(); ++i) {
            if (queues[i].param_id == id) {
                index = static_cast<Steinberg::int32>(i);
                return &queues[i];
            }
        }
        index = static_cast<Steinberg::int32>(queues.size());
        queues.emplace_back();
        queues.back().param_id = id;
        return &queues.back();
    }

    std::vector<GvVst3ParamQueue> queues;
};

class Vst3PluginInstance {
public:
    Vst3PluginInstance() = default;
    ~Vst3PluginInstance() { unload(); }

    Vst3PluginInstance(const Vst3PluginInstance&) = delete;
    Vst3PluginInstance& operator=(const Vst3PluginInstance&) = delete;

    bool load(const std::string& path, int plugin_index, double sample_rate, int max_frames, bool is_instrument) {
        unload();
        std::string so_path = gv_vst3_resolve_so(path);
        if (so_path.empty()) return false;
        Steinberg::IPluginFactory* factory = gv_vst3_acquire(so_path);
        if (!factory) return false;

        orig_path_ = path;
        so_path_ = so_path;
        plugin_index_ = plugin_index;
        is_instrument_ = is_instrument;

        Steinberg::PClassInfo target_ci{};
        bool found = false;
        int audio_idx = 0;
        int32_t cnt = factory->countClasses();
        for (int32_t i = 0; i < cnt; ++i) {
            Steinberg::PClassInfo ci{};
            if (factory->getClassInfo(i, &ci) != Steinberg::kResultOk) continue;
            if (std::strcmp(ci.category, "Audio Module Class") != 0) continue;
            if (audio_idx == plugin_index) {
                target_ci = ci;
                found = true;
                break;
            }
            audio_idx++;
        }
        if (!found) {
            unload();
            return false;
        }

        if (factory->createInstance(target_ci.cid, Steinberg::Vst::IComponent::iid,
                                    reinterpret_cast<void**>(&component_)) != Steinberg::kResultOk || !component_) {
            unload();
            return false;
        }

        if (component_->initialize(&host_app_) != Steinberg::kResultOk) {
            unload();
            return false;
        }

        if (component_->queryInterface(Steinberg::Vst::IAudioProcessor::iid,
                                       reinterpret_cast<void**>(&processor_)) != Steinberg::kResultOk || !processor_) {
            unload();
            return false;
        }

        // Get EditController (single-component or separate)
        if (component_->queryInterface(Steinberg::Vst::IEditController::iid,
                                       reinterpret_cast<void**>(&controller_)) == Steinberg::kResultOk && controller_) {
            controller_is_component_ = true;
        } else {
            Steinberg::TUID ctrl_cid{};
            if (component_->getControllerClassId(ctrl_cid) == Steinberg::kResultOk) {
                if (factory->createInstance(ctrl_cid, Steinberg::Vst::IEditController::iid,
                                            reinterpret_cast<void**>(&controller_)) == Steinberg::kResultOk && controller_) {
                    controller_->initialize(&host_app_);
                    controller_is_component_ = false;
                }
            }
        }

        if (controller_) {
            controller_->setComponentHandler(&comp_handler_);
            if (!controller_is_component_) {
                Steinberg::Vst::IConnectionPoint* cp_comp = nullptr;
                Steinberg::Vst::IConnectionPoint* cp_ctrl = nullptr;
                component_->queryInterface(Steinberg::Vst::IConnectionPoint::iid, reinterpret_cast<void**>(&cp_comp));
                controller_->queryInterface(Steinberg::Vst::IConnectionPoint::iid, reinterpret_cast<void**>(&cp_ctrl));
                if (cp_comp && cp_ctrl) {
                    cp_comp->connect(cp_ctrl);
                    cp_ctrl->connect(cp_comp);
                }
                if (cp_comp) cp_comp->release();
                if (cp_ctrl) cp_ctrl->release();
            }
            controller_->queryInterface(Steinberg::Vst::IMidiMapping::iid,
                                        reinterpret_cast<void**>(&midi_mapping_));
        }

        int32_t in_audio = component_->getBusCount(Steinberg::Vst::kAudio, Steinberg::Vst::kInput);
        int32_t out_audio = component_->getBusCount(Steinberg::Vst::kAudio, Steinberg::Vst::kOutput);
        int32_t in_event = component_->getBusCount(Steinberg::Vst::kEvent, Steinberg::Vst::kInput);

        for (int32_t i = 0; i < in_audio; ++i) {
            component_->activateBus(Steinberg::Vst::kAudio, Steinberg::Vst::kInput, i, i == 0);
        }
        for (int32_t i = 0; i < out_audio; ++i) {
            component_->activateBus(Steinberg::Vst::kAudio, Steinberg::Vst::kOutput, i, i == 0);
        }
        if (in_event > 0) component_->activateBus(Steinberg::Vst::kEvent, Steinberg::Vst::kInput, 0, true);

        std::vector<Steinberg::Vst::SpeakerArrangement> in_arr(
            static_cast<size_t>(std::max(0, in_audio)), Steinberg::Vst::SpeakerArr::kStereo);
        std::vector<Steinberg::Vst::SpeakerArrangement> out_arr(
            static_cast<size_t>(std::max(0, out_audio)), Steinberg::Vst::SpeakerArr::kStereo);
        processor_->setBusArrangements(
            in_audio > 0 ? in_arr.data() : nullptr, in_audio,
            out_audio > 0 ? out_arr.data() : nullptr, out_audio);

        Steinberg::Vst::ProcessSetup setup{};
        setup.processMode = Steinberg::Vst::kRealtime;
        setup.symbolicSampleSize = Steinberg::Vst::kSample32;
        setup.maxSamplesPerBlock = max_frames;
        setup.sampleRate = sample_rate;

        if (processor_->setupProcessing(setup) != Steinberg::kResultOk) {
            unload();
            return false;
        }
        if (component_->setActive(true) != Steinberg::kResultOk) {
            unload();
            return false;
        }
        active_ = true;
        processor_->setProcessing(true);
        processing_ = true;

        refresh_params();
        in_audio_buses_ = in_audio;
        out_audio_buses_ = out_audio;
        scratch_in_l_.assign(static_cast<size_t>(max_frames), 0.0f);
        scratch_in_r_.assign(static_cast<size_t>(max_frames), 0.0f);
        scratch_aux_l_.assign(static_cast<size_t>(max_frames), 0.0f);
        scratch_aux_r_.assign(static_cast<size_t>(max_frames), 0.0f);
        sample_rate_ = sample_rate;
        return true;
    }

    void unload() {
        if (processor_ && processing_) {
            processor_->setProcessing(false);
        }
        processing_ = false;
        if (component_ && active_) {
            component_->setActive(false);
        }
        active_ = false;

        if (midi_mapping_) {
            midi_mapping_->release();
            midi_mapping_ = nullptr;
        }
        if (controller_) {
            if (!controller_is_component_) {
                controller_->terminate();
            }
            controller_->release();
            controller_ = nullptr;
        }
        if (processor_) {
            processor_->release();
            processor_ = nullptr;
        }
        if (component_) {
            component_->terminate();
            component_->release();
            component_ = nullptr;
        }
        params_.clear();
        in_events_.events.clear();
        in_params_.queues.clear();

        if (!so_path_.empty()) {
            gv_vst3_release(so_path_);
            so_path_.clear();
        }
        orig_path_.clear();
    }

    bool is_loaded() const { return processor_ != nullptr && component_ != nullptr; }
    const std::string& path() const { return orig_path_; }
    int plugin_index() const { return plugin_index_; }

    void reset() {
        in_events_.events.clear();
        in_params_.queues.clear();
        if (processor_ && active_) {
            processor_->setProcessing(false);
            processor_->setProcessing(true);
        }
    }

    void push_note_on(uint8_t ch, uint8_t key, uint8_t vel) {
        Steinberg::Vst::Event ev{};
        ev.busIndex = 0;
        ev.sampleOffset = 0;
        ev.flags = Steinberg::Vst::Event::kIsLive;
        ev.type = Steinberg::Vst::Event::kNoteOnEvent;
        ev.noteOn.channel = static_cast<Steinberg::int16>(ch & 0x0F);
        ev.noteOn.pitch = static_cast<Steinberg::int16>(key & 0x7F);
        ev.noteOn.tuning = 0.0f;
        ev.noteOn.velocity = static_cast<float>(vel & 0x7F) / 127.0f;
        ev.noteOn.length = 0;
        ev.noteOn.noteId = -1;
        in_events_.events.push_back(ev);
    }

    void push_note_off(uint8_t ch, uint8_t key) {
        Steinberg::Vst::Event ev{};
        ev.busIndex = 0;
        ev.sampleOffset = 0;
        ev.flags = Steinberg::Vst::Event::kIsLive;
        ev.type = Steinberg::Vst::Event::kNoteOffEvent;
        ev.noteOff.channel = static_cast<Steinberg::int16>(ch & 0x0F);
        ev.noteOff.pitch = static_cast<Steinberg::int16>(key & 0x7F);
        ev.noteOff.velocity = 0.0f;
        ev.noteOff.noteId = -1;
        ev.noteOff.tuning = 0.0f;
        in_events_.events.push_back(ev);
    }

    void push_midi(uint8_t status, uint8_t d1, uint8_t d2) {
        if (!midi_mapping_) return;
        uint8_t st = status & 0xF0;
        uint8_t ch = status & 0x0F;
        Steinberg::Vst::ParamID pid = 0;
        if (st == 0xB0) {
            if (midi_mapping_->getMidiControllerAssignment(0, ch, d1, pid) == Steinberg::kResultOk) {
                set_param_value(pid, static_cast<double>(d2) / 127.0);
            }
        } else if (st == 0xE0) {
            if (midi_mapping_->getMidiControllerAssignment(
                    0, ch, Steinberg::Vst::kPitchBend, pid) == Steinberg::kResultOk) {
                int bend = ((d2 & 0x7F) << 7) | (d1 & 0x7F);
                set_param_value(pid, static_cast<double>(bend) / 16383.0);
            }
        }
    }

    void set_param_value(uint32_t param_id, double value) {
        double norm = std::clamp(value, 0.0, 1.0);
        for (auto& p : params_) {
            if (p.id == param_id) {
                p.current_val = norm;
                break;
            }
        }
        if (controller_) {
            controller_->setParamNormalized(param_id, norm);
        }
        Steinberg::int32 idx = 0;
        auto* q = in_params_.addParameterData(param_id, idx);
        if (q) {
            Steinberg::int32 pt_idx = 0;
            q->addPoint(0, norm, pt_idx);
        }
    }

    int get_param_count() const { return static_cast<int>(params_.size()); }

    bool get_param_info(int idx, GvParamInfo& out) const {
        if (idx < 0 || idx >= static_cast<int>(params_.size())) return false;
        const auto& p = params_[idx];
        out.id = p.id;
        std::snprintf(out.name, sizeof(out.name), "%s", p.name.c_str());
        out.min_val = 0.0;
        out.max_val = 1.0;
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
        if (!processor_ || frames <= 0) return;
        std::fill(out_l, out_l + frames, 0.0f);
        std::fill(out_r, out_r + frames, 0.0f);

        float* in_ptrs[2] = {scratch_in_l_.data(), scratch_in_r_.data()};
        float* out_main_ptrs[2] = {out_l, out_r};
        float* out_aux_ptrs[2] = {scratch_aux_l_.data(), scratch_aux_r_.data()};

        std::vector<Steinberg::Vst::AudioBusBuffers> in_buses(static_cast<size_t>(std::max(0, in_audio_buses_)));
        for (int32_t i = 0; i < in_audio_buses_; ++i) {
            in_buses[i].numChannels = 2;
            in_buses[i].silenceFlags = 0x3;
            in_buses[i].channelBuffers32 = in_ptrs;
        }

        std::vector<Steinberg::Vst::AudioBusBuffers> out_buses(static_cast<size_t>(std::max(0, out_audio_buses_)));
        for (int32_t i = 0; i < out_audio_buses_; ++i) {
            out_buses[i].numChannels = 2;
            out_buses[i].silenceFlags = 0;
            out_buses[i].channelBuffers32 = (i == 0) ? out_main_ptrs : out_aux_ptrs;
        }

        Steinberg::Vst::ProcessContext ctx{};
        ctx.state = Steinberg::Vst::ProcessContext::kTempoValid;
        ctx.sampleRate = sample_rate_;
        ctx.tempo = 120.0;

        Steinberg::Vst::ProcessData data{};
        data.processMode = Steinberg::Vst::kRealtime;
        data.symbolicSampleSize = Steinberg::Vst::kSample32;
        data.numSamples = frames;
        data.numInputs = in_audio_buses_;
        data.numOutputs = out_audio_buses_;
        data.inputs = (in_audio_buses_ > 0) ? in_buses.data() : nullptr;
        data.outputs = (out_audio_buses_ > 0) ? out_buses.data() : nullptr;
        data.inputParameterChanges = &in_params_;
        data.outputParameterChanges = &out_params_;
        data.inputEvents = &in_events_;
        data.outputEvents = &out_events_;
        data.processContext = &ctx;

        processor_->process(data);
        in_events_.events.clear();
        in_params_.queues.clear();
        out_events_.events.clear();
        out_params_.queues.clear();
    }

    void process_fx(float* io_l, float* io_r, int frames) {
        if (!processor_ || frames <= 0) return;
        float* in_ptrs[2] = {io_l, io_r};
        float* out_main_ptrs[2] = {io_l, io_r};
        float* aux_ptrs[2] = {scratch_aux_l_.data(), scratch_aux_r_.data()};

        std::vector<Steinberg::Vst::AudioBusBuffers> in_buses(static_cast<size_t>(std::max(0, in_audio_buses_)));
        for (int32_t i = 0; i < in_audio_buses_; ++i) {
            in_buses[i].numChannels = 2;
            in_buses[i].silenceFlags = (i == 0) ? 0 : 0x3;
            in_buses[i].channelBuffers32 = (i == 0) ? in_ptrs : aux_ptrs;
        }

        std::vector<Steinberg::Vst::AudioBusBuffers> out_buses(static_cast<size_t>(std::max(0, out_audio_buses_)));
        for (int32_t i = 0; i < out_audio_buses_; ++i) {
            out_buses[i].numChannels = 2;
            out_buses[i].silenceFlags = 0;
            out_buses[i].channelBuffers32 = (i == 0) ? out_main_ptrs : aux_ptrs;
        }

        Steinberg::Vst::ProcessContext ctx{};
        ctx.state = Steinberg::Vst::ProcessContext::kTempoValid;
        ctx.sampleRate = sample_rate_;
        ctx.tempo = 120.0;

        Steinberg::Vst::ProcessData data{};
        data.processMode = Steinberg::Vst::kRealtime;
        data.symbolicSampleSize = Steinberg::Vst::kSample32;
        data.numSamples = frames;
        data.numInputs = in_audio_buses_;
        data.numOutputs = out_audio_buses_;
        data.inputs = (in_audio_buses_ > 0) ? in_buses.data() : nullptr;
        data.outputs = (out_audio_buses_ > 0) ? out_buses.data() : nullptr;
        data.inputParameterChanges = &in_params_;
        data.outputParameterChanges = &out_params_;
        data.inputEvents = &in_events_;
        data.outputEvents = &out_events_;
        data.processContext = &ctx;

        processor_->process(data);
        in_events_.events.clear();
        in_params_.queues.clear();
        out_events_.events.clear();
        out_params_.queues.clear();
    }

private:
    struct ParamCache {
        uint32_t id = 0;
        std::string name;
        double default_val = 0.0;
        double current_val = 0.0;
    };

    void refresh_params() {
        params_.clear();
        if (!controller_) return;
        int32_t cnt = controller_->getParameterCount();
        for (int32_t i = 0; i < cnt; ++i) {
            Steinberg::Vst::ParameterInfo pi{};
            if (controller_->getParameterInfo(i, pi) != Steinberg::kResultOk) continue;
            if (pi.flags & Steinberg::Vst::ParameterInfo::kIsReadOnly) continue;
            if (!(pi.flags & Steinberg::Vst::ParameterInfo::kCanAutomate)) continue;
            ParamCache pc{};
            pc.id = pi.id;
            pc.name = gv_tchar_to_utf8(pi.title, 128);
            pc.default_val = pi.defaultNormalizedValue;
            pc.current_val = controller_->getParamNormalized(pi.id);
            params_.push_back(std::move(pc));
        }
    }

    std::string orig_path_;
    std::string so_path_;
    int plugin_index_ = 0;
    bool is_instrument_ = false;
    bool active_ = false;
    bool processing_ = false;
    bool controller_is_component_ = false;
    int32_t in_audio_buses_ = 0;
    int32_t out_audio_buses_ = 0;
    double sample_rate_ = 48000.0;

    GvVst3HostApp host_app_;
    GvVst3ComponentHandler comp_handler_;
    Steinberg::Vst::IComponent* component_ = nullptr;
    Steinberg::Vst::IAudioProcessor* processor_ = nullptr;
    Steinberg::Vst::IEditController* controller_ = nullptr;
    Steinberg::Vst::IMidiMapping* midi_mapping_ = nullptr;

    GvVst3EventList in_events_;
    GvVst3EventList out_events_;
    GvVst3ParamChanges in_params_;
    GvVst3ParamChanges out_params_;
    std::vector<ParamCache> params_;
    std::vector<float> scratch_in_l_;
    std::vector<float> scratch_in_r_;
    std::vector<float> scratch_aux_l_;
    std::vector<float> scratch_aux_r_;
};

// Unified CLAP + VST3 Plugin Slot
class PluginSlot {
public:
    bool load(const std::string& path, int plugin_index, double sample_rate, int max_frames, bool is_instrument) {
        unload();
        if (path.empty()) return false;
        std::string low = path;
        for (auto& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

        if (low.size() >= 5 && low.compare(low.size() - 5, 5, ".clap") == 0) {
            auto c = std::make_unique<ClapPluginInstance>();
            if (!c->load(path, plugin_index, sample_rate, max_frames)) return false;
            clap_ = std::move(c);
            format_ = 1;
            return true;
        }
        if ((low.size() >= 5 && low.compare(low.size() - 5, 5, ".vst3") == 0) ||
            (low.size() >= 3 && low.compare(low.size() - 3, 3, ".so") == 0)) {
            auto v = std::make_unique<Vst3PluginInstance>();
            if (!v->load(path, plugin_index, sample_rate, max_frames, is_instrument)) return false;
            vst3_ = std::move(v);
            format_ = 2;
            return true;
        }
        return false;
    }

    void unload() {
        clap_.reset();
        vst3_.reset();
        format_ = 0;
    }

    bool is_loaded() const {
        return (format_ == 1 && clap_ && clap_->is_loaded()) ||
               (format_ == 2 && vst3_ && vst3_->is_loaded());
    }

    std::string path() const {
        if (format_ == 1 && clap_) return clap_->path();
        if (format_ == 2 && vst3_) return vst3_->path();
        return "";
    }

    int plugin_index() const {
        if (format_ == 1 && clap_) return clap_->plugin_index();
        if (format_ == 2 && vst3_) return vst3_->plugin_index();
        return 0;
    }

    void reset() {
        if (format_ == 1 && clap_) clap_->reset();
        else if (format_ == 2 && vst3_) vst3_->reset();
    }

    void push_note_on(uint8_t ch, uint8_t key, uint8_t vel) {
        if (format_ == 1 && clap_) clap_->push_note_on(ch, key, vel);
        else if (format_ == 2 && vst3_) vst3_->push_note_on(ch, key, vel);
    }

    void push_note_off(uint8_t ch, uint8_t key) {
        if (format_ == 1 && clap_) clap_->push_note_off(ch, key);
        else if (format_ == 2 && vst3_) vst3_->push_note_off(ch, key);
    }

    void push_midi(uint8_t status, uint8_t d1, uint8_t d2) {
        if (format_ == 1 && clap_) clap_->push_midi(status, d1, d2);
        else if (format_ == 2 && vst3_) vst3_->push_midi(status, d1, d2);
    }

    void set_param_value(uint32_t param_id, double value) {
        if (format_ == 1 && clap_) clap_->set_param_value(param_id, value);
        else if (format_ == 2 && vst3_) vst3_->set_param_value(param_id, value);
    }

    int get_param_count() const {
        if (format_ == 1 && clap_) return clap_->get_param_count();
        if (format_ == 2 && vst3_) return vst3_->get_param_count();
        return 0;
    }

    bool get_param_info(int idx, GvParamInfo& out) const {
        if (format_ == 1 && clap_) return clap_->get_param_info(idx, out);
        if (format_ == 2 && vst3_) return vst3_->get_param_info(idx, out);
        return false;
    }

    std::vector<std::pair<uint32_t, double>> snapshot_params() const {
        if (format_ == 1 && clap_) return clap_->snapshot_params();
        if (format_ == 2 && vst3_) return vst3_->snapshot_params();
        return {};
    }

    void apply_param_snapshot(const std::vector<std::pair<uint32_t, double>>& snap) {
        for (const auto& kv : snap) {
            set_param_value(kv.first, kv.second);
        }
    }

    void process_instrument(float* out_l, float* out_r, int frames) {
        if (format_ == 1 && clap_) clap_->process_instrument(out_l, out_r, frames);
        else if (format_ == 2 && vst3_) vst3_->process_instrument(out_l, out_r, frames);
    }

    void process_fx(float* io_l, float* io_r, int frames) {
        if (format_ == 1 && clap_) clap_->process_fx(io_l, io_r, frames);
        else if (format_ == 2 && vst3_) vst3_->process_fx(io_l, io_r, frames);
    }

private:
    int format_ = 0; // 0=none, 1=CLAP, 2=VST3
    std::unique_ptr<ClapPluginInstance> clap_;
    std::unique_ptr<Vst3PluginInstance> vst3_;
};
