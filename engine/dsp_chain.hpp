#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

static constexpr float GV_SAMPLE_RATE = 48000.0f;
static constexpr float GV_PI = 3.14159265358979323846f;

struct GvDspParams {
    float volume;             // 0.0 .. 1.5
    float reverb_mix;         // 0.0 .. 0.75
    float reverb_decay;       // 0.3 .. 6.0 seconds
    float reverb_size;        // 0.5 .. 1.5
    float reverb_damp;        // 0.0 .. 1.0
    float reverb_predelay_ms; // 0.0 .. 60.0 ms
    float sympathetic;        // 0.0 .. 1.0
    float warmth_db;          // -6.0 .. +6.0 dB (160 Hz low shelf)
    float brilliance_db;      // -6.0 .. +6.0 dB (2.8 kHz presence)
    float air_db;             // -6.0 .. +6.0 dB (9.5 kHz high shelf)
    float stereo_width;       // 0.4 .. 1.5
    int32_t velocity_curve;   // 0..4
    float humanize;           // 0.0 .. 1.0
};

inline float gv_flush_denormal(float x) {
    return (std::fabs(x) < 1.0e-20f) ? 0.0f : x;
}

struct Biquad {
    float b0 = 1.0f, b1 = 0.0f, b2 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    float z1_l = 0.0f, z2_l = 0.0f;
    float z1_r = 0.0f, z2_r = 0.0f;

    void reset() {
        z1_l = z2_l = z1_r = z2_r = 0.0f;
    }

    void set_low_shelf(float freq, float gain_db, float slope = 0.75f) {
        if (std::fabs(gain_db) < 0.01f) {
            b0 = 1.0f; b1 = b2 = a1 = a2 = 0.0f;
            return;
        }
        float A = std::pow(10.0f, gain_db / 40.0f);
        float w0 = 2.0f * GV_PI * freq / GV_SAMPLE_RATE;
        float cosw = std::cos(w0);
        float sinw = std::sin(w0);
        float alpha = sinw / 2.0f * std::sqrt((A + 1.0f / A) * (1.0f / slope - 1.0f) + 2.0f);
        float two_sqrtA_alpha = 2.0f * std::sqrt(A) * alpha;

        float a0 = (A + 1.0f) + (A - 1.0f) * cosw + two_sqrtA_alpha;
        b0 = (A * ((A + 1.0f) - (A - 1.0f) * cosw + two_sqrtA_alpha)) / a0;
        b1 = (2.0f * A * ((A - 1.0f) - (A + 1.0f) * cosw)) / a0;
        b2 = (A * ((A + 1.0f) - (A - 1.0f) * cosw - two_sqrtA_alpha)) / a0;
        a1 = (-2.0f * ((A - 1.0f) + (A + 1.0f) * cosw)) / a0;
        a2 = ((A + 1.0f) + (A - 1.0f) * cosw - two_sqrtA_alpha) / a0;
    }

    void set_high_shelf(float freq, float gain_db, float slope = 0.75f) {
        if (std::fabs(gain_db) < 0.01f) {
            b0 = 1.0f; b1 = b2 = a1 = a2 = 0.0f;
            return;
        }
        float A = std::pow(10.0f, gain_db / 40.0f);
        float w0 = 2.0f * GV_PI * freq / GV_SAMPLE_RATE;
        float cosw = std::cos(w0);
        float sinw = std::sin(w0);
        float alpha = sinw / 2.0f * std::sqrt((A + 1.0f / A) * (1.0f / slope - 1.0f) + 2.0f);
        float two_sqrtA_alpha = 2.0f * std::sqrt(A) * alpha;

        float a0 = (A + 1.0f) - (A - 1.0f) * cosw + two_sqrtA_alpha;
        b0 = (A * ((A + 1.0f) + (A - 1.0f) * cosw + two_sqrtA_alpha)) / a0;
        b1 = (-2.0f * A * ((A - 1.0f) + (A + 1.0f) * cosw)) / a0;
        b2 = (A * ((A + 1.0f) + (A - 1.0f) * cosw - two_sqrtA_alpha)) / a0;
        a1 = (2.0f * ((A - 1.0f) - (A + 1.0f) * cosw)) / a0;
        a2 = ((A + 1.0f) - (A - 1.0f) * cosw - two_sqrtA_alpha) / a0;
    }

    void set_peaking(float freq, float gain_db, float Q = 0.85f) {
        if (std::fabs(gain_db) < 0.01f) {
            b0 = 1.0f; b1 = b2 = a1 = a2 = 0.0f;
            return;
        }
        float A = std::pow(10.0f, gain_db / 40.0f);
        float w0 = 2.0f * GV_PI * freq / GV_SAMPLE_RATE;
        float cosw = std::cos(w0);
        float alpha = std::sin(w0) / (2.0f * Q);

        float a0 = 1.0f + alpha / A;
        b0 = (1.0f + alpha * A) / a0;
        b1 = (-2.0f * cosw) / a0;
        b2 = (1.0f - alpha * A) / a0;
        a1 = (-2.0f * cosw) / a0;
        a2 = (1.0f - alpha / A) / a0;
    }

    inline void process(float& l, float& r) {
        float yl = b0 * l + z1_l;
        z1_l = gv_flush_denormal(b1 * l - a1 * yl + z2_l);
        z2_l = gv_flush_denormal(b2 * l - a2 * yl);
        l = yl;

        float yr = b0 * r + z1_r;
        z1_r = gv_flush_denormal(b1 * r - a1 * yr + z2_r);
        z2_r = gv_flush_denormal(b2 * r - a2 * yr);
        r = yr;
    }
};

struct AllPassDiffuser {
    static constexpr int MAX_LEN = 1024;
    std::array<float, MAX_LEN> buf{};
    int idx = 0;
    int len = 142;
    float g = 0.62f;

    void init(int length, float coeff) {
        len = std::clamp(length, 16, MAX_LEN - 1);
        g = coeff;
        reset();
    }

    void reset() {
        buf.fill(0.0f);
        idx = 0;
    }

    inline float process(float x) {
        int r_idx = idx - len;
        if (r_idx < 0) r_idx += MAX_LEN;
        float delayed = buf[r_idx];
        float v = gv_flush_denormal(x + g * delayed);
        buf[idx] = v;
        idx = (idx + 1) & (MAX_LEN - 1);
        return delayed - g * v;
    }
};

class SympatheticResonator {
public:
    static constexpr int NUM_STRINGS = 6;
    static constexpr int MAX_DELAY = 1024;

    void init() {
        static constexpr int lengths[NUM_STRINGS] = {436, 327, 245, 183, 146, 109};
        for (int i = 0; i < NUM_STRINGS; ++i) {
            delays_[i] = lengths[i];
        }
        reset();
    }

    void reset() {
        for (auto& b : bufs_) b.fill(0.0f);
        write_idx_.fill(0);
        lp_state_.fill(0.0f);
        in_hp_x_ = in_hp_y_ = in_lp_ = 0.0f;
        pedal_env_ = 0.0f;
    }

    inline void process(float in_l, float in_r, bool sustain_down, float amount, float& out_l, float& out_r) {
        // Smooth pedal envelope (25ms attack, 130ms release)
        float target_p = sustain_down ? 1.0f : 0.0f;
        float coeff = sustain_down ? 0.00083f : 0.00016f;
        pedal_env_ += (target_p - pedal_env_) * coeff;

        if (amount <= 0.001f) {
            out_l = out_r = 0.0f;
            return;
        }

        // Band-limit input (approx 160 Hz HPF, 2600 Hz LPF)
        float mono = 0.5f * (in_l + in_r);
        float hp = 0.979f * (in_hp_y_ + mono - in_hp_x_);
        in_hp_x_ = mono;
        in_hp_y_ = gv_flush_denormal(hp);
        in_lp_ = gv_flush_denormal(in_lp_ + 0.29f * (hp - in_lp_));

        float drive = in_lp_ * 0.032f;
        float fb = 0.76f + 0.16f * pedal_env_; // max 0.92, always stable

        float sum_l = 0.0f;
        float sum_r = 0.0f;
        static constexpr float pan_l[NUM_STRINGS] = {0.82f, 0.38f, 0.72f, 0.45f, 0.65f, 0.52f};
        static constexpr float pan_r[NUM_STRINGS] = {0.42f, 0.80f, 0.48f, 0.74f, 0.55f, 0.68f};

        for (int i = 0; i < NUM_STRINGS; ++i) {
            int w = write_idx_[i];
            int r = (w - delays_[i]) & (MAX_DELAY - 1);
            float delayed = bufs_[i][r];
            // Soft high-frequency string damping
            lp_state_[i] = gv_flush_denormal(lp_state_[i] + 0.35f * (delayed - lp_state_[i]));
            float next = gv_flush_denormal(drive + fb * lp_state_[i]);
            bufs_[i][w] = next;
            write_idx_[i] = (w + 1) & (MAX_DELAY - 1);
            sum_l += lp_state_[i] * pan_l[i];
            sum_r += lp_state_[i] * pan_r[i];
        }

        float scale = amount * (0.16f + 0.84f * pedal_env_) * 0.22f;
        out_l = sum_l * scale;
        out_r = sum_r * scale;
    }

private:
    std::array<std::array<float, MAX_DELAY>, NUM_STRINGS> bufs_{};
    std::array<int, NUM_STRINGS> delays_{};
    std::array<int, NUM_STRINGS> write_idx_{};
    std::array<float, NUM_STRINGS> lp_state_{};
    float in_hp_x_ = 0.0f, in_hp_y_ = 0.0f, in_lp_ = 0.0f;
    float pedal_env_ = 0.0f;
};

class HadamardConcertReverb {
public:
    static constexpr int N = 8;
    static constexpr int FDN_BUF = 8192;
    static constexpr int PREDELAY_BUF = 4096; // up to ~85ms @ 48kHz
    static constexpr int ER_BUF = 4096;

    void init() {
        static constexpr int ap_lens_l[4] = {113, 167, 241, 337};
        static constexpr int ap_lens_r[4] = {127, 179, 257, 353};
        for (int i = 0; i < 4; ++i) {
            ap_l_[i].init(ap_lens_l[i], 0.58f);
            ap_r_[i].init(ap_lens_r[i], 0.58f);
        }
        reset();
    }

    void reset() {
        predelay_l_.fill(0.0f);
        predelay_r_.fill(0.0f);
        predelay_idx_ = 0;
        er_l_.fill(0.0f);
        er_r_.fill(0.0f);
        er_idx_ = 0;
        for (int i = 0; i < 4; ++i) {
            ap_l_[i].reset();
            ap_r_[i].reset();
        }
        for (int i = 0; i < N; ++i) {
            fdn_buf_[i].fill(0.0f);
            fdn_idx_[i] = 0;
            damp_lp_[i] = 0.0f;
            dc_x_[i] = dc_y_[i] = 0.0f;
            lfo_phase_[i] = static_cast<float>(i) * (2.0f * GV_PI / N);
        }
    }

    inline void process(float in_l, float in_r, float mix, float decay_sec,
                        float size, float damp, float predelay_ms,
                        float& out_l, float& out_r) {
        if (mix <= 0.001f) {
            out_l = in_l;
            out_r = in_r;
            return;
        }

        // Pre-delay
        int pd_samples = std::clamp(static_cast<int>(predelay_ms * (GV_SAMPLE_RATE * 0.001f)), 1, PREDELAY_BUF - 2);
        int pd_r_idx = (predelay_idx_ - pd_samples) & (PREDELAY_BUF - 1);
        float pd_l = predelay_l_[pd_r_idx];
        float pd_r = predelay_r_[pd_r_idx];
        predelay_l_[predelay_idx_] = in_l;
        predelay_r_[predelay_idx_] = in_r;
        predelay_idx_ = (predelay_idx_ + 1) & (PREDELAY_BUF - 1);

        // Early Reflections (5 asymmetric taps per channel)
        er_l_[er_idx_] = pd_l;
        er_r_[er_idx_] = pd_r;
        float size_clamped = std::clamp(size, 0.5f, 1.5f);
        static constexpr int er_taps_l[5] = {331, 577, 863, 1217, 1693};
        static constexpr int er_taps_r[5] = {397, 641, 947, 1361, 1823};
        static constexpr float er_gains[5] = {0.32f, -0.25f, 0.21f, -0.17f, 0.13f};
        float early_l = 0.0f, early_r = 0.0f;
        for (int t = 0; t < 5; ++t) {
            int dl = std::clamp(static_cast<int>(er_taps_l[t] * size_clamped), 1, ER_BUF - 2);
            int dr = std::clamp(static_cast<int>(er_taps_r[t] * size_clamped), 1, ER_BUF - 2);
            early_l += er_l_[(er_idx_ - dl) & (ER_BUF - 1)] * er_gains[t];
            early_r += er_r_[(er_idx_ - dr) & (ER_BUF - 1)] * er_gains[t];
        }
        er_idx_ = (er_idx_ + 1) & (ER_BUF - 1);

        // Cascaded All-Pass Diffusers
        float diff_l = pd_l * 0.65f + early_l * 0.35f;
        float diff_r = pd_r * 0.65f + early_r * 0.35f;
        for (int i = 0; i < 4; ++i) {
            diff_l = ap_l_[i].process(diff_l);
            diff_r = ap_r_[i].process(diff_r);
        }

        // 8-channel FDN with Walsh-Hadamard mixing
        static constexpr float base_delays[N] = {1423.0f, 1789.0f, 2111.0f, 2539.0f,
                                                 2909.0f, 3323.0f, 3761.0f, 4177.0f};
        static constexpr float lfo_inc[N] = {
            2.0f * GV_PI * 0.37f / GV_SAMPLE_RATE,
            2.0f * GV_PI * 0.43f / GV_SAMPLE_RATE,
            2.0f * GV_PI * 0.51f / GV_SAMPLE_RATE,
            2.0f * GV_PI * 0.59f / GV_SAMPLE_RATE,
            2.0f * GV_PI * 0.67f / GV_SAMPLE_RATE,
            2.0f * GV_PI * 0.73f / GV_SAMPLE_RATE,
            2.0f * GV_PI * 0.83f / GV_SAMPLE_RATE,
            2.0f * GV_PI * 0.91f / GV_SAMPLE_RATE,
        };

        float decay_clamped = std::clamp(decay_sec, 0.3f, 6.0f);
        float damp_coeff = 0.08f + 0.65f * (1.0f - std::clamp(damp, 0.0f, 1.0f));

        float y[N];
        for (int i = 0; i < N; ++i) {
            lfo_phase_[i] += lfo_inc[i];
            if (lfo_phase_[i] > 2.0f * GV_PI) lfo_phase_[i] -= 2.0f * GV_PI;

            float d_samples = base_delays[i] * size_clamped + std::sin(lfo_phase_[i]) * 14.0f;
            d_samples = std::clamp(d_samples, 32.0f, static_cast<float>(FDN_BUF - 4));
            int d_int = static_cast<int>(d_samples);
            float frac = d_samples - static_cast<float>(d_int);

            int r0 = (fdn_idx_[i] - d_int) & (FDN_BUF - 1);
            int r1 = (r0 - 1) & (FDN_BUF - 1);
            float tap = fdn_buf_[i][r0] * (1.0f - frac) + fdn_buf_[i][r1] * frac;

            // High-frequency air absorption damping
            damp_lp_[i] = gv_flush_denormal(damp_lp_[i] + damp_coeff * (tap - damp_lp_[i]));
            // Gentle sub-40Hz DC/rumble blocker inside loop
            float hp = 0.9945f * (dc_y_[i] + damp_lp_[i] - dc_x_[i]);
            dc_x_[i] = damp_lp_[i];
            dc_y_[i] = gv_flush_denormal(hp);

            // Analytical RT60 gain per delay line
            float delay_sec = d_samples / GV_SAMPLE_RATE;
            float g = std::pow(10.0f, -3.0f * delay_sec / decay_clamped);
            g = std::clamp(g, 0.0f, 0.985f);

            y[i] = hp * g;
        }

        // Fast 8x8 normalized Walsh-Hadamard transform (orthonormal, lossless)
        float h[N];
        for (int i = 0; i < N; ++i) h[i] = y[i];
        for (int len = 1; len < N; len <<= 1) {
            for (int i = 0; i < N; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    float u = h[i + j];
                    float v = h[i + j + len];
                    h[i + j] = u + v;
                    h[i + j + len] = u - v;
                }
            }
        }
        constexpr float inv_sqrt8 = 0.35355339059327376f;
        for (int i = 0; i < N; ++i) {
            h[i] *= inv_sqrt8;
        }

        // Inject stereo diffused signal with orthogonal signs
        float inj[N] = {
            diff_l, diff_r, diff_l, -diff_r,
            -diff_l, diff_r, -diff_l, -diff_r
        };
        for (int i = 0; i < N; ++i) {
            fdn_buf_[i][fdn_idx_[i]] = gv_flush_denormal(h[i] + inj[i] * 0.35355f);
            fdn_idx_[i] = (fdn_idx_[i] + 1) & (FDN_BUF - 1);
        }

        // Decorrelated stereo late reverb sum + early reflections
        float late_l = 0.28f * (y[0] - y[1] + y[2] - y[3] + 0.75f * (y[4] - y[6]));
        float late_r = 0.28f * (y[0] + y[1] - y[2] - y[3] + 0.75f * (y[5] - y[7]));

        float wet_l = late_l + early_l * 0.42f;
        float wet_r = late_r + early_r * 0.42f;

        float m = std::clamp(mix, 0.0f, 0.75f);
        float dry_g = std::sqrt(1.0f - m * 0.35f);
        float wet_g = m * 1.18f;

        out_l = in_l * dry_g + wet_l * wet_g;
        out_r = in_r * dry_g + wet_r * wet_g;
    }

private:
    std::array<float, PREDELAY_BUF> predelay_l_{};
    std::array<float, PREDELAY_BUF> predelay_r_{};
    int predelay_idx_ = 0;

    std::array<float, ER_BUF> er_l_{};
    std::array<float, ER_BUF> er_r_{};
    int er_idx_ = 0;

    std::array<AllPassDiffuser, 4> ap_l_{};
    std::array<AllPassDiffuser, 4> ap_r_{};

    std::array<std::array<float, FDN_BUF>, N> fdn_buf_{};
    std::array<int, N> fdn_idx_{};
    std::array<float, N> damp_lp_{};
    std::array<float, N> dc_x_{};
    std::array<float, N> dc_y_{};
    std::array<float, N> lfo_phase_{};
};

class LookAheadLimiter {
public:
    static constexpr int LOOKAHEAD = 240; // 5ms @ 48kHz
    static constexpr int BUF_SIZE = 256;

    void reset() {
        buf_l_.fill(0.0f);
        buf_r_.fill(0.0f);
        idx_ = 0;
        env_ = 0.0f;
        gain_ = 1.0f;
    }

    inline void process(float in_l, float in_r, float& out_l, float& out_r) {
        buf_l_[idx_] = in_l;
        buf_r_[idx_] = in_r;

        float peak_in = std::max(std::fabs(in_l), std::fabs(in_r));
        if (peak_in > env_) {
            env_ += (peak_in - env_) * 0.10f; // fast ~0.4ms attack
        } else {
            env_ += (peak_in - env_) * 0.00046f; // smooth ~90ms release
        }

        constexpr float ceiling = 0.944f; // -0.5 dBFS
        float target_gain = (env_ > ceiling) ? (ceiling / env_) : 1.0f;
        if (target_gain < gain_) {
            gain_ += (target_gain - gain_) * 0.15f;
        } else {
            gain_ += (target_gain - gain_) * 0.0012f;
        }

        int read_idx = (idx_ - LOOKAHEAD) & (BUF_SIZE - 1);
        float dl = buf_l_[read_idx] * gain_;
        float dr = buf_r_[read_idx] * gain_;
        idx_ = (idx_ + 1) & (BUF_SIZE - 1);

        // Safety brickwall soft-clipper so extreme spikes can never exceed +-0.985
        constexpr float soft_thresh = 0.94f;
        auto safety = [](float x) -> float {
            if (x > soft_thresh) {
                return soft_thresh + 0.045f * std::tanh((x - soft_thresh) / 0.045f);
            } else if (x < -soft_thresh) {
                return -soft_thresh + 0.045f * std::tanh((x + soft_thresh) / 0.045f);
            }
            return x;
        };

        out_l = safety(dl);
        out_r = safety(dr);
    }

private:
    std::array<float, BUF_SIZE> buf_l_{};
    std::array<float, BUF_SIZE> buf_r_{};
    int idx_ = 0;
    float env_ = 0.0f;
    float gain_ = 1.0f;
};

class StudioDspChain {
public:
    StudioDspChain() {
        sympathetic_.init();
        reverb_.init();
        GvDspParams def{};
        def.volume = 0.90f;
        def.reverb_mix = 0.28f;
        def.reverb_decay = 2.40f;
        def.reverb_size = 1.05f;
        def.reverb_damp = 0.42f;
        def.reverb_predelay_ms = 22.0f;
        def.sympathetic = 0.45f;
        def.warmth_db = 1.5f;
        def.brilliance_db = 0.5f;
        def.air_db = 1.0f;
        def.stereo_width = 1.15f;
        def.velocity_curve = 0;
        def.humanize = 0.15f;
        set_params(def);
        reset();
    }

    void reset() {
        dc_x_l_ = dc_y_l_ = dc_x_r_ = dc_y_r_ = 0.0f;
        bass_lp_l_ = bass_lp_r_ = 0.0f;
        eq_low_.reset();
        eq_mid_.reset();
        eq_high_.reset();
        sympathetic_.reset();
        reverb_.reset();
        limiter_.reset();
    }

    void set_params(const GvDspParams& p) {
        if (std::fabs(p.warmth_db - params_.warmth_db) > 0.005f || !initialized_) {
            eq_low_.set_low_shelf(160.0f, std::clamp(p.warmth_db, -6.0f, 6.0f));
        }
        if (std::fabs(p.brilliance_db - params_.brilliance_db) > 0.005f || !initialized_) {
            eq_mid_.set_peaking(2800.0f, std::clamp(p.brilliance_db, -6.0f, 6.0f), 0.85f);
        }
        if (std::fabs(p.air_db - params_.air_db) > 0.005f || !initialized_) {
            eq_high_.set_high_shelf(9500.0f, std::clamp(p.air_db, -6.0f, 6.0f));
        }
        params_ = p;
        initialized_ = true;
    }

    void process_pre_fx(float* left, float* right, int frames, bool sustain_down) {
        float width = std::clamp(params_.stereo_width, 0.4f, 1.5f);
        float warmth_drive = std::max(0.0f, params_.warmth_db) * 0.045f;
        constexpr float bass_lp_c = 0.0156f; // ~120 Hz 1-pole crossover @ 48 kHz

        for (int i = 0; i < frames; ++i) {
            float l = left[i];
            float r = right[i];

            // 0. DC blocker (~22 Hz)
            float hp_l = 0.9971f * (dc_y_l_ + l - dc_x_l_);
            dc_x_l_ = l;
            dc_y_l_ = gv_flush_denormal(hp_l);

            float hp_r = 0.9971f * (dc_y_r_ + r - dc_x_r_);
            dc_x_r_ = r;
            dc_y_r_ = gv_flush_denormal(hp_r);

            l = hp_l;
            r = hp_r;

            // 1. Sympathetic string & soundboard resonance
            float sym_l = 0.0f, sym_r = 0.0f;
            sympathetic_.process(l, r, sustain_down, params_.sympathetic, sym_l, sym_r);
            l += sym_l;
            r += sym_r;

            // 1b. Subtle acoustic wood / analog tape warmth saturation
            if (warmth_drive > 0.001f) {
                float sat_l = std::tanh(l * (1.0f + warmth_drive)) / (1.0f + warmth_drive * 0.65f);
                float sat_r = std::tanh(r * (1.0f + warmth_drive)) / (1.0f + warmth_drive * 0.65f);
                float blend = std::min(0.40f, warmth_drive * 1.4f);
                l = l * (1.0f - blend) + sat_l * blend;
                r = r * (1.0f - blend) + sat_r * blend;
            }

            // 2. 3-band musical studio EQ
            eq_low_.process(l, r);
            eq_mid_.process(l, r);
            eq_high_.process(l, r);

            // 3. Natural stereo imaging (keep sub-120Hz focused, apply width above 120Hz)
            bass_lp_l_ = gv_flush_denormal(bass_lp_l_ + bass_lp_c * (l - bass_lp_l_));
            bass_lp_r_ = gv_flush_denormal(bass_lp_r_ + bass_lp_c * (r - bass_lp_r_));
            float hi_l = l - bass_lp_l_;
            float hi_r = r - bass_lp_r_;

            float bass_mid = 0.5f * (bass_lp_l_ + bass_lp_r_);
            float bass_side = 0.5f * (bass_lp_l_ - bass_lp_r_) * 0.35f;

            float hi_mid = 0.5f * (hi_l + hi_r);
            float hi_side = 0.5f * (hi_l - hi_r) * width;

            left[i] = (bass_mid + bass_side) + (hi_mid + hi_side);
            right[i] = (bass_mid - bass_side) + (hi_mid - hi_side);
        }
    }

    void process_internal_reverb(float* left, float* right, int frames) {
        for (int i = 0; i < frames; ++i) {
            reverb_.process(left[i], right[i],
                            params_.reverb_mix,
                            params_.reverb_decay,
                            params_.reverb_size,
                            params_.reverb_damp,
                            params_.reverb_predelay_ms,
                            left[i], right[i]);
        }
    }

    void process_post_fx(float* left, float* right, int frames,
                         float& peak_l, float& peak_r, float& rms_l, float& rms_r) {
        float pk_l = 0.0f, pk_r = 0.0f;
        double sq_l = 0.0, sq_r = 0.0;
        float vol = std::clamp(params_.volume, 0.0f, 1.5f);

        for (int i = 0; i < frames; ++i) {
            float l = left[i] * vol;
            float r = right[i] * vol;
            limiter_.process(l, r, l, r);
            left[i] = l;
            right[i] = r;

            float al = std::fabs(l);
            float ar = std::fabs(r);
            if (al > pk_l) pk_l = al;
            if (ar > pk_r) pk_r = ar;
            sq_l += static_cast<double>(l) * l;
            sq_r += static_cast<double>(r) * r;
        }
        peak_l = pk_l;
        peak_r = pk_r;
        rms_l = static_cast<float>(std::sqrt(sq_l / std::max(1, frames)));
        rms_r = static_cast<float>(std::sqrt(sq_r / std::max(1, frames)));
    }

    void process_block(float* left, float* right, int frames, bool sustain_down,
                       float& peak_l, float& peak_r, float& rms_l, float& rms_r) {
        process_pre_fx(left, right, frames, sustain_down);
        process_internal_reverb(left, right, frames);
        process_post_fx(left, right, frames, peak_l, peak_r, rms_l, rms_r);
    }

private:
    GvDspParams params_{};
    bool initialized_ = false;
    float dc_x_l_ = 0.0f, dc_y_l_ = 0.0f;
    float dc_x_r_ = 0.0f, dc_y_r_ = 0.0f;
    float bass_lp_l_ = 0.0f, bass_lp_r_ = 0.0f;

    Biquad eq_low_{};
    Biquad eq_mid_{};
    Biquad eq_high_{};
    SympatheticResonator sympathetic_{};
    HadamardConcertReverb reverb_{};
    LookAheadLimiter limiter_{};
};
