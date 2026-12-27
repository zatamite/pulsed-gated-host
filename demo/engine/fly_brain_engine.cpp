// fly_brain_engine.cpp — Native C++17 Event-Driven Whole-Brain FlyWire v783 Simulator
// 'Window Into the Mind' — Zero RTX / Zero Python / Zero external dependencies.
// Compiles with MSVC 2022: cl /O2 /arch:AVX2 /std:c++17 /EHsc fly_brain_engine.cpp /link ws2_32.lib

#define _CRT_SECURE_NO_WARNINGS
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr float kPi = 3.14159265358979323846f;

// Fast xorshift64* PRNG (deterministic, thread-local friendly)
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed = 42) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    inline uint64_t next_u64() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    inline float uniform01() {
        return static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
    }
    inline float uniform_sym() { return uniform01() * 2.0f - 1.0f; }
};

// Deterministic hash-based jitter factor per edge (matching Suite 2B perturbation concept)
inline float edge_jitter(uint64_t edge_id, float jitter_frac) {
    if (jitter_frac <= 0.0f) return 1.0f;
    uint64_t h = (edge_id + 0x9E3779B97F4A7C15ULL);
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
    h = h ^ (h >> 31);
    float u = static_cast<float>(h >> 40) * (1.0f / 16777216.0f) * 2.0f - 1.0f;
    return std::max(0.0f, 1.0f + u * jitter_frac);
}

// Minimal SHA-1 + Base64 for RFC 6455 WebSocket handshake (zero OpenSSL)
std::string sha1_base64(const std::string& input) {
    uint32_t h0 = 0x67452301u, h1 = 0xEFCDAB89u, h2 = 0x98BADCFEu, h3 = 0x10325476u, h4 = 0xC3D2E1F0u;
    std::vector<uint8_t> msg(input.begin(), input.end());
    uint64_t bit_len = static_cast<uint64_t>(msg.size()) * 8ULL;
    msg.push_back(0x80);
    while ((msg.size() % 64) != 56) msg.push_back(0);
    for (int i = 7; i >= 0; --i) msg.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFF));
    auto rol = [](uint32_t x, uint32_t n) { return (x << n) | (x >> (32 - n)); };
    for (size_t off = 0; off < msg.size(); off += 64) {
        uint32_t w[80];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(msg[off + 4 * i]) << 24) | (uint32_t(msg[off + 4 * i + 1]) << 16) |
                   (uint32_t(msg[off + 4 * i + 2]) << 8) | uint32_t(msg[off + 4 * i + 3]);
        }
        for (int i = 16; i < 80; ++i) w[i] = rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
        uint32_t a = h0, b = h1, c = h2, d = h3, e = h4;
        for (int i = 0; i < 80; ++i) {
            uint32_t f, k;
            if (i < 20)      { f = (b & c) | ((~b) & d); k = 0x5A827999u; }
            else if (i < 40) { f = b ^ c ^ d;            k = 0x6ED9EBA1u; }
            else if (i < 60) { f = (b & c) | (b & d) | (c & d); k = 0x8F1BBCDCu; }
            else             { f = b ^ c ^ d;            k = 0xCA62C1D6u; }
            uint32_t temp = rol(a, 5) + f + e + k + w[i];
            e = d; d = c; c = rol(b, 30); b = a; a = temp;
        }
        h0 += a; h1 += b; h2 += c; h3 += d; h4 += e;
    }
    uint8_t digest[20];
    uint32_t hs[5] = {h0, h1, h2, h3, h4};
    for (int i = 0; i < 5; ++i) {
        digest[4 * i]     = uint8_t((hs[i] >> 24) & 0xFF);
        digest[4 * i + 1] = uint8_t((hs[i] >> 16) & 0xFF);
        digest[4 * i + 2] = uint8_t((hs[i] >> 8) & 0xFF);
        digest[4 * i + 3] = uint8_t(hs[i] & 0xFF);
    }
    static const char* kB64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(28);
    for (int i = 0; i < 20; i += 3) {
        uint32_t v = uint32_t(digest[i]) << 16;
        if (i + 1 < 20) v |= uint32_t(digest[i + 1]) << 8;
        if (i + 2 < 20) v |= uint32_t(digest[i + 2]);
        out.push_back(kB64[(v >> 18) & 63]);
        out.push_back(kB64[(v >> 12) & 63]);
        out.push_back(i + 1 < 20 ? kB64[(v >> 6) & 63] : '=');
        out.push_back(i + 2 < 20 ? kB64[v & 63] : '=');
    }
    return out;
}

template <typename T>
bool read_vec(std::ifstream& ifs, std::vector<T>& vec, size_t count) {
    vec.resize(count);
    if (count == 0) return true;
    return bool(ifs.read(reinterpret_cast<char*>(vec.data()), static_cast<std::streamsize>(count * sizeof(T))));
}

bool read_i32_block(std::ifstream& ifs, std::vector<int32_t>& vec) {
    uint32_t count = 0;
    if (!ifs.read(reinterpret_cast<char*>(&count), 4)) return false;
    return read_vec(ifs, vec, count);
}

struct Connectome {
    uint32_t n_neurons = 0;
    uint32_t n_static_edges = 0;
    uint32_t n_plastic_edges = 0;
    float w_syn = 0.275f;
    float f_poi = 250.0f;
    uint32_t apl_l = 0, apl_r = 0;

    std::vector<uint32_t> pre_indptr;
    std::vector<int32_t> st_post;
    std::vector<int16_t> st_cnt;

    std::vector<uint32_t> pl_pre_indptr;
    std::vector<int32_t> pl_pre;
    std::vector<int32_t> pl_post;
    std::vector<float> pl_w_init;
    std::vector<uint8_t> pl_lock; // 0=none, 1=PAM, 2=PPL1

    std::vector<int32_t> apl_in_idx[2], apl_out_idx[2];
    std::vector<float> apl_in_w[2], apl_out_w[2];

    std::vector<int32_t> kc_idx, mbon_pam_idx, mbon_ppl1_idx;
    std::vector<int32_t> pam_dan_idx, ppl1_dan_idx;
    std::vector<int32_t> sugar_grn_idx, bitter_grn_idx;
    std::vector<int32_t> lh1_l_idx, lh1_r_idx, lh2_l_idx, lh2_r_idx;
    std::vector<int32_t> blended_dist_idx;
    std::vector<int32_t> dna02_idx, mn9_l_idx, speed_dn_idx;
    std::vector<int32_t> jo_ce_idx, groom_dn_idx, mdn_idx, gf_idx, p9_idx;

    bool load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        char magic[8];
        if (!ifs.read(magic, 8) || std::memcmp(magic, "FLYV7832", 8) != 0) return false;
        if (!ifs.read(reinterpret_cast<char*>(&n_neurons), 4)) return false;
        if (!ifs.read(reinterpret_cast<char*>(&n_static_edges), 4)) return false;
        if (!ifs.read(reinterpret_cast<char*>(&n_plastic_edges), 4)) return false;
        if (!ifs.read(reinterpret_cast<char*>(&w_syn), 4)) return false;
        if (!ifs.read(reinterpret_cast<char*>(&f_poi), 4)) return false;
        if (!ifs.read(reinterpret_cast<char*>(&apl_l), 4)) return false;
        if (!ifs.read(reinterpret_cast<char*>(&apl_r), 4)) return false;

        if (!read_vec(ifs, pre_indptr, n_neurons + 1)) return false;
        if (!read_vec(ifs, st_post, n_static_edges)) return false;
        if (!read_vec(ifs, st_cnt, n_static_edges)) return false;

        if (!read_vec(ifs, pl_pre_indptr, n_neurons + 1)) return false;
        if (!read_vec(ifs, pl_pre, n_plastic_edges)) return false;
        if (!read_vec(ifs, pl_post, n_plastic_edges)) return false;
        if (!read_vec(ifs, pl_w_init, n_plastic_edges)) return false;
        if (!read_vec(ifs, pl_lock, n_plastic_edges)) return false;

        for (int s = 0; s < 2; ++s) {
            uint32_t nin = 0, nout = 0;
            if (!ifs.read(reinterpret_cast<char*>(&nin), 4)) return false;
            if (!ifs.read(reinterpret_cast<char*>(&nout), 4)) return false;
            if (!read_vec(ifs, apl_in_idx[s], nin)) return false;
            if (!read_vec(ifs, apl_in_w[s], nin)) return false;
            if (!read_vec(ifs, apl_out_idx[s], nout)) return false;
            if (!read_vec(ifs, apl_out_w[s], nout)) return false;
        }

        return read_i32_block(ifs, kc_idx) &&
               read_i32_block(ifs, mbon_pam_idx) &&
               read_i32_block(ifs, mbon_ppl1_idx) &&
               read_i32_block(ifs, pam_dan_idx) &&
               read_i32_block(ifs, ppl1_dan_idx) &&
               read_i32_block(ifs, sugar_grn_idx) &&
               read_i32_block(ifs, bitter_grn_idx) &&
               read_i32_block(ifs, lh1_l_idx) &&
               read_i32_block(ifs, lh1_r_idx) &&
               read_i32_block(ifs, lh2_l_idx) &&
               read_i32_block(ifs, lh2_r_idx) &&
               read_i32_block(ifs, blended_dist_idx) &&
               read_i32_block(ifs, dna02_idx) &&
               read_i32_block(ifs, mn9_l_idx) &&
               read_i32_block(ifs, speed_dn_idx) &&
               read_i32_block(ifs, jo_ce_idx) &&
               read_i32_block(ifs, groom_dn_idx) &&
               read_i32_block(ifs, mdn_idx) &&
               read_i32_block(ifs, gf_idx) &&
               read_i32_block(ifs, p9_idx);
    }
};

enum class GateMode { LocalMbonPE, GlobalValencePE, NoGate, Frozen };

struct PoiInput {
    int32_t idx;
    float rate_hz;
};

struct RewireEvt {
    int32_t pre;
    int32_t post;
    uint8_t cls; // 1 = PAM (gold), 2 = PPL1 (coral)
};

struct FlyState {
    float x = 0.0f;       // mm in arena [-70, 70]
    float y = 0.0f;       // mm in arena [-70, 70]
    float z = 0.0f;       // altitude mm (buzz-flight hops)
    float heading = 0.0f; // radians
    float speed = 0.0f;   // mm/s
    float proboscis = 0.0f; // 0..1 driven by MN9_L
    float lh1_x = 28.0f, lh1_y = 0.0f;
    float lh2_x = -28.0f, lh2_y = 0.0f;
    bool swapped = false;
    bool wash_active = false;
    float wash_remaining_ms = 0.0f;
    int reflex_mode = 0; // 0=off, 1=sugar, 2=bitter, 3=both
    float reflex_timer_ms = 0.0f;
    // v2.0 Foraging, Survival & Flight Ecology
    float sugar_vol = 1.0f;       // 1.0 -> 0.0 consumable droplet
    float respawn_timer_ms = 0.0f;
    int meals_eaten = 0;
    bool feeding = false;
    float energy = 1.0f;          // 1.0 -> 0.0 hunger/energy bar
    float health = 1.0f;          // 1.0 -> 0.0 poison health bar
    bool alive = true;
    std::string death_cause;
    float survival_sec = 0.0f;
    bool flying = false;
    float flight_ms = 0.0f;
    float flight_dur_ms = 1100.0f;
    float flight_peak_mm = 15.0f;
    float flight_vx = 0.0f, flight_vy = 0.0f;
    float flight_cooldown_ms = 0.0f;
    float bitter_cooldown_ms = 0.0f;
    // v2.1 Authentic Drosophila Ethology States
    std::string behavior = "walk"; // walk|pause|feed|groom_head|groom_wings|retreat|flight|dead
    float bout_timer_ms = 1200.0f; // stop-and-go walking/pause bout countdown (wall ms)
    float groom_timer_ms = 0.0f;
    float retreat_timer_ms = 0.0f;
    float gf_burst_ms = 0.0f;
    float groom_hz = 0.0f;
    float mdn_hz = 0.0f;
    bool prev_wash = false;
    // v2.2 Phasic neuromodulator consolidation bursts + exploratory casting
    float bitter_burst_ms = 0.0f;
    int bitter_odor_id = 0;
    float sugar_burst_ms = 0.0f;
    int sugar_odor_id = 0;
    float cast_phase = 0.0f;
    float mem1 = 0.0f;
    float mem2 = 0.0f;

    float mn9_rate_hz = 0.0f;
    float dna02_l_hz = 0.0f;
    float dna02_r_hz = 0.0f;
    float pam_dan_hz = 0.0f;
    float ppl1_dan_hz = 0.0f;
    float mbon_pam_hz = 0.0f;
    float mbon_ppl1_hz = 0.0f;
    float valence = 0.0f;
    float mean_gate = 0.0f;
    float rel_drift = 0.0f;
    float dw_activity = 0.0f;
    float sim_ms = 0.0f;
    float realtime_ratio = 0.0f;
    int active_kc_count = 0;
    float jitter_frac = 0.0f;
    GateMode gate_mode = GateMode::LocalMbonPE;
    bool paused = false;
    std::vector<int32_t> recent_spikes; // capped sample for 3D visual glow
};

class EventDrivenBrain {
public:
    const Connectome& c;
    static constexpr float dt = 0.1f;
    static constexpr float v_rest = -52.0f;
    static constexpr float v_reset = -52.0f;
    static constexpr float v_thresh = -45.0f;
    static constexpr float tau_m = 20.0f;
    static constexpr float tau_syn = 5.0f;
    static constexpr int ref_steps_default = 22;
    static constexpr int delay_steps = 18;
    static constexpr float apl_gain = 0.002f;
    static constexpr float tau_apl = 5.0f;

    // Plasticity constants (exact EGHH v1.0 / eghh02 parity)
    static constexpr float eta = 0.045f;
    static constexpr float tau_e = 80.0f;
    static constexpr float tau_dan = 100.0f;
    static constexpr float tau_dan_slow = 600.0f;
    static constexpr float dan_norm_hz = 150.0f;
    static constexpr float beta_rec = 0.6f;
    static constexpr float bound_mult = 2.5f;
    static constexpr float alpha_norm = 0.5f;
    static constexpr float tau_fast = 150.0f;
    static constexpr float tau_pred = 600.0f;
    static constexpr float r_eps = 2.0f;
    static constexpr float pe_thresh = 0.55f;
    static constexpr float k_pe = 10.0f;
    static constexpr float dan_burst_thresh = 0.10f;
    static constexpr float local_mbon_r_half = 6.0f;

    float a_m, a_s, c_gs, poi_weight;
    float apl_decay, apl_scale;
    float decay_e, decay_dan, alpha_dan, decay_dan_slow;
    float decay_fast, alpha_fast, decay_pred, alpha_pred;

    std::vector<float> v, g, w_plastic, w_max, w_sign;
    std::vector<int16_t> ref_cnt;
    std::vector<uint8_t> is_active_poi;
    std::vector<uint8_t> is_keyed_mbon; // 0, 1=PAM, 2=PPL1
    std::vector<uint8_t> is_kc;
    std::vector<uint8_t> kc_odor_tag; // 0=shared/other, 1=LH1-selective, 2=LH2-selective
    float mem_base_p1 = 0.0f, mem_base_l1 = 0.0f, mem_base_p2 = 0.0f, mem_base_l2 = 0.0f;
    std::vector<int32_t> active_nodes; // event-driven sparse active set
    std::vector<uint8_t> node_in_active;
    std::vector<int32_t> delay_buf[delay_steps];
    int delay_ptr = 0;
    uint64_t step_idx = 0;

    std::vector<float> apl_in_w_node[2];
    float apl_state[2] = {0.0f, 0.0f};
    std::vector<float> e_kc, r_fast_mbon, r_pred_mbon;
    std::vector<float> s_exc0, s_inh0;
    std::vector<int32_t> mbon_all_idx;
    std::vector<std::vector<uint32_t>> mbon_in_edges;
    float w_init_norm = 1.0f;
    float r_pam_dan = 0.0f, r_ppl1_dan = 0.0f;
    float d_pam_slow = 0.0f, d_ppl1_slow = 0.0f;
    float jitter_frac = 0.0f;
    GateMode gate_mode = GateMode::LocalMbonPE;

    // Live rate counters (updated every readout window)
    int cnt_mn9 = 0, cnt_dna02_l = 0, cnt_dna02_r = 0;
    int cnt_pam_dan = 0, cnt_ppl1_dan = 0;
    int cnt_mbon_pam = 0, cnt_mbon_ppl1 = 0;
    int cnt_speed_dn = 0;
    int cnt_groom_dn = 0, cnt_mdn = 0;
    float sum_gate_mbon = 0.0f;
    int cnt_gate_samples = 0;
    std::vector<uint8_t> kc_fired_win;
    std::vector<int32_t> spike_accum;
    std::vector<RewireEvt> rewired_accum;
    float dw_accum = 0.0f;
    Rng rng{42};

    explicit EventDrivenBrain(const Connectome& conn) : c(conn) {
        a_m = std::exp(-dt / tau_m);
        a_s = std::exp(-dt / tau_syn);
        c_gs = (tau_syn / (tau_m - tau_syn)) * (a_m - a_s);
        poi_weight = c.w_syn * c.f_poi;
        apl_decay = std::exp(-dt / tau_apl);
        apl_scale = apl_gain * dt;
        decay_e = std::exp(-dt / tau_e);
        decay_dan = std::exp(-dt / tau_dan);
        alpha_dan = 1000.0f / tau_dan;
        decay_dan_slow = std::exp(-dt / tau_dan_slow);
        decay_fast = std::exp(-dt / tau_fast);
        alpha_fast = 1000.0f / tau_fast;
        decay_pred = std::exp(-dt / tau_pred);
        alpha_pred = 1000.0f / tau_pred;

        const uint32_t N = c.n_neurons;
        v.assign(N, v_rest);
        g.assign(N, 0.0f);
        ref_cnt.assign(N, 0);
        is_active_poi.assign(N, 0);
        is_keyed_mbon.assign(N, 0);
        is_kc.assign(N, 0);
        node_in_active.assign(N, 0);
        kc_fired_win.assign(N, 0);

        for (int32_t id : c.kc_idx) is_kc[id] = 1;
        apl_in_w_node[0].assign(N, 0.0f);
        apl_in_w_node[1].assign(N, 0.0f);
        for (int side = 0; side < 2; ++side) {
            for (size_t k = 0; k < c.apl_in_idx[side].size(); ++k) {
                apl_in_w_node[side][c.apl_in_idx[side][k]] += c.apl_in_w[side][k];
            }
        }
        for (int32_t id : c.mbon_pam_idx) { is_keyed_mbon[id] = 1; mbon_all_idx.push_back(id); }
        for (int32_t id : c.mbon_ppl1_idx) { is_keyed_mbon[id] = 2; mbon_all_idx.push_back(id); }
        std::sort(mbon_all_idx.begin(), mbon_all_idx.end());

        e_kc.assign(N, 0.0f);
        r_fast_mbon.assign(N, 0.0f);
        r_pred_mbon.assign(N, 0.0f);
        s_exc0.assign(N, 0.0f);
        s_inh0.assign(N, 0.0f);
        mbon_in_edges.resize(N);

        w_plastic = c.pl_w_init;
        w_max.resize(c.n_plastic_edges);
        w_sign.resize(c.n_plastic_edges);
        double norm_sq = 0.0;
        for (uint32_t e = 0; e < c.n_plastic_edges; ++e) {
            float wi = c.pl_w_init[e];
            float wa = std::fabs(wi);
            w_sign[e] = (wi >= 0.0f) ? 1.0f : -1.0f;
            w_max[e] = bound_mult * std::max(wa, c.w_syn);
            norm_sq += double(wi) * double(wi);
            int32_t post = c.pl_post[e];
            if (wi >= 0.0f) s_exc0[post] += wa; else s_inh0[post] += wa;
            mbon_in_edges[post].push_back(e);
        }
        w_init_norm = std::max(1e-6f, static_cast<float>(std::sqrt(norm_sq)));

        // Tag KCs selectively driven by direct 1-hop LH1 vs LH2 ALPNs (for readout & closed-loop MBON->steering)
        std::vector<int32_t> in1(N, 0), in2(N, 0);
        auto add_counts = [&](const std::vector<int32_t>& src, std::vector<int32_t>& out) {
            for (int32_t pre : src) {
                uint32_t s0 = c.pre_indptr[pre], s1 = c.pre_indptr[pre + 1];
                for (uint32_t e = s0; e < s1; ++e) {
                    if (c.st_cnt[e] > 0) out[c.st_post[e]] += c.st_cnt[e];
                }
            }
        };
        add_counts(c.lh1_l_idx, in1); add_counts(c.lh1_r_idx, in1);
        add_counts(c.lh2_l_idx, in2); add_counts(c.lh2_r_idx, in2);
        kc_odor_tag.assign(N, 0);
        for (int32_t k : c.kc_idx) {
            int32_t a = in1[k], b = in2[k];
            if (a >= 3 && a > 2 * b) kc_odor_tag[k] = 1;
            else if (b >= 3 && b > 2 * a) kc_odor_tag[k] = 2;
            else if (a > b && a >= 2) kc_odor_tag[k] = 1;
            else if (b > a && b >= 2) kc_odor_tag[k] = 2;
        }
        for (int32_t m : mbon_all_idx) {
            bool is_p = (is_keyed_mbon[m] == 1);
            for (uint32_t e : mbon_in_edges[m]) {
                uint8_t tag = kc_odor_tag[c.pl_pre[e]];
                float wa = std::fabs(c.pl_w_init[e]);
                if (tag == 1) { if (is_p) mem_base_p1 += wa; else mem_base_l1 += wa; }
                else if (tag == 2) { if (is_p) mem_base_p2 += wa; else mem_base_l2 += wa; }
            }
        }
        active_nodes.reserve(16384);
        spike_accum.reserve(4096);
    }

    inline void mark_active(int32_t i) {
        if (!node_in_active[i]) {
            node_in_active[i] = 1;
            active_nodes.push_back(i);
        }
    }

    void reset_all() {
        std::fill(v.begin(), v.end(), v_rest);
        std::fill(g.begin(), g.end(), 0.0f);
        std::fill(ref_cnt.begin(), ref_cnt.end(), 0);
        std::fill(node_in_active.begin(), node_in_active.end(), 0);
        active_nodes.clear();
        for (int i = 0; i < delay_steps; ++i) delay_buf[i].clear();
        delay_ptr = 0;
        step_idx = 0;
        apl_state[0] = apl_state[1] = 0.0f;
        w_plastic = c.pl_w_init;
        std::fill(e_kc.begin(), e_kc.end(), 0.0f);
        std::fill(r_fast_mbon.begin(), r_fast_mbon.end(), 0.0f);
        std::fill(r_pred_mbon.begin(), r_pred_mbon.end(), 0.0f);
        r_pam_dan = r_ppl1_dan = d_pam_slow = d_ppl1_slow = 0.0f;
        reset_window_counters();
    }

    void reset_activity_only() {
        std::fill(v.begin(), v.end(), v_rest);
        std::fill(g.begin(), g.end(), 0.0f);
        std::fill(ref_cnt.begin(), ref_cnt.end(), 0);
        std::fill(node_in_active.begin(), node_in_active.end(), 0);
        active_nodes.clear();
        for (int i = 0; i < delay_steps; ++i) delay_buf[i].clear();
        delay_ptr = 0;
        apl_state[0] = apl_state[1] = 0.0f;
        reset_window_counters();
    }

    void reset_window_counters() {
        cnt_mn9 = cnt_dna02_l = cnt_dna02_r = 0;
        cnt_pam_dan = cnt_ppl1_dan = 0;
        cnt_mbon_pam = cnt_mbon_ppl1 = 0;
        cnt_speed_dn = 0;
        cnt_groom_dn = cnt_mdn = 0;
        sum_gate_mbon = 0.0f;
        cnt_gate_samples = 0;
        for (int32_t k : c.kc_idx) kc_fired_win[k] = 0;
        spike_accum.clear();
        rewired_accum.clear();
        dw_accum = 0.0f;
    }

    float compute_rel_drift() const {
        double sq = 0.0;
        for (uint32_t e = 0; e < c.n_plastic_edges; ++e) {
            double d = double(w_plastic[e]) - double(c.pl_w_init[e]);
            sq += d * d;
        }
        return static_cast<float>(std::sqrt(sq)) / w_init_norm;
    }

    // Live learned odor valence directly from the 62,261 real KC->MBON weights!
    void compute_odor_memory(float& out_mem1, float& out_mem2) const {
        float p1 = 0.0f, l1 = 0.0f, p2 = 0.0f, l2 = 0.0f;
        for (int32_t m : mbon_all_idx) {
            bool is_p = (is_keyed_mbon[m] == 1);
            for (uint32_t e : mbon_in_edges[m]) {
                uint8_t tag = kc_odor_tag[c.pl_pre[e]];
                if (tag == 0) continue;
                float wa = std::fabs(w_plastic[e]);
                if (tag == 1) { if (is_p) p1 += wa; else l1 += wa; }
                else          { if (is_p) p2 += wa; else l2 += wa; }
            }
        }
        float rp1 = (mem_base_p1 > 1e-6f) ? (p1 / mem_base_p1) : 1.0f;
        float rl1 = (mem_base_l1 > 1e-6f) ? (l1 / mem_base_l1) : 1.0f;
        float rp2 = (mem_base_p2 > 1e-6f) ? (p2 / mem_base_p2) : 1.0f;
        float rl2 = (mem_base_l2 > 1e-6f) ? (l2 / mem_base_l2) : 1.0f;
        out_mem1 = std::clamp((rl1 - rp1) * 4.5f, -1.0f, 1.0f);
        out_mem2 = std::clamp((rl2 - rp2) * 4.5f, -1.0f, 1.0f);
    }

    void soft_normalize_ei() {
        for (int32_t m : mbon_all_idx) {
            float se = 0.0f, si = 0.0f;
            for (uint32_t e : mbon_in_edges[m]) {
                float wa = std::fabs(w_plastic[e]);
                if (w_sign[e] > 0.0f) se += wa; else si += wa;
            }
            float re = 1.0f, ri = 1.0f;
            if (s_exc0[m] > 1e-6f && se > 1e-6f) {
                re = std::clamp(s_exc0[m] / se, 0.5f, 2.0f);
                re = 1.0f + alpha_norm * (re - 1.0f);
            }
            if (s_inh0[m] > 1e-6f && si > 1e-6f) {
                ri = std::clamp(s_inh0[m] / si, 0.5f, 2.0f);
                ri = 1.0f + alpha_norm * (ri - 1.0f);
            }
            for (uint32_t e : mbon_in_edges[m]) {
                float wa = std::fabs(w_plastic[e]);
                float scl = (w_sign[e] > 0.0f) ? re : ri;
                w_plastic[e] = std::min(w_max[e], wa * scl) * w_sign[e];
            }
        }
    }

    void step(const std::vector<PoiInput>& poi, bool do_plasticity, bool collect_visual) {
        const float ws = c.w_syn;
        const float jfrac = jitter_frac;

        // 1. Pop delayed spikes and propagate ONLY outgoing edges of neurons that fired!
        auto& del = delay_buf[delay_ptr];
        for (int32_t pre : del) {
            uint32_t s0 = c.pre_indptr[pre];
            uint32_t s1 = c.pre_indptr[pre + 1];
            if (jfrac <= 0.0f) {
                for (uint32_t e = s0; e < s1; ++e) {
                    int32_t post = c.st_post[e];
                    g[post] += static_cast<float>(c.st_cnt[e]) * ws;
                    mark_active(post);
                }
            } else {
                for (uint32_t e = s0; e < s1; ++e) {
                    int32_t post = c.st_post[e];
                    g[post] += static_cast<float>(c.st_cnt[e]) * ws * edge_jitter(e, jfrac);
                    mark_active(post);
                }
            }
            // Plastic KC->MBON outgoing edges
            uint32_t p0 = c.pl_pre_indptr[pre];
            uint32_t p1 = c.pl_pre_indptr[pre + 1];
            for (uint32_t e = p0; e < p1; ++e) {
                int32_t post = c.pl_post[e];
                g[post] += w_plastic[e];
                mark_active(post);
            }
        }
        del.clear();

        // 2. Inject hemispheric graded GABAergic APL_L/R into KCs
        for (int side = 0; side < 2; ++side) {
            float st = apl_state[side];
            if (st > 1e-6f) {
                const auto& oidx = c.apl_out_idx[side];
                const auto& ow = c.apl_out_w[side];
                for (size_t k = 0; k < oidx.size(); ++k) {
                    int32_t post = oidx[k];
                    g[post] += ow[k] * st;
                    mark_active(post);
                }
            }
        }

        // 3. Apply external Poisson sensory drive directly to v (zero ref_steps on active inputs)
        for (const auto& pi : poi) {
            is_active_poi[pi.idx] = (pi.rate_hz > 0.0f) ? 1 : 0;
            if (pi.rate_hz > 0.0f) {
                float prob = std::min(1.0f, pi.rate_hz * (dt / 1000.0f));
                if (rng.uniform01() < prob) {
                    v[pi.idx] += poi_weight;
                    mark_active(pi.idx);
                }
            }
        }

        // 4. Integrate ONLY active nodes (event-driven LIF update!)
        auto& next_del = delay_buf[delay_ptr];
        int n_pam_spk = 0, n_ppl1_spk = 0;
        size_t write_i = 0;
        for (size_t i = 0; i < active_nodes.size(); ++i) {
            int32_t id = active_nodes[i];
            if (ref_cnt[id] > 0) {
                ref_cnt[id] -= 1;
                active_nodes[write_i++] = id;
                continue;
            }
            float vi = v_rest + (v[id] - v_rest) * a_m + g[id] * c_gs;
            float gi = g[id] * a_s;
            if (vi > v_thresh) {
                v[id] = v_reset;
                g[id] = 0.0f;
                ref_cnt[id] = is_active_poi[id] ? 0 : ref_steps_default;
                next_del.push_back(id);
                active_nodes[write_i++] = id;

                // Telemetry & fast group updates
                if (collect_visual && spike_accum.size() < 4096) spike_accum.push_back(id);
                if (is_kc[id]) {
                    e_kc[id] += 1.0f;
                    kc_fired_win[id] = 1;
                }
                if (is_keyed_mbon[id] == 1) {
                    ++cnt_mbon_pam;
                    r_fast_mbon[id] += alpha_fast;
                    r_pred_mbon[id] += alpha_pred;
                } else if (is_keyed_mbon[id] == 2) {
                    ++cnt_mbon_ppl1;
                    r_fast_mbon[id] += alpha_fast;
                    r_pred_mbon[id] += alpha_pred;
                }
                if (!c.mn9_l_idx.empty() && id == c.mn9_l_idx[0]) ++cnt_mn9;
                if (c.dna02_idx.size() >= 2) {
                    if (id == c.dna02_idx[0]) ++cnt_dna02_l;
                    if (id == c.dna02_idx[1]) ++cnt_dna02_r;
                }
                for (int32_t sid : c.speed_dn_idx) if (id == sid) { ++cnt_speed_dn; break; }
                for (int32_t gid : c.groom_dn_idx) if (id == gid) { ++cnt_groom_dn; break; }
                for (int32_t mid : c.mdn_idx) if (id == mid) { ++cnt_mdn; break; }
            } else {
                v[id] = vi;
                g[id] = gi;
                if (std::fabs(vi - v_rest) > 1e-4f || std::fabs(gi) > 1e-4f) {
                    active_nodes[write_i++] = id;
                } else {
                    v[id] = v_rest;
                    g[id] = 0.0f;
                    node_in_active[id] = 0;
                }
            }
        }
        active_nodes.resize(write_i);

        // Clear Poisson flags
        for (const auto& pi : poi) is_active_poi[pi.idx] = 0;

        // 5. Update APL graded activity & DAN rates strictly from spikes emitted this step (O(|spikes|))
        apl_state[0] *= apl_decay;
        apl_state[1] *= apl_decay;
        float drive_l = 0.0f, drive_r = 0.0f;
        for (int32_t id : next_del) {
            drive_l += apl_in_w_node[0][id];
            drive_r += apl_in_w_node[1][id];
        }
        apl_state[0] += drive_l * apl_scale;
        apl_state[1] += drive_r * apl_scale;

        // Count DAN spikes using exact delay list membership (cheap: binary search on sorted DAN lists)
        for (int32_t id : next_del) {
            if (std::binary_search(c.pam_dan_idx.begin(), c.pam_dan_idx.end(), id)) { ++n_pam_spk; ++cnt_pam_dan; }
            if (std::binary_search(c.ppl1_dan_idx.begin(), c.ppl1_dan_idx.end(), id)) { ++n_ppl1_spk; ++cnt_ppl1_dan; }
        }

        // 6. Decay KC eligibility & MBON / DAN EMA traces
        for (int32_t k : c.kc_idx) e_kc[k] *= decay_e;
        for (int32_t m : mbon_all_idx) {
            r_fast_mbon[m] *= decay_fast;
            r_pred_mbon[m] *= decay_pred;
        }
        float pam_now = c.pam_dan_idx.empty() ? 0.0f : float(n_pam_spk) / float(c.pam_dan_idx.size());
        float ppl1_now = c.ppl1_dan_idx.empty() ? 0.0f : float(n_ppl1_spk) / float(c.ppl1_dan_idx.size());
        r_pam_dan = r_pam_dan * decay_dan + pam_now * alpha_dan;
        r_ppl1_dan = r_ppl1_dan * decay_dan + ppl1_now * alpha_dan;
        float d_pam = std::clamp(r_pam_dan / dan_norm_hz, 0.0f, 1.0f);
        float d_ppl1 = std::clamp(r_ppl1_dan / dan_norm_hz, 0.0f, 1.0f);
        d_pam_slow = d_pam_slow * decay_dan_slow + d_pam * (1.0f - decay_dan_slow);
        d_ppl1_slow = d_ppl1_slow * decay_dan_slow + d_ppl1 * (1.0f - decay_dan_slow);

        // 7. Zero-backprop keyed KC->MBON plasticity (EGHH v1.0 exact equations!)
        if (do_plasticity && gate_mode != GateMode::Frozen && (d_pam + d_ppl1) > 1e-6f) {
            float g_val_lane = 0.0f;
            if (gate_mode == GateMode::GlobalValencePE) {
                float r_p = 0.0f, r_l = 0.0f;
                for (int32_t m : c.mbon_pam_idx) r_p += r_fast_mbon[m];
                for (int32_t m : c.mbon_ppl1_idx) r_l += r_fast_mbon[m];
                r_p /= std::max(1.0f, float(c.mbon_pam_idx.size()));
                r_l /= std::max(1.0f, float(c.mbon_ppl1_idx.size()));
                float v_live = (r_l - r_p) / (r_l + r_p + 1.0f);
                float t_sign = (d_pam >= d_ppl1) ? 1.0f : -1.0f;
                float surp = std::fabs(t_sign - std::tanh(2.0f * v_live));
                g_val_lane = ((d_pam + d_ppl1) > 0.05f) ? (1.0f / (1.0f + std::exp(-k_pe * (surp - pe_thresh)))) : 0.0f;
            }
            float dp_burst = std::max(0.0f, d_pam - 0.8f * d_pam_slow);
            float dl_burst = std::max(0.0f, d_ppl1 - 0.8f * d_ppl1_slow);
            bool pam_b = dp_burst > dan_burst_thresh;
            bool ppl1_b = dl_burst > dan_burst_thresh;
            bool pam_dom_b = dp_burst >= dl_burst;

            // Compute per-MBON gate [only 91 MBONs!]
            float g_sum = 0.0f;
            for (int32_t m : mbon_all_idx) {
                float gm = 1.0f;
                if (gate_mode != GateMode::NoGate) {
                    float rf = r_fast_mbon[m], rp = r_pred_mbon[m];
                    float surp_loc = std::fabs(rf - rp) / (rp + r_eps);
                    float g_loc = 1.0f / (1.0f + std::exp(-k_pe * (surp_loc - pe_thresh)));
                    gm = g_loc;
                    if (gate_mode == GateMode::GlobalValencePE) {
                        gm = std::max(g_loc, g_val_lane);
                    } else if (gate_mode == GateMode::LocalMbonPE && (pam_b || ppl1_b)) {
                        float a = rf / (rf + local_mbon_r_half);
                        bool is_p = (is_keyed_mbon[m] == 1);
                        float mis = is_p ? (pam_dom_b ? 2.0f * a : 2.0f * (1.0f - a))
                                         : (pam_dom_b ? 2.0f * (1.0f - a) : 2.0f * a);
                        float g_mis = 1.0f / (1.0f + std::exp(-k_pe * (mis - pe_thresh)));
                        gm = std::max(g_loc, g_mis);
                    }
                }
                g_sum += gm;
                float step_scl = eta * dt * gm;
                bool is_p = (is_keyed_mbon[m] == 1);
                bool is_l = (is_keyed_mbon[m] == 2);
                float ltd_d = is_p ? d_pam : (is_l ? d_ppl1 : 0.0f);
                float rec_d = is_p ? d_ppl1 : (is_l ? d_pam : 0.0f);
                for (uint32_t e : mbon_in_edges[m]) {
                    float ek = e_kc[c.pl_pre[e]];
                    if (ek < 1e-4f) continue;
                    float old_w = w_plastic[e];
                    float wa = std::fabs(old_w);
                    float wr = std::clamp(wa / w_max[e], 0.0f, 1.0f);
                    float dmag = (-ltd_d * wr + beta_rec * rec_d * (1.0f - wr)) * ek;
                    float new_w = std::max(0.0f, wa + step_scl * dmag) * w_sign[e];
                    float adw = std::fabs(new_w - old_w);
                    if (adw > 1e-5f) {
                        dw_accum += adw;
                        if (collect_visual && rewired_accum.size() < 120 && adw > 4e-5f) {
                            rewired_accum.push_back({c.pl_pre[e], m, uint8_t(is_p ? 1 : 2)});
                        }
                    }
                    w_plastic[e] = new_w;
                }
            }
            if (!mbon_all_idx.empty()) {
                sum_gate_mbon += g_sum / float(mbon_all_idx.size());
                ++cnt_gate_samples;
            }
        }

        // 8. Soft separate E/I normalization every 10 ms (100 steps)
        ++step_idx;
        if (do_plasticity && (step_idx % 100) == 0) soft_normalize_ei();

        delay_ptr = (delay_ptr + 1) % delay_steps;
    }
};

// Simple JSON float/string extractors for incoming WebSocket commands
bool parse_json_str(const std::string& s, const std::string& key, std::string& out) {
    std::string k = "\"" + key + "\"";
    auto p = s.find(k);
    if (p == std::string::npos) return false;
    p = s.find(':', p + k.size());
    if (p == std::string::npos) return false;
    p = s.find('"', p + 1);
    if (p == std::string::npos) return false;
    auto q = s.find('"', p + 1);
    if (q == std::string::npos) return false;
    out = s.substr(p + 1, q - p - 1);
    return true;
}

bool parse_json_num(const std::string& s, const std::string& key, double& out) {
    std::string k = "\"" + key + "\"";
    auto p = s.find(k);
    if (p == std::string::npos) return false;
    p = s.find(':', p + k.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t')) ++p;
    char* end = nullptr;
    out = std::strtod(s.c_str() + p, &end);
    return end != (s.c_str() + p);
}

std::string mime_type(const std::string& path) {
    auto dot = path.rfind('.');
    if (dot == std::string::npos) return "application/octet-stream";
    std::string ext = path.substr(dot);
    if (ext == ".html") return "text/html; charset=utf-8";
    if (ext == ".js")   return "application/javascript; charset=utf-8";
    if (ext == ".css")  return "text/css; charset=utf-8";
    if (ext == ".json") return "application/json; charset=utf-8";
    if (ext == ".png")  return "image/png";
    if (ext == ".svg")  return "image/svg+xml";
    if (ext == ".glb")  return "model/gltf-binary";
    if (ext == ".bin")  return "application/octet-stream";
    if (ext == ".ico")  return "image/x-icon";
    return "application/octet-stream";
}

void send_all(SOCKET sock, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        int r = send(sock, data + sent, static_cast<int>(len - sent), 0);
        if (r <= 0) break;
        sent += r;
    }
}

void ws_send_text(SOCKET sock, const std::string& text) {
    std::vector<uint8_t> frame;
    frame.push_back(0x81); // FIN + text
    size_t n = text.size();
    if (n <= 125) {
        frame.push_back(uint8_t(n));
    } else if (n <= 65535) {
        frame.push_back(126);
        frame.push_back(uint8_t((n >> 8) & 0xFF));
        frame.push_back(uint8_t(n & 0xFF));
    } else {
        frame.push_back(127);
        for (int i = 7; i >= 0; --i) frame.push_back(uint8_t((uint64_t(n) >> (i * 8)) & 0xFF));
    }
    frame.insert(frame.end(), text.begin(), text.end());
    send_all(sock, reinterpret_cast<const char*>(frame.data()), frame.size());
}

void run_benchmark(const Connectome& conn) {
    EventDrivenBrain brain(conn);
    std::cout << "=== GATE 2: C++17 Event-Driven Whole-Brain Benchmark (FlyWire v783) ===\n";
    std::cout << "N=" << conn.n_neurons << " | E_static=" << conn.n_static_edges
              << " | E_plastic=" << conn.n_plastic_edges << "\n";

    auto run_probe = [&](const char* label, const std::vector<PoiInput>& poi, float dur_ms) {
        brain.reset_activity_only();
        int steps = int(std::round(dur_ms / brain.dt));
        auto t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < steps; ++s) brain.step(poi, false, false);
        double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        float sec = dur_ms / 1000.0f;
        int n_kc_act = 0;
        for (int32_t k : conn.kc_idx) n_kc_act += brain.kc_fired_win[k];
        float mn9 = brain.cnt_mn9 / sec;
        float dl = brain.cnt_dna02_l / sec;
        float dr = brain.cnt_dna02_r / sec;
        std::printf("  %-22s | wall=%6.3fs | %7.1f sim_ms/s (%.2fx RT) | MN9=%5.1f Hz | DNa02 L/R=%5.1f/%5.1f (L-R=%+5.1f) | KC_act=%d\n",
                    label, wall, dur_ms / std::max(1e-6, wall), (dur_ms / 1000.0) / std::max(1e-6, wall),
                    mn9, dl, dr, dl - dr, n_kc_act);
        return mn9;
    };

    std::vector<PoiInput> p_sugar, p_both, p_lh1;
    for (int32_t i : conn.sugar_grn_idx) p_sugar.push_back({i, 200.0f});
    p_both = p_sugar;
    for (int32_t i : conn.bitter_grn_idx) p_both.push_back({i, 200.0f});
    for (int32_t i : conn.lh1_l_idx) p_lh1.push_back({i, 150.0f});
    for (int32_t i : conn.lh1_r_idx) p_lh1.push_back({i, 30.0f});

    float s_mn9 = run_probe("Sugar 200Hz (1s)", p_sugar, 1000.0f);
    float b_mn9 = run_probe("Sugar+Bitter (1s)", p_both, 1000.0f);
    run_probe("LH_Odor1 150L/30R (1s)", p_lh1, 1000.0f);
    std::vector<PoiInput> p_groom;
    for (int32_t i : conn.jo_ce_idx) p_groom.push_back({i, 200.0f});
    {
        brain.reset_activity_only();
        auto t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < 10000; ++s) brain.step(p_groom, false, false);
        double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        float ghz = brain.cnt_groom_dn / std::max(1.0f, float(conn.groom_dn_idx.size()));
        std::printf("  %-22s | wall=%6.3fs | %7.1f sim_ms/s (%.2fx RT) | DNx01/02 groom=%5.1f Hz\n",
                    "JO-C/E 200Hz (1s)", wall, 1000.0 / std::max(1e-6, wall), 1.0 / std::max(1e-6, wall), ghz);
    }
    float supp = (s_mn9 > 1e-3f) ? (1.0f - b_mn9 / s_mn9) * 100.0f : 0.0f;
    std::printf("  Bitter Suppression = %.1f%% | Gate 2 Parity: %s\n",
                supp, (s_mn9 >= 50.0f && supp >= 85.0f) ? "PASS" : "CHECK");
}

} // namespace

int main(int argc, char** argv) {
    std::string conn_path = "demo/assets/v783_connectome.bin";
    std::string web_root = "demo/web";
    std::string assets_root = "demo/assets";
    int port = 8769;
    bool benchmark = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--benchmark") benchmark = true;
        else if (a == "--connectome" && i + 1 < argc) conn_path = argv[++i];
        else if (a == "--web" && i + 1 < argc) web_root = argv[++i];
        else if (a == "--assets" && i + 1 < argc) assets_root = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
    }

    Connectome conn;
    auto t0 = std::chrono::steady_clock::now();
    if (!conn.load(conn_path)) {
        std::cerr << "[ERROR] Failed to load connectome binary: " << conn_path << "\n";
        return 1;
    }
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[OK] Loaded FlyWire v783 (" << conn.n_neurons << " neurons, "
              << conn.n_static_edges << " static, " << conn.n_plastic_edges
              << " plastic) in " << load_s << " s\n";

    if (benchmark) {
        run_benchmark(conn);
        return 0;
    }

    // Initialize WinSock2 HTTP + WebSocket server
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::cerr << "[ERROR] WSAStartup failed\n";
        return 1;
    }

    EventDrivenBrain brain(conn);
    std::mutex state_mtx;
    FlyState state;
    std::vector<SOCKET> ws_clients;
    std::mutex ws_mtx;
    std::atomic<bool> running{true};

    // Background simulation thread (real-time whole-brain + 2D arena loop)
    std::thread sim_thread([&]() {
        std::vector<PoiInput> poi;
        poi.reserve(128);
        const int win_steps = 250; // 25 ms telemetry chunk (twice as smooth!)
        auto last_wall = std::chrono::steady_clock::now();
        while (running) {
            bool paused;
            FlyState snap;
            {
                std::lock_guard<std::mutex> lk(state_mtx);
                paused = state.paused;
                snap = state;
                brain.gate_mode = state.gate_mode;
                brain.jitter_frac = state.jitter_frac;
            }
            if (paused) {
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
                continue;
            }

            brain.reset_window_counters();
            // Sample bilateral antennae positions in arena (2 mm apart in front of head)
            float ant_dx = std::cos(snap.heading) * 2.5f;
            float ant_dy = std::sin(snap.heading) * 2.5f;
            float lat_x = -std::sin(snap.heading) * 1.5f;
            float lat_y = std::cos(snap.heading) * 1.5f;
            float lx = snap.x + ant_dx + lat_x, ly = snap.y + ant_dy + lat_y;
            float rx = snap.x + ant_dx - lat_x, ry = snap.y + ant_dy - lat_y;

            auto plume = [](float px, float py, float ox, float oy, float sigma = 22.0f) -> float {
                float dx = px - ox, dy = py - oy;
                return std::exp(-(dx * dx + dy * dy) / (2.0f * sigma * sigma));
            };
            float c1_l = plume(lx, ly, snap.lh1_x, snap.lh1_y);
            float c1_r = plume(rx, ry, snap.lh1_x, snap.lh1_y);
            float c2_l = plume(lx, ly, snap.lh2_x, snap.lh2_y);
            float c2_r = plume(rx, ry, snap.lh2_x, snap.lh2_y);
            // Residual odor floor during phasic post-contact consolidation burst so KC eligibility overlaps DAN!
            if (snap.bitter_burst_ms > 0.0f) {
                if (snap.bitter_odor_id == 1) { c1_l = std::max(c1_l, 0.42f); c1_r = std::max(c1_r, 0.42f); }
                else if (snap.bitter_odor_id == 2) { c2_l = std::max(c2_l, 0.42f); c2_r = std::max(c2_r, 0.42f); }
            }
            if (snap.sugar_burst_ms > 0.0f) {
                if (snap.sugar_odor_id == 1) { c1_l = std::max(c1_l, 0.42f); c1_r = std::max(c1_r, 0.42f); }
                else if (snap.sugar_odor_id == 2) { c2_l = std::max(c2_l, 0.42f); c2_r = std::max(c2_r, 0.42f); }
            }
            float mouth_x = snap.x + std::cos(snap.heading) * 3.0f;
            float mouth_y = snap.y + std::sin(snap.heading) * 3.0f;
            float& rew_x = snap.swapped ? snap.lh2_x : snap.lh1_x;
            float& rew_y = snap.swapped ? snap.lh2_y : snap.lh1_y;
            float pun_x = snap.swapped ? snap.lh1_x : snap.lh2_x;
            float pun_y = snap.swapped ? snap.lh1_y : snap.lh2_y;
            float dist_rew = std::hypot(mouth_x - rew_x, mouth_y - rew_y);
            float dist_pun = std::hypot(mouth_x - pun_x, mouth_y - pun_y);

            poi.clear();
            auto push_arr = [&](const std::vector<int32_t>& ids, float hz) {
                if (hz > 0.5f) for (int32_t id : ids) poi.push_back({id, hz});
            };
            bool has_sugar_drop = snap.sugar_vol > 0.001f;
            bool in_sugar_core = snap.alive && has_sugar_drop && !snap.flying && (dist_rew < 5.0f);
            bool in_bitter_core = snap.alive && !snap.flying && (dist_pun < 5.8f);

            if (snap.alive) {
                float base_odor = 12.0f;
                float gain_odor = 165.0f;
                float s1_scale = (!snap.swapped && !has_sugar_drop && snap.sugar_burst_ms <= 0.0f) ? 0.05f : 1.0f;
                float s2_scale = (snap.swapped && !has_sugar_drop && snap.sugar_burst_ms <= 0.0f) ? 0.05f : 1.0f;
                push_arr(conn.lh1_l_idx, (base_odor + gain_odor * c1_l) * s1_scale);
                push_arr(conn.lh1_r_idx, (base_odor + gain_odor * c1_r) * s1_scale);
                push_arr(conn.lh2_l_idx, (base_odor + gain_odor * c2_l) * s2_scale);
                push_arr(conn.lh2_r_idx, (base_odor + gain_odor * c2_r) * s2_scale);

                if (snap.wash_active) {
                    push_arr(conn.blended_dist_idx, 130.0f);
                    push_arr(conn.ppl1_dan_idx, 35.0f); // tonic wash noise mimicking Block 2
                }

                // Reward / punishment delivery from consumable droplet, 2s lab probe, or phasic consolidation burst
                bool give_sugar = (snap.reflex_mode == 1 || snap.reflex_mode == 3) || in_sugar_core || (snap.sugar_burst_ms > 0.0f);
                bool give_bitter = (snap.reflex_mode == 2 || snap.reflex_mode == 3) || in_bitter_core || (snap.bitter_burst_ms > 0.0f);
                if (give_sugar) {
                    if ((snap.reflex_mode == 1 || snap.reflex_mode == 3) || in_sugar_core)
                        push_arr(conn.sugar_grn_idx, 200.0f);
                    push_arr(conn.pam_dan_idx, in_sugar_core ? 120.0f : 115.0f);
                }
                if (give_bitter) {
                    if ((snap.reflex_mode == 2 || snap.reflex_mode == 3) || in_bitter_core)
                        push_arr(conn.bitter_grn_idx, 200.0f);
                    push_arr(conn.ppl1_dan_idx, in_bitter_core ? 125.0f : 120.0f);
                }
                // v2.1 Real ethology circuit stimulation inside the 138,639-neuron connectome!
                if (snap.behavior == "groom_head" || snap.behavior == "groom_wings") {
                    push_arr(conn.jo_ce_idx, 180.0f);
                } else if (snap.behavior == "retreat") {
                    push_arr(conn.mdn_idx, 180.0f);
                } else if (snap.gf_burst_ms > 0.0f) {
                    push_arr(conn.gf_idx, 220.0f);
                } else if (snap.behavior == "walk") {
                    push_arr(conn.p9_idx, 110.0f);
                }
            }
            // When !alive: zero sensory drives so all 138,639 neurons decay to true 0.0 Hz flatline!

            for (int s = 0; s < win_steps; ++s) {
                brain.step(poi, snap.alive, (s % 5) == 0);
            }

            auto now_wall = std::chrono::steady_clock::now();
            float dt_wall = static_cast<float>(std::chrono::duration<double>(now_wall - last_wall).count());
            last_wall = now_wall;

            float win_ms = win_steps * brain.dt;
            float win_s = win_ms / 1000.0f;
            float mn9 = brain.cnt_mn9 / win_s;
            float dl = brain.cnt_dna02_l / win_s;
            float dr = brain.cnt_dna02_r / win_s;
            float sp_hz = brain.cnt_speed_dn / (win_s * std::max(1.0f, float(conn.speed_dn_idx.size())));
            float pam_hz = brain.cnt_pam_dan / (win_s * std::max(1.0f, float(conn.pam_dan_idx.size())));
            float ppl1_hz = brain.cnt_ppl1_dan / (win_s * std::max(1.0f, float(conn.ppl1_dan_idx.size())));
            float mp_hz = brain.cnt_mbon_pam / (win_s * std::max(1.0f, float(conn.mbon_pam_idx.size())));
            float ml_hz = brain.cnt_mbon_ppl1 / (win_s * std::max(1.0f, float(conn.mbon_ppl1_idx.size())));
            int kc_act = 0;
            for (int32_t k : conn.kc_idx) kc_act += brain.kc_fired_win[k];
            float drift = brain.compute_rel_drift();
            float mean_g = (brain.cnt_gate_samples > 0) ? (brain.sum_gate_mbon / brain.cnt_gate_samples) : 0.0f;
            float dw_val = brain.dw_accum;
            float gr_hz = brain.cnt_groom_dn / (win_s * std::max(1.0f, float(conn.groom_dn_idx.size())));
            float md_hz = brain.cnt_mdn / (win_s * std::max(1.0f, float(conn.mdn_idx.size())));
            float cur_mem1 = 0.0f, cur_mem2 = 0.0f;
            brain.compute_odor_memory(cur_mem1, cur_mem2);

            // Closed-loop steering: innate LHPV10b1->DNa02 + LEARNED MBON opponent steering + weak-odor casting
            float bias_hz = 17.25f * std::max(c1_l, c1_r) + 7.88f * std::max(c2_l, c2_r);
            float steer_innate = ((dl - dr) - bias_hz) / 40.0f * 1.0f;
            float steer_mbon = (cur_mem1 * (c1_l - c1_r) + cur_mem2 * (c2_l - c2_r)) * 28.0f;
            float odor_peak_all = std::max(std::max(c1_l, c1_r), std::max(c2_l, c2_r));
            float sim_dt_s = win_s;
            float cast_turn = 0.0f;
            float turn_rate = std::clamp(steer_innate + steer_mbon, -1.6f, 1.6f);

            auto launch_flight = [&](FlyState& st, float tx, float ty, float dur_ms, float peak_mm) {
                st.flying = true;
                st.flight_ms = 0.0f;
                st.flight_dur_ms = dur_ms;
                st.flight_peak_mm = peak_mm;
                float dx = tx - st.x, dy = ty - st.y;
                float d = std::max(1.0f, std::hypot(dx, dy));
                float travel = std::clamp(d, 20.0f, 44.0f);
                st.flight_vx = (dx / d) * travel / (dur_ms / 1000.0f);
                st.flight_vy = (dy / d) * travel / (dur_ms / 1000.0f);
                st.heading = std::atan2(dy, dx);
                st.flight_cooldown_ms = 4200.0f;
            };

            auto spawn_sugar = [&](FlyState& st) {
                for (int tries = 0; tries < 24; ++tries) {
                    float ang = brain.rng.uniform01() * 2.0f * kPi;
                    float rad = 18.0f + brain.rng.uniform01() * 32.0f;
                    float nx = std::cos(ang) * rad;
                    float ny = std::sin(ang) * rad;
                    float d_fly = std::hypot(nx - st.x, ny - st.y);
                    float px = st.swapped ? st.lh1_x : st.lh2_x;
                    float py = st.swapped ? st.lh1_y : st.lh2_y;
                    if (d_fly >= 24.0f && std::hypot(nx - px, ny - py) >= 26.0f) {
                        if (st.swapped) { st.lh2_x = nx; st.lh2_y = ny; }
                        else            { st.lh1_x = nx; st.lh1_y = ny; }
                        break;
                    }
                }
                st.sugar_vol = 1.0f;
                st.respawn_timer_ms = 0.0f;
            };

            std::string json_msg;
            {
                std::lock_guard<std::mutex> lk(state_mtx);
                float wall_ms = std::min(dt_wall * 1000.0f, 250.0f);
                if (state.wash_active) {
                    state.wash_remaining_ms -= wall_ms;
                    if (state.wash_remaining_ms <= 0.0f) {
                        state.wash_active = false;
                        state.wash_remaining_ms = 0.0f;
                    }
                }
                // Trigger dust-cleaning antennal groom right after a 5s wash ends!
                if (state.prev_wash && !state.wash_active && state.alive && !state.flying) {
                    state.behavior = "groom_head";
                    state.groom_timer_ms = 2400.0f;
                }
                state.prev_wash = state.wash_active;
                if (state.gf_burst_ms > 0.0f) state.gf_burst_ms = std::max(0.0f, state.gf_burst_ms - wall_ms);
                if (state.bitter_burst_ms > 0.0f) state.bitter_burst_ms = std::max(0.0f, state.bitter_burst_ms - wall_ms);
                if (state.sugar_burst_ms > 0.0f) state.sugar_burst_ms = std::max(0.0f, state.sugar_burst_ms - wall_ms);
                state.cast_phase += sim_dt_s * 1.9f;
                cast_turn = (odor_peak_all < 0.25f) ? (std::sin(state.cast_phase) * 0.45f * (1.0f - odor_peak_all / 0.25f)) : 0.0f;
                turn_rate = std::clamp(steer_innate + steer_mbon + cast_turn, -1.6f, 1.6f);
                state.mem1 = cur_mem1;
                state.mem2 = cur_mem2;
                if (state.reflex_mode != 0 && state.reflex_timer_ms > 0.0f) {
                    state.reflex_timer_ms -= wall_ms;
                    if (state.reflex_timer_ms <= 0.0f) {
                        state.reflex_mode = 0;
                        state.reflex_timer_ms = 0.0f;
                    }
                }
                state.flight_cooldown_ms = std::max(0.0f, state.flight_cooldown_ms - win_ms);
                state.bitter_cooldown_ms = std::max(0.0f, state.bitter_cooldown_ms - win_ms);

                if (state.alive) {
                    // Recompute contact from live locked state so moved/respawned/swapped drops can never be eaten remotely!
                    float cur_mx = state.x + std::cos(state.heading) * 3.0f;
                    float cur_my = state.y + std::sin(state.heading) * 3.0f;
                    float cur_rx = state.swapped ? state.lh2_x : state.lh1_x;
                    float cur_ry = state.swapped ? state.lh2_y : state.lh1_y;
                    float cur_px = state.swapped ? state.lh1_x : state.lh2_x;
                    float cur_py = state.swapped ? state.lh1_y : state.lh2_y;
                    bool cur_in_sugar = (state.sugar_vol > 0.001f) && !state.flying &&
                                        (std::hypot(cur_mx - cur_rx, cur_my - cur_ry) < 5.0f);
                    bool cur_in_bitter = !state.flying &&
                                         (std::hypot(cur_mx - cur_px, cur_my - cur_py) < 5.8f);

                    state.survival_sec += sim_dt_s;
                    // Droplet respawn countdown after being eaten
                    if (state.sugar_vol <= 0.001f) {
                        state.respawn_timer_ms -= win_ms;
                        if (state.respawn_timer_ms <= 0.0f) spawn_sugar(state);
                    }

                    // Poison damage when touching Bitter AND MN9_L fails to suppress (e.g. ±30% jitter cliff!)
                    if (cur_in_bitter) {
                        state.bitter_burst_ms = 1500.0f;
                        state.bitter_odor_id = state.swapped ? 1 : 2;
                        if (mn9 > 25.0f) {
                            state.health = std::max(0.0f, state.health - 0.16f * sim_dt_s);
                        } else {
                            // Tiny contact irritation only if repeatedly standing on poison
                            state.health = std::max(0.0f, state.health - 0.015f * sim_dt_s);
                        }
                        if (state.bitter_cooldown_ms <= 0.0f && !state.flying && state.behavior != "retreat") {
                            // Real Drosophila escape sequence: Moonwalker backward retreat -> Giant Fiber flight!
                            state.behavior = "retreat";
                            state.retreat_timer_ms = 550.0f;
                            state.bitter_cooldown_ms = 2600.0f;
                        }
                    } else if (state.energy > 0.25f) {
                        // Gentle natural recovery away from poison
                        state.health = std::min(1.0f, state.health + 0.008f * sim_dt_s);
                    }

                    if (state.flying) {
                        state.feeding = false;
                        state.behavior = "flight";
                        state.flight_ms += win_ms;
                        float u = std::clamp(state.flight_ms / std::max(100.0f, state.flight_dur_ms), 0.0f, 1.0f);
                        state.z = state.flight_peak_mm * std::sin(kPi * u);
                        state.x += state.flight_vx * sim_dt_s;
                        state.y += state.flight_vy * sim_dt_s;
                        state.speed = std::hypot(state.flight_vx, state.flight_vy);
                        state.energy = std::max(0.0f, state.energy - 0.032f * sim_dt_s);
                        if (u >= 1.0f) {
                            state.flying = false;
                            state.z = 0.0f;
                            state.flight_ms = 0.0f;
                            state.behavior = "pause";
                            state.bout_timer_ms = 650.0f;
                        }
                    } else if (state.behavior == "retreat") {
                        state.feeding = false;
                        state.retreat_timer_ms -= wall_ms;
                        state.speed = -9.5f;
                        state.x -= std::cos(state.heading) * 9.5f * sim_dt_s;
                        state.y -= std::sin(state.heading) * 9.5f * sim_dt_s;
                        if (state.retreat_timer_ms <= 0.0f) {
                            // Fire Giant Fiber (DNp01) takeoff burst & leap away from Bitter!
                            float bx = state.swapped ? state.lh1_x : state.lh2_x;
                            float by = state.swapped ? state.lh1_y : state.lh2_y;
                            float ax = state.x - bx, ay = state.y - by;
                            float ad = std::max(1.0f, std::hypot(ax, ay));
                            state.gf_burst_ms = 260.0f;
                            launch_flight(state, state.x + (ax / ad) * 34.0f, state.y + (ay / ad) * 34.0f, 1050.0f, 16.0f);
                            state.behavior = "flight";
                        }
                    } else if (state.behavior == "groom_head" || state.behavior == "groom_wings") {
                        state.feeding = false;
                        state.speed = 0.0f;
                        state.groom_timer_ms -= wall_ms;
                        if (state.groom_timer_ms <= 0.0f) {
                            state.behavior = "walk";
                            state.bout_timer_ms = 1100.0f + brain.rng.uniform01() * 800.0f;
                        }
                    } else if (cur_in_sugar) {
                        // Realistic Drosophila feeding arrest: halt, extend proboscis, drink droplet down!
                        state.feeding = true;
                        state.behavior = "feed";
                        state.speed = 0.0f;
                        state.sugar_vol = std::max(0.0f, state.sugar_vol - 0.56f * sim_dt_s);
                        state.energy = std::min(1.0f, state.energy + 0.24f * sim_dt_s);
                        state.sugar_odor_id = state.swapped ? 2 : 1;
                        if (state.sugar_vol <= 0.001f) {
                            state.meals_eaten += 1;
                            state.energy = std::min(1.0f, state.energy + 0.22f);
                            state.feeding = false;
                            state.respawn_timer_ms = 900.0f;
                            state.sugar_burst_ms = 900.0f;
                            // Authentic post-meal grooming (55% face/antennae, 45% wings/abdomen)!
                            state.behavior = (brain.rng.uniform01() < 0.55f) ? "groom_head" : "groom_wings";
                            state.groom_timer_ms = 2300.0f;
                        }
                    } else {
                        state.feeding = false;
                        // Hungry exploratory search hop when odor is weak (zero GPS targeting!)
                        float odor_peak = std::max(std::max(c1_l, c1_r), std::max(c2_l, c2_r));
                        if (state.energy < 0.45f && odor_peak < 0.22f && state.flight_cooldown_ms <= 0.0f) {
                            float wall_rad = std::hypot(state.x, state.y);
                            float base_ang = (wall_rad > 42.0f) ? std::atan2(-state.y, -state.x) : state.heading;
                            float hop_ang = base_ang + brain.rng.uniform_sym() * 0.45f;
                            state.gf_burst_ms = 260.0f;
                            launch_flight(state, state.x + std::cos(hop_ang) * 26.0f, state.y + std::sin(hop_ang) * 26.0f, 1200.0f, 14.5f);
                            state.behavior = "flight";
                        } else {
                            // Bursty stop-and-go Drosophila walking (scurry bouts <-> alert pauses / grooming)
                            state.bout_timer_ms -= wall_ms;
                            if (state.bout_timer_ms <= 0.0f) {
                                if (state.behavior == "walk") {
                                    float r_pick = brain.rng.uniform01();
                                    if (r_pick < 0.28f) {
                                        state.behavior = "groom_head";
                                        state.groom_timer_ms = 2000.0f;
                                    } else if (r_pick < 0.44f) {
                                        state.behavior = "groom_wings";
                                        state.groom_timer_ms = 1900.0f;
                                    } else {
                                        state.behavior = "pause";
                                        state.bout_timer_ms = 450.0f + brain.rng.uniform01() * 550.0f;
                                    }
                                } else {
                                    state.behavior = "walk";
                                    state.bout_timer_ms = 900.0f + brain.rng.uniform01() * 1100.0f;
                                }
                            }
                            if (state.behavior == "pause") {
                                state.speed = 0.0f;
                                state.energy = std::max(0.0f, state.energy - 0.006f * sim_dt_s);
                            } else {
                                state.behavior = "walk";
                                float fwd_speed = std::clamp(11.0f + sp_hz * 0.28f, 9.5f, 20.0f);
                                state.heading += turn_rate * sim_dt_s;
                                state.speed = fwd_speed;
                                state.x += std::cos(state.heading) * fwd_speed * sim_dt_s;
                                state.y += std::sin(state.heading) * fwd_speed * sim_dt_s;
                                state.energy = std::max(0.0f, state.energy - 0.015f * sim_dt_s);
                            }
                        }
                    }

                    // Petri dish wall reflection (R = 60 mm)
                    float rad = std::hypot(state.x, state.y);
                    if (rad > 60.0f) {
                        float nx = state.x / rad, ny = state.y / rad;
                        state.x = nx * 59.0f;
                        state.y = ny * 59.0f;
                        state.heading = std::atan2(-ny, -nx) + brain.rng.uniform_sym() * 0.45f;
                        if (state.flying) {
                            state.flight_vx = -state.flight_vx * 0.5f;
                            state.flight_vy = -state.flight_vy * 0.5f;
                        }
                    }

                    // Death checks
                    if (state.health <= 0.0001f) {
                        state.alive = false; state.death_cause = "poison"; state.behavior = "dead";
                        state.flying = false; state.feeding = false; state.z = 0.0f; state.speed = 0.0f;
                    } else if (state.energy <= 0.0001f) {
                        state.alive = false; state.death_cause = "starvation"; state.behavior = "dead";
                        state.flying = false; state.feeding = false; state.z = 0.0f; state.speed = 0.0f;
                    }
                } else {
                    state.behavior = "dead";
                    state.speed = 0.0f;
                    state.z = 0.0f;
                }

                state.groom_hz = gr_hz;
                state.mdn_hz = md_hz;

                state.proboscis = state.alive ? std::clamp(mn9 / 70.0f, 0.0f, 1.0f) : 0.0f;
                state.mn9_rate_hz = mn9;
                state.dna02_l_hz = dl;
                state.dna02_r_hz = dr;
                state.pam_dan_hz = pam_hz;
                state.ppl1_dan_hz = ppl1_hz;
                state.mbon_pam_hz = mp_hz;
                state.mbon_ppl1_hz = ml_hz;
                state.valence = (ml_hz - mp_hz) / (ml_hz + mp_hz + 1.0f);
                state.mean_gate = mean_g;
                state.rel_drift = drift;
                state.dw_activity = dw_val;
                state.sim_ms += win_ms;
                state.realtime_ratio = win_s / std::max(1e-4f, dt_wall);
                state.active_kc_count = kc_act;

                std::ostringstream os;
                os << "{\"type\":\"tick\""
                   << ",\"x\":" << state.x << ",\"y\":" << state.y << ",\"z\":" << state.z
                   << ",\"heading\":" << state.heading << ",\"speed\":" << state.speed
                   << ",\"proboscis\":" << state.proboscis
                   << ",\"lh1\":[" << state.lh1_x << "," << state.lh1_y << "]"
                   << ",\"lh2\":[" << state.lh2_x << "," << state.lh2_y << "]"
                   << ",\"swapped\":" << (state.swapped ? "true" : "false")
                   << ",\"wash\":" << (state.wash_active ? "true" : "false")
                   << ",\"wash_ms\":" << state.wash_remaining_ms
                   << ",\"reflex\":" << state.reflex_mode
                   << ",\"sugar_vol\":" << state.sugar_vol
                   << ",\"meals\":" << state.meals_eaten
                   << ",\"feeding\":" << (state.feeding ? "true" : "false")
                   << ",\"flying\":" << (state.flying ? "true" : "false")
                   << ",\"behavior\":\"" << state.behavior << "\""
                   << ",\"groom_hz\":" << state.groom_hz
                   << ",\"mdn_hz\":" << state.mdn_hz
                   << ",\"energy\":" << state.energy
                   << ",\"health\":" << state.health
                   << ",\"alive\":" << (state.alive ? "true" : "false")
                   << ",\"cause\":\"" << state.death_cause << "\""
                   << ",\"surv_s\":" << state.survival_sec
                   << ",\"dw\":" << state.dw_activity
                   << ",\"mem1\":" << state.mem1
                   << ",\"mem2\":" << state.mem2
                   << ",\"mn9\":" << mn9 << ",\"dnaL\":" << dl << ",\"dnaR\":" << dr
                   << ",\"pam\":" << pam_hz << ",\"ppl1\":" << ppl1_hz
                   << ",\"mbonP\":" << mp_hz << ",\"mbonL\":" << ml_hz
                   << ",\"val\":" << state.valence << ",\"gate\":" << mean_g
                   << ",\"drift\":" << drift << ",\"kc\":" << kc_act
                   << ",\"sim_ms\":" << state.sim_ms << ",\"rt\":" << state.realtime_ratio
                   << ",\"jitter\":" << state.jitter_frac
                   << ",\"rewired\":[";
                for (size_t i = 0; i < brain.rewired_accum.size(); ++i) {
                    if (i) os << ',';
                    os << '[' << brain.rewired_accum[i].pre << ',' << brain.rewired_accum[i].post << ',' << int(brain.rewired_accum[i].cls) << ']';
                }
                os << "],\"spikes\":[";
                size_t cap = std::min<size_t>(brain.spike_accum.size(), 900);
                for (size_t i = 0; i < cap; ++i) {
                    if (i) os << ',';
                    os << brain.spike_accum[i];
                }
                os << "]}";
                json_msg = os.str();
            }

            // Broadcast to all connected WebSocket clients
            std::lock_guard<std::mutex> lk(ws_mtx);
            for (auto it = ws_clients.begin(); it != ws_clients.end();) {
                ws_send_text(*it, json_msg);
                int err = 0; int len = sizeof(err);
                if (getsockopt(*it, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&err), &len) != 0 || err != 0) {
                    closesocket(*it);
                    it = ws_clients.erase(it);
                } else {
                    ++it;
                }
            }
        }
    });

    // Listen on 127.0.0.1:port
    SOCKET listen_sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    int opt = 1;
    setsockopt(listen_sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<u_short>(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(listen_sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || listen(listen_sock, 16) != 0) {
        std::cerr << "[ERROR] Failed to bind port " << port << "\n";
        running = false;
        sim_thread.join();
        return 1;
    }

    std::cout << "[READY] Window Into the Mind running at http://127.0.0.1:" << port << "/\n";
    while (running) {
        SOCKET client = accept(listen_sock, nullptr, nullptr);
        if (client == INVALID_SOCKET) continue;
        std::thread([&, client]() {
            char buf[8192];
            int n = recv(client, buf, sizeof(buf) - 1, 0);
            if (n <= 0) { closesocket(client); return; }
            buf[n] = '\0';
            std::string req(buf, n);

            // WebSocket upgrade on /ws
            if (req.find("GET /ws ") == 0 && req.find("Upgrade: websocket") != std::string::npos) {
                auto kp = req.find("Sec-WebSocket-Key:");
                if (kp == std::string::npos) { closesocket(client); return; }
                kp += 18;
                while (kp < req.size() && req[kp] == ' ') ++kp;
                auto ke = req.find("\r\n", kp);
                std::string key = req.substr(kp, ke - kp);
                std::string accept = sha1_base64(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11");
                std::string resp =
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    "Sec-WebSocket-Accept: " + accept + "\r\n\r\n";
                send_all(client, resp.data(), resp.size());
                {
                    std::lock_guard<std::mutex> lk(ws_mtx);
                    ws_clients.push_back(client);
                }
                // Read incoming WS command frames
                std::vector<uint8_t> rbuf(4096);
                while (true) {
                    int rn = recv(client, reinterpret_cast<char*>(rbuf.data()), static_cast<int>(rbuf.size()), 0);
                    if (rn <= 0) break;
                    uint8_t opcode = rbuf[0] & 0x0F;
                    if (opcode == 0x8) break; // close
                    if (opcode != 0x1 || rn < 6) continue;
                    bool masked = (rbuf[1] & 0x80) != 0;
                    uint64_t plen = rbuf[1] & 0x7F;
                    size_t off = 2;
                    if (plen == 126 && rn >= 8) { plen = (uint64_t(rbuf[2]) << 8) | rbuf[3]; off = 4; }
                    if (masked && off + 4 + plen <= static_cast<size_t>(rn)) {
                        std::string payload(plen, '\0');
                        for (size_t i = 0; i < plen; ++i) payload[i] = char(rbuf[off + 4 + i] ^ rbuf[off + (i % 4)]);
                        std::string cmd;
                        if (parse_json_str(payload, "cmd", cmd)) {
                            std::lock_guard<std::mutex> lk(state_mtx);
                            if (cmd == "set_gate") {
                                std::string m;
                                if (parse_json_str(payload, "mode", m)) {
                                    if (m == "local") state.gate_mode = GateMode::LocalMbonPE;
                                    else if (m == "global") state.gate_mode = GateMode::GlobalValencePE;
                                    else if (m == "nogate") state.gate_mode = GateMode::NoGate;
                                    else if (m == "frozen") state.gate_mode = GateMode::Frozen;
                                }
                            } else if (cmd == "set_jitter") {
                                double j = 0.0;
                                if (parse_json_num(payload, "value", j)) state.jitter_frac = float(std::clamp(j, 0.0, 0.5));
                            } else if (cmd == "swap_rules") {
                                state.swapped = !state.swapped;
                            } else if (cmd == "trigger_wash") {
                                if (state.wash_active) {
                                    state.wash_active = false;
                                    state.wash_remaining_ms = 0.0f;
                                } else {
                                    state.wash_active = true;
                                    state.wash_remaining_ms = 5000.0f;
                                }
                            } else if (cmd == "set_reflex") {
                                double m = 0.0;
                                if (parse_json_num(payload, "mode", m)) {
                                    int nm = int(m);
                                    if (state.reflex_mode == nm && nm != 0) {
                                        state.reflex_mode = 0;
                                        state.reflex_timer_ms = 0.0f;
                                    } else {
                                        state.reflex_mode = nm;
                                        state.reflex_timer_ms = (nm == 0) ? 0.0f : 2000.0f;
                                    }
                                }
                            } else if (cmd == "drop_sugar") {
                                double px = state.x + std::cos(state.heading) * 28.0f;
                                double py = state.y + std::sin(state.heading) * 28.0f;
                                parse_json_num(payload, "x", px);
                                parse_json_num(payload, "y", py);
                                float r = std::hypot(float(px), float(py));
                                if (r > 52.0f) { px *= 52.0f / r; py *= 52.0f / r; }
                                if (state.swapped) { state.lh2_x = float(px); state.lh2_y = float(py); }
                                else               { state.lh1_x = float(px); state.lh1_y = float(py); }
                                state.sugar_vol = 1.0f;
                                state.respawn_timer_ms = 0.0f;
                            } else if (cmd == "trigger_groom") {
                                if (state.alive && !state.flying) {
                                    state.behavior = (state.behavior == "groom_head") ? "groom_wings" : "groom_head";
                                    state.groom_timer_ms = 3200.0f;
                                }
                            } else if (cmd == "buzz_flight") {
                                if (state.alive && !state.flying) {
                                    float ang = brain.rng.uniform01() * 2.0f * kPi;
                                    float rad = 12.0f + brain.rng.uniform01() * 32.0f;
                                    state.flying = true;
                                    state.flight_ms = 0.0f;
                                    state.flight_dur_ms = 1150.0f;
                                    state.flight_peak_mm = 16.5f;
                                    float tx = std::cos(ang) * rad, ty = std::sin(ang) * rad;
                                    float dx = tx - state.x, dy = ty - state.y;
                                    float d = std::max(1.0f, std::hypot(dx, dy));
                                    float travel = std::clamp(d, 22.0f, 44.0f);
                                    state.flight_vx = (dx / d) * travel / 1.15f;
                                    state.flight_vy = (dy / d) * travel / 1.15f;
                                    state.heading = std::atan2(dy, dx);
                                }
                            } else if (cmd == "move_plume") {
                                double which = 1, px = 0, py = 0;
                                parse_json_num(payload, "which", which);
                                parse_json_num(payload, "x", px);
                                parse_json_num(payload, "y", py);
                                if (int(which) == 1) { state.lh1_x = float(px); state.lh1_y = float(py); }
                                else { state.lh2_x = float(px); state.lh2_y = float(py); }
                            } else if (cmd == "toggle_pause") {
                                state.paused = !state.paused;
                            } else if (cmd == "reset" || cmd == "revive") {
                                brain.reset_all();
                                state.x = 0; state.y = 0; state.z = 0; state.heading = 0; state.speed = 0;
                                state.swapped = false; state.wash_active = false; state.wash_remaining_ms = 0;
                                state.reflex_mode = 0; state.reflex_timer_ms = 0; state.sim_ms = 0;
                                state.sugar_vol = 1.0f; state.respawn_timer_ms = 0.0f;
                                state.meals_eaten = 0; state.feeding = false;
                                state.energy = 1.0f; state.health = 1.0f;
                                state.alive = true; state.death_cause.clear(); state.survival_sec = 0.0f;
                                state.flying = false; state.flight_ms = 0.0f;
                                state.behavior = "walk"; state.groom_timer_ms = 0.0f; state.retreat_timer_ms = 0.0f;
                                state.gf_burst_ms = 0.0f; state.bout_timer_ms = 1200.0f; state.prev_wash = false;
                                state.bitter_burst_ms = 0.0f; state.bitter_odor_id = 0;
                                state.sugar_burst_ms = 0.0f; state.sugar_odor_id = 0;
                                state.cast_phase = 0.0f; state.mem1 = 0.0f; state.mem2 = 0.0f;
                            }
                        }
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(ws_mtx);
                    ws_clients.erase(std::remove(ws_clients.begin(), ws_clients.end(), client), ws_clients.end());
                }
                closesocket(client);
                return;
            }

            // Static HTTP file serving
            auto sp1 = req.find(' '), sp2 = req.find(' ', sp1 + 1);
            if (sp1 == std::string::npos || sp2 == std::string::npos) { closesocket(client); return; }
            std::string path = req.substr(sp1 + 1, sp2 - sp1 - 1);
            auto qpos = path.find('?');
            if (qpos != std::string::npos) path = path.substr(0, qpos);
            if (path == "/") path = "/index.html";
            if (path.find("..") != std::string::npos) { closesocket(client); return; }

            std::string disk = web_root + path;
            std::ifstream f(disk, std::ios::binary);
            if (!f && path.rfind("/assets/", 0) == 0) {
                disk = assets_root + path.substr(7);
                f.open(disk, std::ios::binary);
            }
            if (!f) {
                std::string nf = "HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\nNot Found";
                send_all(client, nf.data(), nf.size());
                closesocket(client);
                return;
            }
            std::string body((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            std::string hdr =
                "HTTP/1.1 200 OK\r\nContent-Type: " + mime_type(disk) +
                "\r\nContent-Length: " + std::to_string(body.size()) +
                "\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
            send_all(client, hdr.data(), hdr.size());
            send_all(client, body.data(), body.size());
            closesocket(client);
        }).detach();
    }
    return 0;
}
