// src/models/qwen4exp/kernels/fused_gr.cu - see include/basalt/models/qwen4exp/kernels/fused_gr.hpp.
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "smem_opt_in.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <random>
#include <string>
#include <vector>
#include "basalt/log.hpp"

#include "basalt/models/qwen4exp/shape.hpp"

namespace basalt::kernels {
using models::qwen4exp::kFlash;
using models::qwen4exp::kMoe;
using models::qwen4exp::kMoeShape;
using models::qwen4exp::kA3b;
using models::qwen4exp::kA3bShape;
using models::qwen4exp::kShapeCount;
using models::qwen4exp::shape_index;
static_assert(kShapeCount == 3, "each shape has its own copy of this file's code below and a case in each entry point");

// the code once for each shape: Flash-Next's copy is the code it always had, the others have their own widths
#define Q4_NS q4_flash
#define Q4_SHAPE kFlash
#include "fused_gr_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS q4_moe
#define Q4_SHAPE kMoe
#include "fused_gr_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS q4_a3b
#define Q4_SHAPE kA3b
#include "fused_gr_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
// the 2048-wide shape's matrices are the pack's FP8 rows (read by hc_fp8, NInfer's FP8 mix chain)
// or its 8-bit copies (the copy of the body above)
// Adapted from YonVanom/basalt-ada 68e7245c (MIT). Only group rows with the same
// weights and fixed strides. Cross-row aliasing needs the original sequential order.
constexpr int kA3bWindowMaxT = 64;   // the widest window one read takes here (wider: windows of this many tokens)
constexpr int kA3bH = 2048, kA3bHc = 4, kA3bD = kA3bH * kA3bHc;
static bool a3b_window_off() {
    const char* e = std::getenv("BASALT_HC_WINDOW");
    return e != nullptr && e[0] == 't';
}
static bool a3b_window_ok(const FusedGrArgs* a, int n) {
    const FusedGrArgs& f = a[0];
    const auto at = [](const void* p) { return (std::uintptr_t) p; };
    const auto r_out = [](const FusedGrArgs& x) { return x.R_out != nullptr ? x.R_out : x.R; };
    if (f.R == nullptr || f.mixed == nullptr || (f.apply && (f.bo_prev == nullptr || f.inj_prev == nullptr)) ||
        (f.w_inject != nullptr && f.inject_out == nullptr))
        return false;
    for (int t = 1; t < n; ++t) {
        const FusedGrArgs& x = a[t];
        if (x.w_norm != f.w_norm || x.w_down != f.w_down || x.w_up != f.w_up || x.w_inject != f.w_inject ||
            x.apply != f.apply || std::memcmp(&x.eps, &f.eps, sizeof(float)) != 0)
            return false;
        if (at(x.R) != at(f.R) + sizeof(float) * t * kA3bD || at(r_out(x)) != at(r_out(f)) + sizeof(float) * t * kA3bD ||
            at(x.mixed) != at(f.mixed) + sizeof(float) * t * kA3bH)
            return false;
        if (f.apply && (at(x.bo_prev) != at(f.bo_prev) + sizeof(float) * t * kA3bH ||
                        at(x.inj_prev) != at(f.inj_prev) + sizeof(float) * t * kA3bHc))
            return false;
        if (f.w_inject != nullptr && at(x.inject_out) != at(f.inject_out) + sizeof(float) * t * kA3bHc) return false;
    }
    struct Range {
        std::uintptr_t lo = 0, hi = 0;   // [lo, hi), empty when lo == hi
    };
    const auto range = [&](const void* p, std::size_t bytes) { return Range{at(p), at(p) + (p != nullptr ? bytes : 0)}; };
    const auto meet = [](Range x, Range y) { return x.lo < x.hi && y.lo < y.hi && x.lo < y.hi && y.lo < x.hi; };
    const std::size_t T = (std::size_t) n;
    const Range out_r = range(r_out(f), T * kA3bD * 4), out_m = range(f.mixed, T * kA3bH * 4),
                out_i = f.w_inject != nullptr ? range(f.inject_out, T * kA3bHc * 4) : Range{};
    const Range in_r = range(f.R, T * kA3bD * 4), in_b = f.apply ? range(f.bo_prev, T * kA3bH * 4) : Range{},
                in_j = f.apply ? range(f.inj_prev, T * kA3bHc * 4) : Range{}, in_n = range(f.w_norm, (std::size_t) kA3bD * 4),
                in_w = range(f.w_inject, (std::size_t) kA3bHc * kA3bD * 2);
    if (meet(out_r, out_m) || meet(out_r, out_i) || meet(out_m, out_i)) return false;
    const Range outs[3] = {out_r, out_m, out_i}, ins[5] = {in_r, in_b, in_j, in_n, in_w};
    for (int o = 0; o < 3; ++o)
        for (int i = 0; i < 5; ++i) {
            if (o == 0 && i == 0 && outs[o].lo == ins[i].lo) continue;   // in place: each token's own rows
            if (meet(outs[o], ins[i])) return false;
        }
    return true;
}
static void a3b_fp8_read(const FusedGrArgs& a, void* stream, int rows = 1) {
    HcFusedArgs h;
    h.T = rows;
    h.n_embd = 2048;
    h.R = a.R;
    h.R_out = a.R_out != nullptr ? a.R_out : const_cast<float*>(a.R);
    h.apply = a.apply;
    h.bo_prev = a.bo_prev;
    h.inj_prev = a.inj_prev;
    h.w_norm = a.w_norm;
    h.w_down = a.w_down;
    h.w_up = a.w_up;
    h.w_inject = a.w_inject;
    h.eps = a.eps;
    h.inject_out = a.inject_out;
    h.mixed = a.mixed;
    if (!hc_fp8_mix_read(h, stream)) {
        basalt::log::error("basalt", "fused_gr_read: the FP8 read refused its arguments");
        std::exit(1);
    }
}
static void a3b_read(const FusedGrArgs& a, void* stream) {
    if (hc_fp8_mix_has(a.w_down)) a3b_fp8_read(a, stream);
    else q4_a3b::fused_gr_read(a, stream);
}
static void a3b_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf,
                           int stamp_i0) {
    if (n_tok <= 0 || !hc_fp8_mix_has(a[0].w_down)) return q4_a3b::fused_gr_read_multi(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
    const bool grouped = n_tok > 1 && !a3b_window_off();
    for (int start = 0; start < n_tok; start += kA3bWindowMaxT) {
        const int n = std::min(kA3bWindowMaxT, n_tok - start);
        if (grouped && n > 1 && a3b_window_ok(a + start, n))
            a3b_fp8_read(a[start], stream, n);
        else
            for (int t = 0; t < n; ++t) a3b_fp8_read(a[start + t], stream);
    }
}

// the entry points, to the active shape's copy
void fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf, int stamp_i0) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::fused_gr_read_multi(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0); break;
        case kA3bShape: a3b_read_multi(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0); break;
        default: q4_flash::fused_gr_read_multi(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
    }
}
bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    switch (shape_index()) {
        case kMoeShape: return q4_moe::fused_gr_supported(n_embd, hc, hc_lr);
        case kA3bShape: return q4_a3b::fused_gr_supported(n_embd, hc, hc_lr);
        default: return q4_flash::fused_gr_supported(n_embd, hc, hc_lr);
    }
}
void fused_gr_read(const FusedGrArgs& a, void* stream) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::fused_gr_read(a, stream); break;
        case kA3bShape: a3b_read(a, stream); break;
        default: q4_flash::fused_gr_read(a, stream);
    }
}
int fused_gr_variant() {
    switch (shape_index()) {
        case kMoeShape: return q4_moe::fused_gr_variant();
        case kA3bShape: return q4_a3b::fused_gr_variant();
        default: return q4_flash::fused_gr_variant();
    }
}
void fused_gr_check() {
    switch (shape_index()) {
        case kMoeShape: q4_moe::fused_gr_check(); break;
        case kA3bShape: q4_a3b::fused_gr_check(); break;
        default: q4_flash::fused_gr_check();
    }
}

}  // namespace basalt::kernels
