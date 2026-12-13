// Short FP8 reads adapted from YonVanom/basalt-ada f4ff904b (MIT).
// Keep the existing stream kernels as the reference and wide-window path.
__device__ __forceinline__ void prefetch_l2_spread(const std::uint8_t* p, std::size_t bytes, int thread, int threads) {
    for (std::size_t line = thread; line < bytes / 128; line += threads)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(p + line * 128));
}

constexpr int kShortMaxColumns = 64;   // the widest window the short read takes (its scratch)
constexpr int kShortTile = 8;          // the down kernel's column tile (the transposed MMA form's N)
constexpr int kShortRowBlocks = G::kRank / 16;   // the down kernel's 16-row blocks
static_assert(hi::kShortColumns <= kShortMaxColumns && kShortMaxColumns % 16 == 0);
// Every up CTA reads the window's whole rank vector: from one copy, that is one L2 hot spot (on the 4090 it delayed
// the up kernel by about 0.5 us); up CTA i reads copy i % kLatentReplicas.
constexpr int kLatentReplicas = 8;
constexpr std::size_t kLatentStride = (std::size_t) kShortMaxColumns * G::kRank;   // floats between copies

// combine_stream_encode with its constant operands (the norm gain, the injection rows) loaded before the reduction
// (after the row's own loads: on the 4090 an SM fills from L2 at about 40 bytes a cycle, and a CTA loads 40 KiB), and
// extra CTAs that pull the down product's rows and then the up product's into L2: the same arithmetic in the same order
constexpr int kShortCombinePrefetchCtas = 16;

__device__ __forceinline__ Bf16x8Pack normalize8_gain(const float (&v)[8], float4 g0, float4 g1, float inverse) {
    const float w[8]{g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    Bf16x8Pack r;
#pragma unroll
    for (int p = 0; p < 4; ++p)
        r.pair[p] = __floats2bfloat162_rn(v[2 * p] * inverse * w[2 * p], v[2 * p + 1] * inverse * w[2 * p + 1]);
    return r;
}

template <class S, Mode M, bool Inject>
__global__ __launch_bounds__(256) void combine_short_ada(Inputs o, const Bf* weight, std::uint8_t* codes,
                                                         float* controls, Bf* normalized, const std::uint8_t* up_rows) {
    constexpr int H = S::kWidth, Parts = S::kSegmentPartitions, LocalParts = Parts / 4;
    static_assert(Parts >= 4 && Parts <= 32);
    constexpr int WarpsPerPart = 8 / LocalParts;
    if ((int) blockIdx.x >= o.columns * 4) {
        const int thread = ((int) blockIdx.x - o.columns * 4) * 256 + (int) threadIdx.x;
        const int threads = ((int) gridDim.x - o.columns * 4) * 256;
        if (o.prefetch != nullptr) prefetch_l2_spread(o.prefetch, (std::size_t) S::kRank * S::kTotal, thread, threads);
        if (up_rows != nullptr) prefetch_l2_spread(up_rows, (std::size_t) S::kRank * S::kTotal, thread, threads);
        return;
    }
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, t = blockIdx.x / 4, s = blockIdx.x % 4;
    const int start = (t * 4 + s) * H + tid * 8;
    float sum = 0;
    const int row = t * 4 + s;
    // combine8, its loads first: the row's, then the constants (they queue behind the row's, which the reduction needs
    // first; on the 4090 an SM fills from L2 at about 40 bytes a cycle), then its arithmetic and store
    float v[8];
    {
        const float* in = o.R + (std::int64_t) row * H + tid * 8;
        const float4 lo = load_vec<float4>(in), hi = load_vec<float4>(in + 4);
        v[0] = lo.x; v[1] = lo.y; v[2] = lo.z; v[3] = lo.w; v[4] = hi.x; v[5] = hi.y; v[6] = hi.z; v[7] = hi.w;
    }
    float b[8], gate = 0;
    if constexpr (M != Mode::None) {
        block8<M>(o, t, tid * 8, b);
        gate = gate_of(o, row);
    }
    const float4 g0 = load_ldg<float4>(o.w_norm + s * H + tid * 8), g1 = load_ldg<float4>(o.w_norm + s * H + tid * 8 + 4);
    uint4 iw[4];
    if constexpr (Inject)
#pragma unroll
        for (int j = 0; j < 4; ++j) iw[j] = load_ldg<uint4>(weight + (j * 4 + s) * H + tid * 8);
    if constexpr (M != Mode::None) {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = fmaf(b[i], gate, v[i]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += v[i] * v[i];
    if (float* dest = M != Mode::None || o.R_out != o.R ? o.R_out : nullptr; dest != nullptr) {
        store_vec(dest + (std::int64_t) row * H + tid * 8, make_float4(v[0], v[1], v[2], v[3]));
        store_vec(dest + (std::int64_t) row * H + tid * 8 + 4, make_float4(v[4], v[5], v[6], v[7]));
    }
    __shared__ float sums[8], inverse, warp_maxima[8], warp_dots[4][8], segment_scales[LocalParts];
    sum = block_reduce_sum<256>(sum, sums);
    if (tid == 0) inverse = rsqrtf(sum * (1.F / H) + o.epsilon);
    __syncthreads();
    const Bf16x8Pack xn = normalize8_gain(v, g0, g1, inverse);
    store_vec(normalized + start, load_vec<uint4>(&xn));
    float2 x[4];
    float maximum = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        x[p] = __bfloat1622float2(xn.pair[p]);
        maximum = fmaxf(maximum, fmaxf(fabsf(x[p].x), fabsf(x[p].y)));
    }
    if constexpr (Inject) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                auto y = __bfloat1622float2(load_vec<Bf16x8Pack>(&iw[j]).pair[p]);
                a = fmaf(x[p].x, y.x, a);
                a = fmaf(x[p].y, y.y, a);
            }
            a = warp_reduce_sum(a);
            if (lane == 0) warp_dots[j][warp] = a;
        }
    }
    maximum = warp_max(maximum);
    if (lane == 0) warp_maxima[warp] = maximum;
    __syncthreads();
    const int part = warp / WarpsPerPart, idx = t * Parts + s * LocalParts + part;
    if (warp % WarpsPerPart == 0) {
        if (lane == 0) {
            maximum = warp_maxima[warp];
#pragma unroll
            for (int i = 1; i < WarpsPerPart; ++i) maximum = fmaxf(maximum, warp_maxima[warp + i]);
            controls[idx] = segment_scales[part] = maximum / 448.F;
        }
        if constexpr (Inject)
            if (lane < 4) {
                float a = warp_dots[lane][warp];
#pragma unroll
                for (int i = 1; i < WarpsPerPart; ++i) a += warp_dots[lane][warp + i];
                controls[o.columns * Parts + idx * 4 + lane] = a;
            }
    }
    __syncthreads();
    const float inv = segment_scales[part] > 0 ? 1.F / segment_scales[part] : 0;
    alignas(8) std::uint16_t bits[4];
#pragma unroll
    for (int p = 0; p < 4; ++p)
        bits[p] = __nv_cvt_float2_to_fp8x2(make_float2(x[p].x * inv, x[p].y * inv), __NV_SATFINITE, __NV_E4M3);
    store_vec(codes + start, load_vec<uint2>(bits));
}

template <class Sg>
struct DownShort {
    using S = SmallDownSchedule<Sg, 16>;
    static constexpr int kColumns = kShortTile;
    static constexpr int kRows = S::kBlockRows, kK = S::kBlockK, kSteps = Sg::kSegmentK / kK;
    static constexpr int kWarps = kSteps, kThreads = kWarps * 32;
    static constexpr int kOperandBytes = kSteps * (kColumns + kRows) * kK;
    static constexpr int kSharedBytes = kOperandBytes;
    static_assert(S::kMmaTokens == 1 && S::kWarpsRows == 1 && S::kWarpsTokens == 1 && S::kMmaK == 4 && kRows == 16);
    static_assert(kColumns == 8 && kColumns * kRows == kThreads);   // a thread a sum
    static_assert(Sg::kRank / kRows == kShortRowBlocks);
};

template <class Sg>
__global__ __launch_bounds__(DownShort<Sg>::kThreads) void down_short_ada(
    const std::uint8_t* codes, const std::uint8_t* weights, const Bf* weight_scales, const float* controls, int columns,
    float* partials, float* values, float* injection, unsigned* counters) {
    using D = DownShort<Sg>;
    using S = typename D::S;
    constexpr int Rows = D::kRows, Columns = D::kColumns, K = D::kK, Threads = D::kThreads;
    constexpr int Parts = Sg::kSegmentPartitions, Steps = D::kSteps, Chunks = K / 16;
    static_assert(Sg::kSegmentK % K == 0 && Sg::kRank % Rows == 0 && Sg::kTokenMajorPartials);
    extern __shared__ __align__(128) unsigned char storage[];
    auto* x = storage;                    // [Steps][Columns][K]
    auto* w = x + Steps * Columns * K;    // [Steps][Rows][K]
    const int tid = threadIdx.x;
    const int row = blockIdx.x / Parts * Rows;
    const int part = blockIdx.x % Parts;
    const int k0 = part * Sg::kSegmentK;
    const int token0 = blockIdx.y * Columns;
    for (int task = tid; task < Steps * Rows * Chunks; task += Threads) {
        const int kt = task / (Rows * Chunks), r = task / Chunks % Rows, byte = task % Chunks * 16;
        cp_async<16, Cache::cg>(w + (kt * Rows + r) * K + fp8_mma_shared_byte<S>(r, byte),
                                weights + (std::size_t) (row + r) * Sg::kTotal + k0 + kt * K + byte);
    }
    for (int task = tid; task < Steps * Columns * Chunks; task += Threads) {
        const int kt = task / (Columns * Chunks), t = task / Chunks % Columns, byte = task % Chunks * 16;
        const bool valid = token0 + t < columns;
        cp_async_zfill<16, Cache::cg>(x + (kt * Columns + t) * K + fp8_mma_shared_byte<S>(t, byte),
                                      codes + (std::size_t) (valid ? token0 + t : 0) * Sg::kTotal + k0 + kt * K + byte,
                                      valid ? 16 : 0);
    }
    cp_commit();
    // finish_small_down's injection sums (the combine's partials, in segment order): the column tile's first CTA, while
    // its operands load
    if (injection != nullptr && blockIdx.x == 0 && tid < min(columns - token0, Columns) * Sg::kStreams) {
        const int token = token0 + tid / Sg::kStreams, s = tid % Sg::kStreams;
        float dot = 0;
#pragma unroll
        for (int q = 0; q < Parts; ++q) dot += controls[columns * Parts + (token * Parts + q) * Sg::kStreams + s];
        injection[token * Sg::kStreams + s] = dot;
    }
    cp_wait<0>();
    __syncthreads();
    // One warp owns all K steps of a 16 x 8 tile. The other warps stage operands
    // and help the final CTA reduce the segments. Accumulate both half-MMAs
    // directly into c in K order, exactly like combine_stream_down. Summing
    // independently rounded K-block results would change Forge's arithmetic.
    if (tid < 32) {
        const int lane = tid;
        float c[4]{};
#pragma unroll
        for (int kt = 0; kt < Steps; ++kt) {
            const auto* xs = x + kt * Columns * K;
            const auto* ws = w + kt * Rows * K;
            const int a_matrix = lane >> 3;
            const int a_row = (lane & 7) + ((a_matrix & 1) << 3), a_byte = (a_matrix >> 1) * 16;
            const int b_row = lane & 7, b_byte = ((lane >> 3) & 1) * 16;
#pragma unroll
            for (int k_step = 0; k_step < S::kMmaK; ++k_step) {
                unsigned a[4], b[2];
                ldmatrix_x4(a[0], a[1], a[2], a[3],
                            smem_addr(ws + a_row * K + fp8_mma_shared_byte<S>(a_row, k_step * 32 + a_byte)));
                ldmatrix_x2(b[0], b[1], smem_addr(xs + b_row * K + fp8_mma_shared_byte<S>(b_row, k_step * 32 + b_byte)));
                mma_fp8_e4m3(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b[0], b[1]);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = lane / 4 + 8 * (i / 2), token = 2 * (lane % 4) + i % 2;
            if (token0 + token < columns)
                partials[((token0 + token) * Parts + part) * Sg::kRank + row + r] = c[i];
        }
    }
    // the ticket: the CTA's partial stores, a barrier, then one thread's acquire-release atomic (it publishes them, and
    // the last CTA's loads below see every other CTA's). The counters (one a row block and column tile) start at zero
    // with the scratch, and the last CTA zeroes its own for the next read.
    __syncthreads();
    unsigned* counter = counters + blockIdx.y * kShortRowBlocks + blockIdx.x / Parts;
    bool last = false;
    if (tid == 0) {
        unsigned ticket;
        asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(ticket) : "l"(counter) : "memory");
        last = ticket == Parts - 1;
        if (last) *counter = 0;
    }
    if (!__syncthreads_or(last)) return;
    // finish_small_down for the row block's rows, thread (token tid / Rows, row tid % Rows): the 16 partials in segment
    // order, then the SiLU (every load first)
    if (tid < min(columns - token0, Columns) * Rows) {
        const int token = token0 + tid / Rows, r = row + tid % Rows;
        const float row_scale = __bfloat162float(weight_scales[r]);
        float p[Parts], scale[Parts];
#pragma unroll
        for (int q = 0; q < Parts; ++q) {
            p[q] = __ldcg(partials + (token * Parts + q) * Sg::kRank + r);
            scale[q] = controls[token * Parts + q];
        }
        float acc = 0;
#pragma unroll
        for (int q = 0; q < Parts; ++q) acc = fmaf(p[q], scale[q], acc);
        const float v = silu(acc * row_scale * .25F);
#pragma unroll
        for (int c = 0; c < kLatentReplicas; ++c) values[c * kLatentStride + token * Sg::kRank + r] = v;
    }
}

// grouped_up_kernel<Sg, Tokens, false> (its tile of 32 output rows and Tokens columns), the rank vector quantized here
// as finish_small_down quantizes it: the FP32 values staged first, then a warp a token, the maximum of the 256
// absolute values (fmaxf, order-free), the scale, the codes into the staged layout
template <class Sg, int Tokens>
struct UpShort {
    using S = GroupedUpSchedule<Sg, Tokens>;
    static constexpr int kLatentOffset = (S::kSharedBytes + 15) / 16 * 16;   // the FP32 rank vectors [Tokens][R]
    static constexpr int kSharedBytes = kLatentOffset + Tokens * Sg::kRank * 4;
};

// PerWarp: the tokens a warp quantizes (the tile's first 4 PerWarp columns: the launch picks the smallest that holds
// the window's columns of the tile; the others are zero)
template <class Sg, int Tokens, int PerWarp>
__global__ __launch_bounds__(128, 2) void up_short_ada(const float* latent, const std::uint8_t* weights,
                                                       const Bf* weight_scales, UpOutput output) {
    using U = UpShort<Sg, Tokens>;
    using S = typename U::S;
    constexpr int Rows = S::kBlockRows, Group = Sg::kUpGroup, Threads = S::kThreads;
    static_assert(Sg::kRank == Group && S::kStages == 1 && Threads == 128 && Group == 256);
    static_assert(A8UpEpilogue<>::template shared_bytes<S>() <= S::kScaleOffset);
    auto* shared = shared_storage<U::kSharedBytes>();
    auto* x = shared;
    auto* w = x + Tokens * Group;
    auto* scales = reinterpret_cast<float*>(shared + S::kScaleOffset);
    auto* row_scales = reinterpret_cast<Bf*>(shared + S::kWeightScaleOffset);
    auto* normalized = reinterpret_cast<Bf*>(shared + S::kNormalizedOffset);
    auto* staged_latent = reinterpret_cast<float*>(shared + U::kLatentOffset);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int row_begin = blockIdx.x * Rows;
    const int c0 = (int) blockIdx.y * Tokens;
    latent += blockIdx.x % kLatentReplicas * kLatentStride + (std::size_t) c0 * Sg::kRank;
    output.z += (std::int64_t) c0 * Sg::kTotal;
    output.x += (std::int64_t) c0 * Sg::kWidth;
    output.columns = min(Tokens, output.columns - c0);
    // the rank vectors first (their own group), then the weight tiles, row scales and normalized rows
    for (int i = tid; i < output.columns * Sg::kRank / 4; i += Threads)
        cp_async<16, Cache::cg>(staged_latent + i * 4, latent + i * 4);
    cp_commit();
#pragma unroll
    for (int i = 0; i < Rows * (Group / 16) / Threads; ++i) {
        const int row = tid / (Group / 16) + i * Threads / (Group / 16);
        const int k = tid % (Group / 16) * 16;
        const int parent = row / (Rows / 4) * Sg::kWidth + row_begin / 4 + row % (Rows / 4);
        cp_async<16, Cache::cg>(w + row * Group + fp8_mma_shared_byte<S>(row, k), weights + parent * Sg::kRank + k);
    }
    if (tid < Sg::kStreams)
        cp_async<16, Cache::ca>(row_scales + tid * (Rows / Sg::kStreams), weight_scales + tid * Sg::kWidth + row_begin / Sg::kStreams);
    if (tid < Tokens * Sg::kStreams) {
        const int token = tid / Sg::kStreams, stream = tid % Sg::kStreams;
        const bool valid = token < output.columns;
        cp_async_zfill<16, Cache::ca>(
            normalized + A8UpEpilogue<>::template at<Tokens>(stream * (Rows / Sg::kStreams), token),
            output.z + std::int64_t(valid ? token : 0) * Sg::kTotal + stream * Sg::kWidth + row_begin / Sg::kStreams,
            valid ? 16 : 0);
    }
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    // the rank vector, quantized as finish_small_down quantizes it: warp w takes tokens w, w + 4, ... (together: their
    // shuffles and divisions interleave); lane l holds values 8 l .. 8 l + 7 of the token (one half of a 16-byte
    // segment of the staged row). Past the window the codes and scales are zero (the old route's zero-filled rows).
    static_assert(PerWarp >= 1 && PerWarp * (Threads / 32) <= Tokens);
    for (int t = PerWarp * (Threads / 32) + warp; t < Tokens; t += Threads / 32) {
        store_vec(x + t * Group + lane * 8, uint2{0, 0});
        if (lane == 0) scales[t] = 0;
    }
    float v[PerWarp][8], m[PerWarp];
#pragma unroll
    for (int j = 0; j < PerWarp; ++j) {
        const int t = warp + j * (Threads / 32);
        float4 lo{0, 0, 0, 0}, hi{0, 0, 0, 0};
        if (t < output.columns) {
            lo = load_vec<float4>(staged_latent + t * Sg::kRank + lane * 8);
            hi = load_vec<float4>(staged_latent + t * Sg::kRank + lane * 8 + 4);
        }
        v[j][0] = lo.x, v[j][1] = lo.y, v[j][2] = lo.z, v[j][3] = lo.w;
        v[j][4] = hi.x, v[j][5] = hi.y, v[j][6] = hi.z, v[j][7] = hi.w;
        m[j] = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) m[j] = fmaxf(m[j], fabsf(v[j][i]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (int j = 0; j < PerWarp; ++j) m[j] = fmaxf(m[j], __shfl_xor_sync(kFullWarpMask, m[j], o));
#pragma unroll
    for (int j = 0; j < PerWarp; ++j) {
        const int t = warp + j * (Threads / 32);
        const float scale = m[j] > 0 ? m[j] / 448.F : 0.F;
        const float inverse = scale > 0 ? 1.F / scale : 0.F;
        alignas(8) std::uint8_t c[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) c[i] = __nv_cvt_float_to_fp8(v[j][i] * inverse, __NV_SATFINITE, __NV_E4M3);
        store_vec(x + t * Group + fp8_mma_shared_byte<S>(t, lane * 8), load_vec<uint2>(c));
        if (lane == 0) scales[t] = scale;
    }
    cp_wait<0>();
    __syncthreads();
    float sum[S::kMmaTokens][S::kMmaRows][4]{};
    {
        float value[S::kMmaTokens][S::kMmaRows][4]{};
        fp8_mma_compute_stage<S>(x, w, value, warp, lane);
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int token = warp / S::kWarpsRows * S::kWarpTokens + mt * 16 + lane / 4;
            const float s0 = scales[token], s1 = scales[token + 8];
#pragma unroll
            for (int mr = 0; mr < S::kMmaRows; ++mr) {
                sum[mt][mr][0] = fmaf(value[mt][mr][0], s0, sum[mt][mr][0]);
                sum[mt][mr][1] = fmaf(value[mt][mr][1], s0, sum[mt][mr][1]);
                sum[mt][mr][2] = fmaf(value[mt][mr][2], s1, sum[mt][mr][2]);
                sum[mt][mr][3] = fmaf(value[mt][mr][3], s1, sum[mt][mr][3]);
            }
        }
        __syncthreads();
    }
    const auto load = [&](int row, int token, int) {
        const auto z = load_vec<Pair>(normalized + A8UpEpilogue<>::template at<Tokens>(row, token));
        return typename A8UpEpilogue<>::GateInput{__bfloat1622float2(z),
                                                  __bfloat1622float2(*reinterpret_cast<const Pair*>(row_scales + row))};
    };
    A8UpEpilogue<>::template finish<S, true>(output, shared, sum, row_begin, 0, load);
}
