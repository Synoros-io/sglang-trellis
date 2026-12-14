#pragma once
#include "hip_common.cuh"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstddef>
#include <cmath>

// DSpark on gfx12 (wave32). Keep the CUDA checkpoint and scratch layouts: W8
// is already tiled by ops.py, W4 uses two different layouts on the same ABI.
namespace st_hip_draft {
using U = uint32_t;
using H = uint16_t;
using B8 = __bf16 __attribute__((ext_vector_type(8)));
using F8 = float __attribute__((ext_vector_type(8)));
using H2 = _Float16 __attribute__((ext_vector_type(2)));
using H8 = _Float16 __attribute__((ext_vector_type(8)));
using I4 = U __attribute__((ext_vector_type(4)));
#define DRAFT_INLINE __device__ __forceinline__

DRAFT_INLINE float bf(H x) { return __uint_as_float(U(x) << 16); }
DRAFT_INLINE H bits(float x) { return __builtin_bit_cast(H, (__bf16)x); }
DRAFT_INLINE float rnd(float x) { return bf(bits(x)); }
DRAFT_INLINE float fp16(H x) { return float(__builtin_bit_cast(_Float16, x)); }
DRAFT_INLINE H hbits(float x) { return __builtin_bit_cast(H, (_Float16)x); }
DRAFT_INLINE int lane() { return threadIdx.x & 31; }
DRAFT_INLINE int wave() { return threadIdx.x >> 5; }

template<class T, class P>
DRAFT_INLINE T load_vec(const P *p) {
  T v;
  __builtin_memcpy(&v, p, sizeof(T)); // views of X can start at a sub-vector offset
  return v;
}

template<int Width>
DRAFT_INLINE float sum(float v) {
  #pragma unroll
  for (int s = Width / 2; s; s >>= 1) v += __shfl_xor(v, s, 32);
  return v;
}

// One wave per group. Quantize against the rounded half scale, then fold
// scale_mul into the saved scale, not into the choice of integer bins.
template<bool Tile>
DRAFT_INLINE U quant(float x, float mul, H &saved) {
  float peak = fabsf(x);
  #pragma unroll
  for (int i = 16; i; i >>= 1) peak = fmaxf(peak, __shfl_xor(peak, i, 32));
  float sc = fp16(hbits(peak > 0 ? peak / 7.f : (Tile ? 0.f : 1.f)));
  saved = hbits(sc * mul);
  int q = __float2int_rn(sc > 0 ? x * (1.f / sc) : 0.f);
  return U(q < -8 ? 0 : (q > 7 ? 15 : q + 8));
}

__global__ void pack_plain(const H *w, U *q, H *scale, int groups) {
  int g = blockIdx.x * 8 + wave();
  if (g >= groups) return;
  H sc;
  U u = quant<false>(bf(w[size_t(g) * 32 + lane()]), 1.f, sc);
  U word = u << ((lane() & 1) * 16 + (lane() & 6) * 2);
  #pragma unroll
  for (int i = 1; i < 8; i <<= 1) word |= __shfl_xor(word, i, 32);
  if (!(lane() & 7)) q[g * 4 + lane() / 8] = word;
  if (!lane()) scale[g] = sc;
}

__global__ void pack_tile(const H *w, U *q, U *scale, int rows, int cols, float mul) {
  __shared__ uint8_t codes[16][128];
  __shared__ H scales[16][4];
  int col = blockIdx.y * 128 + wave() * 32 + lane();
  for (int r = 0; r < 16; ++r) {
    int row = blockIdx.x * 16 + r;
    float x = row < rows && col < cols ? bf(w[size_t(row) * cols + col]) : 0.f;
    H sc;
    codes[r][wave() * 32 + lane()] = quant<true>(x, mul, sc);
    if (!lane()) scales[r][wave()] = sc;
  }
  __syncthreads();
  size_t tile = size_t(blockIdx.x) * gridDim.y + blockIdx.y;
  int r = lane() >> 2, p = lane() & 3;
  if (!wave()) scale[tile * 32 + lane()] = scales[r][p] | (U(scales[r+8][p]) << 16);
  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    int k = wave() * 32 + h * 16 + p * 2;
    U word = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j)
      word |= U(codes[r + (j & 1) * 8][k + (j & 2) * 4 + (j >> 2)]) << (4 * j);
    q[tile * 256 + (wave() >> 1) * 128 + lane() * 4 + (wave() & 1) * 2 + h] = word;
  }
}

struct Linear {
  const U *q;
  const H *scales;
  const H *x;
  const H *bias;
  H *out;
  float *outf;
  int B, rows, cols, stride;
  float mul;
  int mask;
  const H *base;
  int base_stride;

  DRAFT_INLINE void store(int b, int r, float val) const {
    if (b >= B || r >= rows) return;
    if (bias) val += bf(bias[r]);
    if (base) val += bf(base[size_t(b) * base_stride + r]);
    val = mask > 0 && r >= mask ? -INFINITY : val * mul;
    size_t i = size_t(b) * stride + r;
    if (outf) outf[i] = val;
    else out[i] = bits(val);
  }
};

enum Layout { W8Tile, W4Tile, W4Plain };

// gfx12: each lane supplies 8 adjacent K values at (row=lane%16,
// half=lane/16). Multiply exact integer BF16 codes first and apply the
// row's scale to the FP32 partial. Scaling B before WMMA loses W8 precision.
template<Layout L>
DRAFT_INLINE B8 weights(Linear a, int rg, int k16, float &sc) {
  int n = lane() & 15, hi = lane() >> 4;
  B8 w;
  if constexpr (L == W8Tile) {
    size_t t = size_t(rg) * (a.cols / 16) + k16;
    I4 code = load_vec<I4>(a.q + t * 64 + (n & 7) * 8 + hi * 4);
    sc = fp16(a.scales[t * 16 + (n & 7) * 2 + (n >> 3)]);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      U u = code[i / 2] >> (((n >> 3) * 2 + (i & 1)) * 8);
      int mag = u & 127;
      w[i] = (__bf16)float(u & 128 ? -mag : mag);
    }
  } else if constexpr (L == W4Tile) {
    size_t t = size_t(rg) * ((a.cols + 127) / 128) + k16 / 8;
    sc = fp16(a.scales[t * 64 + (n & 7) * 8 + (k16 & 6) + (n >> 3)]);
    U word = a.q[t * 256 + (k16 & 4) * 32 + lane() * 4 + (k16 & 3)];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      U pair = __shfl(word, (n & 7) * 4 + j, 32) >> ((n >> 3) * 4 + hi * 8);
      w[2*j] = (__bf16)float(int(pair & 15) - 8);
      w[2*j+1] = (__bf16)float(int((pair >> 16) & 15) - 8);
    }
  } else {
    int row = rg * 16 + n;
    size_t g = size_t(row) * (a.cols / 32) + k16 / 2;
    sc = row < a.rows ? fp16(a.scales[g]) : 0.f;
    U word = row < a.rows ? a.q[g * 4 + (k16 & 1) * 2 + hi] : 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
      w[i] = (__bf16)float(int((word >> ((i & 1) * 16 + (i / 2) * 4)) & 15) - 8);
  }
  return w;
}

// Split long K across waves so even a narrow projection keeps enough waves
// in flight. K=256 Markov has plenty of rows and doesn't need an LDS reduce.
template<Layout L, int Split>
__global__ __launch_bounds__(256) void wmma_linear(Linear a) {
  int rg = blockIdx.x, first = blockIdx.y * 16, n = lane() & 15;
  int m = first + n;
  F8 acc{};
  for (int k = wave(); k < a.cols / 16; k += Split) {
    float sc;
    B8 w = weights<L>(a, rg, k, sc);
    B8 x = m < a.B ? load_vec<B8>(a.x + size_t(m) * a.cols + k * 16 + (lane() >> 4) * 8) : B8{};
    F8 d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(x, w, F8{});
    acc += d * sc;
  }
  if constexpr (Split > 1) {
    __shared__ float partial[Split][256];
    #pragma unroll
    for (int i = 0; i < 8; ++i) partial[wave()][i * 32 + lane()] = acc[i];
    __syncthreads();
    for (int j = threadIdx.x; j < 256; j += Split * 32) {
      int b = first + (j & 16) / 2 + j / 32;
      if (b < a.B) {
        float v = 0;
        #pragma unroll
        for (int w = 0; w < Split; ++w) v += partial[w][j];
        a.store(b, rg * 16 + (j & 15), v);
      }
    }
  } else {
    #pragma unroll
    for (int i = 0; i < 8; ++i) a.store(first + (lane() >> 4) * 8 + i, rg * 16 + n, acc[i]);
  }
}

// Match the CUDA low-M path: two independent FP16 accumulators per group,
// then FP32 scale/reduction. A word holds the four even and four odd codes
// in separate halves. The half encoding of 1024+code is 0x6400 | code.
struct Input32 {
  H8 v[4];
  DRAFT_INLINE explicit Input32(const H *x) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      B8 t = x ? load_vec<B8>(x + i * 8) : B8{};
      #pragma unroll
      for (int j = 0; j < 8; ++j) v[i][j] = (_Float16)float(t[j]);
    }
  }
  DRAFT_INLINE float dot(const U *q, const H *scales, int g) const {
    I4 words = load_vec<I4>(q + g * 4);
    float scale = fp16(scales[g]);
    H2 acc{};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        U pair = ((words[i] >> (4 * j)) & 0x000f000fu) | 0x64006400u;
        H2 w = __builtin_bit_cast(H2, pair) - (_Float16)1032;
        acc = __builtin_elementwise_fma(w, H2{v[i][2*j], v[i][2*j+1]}, acc);
      }
    }
    return (float(acc[0]) + float(acc[1])) * scale;
  }
};

__global__ void low_linear(Linear a) {
  int b = blockIdx.y, row = blockIdx.x * 4 + wave();
  if (row >= a.rows) return;
  float v = 0;
  for (int k = lane(); k < a.cols / 32; k += 32) {
    Input32 x(a.x + size_t(b) * a.cols + k * 32);
    v += x.dot(a.q, a.scales, row * (a.cols / 32) + k);
  }
  v = sum<32>(v);
  if (!lane()) a.store(b, row, v);
}

__global__ void markov_low(Linear a) {
  int b = blockIdx.y, r = blockIdx.x * 32 + (threadIdx.x >> 3), g = lane() & 7;
  Input32 x(a.x + b * 256 + g * 32);
  float v = r < a.rows ? x.dot(a.q, a.scales, r * 8 + g) : 0.f;
  v = sum<8>(v); // tail rows don't split the shuffle
  if (!g) a.store(b, r, v);
}

// Keep the non-winning mass relative to the maximum. This avoids subtracting
// 1 from a rounded softmax denominator in the high-confidence regime.
struct Top {
  float val;
  int idx;
  float rest;
  DRAFT_INLINE static Top empty() { return {-INFINITY, 0, 0.f}; }
  template<bool Estimate>
  DRAFT_INLINE void merge(Top b) {
    bool win = b.val > val || (b.val == val && b.idx < idx);
    if constexpr (Estimate) {
      if (b.val == -INFINITY) return;
      float s = expf(-fabsf(b.val - val));
      rest = win ? b.rest + (rest + 1.f) * s : rest + (b.rest + 1.f) * s;
    }
    if (win) { val = b.val; idx = b.idx; }
  }
  template<bool Estimate, int First, int Last>
  DRAFT_INLINE void reduce() {
    #pragma unroll
    for (int i = First; i >= Last; i >>= 1) {
      Top b{__shfl_xor(val, i, 32), __shfl_xor(idx, i, 32),
            Estimate ? __shfl_xor(rest, i, 32) : 0.f};
      merge<Estimate>(b);
    }
  }
};

template<bool Estimate, int Last>
DRAFT_INLINE Top block_max(Top t, Top *smem) {
  t.reduce<Estimate,16,Last>();
  if (!lane()) smem[wave()] = t;
  __syncthreads();
  if (!wave()) {
    t = lane() < 8 ? smem[lane()] : Top::empty();
    t.reduce<Estimate,4,1>();
  }
  return t; // result on thread zero only
}

template<bool Estimate>
DRAFT_INLINE Top fold(const U *q, const H *scales, const H *bias, const H *latent,
                      const H *base, int rows, int start, int step, float cap, Top *smem) {
  int g = lane() & 7;
  Input32 x(latent + g * 32);
  Top t = Top::empty();
  #pragma unroll 1
  for (int tile = start; tile < rows; tile += step) {
    int row = tile + (threadIdx.x >> 3);
    float v = row < rows ? x.dot(q, scales, row * 8 + g) : 0.f;
    v = sum<8>(v);
    if (!g && row < rows) {
      if (bias) v += bf(bias[row]);
      if constexpr (Estimate) v = rnd(v);
      v += bf(base[row]);
      if constexpr (Estimate) {
        v = rnd(v);
        if (cap > 0) v = rnd(tanhf(v / cap) * cap);
      }
      t.merge<Estimate>({v, row, 0.f});
    }
  }
  return block_max<Estimate,8>(t, smem);
}

template<bool Estimate>
DRAFT_INLINE Top finish(const float *val, const int *idx, const float *rest, int parts, Top *smem) {
  Top t = Top::empty();
  for (int p = threadIdx.x; p < parts; p += 256)
    t.merge<Estimate>({val[p], idx[p], Estimate ? rest[p] : 0.f});
  return block_max<Estimate,1>(t, smem);
}

__global__ __launch_bounds__(256) void argmax_parts(const U *q, const H *scale, const H *latent,
    const H *bias, const H *base, float *val, int *idx, int rows, int stride) {
  __shared__ Top smem[8];
  int start = blockIdx.x * 128, b = blockIdx.y;
  int end = rows < start + 128 ? rows : start + 128;
  Top t = fold<false>(q, scale, bias, latent + b * 256, base + size_t(b) * stride, end, start, 32, 0.f, smem);
  if (!threadIdx.x) {
    int p = b * gridDim.x + blockIdx.x;
    val[p] = t.val;
    idx[p] = t.idx;
  }
}

__global__ void argmax_finish(const float *val, const int *idx, int64_t *out, int parts) {
  __shared__ Top smem[8];
  int off = blockIdx.x * parts;
  Top t = finish<false>(val + off, idx + off, nullptr, parts, smem);
  if (!threadIdx.x) out[blockIdx.x] = t.idx;
}

// Concatenated projection input: [state, w1[token], hidden, f_rnn]. Five
// waves each consume 32 groups. A null state denotes the first walk step.
struct Rnn {
  const U *q;
  const H *scales, *bias, *state, *embedding, *hidden, *frnn;
  H *next, *latent;

  DRAFT_INLINE void row(int r, float (*smem)[3]) const {
    int g = threadIdx.x;
    if (g < 160) {
      const H *p = g < 8 ? (state ? state + g * 32 : nullptr) :
                   g < 16 ? embedding + (g - 8) * 32 :
                   g < 88 ? hidden + (g - 16) * 32 : frnn + (g - 88) * 32;
      Input32 x(p);
      #pragma unroll
      for (int j = 0; j < 3; ++j) {
        float v = sum<32>(x.dot(q, scales, (r + j * 256) * 160 + g));
        if (!lane()) smem[wave()][j] = v;
      }
    }
    __syncthreads();
    if (!g) {
      float z[3];
      #pragma unroll
      for (int j = 0; j < 3; ++j) {
        float s = smem[0][j] + smem[1][j] + smem[2][j] + smem[3][j] + smem[4][j];
        z[j] = rnd(s + (bias ? bf(bias[r + j * 256]) : 0.f));
      }
      float gate = rnd(1.f / (1.f + expf(-z[0])));
      float keep = rnd(gate * (state ? bf(static_cast<const volatile H *>(state)[r]) : 0.f));
      float blend = rnd(rnd(1.f - gate) * rnd(tanhf(z[1])));
      next[r] = bits(keep + blend);
      latent[r] = bits(tanhf(z[2]));
    }
  }
};

__global__ __launch_bounds__(160) void rnn_step(Rnn a, const int64_t *tokens, int ss, int ts, int hs) {
  __shared__ float smem[5][3];
  size_t b = blockIdx.y;
  a.state += b * ss;
  a.embedding += size_t(tokens[b * ts]) * 256;
  a.hidden += b * hs;
  a.frnn += b * 2304;
  a.next += b * 256;
  a.latent += b * 256;
  a.row(blockIdx.x, smem);
}
struct DraftMarkovWalkDesc {
  // W4-g32 RNN weights ([768, 5120] packed with draft_w4_pack_bf16_kernel)
  const uint32_t *rnn_q_words;     // [768, 640]
  const uint16_t *rnn_scales_f16;  // [768, 160]
  const uint16_t *rnn_bias_bf16;   // [768] (nullable)
  const uint16_t *markov_w1_bf16;  // [vocab, 256]

  // W4-g32 folded Markov head ([rows, 256] packed with draft_w4_pack_bf16_kernel)
  const uint32_t *fold_q_words;    // [rows, 32]
  const uint16_t *fold_scales_f16; // [rows, 8]
  const uint16_t *fold_bias_bf16;  // [rows] (nullable)

  // Per-call draft activations (B requests x gamma steps)
  const int64_t *anchor_tokens;    // [B]
  const uint16_t *draft_hidden;    // [B, gamma, 2304] (or strided by hidden_step_stride)
  const uint16_t *f_rnn_bf16;      // [B, 2304]
  const uint16_t *base_logits;     // [B, gamma, base_stride]

  // Persistent scratch (allocated once; barrier[0..1] initialized to 0 once, reset by final retiring block)
  uint16_t *state_buf;             // [512] BF16 (2 x 256 ping-pong across steps s & 1)
  uint16_t *latent_buf;            // [256] BF16
  float *part_val;                 // [slots]
  float *part_rest;                // [slots] sum(exp(z - max)) excluding the winning row
  int32_t *part_idx;               // [slots]
  uint32_t *barrier;               // [2] {ticket, progress}

  // Outputs
  int64_t *out_tokens;             // [B, gamma]
  int64_t *out_verify_ids;         // [B, gamma + 1] (nullable; writes [anchor, tok_0..tok_{g-1}])
  float *out_log_odds;             // [B, gamma] (nullable; T=1 features for estimator refits)
  const float *est_slope;          // [1] live device coefficients, required only for predictions
  const float *est_intercepts;     // [gamma]
  float *out_predictions;          // [B, gamma] (nullable)

  int B;
  int gamma;
  int vocab_limit;
  int base_stride;
  int hidden_step_stride;          // elements between step s and s+1 (typically 2304)
  float step_softcap;              // adaptive BF16 step logits: cap * tanh(z / cap), 0 disables
};
static_assert(sizeof(DraftMarkovWalkDesc) == 208);

// Both counters start at zero. Never identify a job with blockIdx: the
// runtime need not schedule the whole grid at once (including under graph
// replay). A worker can wait on a job only after a resident worker claimed
// it. Each phase owns N tickets and N+1 progress values, the extra one
// publishing the result *after* the last worker finishes the global argmax.
// One scratch instance must not be shared between concurrent streams.
DRAFT_INLINE U claim(U *p) {
  return __hip_atomic_fetch_add(p, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
}
DRAFT_INLINE void publish(U *p, U value) {
  __hip_atomic_store(p, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
DRAFT_INLINE void wait_phase(U *p, U target) {
  while (__hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < target)
    __builtin_amdgcn_s_sleep(1);
}

template<bool Estimate>
__global__ __launch_bounds__(256) void walk(DraftMarkovWalkDesc a, U shift) {
  __shared__ float sums[5][3];
  __shared__ Top tops[8];
  __shared__ U job, last;
  __shared__ int64_t prev;
  const U n = gridDim.x, limit = 2u * a.B * a.gamma * n;
  U *tickets = a.barrier, *progress = tickets + 1;
  for (;;) {
    if (!threadIdx.x) job = claim(tickets);
    __syncthreads();
    U ticket = job;
    if (ticket >= limit) {
      // Each block retires exactly once. The last retirement happens after
      // all claims, writes and commits; make the workspace replayable.
      if (!threadIdx.x && ticket == limit + n - 1) {
        publish(progress, 0);
        publish(tickets, 0);
      }
      return;
    }
    U phase = ticket >> shift, slot = ticket & (n - 1), start = phase * (n + 1);
    int pos = phase / 2, s = pos % a.gamma, b = pos / a.gamma;
    if (!threadIdx.x) {
      wait_phase(progress, start);
      if (!(phase & 1)) {
        prev = s ? __hip_atomic_load(a.out_tokens + pos - 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)
                 : a.anchor_tokens[b];
        if (s == 0 && slot == 0 && a.out_verify_ids) a.out_verify_ids[pos + b] = prev;
      }
    }
    __syncthreads();
    __threadfence(); // also invalidate vector L0/L1 for the other waves
    if (!(phase & 1)) {
      Rnn rnn{a.rnn_q_words, a.rnn_scales_f16, a.rnn_bias_bf16,
              s ? a.state_buf + (s & 1) * 256 : nullptr,
              a.markov_w1_bf16 + size_t(prev) * 256,
              a.draft_hidden + size_t(pos) * a.hidden_step_stride,
              a.f_rnn_bf16 + size_t(b) * 2304,
              a.state_buf + ((s + 1) & 1) * 256, a.latent_buf};
      for (int r = slot; r < 256; r += n) {
        rnn.row(r, sums);
        __syncthreads();
      }
    } else {
      Top t = fold<Estimate>(a.fold_q_words, a.fold_scales_f16, a.fold_bias_bf16,
          a.latent_buf, a.base_logits + size_t(pos) * a.base_stride, a.vocab_limit,
          slot * 32, n * 32, a.step_softcap, tops);
      if (!threadIdx.x) {
        a.part_val[slot] = t.val;
        a.part_idx[slot] = t.idx;
        if constexpr (Estimate) a.part_rest[slot] = t.rest;
      }
    }
    // All global producers above are thread zero. Collect completed writes
    // with an agent-scope release sequence; only the last worker reads them.
    if (!threadIdx.x) {
      __threadfence();
      last = claim(progress) == start + n - 1;
    }
    __syncthreads();
    if (last) {
      if (phase & 1) {
        __threadfence();
        Top t = finish<Estimate>(a.part_val, a.part_idx, a.part_rest, n, tops);
        if (!threadIdx.x) {
          __hip_atomic_store(a.out_tokens + pos, int64_t(t.idx), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
          if (a.out_verify_ids) a.out_verify_ids[pos + b + 1] = t.idx;
          if constexpr (Estimate) {
            // Same saturation as PredictAcceptance.MAX_LOG_ODDS.
            constexpr float bound = 40.f;
            float f = t.rest > 0 ? fminf(bound, fmaxf(-bound, -logf(t.rest))) : bound;
            if (a.out_log_odds) a.out_log_odds[pos] = f;
            if (a.out_predictions) {
              float z = a.est_slope[0] * f + a.est_intercepts[s];
              a.out_predictions[pos] = 1.f / (1.f + expf(-z));
            }
          }
        }
      }
      if (!threadIdx.x) {
        __threadfence();
        publish(progress, start + n + 1);
      }
    }
    __syncthreads(); // all users of last and scratch have finished
  }
}

inline int status() { return hipGetLastError() == hipSuccess ? 0 : -10; }

template<Layout L, int Split>
inline int tiled(Linear a, hipStream_t stream) {
  dim3 grid((a.rows + 15) / 16, (a.B + 15) / 16);
  wmma_linear<L, Split><<<grid, Split * 32, 0, stream>>>(a);
  return status();
}
#undef DRAFT_INLINE

// PDL and NVIDIA L2 pin hints don't change HIP stream ordering.
extern "C" {

int st_draft_w4_pack_bf16(
    const uint16_t *w_bf16,
    uint32_t *q_words,
    uint16_t *scales_f16,
    int rows,
    int cols,
    void *stream_ptr) {
  if (!w_bf16 || !q_words || !scales_f16 || rows < 1 || cols < 1 || cols % 32) return -1;
  int groups = rows * (cols / 32);
  pack_plain<<<(groups + 7) / 8, 256, 0, hipStream_t(stream_ptr)>>>(w_bf16, q_words, scales_f16, groups);
  return status();
}

int st_draft_w4_pack_bf16_hmma(
    const uint16_t *w_bf16,
    uint32_t *out_words,
    uint32_t *out_scales,
    int rows,
    int cols,
    float scale_mul,
    void *stream_ptr) {
  if (!w_bf16 || !out_words || !out_scales || rows < 1 || cols < 1 || cols % 32) return -1;
  dim3 grid((rows + 15) / 16, (cols + 127) / 128);
  pack_tile<<<grid, 128, 0, hipStream_t(stream_ptr)>>>(w_bf16, out_words, out_scales, rows, cols, scale_mul);
  return status();
}

int st_draft_w8_hmma_linear(
    const uint2 *words, const uint32_t *scales, const uint16_t *x,
    const uint16_t *bias, uint16_t *out, int B, int rows, int cols,
    int /*use_pdl*/, void *stream_ptr) {
  if (!words || !scales || !x || !out || B < 1 || rows < 1 || cols < 1 || rows % 16 || cols % 16) return -1;
  Linear a{reinterpret_cast<const U *>(words), reinterpret_cast<const H *>(scales), x, bias,
           out, nullptr, B, rows, cols, rows, 1.f, 0, nullptr, 0};
  return tiled<W8Tile,8>(a, hipStream_t(stream_ptr));
}

int st_draft_w4_hmma_linear(
    const uint32_t *words,
    const uint32_t *scales,
    const uint16_t *x_bf16,
    const uint16_t *bias_bf16,
    uint16_t *out_bf16,
    float *out_f32,
    int B,
    int rows,
    int cols,
    int out_stride,
    float logit_scale,
    int vocab_mask_from,
    int /*l2_pin*/,
    int /*use_pdl*/,
    void *stream_ptr) {
  if (!words || !scales || !x_bf16 || (!out_bf16 && !out_f32) || B < 1 || rows < 1 ||
      cols < 1 || cols % 32 || (B > 1 && out_stride < rows)) return -1;
  Linear a{words, reinterpret_cast<const H *>(scales), x_bf16, bias_bf16, out_bf16, out_f32,
           B, rows, cols, out_stride, logit_scale, vocab_mask_from, nullptr, 0};
  return tiled<W4Tile,4>(a, hipStream_t(stream_ptr));
}

int st_draft_w4_lowm(
    const uint32_t *q_words,
    const uint16_t *scales_f16,
    const uint16_t *x_bf16,
    const uint16_t *bias_bf16,
    uint16_t *out_bf16,
    int B,
    int rows,
    int cols,
    int /*use_pdl*/,
    void *stream_ptr) {
  if (!q_words || !scales_f16 || !x_bf16 || !out_bf16) return -1;
  if (B < 1 || rows < 1 || cols < 1 || cols % 32) return -2;
  Linear a{q_words, scales_f16, x_bf16, bias_bf16, out_bf16, nullptr,
           B, rows, cols, rows, 1.f, 0, nullptr, 0};
  if (B >= 8) return tiled<W4Plain,4>(a, hipStream_t(stream_ptr));
  low_linear<<<dim3((rows + 3) / 4, B), 128, 0, hipStream_t(stream_ptr)>>>(a);
  return status();
}

int st_draft_w4_markov_k256(
    const uint32_t *q_words,
    const uint16_t *scales_f16,
    const uint16_t *latent_bf16,
    const uint16_t *bias_bf16,
    const uint16_t *base_bf16,
    uint16_t *out_bf16,
    int B,
    int rows,
    int base_stride,
    int /*use_pdl*/,
    void *stream_ptr) {
  if (!q_words || !scales_f16 || !latent_bf16 || !out_bf16 || B < 1 || rows < 1) return -1;
  Linear a{q_words, scales_f16, latent_bf16, bias_bf16, out_bf16, nullptr,
           B, rows, 256, rows, 1.f, 0, base_bf16, base_stride};
  if (B >= 8) return tiled<W4Plain,1>(a, hipStream_t(stream_ptr));
  markov_low<<<dim3((rows + 31) / 32, B), 256, 0, hipStream_t(stream_ptr)>>>(a);
  return status();
}

int st_draft_w4_markov_k256_argmax(
    const uint32_t *q_words,
    const uint16_t *scales_f16,
    const uint16_t *latent_bf16,
    const uint16_t *bias_bf16,
    const uint16_t *base_bf16,
    float *part_val,
    int32_t *part_idx,
    int64_t *out_tokens,
    int B,
    int vocab_limit,
    int base_stride,
    int /*use_pdl*/,
    void *stream_ptr) {
  if (!q_words || !scales_f16 || !latent_bf16 || !base_bf16 || !part_val || !part_idx || !out_tokens) return -1;
  if (B < 1 || vocab_limit < 1) return -2;
  int parts = (vocab_limit + 127) / 128;
  auto stream = hipStream_t(stream_ptr);
  argmax_parts<<<dim3(parts, B), 256, 0, stream>>>(q_words, scales_f16, latent_bf16, bias_bf16,
      base_bf16, part_val, part_idx, vocab_limit, base_stride);
  if (status()) return -10;
  argmax_finish<<<B, 256, 0, stream>>>(part_val, part_idx, out_tokens, parts);
  return status() ? -11 : 0;
}

int st_draft_rnn_step_fused_w4(
    const uint32_t *rnn_q_words,
    const uint16_t *rnn_scales_f16,
    const uint16_t *rnn_bias_bf16,
    const uint16_t *state_bf16,
    const int64_t *prev_tokens,
    const uint16_t *markov_w1_bf16,
    const uint16_t *hidden_bf16,
    const uint16_t *f_rnn_bf16,
    uint16_t *new_state_bf16,
    uint16_t *latent_bf16,
    int B,
    int state_stride,
    int token_stride,
    int hidden_stride,
    int /*l2_pin*/,
    int /*use_pdl*/,
    void *stream_ptr) {
  if (!rnn_q_words || !rnn_scales_f16 || !state_bf16 || !prev_tokens || !markov_w1_bf16 ||
      !hidden_bf16 || !f_rnn_bf16 || !new_state_bf16 || !latent_bf16 || B < 1) return -1;
  Rnn a{rnn_q_words, rnn_scales_f16, rnn_bias_bf16, state_bf16, markov_w1_bf16,
        hidden_bf16, f_rnn_bf16, new_state_bf16, latent_bf16};
  rnn_step<<<dim3(256, B), 160, 0, hipStream_t(stream_ptr)>>>(a, prev_tokens, state_stride, token_stride, hidden_stride);
  return status();
}

size_t st_draft_markov_walk_desc_size() {
  return sizeof(DraftMarkovWalkDesc);
}

int st_draft_markov_walk_fused_w4(
    const void *args_ptr,
    int max_part_slots,
    int /*use_pdl*/,
    void *stream_ptr) {
  if (!args_ptr || max_part_slots < 1) return -1;
  const auto &a = *static_cast<const DraftMarkovWalkDesc *>(args_ptr);
  if (!a.rnn_q_words || !a.rnn_scales_f16 || !a.markov_w1_bf16 || !a.fold_q_words ||
      !a.fold_scales_f16 || !a.anchor_tokens || !a.draft_hidden || !a.f_rnn_bf16 ||
      !a.base_logits || !a.state_buf || !a.latent_buf || !a.part_val || !a.part_idx ||
      !a.barrier || !a.out_tokens || a.B < 1 || a.gamma < 1 || a.vocab_limit < 1) return -1;
  bool estimate = a.out_predictions || a.out_log_odds;
  if ((estimate && !a.part_rest) || (a.out_predictions && (!a.est_slope || !a.est_intercepts))) return -1;
  // At most one job per RNN channel. Each job scans a disjoint set of fold tiles.
  U shift = 0;
  while (shift < 8 && (2 << shift) <= max_part_slots) ++shift;
  U n = 1u << shift;
  if (uint64_t(a.B) * a.gamma > (UINT32_MAX - n) / (2 * (n + 1))) return -2;
  if (estimate) walk<true><<<n, 256, 0, hipStream_t(stream_ptr)>>>(a, shift);
  else walk<false><<<n, 256, 0, hipStream_t(stream_ptr)>>>(a, shift);
  return status();
}

// CUDA-only alternate lm_head formats. Do not silently reinterpret them.
int st_draft_w3_pack_bf16_hmma(
    void *, void *, void *, int, int, float, float, void *) { return -99; }
int st_draft_pack_from_b5c_hmma(
    void *, void *, void *, void *, int, int, int, float, float, void *) { return -99; }
int st_draft_w3_lmhead_k2304(
    void *, void *, void *, void *, int, int, int, float, int, void *) { return -99; }

} // extern "C"
} // namespace st_hip_draft
