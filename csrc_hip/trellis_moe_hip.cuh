// SPDX-License-Identifier: FSL-1.1-ALv2
// gfx1200 Wave32. Keep all launch storage in the existing ctypes scratch tensors.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdlib>
#include <type_traits>
#ifndef SGLANG_TRELLIS_HIP_COMMON_CUH
#include "hip_common.cuh"
#endif

namespace sglang_trellis::hip_moe {
using hip::TrellisExpertMeta;
using hip::TrellisH4Tables;
using hip::TrellisDedupPlan;
using hip::Sconv4VerifyArgs;
using hip::Sconv4DecodeArgs;
using U = uint32_t;
using H = uint16_t;
using B8 = __bf16 __attribute__((ext_vector_type(8)));
using F8 = float __attribute__((ext_vector_type(8)));
using H8 = uint16_t __attribute__((ext_vector_type(8)));
using U4 = uint32_t __attribute__((ext_vector_type(4)));
constexpr int Width = 2304, Inter = Width/2, Routes = 8, Experts = 128;
constexpr int Groups = Width/32, Chunk = 1024, OctStride = 64;
constexpr int Pieces = 9;  // Original FP32 sum tree over 36 GU or 18 DN blocks.
static_assert(sizeof(TrellisExpertMeta) == 24 && sizeof(TrellisH4Tables) == 188448);
#define STMOE_D __device__ __forceinline__
STMOE_D float fp(H x) { return __uint_as_float(U(x) << 16); }
STMOE_D H bf(float x) { return __builtin_bit_cast(H, __bf16(x)); }
STMOE_D float half_value(H x) { return float(__builtin_bit_cast(_Float16, x)); }
STMOE_D H activate(float g, float u, float gc, float uc) {
  float sig = 1.f / (1.f + expf(-g));
  float gate = gc > 0 ? gc * tanhf(g/gc) : g;
  float up = uc > 0 ? uc * tanhf(u/uc) : u;
  return bf(gate * sig * up);
}

// One CTA per layer, no count readback. Prefix-scan the slot and tile counts
// together. At most 8192 slots so there is no carry into the upper half.
// For V<=8 keep the CUDA gate's oct representation (q+64 stores slots 4..7).
// At V=9..16 q+64 could alias a real group: use batch.tiles instead.
__global__ __launch_bounds__(128) void plan_routes(const int32_t *ids, TrellisDedupPlan *p,
                                                  int slots, int bm, bool oct) {
  __shared__ U cursor[Experts], totals[4];
  const int e = threadIdx.x, w = e/32, l = e%32;
  cursor[e] = 0;
  __syncthreads();
  for (int j=e; j<slots; j+=Experts) atomicAdd(&cursor[ids[j]],1u);
  __syncthreads();
  int n = cursor[e], tiles = (n+bm-1)/bm;
  U inc = n | (tiles << 16), sum = inc;
  #pragma unroll
  for (int i=1; i<32; i*=2) {
    U v = __shfl_up(sum,i);
    if (l>=i) sum += v;
  }
  if (l==31) totals[w] = sum;
  __syncthreads();
  for (int i=0; i<w; ++i) sum += totals[i];
  if (e==Experts-1) {
    if (oct) { p->quad_cnt = sum>>16; p->pair_cnt = p->_qpad[0] = 0; }
    else p->tile_count = sum>>16;
  }
  const int off = (sum-inc)&65535, first = (sum-inc)>>16;
  cursor[e] = off;
  __syncthreads();
  for (int j=e; j<slots; j+=Experts) p->batch.slots[atomicAdd(&cursor[ids[j]],1u)] = j;
  __syncthreads();
  for (int t=0; t<tiles; ++t) {
    int q = first+t, start = off+t*bm, live = min(bm,n-t*bm);
    if (oct) {
      p->quad_exp[q]=e; p->quad_n[q]=live;
      for (int j=0; j<live; ++j) p->quad_s[q+(j/4)*OctStride][j%4]=p->batch.slots[start+j];
    } else p->batch.tiles[q] = (U(e)<<24) | (live<<16) | start;
  }
}

// ld4 plus the optional ld2 / ld4 tail exactly match swizzle_trellis_packed.
// Each lane owns a row. p is the high bitplane; the preceding 8 bits are
// enough to reconstruct all 9-bit states without a serial trellis walk.
struct Words { U p,a,b,c,d; };
template<int Bits>
STMOE_D void load_pair(const U *block, int lane, Words &lo, Words &hi) {
  uint4 x = reinterpret_cast<const uint4*>(block)[lane*(Bits==4?2:1)];
  lo.p=x.x; hi.p=x.y; lo.a=x.z; hi.a=x.w;
  if constexpr (Bits==3) {
    uint2 y = reinterpret_cast<const uint2*>(block+128)[lane];
    lo.b=y.x; hi.b=y.y;
  }
  if constexpr (Bits>=4) {
    uint4 y = reinterpret_cast<const uint4*>(block)[Bits==4?lane*2+1:32+lane];
    lo.b=y.x; hi.b=y.y; lo.c=y.z; hi.c=y.w;
  }
  if constexpr (Bits==5) {
    uint2 y = reinterpret_cast<const uint2*>(block+256)[lane];
    lo.d=y.x; hi.d=y.y;
  }
}
// hi = the 8 bits preceding this word followed by p[31:24]. Form it
// once, before either half of the fragment uses it.
STMOE_D U history(U prev,U p) { return __builtin_amdgcn_alignbit(prev,p,24); }
template<int J,int N=9> STMOE_D U state(U hi,U p) {
  return __builtin_amdgcn_ubfe(J<8?hi:p,J<8?7-J:31-J,N);
}
template<int Bits,int J> STMOE_D U choice(Words x) {
  if constexpr (Bits==2) return __builtin_amdgcn_ubfe(x.a,31-J,1);
  if constexpr (Bits==3) return __builtin_amdgcn_ubfe(J<16?x.a:x.b,2*(J%16),2);
  if constexpr (Bits==4) {
    // The last two choices occupy the spare bits of the three 10x3 words.
    if constexpr (J==30) return __builtin_amdgcn_ubfe(x.a,30,2) | (__builtin_amdgcn_ubfe(x.b,30,1)<<2);
    if constexpr (J==31) return __builtin_amdgcn_ubfe(x.b,31,1) | (__builtin_amdgcn_ubfe(x.c,30,2)<<1);
    return __builtin_amdgcn_ubfe(J<10?x.a:J<20?x.b:x.c,3*(J%10),3);
  }
  return __builtin_amdgcn_ubfe(J<8?x.a:J<16?x.b:J<24?x.c:x.d,4*(J%8),4);
}
// With a plain shift/OR LLVM folds the address scale back through both
// extracts, expanding each BFE into a shift and a mask on gfx1200.
template<int Shift> STMOE_D U join(U s,U c) {
  U idx;
  asm("v_lshl_or_b32 %0, %1, %2, %3" : "=v"(idx) : "v"(s), "n"(Shift), "v"(c));
  __builtin_assume(idx < 8192);  // All tables fit in 13 address bits.
  return idx;
}

struct Tables {
  const TrellisH4Tables *h4;
  const float *t2,*t3,*t4,*t5;
};
template<int Bits,bool Wmma>
STMOE_D const H *table16(const TrellisH4Tables *h) {
  if constexpr (Bits==2) return reinterpret_cast<const H*>(Wmma?h->b2_bf16_pair:h->b2_f16_pair);
  if constexpr (Bits==3) return Wmma?h->b3_bf16:h->b3_f16;
  if constexpr (Bits==4) return Wmma?h->b4_bf16:h->b4_f16;
  return Wmma?h->b5_bf16:h->b5_f16;
}
template<int Mode,int Bits,bool Wmma> STMOE_D const H *stage(const TrellisH4Tables *h,H *lds) {
  auto src=table16<Bits,Wmma>(h);
  constexpr int count = (Bits==2 ? 8192 : (256<<Bits));
  for (int i=threadIdx.x; i<count/8; i+=blockDim.x)
    reinterpret_cast<uint4*>(lds)[i]=reinterpret_cast<const uint4*>(src)[i];
  __syncthreads();
  return src;
}
// WMMA (Scalar=false) keeps all b2/b3/b4 reads in LDS (0 L0 gather stalls);
// scalar GEMV (Scalar=true) offloads 6/32 b3 and 10/32 b4 reads to L0 in parallel with FMA.
template<bool Scalar,int Bits,int J> constexpr bool cached() {
  if constexpr (!Scalar) return false;
  constexpr int n=Bits==2?16:32, i=Bits==2?J/2:J;
  constexpr int share=Bits==4?10:Bits==3?6:0;
  return i*share/n!=(i+1)*share/n;
}
// The scalar FP32 reference indexes individual weights even for b2.
// A group is 8 scalar weights or a full 16-weight WMMA fragment.
template<bool Scalar,int Bits,int J,int Count,bool Exact=false>
struct Gather {
  static constexpr bool pair=Bits==2 && !Exact;
  using T=std::conditional_t<Exact,float,std::conditional_t<pair,U,H>>;
  T v[pair?Count/2:Count];
  template<int I=0>
  STMOE_D void load(Words x,U hi,const H *lds,const H *global,const float *exact=nullptr) {
    constexpr int j=J+I;
    if constexpr (pair) {
      U idx=join<2>(state<j+1,10>(hi,x.p),__builtin_amdgcn_ubfe(x.a,30-j,2));
      v[I/2]=reinterpret_cast<const U*>(cached<Scalar,Bits,j>()?global:lds)[idx];
    } else {
      U idx=join<Bits-1>(state<j>(hi,x.p),choice<Bits,j>(x));
      if constexpr (Exact) v[I]=exact[idx];
      else v[I]=(cached<Scalar,Bits,j>()?global:lds)[idx];
    }
    constexpr int next=I+(pair?2:1);
    if constexpr (next<Count) load<next>(x,hi,lds,global,exact);
  }
  STMOE_D U packed(int i) const {
    if constexpr (pair) return v[i];
    else return __builtin_amdgcn_perm(v[2*i+1],v[2*i],0x05040100u);
  }
  STMOE_D float weight(int i) const {
    if constexpr (Exact) return v[i];
    else if constexpr (pair) return half_value(H(v[i/2]>>(16*(i%2))));
    else return half_value(v[i]);
  }
};
// A wave owns all K. Keep the original nine partials' FP32 add order in
// registers, not nine waves in LDS. After 2, 4 and 8 pieces carry upwards.
template<class T> STMOE_D T fold9(T (&tree)[3],T x,int i) {
  if (i==8) return tree[2]+x;
  if (!(i&1)) tree[0]=x;
  else if (!(i&2)) tree[1]=tree[0]+x;
  else {
    x=tree[1]+(tree[0]+x);
    tree[2]=i==3?x:tree[2]+x;
  }
  return x;
}

// Preserve the FP16 table and four separate FP32 chains for singletons.
// A BF16 dot2 would change both the table rounding and the reduction tree.
template<int Bits,int N,bool Exact,int J=0>
STMOE_D void scalar_chunk(Words x,U hi,const H *lds,const H *global,const float *exact,
                          const H *const (&input)[N],int k,float (&acc)[N][4]) {
  if constexpr (J!=0) __builtin_amdgcn_sched_barrier(0);
  H8 v[N];
  #pragma unroll
  for (int i=0;i<N;++i) {
    using Uniform = const H8 __attribute__((address_space(4)));
    if constexpr (N==1) v[i]=*((Uniform *)(input[i]+k+J));
    else v[i]=*reinterpret_cast<const volatile H8*>(input[i]+k+J);
  }
  Gather<true,Bits,J,8,Exact> g;
  g.load(x,hi,lds,global,exact);
  #pragma unroll
  for (int j=0;j<8;++j) {
    float a=g.weight(j);
    int chain=N==1?j%4:j%2;
    #pragma unroll
    for (int i=0;i<N;++i) acc[i][chain]=fmaf(a,fp(v[i][j]),acc[i][chain]);
  }
  if constexpr (J<24) scalar_chunk<Bits,N,Exact,J+8>(x,hi,lds,global,exact,input,k,acc);
}
template<int Bits,int N,bool Exact>
STMOE_D void gemv_multi(TrellisExpertMeta m,int rg,int lane,int stride,
                        const H *const (&input)[N],const H *lds,const H *global,
                        Tables tables,float (&result)[N],int parts=Pieces) {
  const U *base=m.words+rg*stride*(64*Bits);
  U prev=m.starts[rg*32+lane];
  const float *exact=Bits==2?tables.t2:Bits==3?tables.t3:Bits==4?tables.t4:tables.t5;
  float tree[N][3]={};
  Words next_a{},next_b{};
  load_pair<Bits>(base,lane,next_a,next_b);
  int cc=0;
  #pragma unroll 1
  for (int p=0;p<parts;++p) {
    float acc[N][4]={};
    #pragma unroll 1
    for (int j=0;j<stride/parts;++j,++cc) {
      Words a=next_a,b=next_b;
      if (cc+1<stride) load_pair<Bits>(base+(cc+1)*64*Bits,lane,next_a,next_b);
      #pragma unroll 1
      for (int h=0;h<2;++h) {
        Words w=h?b:a;
        scalar_chunk<Bits,N,Exact>(w,history(prev,w.p),lds,global,exact,input,64*cc+h*32,acc);
        prev=w.p;
      }
    }
    #pragma unroll
    for (int i=0;i<N;++i) {
      float sum=acc[i][0]+acc[i][1];
      if constexpr (N==1) sum+=acc[i][2]+acc[i][3];
      if (parts==Pieces) result[i]=fold9(tree[i],sum,p);
      else if (p==0) result[i]=sum;
      else result[i]+=sum;
    }
  }
}

// One lane decodes one whole row, then exchanges half a fragment with lane
// xor 16. This produces TWO 16-row B operands without reloading any words.
// A = tokens x K, B = 16 output rows x K. The two C vectors per token tile
// hold rows 0..15 and 16..31. Each lane owns eight token results per row.
template<int Bits,int J,int Tiles>
STMOE_D void step16(Words x,U hi,const H *lds,const H *global,
                    const H *const (&src)[Tiles],int k,F8 (&acc)[Tiles][2]) {
  const bool high=(threadIdx.x&16)!=0;
  Gather<false,Bits,J,16> g;
  g.load(x,hi,lds,global);
  U4 a,b;
  #pragma unroll
  for (int i=0;i<4;++i) {
    a[i]=g.packed(i); b[i]=g.packed(i+4);
  }
  U4 left,right;
  #pragma unroll
  for (int j=0; j<4; ++j) {
    // Identity selectors in the opposite 16-lane row implement lane xor 16.
    U send=high?a[j]:b[j];
    U peer=__builtin_amdgcn_permlanex16(send,send,0x76543210,0xfedcba98,true,false);
    left[j]=high?peer:a[j]; right[j]=high?b[j]:peer;
  }
  #pragma unroll
  for (int t=0; t<Tiles; ++t) {
    B8 input=*reinterpret_cast<const B8*>(src[t]+k+J);
    acc[t][0]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(input,__builtin_bit_cast(B8,left),acc[t][0]);
    acc[t][1]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(input,__builtin_bit_cast(B8,right),acc[t][1]);
  }
}
template<int Bits,bool Low,int Tiles>
STMOE_D void gemm(TrellisExpertMeta m,int rg,int lane,int stride,
                   const H *const (&src)[Tiles],H *lds,Tables tables,F8 (&acc)[Tiles][2]) {
  auto global=stage<0,Bits,true>(tables.h4,lds);
  const U *base=m.words+rg*stride*(64*Bits);
  U prev=m.starts[rg*32+lane];
  F8 tree[3]={};
  constexpr int parts=Low?Pieces:1;
  Words next_a{},next_b{};
  // Cache-only gathers use the registers otherwise held by lookahead.
  constexpr bool prefetch=Low;
  if constexpr (prefetch) load_pair<Bits>(base,lane,next_a,next_b);
  int cc=0;
  #pragma unroll 1
  for (int p=0;p<parts;++p) {
    if constexpr (Low) acc[0][0]=acc[0][1]=F8{};
    #pragma unroll 1
    for (int j=0;j<stride/parts;++j,++cc) {
      Words a{},b{};
      if constexpr (prefetch) {
        a=next_a; b=next_b;
        if (cc+1<stride) load_pair<Bits>(base+(cc+1)*64*Bits,lane,next_a,next_b);
      } else load_pair<Bits>(base+cc*64*Bits,lane,a,b);
      #pragma unroll 1
      for (int h=0;h<2;++h) {
        Words w=h?b:a;
        U hi=history(prev,w.p);
        step16<Bits,0>(w,hi,lds,global,src,64*cc+h*32,acc);
        // Compiler boundary only; keep the two 16-wide gathers disjoint.
        __builtin_amdgcn_sched_barrier(0);
        step16<Bits,16>(w,hi,lds,global,src,64*cc+h*32,acc);
        prev=w.p;
      }
    }
    // Both halves of A contain the same eight rows. Keep left results
    // on lanes 0..15 and right on 16..31, one vector of eight per lane.
    if constexpr (Low) acc[0][0]=fold9(tree,lane<16?acc[0][0]:acc[0][1],p);
  }
}
struct Job {
  const TrellisExpertMeta *metas;
  Tables tables;
  const H *input;
  H *output;
  const int32_t *ids;
  const float *weights;
  const TrellisDedupPlan *plan;
  float gc,uc;
  int tokens,mma_min;
};
struct Tail {
  U *cnt;
  const H *att,*part;
  H *res;
  Sconv4DecodeArgs dec;
  Sconv4VerifyArgs ver;
  bool verify;
};
// Decode writes the cache. Verify only emits speculative windows and keeps
// raw lags even for slot zero, whose numerical lags are defined to be zero.
template<class Args> STMOE_D float tap(const Args &sc,int ch,int j) {
  int64_t off=ch*sc.sw0+j*sc.sw1;
  return fp(sc.weight_bf16?sc.weight_bf16[off]:bf(sc.weight_f32[off]));
}
template<bool Verify,bool Single=false,class Args>
STMOE_D void convolve(Job job,Tail tail,const Args &s,int ch,H cur=0) {
  float w0=tap(s,ch,0), w1=tap(s,ch,1), w2=tap(s,ch,2), w3=tap(s,ch,3);
  H a=0,b=0,c=0;
  float v0=0,v1=0,v2=0;
  #pragma unroll 1
  for (int t=0; t<(Single?1:job.tokens); ++t) {
    int row=Verify?0:t;
    auto slot=s.indices[row];
    bool valid=s.mask[row]!=0 && slot>0;
    if (!Verify || t==0) {
      a=b=c=0;
      if (valid || (Verify && s.mask[row])) {
        auto src=s.cache_bf16+slot*s.sc0+ch;
        a=src[0]; b=src[s.sc1]; c=src[2*s.sc1];
      }
      v0=valid?fp(a):0; v1=valid?fp(b):0; v2=valid?fp(c):0;
    }
    if constexpr (!Single) {
      float sum=0;
      #pragma unroll
      for (int i=0; i<Routes; ++i) sum+=fp(job.output[(t*Routes+i)*Width+ch]);
      cur=bf(sum);
    }
    if constexpr (Verify) {
      if (s.window_bf16 && s.mask[0]) {
        int64_t r=s.window_rows?s.window_rows[0]:0;
        H *dst=s.window_bf16+r*s.swb+t*s.swt+ch;
        dst[0]=b; dst[s.sww]=c; dst[2*s.sww]=cur;
      }
    } else if (valid) {
      H *dst=s.cache_bf16+slot*s.sc0+ch;
      dst[0]=b; dst[s.sc1]=c; dst[2*s.sc1]=cur;
      if (s.track_mask && s.track_mask[t]) {
        dst=s.cache_bf16+s.track_indices[t]*s.sc0+ch;
        dst[0]=b; dst[s.sc1]=c; dst[2*s.sc1]=cur;
      }
    }
    float x=fp(cur);
    float z=fmaf(x,w3,fmaf(v2,w2,fmaf(v1,w1,fmaf(v0,w0,0.f))));
    float y=fp(bf((z+x)*s.scale));
    int idx=t*Width+ch;
    float r=fp(tail.att[idx]);
    if (tail.part) r=fp(tail.part[idx])+r;
    tail.res[idx]=bf(r+y);
    b=c; c=cur; v0=v1; v1=v2; v2=x;
  }
}
// The wave publishes all its slots together; the last wave inherits the
// previous releases and clears the counter before the next graph replay.
STMOE_D void finish_wave(Job job,Tail tail,int rg,int n) {
  int lane=threadIdx.x&31,last=0;
  __syncwarp();
  __atomic_signal_fence(__ATOMIC_RELEASE);
  if (!lane) {
    U *p=tail.cnt+rg;
    U prior=__hip_atomic_fetch_add(p,U(n),__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT);
    last=prior+n==job.tokens*Routes;
    if (last) __hip_atomic_store(p,0u,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
  }
  if (__shfl(last,0)) {
    __syncwarp();
    int ch=rg*32+lane;
    if (tail.verify) convolve<true>(job,tail,tail.ver,ch);
    else convolve<false>(job,tail,tail.dec,ch);
  }
}

template<bool Down,bool Batch>
STMOE_D void emit(Job j,float sum,float scale,int slot,int ch) {
  if constexpr (Down) {
    float val=Batch ? sum*(scale*j.weights[slot]) : (sum*scale)*j.weights[slot];
    j.output[slot*Width+ch]=bf(val);
  } else {
    float g=sum*scale,u=__shfl_xor(g,1);
    if (!(ch&1)) j.output[slot*Inter+ch/2]=activate(g,u,j.gc,j.uc);
  }
}
// The plan stays immutable through GU and DN. Uniform slot reads (GEMV and
// low-M stores) don't need an extra shared array or a second CTA barrier.
struct Tile {
  const TrellisDedupPlan *plan;
  int q,off;
  bool oct;
  STMOE_D int slot(int i) const {
    if (!plan) return q;
    return oct?plan->quad_s[q+(i/4)*OctStride][i%4]:plan->batch.slots[off+i];
  }
};

template<int N,bool Down,bool Exact>
STMOE_D void project_scalar(Job j,TrellisExpertMeta m,Tile tile,int rg,int lane,H *lut,int live=N) {
  const H *x[N];
  int slots[N];
  #pragma unroll
  for (int i=0;i<N;++i) {
    int s=slots[i]=__builtin_amdgcn_readfirstlane(tile.slot(i<live?i:0));
    x[i]=j.input+(Down?s*Inter:(s/Routes)*Width);
  }
  float val[N]={};
  constexpr int stride=(Down?Inter:Width)/64;
  #define STMOE_GEMV(B) case B: { \
    auto global=Exact?nullptr:stage<0,B,false>(j.tables.h4,lut); \
    gemv_multi<B,N,Exact>(m,rg,lane,stride,x,lut,global,j.tables,val); break; }
  switch (m.bits) { STMOE_GEMV(2) STMOE_GEMV(3) STMOE_GEMV(4) STMOE_GEMV(5) default:return; }
  #undef STMOE_GEMV
  #pragma unroll
  for (int i=0;i<N;++i) if (i<live) emit<Down,false>(j,val[i],m.scale,slots[i],rg*32+lane);
}

// Each Wave32 walks all K for 32 rows; the only CTA sync stages the LUT.
// A single token has just eight experts, so halve the GU block for more CTAs.
// The 16-wave scheduler hint keeps small-M under 96 VGPRs on gfx1200.
template<int BM,bool Down,bool Exact=false,int Waves=8>
__global__ __attribute__((amdgpu_waves_per_eu(!Exact && BM==8 && Waves==8?16:8)))
__launch_bounds__(Waves*32) void project(Job job,Tail tail) {
  constexpr bool low=BM==8,one=Waves==4;
  constexpr int tiles=low?1:BM/16;
  constexpr int stride=(Down?Inter:Width)/64;
  __shared__ __align__(16) H lut[Exact?1:8192];
  int tid=threadIdx.x,lane=tid&31,rg=blockIdx.x*Waves+(tid>>5);
  int q=blockIdx.y,e,n;
  auto p=job.plan;
  Tile tile{p,q,0,low && job.tokens<=8};
  if (one || Exact || (low && !p)) {
    n=1; e=job.ids[q]; tile.plan=nullptr;
  } else if (tile.oct) {
    if (q>=p->quad_cnt) return;
    e=p->quad_exp[q]; n=p->quad_n[q];
  } else {
    if (q>=p->tile_count) return;
    U desc=p->batch.tiles[q]; e=desc>>24; n=(desc>>16)&255; tile.off=desc&65535;
  }
  auto m=job.metas[e];
  if constexpr (one || Exact) {
    project_scalar<1,Down,Exact>(job,m,tile,rg,lane,lut);
  } else if (low && n<job.mma_min) {
    if (n==1) project_scalar<1,Down,false>(job,m,tile,rg,lane,lut);
    else project_scalar<3,Down,false>(job,m,tile,rg,lane,lut,n);
  } else {
    const H *src[tiles];
    #pragma unroll
    for (int t=0;t<tiles;++t) {
      int idx=t*16+(lane&(low?7:15));
      int sl=tile.slot(idx<n?idx:0);
      src[t]=job.input+(Down?sl*Inter:(sl/Routes)*Width)+(lane/16)*8;
    }
    F8 acc[tiles][2]={};
    #define STMOE_GEMM(B) case B: gemm<B,low>(m,rg,lane,stride,src,lut,job.tables,acc); break;
    switch (m.bits) { STMOE_GEMM(2) STMOE_GEMM(3) STMOE_GEMM(4) STMOE_GEMM(5) default:return; }
    #undef STMOE_GEMM
    #pragma unroll
    for (int t=0;t<tiles;++t) {
      #pragma unroll
      for (int i=0;i<8;++i) {
        int idx=low?i:t*16+(lane/16)*8+i;
        if (idx<n) {
          int sl=tile.slot(idx);
          if constexpr (low) emit<Down,false>(job,acc[0][0][i],m.scale,sl,rg*32+lane);
          else {
            int ch=rg*32+(lane&15);
            emit<Down,true>(job,acc[t][0][i],m.scale,sl,ch);
            emit<Down,true>(job,acc[t][1][i],m.scale,sl,ch+16);
          }
        }
      }
    }
  }
  if constexpr (low && Down) if (tail.cnt) finish_wave(job,tail,rg,n);
}

// Each wave handles a different expert. Stages b3 (4 KB) + b4 (8 KB) in LDS.
__global__ __attribute__((amdgpu_waves_per_eu(8)))
__launch_bounds__(256) void dn_combine_one(Job j,H *out,Tail tail) {
  __shared__ __align__(16) H lut[2048+4096];
  __shared__ float sums[Routes][32];
  int tid=threadIdx.x,lane=tid%32,slot=tid/32,rg=blockIdx.x,ch=rg*32+lane;
  auto m=j.metas[j.ids[slot]];
  const H *x[1]={j.input+slot*Inter};
  {
    auto t3=table16<3,false>(j.tables.h4),t4=table16<4,false>(j.tables.h4);
    reinterpret_cast<uint4*>(lut)[tid]=reinterpret_cast<const uint4*>(t3)[tid];
    #pragma unroll
    for (int i=tid;i<512;i+=256)
      reinterpret_cast<uint4*>(lut+2048)[i]=reinterpret_cast<const uint4*>(t4)[i];
    __syncthreads();
  }
  float sum[1]={};
  // Forward combine used two partials; fused decode/verify used nine.
  #define STMOE_ONE(B) case B: { auto src=table16<B,false>(j.tables.h4); \
    const H *table=src; \
    if constexpr (B==3) table=lut; \
    if constexpr (B==4) table=lut+2048; \
    gemv_multi<B,1,false>(m,rg,lane,Inter/64,x,table,src,j.tables,sum,out?2:Pieces); break; }
  switch (m.bits) { STMOE_ONE(2) STMOE_ONE(3) STMOE_ONE(4) STMOE_ONE(5) default:return; }
  #undef STMOE_ONE
  H val=bf((sum[0]*m.scale)*j.weights[slot]);
  sums[slot][lane]=fp(val);
  if (out || tail.verify) j.output[slot*Width+ch]=val;
  __syncthreads();
  if (!slot) {
    float z=0;
    #pragma unroll
    for (int i=0;i<Routes;++i) z+=sums[i][lane];
    H cur=bf(z);
    if (out) out[ch]=cur;
    else if (tail.verify) convolve<true,true>(j,tail,tail.ver,ch,cur);
    else convolve<false,true>(j,tail,tail.dec,ch,cur);
  }
}
__global__ __launch_bounds__(288) void combine_topk(const H *routed,H *out) {
  int v=threadIdx.x,t=blockIdx.x;
  F8 acc={};
  #pragma unroll
  for(int r=0;r<Routes;++r) {
    H8 x=reinterpret_cast<const H8*>(routed)[(t*Routes+r)*(Width/8)+v];
    #pragma unroll
    for(int i=0;i<8;++i) acc[i]+=fp(x[i]);
  }
  H8 y;
  #pragma unroll
  for(int i=0;i<8;++i) y[i]=bf(acc[i]);
  reinterpret_cast<H8*>(out)[t*(Width/8)+v]=y;
}
#undef STMOE_D

template<int BM,bool Exact=false>
inline int run(Job gu,Job dn,Tail tail,H *combined,hipStream_t stream) {
  constexpr int waves=8;
  int slots=gu.tokens*Routes;
  int upper=BM==8?slots:Experts+slots/BM;
  dim3 grid(Groups/waves,upper);
  if (BM==8 && !Exact && gu.tokens==1)
    project<8,false,false,4><<<dim3(Groups/4,Routes),128,0,stream>>>(gu,{});
  else project<BM,false,Exact,waves><<<grid,waves*32,0,stream>>>(gu,{});
  if (hipGetLastError()!=hipSuccess) return -17;
  if (BM==8 && !Exact && gu.tokens==1 && (combined || tail.cnt)) {
    dn_combine_one<<<Groups,256,0,stream>>>(dn,combined,tail);
    return hipGetLastError()==hipSuccess?0:-18;
  }
  project<BM,true,Exact,waves><<<grid,waves*32,0,stream>>>(dn,tail);
  if (hipGetLastError()!=hipSuccess) return -18;
  if (combined) {
    combine_topk<<<gu.tokens,Width/8,0,stream>>>(dn.output,combined);
    if (hipGetLastError()!=hipSuccess) return -30;
  }
  return 0;
}
inline int dispatch(const TrellisExpertMeta *gu,const TrellisExpertMeta *dn,Tables tables,
                    const H *x,const int32_t *ids,const float *weights,H *act,H *routed,
                    H *combined,TrellisDedupPlan *plan,int tokens,float gc,float uc,
                    bool exact,bool ready,Tail tail,void *stream_ptr) {
  auto stream=reinterpret_cast<hipStream_t>(stream_ptr);
  if (tokens>16 && !plan) return -3;
  static const int mma_min=[] {
    auto s=std::getenv("SGLANG_TRELLIS_HIP_MOE_MMA_MIN");
    int v=s?std::atoi(s):0;
    return v==3 || v==4?v:2;
  }();
  static const int override_bm=[] {
    auto s=std::getenv("SGLANG_TRELLIS_HIP_MOE_BM");
    int v=s?std::atoi(s):0;
    return v==16 || v==32 || v==64?v:0;
  }();
  // Keep CUDA's batch crossover points until tuned on RDNA.
  for (int base=0;base<tokens;base+=Chunk) {
    int b=tokens-base<Chunk?tokens-base:Chunk;
    int bm=b<=16?8:override_bm?override_bm:b>=480?64:b>=96?32:16;
    size_t slot=size_t(base)*Routes;
    auto p=b>1 && !(exact && bm==8)?plan:nullptr;
    if (p && !ready) {
      plan_routes<<<1,128,0,stream>>>(ids+slot,p,b*Routes,bm,b<=8);
      if (hipGetLastError()!=hipSuccess) return -16;
    }
    Job a{gu,tables,x+size_t(base)*Width,act,ids+slot,weights+slot,p,gc,uc,b,mma_min};
    Job d{dn,tables,act,routed+slot*Width,ids+slot,weights+slot,p,gc,uc,b,mma_min};
    H *y=combined?combined+size_t(base)*Width:nullptr;
    int rc=bm==64?run<64>(a,d,tail,y,stream):bm==32?run<32>(a,d,tail,y,stream):
           bm==16?run<16>(a,d,tail,y,stream):exact?run<8,true>(a,d,tail,y,stream):
           run<8>(a,d,tail,y,stream);
    if (rc) return rc;
  }
  return 0;
}
} // namespace sglang_trellis::hip_moe

namespace sglang_trellis::hip {
extern "C" {
size_t st_trellis_dedup_plan_bytes() { return sizeof(TrellisDedupPlan); }
size_t st_trellis_expert_meta_bytes() { return sizeof(TrellisExpertMeta); }
int st_trellis_moe_forward(
    const TrellisExpertMeta *gu_metas,
    const TrellisExpertMeta *dn_metas,
    const TrellisH4Tables *h4_tables,
    const float *tbl2_f32,
    const float *tbl3_f32,
    const float *tbl4_f32,
    const float *tbl5_f32,
    const uint16_t *x_bf16,
    const int32_t *topk_ids,
    const float *topk_weights,
    uint16_t *act_bf16,
    uint16_t *routed_bf16,
    uint16_t *out_bf16,
    void *dedup_plan_buf,
    int B,
    float gate_cap,
    float up_cap,
    int combine,
    int exact_f32_tables,
    int b3_scalar_mode,
    int use_pdl,
    void *stream_ptr)
{
  if (!gu_metas || !dn_metas || !h4_tables || !tbl2_f32 || !tbl3_f32 || !tbl4_f32 || !tbl5_f32 ||
      !x_bf16 || !topk_ids || !topk_weights || !act_bf16 || !routed_bf16)
    return -1;
  if (combine != 0 && !out_bf16) return -2;
  if (B <= 0) return 0;
  // HIP uses ordered stream launches; b3 uses the direct LUT, not H4 approximation.
  (void)use_pdl; (void)b3_scalar_mode;
  return hip_moe::dispatch(gu_metas,dn_metas,{h4_tables,tbl2_f32,tbl3_f32,tbl4_f32,tbl5_f32},
      x_bf16,topk_ids,topk_weights,act_bf16,routed_bf16,combine?out_bf16:nullptr,
      static_cast<TrellisDedupPlan*>(dedup_plan_buf),B,gate_cap,up_cap,
      exact_f32_tables,false,{},stream_ptr);
}
int st_trellis_moe_decode_fused_sconv4(
    const TrellisExpertMeta *gu_metas,
    const TrellisExpertMeta *dn_metas,
    const TrellisH4Tables *h4_tables,
    const float *tbl2_f32,
    const float *tbl3_f32,
    const float *tbl4_f32,
    const float *tbl5_f32,
    const uint16_t *x_bf16,
    const int32_t *topk_ids,
    const float *topk_weights,
    uint16_t *act_bf16,
    float *dn_part,
    uint32_t *dn_cnt,
    uint32_t *slot_bar,
    void *dedup_plan_buf,
    const uint16_t *sconv_w_bf16,
    const float *sconv_w_f32,
    int64_t sw0,
    int64_t sw1,
    uint16_t *cache_bf16,
    int64_t sc0,
    int64_t sc1,
    const int64_t *indices,
    const uint8_t *mask,
    const uint8_t *track_mask,
    const int64_t *track_indices,
    float sconv_scale,
    const uint16_t *attention,
    const uint16_t *partial,
    uint16_t *out_res,
    int B,
    float gate_cap,
    float up_cap,
    int exact_f32_tables,
    int b3_scalar_mode,
    int use_pdl,
    void *stream_ptr)
{
  if (!gu_metas || !dn_metas || !h4_tables || !tbl2_f32 || !tbl3_f32 || !tbl4_f32 || !tbl5_f32 ||
      !x_bf16 || !topk_ids || !topk_weights || !act_bf16 || !dn_part || !dn_cnt ||
      (!sconv_w_bf16 && !sconv_w_f32) || !cache_bf16 || !indices || !mask || !attention || !out_res)
    return -1;
  if (B <= 0 || B > kLowMMaxTokens) return -2;
  (void)use_pdl; (void)b3_scalar_mode; (void)slot_bar;
  hip_moe::Tail tail{};
  tail.cnt=dn_cnt; tail.att=attention; tail.part=partial; tail.res=out_res;
  tail.dec={sconv_w_bf16,sconv_w_f32,sw0,sw1,cache_bf16,sc0,sc1,
            indices,mask,track_mask,track_indices,sconv_scale};
  // Contributions round to BF16 before the top-8 sum; the float scratch has
  // twice the capacity required. This ABI always combines before convolution.
  return hip_moe::dispatch(gu_metas,dn_metas,{h4_tables,tbl2_f32,tbl3_f32,tbl4_f32,tbl5_f32},
      x_bf16,topk_ids,topk_weights,act_bf16,reinterpret_cast<uint16_t*>(dn_part),nullptr,
      static_cast<TrellisDedupPlan*>(dedup_plan_buf),B,gate_cap,up_cap,
      exact_f32_tables,false,tail,stream_ptr);
}
int st_trellis_moe_verify_fused_sconv4(
    const TrellisExpertMeta *gu_metas, const TrellisExpertMeta *dn_metas,
    const TrellisH4Tables *h4, const uint16_t *x, const int32_t *ids, const float *weights,
    TrellisDedupPlan *plan, uint16_t *act, uint16_t *dn_part, uint32_t *dn_cnt,
    const Sconv4VerifyArgs *sc, const uint16_t *attention, const uint16_t *partial,
    uint16_t *out, int V, float gate_cap, float up_cap, int plan_ready, int use_pdl, void *stream_ptr)
{
  if (!gu_metas || !dn_metas || !h4 || !x || !ids || !weights || !plan || !act || !dn_part ||
      !dn_cnt || !sc || !attention || !out || V < 1 || V > 8) return -1;
  if (plan_ready && V<2) return -2;
  (void)use_pdl;
  hip_moe::Tail tail{};
  tail.cnt=dn_cnt; tail.att=attention; tail.part=partial; tail.res=out;
  tail.verify=true; tail.ver=*sc;
  return hip_moe::dispatch(gu_metas,dn_metas,{h4,nullptr,nullptr,nullptr,nullptr},
      x,ids,weights,act,dn_part,nullptr,plan,V,gate_cap,up_cap,false,plan_ready,tail,stream_ptr);
}
} // extern "C"
} // namespace sglang_trellis::hip
