#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#define HIP_CHECK(expr) do { hipError_t e = (expr); if (e != hipSuccess) { \
  std::fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e)); std::exit(1); }} while (0)
#define HIPBLAS_CHECK(expr) do { hipblasStatus_t s = (expr); if (s != HIPBLAS_STATUS_SUCCESS) { \
  std::fprintf(stderr, "hipBLAS error %s:%d: %d\n", __FILE__, __LINE__, static_cast<int>(s)); std::exit(1); }} while (0)

static constexpr int S = 256;
static constexpr int H = 1152;
static constexpr int HEADS = 16;
static constexpr int HD = 72;
static constexpr int I_PAD = 4352;
static constexpr int I_REAL = 4304;
static constexpr int TILE = 1152;
static constexpr int MAX_LINEAR_CACHE_SLOTS = 256;

__global__ void layernorm_kernel(const float* x, const float* gamma, const float* beta, float* y, float eps) {
  int row = blockIdx.x;
  int tid = threadIdx.x;
  __shared__ float scratch[256];
  float sum = 0.0f;
  for (int i = tid; i < H; i += blockDim.x) sum += x[row * H + i];
  scratch[tid] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) scratch[tid] += scratch[tid + stride];
    __syncthreads();
  }
  float mean = scratch[0] / H;
  float varsum = 0.0f;
  for (int i = tid; i < H; i += blockDim.x) {
    float v = x[row * H + i] - mean;
    varsum += v * v;
  }
  scratch[tid] = varsum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) scratch[tid] += scratch[tid + stride];
    __syncthreads();
  }
  float inv = rsqrtf(scratch[0] / H + eps);
  for (int i = tid; i < H; i += blockDim.x) {
    y[row * H + i] = (x[row * H + i] - mean) * inv * gamma[i] + beta[i];
  }
}

__global__ void add_bias_to_heads_kernel(const float* x, const float* bias, float* heads) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = S * H;
  if (idx >= total) return;
  int seq = idx / H;
  int hidden = idx - seq * H;
  int head = hidden / HD;
  int d = hidden - head * HD;
  heads[(head * S + seq) * HD + d] = x[idx] + bias[hidden];
}

__global__ void qkv_padded_to_heads_kernel(
    const float* qkv, const float* qb, const float* kb, const float* vb,
    float* qh, float* kh, float* vh) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = S * H;
  if (idx >= total) return;
  int seq = idx / H;
  int hidden = idx - seq * H;
  int head = hidden / HD;
  int d = hidden - head * HD;
  int out_idx = (head * S + seq) * HD + d;
  int base = seq * I_PAD;
  qh[out_idx] = qkv[base + hidden] + qb[hidden];
  kh[out_idx] = qkv[base + H + hidden] + kb[hidden];
  vh[out_idx] = qkv[base + 2 * H + hidden] + vb[hidden];
}

__global__ void heads_to_hidden_add_bias_residual_kernel(
    const float* heads, const float* bias, const float* residual, float* attn, float* after) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = S * H;
  if (idx >= total) return;
  int seq = idx / H;
  int hidden = idx - seq * H;
  int head = hidden / HD;
  int d = hidden - head * HD;
  float y = heads[(head * S + seq) * HD + d] + bias[hidden];
  attn[idx] = y;
  after[idx] = residual[idx] + y;
}

__global__ void hidden_add_bias_residual_kernel(
    const float* x, const float* bias, const float* residual, float* y, float* after) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = S * H;
  if (idx >= total) return;
  int hidden = idx % H;
  float v = x[idx] + bias[hidden];
  y[idx] = v;
  after[idx] = residual[idx] + v;
}

__global__ void heads_to_hidden_kernel(const float* heads, float* hidden) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = S * H;
  if (idx >= total) return;
  int seq = idx / H;
  int hidden_idx = idx - seq * H;
  int head = hidden_idx / HD;
  int d = hidden_idx - head * HD;
  hidden[idx] = heads[(head * S + seq) * HD + d];
}

__global__ void hidden_to_heads_kernel(const float* hidden, float* heads) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = S * H;
  if (idx >= total) return;
  int seq = idx / H;
  int hidden_idx = idx - seq * H;
  int head = hidden_idx / HD;
  int d = hidden_idx - head * HD;
  heads[(head * S + seq) * HD + d] = hidden[idx];
}

__global__ void softmax_av_kernel(float* scores, const float* v, float* out) {
  int row = blockIdx.x;
  int head = row / S;
  int qi = row - head * S;
  int tid = threadIdx.x;
  float* r = scores + row * S;
  volatile __shared__ float scratch[256];
  volatile __shared__ float probs[256];
  float m = -INFINITY;
  for (int i = tid; i < S; i += blockDim.x) m = fmaxf(m, r[i]);
  scratch[tid] = m;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) scratch[tid] = fmaxf(scratch[tid], scratch[tid + stride]);
    __syncthreads();
  }
  m = scratch[0];
  float sum = 0.0f;
  for (int i = tid; i < S; i += blockDim.x) {
    float e = expf(r[i] - m);
    probs[i] = e;
    sum += e;
  }
  scratch[tid] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) scratch[tid] += scratch[tid + stride];
    __syncthreads();
  }
  float inv = 1.0f / scratch[0];
  for (int d = tid; d < HD; d += blockDim.x) {
    float acc = 0.0f;
    const float* vh = v + head * S * HD;
    for (int j = 0; j < S; ++j) acc += (probs[j] * inv) * vh[j * HD + d];
    out[(head * S + qi) * HD + d] = acc;
  }
}

__global__ void attention_heads_reference_kernel(const float* q, const float* k, const float* v, float* hidden) {
  int row = blockIdx.x;
  int head = row / S;
  int qi = row - head * S;
  const float scale = rsqrtf((float)HD);
  const float* qh = q + (head * S + qi) * HD;
  const float* kh = k + head * S * HD;
  const float* vh = v + head * S * HD;
  float scores[S];
  float m = -INFINITY;
  for (int j = 0; j < S; ++j) {
    float acc = 0.0f;
    const float* kj = kh + j * HD;
    for (int d = 0; d < HD; ++d) acc += qh[d] * kj[d];
    float s = acc * scale;
    scores[j] = s;
    m = fmaxf(m, s);
  }
  float denom = 0.0f;
  for (int j = 0; j < S; ++j) {
    float e = expf(scores[j] - m);
    scores[j] = e;
    denom += e;
  }
  float inv = 1.0f / denom;
  for (int d = 0; d < HD; ++d) {
    float acc = 0.0f;
    for (int j = 0; j < S; ++j) acc += (scores[j] * inv) * vh[j * HD + d];
    hidden[qi * H + head * HD + d] = acc;
  }
}

__global__ void attention_heads_parallel_kernel(const float* q, const float* k, const float* v, float* heads) {
  int row = blockIdx.x;
  int head = row / S;
  int qi = row - head * S;
  int tid = threadIdx.x;
  const float scale = rsqrtf((float)HD);
  const float* qh = q + (head * S + qi) * HD;
  const float* kh = k + head * S * HD;
  const float* vh = v + head * S * HD;
  __shared__ float scores[S];
  __shared__ float red[256];

  float score = -INFINITY;
  if (tid < S) {
    const float* kj = kh + tid * HD;
    float acc = 0.0f;
    for (int d = 0; d < HD; ++d) acc += qh[d] * kj[d];
    score = acc * scale;
    scores[tid] = score;
  }
  red[tid] = score;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) red[tid] = fmaxf(red[tid], red[tid + stride]);
    __syncthreads();
  }
  float m = red[0];
  float e = 0.0f;
  if (tid < S) {
    e = expf(scores[tid] - m);
    scores[tid] = e;
  }
  red[tid] = e;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) red[tid] += red[tid + stride];
    __syncthreads();
  }
  float inv = 1.0f / red[0];
  for (int d = tid; d < HD; d += blockDim.x) {
    float acc = 0.0f;
    for (int j = 0; j < S; ++j) acc += (scores[j] * inv) * vh[j * HD + d];
    heads[(head * S + qi) * HD + d] = acc;
  }
}

__global__ void attention_heads_score_reference_kernel(const float* q, const float* k, float* scores) {
  int row = blockIdx.x;
  int head = row / S;
  int qi = row - head * S;
  const float scale = rsqrtf((float)HD);
  const float* qh = q + (head * S + qi) * HD;
  const float* kh = k + head * S * HD;
  float* out = scores + (head * S + qi) * S;
  for (int j = 0; j < S; ++j) {
    const float* kj = kh + j * HD;
    float acc = 0.0f;
    for (int d = 0; d < HD; ++d) acc += qh[d] * kj[d];
    out[j] = acc * scale;
  }
}

__global__ void attention_naive_hidden_kernel(
    const float* q, const float* k, const float* v,
    const float* qb, const float* kb, const float* vb,
    float* hidden) {
  int hq = blockIdx.x;
  int head = hq / S;
  int qi = hq - head * S;
  int tid = threadIdx.x;
  __shared__ float scores[S];
  float scale = rsqrtf((float)HD);
  if (tid < S) {
    float acc = 0.0f;
    int qbase = qi * H + head * HD;
    int kbase = tid * H + head * HD;
    int bbase = head * HD;
    for (int d = 0; d < HD; ++d) {
      acc += (q[qbase + d] + qb[bbase + d]) * (k[kbase + d] + kb[bbase + d]);
    }
    scores[tid] = acc * scale;
  }
  __syncthreads();
  __shared__ float red[256];
  float m = -INFINITY;
  for (int i = tid; i < S; i += blockDim.x) m = fmaxf(m, scores[i]);
  red[tid] = m;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) red[tid] = fmaxf(red[tid], red[tid + stride]);
    __syncthreads();
  }
  m = red[0];
  float sum = 0.0f;
  for (int i = tid; i < S; i += blockDim.x) {
    float e = expf(scores[i] - m);
    scores[i] = e;
    sum += e;
  }
  red[tid] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) red[tid] += red[tid + stride];
    __syncthreads();
  }
  float inv = 1.0f / red[0];
  for (int d = tid; d < HD; d += blockDim.x) {
    float acc = 0.0f;
    int bbase = head * HD;
    for (int j = 0; j < S; ++j) {
      acc += (scores[j] * inv) * (v[j * H + bbase + d] + vb[bbase + d]);
    }
    hidden[qi * H + bbase + d] = acc;
  }
}

__global__ void gelu_tiles_kernel(const float* fc1, const float* bias, float* t0, float* t1, float* t2, float* t3) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = S * I_REAL;
  if (idx >= total) return;
  int s = idx / I_REAL;
  int j = idx - s * I_REAL;
  float x = fc1[s * I_PAD + j] + bias[j];
  float y = 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
  int tile = j / TILE;
  int off = j - tile * TILE;
  float* out = tile == 0 ? t0 : (tile == 1 ? t1 : (tile == 2 ? t2 : t3));
  out[s * TILE + off] = y;
}

__global__ void pad_i_real_to_i_pad_kernel(const float* compact, float* padded) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = S * I_PAD;
  if (idx >= total) return;
  int s = idx / I_PAD;
  int j = idx - s * I_PAD;
  padded[idx] = j < I_REAL ? compact[s * I_REAL + j] : 0.0f;
}

__global__ void tiles_to_i_real_kernel(const float* t0, const float* t1, const float* t2, const float* t3, float* compact) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = S * I_REAL;
  if (idx >= total) return;
  int s = idx / I_REAL;
  int j = idx - s * I_REAL;
  int tile = j / TILE;
  int off = j - tile * TILE;
  const float* src = tile == 0 ? t0 : (tile == 1 ? t1 : (tile == 2 ? t2 : t3));
  compact[idx] = src[s * TILE + off];
}

__global__ void sum_full_kernel(const float* t0, const float* t1, const float* t2, const float* t3,
                                const float* bias, const float* after, float* mlp, float* full) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = S * H;
  if (idx >= total) return;
  int h = idx % H;
  float y = t0[idx] + t1[idx] + t2[idx] + t3[idx] + bias[h];
  mlp[idx] = y;
  full[idx] = after[idx] + y;
}

__device__ __forceinline__ uint16_t fp32_to_bf16_rne_bits(float x) {
  union {
    float f;
    uint32_t u;
  } v;
  v.f = x;
  const uint32_t lsb = (v.u >> 16) & 1u;
  v.u += 0x7fffu + lsb;
  return static_cast<uint16_t>(v.u >> 16);
}

__device__ __forceinline__ float bf16_bits_to_fp32(uint16_t x) {
  union {
    uint32_t u;
    float f;
  } v;
  v.u = static_cast<uint32_t>(x) << 16;
  return v.f;
}

__global__ void fp32_to_bf16_rne_kernel(const float* x, uint16_t* y, int total) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  y[idx] = fp32_to_bf16_rne_bits(x[idx]);
}

__global__ void sum_full_bf16_kernel(
    const uint16_t* t0, const uint16_t* t1, const uint16_t* t2, const uint16_t* t3,
    const float* bias, const float* after, float* mlp, float* full) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = S * H;
  if (idx >= total) return;
  int h = idx % H;
  float y = bf16_bits_to_fp32(t0[idx]) + bf16_bits_to_fp32(t1[idx]) +
            bf16_bits_to_fp32(t2[idx]) + bf16_bits_to_fp32(t3[idx]) + bias[h];
  mlp[idx] = y;
  full[idx] = after[idx] + y;
}

__global__ void linear_add_bias_kernel(float* y, const float* bias, int m, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = m * n;
  if (idx >= total) return;
  y[idx] += bias[idx % n];
}

struct LinearCacheSlot {
  bool ready = false;
  int k = 0;
  int n = 0;
  float *w = nullptr, *bias = nullptr;
  float *hw = nullptr, *hbias = nullptr;
  size_t w_cap = 0;
  size_t bias_cap = 0;
};

struct SiglipWorkspace {
  bool ready = false;
  int staging = 0;
  hipblasHandle_t handle = nullptr;
  float *a = nullptr, *b = nullptr, *c = nullptr, *d = nullptr;
  float *e = nullptr, *f = nullptr, *g = nullptr, *h = nullptr;
  float *bias_h = nullptr, *bias_i = nullptr;
  float *scores = nullptr;
  float *lin_x = nullptr, *lin_w = nullptr, *lin_bias = nullptr, *lin_y = nullptr;
  uint16_t *u0 = nullptr, *u1 = nullptr, *u2 = nullptr, *u3 = nullptr;
  float *ha = nullptr, *hb = nullptr, *hc = nullptr, *hd = nullptr;
  float *he = nullptr, *hf = nullptr, *hg = nullptr, *hh = nullptr;
  float *hbias_h = nullptr, *hbias_i = nullptr;
  float *hlin_x = nullptr, *hlin_w = nullptr, *hlin_bias = nullptr, *hlin_y = nullptr;
  size_t lin_x_cap = 0;
  size_t lin_w_cap = 0;
  size_t lin_bias_cap = 0;
  size_t lin_y_cap = 0;
  LinearCacheSlot linear_cache[MAX_LINEAR_CACHE_SLOTS];
};

static SiglipWorkspace ws;

enum StagingMode {
  STAGING_DEVICE = 0,
  STAGING_PINNED = 1,
  STAGING_MANAGED = 2,
};

static int parse_staging_mode() {
  const char* env = std::getenv("SIGLIP_GPU_STAGING");
  if (env == nullptr) return STAGING_DEVICE;
  std::string mode(env);
  if (mode == "pinned") return STAGING_PINNED;
  if (mode == "managed") return STAGING_MANAGED;
  return STAGING_DEVICE;
}

static void alloc_main(float** ptr, size_t count, int staging) {
  if (staging == STAGING_MANAGED) {
    HIP_CHECK(hipMallocManaged(ptr, sizeof(float) * count));
  } else {
    HIP_CHECK(hipMalloc(ptr, sizeof(float) * count));
  }
}

static void alloc_host_stage(float** ptr, size_t count, int staging) {
  if (staging == STAGING_PINNED) {
    HIP_CHECK(hipHostMalloc(ptr, sizeof(float) * count, hipHostMallocDefault));
  } else {
    *ptr = nullptr;
  }
}

static void copy_in(float* dev, float* pinned, const float* src, size_t count) {
  const size_t bytes = sizeof(float) * count;
  if (ws.staging == STAGING_MANAGED) {
    std::memcpy(dev, src, bytes);
  } else if (ws.staging == STAGING_PINNED) {
    std::memcpy(pinned, src, bytes);
    HIP_CHECK(hipMemcpy(dev, pinned, bytes, hipMemcpyHostToDevice));
  } else {
    HIP_CHECK(hipMemcpy(dev, src, bytes, hipMemcpyHostToDevice));
  }
}

static void copy_out(float* dst, const float* dev, float* pinned, size_t count) {
  const size_t bytes = sizeof(float) * count;
  if (ws.staging == STAGING_MANAGED) {
    std::memcpy(dst, dev, bytes);
  } else if (ws.staging == STAGING_PINNED) {
    HIP_CHECK(hipMemcpy(pinned, dev, bytes, hipMemcpyDeviceToHost));
    std::memcpy(dst, pinned, bytes);
  } else {
    HIP_CHECK(hipMemcpy(dst, dev, bytes, hipMemcpyDeviceToHost));
  }
}

static void copy_in_u16(uint16_t* dev, const uint16_t* src, size_t count) {
  HIP_CHECK(hipMemcpy(dev, src, sizeof(uint16_t) * count, hipMemcpyHostToDevice));
}

static void copy_out_u16(uint16_t* dst, const uint16_t* dev, size_t count) {
  HIP_CHECK(hipMemcpy(dst, dev, sizeof(uint16_t) * count, hipMemcpyDeviceToHost));
}

static void copy_out_valid_cols_zero_tail(
    float* dst, const float* dev, float* pinned, size_t rows, size_t valid_cols, size_t pitch_cols) {
  const size_t width_bytes = sizeof(float) * valid_cols;
  const size_t pitch_bytes = sizeof(float) * pitch_cols;
  if (ws.staging == STAGING_MANAGED) {
    for (size_t row = 0; row < rows; ++row) {
      std::memcpy(dst + row * pitch_cols, dev + row * pitch_cols, width_bytes);
    }
  } else if (ws.staging == STAGING_PINNED) {
    HIP_CHECK(hipMemcpy2D(
        pinned, pitch_bytes, dev, pitch_bytes, width_bytes, rows, hipMemcpyDeviceToHost));
    for (size_t row = 0; row < rows; ++row) {
      std::memcpy(dst + row * pitch_cols, pinned + row * pitch_cols, width_bytes);
    }
  } else {
    HIP_CHECK(hipMemcpy2D(
        dst, pitch_bytes, dev, pitch_bytes, width_bytes, rows, hipMemcpyDeviceToHost));
  }
  for (size_t row = 0; row < rows; ++row) {
    std::memset(dst + row * pitch_cols + valid_cols, 0, sizeof(float) * (pitch_cols - valid_cols));
  }
}

static void free_buffer(float** dev, float** host, size_t* cap) {
  if (*dev) HIP_CHECK(hipFree(*dev));
  if (*host) HIP_CHECK(hipHostFree(*host));
  *dev = nullptr;
  *host = nullptr;
  *cap = 0;
}

static void ensure_buffer(float** dev, float** host, size_t* cap, size_t count) {
  if (*cap >= count) return;
  free_buffer(dev, host, cap);
  alloc_main(dev, count, ws.staging);
  alloc_host_stage(host, count, ws.staging);
  *cap = count;
}

static int validate_linear_cache_slot(int slot) {
  if (slot < 0 || slot >= MAX_LINEAR_CACHE_SLOTS) return 3;
  return 0;
}

static int linear_cached_device(int slot, const float* x_dev, float* y_dev, int m, int k, int n) {
  int slot_status = validate_linear_cache_slot(slot);
  if (slot_status != 0) return slot_status;
  if (m <= 0 || k <= 0 || n <= 0) return 2;
  LinearCacheSlot& entry = ws.linear_cache[slot];
  if (!entry.ready || entry.k != k || entry.n != n) return 4;
  const float alpha = 1.0f;
  const float beta = 0.0f;
  HIPBLAS_CHECK(hipblasSgemm(
      ws.handle,
      HIPBLAS_OP_T,
      HIPBLAS_OP_N,
      n,
      m,
      k,
      &alpha,
      entry.w,
      k,
      x_dev,
      k,
      &beta,
      y_dev,
      n));
  HIP_CHECK(hipDeviceSynchronize());
  const size_t y_count = static_cast<size_t>(m) * static_cast<size_t>(n);
  linear_add_bias_kernel<<<(y_count + 255) / 256, 256>>>(y_dev, entry.bias, m, n);
  HIP_CHECK(hipDeviceSynchronize());
  return 0;
}

extern "C" int siglip_gpu_workspace_init() {
  if (ws.ready) return 0;
  HIP_CHECK(hipSetDevice(0));
  ws.staging = parse_staging_mode();
  HIPBLAS_CHECK(hipblasCreate(&ws.handle));
  HIPBLAS_CHECK(hipblasSetAtomicsMode(ws.handle, HIPBLAS_ATOMICS_NOT_ALLOWED));
  alloc_main(&ws.a, S * I_PAD, ws.staging);
  alloc_main(&ws.b, S * I_PAD, ws.staging);
  alloc_main(&ws.c, S * H, ws.staging);
  alloc_main(&ws.d, S * H, ws.staging);
  alloc_main(&ws.e, S * H, ws.staging);
  alloc_main(&ws.f, S * H, ws.staging);
  alloc_main(&ws.g, S * H, ws.staging);
  alloc_main(&ws.h, S * H, ws.staging);
  alloc_main(&ws.bias_h, H, ws.staging);
  alloc_main(&ws.bias_i, I_PAD, ws.staging);
  alloc_main(&ws.scores, HEADS * S * S, ws.staging);
  HIP_CHECK(hipMalloc(&ws.u0, sizeof(uint16_t) * S * H));
  HIP_CHECK(hipMalloc(&ws.u1, sizeof(uint16_t) * S * H));
  HIP_CHECK(hipMalloc(&ws.u2, sizeof(uint16_t) * S * H));
  HIP_CHECK(hipMalloc(&ws.u3, sizeof(uint16_t) * S * H));
  alloc_host_stage(&ws.ha, S * I_PAD, ws.staging);
  alloc_host_stage(&ws.hb, S * I_PAD, ws.staging);
  alloc_host_stage(&ws.hc, S * H, ws.staging);
  alloc_host_stage(&ws.hd, S * H, ws.staging);
  alloc_host_stage(&ws.he, S * H, ws.staging);
  alloc_host_stage(&ws.hf, S * H, ws.staging);
  alloc_host_stage(&ws.hg, S * H, ws.staging);
  alloc_host_stage(&ws.hh, S * H, ws.staging);
  alloc_host_stage(&ws.hbias_h, H, ws.staging);
  alloc_host_stage(&ws.hbias_i, I_PAD, ws.staging);
  ws.ready = true;
  return 0;
}

extern "C" int siglip_gpu_workspace_free() {
  if (!ws.ready) return 0;
  HIP_CHECK(hipFree(ws.a)); HIP_CHECK(hipFree(ws.b)); HIP_CHECK(hipFree(ws.c)); HIP_CHECK(hipFree(ws.d));
  HIP_CHECK(hipFree(ws.e)); HIP_CHECK(hipFree(ws.f)); HIP_CHECK(hipFree(ws.g)); HIP_CHECK(hipFree(ws.h));
  HIP_CHECK(hipFree(ws.bias_h)); HIP_CHECK(hipFree(ws.bias_i)); HIP_CHECK(hipFree(ws.scores));
  HIP_CHECK(hipFree(ws.u0)); HIP_CHECK(hipFree(ws.u1)); HIP_CHECK(hipFree(ws.u2)); HIP_CHECK(hipFree(ws.u3));
  free_buffer(&ws.lin_x, &ws.hlin_x, &ws.lin_x_cap);
  free_buffer(&ws.lin_w, &ws.hlin_w, &ws.lin_w_cap);
  free_buffer(&ws.lin_bias, &ws.hlin_bias, &ws.lin_bias_cap);
  free_buffer(&ws.lin_y, &ws.hlin_y, &ws.lin_y_cap);
  for (int i = 0; i < MAX_LINEAR_CACHE_SLOTS; ++i) {
    free_buffer(&ws.linear_cache[i].w, &ws.linear_cache[i].hw, &ws.linear_cache[i].w_cap);
    free_buffer(&ws.linear_cache[i].bias, &ws.linear_cache[i].hbias, &ws.linear_cache[i].bias_cap);
  }
  if (ws.ha) HIP_CHECK(hipHostFree(ws.ha));
  if (ws.hb) HIP_CHECK(hipHostFree(ws.hb));
  if (ws.hc) HIP_CHECK(hipHostFree(ws.hc));
  if (ws.hd) HIP_CHECK(hipHostFree(ws.hd));
  if (ws.he) HIP_CHECK(hipHostFree(ws.he));
  if (ws.hf) HIP_CHECK(hipHostFree(ws.hf));
  if (ws.hg) HIP_CHECK(hipHostFree(ws.hg));
  if (ws.hh) HIP_CHECK(hipHostFree(ws.hh));
  if (ws.hbias_h) HIP_CHECK(hipHostFree(ws.hbias_h));
  if (ws.hbias_i) HIP_CHECK(hipHostFree(ws.hbias_i));
  HIPBLAS_CHECK(hipblasDestroy(ws.handle));
  ws = SiglipWorkspace{};
  return 0;
}

extern "C" int siglip_gpu_linear_cache_weight(
    int slot, const float* weight_h, const float* bias_h, int k, int n) {
  if (!ws.ready) siglip_gpu_workspace_init();
  int slot_status = validate_linear_cache_slot(slot);
  if (slot_status != 0) return slot_status;
  if (k <= 0 || n <= 0) return 2;
  LinearCacheSlot& entry = ws.linear_cache[slot];
  const size_t w_count = static_cast<size_t>(n) * static_cast<size_t>(k);
  ensure_buffer(&entry.w, &entry.hw, &entry.w_cap, w_count);
  ensure_buffer(&entry.bias, &entry.hbias, &entry.bias_cap, static_cast<size_t>(n));
  copy_in(entry.w, entry.hw, weight_h, w_count);
  copy_in(entry.bias, entry.hbias, bias_h, static_cast<size_t>(n));
  entry.k = k;
  entry.n = n;
  entry.ready = true;
  return 0;
}

extern "C" int siglip_gpu_linear_persistent(
    const float* x_h, const float* weight_h, const float* bias_h, float* y_h,
    int m, int k, int n) {
  if (!ws.ready) siglip_gpu_workspace_init();
  if (m <= 0 || k <= 0 || n <= 0) return 2;
  const size_t x_count = static_cast<size_t>(m) * static_cast<size_t>(k);
  const size_t w_count = static_cast<size_t>(n) * static_cast<size_t>(k);
  const size_t y_count = static_cast<size_t>(m) * static_cast<size_t>(n);
  ensure_buffer(&ws.lin_x, &ws.hlin_x, &ws.lin_x_cap, x_count);
  ensure_buffer(&ws.lin_w, &ws.hlin_w, &ws.lin_w_cap, w_count);
  ensure_buffer(&ws.lin_bias, &ws.hlin_bias, &ws.lin_bias_cap, static_cast<size_t>(n));
  ensure_buffer(&ws.lin_y, &ws.hlin_y, &ws.lin_y_cap, y_count);
  copy_in(ws.lin_x, ws.hlin_x, x_h, x_count);
  copy_in(ws.lin_w, ws.hlin_w, weight_h, w_count);
  copy_in(ws.lin_bias, ws.hlin_bias, bias_h, static_cast<size_t>(n));
  const float alpha = 1.0f;
  const float beta = 0.0f;
  HIPBLAS_CHECK(hipblasSgemm(
      ws.handle,
      HIPBLAS_OP_T,
      HIPBLAS_OP_N,
      n,
      m,
      k,
      &alpha,
      ws.lin_w,
      k,
      ws.lin_x,
      k,
      &beta,
      ws.lin_y,
      n));
  HIP_CHECK(hipDeviceSynchronize());
  linear_add_bias_kernel<<<(y_count + 255) / 256, 256>>>(ws.lin_y, ws.lin_bias, m, n);
  HIP_CHECK(hipDeviceSynchronize());
  copy_out(y_h, ws.lin_y, ws.hlin_y, y_count);
  return 0;
}

extern "C" int siglip_gpu_linear_cached(
    int slot, const float* x_h, float* y_h, int m, int k, int n) {
  if (!ws.ready) siglip_gpu_workspace_init();
  int slot_status = validate_linear_cache_slot(slot);
  if (slot_status != 0) return slot_status;
  if (m <= 0 || k <= 0 || n <= 0) return 2;
  LinearCacheSlot& entry = ws.linear_cache[slot];
  if (!entry.ready || entry.k != k || entry.n != n) return 4;
  const size_t x_count = static_cast<size_t>(m) * static_cast<size_t>(k);
  const size_t y_count = static_cast<size_t>(m) * static_cast<size_t>(n);
  ensure_buffer(&ws.lin_x, &ws.hlin_x, &ws.lin_x_cap, x_count);
  ensure_buffer(&ws.lin_y, &ws.hlin_y, &ws.lin_y_cap, y_count);
  copy_in(ws.lin_x, ws.hlin_x, x_h, x_count);
  const float alpha = 1.0f;
  const float beta = 0.0f;
  HIPBLAS_CHECK(hipblasSgemm(
      ws.handle,
      HIPBLAS_OP_T,
      HIPBLAS_OP_N,
      n,
      m,
      k,
      &alpha,
      entry.w,
      k,
      ws.lin_x,
      k,
      &beta,
      ws.lin_y,
      n));
  HIP_CHECK(hipDeviceSynchronize());
  linear_add_bias_kernel<<<(y_count + 255) / 256, 256>>>(ws.lin_y, entry.bias, m, n);
  HIP_CHECK(hipDeviceSynchronize());
  copy_out(y_h, ws.lin_y, ws.hlin_y, y_count);
  return 0;
}

extern "C" int siglip_gpu_block_fp32_cached(
    const float* hidden_h,
    const float* ln1_gamma_h,
    const float* ln1_beta_h,
    const float* ln2_gamma_h,
    const float* ln2_beta_h,
    int q_slot,
    int k_slot,
    int v_slot,
    int out_slot,
    int fc1_slot,
    int fc2_slot,
    float* full_h) {
  if (!ws.ready) siglip_gpu_workspace_init();

  copy_in(ws.c, ws.hc, hidden_h, S * H);
  copy_in(ws.bias_h, ws.hbias_h, ln1_gamma_h, H);
  copy_in(ws.bias_i, ws.hbias_i, ln1_beta_h, H);
  layernorm_kernel<<<S, 256>>>(ws.c, ws.bias_h, ws.bias_i, ws.d, 1.0e-6f);
  HIP_CHECK(hipDeviceSynchronize());

  int status = 0;
  status = linear_cached_device(q_slot, ws.d, ws.e, S, H, H);
  if (status != 0) return status;
  status = linear_cached_device(k_slot, ws.d, ws.f, S, H, H);
  if (status != 0) return status;
  status = linear_cached_device(v_slot, ws.d, ws.g, S, H, H);
  if (status != 0) return status;

  hidden_to_heads_kernel<<<(S * H + 255) / 256, 256>>>(ws.e, ws.h);
  hidden_to_heads_kernel<<<(S * H + 255) / 256, 256>>>(ws.f, ws.a);
  hidden_to_heads_kernel<<<(S * H + 255) / 256, 256>>>(ws.g, ws.b);
  HIP_CHECK(hipDeviceSynchronize());

  const float attn_alpha = 1.0f / std::sqrt(static_cast<float>(HD));
  const float zero = 0.0f;
  HIPBLAS_CHECK(hipblasSgemmStridedBatched(
      ws.handle,
      HIPBLAS_OP_T,
      HIPBLAS_OP_N,
      S,
      S,
      HD,
      &attn_alpha,
      ws.a,
      HD,
      S * HD,
      ws.h,
      HD,
      S * HD,
      &zero,
      ws.scores,
      S,
      S * S,
      HEADS));
  HIP_CHECK(hipDeviceSynchronize());
  softmax_av_kernel<<<HEADS * S, 256>>>(ws.scores, ws.b, ws.e);
  HIP_CHECK(hipDeviceSynchronize());
  heads_to_hidden_kernel<<<(S * H + 255) / 256, 256>>>(ws.e, ws.f);
  HIP_CHECK(hipDeviceSynchronize());

  status = linear_cached_device(out_slot, ws.f, ws.e, S, H, H);
  if (status != 0) return status;
  HIP_CHECK(hipMemset(ws.bias_h, 0, sizeof(float) * H));
  hidden_add_bias_residual_kernel<<<(S * H + 255) / 256, 256>>>(ws.e, ws.bias_h, ws.c, ws.g, ws.h);
  HIP_CHECK(hipDeviceSynchronize());

  copy_in(ws.bias_h, ws.hbias_h, ln2_gamma_h, H);
  copy_in(ws.bias_i, ws.hbias_i, ln2_beta_h, H);
  layernorm_kernel<<<S, 256>>>(ws.h, ws.bias_h, ws.bias_i, ws.d, 1.0e-6f);
  HIP_CHECK(hipDeviceSynchronize());

  status = linear_cached_device(fc1_slot, ws.d, ws.a, S, H, I_REAL);
  if (status != 0) return status;
  pad_i_real_to_i_pad_kernel<<<(S * I_PAD + 255) / 256, 256>>>(ws.a, ws.b);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemset(ws.bias_i, 0, sizeof(float) * I_PAD));
  gelu_tiles_kernel<<<(S * I_REAL + 255) / 256, 256>>>(ws.b, ws.bias_i, ws.c, ws.d, ws.e, ws.f);
  HIP_CHECK(hipDeviceSynchronize());
  tiles_to_i_real_kernel<<<(S * I_REAL + 255) / 256, 256>>>(ws.c, ws.d, ws.e, ws.f, ws.a);
  HIP_CHECK(hipDeviceSynchronize());

  status = linear_cached_device(fc2_slot, ws.a, ws.b, S, I_REAL, H);
  if (status != 0) return status;
  HIP_CHECK(hipMemset(ws.bias_h, 0, sizeof(float) * H));
  hidden_add_bias_residual_kernel<<<(S * H + 255) / 256, 256>>>(ws.b, ws.bias_h, ws.h, ws.d, ws.e);
  HIP_CHECK(hipDeviceSynchronize());
  copy_out(full_h, ws.e, ws.he, S * H);
  return 0;
}

extern "C" int siglip_gpu_hidden_load(const float* hidden_h) {
  if (!ws.ready) siglip_gpu_workspace_init();
  copy_in(ws.c, ws.hc, hidden_h, S * H);
  return 0;
}

extern "C" int siglip_gpu_hidden_read(float* hidden_h) {
  if (!ws.ready) siglip_gpu_workspace_init();
  copy_out(hidden_h, ws.c, ws.hc, S * H);
  return 0;
}

extern "C" int siglip_gpu_block_fp32_cached_inplace(
    const float* ln1_gamma_h,
    const float* ln1_beta_h,
    const float* ln2_gamma_h,
    const float* ln2_beta_h,
    int q_slot,
    int k_slot,
    int v_slot,
    int out_slot,
    int fc1_slot,
    int fc2_slot) {
  if (!ws.ready) siglip_gpu_workspace_init();

  copy_in(ws.bias_h, ws.hbias_h, ln1_gamma_h, H);
  copy_in(ws.bias_i, ws.hbias_i, ln1_beta_h, H);
  layernorm_kernel<<<S, 256>>>(ws.c, ws.bias_h, ws.bias_i, ws.d, 1.0e-6f);
  HIP_CHECK(hipDeviceSynchronize());

  int status = 0;
  status = linear_cached_device(q_slot, ws.d, ws.e, S, H, H);
  if (status != 0) return status;
  status = linear_cached_device(k_slot, ws.d, ws.f, S, H, H);
  if (status != 0) return status;
  status = linear_cached_device(v_slot, ws.d, ws.g, S, H, H);
  if (status != 0) return status;

  hidden_to_heads_kernel<<<(S * H + 255) / 256, 256>>>(ws.e, ws.h);
  hidden_to_heads_kernel<<<(S * H + 255) / 256, 256>>>(ws.f, ws.a);
  hidden_to_heads_kernel<<<(S * H + 255) / 256, 256>>>(ws.g, ws.b);
  HIP_CHECK(hipDeviceSynchronize());

  const float attn_alpha = 1.0f / std::sqrt(static_cast<float>(HD));
  const float zero = 0.0f;
  HIPBLAS_CHECK(hipblasSgemmStridedBatched(
      ws.handle,
      HIPBLAS_OP_T,
      HIPBLAS_OP_N,
      S,
      S,
      HD,
      &attn_alpha,
      ws.a,
      HD,
      S * HD,
      ws.h,
      HD,
      S * HD,
      &zero,
      ws.scores,
      S,
      S * S,
      HEADS));
  HIP_CHECK(hipDeviceSynchronize());
  softmax_av_kernel<<<HEADS * S, 256>>>(ws.scores, ws.b, ws.e);
  HIP_CHECK(hipDeviceSynchronize());
  heads_to_hidden_kernel<<<(S * H + 255) / 256, 256>>>(ws.e, ws.f);
  HIP_CHECK(hipDeviceSynchronize());

  status = linear_cached_device(out_slot, ws.f, ws.e, S, H, H);
  if (status != 0) return status;
  HIP_CHECK(hipMemset(ws.bias_h, 0, sizeof(float) * H));
  hidden_add_bias_residual_kernel<<<(S * H + 255) / 256, 256>>>(ws.e, ws.bias_h, ws.c, ws.g, ws.h);
  HIP_CHECK(hipDeviceSynchronize());

  copy_in(ws.bias_h, ws.hbias_h, ln2_gamma_h, H);
  copy_in(ws.bias_i, ws.hbias_i, ln2_beta_h, H);
  layernorm_kernel<<<S, 256>>>(ws.h, ws.bias_h, ws.bias_i, ws.d, 1.0e-6f);
  HIP_CHECK(hipDeviceSynchronize());

  status = linear_cached_device(fc1_slot, ws.d, ws.a, S, H, I_REAL);
  if (status != 0) return status;
  pad_i_real_to_i_pad_kernel<<<(S * I_PAD + 255) / 256, 256>>>(ws.a, ws.b);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemset(ws.bias_i, 0, sizeof(float) * I_PAD));
  gelu_tiles_kernel<<<(S * I_REAL + 255) / 256, 256>>>(ws.b, ws.bias_i, ws.d, ws.e, ws.f, ws.g);
  HIP_CHECK(hipDeviceSynchronize());
  tiles_to_i_real_kernel<<<(S * I_REAL + 255) / 256, 256>>>(ws.d, ws.e, ws.f, ws.g, ws.a);
  HIP_CHECK(hipDeviceSynchronize());

  status = linear_cached_device(fc2_slot, ws.a, ws.b, S, I_REAL, H);
  if (status != 0) return status;
  HIP_CHECK(hipMemset(ws.bias_h, 0, sizeof(float) * H));
  hidden_add_bias_residual_kernel<<<(S * H + 255) / 256, 256>>>(ws.b, ws.bias_h, ws.h, ws.d, ws.e);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(ws.c, ws.e, sizeof(float) * S * H, hipMemcpyDeviceToDevice));
  return 0;
}

extern "C" int siglip_gpu_layernorm_persistent(const float* x_h, const float* gamma_h, const float* beta_h, float* y_h) {
  if (!ws.ready) siglip_gpu_workspace_init();
  copy_in(ws.c, ws.hc, x_h, S * H);
  copy_in(ws.bias_h, ws.hbias_h, gamma_h, H);
  copy_in(ws.d, ws.hd, beta_h, H);
  layernorm_kernel<<<S, 256>>>(ws.c, ws.bias_h, ws.d, ws.e, 1.0e-6f);
  HIP_CHECK(hipDeviceSynchronize());
  copy_out(y_h, ws.e, ws.he, S * H);
  return 0;
}

extern "C" int siglip_gpu_attention_heads_fused_persistent(
    const float* qh_h, const float* kh_h, const float* vh_h, float* context_h) {
  if (!ws.ready) siglip_gpu_workspace_init();
  copy_in(ws.c, ws.hc, qh_h, S * H);
  copy_in(ws.d, ws.hd, kh_h, S * H);
  copy_in(ws.e, ws.he, vh_h, S * H);
  const float alpha = 1.0f / std::sqrt(static_cast<float>(HD));
  const float beta = 0.0f;
  HIPBLAS_CHECK(hipblasSgemmStridedBatched(
      ws.handle, HIPBLAS_OP_T, HIPBLAS_OP_N, S, S, HD, &alpha,
      ws.d, HD, S * HD, ws.c, HD, S * HD, &beta, ws.scores, S, S * S, HEADS));
  HIP_CHECK(hipDeviceSynchronize());
  softmax_av_kernel<<<HEADS * S, 256>>>(ws.scores, ws.e, ws.f);
  HIP_CHECK(hipDeviceSynchronize());
  heads_to_hidden_kernel<<<(S * H + 255) / 256, 256>>>(ws.f, ws.g);
  HIP_CHECK(hipDeviceSynchronize());
  copy_out(context_h, ws.g, ws.hg, S * H);
  return 0;
}

extern "C" int siglip_gpu_attention_heads_fused_loop_persistent(
    const float* qh_h, const float* kh_h, const float* vh_h, float* context_h) {
  if (!ws.ready) siglip_gpu_workspace_init();
  copy_in(ws.c, ws.hc, qh_h, S * H);
  copy_in(ws.d, ws.hd, kh_h, S * H);
  copy_in(ws.e, ws.he, vh_h, S * H);
  HIP_CHECK(hipMemset(ws.scores, 0, sizeof(float) * HEADS * S * S));
  const float alpha = 1.0f / std::sqrt(static_cast<float>(HD));
  const float beta = 0.0f;
  for (int h = 0; h < HEADS; ++h) {
    HIPBLAS_CHECK(hipblasSgemm(
        ws.handle, HIPBLAS_OP_T, HIPBLAS_OP_N, S, S, HD, &alpha,
        ws.d + h * S * HD, HD, ws.c + h * S * HD, HD, &beta,
        ws.scores + h * S * S, S));
  }
  HIP_CHECK(hipDeviceSynchronize());
  softmax_av_kernel<<<HEADS * S, 256>>>(ws.scores, ws.e, ws.f);
  HIP_CHECK(hipDeviceSynchronize());
  heads_to_hidden_kernel<<<(S * H + 255) / 256, 256>>>(ws.f, ws.g);
  HIP_CHECK(hipDeviceSynchronize());
  copy_out(context_h, ws.g, ws.hg, S * H);
  return 0;
}

extern "C" int siglip_gpu_attention_heads_reference_persistent(
    const float* qh_h, const float* kh_h, const float* vh_h, float* context_h) {
  if (!ws.ready) siglip_gpu_workspace_init();
  copy_in(ws.c, ws.hc, qh_h, S * H);
  copy_in(ws.d, ws.hd, kh_h, S * H);
  copy_in(ws.e, ws.he, vh_h, S * H);
  attention_heads_reference_kernel<<<HEADS * S, 1>>>(ws.c, ws.d, ws.e, ws.g);
  HIP_CHECK(hipDeviceSynchronize());
  copy_out(context_h, ws.g, ws.hg, S * H);
  return 0;
}

extern "C" int siglip_gpu_attention_heads_parallel_persistent(
    const float* qh_h, const float* kh_h, const float* vh_h, float* context_h) {
  if (!ws.ready) siglip_gpu_workspace_init();
  copy_in(ws.c, ws.hc, qh_h, S * H);
  copy_in(ws.d, ws.hd, kh_h, S * H);
  copy_in(ws.e, ws.he, vh_h, S * H);
  attention_heads_parallel_kernel<<<HEADS * S, 256>>>(ws.c, ws.d, ws.e, ws.f);
  HIP_CHECK(hipDeviceSynchronize());
  heads_to_hidden_kernel<<<(S * H + 255) / 256, 256>>>(ws.f, ws.g);
  HIP_CHECK(hipDeviceSynchronize());
  copy_out(context_h, ws.g, ws.hg, S * H);
  return 0;
}

extern "C" int siglip_gpu_attention_heads_score_reference_av_persistent(
    const float* qh_h, const float* kh_h, const float* vh_h, float* context_h) {
  if (!ws.ready) siglip_gpu_workspace_init();
  copy_in(ws.c, ws.hc, qh_h, S * H);
  copy_in(ws.d, ws.hd, kh_h, S * H);
  copy_in(ws.e, ws.he, vh_h, S * H);
  attention_heads_score_reference_kernel<<<HEADS * S, 1>>>(ws.c, ws.d, ws.scores);
  HIP_CHECK(hipDeviceSynchronize());
  softmax_av_kernel<<<HEADS * S, 256>>>(ws.scores, ws.e, ws.f);
  HIP_CHECK(hipDeviceSynchronize());
  heads_to_hidden_kernel<<<(S * H + 255) / 256, 256>>>(ws.f, ws.g);
  HIP_CHECK(hipDeviceSynchronize());
  copy_out(context_h, ws.g, ws.hg, S * H);
  return 0;
}

extern "C" int siglip_gpu_attention_pack_fused_persistent(
    const float* q_h, const float* k_h, const float* v_h,
    const float* q_bias_h, const float* k_bias_h, const float* v_bias_h,
    float* context_h) {
  if (!ws.ready) siglip_gpu_workspace_init();
  copy_in(ws.c, ws.hc, q_h, S * H);
  copy_in(ws.d, ws.hd, k_h, S * H);
  copy_in(ws.e, ws.he, v_h, S * H);
  copy_in(ws.bias_h, ws.hbias_h, q_bias_h, H);
  copy_in(ws.bias_i, ws.hbias_i, k_bias_h, H);
  copy_in(ws.h, ws.hh, v_bias_h, H);
  add_bias_to_heads_kernel<<<(S * H + 255) / 256, 256>>>(ws.c, ws.bias_h, ws.f);
  add_bias_to_heads_kernel<<<(S * H + 255) / 256, 256>>>(ws.d, ws.bias_i, ws.g);
  add_bias_to_heads_kernel<<<(S * H + 255) / 256, 256>>>(ws.e, ws.h, ws.c);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemset(ws.scores, 0, sizeof(float) * HEADS * S * S));
  HIP_CHECK(hipMemset(ws.d, 0, sizeof(float) * S * H));
  const float alpha = 1.0f / std::sqrt(static_cast<float>(HD));
  const float beta = 0.0f;
  HIPBLAS_CHECK(hipblasSgemmStridedBatched(
      ws.handle, HIPBLAS_OP_T, HIPBLAS_OP_N, S, S, HD, &alpha,
      ws.g, HD, S * HD, ws.f, HD, S * HD, &beta, ws.scores, S, S * S, HEADS));
  HIP_CHECK(hipDeviceSynchronize());
  softmax_av_kernel<<<HEADS * S, 256>>>(ws.scores, ws.c, ws.d);
  HIP_CHECK(hipDeviceSynchronize());
  heads_to_hidden_kernel<<<(S * H + 255) / 256, 256>>>(ws.d, ws.e);
  HIP_CHECK(hipDeviceSynchronize());
  copy_out(context_h, ws.e, ws.he, S * H);
  return 0;
}

extern "C" int siglip_gpu_attention_qkv_padded_fused_persistent(
    const float* qkv_h, const float* q_bias_h, const float* k_bias_h, const float* v_bias_h,
    float* context_h) {
  if (!ws.ready) siglip_gpu_workspace_init();
  copy_in(ws.a, ws.ha, qkv_h, S * I_PAD);
  copy_in(ws.bias_h, ws.hbias_h, q_bias_h, H);
  copy_in(ws.bias_i, ws.hbias_i, k_bias_h, H);
  copy_in(ws.h, ws.hh, v_bias_h, H);
  qkv_padded_to_heads_kernel<<<(S * H + 255) / 256, 256>>>(ws.a, ws.bias_h, ws.bias_i, ws.h, ws.f, ws.g, ws.c);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemset(ws.scores, 0, sizeof(float) * HEADS * S * S));
  HIP_CHECK(hipMemset(ws.d, 0, sizeof(float) * S * H));
  const float alpha = 1.0f / std::sqrt(static_cast<float>(HD));
  const float beta = 0.0f;
  HIPBLAS_CHECK(hipblasSgemmStridedBatched(
      ws.handle, HIPBLAS_OP_T, HIPBLAS_OP_N, S, S, HD, &alpha,
      ws.g, HD, S * HD, ws.f, HD, S * HD, &beta, ws.scores, S, S * S, HEADS));
  HIP_CHECK(hipDeviceSynchronize());
  softmax_av_kernel<<<HEADS * S, 256>>>(ws.scores, ws.c, ws.d);
  HIP_CHECK(hipDeviceSynchronize());
  heads_to_hidden_kernel<<<(S * H + 255) / 256, 256>>>(ws.d, ws.e);
  HIP_CHECK(hipDeviceSynchronize());
  copy_out(context_h, ws.e, ws.he, S * H);
  return 0;
}

extern "C" int siglip_gpu_add_out_bias_residual_persistent(
    const float* out_h, const float* out_bias_h, const float* residual_h,
    float* attn_h, float* after_h) {
  if (!ws.ready) siglip_gpu_workspace_init();
  copy_in(ws.c, ws.hc, out_h, S * H);
  copy_in(ws.bias_h, ws.hbias_h, out_bias_h, H);
  copy_in(ws.d, ws.hd, residual_h, S * H);
  hidden_add_bias_residual_kernel<<<(S * H + 255) / 256, 256>>>(ws.c, ws.bias_h, ws.d, ws.e, ws.f);
  HIP_CHECK(hipDeviceSynchronize());
  copy_out(attn_h, ws.e, ws.he, S * H);
  copy_out(after_h, ws.f, ws.hf, S * H);
  return 0;
}

extern "C" int siglip_gpu_add_out_bias_residual_after_only_persistent(
    const float* out_h, const float* out_bias_h, const float* residual_h,
    float* after_h) {
  if (!ws.ready) siglip_gpu_workspace_init();
  copy_in(ws.c, ws.hc, out_h, S * H);
  copy_in(ws.bias_h, ws.hbias_h, out_bias_h, H);
  copy_in(ws.d, ws.hd, residual_h, S * H);
  hidden_add_bias_residual_kernel<<<(S * H + 255) / 256, 256>>>(ws.c, ws.bias_h, ws.d, ws.e, ws.f);
  HIP_CHECK(hipDeviceSynchronize());
  copy_out(after_h, ws.f, ws.hf, S * H);
  return 0;
}

extern "C" int siglip_gpu_gelu_tiles_persistent(
    const float* fc1_h, const float* bias_h,
    float* t0_h, float* t1_h, float* t2_h, float* t3_h) {
  if (!ws.ready) siglip_gpu_workspace_init();
  copy_in(ws.a, ws.ha, fc1_h, S * I_PAD);
  copy_in(ws.bias_i, ws.hbias_i, bias_h, I_PAD);
  HIP_CHECK(hipMemset(ws.c, 0, sizeof(float) * S * H));
  HIP_CHECK(hipMemset(ws.d, 0, sizeof(float) * S * H));
  HIP_CHECK(hipMemset(ws.e, 0, sizeof(float) * S * H));
  HIP_CHECK(hipMemset(ws.f, 0, sizeof(float) * S * H));
  gelu_tiles_kernel<<<(S * I_REAL + 255) / 256, 256>>>(ws.a, ws.bias_i, ws.c, ws.d, ws.e, ws.f);
  HIP_CHECK(hipDeviceSynchronize());
  copy_out(t0_h, ws.c, ws.hc, S * TILE);
  copy_out(t1_h, ws.d, ws.hd, S * TILE);
  copy_out(t2_h, ws.e, ws.he, S * TILE);
  copy_out(t3_h, ws.f, ws.hf, S * TILE);
  return 0;
}

extern "C" int siglip_gpu_gelu_tiles_compact_t3_persistent(
    const float* fc1_h, const float* bias_h,
    float* t0_h, float* t1_h, float* t2_h, float* t3_h) {
  if (!ws.ready) siglip_gpu_workspace_init();
  copy_in(ws.a, ws.ha, fc1_h, S * I_PAD);
  copy_in(ws.bias_i, ws.hbias_i, bias_h, I_PAD);
  HIP_CHECK(hipMemset(ws.c, 0, sizeof(float) * S * H));
  HIP_CHECK(hipMemset(ws.d, 0, sizeof(float) * S * H));
  HIP_CHECK(hipMemset(ws.e, 0, sizeof(float) * S * H));
  HIP_CHECK(hipMemset(ws.f, 0, sizeof(float) * S * H));
  gelu_tiles_kernel<<<(S * I_REAL + 255) / 256, 256>>>(ws.a, ws.bias_i, ws.c, ws.d, ws.e, ws.f);
  HIP_CHECK(hipDeviceSynchronize());
  copy_out(t0_h, ws.c, ws.hc, S * TILE);
  copy_out(t1_h, ws.d, ws.hd, S * TILE);
  copy_out(t2_h, ws.e, ws.he, S * TILE);
  copy_out_valid_cols_zero_tail(t3_h, ws.f, ws.hf, S, I_REAL - 3 * TILE, TILE);
  return 0;
}

extern "C" int siglip_gpu_tiles_fp32_to_bf16_rne_persistent(
    const float* t0_h, const float* t1_h, const float* t2_h, const float* t3_h,
    uint16_t* b0_h, uint16_t* b1_h, uint16_t* b2_h, uint16_t* b3_h) {
  if (!ws.ready) siglip_gpu_workspace_init();
  const int total = S * H;
  copy_in(ws.c, ws.hc, t0_h, total);
  copy_in(ws.d, ws.hd, t1_h, total);
  copy_in(ws.e, ws.he, t2_h, total);
  copy_in(ws.f, ws.hf, t3_h, total);
  fp32_to_bf16_rne_kernel<<<(total + 255) / 256, 256>>>(ws.c, ws.u0, total);
  fp32_to_bf16_rne_kernel<<<(total + 255) / 256, 256>>>(ws.d, ws.u1, total);
  fp32_to_bf16_rne_kernel<<<(total + 255) / 256, 256>>>(ws.e, ws.u2, total);
  fp32_to_bf16_rne_kernel<<<(total + 255) / 256, 256>>>(ws.f, ws.u3, total);
  HIP_CHECK(hipDeviceSynchronize());
  copy_out_u16(b0_h, ws.u0, total);
  copy_out_u16(b1_h, ws.u1, total);
  copy_out_u16(b2_h, ws.u2, total);
  copy_out_u16(b3_h, ws.u3, total);
  return 0;
}

extern "C" int siglip_gpu_sum_full_bf16_persistent(
    const uint16_t* t0_h, const uint16_t* t1_h, const uint16_t* t2_h, const uint16_t* t3_h,
    const float* bias_h, const float* after_h, float* mlp_h, float* full_h) {
  if (!ws.ready) siglip_gpu_workspace_init();
  const int total = S * H;
  copy_in_u16(ws.u0, t0_h, total);
  copy_in_u16(ws.u1, t1_h, total);
  copy_in_u16(ws.u2, t2_h, total);
  copy_in_u16(ws.u3, t3_h, total);
  copy_in(ws.bias_h, ws.hbias_h, bias_h, H);
  copy_in(ws.g, ws.hg, after_h, total);
  sum_full_bf16_kernel<<<(total + 255) / 256, 256>>>(ws.u0, ws.u1, ws.u2, ws.u3, ws.bias_h, ws.g, ws.a, ws.b);
  HIP_CHECK(hipDeviceSynchronize());
  copy_out(mlp_h, ws.a, ws.ha, total);
  copy_out(full_h, ws.b, ws.hb, total);
  return 0;
}

extern "C" int siglip_gpu_sum_full_persistent(
    const float* t0_h, const float* t1_h, const float* t2_h, const float* t3_h,
    const float* bias_h, const float* after_h, float* mlp_h, float* full_h) {
  if (!ws.ready) siglip_gpu_workspace_init();
  copy_in(ws.c, ws.hc, t0_h, S * H);
  copy_in(ws.d, ws.hd, t1_h, S * H);
  copy_in(ws.e, ws.he, t2_h, S * H);
  copy_in(ws.f, ws.hf, t3_h, S * H);
  copy_in(ws.bias_h, ws.hbias_h, bias_h, H);
  copy_in(ws.g, ws.hg, after_h, S * H);
  sum_full_kernel<<<(S * H + 255) / 256, 256>>>(ws.c, ws.d, ws.e, ws.f, ws.bias_h, ws.g, ws.a, ws.b);
  HIP_CHECK(hipDeviceSynchronize());
  copy_out(mlp_h, ws.a, ws.ha, S * H);
  copy_out(full_h, ws.b, ws.hb, S * H);
  return 0;
}

extern "C" int siglip_gpu_sum_full_full_only_persistent(
    const float* t0_h, const float* t1_h, const float* t2_h, const float* t3_h,
    const float* bias_h, const float* after_h, float* full_h) {
  if (!ws.ready) siglip_gpu_workspace_init();
  copy_in(ws.c, ws.hc, t0_h, S * H);
  copy_in(ws.d, ws.hd, t1_h, S * H);
  copy_in(ws.e, ws.he, t2_h, S * H);
  copy_in(ws.f, ws.hf, t3_h, S * H);
  copy_in(ws.bias_h, ws.hbias_h, bias_h, H);
  copy_in(ws.g, ws.hg, after_h, S * H);
  sum_full_kernel<<<(S * H + 255) / 256, 256>>>(ws.c, ws.d, ws.e, ws.f, ws.bias_h, ws.g, ws.a, ws.b);
  HIP_CHECK(hipDeviceSynchronize());
  copy_out(full_h, ws.b, ws.hb, S * H);
  return 0;
}

extern "C" int siglip_gpu_layernorm(const float* x_h, const float* gamma_h, const float* beta_h, float* y_h) {
  float *x, *g, *b, *y;
  HIP_CHECK(hipMalloc(&x, sizeof(float) * S * H));
  HIP_CHECK(hipMalloc(&g, sizeof(float) * H));
  HIP_CHECK(hipMalloc(&b, sizeof(float) * H));
  HIP_CHECK(hipMalloc(&y, sizeof(float) * S * H));
  HIP_CHECK(hipMemcpy(x, x_h, sizeof(float) * S * H, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(g, gamma_h, sizeof(float) * H, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(b, beta_h, sizeof(float) * H, hipMemcpyHostToDevice));
  layernorm_kernel<<<S, 256>>>(x, g, b, y, 1.0e-6f);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(y_h, y, sizeof(float) * S * H, hipMemcpyDeviceToHost));
  HIP_CHECK(hipFree(x)); HIP_CHECK(hipFree(g)); HIP_CHECK(hipFree(b)); HIP_CHECK(hipFree(y));
  return 0;
}

extern "C" int siglip_gpu_attention_fused(
    const float* q_h, const float* k_h, const float* v_h,
    const float* q_bias_h, const float* k_bias_h, const float* v_bias_h,
    float* context_h) {
  float *q, *k, *v, *qb, *kb, *vb, *qh, *kh, *vh, *scores, *out, *hidden;
  HIP_CHECK(hipMalloc(&q, sizeof(float) * S * H));
  HIP_CHECK(hipMalloc(&k, sizeof(float) * S * H));
  HIP_CHECK(hipMalloc(&v, sizeof(float) * S * H));
  HIP_CHECK(hipMalloc(&qb, sizeof(float) * H));
  HIP_CHECK(hipMalloc(&kb, sizeof(float) * H));
  HIP_CHECK(hipMalloc(&vb, sizeof(float) * H));
  HIP_CHECK(hipMalloc(&qh, sizeof(float) * S * H));
  HIP_CHECK(hipMalloc(&kh, sizeof(float) * S * H));
  HIP_CHECK(hipMalloc(&vh, sizeof(float) * S * H));
  HIP_CHECK(hipMalloc(&scores, sizeof(float) * HEADS * S * S));
  HIP_CHECK(hipMalloc(&out, sizeof(float) * S * H));
  HIP_CHECK(hipMalloc(&hidden, sizeof(float) * S * H));
  HIP_CHECK(hipMemcpy(q, q_h, sizeof(float) * S * H, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(k, k_h, sizeof(float) * S * H, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(v, v_h, sizeof(float) * S * H, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(qb, q_bias_h, sizeof(float) * H, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(kb, k_bias_h, sizeof(float) * H, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(vb, v_bias_h, sizeof(float) * H, hipMemcpyHostToDevice));
  add_bias_to_heads_kernel<<<(S * H + 255) / 256, 256>>>(q, qb, qh);
  add_bias_to_heads_kernel<<<(S * H + 255) / 256, 256>>>(k, kb, kh);
  add_bias_to_heads_kernel<<<(S * H + 255) / 256, 256>>>(v, vb, vh);
  HIP_CHECK(hipDeviceSynchronize());
  hipblasHandle_t handle;
  HIPBLAS_CHECK(hipblasCreate(&handle));
  HIPBLAS_CHECK(hipblasSetAtomicsMode(handle, HIPBLAS_ATOMICS_NOT_ALLOWED));
  const float alpha = 1.0f / std::sqrt(static_cast<float>(HD));
  const float beta = 0.0f;
  HIPBLAS_CHECK(hipblasSgemmStridedBatched(
      handle, HIPBLAS_OP_T, HIPBLAS_OP_N, S, S, HD, &alpha,
      kh, HD, S * HD, qh, HD, S * HD, &beta, scores, S, S * S, HEADS));
  HIP_CHECK(hipDeviceSynchronize());
  softmax_av_kernel<<<HEADS * S, 256>>>(scores, vh, out);
  HIP_CHECK(hipDeviceSynchronize());
  heads_to_hidden_kernel<<<(S * H + 255) / 256, 256>>>(out, hidden);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(context_h, hidden, sizeof(float) * S * H, hipMemcpyDeviceToHost));
  HIPBLAS_CHECK(hipblasDestroy(handle));
  HIP_CHECK(hipFree(q)); HIP_CHECK(hipFree(k)); HIP_CHECK(hipFree(v));
  HIP_CHECK(hipFree(qb)); HIP_CHECK(hipFree(kb)); HIP_CHECK(hipFree(vb));
  HIP_CHECK(hipFree(qh)); HIP_CHECK(hipFree(kh)); HIP_CHECK(hipFree(vh));
  HIP_CHECK(hipFree(scores)); HIP_CHECK(hipFree(out)); HIP_CHECK(hipFree(hidden));
  return 0;
}

extern "C" int siglip_gpu_attention_heads_fused(
    const float* qh_h, const float* kh_h, const float* vh_h, float* context_h) {
  float *qh, *kh, *vh, *scores, *out, *hidden;
  HIP_CHECK(hipMalloc(&qh, sizeof(float) * S * H));
  HIP_CHECK(hipMalloc(&kh, sizeof(float) * S * H));
  HIP_CHECK(hipMalloc(&vh, sizeof(float) * S * H));
  HIP_CHECK(hipMalloc(&scores, sizeof(float) * HEADS * S * S));
  HIP_CHECK(hipMalloc(&out, sizeof(float) * S * H));
  HIP_CHECK(hipMalloc(&hidden, sizeof(float) * S * H));
  HIP_CHECK(hipMemcpy(qh, qh_h, sizeof(float) * S * H, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(kh, kh_h, sizeof(float) * S * H, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(vh, vh_h, sizeof(float) * S * H, hipMemcpyHostToDevice));
  hipblasHandle_t handle;
  HIPBLAS_CHECK(hipblasCreate(&handle));
  HIPBLAS_CHECK(hipblasSetAtomicsMode(handle, HIPBLAS_ATOMICS_NOT_ALLOWED));
  const float alpha = 1.0f / std::sqrt(static_cast<float>(HD));
  const float beta = 0.0f;
  HIPBLAS_CHECK(hipblasSgemmStridedBatched(
      handle, HIPBLAS_OP_T, HIPBLAS_OP_N, S, S, HD, &alpha,
      kh, HD, S * HD, qh, HD, S * HD, &beta, scores, S, S * S, HEADS));
  HIP_CHECK(hipDeviceSynchronize());
  softmax_av_kernel<<<HEADS * S, 256>>>(scores, vh, out);
  HIP_CHECK(hipDeviceSynchronize());
  heads_to_hidden_kernel<<<(S * H + 255) / 256, 256>>>(out, hidden);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(context_h, hidden, sizeof(float) * S * H, hipMemcpyDeviceToHost));
  HIPBLAS_CHECK(hipblasDestroy(handle));
  HIP_CHECK(hipFree(qh)); HIP_CHECK(hipFree(kh)); HIP_CHECK(hipFree(vh));
  HIP_CHECK(hipFree(scores)); HIP_CHECK(hipFree(out)); HIP_CHECK(hipFree(hidden));
  return 0;
}

extern "C" int siglip_gpu_attention_naive(
    const float* q_h, const float* k_h, const float* v_h,
    const float* q_bias_h, const float* k_bias_h, const float* v_bias_h,
    float* context_h) {
  float *q, *k, *v, *qb, *kb, *vb, *out;
  HIP_CHECK(hipMalloc(&q, sizeof(float) * S * H));
  HIP_CHECK(hipMalloc(&k, sizeof(float) * S * H));
  HIP_CHECK(hipMalloc(&v, sizeof(float) * S * H));
  HIP_CHECK(hipMalloc(&qb, sizeof(float) * H));
  HIP_CHECK(hipMalloc(&kb, sizeof(float) * H));
  HIP_CHECK(hipMalloc(&vb, sizeof(float) * H));
  HIP_CHECK(hipMalloc(&out, sizeof(float) * S * H));
  HIP_CHECK(hipMemcpy(q, q_h, sizeof(float) * S * H, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(k, k_h, sizeof(float) * S * H, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(v, v_h, sizeof(float) * S * H, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(qb, q_bias_h, sizeof(float) * H, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(kb, k_bias_h, sizeof(float) * H, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(vb, v_bias_h, sizeof(float) * H, hipMemcpyHostToDevice));
  attention_naive_hidden_kernel<<<HEADS * S, 256>>>(q, k, v, qb, kb, vb, out);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(context_h, out, sizeof(float) * S * H, hipMemcpyDeviceToHost));
  HIP_CHECK(hipFree(q)); HIP_CHECK(hipFree(k)); HIP_CHECK(hipFree(v));
  HIP_CHECK(hipFree(qb)); HIP_CHECK(hipFree(kb)); HIP_CHECK(hipFree(vb)); HIP_CHECK(hipFree(out));
  return 0;
}

extern "C" int siglip_gpu_add_out_bias_residual(
    const float* out_heads_h, const float* out_bias_h, const float* residual_h,
    float* attn_h, float* after_h) {
  float *heads, *bias, *residual, *attn, *after;
  HIP_CHECK(hipMalloc(&heads, sizeof(float) * S * H));
  HIP_CHECK(hipMalloc(&bias, sizeof(float) * H));
  HIP_CHECK(hipMalloc(&residual, sizeof(float) * S * H));
  HIP_CHECK(hipMalloc(&attn, sizeof(float) * S * H));
  HIP_CHECK(hipMalloc(&after, sizeof(float) * S * H));
  HIP_CHECK(hipMemcpy(heads, out_heads_h, sizeof(float) * S * H, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(bias, out_bias_h, sizeof(float) * H, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(residual, residual_h, sizeof(float) * S * H, hipMemcpyHostToDevice));
  hidden_add_bias_residual_kernel<<<(S * H + 255) / 256, 256>>>(heads, bias, residual, attn, after);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(attn_h, attn, sizeof(float) * S * H, hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(after_h, after, sizeof(float) * S * H, hipMemcpyDeviceToHost));
  HIP_CHECK(hipFree(heads)); HIP_CHECK(hipFree(bias)); HIP_CHECK(hipFree(residual));
  HIP_CHECK(hipFree(attn)); HIP_CHECK(hipFree(after));
  return 0;
}

extern "C" int siglip_gpu_gelu_tiles(
    const float* fc1_h, const float* bias_h,
    float* t0_h, float* t1_h, float* t2_h, float* t3_h) {
  float *fc1, *bias, *t0, *t1, *t2, *t3;
  HIP_CHECK(hipMalloc(&fc1, sizeof(float) * S * I_PAD));
  HIP_CHECK(hipMalloc(&bias, sizeof(float) * I_PAD));
  HIP_CHECK(hipMalloc(&t0, sizeof(float) * S * TILE));
  HIP_CHECK(hipMalloc(&t1, sizeof(float) * S * TILE));
  HIP_CHECK(hipMalloc(&t2, sizeof(float) * S * TILE));
  HIP_CHECK(hipMalloc(&t3, sizeof(float) * S * TILE));
  HIP_CHECK(hipMemcpy(fc1, fc1_h, sizeof(float) * S * I_PAD, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(bias, bias_h, sizeof(float) * I_PAD, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(t0, 0, sizeof(float) * S * TILE));
  HIP_CHECK(hipMemset(t1, 0, sizeof(float) * S * TILE));
  HIP_CHECK(hipMemset(t2, 0, sizeof(float) * S * TILE));
  HIP_CHECK(hipMemset(t3, 0, sizeof(float) * S * TILE));
  gelu_tiles_kernel<<<(S * I_REAL + 255) / 256, 256>>>(fc1, bias, t0, t1, t2, t3);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(t0_h, t0, sizeof(float) * S * TILE, hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(t1_h, t1, sizeof(float) * S * TILE, hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(t2_h, t2, sizeof(float) * S * TILE, hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(t3_h, t3, sizeof(float) * S * TILE, hipMemcpyDeviceToHost));
  HIP_CHECK(hipFree(fc1)); HIP_CHECK(hipFree(bias)); HIP_CHECK(hipFree(t0));
  HIP_CHECK(hipFree(t1)); HIP_CHECK(hipFree(t2)); HIP_CHECK(hipFree(t3));
  return 0;
}

extern "C" int siglip_gpu_sum_full(
    const float* t0_h, const float* t1_h, const float* t2_h, const float* t3_h,
    const float* bias_h, const float* after_h, float* mlp_h, float* full_h) {
  float *t0, *t1, *t2, *t3, *bias, *after, *mlp, *full;
  HIP_CHECK(hipMalloc(&t0, sizeof(float) * S * H));
  HIP_CHECK(hipMalloc(&t1, sizeof(float) * S * H));
  HIP_CHECK(hipMalloc(&t2, sizeof(float) * S * H));
  HIP_CHECK(hipMalloc(&t3, sizeof(float) * S * H));
  HIP_CHECK(hipMalloc(&bias, sizeof(float) * H));
  HIP_CHECK(hipMalloc(&after, sizeof(float) * S * H));
  HIP_CHECK(hipMalloc(&mlp, sizeof(float) * S * H));
  HIP_CHECK(hipMalloc(&full, sizeof(float) * S * H));
  HIP_CHECK(hipMemcpy(t0, t0_h, sizeof(float) * S * H, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(t1, t1_h, sizeof(float) * S * H, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(t2, t2_h, sizeof(float) * S * H, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(t3, t3_h, sizeof(float) * S * H, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(bias, bias_h, sizeof(float) * H, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(after, after_h, sizeof(float) * S * H, hipMemcpyHostToDevice));
  sum_full_kernel<<<(S * H + 255) / 256, 256>>>(t0, t1, t2, t3, bias, after, mlp, full);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(mlp_h, mlp, sizeof(float) * S * H, hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(full_h, full, sizeof(float) * S * H, hipMemcpyDeviceToHost));
  HIP_CHECK(hipFree(t0)); HIP_CHECK(hipFree(t1)); HIP_CHECK(hipFree(t2)); HIP_CHECK(hipFree(t3));
  HIP_CHECK(hipFree(bias)); HIP_CHECK(hipFree(after)); HIP_CHECK(hipFree(mlp)); HIP_CHECK(hipFree(full));
  return 0;
}
