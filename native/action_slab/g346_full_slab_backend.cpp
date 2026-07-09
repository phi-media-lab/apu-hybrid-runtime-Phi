#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int kRows = 712;
constexpr int kHeads = 8;
constexpr int kHeadDim = 256;
constexpr int kHidden = kHeads * kHeadDim;
constexpr int kKvOut = kHeadDim;
constexpr int kIntermediate = 16384;
constexpr size_t kHiddenElements = static_cast<size_t>(kRows) * kHidden;
constexpr size_t kKvElements = static_cast<size_t>(kRows) * kKvOut;
constexpr size_t kScoreElements = static_cast<size_t>(kHeads) * kRows * kRows;
constexpr size_t kIntermediateElements = static_cast<size_t>(kRows) * kIntermediate;
constexpr size_t kHiddenBytes = kHiddenElements * sizeof(uint16_t);
constexpr size_t kKvBytes = kKvElements * sizeof(uint16_t);
constexpr size_t kScoreBytes = kScoreElements * sizeof(uint16_t);
constexpr size_t kIntermediateBytes = kIntermediateElements * sizeof(uint16_t);
constexpr size_t kHiddenWorkspaceBytes = kHiddenBytes * 2;
constexpr size_t kAttentionWorkspaceBytes = 2 * kHiddenBytes + 2 * kKvBytes + 2 * kScoreBytes;
constexpr size_t kMlpWorkspaceBytes = 3 * kIntermediateBytes;
constexpr size_t kResidentWorkspaceBytes = 2 * kHiddenWorkspaceBytes + kAttentionWorkspaceBytes + kMlpWorkspaceBytes;
constexpr size_t kProfileDebugElements = 0;
constexpr size_t kProfileDebugBytes = kProfileDebugElements * sizeof(uint16_t);
constexpr float kEps = 1.0e-6f;

thread_local std::string g_last_error;

#define SET_ERROR_AND_RETURN(code, msg) \
  do {                                  \
    g_last_error = (msg);               \
    return (code);                      \
  } while (0)

#define HIP_TRY(expr)                                                   \
  do {                                                                  \
    hipError_t e = (expr);                                              \
    if (e != hipSuccess) {                                              \
      g_last_error = std::string("HIP error: ") + hipGetErrorString(e); \
      return 1;                                                         \
    }                                                                   \
  } while (0)

#define HIPBLAS_TRY(expr)                                                     \
  do {                                                                        \
    hipblasStatus_t s = (expr);                                               \
    if (s != HIPBLAS_STATUS_SUCCESS) {                                        \
      g_last_error = std::string("hipBLAS error code: ") + std::to_string(s); \
      return 1;                                                               \
    }                                                                         \
  } while (0)

bool read_file(const char* path, std::string* out) {
  if (path == nullptr || path[0] == '\0' || out == nullptr) return false;
  std::ifstream input(path, std::ios::binary);
  if (!input.good()) return false;
  std::ostringstream buffer;
  buffer << input.rdbuf();
  *out = buffer.str();
  return true;
}

bool contains(const std::string& haystack, const char* needle) {
  return haystack.find(needle) != std::string::npos;
}

bool extract_layer_weight_path(
    const std::string& manifest,
    int layer_index,
    const char* weight_name,
    std::string* out) {
  if (out == nullptr) return false;
  std::string marker = std::string("\"index\": ") + std::to_string(layer_index);
  size_t layer_pos = manifest.find(marker);
  if (layer_pos == std::string::npos) return false;
  size_t next_layer_pos = manifest.find("\"index\": ", layer_pos + marker.size());
  std::string name_key = std::string("\"name\": \"") + weight_name + "\"";
  size_t name_pos = manifest.find(name_key, layer_pos);
  if (name_pos == std::string::npos) return false;
  if (next_layer_pos != std::string::npos && name_pos >= next_layer_pos) return false;
  size_t path_key = manifest.find("\"path\"", name_pos);
  if (path_key == std::string::npos) return false;
  if (next_layer_pos != std::string::npos && path_key >= next_layer_pos) return false;
  size_t colon = manifest.find(':', path_key);
  if (colon == std::string::npos) return false;
  size_t q0 = manifest.find('"', colon + 1);
  if (q0 == std::string::npos) return false;
  size_t q1 = manifest.find('"', q0 + 1);
  if (q1 == std::string::npos || q1 <= q0 + 1) return false;
  *out = manifest.substr(q0 + 1, q1 - q0 - 1);
  return true;
}

bool validate_four_layer_manifest(const std::string& manifest) {
  if (!contains(manifest, "\"layers\"") || !contains(manifest, "\"tensor_count\"") ||
      !contains(manifest, "\"slab\"")) {
    return false;
  }
  for (int layer = 0; layer < 4; ++layer) {
    std::string index_marker = std::string("\"index\": ") + std::to_string(layer);
    if (!contains(manifest, index_marker.c_str())) return false;
  }
  return true;
}

bool read_bf16_file(const std::string& path, size_t expected_count, std::vector<uint16_t>* out) {
  if (out == nullptr) return false;
  std::ifstream input(path, std::ios::binary);
  if (!input.good()) return false;
  input.seekg(0, std::ios::end);
  std::streamoff size = input.tellg();
  input.seekg(0, std::ios::beg);
  if (size != static_cast<std::streamoff>(expected_count * sizeof(uint16_t))) return false;
  out->resize(expected_count);
  input.read(reinterpret_cast<char*>(out->data()), size);
  return input.good();
}

__host__ __device__ float bf16_to_float(uint16_t bits) {
  union {
    uint32_t u;
    float f;
  } v;
  v.u = static_cast<uint32_t>(bits) << 16;
  return v.f;
}

__host__ __device__ uint16_t float_to_bf16_rne(float value) {
  union {
    uint32_t u;
    float f;
  } v;
  v.f = value;
  uint32_t lsb = (v.u >> 16) & 1u;
  uint32_t rounded = v.u + 0x7fffu + lsb;
  return static_cast<uint16_t>(rounded >> 16);
}

__host__ __device__ float bf16_round_float(float value) {
  return bf16_to_float(float_to_bf16_rne(value));
}

__global__ void layer0_rmsnorm_kernel(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* y) {
  extern __shared__ float shared[];
  int row = blockIdx.x;
  int tid = threadIdx.x;
  if (row >= kRows) return;
  const uint16_t* row_x = x + static_cast<size_t>(row) * kHidden;
  uint16_t* row_y = y + static_cast<size_t>(row) * kHidden;

  float sum = 0.0f;
  for (int col = tid; col < kHidden; col += blockDim.x) {
    float v = bf16_to_float(row_x[col]);
    sum += v * v;
  }
  shared[tid] = sum;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) shared[tid] += shared[tid + stride];
    __syncthreads();
  }

  float inv = rsqrtf(shared[0] / static_cast<float>(kHidden) + kEps);
  for (int col = tid; col < kHidden; col += blockDim.x) {
    float v = bf16_to_float(row_x[col]);
    float w = bf16_to_float(weight[col]);
    row_y[col] = float_to_bf16_rne(v * inv * (1.0f + w));
  }
}

__global__ void rope_q_kernel(
    const uint16_t* q,
    const float* cos,
    const float* sin,
    uint16_t* q_rope) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = kRows * kHeads * kHeadDim;
  if (idx >= total) return;
  int d = idx % kHeadDim;
  int tmp = idx / kHeadDim;
  int head = tmp % kHeads;
  int row = tmp / kHeads;
  int half = kHeadDim / 2;
  int q_base = row * kHeads * kHeadDim + head * kHeadDim;
  float x = bf16_to_float(q[q_base + d]);
  float rotated = d < half ? -bf16_to_float(q[q_base + d + half]) : bf16_to_float(q[q_base + d - half]);
  float prod0 = bf16_round_float(x * cos[row * kHeadDim + d]);
  float prod1 = bf16_round_float(rotated * sin[row * kHeadDim + d]);
  q_rope[head * kRows * kHeadDim + row * kHeadDim + d] = float_to_bf16_rne(prod0 + prod1);
}

__global__ void rope_k_transpose_v_kernel(
    const uint16_t* k,
    const uint16_t* v,
    const float* cos,
    const float* sin,
    uint16_t* k_rope,
    uint16_t* v_t) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = kRows * kHeadDim;
  if (idx >= total) return;
  int d = idx % kHeadDim;
  int row = idx / kHeadDim;
  int half = kHeadDim / 2;
  float x = bf16_to_float(k[row * kHeadDim + d]);
  float rotated = d < half ? -bf16_to_float(k[row * kHeadDim + d + half])
                           : bf16_to_float(k[row * kHeadDim + d - half]);
  float prod0 = bf16_round_float(x * cos[row * kHeadDim + d]);
  float prod1 = bf16_round_float(rotated * sin[row * kHeadDim + d]);
  k_rope[row * kHeadDim + d] = float_to_bf16_rne(prod0 + prod1);
  v_t[d * kRows + row] = v[row * kHeadDim + d];
}

__global__ void scale_mask_softmax_kernel(
    const uint16_t* scores,
    const float* mask,
    uint16_t* probs) {
  extern __shared__ float shared[];
  int block = blockIdx.x;
  int row = block % kRows;
  int head = block / kRows;
  int tid = threadIdx.x;
  int base = head * kRows * kRows + row * kRows;
  constexpr float scaling = 1.0f / 16.0f;

  float local_max = -INFINITY;
  for (int key = tid; key < kRows; key += blockDim.x) {
    float score = bf16_to_float(scores[base + key]);
    float scaled = bf16_round_float(score * scaling);
    float value = scaled + mask[row * kRows + key];
    local_max = fmaxf(local_max, value);
  }
  shared[tid] = local_max;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) shared[tid] = fmaxf(shared[tid], shared[tid + stride]);
    __syncthreads();
  }
  float max_value = shared[0];

  float local_sum = 0.0f;
  for (int key = tid; key < kRows; key += blockDim.x) {
    float score = bf16_to_float(scores[base + key]);
    float scaled = bf16_round_float(score * scaling);
    float value = scaled + mask[row * kRows + key];
    local_sum += expf(value - max_value);
  }
  shared[tid] = local_sum;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) shared[tid] += shared[tid + stride];
    __syncthreads();
  }
  float denom = shared[0];

  for (int key = tid; key < kRows; key += blockDim.x) {
    float score = bf16_to_float(scores[base + key]);
    float scaled = bf16_round_float(score * scaling);
    float value = scaled + mask[row * kRows + key];
    probs[base + key] = float_to_bf16_rne(expf(value - max_value) / denom);
  }
}

__global__ void merge_heads_kernel(const uint16_t* head_out, uint16_t* out) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = kRows * kHeads * kHeadDim;
  if (idx >= total) return;
  int d = idx % kHeadDim;
  int tmp = idx / kHeadDim;
  int head = tmp % kHeads;
  int row = tmp / kHeads;
  out[row * kHeads * kHeadDim + head * kHeadDim + d] =
      head_out[head * kRows * kHeadDim + row * kHeadDim + d];
}

__global__ void residual_add_kernel(
    const uint16_t* residual,
    const uint16_t* projected,
    uint16_t* output,
    size_t total) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  output[idx] = float_to_bf16_rne(bf16_to_float(residual[idx]) + bf16_to_float(projected[idx]));
}

__global__ void gelu_tanh_mul_kernel(
    const uint16_t* gate_bits,
    const uint16_t* up_bits,
    uint16_t* hidden_bits,
    size_t total) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  float gate = bf16_to_float(gate_bits[idx]);
  float up = bf16_to_float(up_bits[idx]);
  float cube = gate * gate * gate;
  float inner = 0.7978845608028654f * (gate + 0.044715f * cube);
  float gelu = 0.5f * gate * (1.0f + tanhf(inner));
  hidden_bits[idx] = float_to_bf16_rne(gelu * up);
}

int bf16_rowmajor_linear(
    hipblasHandle_t handle,
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* y,
    int m,
    int k,
    int n) {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  hipblasStatus_t status = hipblasGemmEx(
      handle,
      HIPBLAS_OP_T,
      HIPBLAS_OP_N,
      n,
      m,
      k,
      &alpha,
      weight,
      HIPBLAS_R_16B,
      k,
      x,
      HIPBLAS_R_16B,
      k,
      &beta,
      y,
      HIPBLAS_R_16B,
      n,
      HIPBLAS_COMPUTE_32F,
      HIPBLAS_GEMM_DEFAULT);
  if (status != HIPBLAS_STATUS_SUCCESS) {
    g_last_error = std::string("hipblasGemmEx failed: ") + std::to_string(status);
    return 1;
  }
  return 0;
}

}  // namespace

struct so101_pi05_g346_full_slab_no_profile_runner_handle {
  std::string weight_manifest_json_path;
  std::string layer0_rmsnorm_weight_path;
  std::string q_weight_path;
  std::string k_weight_path;
  std::string v_weight_path;
  std::string o_proj_weight_path;
  std::string post_attn_norm_weight_path;
  std::string gate_weight_path;
  std::string up_weight_path;
  std::string down_weight_path;
  std::string layer1_rmsnorm_weight_path;
  std::string layer1_q_weight_path;
  std::string layer1_k_weight_path;
  std::string layer1_v_weight_path;
  std::string layer1_o_proj_weight_path;
  std::string layer1_post_attn_norm_weight_path;
  std::string layer1_gate_weight_path;
  std::string layer1_up_weight_path;
  std::string layer1_down_weight_path;
  std::string layer2_rmsnorm_weight_path;
  std::string layer2_q_weight_path;
  std::string layer2_k_weight_path;
  std::string layer2_v_weight_path;
  std::string layer2_o_proj_weight_path;
  std::string layer2_post_attn_norm_weight_path;
  std::string layer2_gate_weight_path;
  std::string layer2_up_weight_path;
  std::string layer2_down_weight_path;
  std::string layer3_rmsnorm_weight_path;
  std::string layer3_q_weight_path;
  std::string layer3_k_weight_path;
  std::string layer3_v_weight_path;
  std::string layer3_o_proj_weight_path;
  std::string layer3_post_attn_norm_weight_path;
  std::string layer3_gate_weight_path;
  std::string layer3_up_weight_path;
  std::string layer3_down_weight_path;
  uint16_t* layer0_rmsnorm_weight_bf16 = nullptr;
  uint16_t* q_weight_bf16 = nullptr;
  uint16_t* k_weight_bf16 = nullptr;
  uint16_t* v_weight_bf16 = nullptr;
  uint16_t* o_proj_weight_bf16 = nullptr;
  uint16_t* post_attn_norm_weight_bf16 = nullptr;
  uint16_t* gate_weight_bf16 = nullptr;
  uint16_t* up_weight_bf16 = nullptr;
  uint16_t* down_weight_bf16 = nullptr;
  uint16_t* layer1_rmsnorm_weight_bf16 = nullptr;
  uint16_t* layer1_q_weight_bf16 = nullptr;
  uint16_t* layer1_k_weight_bf16 = nullptr;
  uint16_t* layer1_v_weight_bf16 = nullptr;
  uint16_t* layer1_o_proj_weight_bf16 = nullptr;
  uint16_t* layer1_post_attn_norm_weight_bf16 = nullptr;
  uint16_t* layer1_gate_weight_bf16 = nullptr;
  uint16_t* layer1_up_weight_bf16 = nullptr;
  uint16_t* layer1_down_weight_bf16 = nullptr;
  uint16_t* layer2_rmsnorm_weight_bf16 = nullptr;
  uint16_t* layer2_q_weight_bf16 = nullptr;
  uint16_t* layer2_k_weight_bf16 = nullptr;
  uint16_t* layer2_v_weight_bf16 = nullptr;
  uint16_t* layer2_o_proj_weight_bf16 = nullptr;
  uint16_t* layer2_post_attn_norm_weight_bf16 = nullptr;
  uint16_t* layer2_gate_weight_bf16 = nullptr;
  uint16_t* layer2_up_weight_bf16 = nullptr;
  uint16_t* layer2_down_weight_bf16 = nullptr;
  uint16_t* layer3_rmsnorm_weight_bf16 = nullptr;
  uint16_t* layer3_q_weight_bf16 = nullptr;
  uint16_t* layer3_k_weight_bf16 = nullptr;
  uint16_t* layer3_v_weight_bf16 = nullptr;
  uint16_t* layer3_o_proj_weight_bf16 = nullptr;
  uint16_t* layer3_post_attn_norm_weight_bf16 = nullptr;
  uint16_t* layer3_gate_weight_bf16 = nullptr;
  uint16_t* layer3_up_weight_bf16 = nullptr;
  uint16_t* layer3_down_weight_bf16 = nullptr;
  void* hidden_workspace_a = nullptr;
  void* hidden_workspace_b = nullptr;
  uint16_t* gate_scratch_bf16 = nullptr;
  uint16_t* up_scratch_bf16 = nullptr;
  uint16_t* hidden_scratch_bf16 = nullptr;
  uint16_t* q_rope_bf16 = nullptr;
  uint16_t* k_rope_bf16 = nullptr;
  uint16_t* v_t_bf16 = nullptr;
  uint16_t* scores_bf16 = nullptr;
  uint16_t* probs_bf16 = nullptr;
  uint16_t* head_out_bf16 = nullptr;
  hipblasHandle_t blas = nullptr;
  int hip_device_count = 0;
  unsigned long long run_count = 0;
};

struct so101_pi05_g346_full_slab_no_profile_runner_run_args {
  const void* hidden_in_bf16;
  void* hidden_out_bf16;
  const float* attention_mask_f32;
  const long long* position_ids_i64;
  const long long* cache_position_i64;
  const float* position_embeddings0_f32;
  const float* position_embeddings1_f32;
  void* dynamic_cache_state;
  void* profile_buffer;
  void* hip_stream;
};

extern "C" const char* so101_pi05_g346_full_slab_no_profile_runner_last_error() {
  return g_last_error.c_str();
}

extern "C" int so101_pi05_g346_full_slab_no_profile_runner_create(
    const char* weight_manifest_json_path,
    so101_pi05_g346_full_slab_no_profile_runner_handle** out_handle) {
  g_last_error.clear();
  if (out_handle == nullptr) {
    SET_ERROR_AND_RETURN(2, "out_handle is null");
  }
  *out_handle = nullptr;

  std::string manifest;
  if (!read_file(weight_manifest_json_path, &manifest)) {
    SET_ERROR_AND_RETURN(2, "weight_manifest_json_path is missing or unreadable");
  }
  if (!validate_four_layer_manifest(manifest)) {
    SET_ERROR_AND_RETURN(2, "weight manifest does not look like the G267 four-layer slab manifest");
  }
  std::string rmsnorm_path;
  std::string q_path;
  std::string k_path;
  std::string v_path;
  std::string o_proj_path;
  std::string post_attn_norm_path;
  std::string gate_path;
  std::string up_path;
  std::string down_path;
  std::string layer1_rmsnorm_path;
  std::string layer1_q_path;
  std::string layer1_k_path;
  std::string layer1_v_path;
  std::string layer1_o_proj_path;
  std::string layer1_post_attn_norm_path;
  std::string layer1_gate_path;
  std::string layer1_up_path;
  std::string layer1_down_path;
  std::string layer2_rmsnorm_path;
  std::string layer2_q_path;
  std::string layer2_k_path;
  std::string layer2_v_path;
  std::string layer2_o_proj_path;
  std::string layer2_post_attn_norm_path;
  std::string layer2_gate_path;
  std::string layer2_up_path;
  std::string layer2_down_path;
  std::string layer3_rmsnorm_path;
  std::string layer3_q_path;
  std::string layer3_k_path;
  std::string layer3_v_path;
  std::string layer3_o_proj_path;
  std::string layer3_post_attn_norm_path;
  std::string layer3_gate_path;
  std::string layer3_up_path;
  std::string layer3_down_path;
  if (!extract_layer_weight_path(manifest, 0, "input_layernorm.weight", &rmsnorm_path) ||
      !extract_layer_weight_path(manifest, 0, "self_attn.q_proj.weight", &q_path) ||
      !extract_layer_weight_path(manifest, 0, "self_attn.k_proj.weight", &k_path) ||
      !extract_layer_weight_path(manifest, 0, "self_attn.v_proj.weight", &v_path) ||
      !extract_layer_weight_path(manifest, 0, "self_attn.o_proj.weight", &o_proj_path) ||
      !extract_layer_weight_path(manifest, 0, "post_attention_layernorm.weight", &post_attn_norm_path) ||
      !extract_layer_weight_path(manifest, 0, "mlp.gate_proj.weight", &gate_path) ||
      !extract_layer_weight_path(manifest, 0, "mlp.up_proj.weight", &up_path) ||
      !extract_layer_weight_path(manifest, 0, "mlp.down_proj.weight", &down_path) ||
      !extract_layer_weight_path(manifest, 1, "input_layernorm.weight", &layer1_rmsnorm_path) ||
      !extract_layer_weight_path(manifest, 1, "self_attn.q_proj.weight", &layer1_q_path) ||
      !extract_layer_weight_path(manifest, 1, "self_attn.k_proj.weight", &layer1_k_path) ||
      !extract_layer_weight_path(manifest, 1, "self_attn.v_proj.weight", &layer1_v_path) ||
      !extract_layer_weight_path(manifest, 1, "self_attn.o_proj.weight", &layer1_o_proj_path) ||
      !extract_layer_weight_path(manifest, 1, "post_attention_layernorm.weight", &layer1_post_attn_norm_path) ||
      !extract_layer_weight_path(manifest, 1, "mlp.gate_proj.weight", &layer1_gate_path) ||
      !extract_layer_weight_path(manifest, 1, "mlp.up_proj.weight", &layer1_up_path) ||
      !extract_layer_weight_path(manifest, 1, "mlp.down_proj.weight", &layer1_down_path) ||
      !extract_layer_weight_path(manifest, 2, "input_layernorm.weight", &layer2_rmsnorm_path) ||
      !extract_layer_weight_path(manifest, 2, "self_attn.q_proj.weight", &layer2_q_path) ||
      !extract_layer_weight_path(manifest, 2, "self_attn.k_proj.weight", &layer2_k_path) ||
      !extract_layer_weight_path(manifest, 2, "self_attn.v_proj.weight", &layer2_v_path) ||
      !extract_layer_weight_path(manifest, 2, "self_attn.o_proj.weight", &layer2_o_proj_path) ||
      !extract_layer_weight_path(manifest, 2, "post_attention_layernorm.weight", &layer2_post_attn_norm_path) ||
      !extract_layer_weight_path(manifest, 2, "mlp.gate_proj.weight", &layer2_gate_path) ||
      !extract_layer_weight_path(manifest, 2, "mlp.up_proj.weight", &layer2_up_path) ||
      !extract_layer_weight_path(manifest, 2, "mlp.down_proj.weight", &layer2_down_path) ||
      !extract_layer_weight_path(manifest, 3, "input_layernorm.weight", &layer3_rmsnorm_path) ||
      !extract_layer_weight_path(manifest, 3, "self_attn.q_proj.weight", &layer3_q_path) ||
      !extract_layer_weight_path(manifest, 3, "self_attn.k_proj.weight", &layer3_k_path) ||
      !extract_layer_weight_path(manifest, 3, "self_attn.v_proj.weight", &layer3_v_path) ||
      !extract_layer_weight_path(manifest, 3, "self_attn.o_proj.weight", &layer3_o_proj_path) ||
      !extract_layer_weight_path(manifest, 3, "post_attention_layernorm.weight", &layer3_post_attn_norm_path) ||
      !extract_layer_weight_path(manifest, 3, "mlp.gate_proj.weight", &layer3_gate_path) ||
      !extract_layer_weight_path(manifest, 3, "mlp.up_proj.weight", &layer3_up_path) ||
      !extract_layer_weight_path(manifest, 3, "mlp.down_proj.weight", &layer3_down_path)) {
    SET_ERROR_AND_RETURN(2, "one or more layer0 RMSNorm/Q/K/V/O/post-norm/MLP, layer1 RMSNorm/Q/K/V/O/post-norm/MLP, layer2 RMSNorm/Q/K/V/O/post-norm/MLP, or layer3 post-norm/MLP/residual weight paths were not found");
  }

  std::vector<uint16_t> host_rmsnorm;
  std::vector<uint16_t> host_q;
  std::vector<uint16_t> host_k;
  std::vector<uint16_t> host_v;
  std::vector<uint16_t> host_o_proj;
  std::vector<uint16_t> host_post_attn_norm;
  std::vector<uint16_t> host_gate;
  std::vector<uint16_t> host_up;
  std::vector<uint16_t> host_down;
  std::vector<uint16_t> host_layer1_rmsnorm;
  std::vector<uint16_t> host_layer1_q;
  std::vector<uint16_t> host_layer1_k;
  std::vector<uint16_t> host_layer1_v;
  std::vector<uint16_t> host_layer1_o_proj;
  std::vector<uint16_t> host_layer1_post_attn_norm;
  std::vector<uint16_t> host_layer1_gate;
  std::vector<uint16_t> host_layer1_up;
  std::vector<uint16_t> host_layer1_down;
  std::vector<uint16_t> host_layer2_rmsnorm;
  std::vector<uint16_t> host_layer2_q;
  std::vector<uint16_t> host_layer2_k;
  std::vector<uint16_t> host_layer2_v;
  std::vector<uint16_t> host_layer2_o_proj;
  std::vector<uint16_t> host_layer2_post_attn_norm;
  std::vector<uint16_t> host_layer2_gate;
  std::vector<uint16_t> host_layer2_up;
  std::vector<uint16_t> host_layer2_down;
  std::vector<uint16_t> host_layer3_rmsnorm;
  std::vector<uint16_t> host_layer3_q;
  std::vector<uint16_t> host_layer3_k;
  std::vector<uint16_t> host_layer3_v;
  std::vector<uint16_t> host_layer3_o_proj;
  std::vector<uint16_t> host_layer3_post_attn_norm;
  std::vector<uint16_t> host_layer3_gate;
  std::vector<uint16_t> host_layer3_up;
  std::vector<uint16_t> host_layer3_down;
  if (!read_bf16_file(rmsnorm_path, kHidden, &host_rmsnorm) ||
      !read_bf16_file(q_path, static_cast<size_t>(kHidden) * kHidden, &host_q) ||
      !read_bf16_file(k_path, static_cast<size_t>(kKvOut) * kHidden, &host_k) ||
      !read_bf16_file(v_path, static_cast<size_t>(kKvOut) * kHidden, &host_v) ||
      !read_bf16_file(o_proj_path, static_cast<size_t>(kHidden) * kHidden, &host_o_proj) ||
      !read_bf16_file(post_attn_norm_path, kHidden, &host_post_attn_norm) ||
      !read_bf16_file(gate_path, static_cast<size_t>(kIntermediate) * kHidden, &host_gate) ||
      !read_bf16_file(up_path, static_cast<size_t>(kIntermediate) * kHidden, &host_up) ||
      !read_bf16_file(down_path, static_cast<size_t>(kHidden) * kIntermediate, &host_down) ||
      !read_bf16_file(layer1_rmsnorm_path, kHidden, &host_layer1_rmsnorm) ||
      !read_bf16_file(layer1_q_path, static_cast<size_t>(kHidden) * kHidden, &host_layer1_q) ||
      !read_bf16_file(layer1_k_path, static_cast<size_t>(kKvOut) * kHidden, &host_layer1_k) ||
      !read_bf16_file(layer1_v_path, static_cast<size_t>(kKvOut) * kHidden, &host_layer1_v) ||
      !read_bf16_file(layer1_o_proj_path, static_cast<size_t>(kHidden) * kHidden, &host_layer1_o_proj) ||
      !read_bf16_file(layer1_post_attn_norm_path, kHidden, &host_layer1_post_attn_norm) ||
      !read_bf16_file(layer1_gate_path, static_cast<size_t>(kIntermediate) * kHidden, &host_layer1_gate) ||
      !read_bf16_file(layer1_up_path, static_cast<size_t>(kIntermediate) * kHidden, &host_layer1_up) ||
      !read_bf16_file(layer1_down_path, static_cast<size_t>(kHidden) * kIntermediate, &host_layer1_down) ||
      !read_bf16_file(layer2_rmsnorm_path, kHidden, &host_layer2_rmsnorm) ||
      !read_bf16_file(layer2_q_path, static_cast<size_t>(kHidden) * kHidden, &host_layer2_q) ||
      !read_bf16_file(layer2_k_path, static_cast<size_t>(kKvOut) * kHidden, &host_layer2_k) ||
      !read_bf16_file(layer2_v_path, static_cast<size_t>(kKvOut) * kHidden, &host_layer2_v) ||
      !read_bf16_file(layer2_o_proj_path, static_cast<size_t>(kHidden) * kHidden, &host_layer2_o_proj) ||
      !read_bf16_file(layer2_post_attn_norm_path, kHidden, &host_layer2_post_attn_norm) ||
      !read_bf16_file(layer2_gate_path, static_cast<size_t>(kIntermediate) * kHidden, &host_layer2_gate) ||
      !read_bf16_file(layer2_up_path, static_cast<size_t>(kIntermediate) * kHidden, &host_layer2_up) ||
      !read_bf16_file(layer2_down_path, static_cast<size_t>(kHidden) * kIntermediate, &host_layer2_down) ||
      !read_bf16_file(layer3_rmsnorm_path, kHidden, &host_layer3_rmsnorm) ||
      !read_bf16_file(layer3_q_path, static_cast<size_t>(kHidden) * kHidden, &host_layer3_q) ||
      !read_bf16_file(layer3_k_path, static_cast<size_t>(kKvOut) * kHidden, &host_layer3_k) ||
      !read_bf16_file(layer3_v_path, static_cast<size_t>(kKvOut) * kHidden, &host_layer3_v) ||
      !read_bf16_file(layer3_o_proj_path, static_cast<size_t>(kHidden) * kHidden, &host_layer3_o_proj) ||
      !read_bf16_file(layer3_post_attn_norm_path, kHidden, &host_layer3_post_attn_norm) ||
      !read_bf16_file(layer3_gate_path, static_cast<size_t>(kIntermediate) * kHidden, &host_layer3_gate) ||
      !read_bf16_file(layer3_up_path, static_cast<size_t>(kIntermediate) * kHidden, &host_layer3_up) ||
      !read_bf16_file(layer3_down_path, static_cast<size_t>(kHidden) * kIntermediate, &host_layer3_down)) {
    SET_ERROR_AND_RETURN(2, "one or more layer0 RMSNorm/Q/K/V/O/post-norm/MLP, layer1 RMSNorm/Q/K/V/O/post-norm/MLP, layer2 RMSNorm/Q/K/V/O/post-norm/MLP, or layer3 post-norm/MLP/residual BF16 files have invalid element count");
  }

  int device_count = 0;
  hipError_t hip_status = hipGetDeviceCount(&device_count);
  if (hip_status != hipSuccess) {
    g_last_error = std::string("hipGetDeviceCount failed: ") + hipGetErrorString(hip_status);
    return 1;
  }
  if (device_count <= 0) {
    SET_ERROR_AND_RETURN(1, "no HIP devices available");
  }

  auto* handle = new so101_pi05_g346_full_slab_no_profile_runner_handle();
  handle->weight_manifest_json_path = weight_manifest_json_path;
  handle->layer0_rmsnorm_weight_path = rmsnorm_path;
  handle->q_weight_path = q_path;
  handle->k_weight_path = k_path;
  handle->v_weight_path = v_path;
  handle->o_proj_weight_path = o_proj_path;
  handle->post_attn_norm_weight_path = post_attn_norm_path;
  handle->gate_weight_path = gate_path;
  handle->up_weight_path = up_path;
  handle->down_weight_path = down_path;
  handle->layer1_rmsnorm_weight_path = layer1_rmsnorm_path;
  handle->layer1_q_weight_path = layer1_q_path;
  handle->layer1_k_weight_path = layer1_k_path;
  handle->layer1_v_weight_path = layer1_v_path;
  handle->layer1_o_proj_weight_path = layer1_o_proj_path;
  handle->layer1_post_attn_norm_weight_path = layer1_post_attn_norm_path;
  handle->layer1_gate_weight_path = layer1_gate_path;
  handle->layer1_up_weight_path = layer1_up_path;
  handle->layer1_down_weight_path = layer1_down_path;
  handle->layer2_rmsnorm_weight_path = layer2_rmsnorm_path;
  handle->layer2_q_weight_path = layer2_q_path;
  handle->layer2_k_weight_path = layer2_k_path;
  handle->layer2_v_weight_path = layer2_v_path;
  handle->layer2_o_proj_weight_path = layer2_o_proj_path;
  handle->layer2_post_attn_norm_weight_path = layer2_post_attn_norm_path;
  handle->layer2_gate_weight_path = layer2_gate_path;
  handle->layer2_up_weight_path = layer2_up_path;
  handle->layer2_down_weight_path = layer2_down_path;
  handle->layer3_rmsnorm_weight_path = layer3_rmsnorm_path;
  handle->layer3_q_weight_path = layer3_q_path;
  handle->layer3_k_weight_path = layer3_k_path;
  handle->layer3_v_weight_path = layer3_v_path;
  handle->layer3_o_proj_weight_path = layer3_o_proj_path;
  handle->layer3_post_attn_norm_weight_path = layer3_post_attn_norm_path;
  handle->layer3_gate_weight_path = layer3_gate_path;
  handle->layer3_up_weight_path = layer3_up_path;
  handle->layer3_down_weight_path = layer3_down_path;
  handle->hip_device_count = device_count;
  HIP_TRY(hipMalloc(&handle->layer0_rmsnorm_weight_bf16, sizeof(uint16_t) * host_rmsnorm.size()));
  HIP_TRY(hipMalloc(&handle->q_weight_bf16, sizeof(uint16_t) * host_q.size()));
  HIP_TRY(hipMalloc(&handle->k_weight_bf16, sizeof(uint16_t) * host_k.size()));
  HIP_TRY(hipMalloc(&handle->v_weight_bf16, sizeof(uint16_t) * host_v.size()));
  HIP_TRY(hipMalloc(&handle->o_proj_weight_bf16, sizeof(uint16_t) * host_o_proj.size()));
  HIP_TRY(hipMalloc(&handle->post_attn_norm_weight_bf16, sizeof(uint16_t) * host_post_attn_norm.size()));
  HIP_TRY(hipMalloc(&handle->gate_weight_bf16, sizeof(uint16_t) * host_gate.size()));
  HIP_TRY(hipMalloc(&handle->up_weight_bf16, sizeof(uint16_t) * host_up.size()));
  HIP_TRY(hipMalloc(&handle->down_weight_bf16, sizeof(uint16_t) * host_down.size()));
  HIP_TRY(hipMalloc(&handle->layer1_rmsnorm_weight_bf16, sizeof(uint16_t) * host_layer1_rmsnorm.size()));
  HIP_TRY(hipMalloc(&handle->layer1_q_weight_bf16, sizeof(uint16_t) * host_layer1_q.size()));
  HIP_TRY(hipMalloc(&handle->layer1_k_weight_bf16, sizeof(uint16_t) * host_layer1_k.size()));
  HIP_TRY(hipMalloc(&handle->layer1_v_weight_bf16, sizeof(uint16_t) * host_layer1_v.size()));
  HIP_TRY(hipMalloc(&handle->layer1_o_proj_weight_bf16, sizeof(uint16_t) * host_layer1_o_proj.size()));
  HIP_TRY(hipMalloc(&handle->layer1_post_attn_norm_weight_bf16, sizeof(uint16_t) * host_layer1_post_attn_norm.size()));
  HIP_TRY(hipMalloc(&handle->layer1_gate_weight_bf16, sizeof(uint16_t) * host_layer1_gate.size()));
  HIP_TRY(hipMalloc(&handle->layer1_up_weight_bf16, sizeof(uint16_t) * host_layer1_up.size()));
  HIP_TRY(hipMalloc(&handle->layer1_down_weight_bf16, sizeof(uint16_t) * host_layer1_down.size()));
  HIP_TRY(hipMalloc(&handle->layer2_rmsnorm_weight_bf16, sizeof(uint16_t) * host_layer2_rmsnorm.size()));
  HIP_TRY(hipMalloc(&handle->layer2_q_weight_bf16, sizeof(uint16_t) * host_layer2_q.size()));
  HIP_TRY(hipMalloc(&handle->layer2_k_weight_bf16, sizeof(uint16_t) * host_layer2_k.size()));
  HIP_TRY(hipMalloc(&handle->layer2_v_weight_bf16, sizeof(uint16_t) * host_layer2_v.size()));
  HIP_TRY(hipMalloc(&handle->layer2_o_proj_weight_bf16, sizeof(uint16_t) * host_layer2_o_proj.size()));
  HIP_TRY(hipMalloc(&handle->layer2_post_attn_norm_weight_bf16, sizeof(uint16_t) * host_layer2_post_attn_norm.size()));
  HIP_TRY(hipMalloc(&handle->layer2_gate_weight_bf16, sizeof(uint16_t) * host_layer2_gate.size()));
  HIP_TRY(hipMalloc(&handle->layer2_up_weight_bf16, sizeof(uint16_t) * host_layer2_up.size()));
  HIP_TRY(hipMalloc(&handle->layer2_down_weight_bf16, sizeof(uint16_t) * host_layer2_down.size()));
  HIP_TRY(hipMalloc(&handle->layer3_rmsnorm_weight_bf16, sizeof(uint16_t) * host_layer3_rmsnorm.size()));
  HIP_TRY(hipMalloc(&handle->layer3_q_weight_bf16, sizeof(uint16_t) * host_layer3_q.size()));
  HIP_TRY(hipMalloc(&handle->layer3_k_weight_bf16, sizeof(uint16_t) * host_layer3_k.size()));
  HIP_TRY(hipMalloc(&handle->layer3_v_weight_bf16, sizeof(uint16_t) * host_layer3_v.size()));
  HIP_TRY(hipMalloc(&handle->layer3_o_proj_weight_bf16, sizeof(uint16_t) * host_layer3_o_proj.size()));
  HIP_TRY(hipMalloc(&handle->layer3_post_attn_norm_weight_bf16, sizeof(uint16_t) * host_layer3_post_attn_norm.size()));
  HIP_TRY(hipMalloc(&handle->layer3_gate_weight_bf16, sizeof(uint16_t) * host_layer3_gate.size()));
  HIP_TRY(hipMalloc(&handle->layer3_up_weight_bf16, sizeof(uint16_t) * host_layer3_up.size()));
  HIP_TRY(hipMalloc(&handle->layer3_down_weight_bf16, sizeof(uint16_t) * host_layer3_down.size()));
  HIP_TRY(hipMemcpy(
      handle->layer0_rmsnorm_weight_bf16,
      host_rmsnorm.data(),
      sizeof(uint16_t) * host_rmsnorm.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(handle->q_weight_bf16, host_q.data(), sizeof(uint16_t) * host_q.size(), hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(handle->k_weight_bf16, host_k.data(), sizeof(uint16_t) * host_k.size(), hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(handle->v_weight_bf16, host_v.data(), sizeof(uint16_t) * host_v.size(), hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->o_proj_weight_bf16,
      host_o_proj.data(),
      sizeof(uint16_t) * host_o_proj.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->post_attn_norm_weight_bf16,
      host_post_attn_norm.data(),
      sizeof(uint16_t) * host_post_attn_norm.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(handle->gate_weight_bf16, host_gate.data(), sizeof(uint16_t) * host_gate.size(), hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(handle->up_weight_bf16, host_up.data(), sizeof(uint16_t) * host_up.size(), hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(handle->down_weight_bf16, host_down.data(), sizeof(uint16_t) * host_down.size(), hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer1_rmsnorm_weight_bf16,
      host_layer1_rmsnorm.data(),
      sizeof(uint16_t) * host_layer1_rmsnorm.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer1_q_weight_bf16,
      host_layer1_q.data(),
      sizeof(uint16_t) * host_layer1_q.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer1_k_weight_bf16,
      host_layer1_k.data(),
      sizeof(uint16_t) * host_layer1_k.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer1_v_weight_bf16,
      host_layer1_v.data(),
      sizeof(uint16_t) * host_layer1_v.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer1_o_proj_weight_bf16,
      host_layer1_o_proj.data(),
      sizeof(uint16_t) * host_layer1_o_proj.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer1_post_attn_norm_weight_bf16,
      host_layer1_post_attn_norm.data(),
      sizeof(uint16_t) * host_layer1_post_attn_norm.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer1_gate_weight_bf16,
      host_layer1_gate.data(),
      sizeof(uint16_t) * host_layer1_gate.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer1_up_weight_bf16,
      host_layer1_up.data(),
      sizeof(uint16_t) * host_layer1_up.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer1_down_weight_bf16,
      host_layer1_down.data(),
      sizeof(uint16_t) * host_layer1_down.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer2_rmsnorm_weight_bf16,
      host_layer2_rmsnorm.data(),
      sizeof(uint16_t) * host_layer2_rmsnorm.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer2_q_weight_bf16,
      host_layer2_q.data(),
      sizeof(uint16_t) * host_layer2_q.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer2_k_weight_bf16,
      host_layer2_k.data(),
      sizeof(uint16_t) * host_layer2_k.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer2_v_weight_bf16,
      host_layer2_v.data(),
      sizeof(uint16_t) * host_layer2_v.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer2_o_proj_weight_bf16,
      host_layer2_o_proj.data(),
      sizeof(uint16_t) * host_layer2_o_proj.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer2_post_attn_norm_weight_bf16,
      host_layer2_post_attn_norm.data(),
      sizeof(uint16_t) * host_layer2_post_attn_norm.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer2_gate_weight_bf16,
      host_layer2_gate.data(),
      sizeof(uint16_t) * host_layer2_gate.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer2_up_weight_bf16,
      host_layer2_up.data(),
      sizeof(uint16_t) * host_layer2_up.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer2_down_weight_bf16,
      host_layer2_down.data(),
      sizeof(uint16_t) * host_layer2_down.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer3_rmsnorm_weight_bf16,
      host_layer3_rmsnorm.data(),
      sizeof(uint16_t) * host_layer3_rmsnorm.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer3_q_weight_bf16,
      host_layer3_q.data(),
      sizeof(uint16_t) * host_layer3_q.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer3_k_weight_bf16,
      host_layer3_k.data(),
      sizeof(uint16_t) * host_layer3_k.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer3_v_weight_bf16,
      host_layer3_v.data(),
      sizeof(uint16_t) * host_layer3_v.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer3_o_proj_weight_bf16,
      host_layer3_o_proj.data(),
      sizeof(uint16_t) * host_layer3_o_proj.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer3_post_attn_norm_weight_bf16,
      host_layer3_post_attn_norm.data(),
      sizeof(uint16_t) * host_layer3_post_attn_norm.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer3_gate_weight_bf16,
      host_layer3_gate.data(),
      sizeof(uint16_t) * host_layer3_gate.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer3_up_weight_bf16,
      host_layer3_up.data(),
      sizeof(uint16_t) * host_layer3_up.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(
      handle->layer3_down_weight_bf16,
      host_layer3_down.data(),
      sizeof(uint16_t) * host_layer3_down.size(),
      hipMemcpyHostToDevice));
  HIP_TRY(hipMalloc(&handle->hidden_workspace_a, kHiddenWorkspaceBytes));
  HIP_TRY(hipMalloc(&handle->hidden_workspace_b, kHiddenWorkspaceBytes));
  HIP_TRY(hipMalloc(&handle->gate_scratch_bf16, kIntermediateBytes));
  HIP_TRY(hipMalloc(&handle->up_scratch_bf16, kIntermediateBytes));
  HIP_TRY(hipMalloc(&handle->hidden_scratch_bf16, kIntermediateBytes));
  HIP_TRY(hipMalloc(&handle->q_rope_bf16, kHiddenBytes));
  HIP_TRY(hipMalloc(&handle->k_rope_bf16, kKvBytes));
  HIP_TRY(hipMalloc(&handle->v_t_bf16, kKvBytes));
  HIP_TRY(hipMalloc(&handle->scores_bf16, kScoreBytes));
  HIP_TRY(hipMalloc(&handle->probs_bf16, kScoreBytes));
  HIP_TRY(hipMalloc(&handle->head_out_bf16, kHiddenBytes));
  HIPBLAS_TRY(hipblasCreate(&handle->blas));
  HIPBLAS_TRY(hipblasSetAtomicsMode(handle->blas, HIPBLAS_ATOMICS_NOT_ALLOWED));
  *out_handle = handle;
  return 0;
}

extern "C" int so101_pi05_g346_full_slab_no_profile_runner_run(
    so101_pi05_g346_full_slab_no_profile_runner_handle* handle,
    const so101_pi05_g346_full_slab_no_profile_runner_run_args* args) {
  g_last_error.clear();
  if (handle == nullptr) {
    SET_ERROR_AND_RETURN(2, "handle is null");
  }
  if (args == nullptr) {
    SET_ERROR_AND_RETURN(2, "run args are null");
  }
  if (handle->layer0_rmsnorm_weight_bf16 == nullptr || handle->q_weight_bf16 == nullptr ||
      handle->k_weight_bf16 == nullptr || handle->v_weight_bf16 == nullptr ||
      handle->o_proj_weight_bf16 == nullptr || handle->post_attn_norm_weight_bf16 == nullptr ||
      handle->gate_weight_bf16 == nullptr || handle->up_weight_bf16 == nullptr ||
      handle->down_weight_bf16 == nullptr || handle->layer1_rmsnorm_weight_bf16 == nullptr ||
      handle->layer1_q_weight_bf16 == nullptr || handle->layer1_k_weight_bf16 == nullptr ||
      handle->layer1_v_weight_bf16 == nullptr || handle->layer1_o_proj_weight_bf16 == nullptr ||
      handle->layer1_post_attn_norm_weight_bf16 == nullptr || handle->layer1_gate_weight_bf16 == nullptr ||
      handle->layer1_up_weight_bf16 == nullptr || handle->layer1_down_weight_bf16 == nullptr ||
      handle->layer2_rmsnorm_weight_bf16 == nullptr || handle->layer2_q_weight_bf16 == nullptr ||
      handle->layer2_k_weight_bf16 == nullptr || handle->layer2_v_weight_bf16 == nullptr ||
      handle->layer2_o_proj_weight_bf16 == nullptr || handle->layer2_post_attn_norm_weight_bf16 == nullptr ||
      handle->layer2_gate_weight_bf16 == nullptr || handle->layer2_up_weight_bf16 == nullptr ||
      handle->layer2_down_weight_bf16 == nullptr || handle->layer3_rmsnorm_weight_bf16 == nullptr ||
      handle->layer3_q_weight_bf16 == nullptr || handle->layer3_k_weight_bf16 == nullptr ||
      handle->layer3_v_weight_bf16 == nullptr || handle->layer3_o_proj_weight_bf16 == nullptr ||
      handle->layer3_post_attn_norm_weight_bf16 == nullptr || handle->layer3_gate_weight_bf16 == nullptr ||
      handle->layer3_up_weight_bf16 == nullptr || handle->layer3_down_weight_bf16 == nullptr ||
      handle->hidden_workspace_a == nullptr || handle->hidden_workspace_b == nullptr ||
      handle->gate_scratch_bf16 == nullptr || handle->up_scratch_bf16 == nullptr ||
      handle->hidden_scratch_bf16 == nullptr ||
      handle->q_rope_bf16 == nullptr || handle->k_rope_bf16 == nullptr ||
      handle->v_t_bf16 == nullptr || handle->scores_bf16 == nullptr ||
      handle->probs_bf16 == nullptr || handle->head_out_bf16 == nullptr || handle->blas == nullptr) {
    SET_ERROR_AND_RETURN(2, "full-slab runner layer0/layer1 plus layer2 RMSNorm/Q/K/V attention/output/post-norm/MLP and layer3 post-norm/MLP/residual state is incomplete");
  }
  if (args->hidden_in_bf16 == nullptr || args->hidden_out_bf16 == nullptr ||
      args->attention_mask_f32 == nullptr || args->position_ids_i64 == nullptr ||
      args->cache_position_i64 == nullptr || args->position_embeddings0_f32 == nullptr ||
      args->position_embeddings1_f32 == nullptr) {
    SET_ERROR_AND_RETURN(2, "required fixed-prefix or hidden output pointer is null");
  }

  hipStream_t stream = reinterpret_cast<hipStream_t>(args->hip_stream);
  HIPBLAS_TRY(hipblasSetStream(handle->blas, stream));

  auto* rmsnorm_out = reinterpret_cast<uint16_t*>(handle->hidden_workspace_a);
  auto* q_out = reinterpret_cast<uint16_t*>(handle->gate_scratch_bf16);
  auto* k_out = q_out + kHiddenElements;
  auto* v_out = k_out + kKvElements;
  auto* layer1_q_out = q_out;
  auto* layer1_k_out = k_out;
  auto* layer1_v_out = v_out;
  auto* layer2_q_out = q_out;
  auto* layer2_k_out = k_out;
  auto* layer2_v_out = v_out;
  auto* layer3_q_out = q_out;
  auto* layer3_k_out = k_out;
  auto* layer3_v_out = v_out;
  auto* attention_value = reinterpret_cast<uint16_t*>(handle->hidden_workspace_b);
  auto* attention_residual = reinterpret_cast<uint16_t*>(args->hidden_out_bf16);
  auto* post_norm_out = reinterpret_cast<uint16_t*>(handle->hidden_workspace_a);
  auto* mlp_out = reinterpret_cast<uint16_t*>(handle->hidden_workspace_b);
  auto* layer1_residual_input = reinterpret_cast<uint16_t*>(handle->hidden_workspace_a);
  auto* layer2_residual_input = reinterpret_cast<uint16_t*>(handle->hidden_workspace_a);
  auto* layer3_residual_input = reinterpret_cast<uint16_t*>(handle->up_scratch_bf16);

  const int threads = 256;
  layer0_rmsnorm_kernel<<<kRows, threads, threads * sizeof(float), stream>>>(
      reinterpret_cast<const uint16_t*>(args->hidden_in_bf16),
      handle->layer0_rmsnorm_weight_bf16,
      rmsnorm_out);
  HIP_TRY(hipGetLastError());

  if (bf16_rowmajor_linear(handle->blas, rmsnorm_out, handle->q_weight_bf16, q_out, kRows, kHidden, kHidden) != 0) {
    return 1;
  }
  if (bf16_rowmajor_linear(handle->blas, rmsnorm_out, handle->k_weight_bf16, k_out, kRows, kHidden, kKvOut) != 0) {
    return 1;
  }
  if (bf16_rowmajor_linear(handle->blas, rmsnorm_out, handle->v_weight_bf16, v_out, kRows, kHidden, kKvOut) != 0) {
    return 1;
  }

  const int q_blocks = static_cast<int>((kHiddenElements + threads - 1) / threads);
  const int kv_blocks = static_cast<int>((kKvElements + threads - 1) / threads);
  rope_q_kernel<<<q_blocks, threads, 0, stream>>>(
      q_out,
      args->position_embeddings0_f32,
      args->position_embeddings1_f32,
      handle->q_rope_bf16);
  HIP_TRY(hipGetLastError());
  rope_k_transpose_v_kernel<<<kv_blocks, threads, 0, stream>>>(
      k_out,
      v_out,
      args->position_embeddings0_f32,
      args->position_embeddings1_f32,
      handle->k_rope_bf16,
      handle->v_t_bf16);
  HIP_TRY(hipGetLastError());

  for (int head = 0; head < kHeads; ++head) {
    uint16_t* q_head = handle->q_rope_bf16 + static_cast<size_t>(head) * kRows * kHeadDim;
    uint16_t* score_head = handle->scores_bf16 + static_cast<size_t>(head) * kRows * kRows;
    if (bf16_rowmajor_linear(handle->blas, q_head, handle->k_rope_bf16, score_head, kRows, kHeadDim, kRows) != 0) {
      return 1;
    }
  }

  const int softmax_threads = 256;
  const size_t softmax_shared = static_cast<size_t>(softmax_threads) * sizeof(float);
  scale_mask_softmax_kernel<<<kRows * kHeads, softmax_threads, softmax_shared, stream>>>(
      handle->scores_bf16,
      args->attention_mask_f32,
      handle->probs_bf16);
  HIP_TRY(hipGetLastError());

  for (int head = 0; head < kHeads; ++head) {
    uint16_t* prob_head = handle->probs_bf16 + static_cast<size_t>(head) * kRows * kRows;
    uint16_t* out_head = handle->head_out_bf16 + static_cast<size_t>(head) * kRows * kHeadDim;
    if (bf16_rowmajor_linear(handle->blas, prob_head, handle->v_t_bf16, out_head, kRows, kRows, kHeadDim) != 0) {
      return 1;
    }
  }

  const int merge_blocks = static_cast<int>((kHiddenElements + threads - 1) / threads);
  merge_heads_kernel<<<merge_blocks, threads, 0, stream>>>(
      handle->head_out_bf16,
      attention_value);
  HIP_TRY(hipGetLastError());

  if (bf16_rowmajor_linear(
          handle->blas,
          attention_value,
          handle->o_proj_weight_bf16,
          attention_residual,
          kRows,
          kHidden,
          kHidden) != 0) {
    return 1;
  }
  residual_add_kernel<<<merge_blocks, threads, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(args->hidden_in_bf16),
      attention_residual,
      attention_residual,
      kHiddenElements);
  HIP_TRY(hipGetLastError());

  layer0_rmsnorm_kernel<<<kRows, threads, threads * sizeof(float), stream>>>(
      attention_residual,
      handle->post_attn_norm_weight_bf16,
      post_norm_out);
  HIP_TRY(hipGetLastError());

  if (bf16_rowmajor_linear(
          handle->blas,
          post_norm_out,
          handle->gate_weight_bf16,
          handle->gate_scratch_bf16,
          kRows,
          kHidden,
          kIntermediate) != 0) {
    return 1;
  }
  if (bf16_rowmajor_linear(
          handle->blas,
          post_norm_out,
          handle->up_weight_bf16,
          handle->up_scratch_bf16,
          kRows,
          kHidden,
          kIntermediate) != 0) {
    return 1;
  }
  const int intermediate_blocks = static_cast<int>((kIntermediateElements + threads - 1) / threads);
  gelu_tanh_mul_kernel<<<intermediate_blocks, threads, 0, stream>>>(
      handle->gate_scratch_bf16,
      handle->up_scratch_bf16,
      handle->hidden_scratch_bf16,
      kIntermediateElements);
  HIP_TRY(hipGetLastError());

  if (bf16_rowmajor_linear(
          handle->blas,
          handle->hidden_scratch_bf16,
          handle->down_weight_bf16,
          mlp_out,
          kRows,
          kIntermediate,
          kHidden) != 0) {
    return 1;
  }
  residual_add_kernel<<<merge_blocks, threads, 0, stream>>>(
      attention_residual,
      mlp_out,
      reinterpret_cast<uint16_t*>(args->hidden_out_bf16),
      kHiddenElements);
  HIP_TRY(hipGetLastError());
  HIP_TRY(hipMemcpyAsync(layer1_residual_input, args->hidden_out_bf16, kHiddenBytes, hipMemcpyDeviceToDevice, stream));
  layer0_rmsnorm_kernel<<<kRows, threads, threads * sizeof(float), stream>>>(
      reinterpret_cast<const uint16_t*>(args->hidden_out_bf16),
      handle->layer1_rmsnorm_weight_bf16,
      reinterpret_cast<uint16_t*>(args->hidden_out_bf16));
  HIP_TRY(hipGetLastError());
  if (bf16_rowmajor_linear(
          handle->blas,
          reinterpret_cast<const uint16_t*>(args->hidden_out_bf16),
          handle->layer1_q_weight_bf16,
          layer1_q_out,
          kRows,
          kHidden,
          kHidden) != 0) {
    return 1;
  }
  if (bf16_rowmajor_linear(
          handle->blas,
          reinterpret_cast<const uint16_t*>(args->hidden_out_bf16),
          handle->layer1_k_weight_bf16,
          layer1_k_out,
          kRows,
          kHidden,
          kKvOut) != 0) {
    return 1;
  }
  if (bf16_rowmajor_linear(
          handle->blas,
          reinterpret_cast<const uint16_t*>(args->hidden_out_bf16),
          handle->layer1_v_weight_bf16,
          layer1_v_out,
          kRows,
          kHidden,
          kKvOut) != 0) {
    return 1;
  }

  rope_q_kernel<<<q_blocks, threads, 0, stream>>>(
      layer1_q_out,
      args->position_embeddings0_f32,
      args->position_embeddings1_f32,
      handle->q_rope_bf16);
  HIP_TRY(hipGetLastError());
  rope_k_transpose_v_kernel<<<kv_blocks, threads, 0, stream>>>(
      layer1_k_out,
      layer1_v_out,
      args->position_embeddings0_f32,
      args->position_embeddings1_f32,
      handle->k_rope_bf16,
      handle->v_t_bf16);
  HIP_TRY(hipGetLastError());

  for (int head = 0; head < kHeads; ++head) {
    uint16_t* q_head = handle->q_rope_bf16 + static_cast<size_t>(head) * kRows * kHeadDim;
    uint16_t* score_head = handle->scores_bf16 + static_cast<size_t>(head) * kRows * kRows;
    if (bf16_rowmajor_linear(handle->blas, q_head, handle->k_rope_bf16, score_head, kRows, kHeadDim, kRows) != 0) {
      return 1;
    }
  }

  scale_mask_softmax_kernel<<<kRows * kHeads, softmax_threads, softmax_shared, stream>>>(
      handle->scores_bf16,
      args->attention_mask_f32,
      handle->probs_bf16);
  HIP_TRY(hipGetLastError());

  for (int head = 0; head < kHeads; ++head) {
    uint16_t* prob_head = handle->probs_bf16 + static_cast<size_t>(head) * kRows * kRows;
    uint16_t* out_head = handle->head_out_bf16 + static_cast<size_t>(head) * kRows * kHeadDim;
    if (bf16_rowmajor_linear(handle->blas, prob_head, handle->v_t_bf16, out_head, kRows, kRows, kHeadDim) != 0) {
      return 1;
    }
  }

  merge_heads_kernel<<<merge_blocks, threads, 0, stream>>>(
      handle->head_out_bf16,
      attention_value);
  HIP_TRY(hipGetLastError());
  if (bf16_rowmajor_linear(
          handle->blas,
          attention_value,
          handle->layer1_o_proj_weight_bf16,
          reinterpret_cast<uint16_t*>(args->hidden_out_bf16),
          kRows,
          kHidden,
          kHidden) != 0) {
    return 1;
  }
  residual_add_kernel<<<merge_blocks, threads, 0, stream>>>(
      layer1_residual_input,
      reinterpret_cast<const uint16_t*>(args->hidden_out_bf16),
      reinterpret_cast<uint16_t*>(args->hidden_out_bf16),
      kHiddenElements);
  HIP_TRY(hipGetLastError());

  layer0_rmsnorm_kernel<<<kRows, threads, threads * sizeof(float), stream>>>(
      reinterpret_cast<const uint16_t*>(args->hidden_out_bf16),
      handle->layer1_post_attn_norm_weight_bf16,
      post_norm_out);
  HIP_TRY(hipGetLastError());

  if (bf16_rowmajor_linear(
          handle->blas,
          post_norm_out,
          handle->layer1_gate_weight_bf16,
          handle->gate_scratch_bf16,
          kRows,
          kHidden,
          kIntermediate) != 0) {
    return 1;
  }
  if (bf16_rowmajor_linear(
          handle->blas,
          post_norm_out,
          handle->layer1_up_weight_bf16,
          handle->up_scratch_bf16,
          kRows,
          kHidden,
          kIntermediate) != 0) {
    return 1;
  }
  gelu_tanh_mul_kernel<<<intermediate_blocks, threads, 0, stream>>>(
      handle->gate_scratch_bf16,
      handle->up_scratch_bf16,
      handle->hidden_scratch_bf16,
      kIntermediateElements);
  HIP_TRY(hipGetLastError());

  if (bf16_rowmajor_linear(
          handle->blas,
          handle->hidden_scratch_bf16,
          handle->layer1_down_weight_bf16,
          mlp_out,
          kRows,
          kIntermediate,
          kHidden) != 0) {
    return 1;
  }
  residual_add_kernel<<<merge_blocks, threads, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(args->hidden_out_bf16),
      mlp_out,
      reinterpret_cast<uint16_t*>(args->hidden_out_bf16),
      kHiddenElements);
  HIP_TRY(hipGetLastError());
  HIP_TRY(hipMemcpyAsync(layer2_residual_input, args->hidden_out_bf16, kHiddenBytes, hipMemcpyDeviceToDevice, stream));

  layer0_rmsnorm_kernel<<<kRows, threads, threads * sizeof(float), stream>>>(
      reinterpret_cast<const uint16_t*>(args->hidden_out_bf16),
      handle->layer2_rmsnorm_weight_bf16,
      reinterpret_cast<uint16_t*>(args->hidden_out_bf16));
  HIP_TRY(hipGetLastError());

  if (bf16_rowmajor_linear(
          handle->blas,
          reinterpret_cast<const uint16_t*>(args->hidden_out_bf16),
          handle->layer2_q_weight_bf16,
          layer2_q_out,
          kRows,
          kHidden,
          kHidden) != 0) {
    return 1;
  }
  if (bf16_rowmajor_linear(
          handle->blas,
          reinterpret_cast<const uint16_t*>(args->hidden_out_bf16),
          handle->layer2_k_weight_bf16,
          layer2_k_out,
          kRows,
          kHidden,
          kKvOut) != 0) {
    return 1;
  }
  if (bf16_rowmajor_linear(
          handle->blas,
          reinterpret_cast<const uint16_t*>(args->hidden_out_bf16),
          handle->layer2_v_weight_bf16,
          layer2_v_out,
          kRows,
          kHidden,
          kKvOut) != 0) {
    return 1;
  }

  rope_q_kernel<<<q_blocks, threads, 0, stream>>>(
      layer2_q_out,
      args->position_embeddings0_f32,
      args->position_embeddings1_f32,
      handle->q_rope_bf16);
  HIP_TRY(hipGetLastError());
  rope_k_transpose_v_kernel<<<kv_blocks, threads, 0, stream>>>(
      layer2_k_out,
      layer2_v_out,
      args->position_embeddings0_f32,
      args->position_embeddings1_f32,
      handle->k_rope_bf16,
      handle->v_t_bf16);
  HIP_TRY(hipGetLastError());

  for (int head = 0; head < kHeads; ++head) {
    uint16_t* q_head = handle->q_rope_bf16 + static_cast<size_t>(head) * kRows * kHeadDim;
    uint16_t* score_head = handle->scores_bf16 + static_cast<size_t>(head) * kRows * kRows;
    if (bf16_rowmajor_linear(handle->blas, q_head, handle->k_rope_bf16, score_head, kRows, kHeadDim, kRows) != 0) {
      return 1;
    }
  }

  scale_mask_softmax_kernel<<<kRows * kHeads, softmax_threads, softmax_shared, stream>>>(
      handle->scores_bf16,
      args->attention_mask_f32,
      handle->probs_bf16);
  HIP_TRY(hipGetLastError());

  for (int head = 0; head < kHeads; ++head) {
    uint16_t* prob_head = handle->probs_bf16 + static_cast<size_t>(head) * kRows * kRows;
    uint16_t* out_head = handle->head_out_bf16 + static_cast<size_t>(head) * kRows * kHeadDim;
    if (bf16_rowmajor_linear(handle->blas, prob_head, handle->v_t_bf16, out_head, kRows, kRows, kHeadDim) != 0) {
      return 1;
    }
  }

  merge_heads_kernel<<<merge_blocks, threads, 0, stream>>>(
      handle->head_out_bf16,
      attention_value);
  HIP_TRY(hipGetLastError());
  if (bf16_rowmajor_linear(
          handle->blas,
          attention_value,
          handle->layer2_o_proj_weight_bf16,
          reinterpret_cast<uint16_t*>(args->hidden_out_bf16),
          kRows,
          kHidden,
          kHidden) != 0) {
    return 1;
  }
  residual_add_kernel<<<merge_blocks, threads, 0, stream>>>(
      layer2_residual_input,
      reinterpret_cast<const uint16_t*>(args->hidden_out_bf16),
      reinterpret_cast<uint16_t*>(args->hidden_out_bf16),
      kHiddenElements);
  HIP_TRY(hipGetLastError());

  layer0_rmsnorm_kernel<<<kRows, threads, threads * sizeof(float), stream>>>(
      reinterpret_cast<const uint16_t*>(args->hidden_out_bf16),
      handle->layer2_post_attn_norm_weight_bf16,
      post_norm_out);
  HIP_TRY(hipGetLastError());

  if (bf16_rowmajor_linear(
          handle->blas,
          post_norm_out,
          handle->layer2_gate_weight_bf16,
          handle->gate_scratch_bf16,
          kRows,
          kHidden,
          kIntermediate) != 0) {
    return 1;
  }
  if (bf16_rowmajor_linear(
          handle->blas,
          post_norm_out,
          handle->layer2_up_weight_bf16,
          handle->up_scratch_bf16,
          kRows,
          kHidden,
          kIntermediate) != 0) {
    return 1;
  }
  gelu_tanh_mul_kernel<<<intermediate_blocks, threads, 0, stream>>>(
      handle->gate_scratch_bf16,
      handle->up_scratch_bf16,
      handle->hidden_scratch_bf16,
      kIntermediateElements);
  HIP_TRY(hipGetLastError());
  if (bf16_rowmajor_linear(
          handle->blas,
          handle->hidden_scratch_bf16,
          handle->layer2_down_weight_bf16,
          mlp_out,
          kRows,
          kIntermediate,
          kHidden) != 0) {
    return 1;
  }
  residual_add_kernel<<<merge_blocks, threads, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(args->hidden_out_bf16),
      mlp_out,
      reinterpret_cast<uint16_t*>(args->hidden_out_bf16),
      kHiddenElements);
  HIP_TRY(hipGetLastError());
  HIP_TRY(hipMemcpyAsync(layer3_residual_input, args->hidden_out_bf16, kHiddenBytes, hipMemcpyDeviceToDevice, stream));

  layer0_rmsnorm_kernel<<<kRows, threads, threads * sizeof(float), stream>>>(
      reinterpret_cast<const uint16_t*>(args->hidden_out_bf16),
      handle->layer3_rmsnorm_weight_bf16,
      post_norm_out);
  HIP_TRY(hipGetLastError());
  HIP_TRY(hipMemcpyAsync(args->hidden_out_bf16, post_norm_out, kHiddenBytes, hipMemcpyDeviceToDevice, stream));

  if (bf16_rowmajor_linear(
          handle->blas,
          reinterpret_cast<const uint16_t*>(args->hidden_out_bf16),
          handle->layer3_q_weight_bf16,
          layer3_q_out,
          kRows,
          kHidden,
          kHidden) != 0) {
    return 1;
  }
  if (bf16_rowmajor_linear(
          handle->blas,
          reinterpret_cast<const uint16_t*>(args->hidden_out_bf16),
          handle->layer3_k_weight_bf16,
          layer3_k_out,
          kRows,
          kHidden,
          kKvOut) != 0) {
    return 1;
  }
  if (bf16_rowmajor_linear(
          handle->blas,
          reinterpret_cast<const uint16_t*>(args->hidden_out_bf16),
          handle->layer3_v_weight_bf16,
          layer3_v_out,
          kRows,
          kHidden,
          kKvOut) != 0) {
    return 1;
  }

  rope_q_kernel<<<q_blocks, threads, 0, stream>>>(
      layer3_q_out,
      args->position_embeddings0_f32,
      args->position_embeddings1_f32,
      handle->q_rope_bf16);
  HIP_TRY(hipGetLastError());
  rope_k_transpose_v_kernel<<<kv_blocks, threads, 0, stream>>>(
      layer3_k_out,
      layer3_v_out,
      args->position_embeddings0_f32,
      args->position_embeddings1_f32,
      handle->k_rope_bf16,
      handle->v_t_bf16);
  HIP_TRY(hipGetLastError());

  for (int head = 0; head < kHeads; ++head) {
    uint16_t* q_head = handle->q_rope_bf16 + static_cast<size_t>(head) * kRows * kHeadDim;
    uint16_t* score_head = handle->scores_bf16 + static_cast<size_t>(head) * kRows * kRows;
    if (bf16_rowmajor_linear(handle->blas, q_head, handle->k_rope_bf16, score_head, kRows, kHeadDim, kRows) != 0) {
      return 1;
    }
  }

  scale_mask_softmax_kernel<<<kRows * kHeads, softmax_threads, softmax_shared, stream>>>(
      handle->scores_bf16,
      args->attention_mask_f32,
      handle->probs_bf16);
  HIP_TRY(hipGetLastError());

  for (int head = 0; head < kHeads; ++head) {
    uint16_t* prob_head = handle->probs_bf16 + static_cast<size_t>(head) * kRows * kRows;
    uint16_t* out_head = handle->head_out_bf16 + static_cast<size_t>(head) * kRows * kHeadDim;
    if (bf16_rowmajor_linear(handle->blas, prob_head, handle->v_t_bf16, out_head, kRows, kRows, kHeadDim) != 0) {
      return 1;
    }
  }

  merge_heads_kernel<<<merge_blocks, threads, 0, stream>>>(
      handle->head_out_bf16,
      attention_value);
  HIP_TRY(hipGetLastError());
  if (bf16_rowmajor_linear(
          handle->blas,
          attention_value,
          handle->layer3_o_proj_weight_bf16,
          reinterpret_cast<uint16_t*>(args->hidden_out_bf16),
          kRows,
          kHidden,
          kHidden) != 0) {
    return 1;
  }
  residual_add_kernel<<<merge_blocks, threads, 0, stream>>>(
      layer3_residual_input,
      reinterpret_cast<const uint16_t*>(args->hidden_out_bf16),
      reinterpret_cast<uint16_t*>(args->hidden_out_bf16),
      kHiddenElements);
  HIP_TRY(hipGetLastError());

  layer0_rmsnorm_kernel<<<kRows, threads, threads * sizeof(float), stream>>>(
      reinterpret_cast<const uint16_t*>(args->hidden_out_bf16),
      handle->layer3_post_attn_norm_weight_bf16,
      post_norm_out);
  HIP_TRY(hipGetLastError());

  if (bf16_rowmajor_linear(
          handle->blas,
          post_norm_out,
          handle->layer3_gate_weight_bf16,
          handle->gate_scratch_bf16,
          kRows,
          kHidden,
          kIntermediate) != 0) {
    return 1;
  }
  if (bf16_rowmajor_linear(
          handle->blas,
          post_norm_out,
          handle->layer3_up_weight_bf16,
          handle->up_scratch_bf16,
          kRows,
          kHidden,
          kIntermediate) != 0) {
    return 1;
  }
  gelu_tanh_mul_kernel<<<intermediate_blocks, threads, 0, stream>>>(
      handle->gate_scratch_bf16,
      handle->up_scratch_bf16,
      handle->hidden_scratch_bf16,
      kIntermediateElements);
  HIP_TRY(hipGetLastError());
  if (bf16_rowmajor_linear(
          handle->blas,
          handle->hidden_scratch_bf16,
          handle->layer3_down_weight_bf16,
          mlp_out,
          kRows,
          kIntermediate,
          kHidden) != 0) {
    return 1;
  }
  residual_add_kernel<<<merge_blocks, threads, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(args->hidden_out_bf16),
      mlp_out,
      reinterpret_cast<uint16_t*>(args->hidden_out_bf16),
      kHiddenElements);
  HIP_TRY(hipGetLastError());

  handle->run_count += 1;
  return 0;
}

extern "C" int so101_pi05_g346_full_slab_no_profile_runner_get_run_count(
    so101_pi05_g346_full_slab_no_profile_runner_handle* handle,
    unsigned long long* out_run_count) {
  g_last_error.clear();
  if (handle == nullptr || out_run_count == nullptr) {
    SET_ERROR_AND_RETURN(2, "handle or out_run_count is null");
  }
  *out_run_count = handle->run_count;
  return 0;
}

extern "C" int so101_pi05_g346_full_slab_no_profile_runner_get_workspace_bytes(
    so101_pi05_g346_full_slab_no_profile_runner_handle* handle,
    unsigned long long* out_workspace_bytes) {
  g_last_error.clear();
  if (handle == nullptr || out_workspace_bytes == nullptr) {
    SET_ERROR_AND_RETURN(2, "handle or out_workspace_bytes is null");
  }
  *out_workspace_bytes = static_cast<unsigned long long>(kResidentWorkspaceBytes);
  return 0;
}

extern "C" int so101_pi05_g346_full_slab_no_profile_runner_get_profile_debug_bytes(
    so101_pi05_g346_full_slab_no_profile_runner_handle* handle,
    unsigned long long* out_profile_debug_bytes) {
  g_last_error.clear();
  if (handle == nullptr || out_profile_debug_bytes == nullptr) {
    SET_ERROR_AND_RETURN(2, "handle or out_profile_debug_bytes is null");
  }
  *out_profile_debug_bytes = static_cast<unsigned long long>(kProfileDebugBytes);
  return 0;
}

extern "C" void so101_pi05_g346_full_slab_no_profile_runner_destroy(
    so101_pi05_g346_full_slab_no_profile_runner_handle* handle) {
  g_last_error.clear();
  if (handle == nullptr) return;
  if (handle->blas != nullptr) (void)hipblasDestroy(handle->blas);
  if (handle->layer0_rmsnorm_weight_bf16 != nullptr) (void)hipFree(handle->layer0_rmsnorm_weight_bf16);
  if (handle->q_weight_bf16 != nullptr) (void)hipFree(handle->q_weight_bf16);
  if (handle->k_weight_bf16 != nullptr) (void)hipFree(handle->k_weight_bf16);
  if (handle->v_weight_bf16 != nullptr) (void)hipFree(handle->v_weight_bf16);
  if (handle->o_proj_weight_bf16 != nullptr) (void)hipFree(handle->o_proj_weight_bf16);
  if (handle->post_attn_norm_weight_bf16 != nullptr) (void)hipFree(handle->post_attn_norm_weight_bf16);
  if (handle->gate_weight_bf16 != nullptr) (void)hipFree(handle->gate_weight_bf16);
  if (handle->up_weight_bf16 != nullptr) (void)hipFree(handle->up_weight_bf16);
  if (handle->down_weight_bf16 != nullptr) (void)hipFree(handle->down_weight_bf16);
  if (handle->layer1_rmsnorm_weight_bf16 != nullptr) (void)hipFree(handle->layer1_rmsnorm_weight_bf16);
  if (handle->layer1_q_weight_bf16 != nullptr) (void)hipFree(handle->layer1_q_weight_bf16);
  if (handle->layer1_k_weight_bf16 != nullptr) (void)hipFree(handle->layer1_k_weight_bf16);
  if (handle->layer1_v_weight_bf16 != nullptr) (void)hipFree(handle->layer1_v_weight_bf16);
  if (handle->layer1_o_proj_weight_bf16 != nullptr) (void)hipFree(handle->layer1_o_proj_weight_bf16);
  if (handle->layer1_post_attn_norm_weight_bf16 != nullptr) (void)hipFree(handle->layer1_post_attn_norm_weight_bf16);
  if (handle->layer1_gate_weight_bf16 != nullptr) (void)hipFree(handle->layer1_gate_weight_bf16);
  if (handle->layer1_up_weight_bf16 != nullptr) (void)hipFree(handle->layer1_up_weight_bf16);
  if (handle->layer1_down_weight_bf16 != nullptr) (void)hipFree(handle->layer1_down_weight_bf16);
  if (handle->layer2_rmsnorm_weight_bf16 != nullptr) (void)hipFree(handle->layer2_rmsnorm_weight_bf16);
  if (handle->layer2_q_weight_bf16 != nullptr) (void)hipFree(handle->layer2_q_weight_bf16);
  if (handle->layer2_k_weight_bf16 != nullptr) (void)hipFree(handle->layer2_k_weight_bf16);
  if (handle->layer2_v_weight_bf16 != nullptr) (void)hipFree(handle->layer2_v_weight_bf16);
  if (handle->layer2_o_proj_weight_bf16 != nullptr) (void)hipFree(handle->layer2_o_proj_weight_bf16);
  if (handle->layer2_post_attn_norm_weight_bf16 != nullptr) (void)hipFree(handle->layer2_post_attn_norm_weight_bf16);
  if (handle->layer2_gate_weight_bf16 != nullptr) (void)hipFree(handle->layer2_gate_weight_bf16);
  if (handle->layer2_up_weight_bf16 != nullptr) (void)hipFree(handle->layer2_up_weight_bf16);
  if (handle->layer2_down_weight_bf16 != nullptr) (void)hipFree(handle->layer2_down_weight_bf16);
  if (handle->layer3_rmsnorm_weight_bf16 != nullptr) (void)hipFree(handle->layer3_rmsnorm_weight_bf16);
  if (handle->layer3_q_weight_bf16 != nullptr) (void)hipFree(handle->layer3_q_weight_bf16);
  if (handle->layer3_k_weight_bf16 != nullptr) (void)hipFree(handle->layer3_k_weight_bf16);
  if (handle->layer3_v_weight_bf16 != nullptr) (void)hipFree(handle->layer3_v_weight_bf16);
  if (handle->layer3_o_proj_weight_bf16 != nullptr) (void)hipFree(handle->layer3_o_proj_weight_bf16);
  if (handle->layer3_post_attn_norm_weight_bf16 != nullptr) (void)hipFree(handle->layer3_post_attn_norm_weight_bf16);
  if (handle->layer3_gate_weight_bf16 != nullptr) (void)hipFree(handle->layer3_gate_weight_bf16);
  if (handle->layer3_up_weight_bf16 != nullptr) (void)hipFree(handle->layer3_up_weight_bf16);
  if (handle->layer3_down_weight_bf16 != nullptr) (void)hipFree(handle->layer3_down_weight_bf16);
  if (handle->hidden_workspace_a != nullptr) (void)hipFree(handle->hidden_workspace_a);
  if (handle->hidden_workspace_b != nullptr) (void)hipFree(handle->hidden_workspace_b);
  if (handle->gate_scratch_bf16 != nullptr) (void)hipFree(handle->gate_scratch_bf16);
  if (handle->up_scratch_bf16 != nullptr) (void)hipFree(handle->up_scratch_bf16);
  if (handle->hidden_scratch_bf16 != nullptr) (void)hipFree(handle->hidden_scratch_bf16);
  if (handle->q_rope_bf16 != nullptr) (void)hipFree(handle->q_rope_bf16);
  if (handle->k_rope_bf16 != nullptr) (void)hipFree(handle->k_rope_bf16);
  if (handle->v_t_bf16 != nullptr) (void)hipFree(handle->v_t_bf16);
  if (handle->scores_bf16 != nullptr) (void)hipFree(handle->scores_bf16);
  if (handle->probs_bf16 != nullptr) (void)hipFree(handle->probs_bf16);
  if (handle->head_out_bf16 != nullptr) (void)hipFree(handle->head_out_bf16);
  delete handle;
}
