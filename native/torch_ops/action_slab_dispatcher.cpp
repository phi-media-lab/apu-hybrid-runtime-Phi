#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <dlfcn.h>
#include <mutex>
#include <sstream>
#include <string>
#include <torch/library.h>

namespace {

constexpr const char* kRunnerLibPath = "/home/amd/roofline/build/g346_four_layer_slab_runtime_callable_full_slab_no_profile_backend/libso101_pi05_g346_four_layer_slab_runtime_callable_full_slab_no_profile_backend.so";
constexpr const char* kWeightManifestPath = "/home/amd/roofline/reports/pi05_g267_so101_action_prefix_lm_four_layer_slab_native_weight_export_and_skeleton_probe_20260708/four_layer_slab_native_weight_export_manifest.json";

struct G346RunArgs {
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

using create_fn_t = int (*)(const char*, void**);
using run_fn_t = int (*)(void*, const G346RunArgs*);
using get_ull_fn_t = int (*)(void*, unsigned long long*);
using destroy_fn_t = void (*)(void*);
using last_error_fn_t = const char* (*)();

struct RunnerState {
  void* library = nullptr;
  void* handle = nullptr;
  create_fn_t create = nullptr;
  run_fn_t run = nullptr;
  get_ull_fn_t get_run_count = nullptr;
  get_ull_fn_t get_workspace_bytes = nullptr;
  destroy_fn_t destroy = nullptr;
  last_error_fn_t last_error = nullptr;
  unsigned long long workspace_bytes = 0;

  ~RunnerState() {
    if (destroy != nullptr && handle != nullptr) {
      destroy(handle);
      handle = nullptr;
    }
    if (library != nullptr) {
      dlclose(library);
      library = nullptr;
    }
  }
};

template <typename Fn>
Fn load_symbol(void* library, const char* name) {
  void* sym = dlsym(library, name);
  TORCH_CHECK(sym != nullptr, "missing G346 symbol ", name, ": ", dlerror());
  return reinterpret_cast<Fn>(sym);
}

RunnerState& runner_state() {
  static RunnerState state;
  static std::once_flag init_once;
  std::call_once(init_once, []() {
    state.library = dlopen(kRunnerLibPath, RTLD_NOW | RTLD_LOCAL);
    TORCH_CHECK(state.library != nullptr, "dlopen failed for ", kRunnerLibPath, ": ", dlerror());
    state.create = load_symbol<create_fn_t>(state.library, "so101_pi05_g346_full_slab_no_profile_runner_create");
    state.run = load_symbol<run_fn_t>(state.library, "so101_pi05_g346_full_slab_no_profile_runner_run");
    state.get_run_count = load_symbol<get_ull_fn_t>(state.library, "so101_pi05_g346_full_slab_no_profile_runner_get_run_count");
    state.get_workspace_bytes = load_symbol<get_ull_fn_t>(state.library, "so101_pi05_g346_full_slab_no_profile_runner_get_workspace_bytes");
    state.destroy = load_symbol<destroy_fn_t>(state.library, "so101_pi05_g346_full_slab_no_profile_runner_destroy");
    state.last_error = load_symbol<last_error_fn_t>(state.library, "so101_pi05_g346_full_slab_no_profile_runner_last_error");
    int create_rc = state.create(kWeightManifestPath, &state.handle);
    TORCH_CHECK(create_rc == 0 && state.handle != nullptr, "G346 runner create failed rc=", create_rc, ": ", state.last_error());
    unsigned long long workspace = 0;
    int workspace_rc = state.get_workspace_bytes(state.handle, &workspace);
    TORCH_CHECK(workspace_rc == 0, "G346 workspace query failed rc=", workspace_rc, ": ", state.last_error());
    state.workspace_bytes = workspace;
  });
  return state;
}

void check_contract(
    const at::Tensor& hidden,
    const at::Tensor& attention_mask,
    const at::Tensor& position_ids,
    const at::Tensor& cache_position,
    const at::Tensor& position_embeddings0,
    const at::Tensor& position_embeddings1) {
  TORCH_CHECK(hidden.is_cuda(), "hidden must be a CUDA/HIP tensor");
  TORCH_CHECK(attention_mask.is_cuda(), "attention_mask must be a CUDA/HIP tensor");
  TORCH_CHECK(position_ids.is_cuda(), "position_ids must be a CUDA/HIP tensor");
  TORCH_CHECK(cache_position.is_cuda(), "cache_position must be a CUDA/HIP tensor");
  TORCH_CHECK(position_embeddings0.is_cuda(), "position_embeddings0 must be a CUDA/HIP tensor");
  TORCH_CHECK(position_embeddings1.is_cuda(), "position_embeddings1 must be a CUDA/HIP tensor");
  TORCH_CHECK(hidden.scalar_type() == at::kBFloat16, "hidden must be BF16");
  TORCH_CHECK(attention_mask.scalar_type() == at::kFloat, "attention_mask must be FP32");
  TORCH_CHECK(position_ids.scalar_type() == at::kLong, "position_ids must be int64");
  TORCH_CHECK(cache_position.scalar_type() == at::kLong, "cache_position must be int64");
  TORCH_CHECK(position_embeddings0.scalar_type() == at::kFloat, "position_embeddings0 must be FP32");
  TORCH_CHECK(position_embeddings1.scalar_type() == at::kFloat, "position_embeddings1 must be FP32");
  TORCH_CHECK(hidden.is_contiguous(), "hidden must be contiguous");
  TORCH_CHECK(attention_mask.is_contiguous(), "attention_mask must be contiguous");
  TORCH_CHECK(position_ids.is_contiguous(), "position_ids must be contiguous");
  TORCH_CHECK(cache_position.is_contiguous(), "cache_position must be contiguous");
  TORCH_CHECK(position_embeddings0.is_contiguous(), "position_embeddings0 must be contiguous");
  TORCH_CHECK(position_embeddings1.is_contiguous(), "position_embeddings1 must be contiguous");
  TORCH_CHECK(hidden.dim() == 3, "hidden must be [batch, rows, hidden]");
  TORCH_CHECK(attention_mask.dim() == 4, "attention_mask must be [batch, heads, rows, rows]");
  TORCH_CHECK(position_ids.dim() == 2, "position_ids must be [batch, rows]");
  TORCH_CHECK(cache_position.dim() == 1, "cache_position must be [rows]");
  TORCH_CHECK(position_embeddings0.dim() == 3, "position_embeddings0 must be [batch, rows, rope_dim]");
  TORCH_CHECK(position_embeddings1.dim() == 3, "position_embeddings1 must be [batch, rows, rope_dim]");
  TORCH_CHECK(hidden.sym_size(1) == position_ids.sym_size(1), "position_ids row mismatch");
  TORCH_CHECK(hidden.sym_size(1) == cache_position.sym_size(0), "cache_position row mismatch");
  TORCH_CHECK(hidden.sym_size(1) == position_embeddings0.sym_size(1), "position_embeddings0 row mismatch");
  TORCH_CHECK(hidden.sym_size(1) == position_embeddings1.sym_size(1), "position_embeddings1 row mismatch");
}

void* current_stream_ptr(const at::Tensor& hidden) {
  auto stream = c10::hip::getCurrentHIPStream(hidden.get_device());
  return reinterpret_cast<void*>(stream.stream());
}

at::Tensor four_layer_slab_cuda(
    const at::Tensor& hidden,
    const at::Tensor& attention_mask,
    const at::Tensor& position_ids,
    const at::Tensor& cache_position,
    const at::Tensor& position_embeddings0,
    const at::Tensor& position_embeddings1) {
  check_contract(hidden, attention_mask, position_ids, cache_position, position_embeddings0, position_embeddings1);
  RunnerState& state = runner_state();
  at::Tensor output = at::empty_like(hidden);
  G346RunArgs args;
  args.hidden_in_bf16 = hidden.data_ptr();
  args.hidden_out_bf16 = output.data_ptr();
  args.attention_mask_f32 = static_cast<const float*>(attention_mask.data_ptr());
  args.position_ids_i64 = static_cast<const long long*>(position_ids.data_ptr());
  args.cache_position_i64 = static_cast<const long long*>(cache_position.data_ptr());
  args.position_embeddings0_f32 = static_cast<const float*>(position_embeddings0.data_ptr());
  args.position_embeddings1_f32 = static_cast<const float*>(position_embeddings1.data_ptr());
  args.dynamic_cache_state = nullptr;
  args.profile_buffer = nullptr;
  args.hip_stream = current_stream_ptr(hidden);
  int run_rc = state.run(state.handle, &args);
  TORCH_CHECK(run_rc == 0, "G346 runner run failed rc=", run_rc, ": ", state.last_error());
  return output;
}

at::Tensor four_layer_slab_meta(
    const at::Tensor& hidden,
    const at::Tensor& attention_mask,
    const at::Tensor& position_ids,
    const at::Tensor& cache_position,
    const at::Tensor& position_embeddings0,
    const at::Tensor& position_embeddings1) {
  TORCH_CHECK(hidden.dim() == 3, "hidden must be [batch, rows, hidden]");
  return at::empty_strided(hidden.sizes(), hidden.strides(), hidden.options().device(at::kMeta));
}

}  // namespace

TORCH_LIBRARY(so101_pi05_g384, m) {
  m.def(
      "four_layer_slab("
      "Tensor hidden, "
      "Tensor attention_mask, "
      "Tensor position_ids, "
      "Tensor cache_position, "
      "Tensor position_embeddings0, "
      "Tensor position_embeddings1) -> Tensor");
}

TORCH_LIBRARY_IMPL(so101_pi05_g384, CUDA, m) {
  m.impl("four_layer_slab", four_layer_slab_cuda);
}

TORCH_LIBRARY_IMPL(so101_pi05_g384, Meta, m) {
  m.impl("four_layer_slab", four_layer_slab_meta);
}
