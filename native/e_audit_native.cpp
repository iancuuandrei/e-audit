// Zero-dependency C++20 + OpenMP native kernels for Server-Native E-AUDIT.
// Compiled into e_audit_native.dll (Windows) or libe_audit_native.so (Linux/Colab).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#if defined(_WIN32)
#define EAUDIT_API extern "C" __declspec(dllexport)
#else
#define EAUDIT_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

inline double clamp_val(double x, double lo, double hi) {
  return std::max(lo, std::min(hi, x));
}

}  // namespace

// Parallel Page CUSUM over B independent sequences of length T.
EAUDIT_API void e_audit_cusum_batch(
    const double* llr,
    int64_t batch_size,
    int64_t seq_len,
    double drift,
    double* out_max_cusum,
    double* out_traj) {
#pragma omp parallel for schedule(static) if (batch_size >= 16)
  for (int64_t b = 0; b < batch_size; ++b) {
    const double* row = llr + b * seq_len;
    double* traj = out_traj ? (out_traj + b * seq_len) : nullptr;
    double c = 0.0;
    double max_c = 0.0;
    for (int64_t t = 0; t < seq_len; ++t) {
      c = std::max(0.0, c + row[t] - drift);
      if (c > max_c) max_c = c;
      if (traj) traj[t] = c;
    }
    out_max_cusum[b] = max_c;
  }
}

// Parallel anytime-valid Ville e-process running max log-wealth over shape (B, T).
EAUDIT_API void e_audit_eprocess_batch(
    const double* llr,
    int64_t batch_size,
    int64_t seq_len,
    double eta,
    double gamma,
    double psi,
    double* out_max_log_wealth) {
#pragma omp parallel for schedule(static) if (batch_size >= 16)
  for (int64_t b = 0; b < batch_size; ++b) {
    const double* row = llr + b * seq_len;
    double log_w = 0.0;
    double max_log_w = 0.0;
    for (int64_t t = 0; t < seq_len; ++t) {
      const double exponent = clamp_val(gamma * row[t] - psi, -20.0, 20.0);
      const double e_val = std::max(1e-12, 1.0 + eta * (std::exp(exponent) - 1.0));
      log_w += std::log(e_val);
      if (log_w > max_log_w) max_log_w = log_w;
    }
    out_max_log_wealth[b] = max_log_w;
  }
}

// Sparse log-domain CSR matrix-vector propagation for NavMesh Twisted Reflected Schrodinger Bridge:
//   out[i] = logsumexp_{j in N(i)} (log_state[j] + log_weight[edge(i, j)])
// Guarantees exact Neumann reflecting boundaries (zero mass leaks outside CSR NavMesh edges).
EAUDIT_API void e_audit_csr_log_step(
    const int32_t* indptr,
    const int32_t* indices,
    const double* log_weights,
    const double* log_state,
    int64_t num_nodes,
    double* out_log_state) {
  const double neg_inf = -1e30;
#pragma omp parallel for schedule(static) if (num_nodes >= 256)
  for (int64_t i = 0; i < num_nodes; ++i) {
    const int32_t start = indptr[i];
    const int32_t end = indptr[i + 1];
    if (start >= end) {
      out_log_state[i] = neg_inf;
      continue;
    }
    double max_v = neg_inf;
    for (int32_t k = start; k < end; ++k) {
      const double v = log_state[indices[k]] + log_weights[k];
      if (v > max_v) max_v = v;
    }
    if (max_v <= neg_inf * 0.5) {
      out_log_state[i] = neg_inf;
      continue;
    }
    double sum_exp = 0.0;
    for (int32_t k = start; k < end; ++k) {
      const double v = log_state[indices[k]] + log_weights[k];
      sum_exp += std::exp(v - max_v);
    }
    out_log_state[i] = max_v + std::log(sum_exp);
  }
}

// Vectorized mu-law companding + integer bin quantization in [0, num_bins - 1].
EAUDIT_API void e_audit_mu_law_quantize(
    const float* values,
    int64_t count,
    float max_abs,
    float mu,
    int32_t num_bins,
    int32_t* out_bins) {
  const float inv_log = 1.0f / std::log1p(mu);
  const float safe_max = std::max(max_abs, 1e-6f);
  const float scale = static_cast<float>(num_bins - 1) * 0.5f;
#pragma omp parallel for schedule(static) if (count >= 4096)
  for (int64_t i = 0; i < count; ++i) {
    const float norm = std::max(-1.0f, std::min(1.0f, values[i] / safe_max));
    const float companded =
        (norm >= 0.0f ? 1.0f : -1.0f) * std::log1p(mu * std::fabs(norm)) * inv_log;
    const int32_t idx = static_cast<int32_t>(std::lrint((companded + 1.0f) * scale));
    out_bins[i] = std::max<int32_t>(0, std::min<int32_t>(num_bins - 1, idx));
  }
}
