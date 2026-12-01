// Zero-dependency C++20 + OpenMP native engine for Server-Native E-AUDIT.
// Moves EVERY hot loop out of Python:
//   1. Page CUSUM & Ville E-Process + Sparse-Toggle Mixture + e-Shiryaev-Roberts
//   2. NavMesh CSR transition + transpose builder & O(1)-scratch nearest-node search
//   3. Full-round Team-Union Feynman-Kac potential (FOV + ray-sphere smoke + acoustic masking)
//   4. Full-round Twisted Reflected Schrodinger Bridge (Forward-Backward + M-sample OpenMP sampler)
//   5. Fused Occluded Crosshair Alignment scorer across K = 1 + M candidate trajectories
//   6. Vectorized mu-law companding quantizer
//   7. Rabiner linear-domain SB, exact 5! PMBM, PVS+HE+SteamAudio potential, APSP, 5V CTMC, 4-ch DMA

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define EAUDIT_API extern "C" __declspec(dllexport)
#else
#define EAUDIT_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr double kNegInf = -1e30;
constexpr double kMaxFinite = 1e300;
constexpr double kPi = 3.14159265358979323846;

inline double safe_finite(double x, double fallback = 0.0) {
  return std::isfinite(x) ? x : fallback;
}

inline double safe_nonneg(double x) {
  return (std::isfinite(x) && x > 0.0) ? x : 0.0;
}

inline double clamp_val(double x, double lo, double hi) {
  if (std::isnan(x)) return lo;
  return std::max(lo, std::min(hi, x));
}

inline double clamp_finite_signed(double x, double limit = kMaxFinite) {
  if (std::isnan(x)) return 0.0;
  if (x > limit) return limit;
  if (x < -limit) return -limit;
  return x;
}

inline bool safe_csr_range(
    const int32_t* indptr, int64_t row, int32_t max_e, int32_t& out_s, int32_t& out_e) {
  if (!indptr || max_e <= 0 || row < 0) {
    out_s = 0;
    out_e = 0;
    return false;
  }
  const int32_t s = indptr[row];
  const int32_t e = indptr[row + 1];
  if (s < 0 || e <= s || s >= max_e || e > max_e) {
    out_s = 0;
    out_e = 0;
    return false;
  }
  out_s = s;
  out_e = e;
  return true;
}

// Fast, deterministic SplitMix64 PRNG for thread-safe OpenMP trajectory sampling.
inline uint64_t splitmix64(uint64_t& state) {
  uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

inline double rand_uniform01(uint64_t& state) {
  return static_cast<double>(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

inline void build_safe_cdf(const double* probs, int64_t n, double* out_cdf) {
  if (n <= 0 || !out_cdf) return;
  double acc = 0.0;
  if (probs) {
    for (int64_t v = 0; v < n; ++v) {
      const double p = safe_nonneg(probs[v]);
      acc += p;
      out_cdf[v] = acc;
    }
  }
  if (acc > 0.0 && std::isfinite(acc)) {
    const double inv = 1.0 / acc;
    for (int64_t v = 0; v < n; ++v) {
      out_cdf[v] *= inv;
    }
  } else {
    const double inv_n = 1.0 / static_cast<double>(n);
    for (int64_t v = 0; v < n; ++v) {
      out_cdf[v] = static_cast<double>(v + 1) * inv_n;
    }
  }
  out_cdf[n - 1] = 1.0;
}

inline int32_t sample_from_cdf(const double* cdf, int64_t n, double u) {
  if (n <= 1 || !cdf) return 0;
  const double cu = clamp_val(u, 0.0, 1.0);
  const auto it = std::upper_bound(cdf, cdf + n, cu);
  const int64_t idx = static_cast<int64_t>(it - cdf);
  return static_cast<int32_t>(std::max<int64_t>(0, std::min<int64_t>(n - 1, idx)));
}

inline double logsumexp_vec(const double* x, int64_t n) {
  if (!x || n <= 0) return kNegInf;
  double m = kNegInf;
  for (int64_t i = 0; i < n; ++i) {
    const double xi = x[i];
    if (std::isfinite(xi) && xi > m) m = xi;
  }
  if (m <= kNegInf * 0.5 || !std::isfinite(m)) return kNegInf;
  double s = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    const double xi = x[i];
    if (std::isfinite(xi) && xi > kNegInf * 0.5) {
      s += std::exp(xi - m);
    }
  }
  if (!(s > 0.0) || !std::isfinite(s)) return kNegInf;
  return m + std::log(s);
}

inline void csr_log_step_impl(
    const int32_t* indptr,
    const int32_t* indices,
    const double* log_weights,
    const double* log_state,
    int64_t num_nodes,
    double* out_log_state) {
  if (num_nodes <= 0 || !out_log_state) return;
  if (!indptr || !log_state) {
    std::fill(out_log_state, out_log_state + num_nodes, kNegInf);
    return;
  }
  const int32_t max_e = indptr[num_nodes];
  if (max_e <= 0 || !indices || !log_weights) {
    std::fill(out_log_state, out_log_state + num_nodes, kNegInf);
    return;
  }
#pragma omp parallel for schedule(static) if (num_nodes >= 256)
  for (int64_t i = 0; i < num_nodes; ++i) {
    int32_t start = 0;
    int32_t end = 0;
    if (!safe_csr_range(indptr, i, max_e, start, end)) {
      out_log_state[i] = kNegInf;
      continue;
    }
    double max_v = kNegInf;
    for (int32_t k = start; k < end; ++k) {
      const int32_t j = indices[k];
      if (j < 0 || j >= num_nodes) continue;
      const double ls = log_state[j];
      const double lw = log_weights[k];
      if (!std::isfinite(ls) || !std::isfinite(lw)) continue;
      const double v = ls + lw;
      if (std::isfinite(v) && v > max_v) max_v = v;
    }
    if (max_v <= kNegInf * 0.5 || !std::isfinite(max_v)) {
      out_log_state[i] = kNegInf;
      continue;
    }
    double sum_exp = 0.0;
    for (int32_t k = start; k < end; ++k) {
      const int32_t j = indices[k];
      if (j < 0 || j >= num_nodes) continue;
      const double ls = log_state[j];
      const double lw = log_weights[k];
      if (!std::isfinite(ls) || !std::isfinite(lw)) continue;
      const double v = ls + lw;
      if (std::isfinite(v) && v > kNegInf * 0.5) {
        sum_exp += std::exp(v - max_v);
      }
    }
    if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) {
      out_log_state[i] = kNegInf;
    } else {
      out_log_state[i] = max_v + std::log(sum_exp);
    }
  }
}

}  // namespace

// 1. Parallel Page CUSUM over B sequences of length T.
EAUDIT_API void e_audit_cusum_batch(
    const double* llr,
    int64_t batch_size,
    int64_t seq_len,
    double drift,
    double* out_max_cusum,
    double* out_traj) {
  if (batch_size <= 0 || !out_max_cusum) return;
  if (seq_len <= 0 || !llr) {
    std::fill(out_max_cusum, out_max_cusum + batch_size, 0.0);
    if (out_traj && seq_len > 0) {
      std::fill(out_traj, out_traj + batch_size * seq_len, 0.0);
    }
    return;
  }
  const double safe_drift = clamp_finite_signed(drift, kMaxFinite);
#pragma omp parallel for schedule(static) if (batch_size >= 16)
  for (int64_t b = 0; b < batch_size; ++b) {
    const double* row = llr + b * seq_len;
    double* traj = out_traj ? (out_traj + b * seq_len) : nullptr;
    double c = 0.0;
    double max_c = 0.0;
    for (int64_t t = 0; t < seq_len; ++t) {
      const double x = clamp_finite_signed(row[t], kMaxFinite);
      const double diff = clamp_finite_signed(x - safe_drift, kMaxFinite);
      const double next_c = clamp_finite_signed(c + diff, kMaxFinite);
      c = (next_c > 0.0) ? next_c : 0.0;
      if (c > max_c) max_c = c;
      if (traj) traj[t] = c;
    }
    out_max_cusum[b] = max_c;
  }
}

// 2. Parallel Ville E-Process max log-wealth over shape (B, T).
EAUDIT_API void e_audit_eprocess_batch(
    const double* llr,
    int64_t batch_size,
    int64_t seq_len,
    double eta,
    double gamma,
    double psi,
    double* out_max_log_wealth) {
  if (batch_size <= 0 || !out_max_log_wealth) return;
  if (seq_len <= 0 || !llr) {
    std::fill(out_max_log_wealth, out_max_log_wealth + batch_size, 0.0);
    return;
  }
  const double safe_eta = clamp_finite_signed(eta, 1e12);
  const double safe_gamma = clamp_finite_signed(gamma, 1e12);
  const double safe_psi = clamp_finite_signed(psi, 1e12);
#pragma omp parallel for schedule(static) if (batch_size >= 16)
  for (int64_t b = 0; b < batch_size; ++b) {
    const double* row = llr + b * seq_len;
    double log_w = 0.0;
    double max_log_w = 0.0;
    for (int64_t t = 0; t < seq_len; ++t) {
      const double x = row[t];
      double e_val = 1.0;
      if (!std::isnan(x)) {
        const double raw_exp = safe_gamma * x - safe_psi;
        const double exponent = std::isnan(raw_exp) ? 0.0 : clamp_val(raw_exp, -20.0, 20.0);
        const double raw_e = 1.0 + safe_eta * (std::exp(exponent) - 1.0);
        if (std::isfinite(raw_e)) {
          e_val = clamp_val(raw_e, 1e-12, kMaxFinite);
        } else {
          e_val = (raw_e > 0.0) ? kMaxFinite : 1e-12;
        }
      }
      log_w = clamp_finite_signed(log_w + std::log(e_val), kMaxFinite);
      if (log_w > max_log_w) max_log_w = log_w;
    }
    out_max_log_wealth[b] = max_log_w;
  }
}

// 3. Fused Sparse-Toggle Mixture E-Process + e-Shiryaev-Roberts over (B, R) round e-values.
EAUDIT_API void e_audit_mixture_and_esr(
    const double* round_e,
    int64_t batch_size,
    int64_t num_rounds,
    const double* toggle_rhos,
    const double* log_weights,
    int32_t num_components,
    double* out_max_mix_log_w,
    double* out_max_esr) {
  if (batch_size <= 0) return;
  if (num_rounds <= 0 || !round_e) {
    if (out_max_mix_log_w) std::fill(out_max_mix_log_w, out_max_mix_log_w + batch_size, 0.0);
    if (out_max_esr) std::fill(out_max_esr, out_max_esr + batch_size, 0.0);
    return;
  }
  const int32_t safe_k = (num_components > 0 && toggle_rhos && log_weights) ? num_components : 0;
  std::vector<double> safe_rhos(static_cast<size_t>(safe_k), 0.0);
  std::vector<double> safe_lw(static_cast<size_t>(safe_k), kNegInf);
  for (int32_t k = 0; k < safe_k; ++k) {
    safe_rhos[static_cast<size_t>(k)] =
        std::isfinite(toggle_rhos[k]) ? clamp_val(toggle_rhos[k], 0.0, 1.0) : 0.0;
    safe_lw[static_cast<size_t>(k)] =
        std::isfinite(log_weights[k]) ? clamp_val(log_weights[k], kNegInf, 1e6) : kNegInf;
  }

#pragma omp parallel for schedule(static) if (batch_size >= 16)
  for (int64_t b = 0; b < batch_size; ++b) {
    const double* row = round_e + b * num_rounds;
    std::vector<double> comp_log(safe_lw);
    double max_mix = 0.0;
    double sr_curr = 0.0;
    double max_sr = 0.0;

    for (int64_t r = 0; r < num_rounds; ++r) {
      const double raw_e = row[r];
      double er = 0.0;
      if (std::isnan(raw_e) || raw_e <= 0.0) {
        er = 0.0;
      } else if (!std::isfinite(raw_e) || raw_e > kMaxFinite) {
        er = kMaxFinite;
      } else {
        er = raw_e;
      }

      // Overflow-safe e-Shiryaev-Roberts update: sr_curr = (sr_curr + 1.0) * er
      if (er <= 0.0) {
        sr_curr = 0.0;
      } else {
        const double base = sr_curr + 1.0;
        if (base > kMaxFinite / er) {
          sr_curr = kMaxFinite;
        } else {
          sr_curr = base * er;
        }
      }
      if (sr_curr > max_sr) max_sr = sr_curr;

      if (safe_k > 0) {
        double m = kNegInf;
        for (int32_t k = 0; k < safe_k; ++k) {
          const size_t ks = static_cast<size_t>(k);
          const double rho = safe_rhos[ks];
          const double raw_step = (1.0 - rho) + rho * er;
          const double step_e =
              std::isfinite(raw_step) ? clamp_val(raw_step, 1e-12, kMaxFinite) : kMaxFinite;
          comp_log[ks] = clamp_finite_signed(comp_log[ks] + std::log(step_e), kMaxFinite);
          if (comp_log[ks] > m) m = comp_log[ks];
        }
        if (m > kNegInf * 0.5 && std::isfinite(m)) {
          double s = 0.0;
          for (int32_t k = 0; k < safe_k; ++k) {
            const double v = comp_log[static_cast<size_t>(k)];
            if (std::isfinite(v) && v > kNegInf * 0.5) {
              s += std::exp(v - m);
            }
          }
          if (s > 0.0 && std::isfinite(s)) {
            const double cur_mix = m + std::log(s);
            if (std::isfinite(cur_mix) && cur_mix > max_mix) max_mix = cur_mix;
          }
        }
      }
    }
    if (out_max_mix_log_w) out_max_mix_log_w[b] = max_mix;
    if (out_max_esr) out_max_esr[b] = max_sr;
  }
}

// 4. Single sparse CSR log-domain transition step.
EAUDIT_API void e_audit_csr_log_step(
    const int32_t* indptr,
    const int32_t* indices,
    const double* log_weights,
    const double* log_state,
    int64_t num_nodes,
    double* out_log_state) {
  csr_log_step_impl(indptr, indices, log_weights, log_state, num_nodes, out_log_state);
}

// 5. Build column-stochastic forward log-weights AND outgoing transpose CSR in C++20.
EAUDIT_API void e_audit_nav_build_transitions(
    const int32_t* indptr,
    const int32_t* indices,
    const float* edge_dists,
    int64_t num_nodes,
    int64_t num_edges,
    double stay_prob,
    double step_scale_units,
    double* out_fwd_log_w,
    int32_t* out_bwd_indptr,
    int32_t* out_bwd_indices,
    double* out_bwd_log_w) {
  if (num_nodes <= 0) {
    if (num_nodes == 0 && out_bwd_indptr) out_bwd_indptr[0] = 0;
    return;
  }
  if (num_edges < 0) return;
  if (!out_bwd_indptr) return;
  std::fill(out_bwd_indptr, out_bwd_indptr + num_nodes + 1, 0);
  if (num_edges == 0) return;
  if (out_fwd_log_w) std::fill(out_fwd_log_w, out_fwd_log_w + num_edges, kNegInf);
  if (out_bwd_indices) std::fill(out_bwd_indices, out_bwd_indices + num_edges, 0);
  if (out_bwd_log_w) std::fill(out_bwd_log_w, out_bwd_log_w + num_edges, kNegInf);
  if (!indptr || !indices || !edge_dists || !out_fwd_log_w || !out_bwd_indices || !out_bwd_log_w) {
    return;
  }

  const double safe_stay = std::isfinite(stay_prob) ? clamp_val(stay_prob, 0.0, 1.0) : 0.35;
  const double safe_scale =
      (std::isfinite(step_scale_units) && step_scale_units > 1e-12) ? step_scale_units : 1e-12;
  const int32_t max_e =
      static_cast<int32_t>(std::min<int64_t>(num_edges, std::numeric_limits<int32_t>::max()));

  std::vector<double> raw_w(static_cast<size_t>(num_edges), 0.0);
  std::vector<uint8_t> edge_valid(static_cast<size_t>(num_edges), 0);
  std::vector<double> out_sum(static_cast<size_t>(num_nodes), 0.0);
  std::vector<int32_t> counts(static_cast<size_t>(num_nodes), 0);
  int64_t counted_total = 0;

  for (int64_t i = 0; i < num_nodes; ++i) {
    int32_t s = 0;
    int32_t e = 0;
    if (!safe_csr_range(indptr, i, max_e, s, e)) continue;
    for (int32_t k = s; k < e; ++k) {
      const size_t ks = static_cast<size_t>(k);
      if (edge_valid[ks] || counted_total >= num_edges) continue;
      const int32_t j = indices[k];
      if (j < 0 || j >= num_nodes) continue;
      const double dk =
          std::isfinite(edge_dists[k]) ? std::max(0.0, static_cast<double>(edge_dists[k])) : 0.0;
      const double w =
          (j == i) ? safe_stay : (1.0 - safe_stay) * std::exp(-dk / safe_scale);
      const double safe_w = std::isfinite(w) ? std::max(w, 1e-12) : 1e-12;
      raw_w[ks] = safe_w;
      edge_valid[ks] = 1;
      out_sum[static_cast<size_t>(j)] += safe_w;
      counts[static_cast<size_t>(j)] += 1;
      ++counted_total;
    }
  }

  for (int64_t k = 0; k < num_edges; ++k) {
    const size_t ks = static_cast<size_t>(k);
    if (!edge_valid[ks]) {
      out_fwd_log_w[k] = kNegInf;
      continue;
    }
    const int32_t j = indices[k];
    const double denom = std::max(out_sum[static_cast<size_t>(j)], 1e-12);
    out_fwd_log_w[k] = std::log(raw_w[ks] / denom);
  }

  out_bwd_indptr[0] = 0;
  for (int64_t j = 0; j < num_nodes; ++j) {
    out_bwd_indptr[j + 1] = out_bwd_indptr[j] + counts[static_cast<size_t>(j)];
  }
  std::vector<int32_t> cursor(out_bwd_indptr, out_bwd_indptr + num_nodes);
  std::vector<uint8_t> edge_placed(static_cast<size_t>(num_edges), 0);
  for (int64_t i = 0; i < num_nodes; ++i) {
    int32_t s = 0;
    int32_t e = 0;
    if (!safe_csr_range(indptr, i, max_e, s, e)) continue;
    for (int32_t k = s; k < e; ++k) {
      const size_t ks = static_cast<size_t>(k);
      if (!edge_valid[ks] || edge_placed[ks]) continue;
      const int32_t j = indices[k];
      if (j < 0 || j >= num_nodes) continue;
      const int32_t pos = cursor[static_cast<size_t>(j)]++;
      if (pos >= 0 && pos < max_e) {
        out_bwd_indices[pos] = static_cast<int32_t>(i);
        out_bwd_log_w[pos] = out_fwd_log_w[k];
      }
      edge_placed[ks] = 1;
    }
  }
}

// 6. O(1)-scratch OpenMP nearest NavMesh node lookup for N query 3D points.
EAUDIT_API void e_audit_nearest_nodes(
    const float* queries_xyz,
    int64_t num_queries,
    const float* node_coords_xyz,
    int64_t num_nodes,
    int32_t* out_node_idx) {
  if (num_queries <= 0 || !out_node_idx) return;
  if (num_nodes <= 0 || !queries_xyz || !node_coords_xyz) {
    std::fill(out_node_idx, out_node_idx + num_queries, 0);
    return;
  }
#pragma omp parallel for schedule(static) if (num_queries >= 32)
  for (int64_t q = 0; q < num_queries; ++q) {
    const double qx = static_cast<double>(queries_xyz[3 * q + 0]);
    const double qy = static_cast<double>(queries_xyz[3 * q + 1]);
    const double qz = static_cast<double>(queries_xyz[3 * q + 2]);
    if (!std::isfinite(qx) || !std::isfinite(qy) || !std::isfinite(qz)) {
      out_node_idx[q] = 0;
      continue;
    }
    double best_d2 = std::numeric_limits<double>::infinity();
    int32_t best_idx = 0;
    for (int64_t v = 0; v < num_nodes; ++v) {
      const double nx = static_cast<double>(node_coords_xyz[3 * v + 0]);
      const double ny = static_cast<double>(node_coords_xyz[3 * v + 1]);
      const double nz = static_cast<double>(node_coords_xyz[3 * v + 2]);
      if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz)) continue;
      const double dx = qx - nx;
      const double dy = qy - ny;
      const double dz = qz - nz;
      const double d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < best_d2) {
        best_d2 = d2;
        best_idx = static_cast<int32_t>(v);
      }
    }
    out_node_idx[q] = best_idx;
  }
}

// 7. Full-round Team-Union Feynman-Kac Potential V(t, v) in ONE zero-allocation OpenMP pass.
// Computes FOV cone + ray-sphere smoke occlusion + acoustic attraction across all T steps & V nodes.
EAUDIT_API void e_audit_team_potentials_round(
    const float* node_coords,        // (V, 3)
    int64_t num_nodes,
    const float* team_pos,           // (T, K_team, 3)
    const float* team_yaws_deg,      // (T, K_team)
    const uint8_t* team_alive,       // (T, K_team)
    const float* team_flash,         // (T, K_team)
    int64_t num_steps,
    int32_t k_team,
    const float* smoke_xyz,          // (S_total, 3) packed across steps
    const int32_t* smoke_offsets,    // (T + 1,) CSR offsets into smoke_xyz
    const float* sound_xyz,          // (A_total, 3) packed across steps
    const float* sound_half_ranges,  // (A_total,) effective half-range per sound
    const int32_t* sound_offsets,    // (T + 1,) CSR offsets into sound_xyz
    double smoke_radius,
    double los_killing_potential,
    double acoustic_sigma,
    double half_fov_deg,
    double* out_potentials) {        // (T, V)
  if (num_steps <= 0 || num_nodes <= 0 || !out_potentials) return;
  if (!node_coords) {
    std::fill(out_potentials, out_potentials + num_steps * num_nodes, 0.0);
    return;
  }
  const int32_t safe_k_team =
      (k_team > 0 && team_pos && team_yaws_deg && team_alive && team_flash) ? k_team : 0;
  const double safe_fov = std::isfinite(half_fov_deg) ? clamp_val(half_fov_deg, 0.0, 180.0) : 53.13;
  const double cos_half_fov = std::cos(safe_fov * (kPi / 180.0));
  const double safe_r_smoke =
      (std::isfinite(smoke_radius) && smoke_radius >= 0.0) ? smoke_radius : 0.0;
  const double r_smoke_sq = safe_r_smoke * safe_r_smoke;
  const double safe_sig =
      (std::isfinite(acoustic_sigma) && acoustic_sigma > 1e-6) ? acoustic_sigma : 1e-6;
  const double inv_2sig2 = 0.5 / (safe_sig * safe_sig);
  const double safe_los_pot = safe_finite(los_killing_potential, 0.0);

  const int32_t max_sm = (smoke_offsets && smoke_xyz) ? smoke_offsets[num_steps] : 0;
  const int32_t max_sn =
      (sound_offsets && sound_xyz && sound_half_ranges) ? sound_offsets[num_steps] : 0;

#pragma omp parallel for schedule(static) if (num_steps * num_nodes >= 1024)
  for (int64_t t = 0; t < num_steps; ++t) {
    double* pot_t = out_potentials + t * num_nodes;
    int32_t sm_s = 0;
    int32_t sm_e = 0;
    safe_csr_range(smoke_offsets, t, max_sm, sm_s, sm_e);
    int32_t sn_s = 0;
    int32_t sn_e = 0;
    safe_csr_range(sound_offsets, t, max_sn, sn_s, sn_e);

    const size_t kt = static_cast<size_t>(safe_k_team);
    std::vector<double> fwd_x(kt, 0.0), fwd_y(kt, 0.0);
    std::vector<uint8_t> valid_tm(kt, 0);
    for (int32_t k = 0; k < safe_k_team; ++k) {
      const size_t ks = static_cast<size_t>(k);
      const int64_t idx = t * safe_k_team + k;
      const double yaw = static_cast<double>(team_yaws_deg[idx]);
      const int64_t base = idx * 3;
      const double px = static_cast<double>(team_pos[base + 0]);
      const double py = static_cast<double>(team_pos[base + 1]);
      const double pz = static_cast<double>(team_pos[base + 2]);
      if (std::isfinite(yaw) && std::isfinite(px) && std::isfinite(py) && std::isfinite(pz)) {
        const double yaw_rad = yaw * (kPi / 180.0);
        fwd_x[ks] = std::cos(yaw_rad);
        fwd_y[ks] = std::sin(yaw_rad);
        valid_tm[ks] = 1;
      }
    }

    // Precompute max audibility prob per sound at step t across alive teammates
    std::vector<double> p_heard(static_cast<size_t>(std::max<int32_t>(0, sn_e - sn_s)), 0.0);
    for (int32_t a = sn_s; a < sn_e; ++a) {
      const double sx = static_cast<double>(sound_xyz[3 * a + 0]);
      const double sy = static_cast<double>(sound_xyz[3 * a + 1]);
      const double sz = static_cast<double>(sound_xyz[3 * a + 2]);
      if (!std::isfinite(sx) || !std::isfinite(sy) || !std::isfinite(sz)) continue;
      const double raw_hr = static_cast<double>(sound_half_ranges[a]);
      const double hr = std::isfinite(raw_hr) ? std::max(120.0, raw_hr) : 120.0;
      const double scale = std::max(hr * 0.18, 40.0);
      double best_p = 0.0;
      for (int32_t k = 0; k < safe_k_team; ++k) {
        if (!valid_tm[static_cast<size_t>(k)] || !team_alive[t * safe_k_team + k]) continue;
        const int64_t base = (t * safe_k_team + k) * 3;
        const double dx = static_cast<double>(team_pos[base + 0]) - sx;
        const double dy = static_cast<double>(team_pos[base + 1]) - sy;
        const double dz = static_cast<double>(team_pos[base + 2]) - sz;
        const double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (!std::isfinite(dist)) continue;
        const double z = clamp_val((hr - dist) / scale, -20.0, 20.0);
        const double p = 1.0 / (1.0 + std::exp(-z));
        if (p > best_p) best_p = p;
      }
      p_heard[static_cast<size_t>(a - sn_s)] = best_p;
    }

    for (int64_t v = 0; v < num_nodes; ++v) {
      const double nx = static_cast<double>(node_coords[3 * v + 0]);
      const double ny = static_cast<double>(node_coords[3 * v + 1]);
      const double nz = static_cast<double>(node_coords[3 * v + 2]);
      if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz)) {
        pot_t[v] = 0.0;
        continue;
      }

      bool clear = false;
      for (int32_t k = 0; k < safe_k_team && !clear; ++k) {
        const size_t ks = static_cast<size_t>(k);
        if (!valid_tm[ks]) continue;
        const int64_t idx = t * safe_k_team + k;
        const float flash = team_flash[idx];
        if (!team_alive[idx] || (std::isfinite(flash) && flash > 0.5f)) continue;
        const int64_t base = idx * 3;
        const double px = static_cast<double>(team_pos[base + 0]);
        const double py = static_cast<double>(team_pos[base + 1]);
        const double pz = static_cast<double>(team_pos[base + 2]);
        const double dx = nx - px;
        const double dy = ny - py;
        const double dz = nz - pz;
        const double hdist = std::hypot(dx, dy);
        if (!std::isfinite(hdist) || hdist <= 16.0) continue;
        const double cos_ang = (dx * fwd_x[ks] + dy * fwd_y[ks]) / hdist;
        if (!std::isfinite(cos_ang) || cos_ang < cos_half_fov) continue;

        bool smoked = false;
        const double seg_len_sq = std::max(dx * dx + dy * dy + dz * dz, 1e-6);
        if (std::isfinite(seg_len_sq)) {
          for (int32_t s = sm_s; s < sm_e; ++s) {
            const double scx = static_cast<double>(smoke_xyz[3 * s + 0]);
            const double scy = static_cast<double>(smoke_xyz[3 * s + 1]);
            const double scz = static_cast<double>(smoke_xyz[3 * s + 2]);
            if (!std::isfinite(scx) || !std::isfinite(scy) || !std::isfinite(scz)) continue;
            const double proj = clamp_val(
                ((scx - px) * dx + (scy - py) * dy + (scz - pz) * dz) / seg_len_sq, 0.0, 1.0);
            const double cx = px + proj * dx - scx;
            const double cy = py + proj * dy - scy;
            const double cz = pz + proj * dz - scz;
            if (cx * cx + cy * cy + cz * cz <= r_smoke_sq) {
              smoked = true;
              break;
            }
          }
        }
        if (!smoked) clear = true;
      }

      double val = clear ? safe_los_pot : 0.0;
      for (int32_t a = sn_s; a < sn_e; ++a) {
        const double ph = p_heard[static_cast<size_t>(a - sn_s)];
        if (ph < 0.05) continue;
        const double sx = static_cast<double>(sound_xyz[3 * a + 0]);
        const double sy = static_cast<double>(sound_xyz[3 * a + 1]);
        const double sz = static_cast<double>(sound_xyz[3 * a + 2]);
        if (!std::isfinite(sx) || !std::isfinite(sy) || !std::isfinite(sz)) continue;
        const double dx = nx - sx;
        const double dy = ny - sy;
        const double dz = nz - sz;
        const double d2 = dx * dx + dy * dy + dz * dz;
        if (!std::isfinite(d2)) continue;
        const double attract = clamp_val(-d2 * inv_2sig2 + 3.0, 0.0, 4.0);
        val -= ph * attract;
      }
      pot_t[v] = safe_finite(val, 0.0);
    }
  }
}

// 8. Full-round NavMesh Twisted Reflected Schrodinger Bridge:
//    Forward pass + Backward pass + M-sample OpenMP ancestral sampling in ONE C++20 call!
EAUDIT_API void e_audit_sb_sample_round(
    const int32_t* fwd_indptr,
    const int32_t* fwd_indices,
    const double* fwd_log_w,
    const int32_t* bwd_indptr,
    const int32_t* bwd_indices,
    const double* bwd_log_w,
    const double* potentials,    // (T, V)
    const int32_t* pin_nodes,    // (T,) >= 0 if pinned at step t, else -1
    const double* prior_log_p,   // (V,) or nullptr for uniform
    int64_t num_steps,
    int64_t num_nodes,
    int64_t num_samples,
    uint64_t seed,
    int32_t* out_node_trajs,     // (M, T)
    double* out_log_gamma) {     // (T, V) optional (may be nullptr)
  if (num_steps <= 0 || num_nodes <= 0) return;
  const int64_t safe_samples = (num_samples > 0 && out_node_trajs) ? num_samples : 0;
  const double unif = -std::log(static_cast<double>(num_nodes));

  if (!fwd_indptr || !bwd_indptr || !potentials) {
    if (out_log_gamma) {
      std::fill(out_log_gamma, out_log_gamma + num_steps * num_nodes, unif);
    }
    if (safe_samples > 0) {
      std::fill(out_node_trajs, out_node_trajs + safe_samples * num_steps, 0);
    }
    return;
  }

  const size_t tv = static_cast<size_t>(num_steps) * static_cast<size_t>(num_nodes);
  std::vector<double> log_alpha(tv, kNegInf);
  std::vector<double> log_beta(tv, 0.0);
  std::vector<double> scratch(static_cast<size_t>(num_nodes), kNegInf);

  // t = 0
  const int32_t pin0 = pin_nodes ? pin_nodes[0] : -1;
  if (pin0 >= 0 && pin0 < num_nodes) {
    log_alpha[static_cast<size_t>(pin0)] = 0.0;
  } else {
    for (int64_t v = 0; v < num_nodes; ++v) {
      const double base = prior_log_p
                              ? (std::isfinite(prior_log_p[v]) ? prior_log_p[v] : kNegInf)
                              : unif;
      const double pv = safe_finite(potentials[v], 0.0);
      log_alpha[static_cast<size_t>(v)] = (base <= kNegInf * 0.5) ? kNegInf : (base - pv);
    }
    const double z0 = logsumexp_vec(log_alpha.data(), num_nodes);
    if (z0 > kNegInf * 0.5 && std::isfinite(z0)) {
      for (int64_t v = 0; v < num_nodes; ++v) {
        const size_t vs = static_cast<size_t>(v);
        log_alpha[vs] = (log_alpha[vs] > kNegInf * 0.5) ? (log_alpha[vs] - z0) : kNegInf;
      }
    } else {
      std::fill(log_alpha.data(), log_alpha.data() + num_nodes, unif);
    }
  }

  // Forward pass
  for (int64_t t = 1; t < num_steps; ++t) {
    double* prev_a = log_alpha.data() + (t - 1) * num_nodes;
    double* cur_a = log_alpha.data() + t * num_nodes;
    csr_log_step_impl(fwd_indptr, fwd_indices, fwd_log_w, prev_a, num_nodes, scratch.data());
    const int32_t pin_t = pin_nodes ? pin_nodes[t] : -1;
    if (pin_t >= 0 && pin_t < num_nodes) {
      std::fill(cur_a, cur_a + num_nodes, kNegInf);
      cur_a[pin_t] = 0.0;
    } else {
      const double* pot_t = potentials + t * num_nodes;
      for (int64_t v = 0; v < num_nodes; ++v) {
        const double sc = scratch[static_cast<size_t>(v)];
        const double pv = safe_finite(pot_t[v], 0.0);
        cur_a[v] = (sc > kNegInf * 0.5 && std::isfinite(sc)) ? (sc - pv) : kNegInf;
      }
      const double z = logsumexp_vec(cur_a, num_nodes);
      if (z <= kNegInf * 0.5 || !std::isfinite(z)) {
        const double zp = logsumexp_vec(scratch.data(), num_nodes);
        if (zp > kNegInf * 0.5 && std::isfinite(zp)) {
          for (int64_t v = 0; v < num_nodes; ++v) {
            const double sc = scratch[static_cast<size_t>(v)];
            cur_a[v] = (sc > kNegInf * 0.5 && std::isfinite(sc)) ? (sc - zp) : kNegInf;
          }
        } else {
          std::fill(cur_a, cur_a + num_nodes, unif);
        }
      } else {
        for (int64_t v = 0; v < num_nodes; ++v) {
          cur_a[v] = (cur_a[v] > kNegInf * 0.5) ? (cur_a[v] - z) : kNegInf;
        }
      }
    }
  }

  // Backward pass
  const int32_t pin_last = pin_nodes ? pin_nodes[num_steps - 1] : -1;
  if (pin_last >= 0 && pin_last < num_nodes) {
    double* b_last = log_beta.data() + (num_steps - 1) * num_nodes;
    std::fill(b_last, b_last + num_nodes, kNegInf);
    b_last[pin_last] = 0.0;
  }
  for (int64_t t = num_steps - 2; t >= 0; --t) {
    const double* next_b = log_beta.data() + (t + 1) * num_nodes;
    const double* next_pot = potentials + (t + 1) * num_nodes;
    const int32_t p_idx = pin_nodes ? pin_nodes[t + 1] : -1;
    if (p_idx >= 0 && p_idx < num_nodes) {
      std::fill(scratch.begin(), scratch.end(), kNegInf);
      scratch[static_cast<size_t>(p_idx)] = next_b[p_idx];
    } else {
      for (int64_t v = 0; v < num_nodes; ++v) {
        const double nb = next_b[v];
        const double pv = safe_finite(next_pot[v], 0.0);
        scratch[static_cast<size_t>(v)] =
            (nb > kNegInf * 0.5 && std::isfinite(nb)) ? (nb - pv) : kNegInf;
      }
    }
    double* cur_b = log_beta.data() + t * num_nodes;
    csr_log_step_impl(bwd_indptr, bwd_indices, bwd_log_w, scratch.data(), num_nodes, cur_b);
    double b_max = kNegInf;
    for (int64_t v = 0; v < num_nodes; ++v) {
      if (std::isfinite(cur_b[v]) && cur_b[v] > b_max) b_max = cur_b[v];
    }
    if (b_max > kNegInf * 0.5 && std::isfinite(b_max)) {
      for (int64_t v = 0; v < num_nodes; ++v) {
        cur_b[v] = (cur_b[v] > kNegInf * 0.5 && std::isfinite(cur_b[v])) ? (cur_b[v] - b_max) : kNegInf;
      }
    } else {
      std::fill(cur_b, cur_b + num_nodes, 0.0);
    }
  }

  // Compute terminal CDF from smoothed gamma_{T-1} (and optionally write full out_log_gamma)
  std::vector<double> last_probs(static_cast<size_t>(num_nodes), 0.0);
  std::vector<double> last_cdf(static_cast<size_t>(num_nodes), 0.0);
  for (int64_t t = 0; t < num_steps; ++t) {
    if (!out_log_gamma && t != num_steps - 1) continue;
    const double* a_t = log_alpha.data() + t * num_nodes;
    const double* b_t = log_beta.data() + t * num_nodes;
    for (int64_t v = 0; v < num_nodes; ++v) {
      const bool ok = std::isfinite(a_t[v]) && std::isfinite(b_t[v]) &&
                      a_t[v] > kNegInf * 0.5 && b_t[v] > kNegInf * 0.5;
      scratch[static_cast<size_t>(v)] = ok ? (a_t[v] + b_t[v]) : kNegInf;
    }
    const double z = logsumexp_vec(scratch.data(), num_nodes);
    if (out_log_gamma) {
      double* g_t = out_log_gamma + t * num_nodes;
      if (z > kNegInf * 0.5 && std::isfinite(z)) {
        for (int64_t v = 0; v < num_nodes; ++v) {
          const double sv = scratch[static_cast<size_t>(v)];
          g_t[v] = (sv > kNegInf * 0.5) ? (sv - z) : kNegInf;
        }
      } else {
        std::copy(a_t, a_t + num_nodes, g_t);
      }
    }
    if (t == num_steps - 1) {
      for (int64_t v = 0; v < num_nodes; ++v) {
        const double lv = (z > kNegInf * 0.5 && std::isfinite(z))
                              ? (scratch[static_cast<size_t>(v)] - z)
                              : a_t[v];
        last_probs[static_cast<size_t>(v)] =
            (std::isfinite(lv) && lv > -745.0) ? std::exp(std::min(lv, 0.0)) : 0.0;
      }
      build_safe_cdf(last_probs.data(), num_nodes, last_cdf.data());
    }
  }

  if (safe_samples <= 0) return;

  const int32_t fwd_max_e = (fwd_indices && fwd_log_w) ? fwd_indptr[num_nodes] : 0;

  // Parallel OpenMP exact backward ancestral sampling across all M trajectories!
#pragma omp parallel for schedule(static) if (safe_samples >= 8)
  for (int64_t m = 0; m < safe_samples; ++m) {
    uint64_t rng = seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(m + 1));
    int32_t* traj = out_node_trajs + m * num_steps;

    const double u_last = rand_uniform01(rng);
    int32_t cur = sample_from_cdf(last_cdf.data(), num_nodes, u_last);
    traj[num_steps - 1] = cur;

    std::vector<int32_t> cand_idx;
    std::vector<double> cand_lp;
    std::vector<double> cand_cdf;
    for (int64_t t = num_steps - 2; t >= 0; --t) {
      const double* la_t = log_alpha.data() + t * num_nodes;
      int32_t s = 0;
      int32_t e = 0;
      if (!safe_csr_range(fwd_indptr, cur, fwd_max_e, s, e)) {
        traj[t] = cur;
        continue;
      }
      cand_idx.clear();
      cand_lp.clear();
      double max_lp = kNegInf;
      for (int32_t k = s; k < e; ++k) {
        const int32_t nbr = fwd_indices[k];
        if (nbr < 0 || nbr >= num_nodes) continue;
        const double la = la_t[nbr];
        const double lw = fwd_log_w[k];
        if (!std::isfinite(la) || !std::isfinite(lw)) continue;
        const double lp = la + lw;
        if (std::isfinite(lp) && lp > kNegInf * 0.5) {
          cand_idx.push_back(nbr);
          cand_lp.push_back(lp);
          if (lp > max_lp) max_lp = lp;
        }
      }
      if (cand_idx.empty() || max_lp <= kNegInf * 0.5) {
        traj[t] = cur;
        continue;
      }
      if (cand_idx.size() == 1) {
        cur = cand_idx[0];
        traj[t] = cur;
        continue;
      }
      cand_cdf.resize(cand_idx.size());
      double sum_p = 0.0;
      for (size_t k = 0; k < cand_idx.size(); ++k) {
        sum_p += std::exp(cand_lp[k] - max_lp);
        cand_cdf[k] = sum_p;
      }
      if (!(sum_p > 0.0) || !std::isfinite(sum_p)) {
        traj[t] = cur;
        continue;
      }
      const double u = rand_uniform01(rng) * sum_p;
      const auto it = std::upper_bound(cand_cdf.begin(), cand_cdf.end(), u);
      const size_t chosen =
          std::min<size_t>(cand_idx.size() - 1, static_cast<size_t>(it - cand_cdf.begin()));
      cur = cand_idx[chosen];
      traj[t] = cur;
    }
  }
}

// 9. Fused OpenMP Occluded Crosshair Alignment Scorer across K = 1 + M candidate trajectories.
EAUDIT_API void e_audit_occluded_align_scores(
    const float* player_pos,      // (T, 3)
    const float* player_yaw_deg,  // (T,)
    const float* player_pitch_deg,// (T,)
    const float* enemy_trajs,     // (K, T, 3)
    const uint8_t* occluded_mask, // (T,)
    int64_t num_candidates,
    int64_t num_steps,
    double sharpness_deg,
    double* out_scores) {         // (K,)
  if (num_candidates <= 0 || !out_scores) return;
  if (num_steps <= 0 || !player_pos || !player_yaw_deg || !player_pitch_deg || !enemy_trajs ||
      !occluded_mask) {
    std::fill(out_scores, out_scores + num_candidates, 0.0);
    return;
  }
  std::vector<double> fwd_x(static_cast<size_t>(num_steps), 0.0);
  std::vector<double> fwd_y(static_cast<size_t>(num_steps), 0.0);
  std::vector<double> fwd_z(static_cast<size_t>(num_steps), 0.0);
  std::vector<uint8_t> valid_step(static_cast<size_t>(num_steps), 0);
  for (int64_t t = 0; t < num_steps; ++t) {
    if (!occluded_mask[t]) continue;
    const double yaw = static_cast<double>(player_yaw_deg[t]);
    const double pitch = static_cast<double>(player_pitch_deg[t]);
    const double px = static_cast<double>(player_pos[3 * t + 0]);
    const double py = static_cast<double>(player_pos[3 * t + 1]);
    const double pz = static_cast<double>(player_pos[3 * t + 2]);
    if (!std::isfinite(yaw) || !std::isfinite(pitch) || !std::isfinite(px) ||
        !std::isfinite(py) || !std::isfinite(pz)) {
      continue;
    }
    const double yr = yaw * (kPi / 180.0);
    const double pr = pitch * (kPi / 180.0);
    const size_t ts = static_cast<size_t>(t);
    fwd_x[ts] = std::cos(pr) * std::cos(yr);
    fwd_y[ts] = std::cos(pr) * std::sin(yr);
    fwd_z[ts] = -std::sin(pr);
    valid_step[ts] = 1;
  }
  const double safe_sharp =
      (std::isfinite(sharpness_deg) && sharpness_deg > 1e-6) ? sharpness_deg : 1e-6;
  const double inv_2sig2 = 0.5 / (safe_sharp * safe_sharp);
  const double rad_to_deg = 180.0 / kPi;

#pragma omp parallel for schedule(static) if (num_candidates * num_steps >= 32768)
  for (int64_t k = 0; k < num_candidates; ++k) {
    const float* traj = enemy_trajs + k * num_steps * 3;
    double score = 0.0;
    for (int64_t t = 0; t < num_steps; ++t) {
      const size_t ts = static_cast<size_t>(t);
      if (!valid_step[ts]) continue;
      const double ex = static_cast<double>(traj[3 * t + 0]);
      const double ey = static_cast<double>(traj[3 * t + 1]);
      const double ez = static_cast<double>(traj[3 * t + 2]);
      if (!std::isfinite(ex) || !std::isfinite(ey) || !std::isfinite(ez)) continue;
      const double rx = ex - static_cast<double>(player_pos[3 * t + 0]);
      const double ry = ey - static_cast<double>(player_pos[3 * t + 1]);
      const double rz = ez - static_cast<double>(player_pos[3 * t + 2]);
      const double dist = std::max(1.0, std::sqrt(rx * rx + ry * ry + rz * rz));
      if (!std::isfinite(dist)) continue;
      const double cos_a = clamp_val(
          (rx * fwd_x[ts] + ry * fwd_y[ts] + rz * fwd_z[ts]) / dist, -1.0, 1.0);
      const double ang = std::acos(cos_a) * rad_to_deg;
      const double align = std::exp(-(ang * ang) * inv_2sig2);
      const double contrib = align / (1.0 + dist / 1500.0);
      if (std::isfinite(contrib)) score += contrib;
    }
    out_scores[k] = safe_finite(score, 0.0);
  }
}

// 10. Vectorized mu-law companding + integer bin quantization in [0, num_bins - 1].
EAUDIT_API void e_audit_mu_law_quantize(
    const float* values,
    int64_t count,
    float max_abs,
    float mu,
    int32_t num_bins,
    int32_t* out_bins) {
  if (count <= 0 || !out_bins) return;
  if (!values || num_bins <= 1) {
    std::fill(out_bins, out_bins + count, 0);
    return;
  }
  const double safe_max =
      (std::isfinite(max_abs) && max_abs > 1e-6f) ? static_cast<double>(max_abs) : 1e-6;
  const bool use_mu = std::isfinite(mu) && mu > 1e-6f;
  const double safe_mu = use_mu ? static_cast<double>(mu) : 0.0;
  const double inv_log = use_mu ? (1.0 / std::log1p(safe_mu)) : 1.0;
  const double scale = static_cast<double>(num_bins - 1) * 0.5;
#pragma omp parallel for schedule(static) if (count >= 4096)
  for (int64_t i = 0; i < count; ++i) {
    const float raw = values[i];
    double norm = 0.0;
    if (std::isnan(raw)) {
      norm = 0.0;
    } else if (raw > 0.0f && !std::isfinite(raw)) {
      norm = 1.0;
    } else if (raw < 0.0f && !std::isfinite(raw)) {
      norm = -1.0;
    } else {
      norm = clamp_val(static_cast<double>(raw) / safe_max, -1.0, 1.0);
    }
    const double companded =
        use_mu ? ((norm >= 0.0 ? 1.0 : -1.0) * std::log1p(safe_mu * std::fabs(norm)) * inv_log)
               : norm;
    const double bin_f = std::rint((companded + 1.0) * scale);
    const int64_t idx =
        std::isfinite(bin_f) ? static_cast<int64_t>(bin_f) : static_cast<int64_t>(num_bins / 2);
    out_bins[i] = static_cast<int32_t>(
        std::max<int64_t>(0, std::min<int64_t>(static_cast<int64_t>(num_bins - 1), idx)));
  }
}

// 11. Rabiner Linear-Domain Scaled Forward-Backward + M-Sample Ancestral Sampler (ZERO exp/log in edge loop!).
// Supports BOTH collider-free Causal Forward-Only Filtering (`causal_only = 1`) AND full Doob h-transform
// Smoothed Schrodinger Bridge (`causal_only = 0`), plus outputs exact marginal log-evidence `out_log_z`.
EAUDIT_API void e_audit_sb_rabiner_sample_round(
    const int32_t* fwd_indptr,      // (V + 1,) incoming CSR
    const int32_t* fwd_indices,     // (E,)
    const double* fwd_w,            // (E,) linear transition probabilities P(i | j)
    const int32_t* bwd_indptr,      // (V + 1,) outgoing CSR
    const int32_t* bwd_indices,     // (E,)
    const double* bwd_w,            // (E,) linear transition probabilities P(i | j)
    const double* potentials,       // (T, V) Feynman-Kac potentials V_t(v)
    const int32_t* pin_nodes,       // (T,) >=0 pinned node or -1
    const double* prior_prob,       // (V,) linear initial distribution or nullptr (uniform)
    int64_t num_steps,
    int64_t num_nodes,
    int64_t num_samples,
    int32_t causal_only,            // 1 = collider-free forward filter; 0 = full smoothed bridge
    uint64_t seed,
    int32_t* out_trajs,             // (M, T) sampled counterfactual node indices
    double* out_gamma,              // (T, V) linear smoothed/filtered posterior (nullable)
    double* out_log_z) {            // scalar marginal log-evidence log Z (nullable)
  if (num_steps <= 0 || num_nodes <= 0) {
    if (out_log_z) *out_log_z = 0.0;
    return;
  }
  const int64_t safe_samples = (num_samples > 0 && out_trajs) ? num_samples : 0;
  const double unif = 1.0 / static_cast<double>(num_nodes);
  if (!fwd_indptr || !bwd_indptr || !potentials) {
    if (out_gamma) {
      std::fill(out_gamma, out_gamma + num_steps * num_nodes, unif);
    }
    if (safe_samples > 0) {
      std::fill(out_trajs, out_trajs + safe_samples * num_steps, 0);
    }
    if (out_log_z) *out_log_z = 0.0;
    return;
  }

  const int32_t fwd_max_e = (fwd_indices && fwd_w) ? fwd_indptr[num_nodes] : 0;
  const int32_t bwd_max_e = (bwd_indices && bwd_w) ? bwd_indptr[num_nodes] : 0;
  const size_t tv = static_cast<size_t>(num_steps) * static_cast<size_t>(num_nodes);
  std::vector<double> alpha(tv, 0.0);
  std::vector<double> psi(tv, 0.0);

  // Precompute shifted linear emission weights psi[t, v] = exp(-(V[t,v] - min_v V[t,v]))
  std::vector<double> pot_min(static_cast<size_t>(num_steps), 0.0);
#pragma omp parallel for schedule(static) if (num_steps * num_nodes >= 2048)
  for (int64_t t = 0; t < num_steps; ++t) {
    const double* pt = potentials + t * num_nodes;
    double* psit = psi.data() + t * num_nodes;
    double mn = std::numeric_limits<double>::infinity();
    for (int64_t v = 0; v < num_nodes; ++v) {
      const double pv = safe_finite(pt[v], 0.0);
      if (pv < mn) mn = pv;
    }
    if (!std::isfinite(mn)) mn = 0.0;
    pot_min[static_cast<size_t>(t)] = mn;
    for (int64_t v = 0; v < num_nodes; ++v) {
      const double pv = safe_finite(pt[v], 0.0);
      const double dv = pv - mn;
      psit[v] = (!std::isfinite(dv) || dv > 60.0) ? 0.0 : std::exp(-std::max(0.0, dv));
    }
  }

  // t = 0 initialization
  double log_z_total = 0.0;
  {
    double* a0 = alpha.data();
    const double* psi0 = psi.data();
    double sum0 = 0.0;
    const int32_t pin0 = pin_nodes ? pin_nodes[0] : -1;
    if (pin0 >= 0 && pin0 < num_nodes) {
      a0[pin0] = 1.0;
      sum0 = 1.0;
      log_z_total -= safe_finite(potentials[pin0], 0.0);
    } else {
      for (int64_t v = 0; v < num_nodes; ++v) {
        const double p0 = prior_prob ? safe_nonneg(prior_prob[v]) : unif;
        const double val = safe_nonneg(p0 * psi0[v]);
        a0[v] = val;
        sum0 += val;
      }
      if (!(sum0 > 1e-300) || !std::isfinite(sum0)) {
        for (int64_t v = 0; v < num_nodes; ++v) a0[v] = unif;
        log_z_total -= pot_min[0];
      } else {
        const double inv = 1.0 / sum0;
        for (int64_t v = 0; v < num_nodes; ++v) a0[v] *= inv;
        log_z_total += std::log(sum0) - pot_min[0];
      }
    }
  }

  // Forward Rabiner-scaled linear SpMV (ZERO exp/log in inner edge loop!)
  for (int64_t t = 1; t < num_steps; ++t) {
    const double* a_prev = alpha.data() + (t - 1) * num_nodes;
    double* a_cur = alpha.data() + t * num_nodes;
    const double* psi_t = psi.data() + t * num_nodes;
    const int32_t pin = pin_nodes ? pin_nodes[t] : -1;

    if (pin >= 0 && pin < num_nodes) {
      double s_pin = 0.0;
      int32_t s = 0;
      int32_t e = 0;
      if (safe_csr_range(fwd_indptr, pin, fwd_max_e, s, e)) {
        for (int32_t k = s; k < e; ++k) {
          const int32_t nbr = fwd_indices[k];
          if (nbr < 0 || nbr >= num_nodes) continue;
          s_pin += a_prev[nbr] * safe_nonneg(fwd_w[k]);
        }
      }
      a_cur[pin] = 1.0;
      const double safe_spin = (std::isfinite(s_pin) && s_pin > 1e-300) ? s_pin : 1e-300;
      log_z_total += std::log(safe_spin) - safe_finite(potentials[t * num_nodes + pin], 0.0);
      continue;
    }

    double sum_t = 0.0;
#pragma omp parallel for reduction(+ : sum_t) schedule(static) if (num_nodes >= 16384)
    for (int64_t i = 0; i < num_nodes; ++i) {
      int32_t s = 0;
      int32_t e = 0;
      double acc = 0.0;
      if (safe_csr_range(fwd_indptr, i, fwd_max_e, s, e)) {
        for (int32_t k = s; k < e; ++k) {
          const int32_t nbr = fwd_indices[k];
          if (nbr < 0 || nbr >= num_nodes) continue;
          acc += a_prev[nbr] * safe_nonneg(fwd_w[k]);
        }
      }
      const double val = safe_nonneg(acc * psi_t[i]);
      a_cur[i] = val;
      sum_t += val;
    }

    if (!(sum_t > 1e-300) || !std::isfinite(sum_t)) {
      for (int64_t i = 0; i < num_nodes; ++i) a_cur[i] = unif;
      log_z_total -= pot_min[static_cast<size_t>(t)];
    } else {
      const double inv = 1.0 / sum_t;
      for (int64_t i = 0; i < num_nodes; ++i) a_cur[i] *= inv;
      log_z_total += std::log(sum_t) - pot_min[static_cast<size_t>(t)];
    }
  }
  if (out_log_z) *out_log_z = safe_finite(log_z_total, 0.0);

  // Backward Rabiner-scaled linear pass (only when causal_only == 0)
  if (causal_only) {
    if (out_gamma) {
      std::copy(alpha.begin(), alpha.end(), out_gamma);
    }
  } else {
    std::vector<double> beta_next(static_cast<size_t>(num_nodes), 1.0);
    std::vector<double> beta_cur(static_cast<size_t>(num_nodes), 0.0);
    std::vector<double> b_psi(static_cast<size_t>(num_nodes), 0.0);
    if (out_gamma) {
      const double* a_last = alpha.data() + (num_steps - 1) * num_nodes;
      std::copy(a_last, a_last + num_nodes, out_gamma + (num_steps - 1) * num_nodes);
    }
    for (int64_t t = num_steps - 2; t >= 0; --t) {
      const double* psi_next = psi.data() + (t + 1) * num_nodes;
      const int32_t pin_next = pin_nodes ? pin_nodes[t + 1] : -1;
      if (pin_next >= 0 && pin_next < num_nodes) {
        std::fill(b_psi.begin(), b_psi.end(), 0.0);
        b_psi[static_cast<size_t>(pin_next)] = beta_next[static_cast<size_t>(pin_next)];
      } else {
        for (int64_t v = 0; v < num_nodes; ++v) {
          b_psi[static_cast<size_t>(v)] = safe_nonneg(beta_next[static_cast<size_t>(v)] * psi_next[v]);
        }
      }
      double sum_b = 0.0;
#pragma omp parallel for reduction(+ : sum_b) schedule(static) if (num_nodes >= 16384)
      for (int64_t j = 0; j < num_nodes; ++j) {
        int32_t s = 0;
        int32_t e = 0;
        double acc = 0.0;
        if (safe_csr_range(bwd_indptr, j, bwd_max_e, s, e)) {
          for (int32_t k = s; k < e; ++k) {
            const int32_t nbr = bwd_indices[k];
            if (nbr < 0 || nbr >= num_nodes) continue;
            acc += safe_nonneg(bwd_w[k]) * b_psi[static_cast<size_t>(nbr)];
          }
        }
        acc = safe_nonneg(acc);
        beta_cur[static_cast<size_t>(j)] = acc;
        sum_b += acc;
      }
      if (sum_b > 1e-300 && std::isfinite(sum_b)) {
        const double inv = 1.0 / sum_b;
        for (int64_t j = 0; j < num_nodes; ++j) beta_cur[static_cast<size_t>(j)] *= inv;
      } else {
        std::fill(beta_cur.begin(), beta_cur.end(), unif);
      }
      if (out_gamma) {
        const double* a_t = alpha.data() + t * num_nodes;
        double* g_t = out_gamma + t * num_nodes;
        double sg = 0.0;
        for (int64_t v = 0; v < num_nodes; ++v) {
          const double gv = safe_nonneg(a_t[v] * beta_cur[static_cast<size_t>(v)]);
          g_t[v] = gv;
          sg += gv;
        }
        if (sg > 1e-300 && std::isfinite(sg)) {
          const double invg = 1.0 / sg;
          for (int64_t v = 0; v < num_nodes; ++v) g_t[v] *= invg;
        } else {
          std::copy(a_t, a_t + num_nodes, g_t);
        }
      }
      beta_next.swap(beta_cur);
    }
  }

  if (safe_samples <= 0) return;

  // Exact M-sample trajectory generation (ZERO exp() calls!)
  if (causal_only) {
    // Precompute per-step CDFs once
    std::vector<double> cdfs(tv, 0.0);
#pragma omp parallel for schedule(static) if (num_steps >= 8)
    for (int64_t t = 0; t < num_steps; ++t) {
      const double* at = alpha.data() + t * num_nodes;
      double* ct = cdfs.data() + t * num_nodes;
      build_safe_cdf(at, num_nodes, ct);
    }
    // Draw coherent forward Markov counterfactual trajectories from causal alpha (forward ancestral!)
#pragma omp parallel for schedule(static) if (safe_samples >= 128)
    for (int64_t m = 0; m < safe_samples; ++m) {
      uint64_t rng = seed + 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(m + 1);
      int32_t* traj = out_trajs + m * num_steps;
      const double* cdf0 = cdfs.data();
      int32_t cur = sample_from_cdf(cdf0, num_nodes, rand_uniform01(rng));
      traj[0] = cur;
      std::vector<int32_t> cand_idx;
      std::vector<double> cand_cdf;
      for (int64_t t = 1; t < num_steps; ++t) {
        const int32_t pin = pin_nodes ? pin_nodes[t] : -1;
        if (pin >= 0 && pin < num_nodes) {
          cur = pin;
          traj[t] = cur;
          continue;
        }
        int32_t s = 0;
        int32_t e = 0;
        if (!safe_csr_range(bwd_indptr, cur, bwd_max_e, s, e)) {
          traj[t] = cur;
          continue;
        }
        cand_idx.clear();
        cand_cdf.clear();
        const double* psi_t = psi.data() + t * num_nodes;
        double sw = 0.0;
        for (int32_t k = s; k < e; ++k) {
          const int32_t nxt = bwd_indices[k];
          if (nxt < 0 || nxt >= num_nodes) continue;
          const double w = safe_nonneg(bwd_w[k]) * psi_t[nxt];
          if (w > 0.0 && std::isfinite(w)) {
            sw += w;
            cand_idx.push_back(nxt);
            cand_cdf.push_back(sw);
          }
        }
        if (cand_idx.empty() || !(sw > 1e-300) || !std::isfinite(sw)) {
          // Resample from filtered posterior alpha[t] if particle hit a killed dead-end
          const double* cdft = cdfs.data() + t * num_nodes;
          cur = sample_from_cdf(cdft, num_nodes, rand_uniform01(rng));
        } else {
          const double ut = rand_uniform01(rng) * sw;
          const auto it = std::upper_bound(cand_cdf.begin(), cand_cdf.end(), ut);
          const size_t chosen =
              std::min<size_t>(cand_idx.size() - 1, static_cast<size_t>(it - cand_cdf.begin()));
          cur = cand_idx[chosen];
        }
        traj[t] = cur;
      }
    }
  } else {
    // Exact Smoothed Bridge backward ancestral sampling: P(X_t = j | X_{t+1} = i) propto alpha_t(j) * P(i | j)
    std::vector<double> cdf_last(static_cast<size_t>(num_nodes), 0.0);
    build_safe_cdf(alpha.data() + (num_steps - 1) * num_nodes, num_nodes, cdf_last.data());

#pragma omp parallel for schedule(static) if (safe_samples >= 128)
    for (int64_t m = 0; m < safe_samples; ++m) {
      uint64_t rng = seed + 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(m + 1);
      int32_t* traj = out_trajs + m * num_steps;
      int32_t cur = sample_from_cdf(cdf_last.data(), num_nodes, rand_uniform01(rng));
      traj[num_steps - 1] = cur;

      std::vector<int32_t> cand_idx;
      std::vector<double> cand_cdf;
      for (int64_t t = num_steps - 2; t >= 0; --t) {
        int32_t s = 0;
        int32_t e = 0;
        if (!safe_csr_range(fwd_indptr, cur, fwd_max_e, s, e)) {
          traj[t] = cur;
          continue;
        }
        cand_idx.clear();
        cand_cdf.clear();
        const double* a_t = alpha.data() + t * num_nodes;
        double sw = 0.0;
        for (int32_t k = s; k < e; ++k) {
          const int32_t nbr = fwd_indices[k];
          if (nbr < 0 || nbr >= num_nodes) continue;
          const double w = a_t[nbr] * safe_nonneg(fwd_w[k]);
          if (w > 0.0 && std::isfinite(w)) {
            sw += w;
            cand_idx.push_back(nbr);
            cand_cdf.push_back(sw);
          }
        }
        if (cand_idx.empty() || !(sw > 1e-300) || !std::isfinite(sw)) {
          traj[t] = cur;
          continue;
        }
        const double u = rand_uniform01(rng) * sw;
        const auto it = std::upper_bound(cand_cdf.begin(), cand_cdf.end(), u);
        const size_t chosen =
            std::min<size_t>(cand_idx.size() - 1, static_cast<size_t>(it - cand_cdf.begin()));
        cur = cand_idx[chosen];
        traj[t] = cur;
      }
    }
  }
}

// 12. Batched Exact 5!-Enumerated PMBM Association (N <= 5, at most 120 permutations!) in C++20.
EAUDIT_API void e_audit_pmbm_exact5(
    const double* log_lik_batch,    // (B, N, N)
    int64_t batch_size,
    int32_t n,
    double* out_marginal_assign) {  // (B, N, N) doubly stochastic marginals
  if (batch_size <= 0 || n < 1 || n > 5 || !out_marginal_assign) return;
  const double unif = 1.0 / static_cast<double>(n);
  if (!log_lik_batch) {
    std::fill(out_marginal_assign, out_marginal_assign + batch_size * n * n, unif);
    return;
  }
  // Build exact lexicographic permutations for n (at most 120)
  int32_t p[5] = {0, 1, 2, 3, 4};
  int32_t perms[120][5];
  int32_t n_perms = 0;
  do {
    for (int32_t i = 0; i < n; ++i) perms[n_perms][i] = p[i];
    ++n_perms;
  } while (std::next_permutation(p, p + n));

#pragma omp parallel for schedule(static) if (batch_size >= 16)
  for (int64_t b = 0; b < batch_size; ++b) {
    const double* mat = log_lik_batch + b * n * n;
    double* out = out_marginal_assign + b * n * n;
    double log_w[120];
    int32_t pos_inf_cnt[120];
    uint8_t valid[120];

    int32_t max_inf_cnt = -1;
    for (int32_t k = 0; k < n_perms; ++k) {
      double lw = 0.0;
      int32_t inf_c = 0;
      bool ok = true;
      for (int32_t i = 0; i < n; ++i) {
        const double v = mat[i * n + perms[k][i]];
        if (std::isnan(v) || (std::isinf(v) && v < 0.0) || v <= kNegInf * 0.5) {
          ok = false;
          break;
        }
        if (std::isinf(v) && v > 0.0) {
          ++inf_c;
        } else {
          lw += v;
          if (!std::isfinite(lw)) {
            if (lw > 0.0) {
              ++inf_c;
              lw = 0.0;
            } else {
              ok = false;
              break;
            }
          }
        }
      }
      valid[k] = ok ? 1 : 0;
      pos_inf_cnt[k] = inf_c;
      log_w[k] = lw;
      if (ok && inf_c > max_inf_cnt) max_inf_cnt = inf_c;
    }

    if (max_inf_cnt < 0) {
      for (int32_t i = 0; i < n * n; ++i) out[i] = unif;
      continue;
    }

    double max_lw = -std::numeric_limits<double>::infinity();
    for (int32_t k = 0; k < n_perms; ++k) {
      if (valid[k] && pos_inf_cnt[k] == max_inf_cnt && log_w[k] > max_lw) {
        max_lw = log_w[k];
      }
    }

    double sum_w = 0.0;
    double w[120];
    for (int32_t k = 0; k < n_perms; ++k) {
      if (valid[k] && pos_inf_cnt[k] == max_inf_cnt && std::isfinite(max_lw)) {
        const double diff = log_w[k] - max_lw;
        w[k] = (std::isfinite(diff) && diff > -745.0) ? std::exp(std::min(diff, 0.0)) : 0.0;
      } else {
        w[k] = 0.0;
      }
      sum_w += w[k];
    }

    if (!(sum_w > 1e-300) || !std::isfinite(sum_w)) {
      for (int32_t i = 0; i < n * n; ++i) out[i] = unif;
      continue;
    }
    const double inv = 1.0 / sum_w;
    for (int32_t i = 0; i < n * n; ++i) out[i] = 0.0;
    for (int32_t k = 0; k < n_perms; ++k) {
      const double pk = w[k] * inv;
      for (int32_t i = 0; i < n; ++i) {
        out[i * n + perms[k][i]] += pk;
      }
    }
  }
}

// 13. Upgraded Full-Round Physical Sensor Envelope with O(1) Dual-Bitset PVS, 3D Eye-Height Frustum,
//     HE-Grenade-Carved Volumetric Smoke, and Steam-Audio Wall Attenuation.
EAUDIT_API void e_audit_team_potentials_pvs_round(
    const float* node_coords,        // (V, 3) floor coordinates
    int64_t num_nodes,
    const uint64_t* pvs_any_bits,    // (V, words) or nullptr (no wall occlusion)
    const uint8_t* pvs_frac_u8,      // (V, V) optional soft visibility fraction 0..255 or nullptr
    int32_t pvs_words,               // ceil(V / 64)
    const int32_t* team_nodes,       // (T, K_team) nearest NavMesh node per teammate
    const float* team_pos,           // (T, K_team, 3) feet xyz
    const float* team_yaws_deg,      // (T, K_team)
    const float* team_pitches_deg,   // (T, K_team)
    const float* team_duck,          // (T, K_team) in [0, 1] -> eye Z = +64.09 - 18*duck
    const uint8_t* team_alive,       // (T, K_team)
    const float* team_flash,         // (T, K_team)
    int64_t num_steps,
    int32_t k_team,
    const float* smoke_xyz,          // (S_total, 3) floor detonation xyz
    const int32_t* smoke_offsets,    // (T + 1,)
    const float* he_xyz,             // (H_total, 3) active HE blasts within 2.5s
    const int32_t* he_offsets,       // (T + 1,)
    const float* sound_xyz,          // (A_total, 3)
    const float* sound_half_ranges,  // (A_total,)
    const int32_t* sound_nodes,      // (A_total,) nearest node of sound or -1
    const int32_t* sound_offsets,    // (T + 1,)
    double smoke_radius,
    double he_hole_radius,
    double wall_audio_atten,         // kappa_wall ~ 1.6 for occluded Steam Audio attenuation
    double los_killing_potential,
    double acoustic_sigma,
    double half_hfov_deg,
    double half_vfov_deg,
    double* out_potentials) {        // (T, V)
  if (num_steps <= 0 || num_nodes <= 0 || !out_potentials) return;
  if (!node_coords) {
    std::fill(out_potentials, out_potentials + num_steps * num_nodes, 0.0);
    return;
  }
  const int32_t safe_k_team =
      (k_team > 0 && team_pos && team_yaws_deg && team_pitches_deg && team_alive && team_flash)
          ? k_team
          : 0;
  const int64_t required_words = (num_nodes + 63) / 64;
  const bool use_pvs =
      (pvs_any_bits != nullptr) && (team_nodes != nullptr) &&
      (static_cast<int64_t>(pvs_words) >= required_words) && (pvs_words > 0);
  const size_t pvs_stride = use_pvs ? static_cast<size_t>(pvs_words) : 0U;

  const double safe_hfov =
      std::isfinite(half_hfov_deg) ? clamp_val(half_hfov_deg, 0.0, 180.0) : 53.13;
  const double safe_vfov =
      std::isfinite(half_vfov_deg) ? clamp_val(half_vfov_deg, 0.0, 89.9) : 37.0;
  const double cos_hfov = std::cos(safe_hfov * (kPi / 180.0));
  const double tan_vfov = std::tan(safe_vfov * (kPi / 180.0));
  const double vfov_rad = safe_vfov * (kPi / 180.0);
  const double safe_r_smoke =
      (std::isfinite(smoke_radius) && smoke_radius >= 0.0) ? smoke_radius : 0.0;
  const double safe_r_he =
      (std::isfinite(he_hole_radius) && he_hole_radius >= 0.0) ? he_hole_radius : 0.0;
  const double r_smoke_sq = safe_r_smoke * safe_r_smoke;
  const double r_he_sq = safe_r_he * safe_r_he;
  const double safe_atten =
      (std::isfinite(wall_audio_atten) && wall_audio_atten > 0.0) ? wall_audio_atten : 1.0;
  const double safe_los_pot = safe_finite(los_killing_potential, 0.0);
  const double safe_sig =
      (std::isfinite(acoustic_sigma) && acoustic_sigma > 1e-6) ? acoustic_sigma : 1e-6;
  const double inv_2sig2 = 0.5 / (safe_sig * safe_sig);

  const int32_t max_sm = (smoke_offsets && smoke_xyz) ? smoke_offsets[num_steps] : 0;
  const int32_t max_he = (he_offsets && he_xyz) ? he_offsets[num_steps] : 0;
  const int32_t max_sn =
      (sound_offsets && sound_xyz && sound_half_ranges) ? sound_offsets[num_steps] : 0;

#pragma omp parallel for schedule(static) if (num_steps * num_nodes >= 1024)
  for (int64_t t = 0; t < num_steps; ++t) {
    double* pot_t = out_potentials + t * num_nodes;
    int32_t sm_s = 0;
    int32_t sm_e = 0;
    safe_csr_range(smoke_offsets, t, max_sm, sm_s, sm_e);
    int32_t he_s = 0;
    int32_t he_e = 0;
    safe_csr_range(he_offsets, t, max_he, he_s, he_e);
    int32_t sn_s = 0;
    int32_t sn_e = 0;
    safe_csr_range(sound_offsets, t, max_sn, sn_s, sn_e);

    const size_t kt = static_cast<size_t>(safe_k_team);
    std::vector<double> fwd_x(kt, 0.0), fwd_y(kt, 0.0), pitch_rad(kt, 0.0), eye_z(kt, 0.0);
    std::vector<uint8_t> valid_tm(kt, 0);
    for (int32_t k = 0; k < safe_k_team; ++k) {
      const size_t ks = static_cast<size_t>(k);
      const int64_t idx = t * safe_k_team + k;
      const double yaw = static_cast<double>(team_yaws_deg[idx]);
      const double pitch = static_cast<double>(team_pitches_deg[idx]);
      const int64_t base = idx * 3;
      const double px = static_cast<double>(team_pos[base + 0]);
      const double py = static_cast<double>(team_pos[base + 1]);
      const double pz = static_cast<double>(team_pos[base + 2]);
      if (std::isfinite(yaw) && std::isfinite(pitch) && std::isfinite(px) && std::isfinite(py) &&
          std::isfinite(pz)) {
        const double yr = yaw * (kPi / 180.0);
        fwd_x[ks] = std::cos(yr);
        fwd_y[ks] = std::sin(yr);
        pitch_rad[ks] = pitch * (kPi / 180.0);
        const double raw_duck = team_duck ? static_cast<double>(team_duck[idx]) : 0.0;
        const double duck = std::isfinite(raw_duck) ? clamp_val(raw_duck, 0.0, 1.0) : 0.0;
        eye_z[ks] = pz + (64.09 - 18.0 * duck);
        valid_tm[ks] = 1;
      }
    }

    // Precompute wall-attenuated Steam Audio audibility per sound across alive teammates
    std::vector<double> p_heard(static_cast<size_t>(std::max<int32_t>(0, sn_e - sn_s)), 0.0);
    for (int32_t a = sn_s; a < sn_e; ++a) {
      const double sx = static_cast<double>(sound_xyz[3 * a + 0]);
      const double sy = static_cast<double>(sound_xyz[3 * a + 1]);
      const double sz = static_cast<double>(sound_xyz[3 * a + 2]);
      if (!std::isfinite(sx) || !std::isfinite(sy) || !std::isfinite(sz)) continue;
      const double raw_hr = static_cast<double>(sound_half_ranges[a]);
      const double hr = std::isfinite(raw_hr) ? std::max(120.0, raw_hr) : 120.0;
      const double scale = std::max(hr * 0.18, 40.0);
      const int32_t s_node = sound_nodes ? sound_nodes[a] : -1;
      double best_p = 0.0;
      for (int32_t k = 0; k < safe_k_team; ++k) {
        const size_t ks = static_cast<size_t>(k);
        if (!valid_tm[ks] || !team_alive[t * safe_k_team + k]) continue;
        const int64_t base = (t * safe_k_team + k) * 3;
        const double dx = static_cast<double>(team_pos[base + 0]) - sx;
        const double dy = static_cast<double>(team_pos[base + 1]) - sy;
        const double dz = static_cast<double>(team_pos[base + 2]) - sz;
        double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (!std::isfinite(dist)) continue;
        if (use_pvs && s_node >= 0 && s_node < num_nodes) {
          const int32_t u = team_nodes[t * safe_k_team + k];
          if (u >= 0 && u < num_nodes) {
            const bool vis =
                ((pvs_any_bits[static_cast<size_t>(u) * pvs_stride +
                               static_cast<size_t>(s_node >> 6)] >>
                  (s_node & 63)) &
                 1ULL) != 0ULL;
            if (!vis) dist *= safe_atten;
          }
        }
        const double z = clamp_val((hr - dist) / scale, -20.0, 20.0);
        const double p = 1.0 / (1.0 + std::exp(-z));
        if (p > best_p) best_p = p;
      }
      p_heard[static_cast<size_t>(a - sn_s)] = best_p;
    }

    for (int64_t v = 0; v < num_nodes; ++v) {
      const double nx = static_cast<double>(node_coords[3 * v + 0]);
      const double ny = static_cast<double>(node_coords[3 * v + 1]);
      const double nz_floor = static_cast<double>(node_coords[3 * v + 2]);
      if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz_floor)) {
        pot_t[v] = 0.0;
        continue;
      }
      const double nz_eye = nz_floor + 56.0;

      double best_vis_frac = 0.0;
      for (int32_t k = 0; k < safe_k_team && best_vis_frac < 0.999; ++k) {
        const size_t ks = static_cast<size_t>(k);
        if (!valid_tm[ks]) continue;
        const int64_t idx = t * safe_k_team + k;
        const float flash = team_flash[idx];
        if (!team_alive[idx] || (std::isfinite(flash) && flash > 0.5f)) continue;

        // O(1) Dual-Bitset PVS short-circuit (skips wall-occluded nodes in ~0.5 ns!)
        double vis_frac = 1.0;
        if (use_pvs) {
          const int32_t u = team_nodes[idx];
          if (u >= 0 && u < num_nodes) {
            const bool any_vis =
                ((pvs_any_bits[static_cast<size_t>(u) * pvs_stride +
                               static_cast<size_t>(v >> 6)] >>
                  (v & 63)) &
                 1ULL) != 0ULL;
            if (!any_vis) continue;
            if (pvs_frac_u8) {
              vis_frac =
                  static_cast<double>(
                      pvs_frac_u8[static_cast<size_t>(u) * static_cast<size_t>(num_nodes) +
                                  static_cast<size_t>(v)]) *
                  (1.0 / 255.0);
              if (vis_frac <= 0.0) continue;
            }
          }
        }

        const int64_t base = idx * 3;
        const double px = static_cast<double>(team_pos[base + 0]);
        const double py = static_cast<double>(team_pos[base + 1]);
        const double pz = eye_z[ks];
        const double dx = nx - px;
        const double dy = ny - py;
        const double dz = nz_eye - pz;
        const double dist2d = std::hypot(dx, dy);
        if (!std::isfinite(dist2d) || dist2d <= 16.0) continue;
        const double cos_ang = (dx * fwd_x[ks] + dy * fwd_y[ks]) / dist2d;
        if (!std::isfinite(cos_ang) || cos_ang < cos_hfov) continue;

        // Vertical pitch frustum check (critical on de_nuke / de_vertigo!)
        const double target_pitch = -std::atan2(dz, dist2d);
        if (!std::isfinite(target_pitch)) continue;
        if (std::fabs(target_pitch - pitch_rad[ks]) > vfov_rad) {
          if (std::fabs(dz) > dist2d * tan_vfov + 64.0) continue;
        }

        // Volumetric elevated smoke check with HE-grenade hole carving
        bool smoked = false;
        if (sm_s < sm_e) {
          const double seg_len_sq = std::max(dx * dx + dy * dy + dz * dz, 1e-6);
          if (std::isfinite(seg_len_sq)) {
            for (int32_t s_i = sm_s; s_i < sm_e; ++s_i) {
              const double scx = static_cast<double>(smoke_xyz[3 * s_i + 0]);
              const double scy = static_cast<double>(smoke_xyz[3 * s_i + 1]);
              const double scz = static_cast<double>(smoke_xyz[3 * s_i + 2]) + 56.0;
              if (!std::isfinite(scx) || !std::isfinite(scy) || !std::isfinite(scz)) continue;
              const double tt = clamp_val(
                  ((scx - px) * dx + (scy - py) * dy + (scz - pz) * dz) / seg_len_sq, 0.0, 1.0);
              const double cx = px + tt * dx;
              const double cy = py + tt * dy;
              const double cz = pz + tt * dz;
              const double d2 = (cx - scx) * (cx - scx) + (cy - scy) * (cy - scy) +
                                (cz - scz) * (cz - scz);
              if (d2 <= r_smoke_sq) {
                bool he_carved = false;
                for (int32_t h_i = he_s; h_i < he_e; ++h_i) {
                  const double hx = static_cast<double>(he_xyz[3 * h_i + 0]);
                  const double hy = static_cast<double>(he_xyz[3 * h_i + 1]);
                  const double hz = static_cast<double>(he_xyz[3 * h_i + 2]) + 40.0;
                  if (!std::isfinite(hx) || !std::isfinite(hy) || !std::isfinite(hz)) continue;
                  const double hd2 = (cx - hx) * (cx - hx) + (cy - hy) * (cy - hy) +
                                     (cz - hz) * (cz - hz);
                  if (hd2 <= r_he_sq) {
                    he_carved = true;
                    break;
                  }
                }
                if (!he_carved) {
                  smoked = true;
                  break;
                }
              }
            }
          }
        }
        if (!smoked && vis_frac > best_vis_frac) {
          best_vis_frac = vis_frac;
        }
      }

      double val = best_vis_frac * safe_los_pot;
      for (int32_t a = sn_s; a < sn_e; ++a) {
        const double ph = p_heard[static_cast<size_t>(a - sn_s)];
        if (ph < 0.05) continue;
        const double sx = static_cast<double>(sound_xyz[3 * a + 0]);
        const double sy = static_cast<double>(sound_xyz[3 * a + 1]);
        const double sz = static_cast<double>(sound_xyz[3 * a + 2]);
        if (!std::isfinite(sx) || !std::isfinite(sy) || !std::isfinite(sz)) continue;
        const double ddx = nx - sx;
        const double ddy = ny - sy;
        const double ddz = nz_floor - sz;
        const double d2 = ddx * ddx + ddy * ddy + ddz * ddz;
        if (!std::isfinite(d2)) continue;
        const double log_lik = -d2 * inv_2sig2;
        val -= ph * clamp_val(log_lik + 3.0, 0.0, 4.0);
      }
      pot_t[v] = safe_finite(val, 0.0);
    }
  }
}

// 14. OpenMP All-Pairs Geodesic Shortest-Path Matrix D_G(u, v) + Next-Hop Table (for TTC & Steam Audio portals).
EAUDIT_API void e_audit_nav_apsp(
    const int32_t* out_indptr,      // (V + 1,) outgoing CSR
    const int32_t* out_indices,     // (E,)
    const float* out_dists,         // (E,) edge lengths in Hammer units
    int64_t num_nodes,
    float* out_dist_matrix,         // (V, V) geodesic distances
    int32_t* out_next_hop) {        // (V, V) first-step next-hop node (nullable)
  if (num_nodes <= 0 || !out_dist_matrix) return;
  const float kInf = std::numeric_limits<float>::infinity();
  const int32_t max_e =
      (out_indptr && out_indices && out_dists) ? out_indptr[num_nodes] : 0;

#pragma omp parallel for schedule(dynamic, 16) if (num_nodes >= 32)
  for (int64_t src = 0; src < num_nodes; ++src) {
    float* dist = out_dist_matrix + src * num_nodes;
    int32_t* hop = out_next_hop ? (out_next_hop + src * num_nodes) : nullptr;
    for (int64_t v = 0; v < num_nodes; ++v) {
      dist[v] = kInf;
      if (hop) hop[v] = static_cast<int32_t>(src);
    }
    dist[src] = 0.0f;
    if (max_e <= 0) continue;

    using P = std::pair<float, int32_t>;
    std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
    pq.emplace(0.0f, static_cast<int32_t>(src));
    while (!pq.empty()) {
      const auto [d, u] = pq.top();
      pq.pop();
      if (u < 0 || u >= num_nodes) continue;
      if (d > dist[u]) continue;
      int32_t s = 0;
      int32_t e = 0;
      if (!safe_csr_range(out_indptr, u, max_e, s, e)) continue;
      for (int32_t k = s; k < e; ++k) {
        const int32_t nxt = out_indices[k];
        if (nxt < 0 || nxt >= num_nodes || nxt == u) continue;
        const float w = out_dists[k];
        // Reject negative / NaN / Inf weights so Dijkstra can NEVER infinite-loop!
        if (!std::isfinite(w) || w < 0.0f) continue;
        const float nd = d + w;
        if (std::isfinite(nd) && nd < dist[nxt]) {
          dist[nxt] = nd;
          if (hop) {
            hop[nxt] = (u == src) ? nxt : hop[u];
          }
          pq.emplace(nd, nxt);
        }
      }
    }
  }
}

// 15. Non-Reversible 5V Kinetic CTMC Propagation via Exact Jensen Uniformization (ZERO exp/log in SpMV!).
// Propagates `state` of length N_states = 5*V under exp(dt * Q) = e^{-g*dt} sum_{k=0}^P ((g*dt)^k/k!) P^k.
EAUDIT_API void e_audit_kinetic_ctmc_step(
    const int32_t* indptr,          // (N_states + 1,) incoming CSR of uniformized P = I + Q/gamma
    const int32_t* indices,         // (E_lifted,)
    const double* p_weights,        // (E_lifted,) stochastic non-negative weights of P
    const double* state_in,         // (N_states,) current probability vector
    int64_t n_states,
    double gamma_dt,                // gamma * dt (e.g. 1.5)
    int32_t order_p,                // Taylor/Poisson truncation order (e.g. 5)
    double* state_out) {            // (N_states,)
  if (n_states <= 0 || !state_out) return;
  const double unif = 1.0 / static_cast<double>(n_states);
  if (!state_in) {
    std::fill(state_out, state_out + n_states, unif);
    return;
  }

  std::vector<double> cur(static_cast<size_t>(n_states), 0.0);
  double in_sum = 0.0;
  for (int64_t i = 0; i < n_states; ++i) {
    const double v = safe_nonneg(state_in[i]);
    cur[static_cast<size_t>(i)] = v;
    in_sum += v;
  }
  if (!(in_sum > 1e-300) || !std::isfinite(in_sum)) {
    std::fill(cur.begin(), cur.end(), unif);
    in_sum = 1.0;
  } else {
    const double inv_in = 1.0 / in_sum;
    for (int64_t i = 0; i < n_states; ++i) cur[static_cast<size_t>(i)] *= inv_in;
  }

  const double safe_gdt = (std::isfinite(gamma_dt) && gamma_dt > 0.0) ? gamma_dt : 0.0;
  const int32_t max_e = (indptr && indices && p_weights) ? indptr[n_states] : 0;
  const int32_t safe_p =
      (safe_gdt > 0.0 && max_e > 0 && order_p > 0) ? std::min<int32_t>(order_p, 4096) : 0;

  // Compute overflow/underflow-proof normalized Poisson weights w_k proportional to (gdt)^k / k!
  std::vector<double> coeffs(static_cast<size_t>(safe_p) + 1U, 0.0);
  if (safe_p == 0) {
    coeffs[0] = 1.0;
  } else {
    const double log_gdt = std::log(safe_gdt);
    std::vector<double> log_c(static_cast<size_t>(safe_p) + 1U, 0.0);
    double max_lc = 0.0;
    for (int32_t k = 1; k <= safe_p; ++k) {
      const double lc = static_cast<double>(k) * log_gdt - std::lgamma(static_cast<double>(k) + 1.0);
      log_c[static_cast<size_t>(k)] = lc;
      if (lc > max_lc) max_lc = lc;
    }
    for (int32_t k = 0; k <= safe_p; ++k) {
      const double d = log_c[static_cast<size_t>(k)] - max_lc;
      coeffs[static_cast<size_t>(k)] = (d > -745.0) ? std::exp(d) : 0.0;
    }
  }

  for (int64_t i = 0; i < n_states; ++i) {
    state_out[i] = coeffs[0] * cur[static_cast<size_t>(i)];
  }
  std::vector<double> nxt(static_cast<size_t>(n_states), 0.0);
  for (int32_t k = 1; k <= safe_p; ++k) {
    const double ck = coeffs[static_cast<size_t>(k)];
#pragma omp parallel for schedule(static) if (n_states >= 512)
    for (int64_t i = 0; i < n_states; ++i) {
      int32_t s = 0;
      int32_t e = 0;
      double acc = 0.0;
      if (safe_csr_range(indptr, i, max_e, s, e)) {
        for (int32_t idx = s; idx < e; ++idx) {
          const int32_t nbr = indices[idx];
          if (nbr < 0 || nbr >= n_states) continue;
          acc += cur[static_cast<size_t>(nbr)] * safe_nonneg(p_weights[idx]);
        }
      }
      acc = safe_nonneg(acc);
      nxt[static_cast<size_t>(i)] = acc;
      state_out[i] += ck * acc;
    }
    cur.swap(nxt);
  }
  // Renormalize to guarantee exact probability mass == 1.0
  double total = 0.0;
  for (int64_t i = 0; i < n_states; ++i) {
    const double v = safe_nonneg(state_out[i]);
    state_out[i] = v;
    total += v;
  }
  if (total > 1e-300 && std::isfinite(total)) {
    const double inv = 1.0 / total;
    for (int64_t i = 0; i < n_states; ++i) state_out[i] *= inv;
  } else {
    std::fill(state_out, state_out + n_states, unif);
  }
}

// 16. Fused 4-Channel Multi-Modal DMA-Radar Scorer across K = 1 + M candidate enemy trajectories.
// Outputs (K, 4): [0]=occluded_aim, [1]=vuln_hazard_ttc, [2]=asymmetric_clear, [3]=macro_rotation.
EAUDIT_API void e_audit_dma_multimodal_scores(
    const float* player_pos,        // (T, 3)
    const int32_t* player_nodes,    // (T,)
    const float* player_vel_xy,     // (T,) horizontal speed HU/s
    const float* player_yaw_deg,    // (T,)
    const float* player_pitch_deg,  // (T,)
    const float* player_vuln,       // (T,) vulnerability weight kappa(u_t) >= 0 (knife/nade/reload)
    const float* site_affinity,     // (V,) xi(v) in [-1, 1] (+1=Site A, -1=Site B)
    const float* apsp_dist,         // (V, V) geodesic distance matrix D_G or nullptr (Euclidean fallback)
    int64_t num_nodes,
    const float* enemy_trajs_xyz,   // (K, T, 3)
    const int32_t* enemy_trajs_node,// (K, T)
    const uint8_t* occluded_mask,   // (T,)
    int64_t num_candidates,
    int64_t num_steps,
    double side_sign,               // +1.0 for CT (rotate toward T), -1.0 for T (avoid stacked CT)
    double sharpness_deg,
    double* out_scores_4ch) {       // (K, 4)
  if (num_candidates <= 0 || !out_scores_4ch) return;
  if (num_steps <= 0 || !player_pos || !player_nodes || !player_vel_xy || !player_yaw_deg ||
      !player_pitch_deg || !player_vuln || !enemy_trajs_xyz || !enemy_trajs_node ||
      !occluded_mask) {
    std::fill(out_scores_4ch, out_scores_4ch + num_candidates * 4, 0.0);
    return;
  }
  const int64_t safe_v = std::max<int64_t>(0, num_nodes);
  std::vector<double> fwd_x(static_cast<size_t>(num_steps), 0.0);
  std::vector<double> fwd_y(static_cast<size_t>(num_steps), 0.0);
  std::vector<double> fwd_z(static_cast<size_t>(num_steps), 0.0);
  std::vector<uint8_t> valid_step(static_cast<size_t>(num_steps), 0);
  for (int64_t t = 0; t < num_steps; ++t) {
    if (!occluded_mask[t]) continue;
    const double yaw = static_cast<double>(player_yaw_deg[t]);
    const double pitch = static_cast<double>(player_pitch_deg[t]);
    const double px = static_cast<double>(player_pos[3 * t + 0]);
    const double py = static_cast<double>(player_pos[3 * t + 1]);
    const double pz = static_cast<double>(player_pos[3 * t + 2]);
    if (!std::isfinite(yaw) || !std::isfinite(pitch) || !std::isfinite(px) ||
        !std::isfinite(py) || !std::isfinite(pz)) {
      continue;
    }
    const double yr = yaw * (kPi / 180.0);
    const double pr = pitch * (kPi / 180.0);
    const size_t ts = static_cast<size_t>(t);
    fwd_x[ts] = std::cos(pr) * std::cos(yr);
    fwd_y[ts] = std::cos(pr) * std::sin(yr);
    fwd_z[ts] = -std::sin(pr);
    valid_step[ts] = 1;
  }
  const double safe_sharp =
      (std::isfinite(sharpness_deg) && sharpness_deg > 1e-6) ? sharpness_deg : 1e-6;
  const double safe_side = safe_finite(side_sign, 1.0);
  const double inv_2sig2 = 0.5 / (safe_sharp * safe_sharp);
  const double rad_to_deg = 180.0 / kPi;
  constexpr double kRunSpeed = 240.0;
  constexpr double kTau0 = 2.0;

#pragma omp parallel for schedule(static) if (num_candidates * num_steps >= 16384)
  for (int64_t k = 0; k < num_candidates; ++k) {
    const float* traj = enemy_trajs_xyz + k * num_steps * 3;
    const int32_t* enodes = enemy_trajs_node + k * num_steps;
    double s_aim = 0.0;
    double s_vuln = 0.0;
    double s_clear = 0.0;
    double s_rot = 0.0;

    for (int64_t t = 0; t < num_steps; ++t) {
      const size_t ts = static_cast<size_t>(t);
      if (!valid_step[ts]) continue;
      const double ex = static_cast<double>(traj[3 * t + 0]);
      const double ey = static_cast<double>(traj[3 * t + 1]);
      const double ez = static_cast<double>(traj[3 * t + 2]);
      if (!std::isfinite(ex) || !std::isfinite(ey) || !std::isfinite(ez)) continue;
      const double rx = ex - static_cast<double>(player_pos[3 * t + 0]);
      const double ry = ey - static_cast<double>(player_pos[3 * t + 1]);
      const double rz = ez - static_cast<double>(player_pos[3 * t + 2]);
      const double dist = std::max(1.0, std::sqrt(rx * rx + ry * ry + rz * rz));
      if (!std::isfinite(dist)) continue;
      const double cos_a = clamp_val(
          (rx * fwd_x[ts] + ry * fwd_y[ts] + rz * fwd_z[ts]) / dist, -1.0, 1.0);
      const double ang = std::acos(cos_a) * rad_to_deg;
      const double align = std::exp(-(ang * ang) * inv_2sig2);
      s_aim += align / (1.0 + dist / 1500.0);

      // Geodesic Time-to-Contact tau_t = D_G(p_node, e_node) / v_run
      const int32_t pn = player_nodes[t];
      const int32_t en = enodes[t];
      double geo_d = dist;
      if (apsp_dist && safe_v > 0 && pn >= 0 && pn < safe_v && en >= 0 && en < safe_v) {
        const float gd =
            apsp_dist[static_cast<size_t>(pn) * static_cast<size_t>(safe_v) +
                      static_cast<size_t>(en)];
        if (std::isfinite(gd) && gd >= 0.0f) geo_d = static_cast<double>(gd);
      }
      const double ttc = geo_d / kRunSpeed;
      const double prox = std::exp(-ttc / kTau0);

      // Channel 1: Vulnerability-Hazard ("never caught holding knife/nade/reload when enemy is close")
      const double v_t = safe_finite(static_cast<double>(player_vuln[t]), 0.0);
      const double v_prev = (t > 0) ? safe_finite(static_cast<double>(player_vuln[t - 1]), 0.0) : 0.0;
      s_vuln -= v_t * prox;
      if (t > 0 && v_prev > 0.5 && v_t < 0.1) {
        s_vuln += 1.5 * prox;
      }

      // Channel 2: Asymmetric Counter-Strafe / Corner-Clearing Readiness
      const double raw_spd = static_cast<double>(player_vel_xy[t]);
      const double spd = std::isfinite(raw_spd) ? std::max(0.0, raw_spd) : 0.0;
      const double cs_ready = (spd < 80.0) ? 1.0 : 0.0;
      const double wide_align = std::exp(-(ang * ang) / (2.0 * 28.0 * 28.0));
      s_clear += prox * (cs_ready * wide_align - 0.35 * (spd / kRunSpeed) * (1.0 - wide_align));

      // Channel 3: Macro Site-Commitment Rotation Alignment
      if (site_affinity && safe_v > 0 && t + 4 < num_steps && pn >= 0 && pn < safe_v && en >= 0 &&
          en < safe_v) {
        const int32_t pn_fut = player_nodes[t + 4];
        if (pn_fut >= 0 && pn_fut < safe_v) {
          const double xi_now = static_cast<double>(site_affinity[pn]);
          const double xi_fut = static_cast<double>(site_affinity[pn_fut]);
          const double xi_en = static_cast<double>(site_affinity[en]);
          if (std::isfinite(xi_now) && std::isfinite(xi_fut) && std::isfinite(xi_en)) {
            s_rot += safe_side * (xi_fut - xi_now) * (xi_en - xi_now);
          }
        }
      }
    }
    out_scores_4ch[4 * k + 0] = safe_finite(s_aim, 0.0);
    out_scores_4ch[4 * k + 1] = safe_finite(s_vuln, 0.0);
    out_scores_4ch[4 * k + 2] = safe_finite(s_clear, 0.0);
    out_scores_4ch[4 * k + 3] = safe_finite(s_rot, 0.0);
  }
}
