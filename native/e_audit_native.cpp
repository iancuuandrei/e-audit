// Zero-dependency C++20 + OpenMP native engine for Server-Native E-AUDIT.
// Moves EVERY hot loop out of Python:
//   1. Page CUSUM & Ville E-Process + Sparse-Toggle Mixture + e-Shiryaev-Roberts
//   2. NavMesh CSR transition + transpose builder & O(1)-scratch nearest-node search
//   3. Full-round Team-Union Feynman-Kac potential (FOV + ray-sphere smoke + acoustic masking)
//   4. Full-round Twisted Reflected Schrodinger Bridge (Forward-Backward + M-sample OpenMP sampler)
//   5. Fused Occluded Crosshair Alignment scorer across K = 1 + M candidate trajectories
//   6. Vectorized mu-law companding quantizer

#include <algorithm>
#include <cmath>
#include <cstdint>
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
constexpr double kPi = 3.14159265358979323846;

inline double clamp_val(double x, double lo, double hi) {
  return std::max(lo, std::min(hi, x));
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

inline double logsumexp_vec(const double* x, int64_t n) {
  double m = kNegInf;
  for (int64_t i = 0; i < n; ++i) {
    if (x[i] > m) m = x[i];
  }
  if (m <= kNegInf * 0.5) return kNegInf;
  double s = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    s += std::exp(x[i] - m);
  }
  return m + std::log(s);
}

inline void csr_log_step_impl(
    const int32_t* indptr,
    const int32_t* indices,
    const double* log_weights,
    const double* log_state,
    int64_t num_nodes,
    double* out_log_state) {
#pragma omp parallel for schedule(static) if (num_nodes >= 256)
  for (int64_t i = 0; i < num_nodes; ++i) {
    const int32_t start = indptr[i];
    const int32_t end = indptr[i + 1];
    if (start >= end) {
      out_log_state[i] = kNegInf;
      continue;
    }
    double max_v = kNegInf;
    for (int32_t k = start; k < end; ++k) {
      const double v = log_state[indices[k]] + log_weights[k];
      if (v > max_v) max_v = v;
    }
    if (max_v <= kNegInf * 0.5) {
      out_log_state[i] = kNegInf;
      continue;
    }
    double sum_exp = 0.0;
    for (int32_t k = start; k < end; ++k) {
      sum_exp += std::exp((log_state[indices[k]] + log_weights[k]) - max_v);
    }
    out_log_state[i] = max_v + std::log(sum_exp);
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

// 2. Parallel Ville E-Process max log-wealth over shape (B, T).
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
#pragma omp parallel for schedule(static) if (batch_size >= 16)
  for (int64_t b = 0; b < batch_size; ++b) {
    const double* row = round_e + b * num_rounds;
    std::vector<double> comp_log(static_cast<size_t>(num_components));
    for (int32_t k = 0; k < num_components; ++k) {
      comp_log[static_cast<size_t>(k)] = log_weights[k];
    }
    double max_mix = 0.0;
    double sr_curr = 0.0;
    double max_sr = 0.0;

    for (int64_t r = 0; r < num_rounds; ++r) {
      const double er = std::max(row[r], 0.0);
      sr_curr = (sr_curr + 1.0) * er;
      if (sr_curr > max_sr) max_sr = sr_curr;

      double m = kNegInf;
      for (int32_t k = 0; k < num_components; ++k) {
        const double rho = toggle_rhos[k];
        const double step_e = std::max(1e-12, (1.0 - rho) + rho * er);
        comp_log[static_cast<size_t>(k)] += std::log(step_e);
        if (comp_log[static_cast<size_t>(k)] > m) m = comp_log[static_cast<size_t>(k)];
      }
      double s = 0.0;
      for (int32_t k = 0; k < num_components; ++k) {
        s += std::exp(comp_log[static_cast<size_t>(k)] - m);
      }
      const double cur_mix = m + std::log(s);
      if (cur_mix > max_mix) max_mix = cur_mix;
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
  std::vector<double> raw_w(static_cast<size_t>(num_edges), 0.0);
  std::vector<double> out_sum(static_cast<size_t>(num_nodes), 0.0);
  std::vector<int32_t> counts(static_cast<size_t>(num_nodes), 0);

  for (int64_t i = 0; i < num_nodes; ++i) {
    const int32_t s = indptr[i];
    const int32_t e = indptr[i + 1];
    for (int32_t k = s; k < e; ++k) {
      const int32_t j = indices[k];
      const double w =
          (j == i) ? stay_prob
                   : (1.0 - stay_prob) * std::exp(-static_cast<double>(edge_dists[k]) / step_scale_units);
      const double safe_w = std::max(w, 1e-12);
      raw_w[static_cast<size_t>(k)] = safe_w;
      out_sum[static_cast<size_t>(j)] += safe_w;
      counts[static_cast<size_t>(j)] += 1;
    }
  }

  for (int64_t k = 0; k < num_edges; ++k) {
    const int32_t j = indices[k];
    out_fwd_log_w[k] = std::log(raw_w[static_cast<size_t>(k)] / std::max(out_sum[static_cast<size_t>(j)], 1e-12));
  }

  out_bwd_indptr[0] = 0;
  for (int64_t j = 0; j < num_nodes; ++j) {
    out_bwd_indptr[j + 1] = out_bwd_indptr[j] + counts[static_cast<size_t>(j)];
  }
  std::vector<int32_t> cursor(out_bwd_indptr, out_bwd_indptr + num_nodes);
  for (int64_t i = 0; i < num_nodes; ++i) {
    const int32_t s = indptr[i];
    const int32_t e = indptr[i + 1];
    for (int32_t k = s; k < e; ++k) {
      const int32_t j = indices[k];
      const int32_t pos = cursor[static_cast<size_t>(j)]++;
      out_bwd_indices[pos] = static_cast<int32_t>(i);
      out_bwd_log_w[pos] = out_fwd_log_w[k];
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
#pragma omp parallel for schedule(static) if (num_queries >= 32)
  for (int64_t q = 0; q < num_queries; ++q) {
    const float qx = queries_xyz[3 * q + 0];
    const float qy = queries_xyz[3 * q + 1];
    const float qz = queries_xyz[3 * q + 2];
    float best_d2 = 1e30f;
    int32_t best_idx = 0;
    for (int64_t v = 0; v < num_nodes; ++v) {
      const float dx = qx - node_coords_xyz[3 * v + 0];
      const float dy = qy - node_coords_xyz[3 * v + 1];
      const float dz = qz - node_coords_xyz[3 * v + 2];
      const float d2 = dx * dx + dy * dy + dz * dz;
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
  const double cos_half_fov = std::cos(half_fov_deg * (kPi / 180.0));
  const double r_smoke_sq = smoke_radius * smoke_radius;
  const double inv_2sig2 = 0.5 / (acoustic_sigma * acoustic_sigma);

#pragma omp parallel for schedule(static) if (num_steps * num_nodes >= 1024)
  for (int64_t t = 0; t < num_steps; ++t) {
    double* pot_t = out_potentials + t * num_nodes;
    const int32_t sm_s = smoke_offsets[t];
    const int32_t sm_e = smoke_offsets[t + 1];
    const int32_t sn_s = sound_offsets[t];
    const int32_t sn_e = sound_offsets[t + 1];

    // Precompute per-teammate forward unit vectors (dynamic size — safe even if k_team > 10!)
    const size_t kt = static_cast<size_t>(std::max<int32_t>(0, k_team));
    std::vector<double> fwd_x(kt, 0.0), fwd_y(kt, 0.0);
    for (int32_t k = 0; k < k_team; ++k) {
      const double yaw_rad = static_cast<double>(team_yaws_deg[t * k_team + k]) * (kPi / 180.0);
      fwd_x[static_cast<size_t>(k)] = std::cos(yaw_rad);
      fwd_y[static_cast<size_t>(k)] = std::sin(yaw_rad);
    }

    // Precompute max audibility prob per sound at step t across alive teammates
    std::vector<double> p_heard(static_cast<size_t>(std::max(0, sn_e - sn_s)), 0.0);
    for (int32_t a = sn_s; a < sn_e; ++a) {
      const double sx = sound_xyz[3 * a + 0];
      const double sy = sound_xyz[3 * a + 1];
      const double sz = sound_xyz[3 * a + 2];
      const double hr = std::max(120.0, static_cast<double>(sound_half_ranges[a]));
      const double scale = std::max(hr * 0.18, 40.0);
      double best_p = 0.0;
      for (int32_t k = 0; k < k_team; ++k) {
        if (!team_alive[t * k_team + k]) continue;
        const int64_t base = (t * k_team + k) * 3;
        const double dx = team_pos[base + 0] - sx;
        const double dy = team_pos[base + 1] - sy;
        const double dz = team_pos[base + 2] - sz;
        const double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
        const double z = clamp_val((hr - dist) / scale, -20.0, 20.0);
        const double p = 1.0 / (1.0 + std::exp(-z));
        if (p > best_p) best_p = p;
      }
      p_heard[static_cast<size_t>(a - sn_s)] = best_p;
    }

    for (int64_t v = 0; v < num_nodes; ++v) {
      const double nx = node_coords[3 * v + 0];
      const double ny = node_coords[3 * v + 1];
      const double nz = node_coords[3 * v + 2];

      bool clear = false;
      for (int32_t k = 0; k < k_team && !clear; ++k) {
        if (!team_alive[t * k_team + k] || team_flash[t * k_team + k] > 0.5f) continue;
        const int64_t base = (t * k_team + k) * 3;
        const double px = team_pos[base + 0];
        const double py = team_pos[base + 1];
        const double pz = team_pos[base + 2];
        const double dx = nx - px;
        const double dy = ny - py;
        const double dz = nz - pz;
        const double hdist = std::hypot(dx, dy);
        if (hdist <= 16.0) continue;
        const double cos_ang = (dx * fwd_x[k] + dy * fwd_y[k]) / hdist;
        if (cos_ang < cos_half_fov) continue;

        bool smoked = false;
        const double seg_len_sq = std::max(dx * dx + dy * dy + dz * dz, 1e-6);
        for (int32_t s = sm_s; s < sm_e; ++s) {
          const double scx = smoke_xyz[3 * s + 0];
          const double scy = smoke_xyz[3 * s + 1];
          const double scz = smoke_xyz[3 * s + 2];
          const double proj = clamp_val(((scx - px) * dx + (scy - py) * dy + (scz - pz) * dz) / seg_len_sq, 0.0, 1.0);
          const double cx = px + proj * dx - scx;
          const double cy = py + proj * dy - scy;
          const double cz = pz + proj * dz - scz;
          if (cx * cx + cy * cy + cz * cz <= r_smoke_sq) {
            smoked = true;
            break;
          }
        }
        if (!smoked) clear = true;
      }

      double val = clear ? los_killing_potential : 0.0;
      for (int32_t a = sn_s; a < sn_e; ++a) {
        const double ph = p_heard[static_cast<size_t>(a - sn_s)];
        if (ph < 0.05) continue;
        const double dx = nx - sound_xyz[3 * a + 0];
        const double dy = ny - sound_xyz[3 * a + 1];
        const double dz = nz - sound_xyz[3 * a + 2];
        const double d2 = dx * dx + dy * dy + dz * dz;
        const double attract = clamp_val(-d2 * inv_2sig2 + 3.0, 0.0, 4.0);
        val -= ph * attract;
      }
      pot_t[v] = val;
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
  const size_t tv = static_cast<size_t>(num_steps * num_nodes);
  std::vector<double> log_alpha(tv, kNegInf);
  std::vector<double> log_beta(tv, 0.0);
  std::vector<double> scratch(static_cast<size_t>(num_nodes), kNegInf);

  // t = 0
  if (pin_nodes && pin_nodes[0] >= 0) {
    log_alpha[static_cast<size_t>(pin_nodes[0])] = 0.0;
  } else {
    const double unif = -std::log(static_cast<double>(num_nodes));
    for (int64_t v = 0; v < num_nodes; ++v) {
      const double base = prior_log_p ? prior_log_p[v] : unif;
      log_alpha[static_cast<size_t>(v)] = base - potentials[v];
    }
    const double z0 = logsumexp_vec(log_alpha.data(), num_nodes);
    for (int64_t v = 0; v < num_nodes; ++v) log_alpha[static_cast<size_t>(v)] -= z0;
  }

  // Forward pass
  for (int64_t t = 1; t < num_steps; ++t) {
    double* prev_a = log_alpha.data() + (t - 1) * num_nodes;
    double* cur_a = log_alpha.data() + t * num_nodes;
    csr_log_step_impl(fwd_indptr, fwd_indices, fwd_log_w, prev_a, num_nodes, scratch.data());
    if (pin_nodes && pin_nodes[t] >= 0) {
      std::fill(cur_a, cur_a + num_nodes, kNegInf);
      cur_a[pin_nodes[t]] = 0.0;
    } else {
      const double* pot_t = potentials + t * num_nodes;
      for (int64_t v = 0; v < num_nodes; ++v) cur_a[v] = scratch[static_cast<size_t>(v)] - pot_t[v];
      const double z = logsumexp_vec(cur_a, num_nodes);
      if (z <= kNegInf * 0.5) {
        const double zp = logsumexp_vec(scratch.data(), num_nodes);
        for (int64_t v = 0; v < num_nodes; ++v) cur_a[v] = scratch[static_cast<size_t>(v)] - zp;
      } else {
        for (int64_t v = 0; v < num_nodes; ++v) cur_a[v] -= z;
      }
    }
  }

  // Backward pass
  if (pin_nodes && pin_nodes[num_steps - 1] >= 0) {
    double* b_last = log_beta.data() + (num_steps - 1) * num_nodes;
    std::fill(b_last, b_last + num_nodes, kNegInf);
    b_last[pin_nodes[num_steps - 1]] = 0.0;
  }
  for (int64_t t = num_steps - 2; t >= 0; --t) {
    const double* next_b = log_beta.data() + (t + 1) * num_nodes;
    const double* next_pot = potentials + (t + 1) * num_nodes;
    if (pin_nodes && pin_nodes[t + 1] >= 0) {
      std::fill(scratch.begin(), scratch.end(), kNegInf);
      const int32_t p_idx = pin_nodes[t + 1];
      scratch[static_cast<size_t>(p_idx)] = next_b[p_idx];
    } else {
      for (int64_t v = 0; v < num_nodes; ++v) scratch[static_cast<size_t>(v)] = next_b[v] - next_pot[v];
    }
    double* cur_b = log_beta.data() + t * num_nodes;
    csr_log_step_impl(bwd_indptr, bwd_indices, bwd_log_w, scratch.data(), num_nodes, cur_b);
    double b_max = kNegInf;
    for (int64_t v = 0; v < num_nodes; ++v) {
      if (cur_b[v] > b_max) b_max = cur_b[v];
    }
    if (b_max > kNegInf * 0.5) {
      for (int64_t v = 0; v < num_nodes; ++v) cur_b[v] -= b_max;
    } else {
      std::fill(cur_b, cur_b + num_nodes, 0.0);
    }
  }

  // Compute terminal CDF from smoothed gamma_{T-1} (and optionally write full out_log_gamma)
  std::vector<double> last_cdf(static_cast<size_t>(num_nodes), 0.0);
  for (int64_t t = 0; t < num_steps; ++t) {
    if (!out_log_gamma && t != num_steps - 1) continue;
    const double* a_t = log_alpha.data() + t * num_nodes;
    const double* b_t = log_beta.data() + t * num_nodes;
    for (int64_t v = 0; v < num_nodes; ++v) scratch[static_cast<size_t>(v)] = a_t[v] + b_t[v];
    const double z = logsumexp_vec(scratch.data(), num_nodes);
    if (out_log_gamma) {
      double* g_t = out_log_gamma + t * num_nodes;
      if (z > kNegInf * 0.5) {
        for (int64_t v = 0; v < num_nodes; ++v) g_t[v] = scratch[static_cast<size_t>(v)] - z;
      } else {
        std::copy(a_t, a_t + num_nodes, g_t);
      }
    }
    if (t == num_steps - 1) {
      double acc = 0.0;
      for (int64_t v = 0; v < num_nodes; ++v) {
        const double lv = (z > kNegInf * 0.5) ? (scratch[static_cast<size_t>(v)] - z) : a_t[v];
        acc += std::exp(lv);
        last_cdf[static_cast<size_t>(v)] = acc;
      }
      if (acc > 0.0) {
        for (int64_t v = 0; v < num_nodes; ++v) last_cdf[static_cast<size_t>(v)] /= acc;
      }
    }
  }

  // Parallel OpenMP exact backward ancestral sampling across all M trajectories!
#pragma omp parallel for schedule(static) if (num_samples >= 8)
  for (int64_t m = 0; m < num_samples; ++m) {
    uint64_t rng = seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(m + 1));
    int32_t* traj = out_node_trajs + m * num_steps;

    const double u_last = rand_uniform01(rng);
    auto it = std::lower_bound(last_cdf.begin(), last_cdf.end(), u_last);
    int32_t cur = static_cast<int32_t>(
        std::min<int64_t>(num_nodes - 1, static_cast<int64_t>(it - last_cdf.begin())));
    traj[num_steps - 1] = cur;

    std::vector<double> local_w;
    for (int64_t t = num_steps - 2; t >= 0; --t) {
      const double* la_t = log_alpha.data() + t * num_nodes;
      const int32_t s = fwd_indptr[cur];
      const int32_t e = fwd_indptr[cur + 1];
      const int32_t deg = e - s;
      if (deg <= 1) {
        cur = (deg == 1) ? fwd_indices[s] : cur;
        traj[t] = cur;
        continue;
      }
      local_w.resize(static_cast<size_t>(deg));
      double max_lp = kNegInf;
      for (int32_t k = 0; k < deg; ++k) {
        const double lp = la_t[fwd_indices[s + k]] + fwd_log_w[s + k];
        local_w[static_cast<size_t>(k)] = lp;
        if (lp > max_lp) max_lp = lp;
      }
      if (max_lp <= kNegInf * 0.5) {
        traj[t] = cur;
        continue;
      }
      double sum_p = 0.0;
      for (int32_t k = 0; k < deg; ++k) {
        sum_p += std::exp(local_w[static_cast<size_t>(k)] - max_lp);
        local_w[static_cast<size_t>(k)] = sum_p;
      }
      const double u = rand_uniform01(rng) * sum_p;
      int32_t chosen = deg - 1;
      for (int32_t k = 0; k < deg; ++k) {
        if (local_w[static_cast<size_t>(k)] >= u) {
          chosen = k;
          break;
        }
      }
      cur = fwd_indices[s + chosen];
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
  std::vector<double> fwd_x(static_cast<size_t>(num_steps));
  std::vector<double> fwd_y(static_cast<size_t>(num_steps));
  std::vector<double> fwd_z(static_cast<size_t>(num_steps));
  for (int64_t t = 0; t < num_steps; ++t) {
    if (!occluded_mask[t]) continue;
    const double yr = static_cast<double>(player_yaw_deg[t]) * (kPi / 180.0);
    const double pr = static_cast<double>(player_pitch_deg[t]) * (kPi / 180.0);
    fwd_x[static_cast<size_t>(t)] = std::cos(pr) * std::cos(yr);
    fwd_y[static_cast<size_t>(t)] = std::cos(pr) * std::sin(yr);
    fwd_z[static_cast<size_t>(t)] = -std::sin(pr);
  }
  const double inv_2sig2 = 0.5 / (sharpness_deg * sharpness_deg);
  const double rad_to_deg = 180.0 / kPi;

#pragma omp parallel for schedule(static) if (num_candidates * num_steps >= 32768)
  for (int64_t k = 0; k < num_candidates; ++k) {
    const float* traj = enemy_trajs + k * num_steps * 3;
    double score = 0.0;
    for (int64_t t = 0; t < num_steps; ++t) {
      if (!occluded_mask[t]) continue;
      const double rx = static_cast<double>(traj[3 * t + 0] - player_pos[3 * t + 0]);
      const double ry = static_cast<double>(traj[3 * t + 1] - player_pos[3 * t + 1]);
      const double rz = static_cast<double>(traj[3 * t + 2] - player_pos[3 * t + 2]);
      if (!std::isfinite(rx) || !std::isfinite(ry) || !std::isfinite(rz)) continue;
      const double dist = std::max(1.0, std::sqrt(rx * rx + ry * ry + rz * rz));
      const double cos_a = clamp_val(
          (rx * fwd_x[static_cast<size_t>(t)] + ry * fwd_y[static_cast<size_t>(t)] +
           rz * fwd_z[static_cast<size_t>(t)]) /
              dist,
          -1.0,
          1.0);
      const double ang = std::acos(cos_a) * rad_to_deg;
      const double align = std::exp(-(ang * ang) * inv_2sig2);
      score += align / (1.0 + dist / 1500.0);
    }
    out_scores[k] = score;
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
  if (num_steps <= 0 || num_nodes <= 0 || num_samples <= 0) {
    if (out_log_z) *out_log_z = 0.0;
    return;
  }
  const size_t tv = static_cast<size_t>(num_steps * num_nodes);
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
      const double pv = std::isfinite(pt[v]) ? pt[v] : 0.0;
      if (pv < mn) mn = pv;
    }
    if (!std::isfinite(mn)) mn = 0.0;
    pot_min[static_cast<size_t>(t)] = mn;
    for (int64_t v = 0; v < num_nodes; ++v) {
      const double pv = std::isfinite(pt[v]) ? pt[v] : 0.0;
      const double dv = pv - mn;
      psit[v] = (dv > 60.0) ? 0.0 : std::exp(-dv);
    }
  }

  // t = 0 initialization
  double log_z_total = 0.0;
  {
    double* a0 = alpha.data();
    const double* psi0 = psi.data();
    const double unif = 1.0 / static_cast<double>(num_nodes);
    double sum0 = 0.0;
    const int32_t pin0 = pin_nodes ? pin_nodes[0] : -1;
    if (pin0 >= 0 && pin0 < num_nodes) {
      a0[pin0] = 1.0;
      sum0 = 1.0;
      log_z_total -= potentials[pin0];
    } else {
      for (int64_t v = 0; v < num_nodes; ++v) {
        const double p0 = prior_prob ? prior_prob[v] : unif;
        const double val = p0 * psi0[v];
        a0[v] = val;
        sum0 += val;
      }
      if (sum0 <= 1e-300) {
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
      const int32_t s = fwd_indptr[pin];
      const int32_t e = fwd_indptr[pin + 1];
      for (int32_t k = s; k < e; ++k) {
        s_pin += a_prev[fwd_indices[k]] * fwd_w[k];
      }
      a_cur[pin] = 1.0;
      log_z_total += std::log(std::max(s_pin, 1e-300)) - potentials[t * num_nodes + pin];
      continue;
    }

    double sum_t = 0.0;
#pragma omp parallel for reduction(+ : sum_t) schedule(static) if (num_nodes >= 16384)
    for (int64_t i = 0; i < num_nodes; ++i) {
      const int32_t s = fwd_indptr[i];
      const int32_t e = fwd_indptr[i + 1];
      double acc = 0.0;
      for (int32_t k = s; k < e; ++k) {
        acc += a_prev[fwd_indices[k]] * fwd_w[k];
      }
      const double val = acc * psi_t[i];
      a_cur[i] = val;
      sum_t += val;
    }

    if (!(sum_t > 1e-300) || !std::isfinite(sum_t)) {
      const double unif = 1.0 / static_cast<double>(num_nodes);
      for (int64_t i = 0; i < num_nodes; ++i) a_cur[i] = unif;
      log_z_total -= pot_min[static_cast<size_t>(t)];
    } else {
      const double inv = 1.0 / sum_t;
      for (int64_t i = 0; i < num_nodes; ++i) a_cur[i] *= inv;
      log_z_total += std::log(sum_t) - pot_min[static_cast<size_t>(t)];
    }
  }
  if (out_log_z) *out_log_z = log_z_total;

  // Backward Rabiner-scaled linear pass (only when causal_only == 0)
  std::vector<double> gamma;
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
          b_psi[static_cast<size_t>(v)] = beta_next[static_cast<size_t>(v)] * psi_next[v];
        }
      }
      double sum_b = 0.0;
#pragma omp parallel for reduction(+ : sum_b) schedule(static) if (num_nodes >= 16384)
      for (int64_t j = 0; j < num_nodes; ++j) {
        const int32_t s = bwd_indptr[j];
        const int32_t e = bwd_indptr[j + 1];
        double acc = 0.0;
        for (int32_t k = s; k < e; ++k) {
          acc += bwd_w[k] * b_psi[static_cast<size_t>(bwd_indices[k])];
        }
        beta_cur[static_cast<size_t>(j)] = acc;
        sum_b += acc;
      }
      if (sum_b > 1e-300) {
        const double inv = 1.0 / sum_b;
        for (int64_t j = 0; j < num_nodes; ++j) beta_cur[static_cast<size_t>(j)] *= inv;
      } else {
        std::fill(beta_cur.begin(), beta_cur.end(), 1.0 / static_cast<double>(num_nodes));
      }
      if (out_gamma) {
        const double* a_t = alpha.data() + t * num_nodes;
        double* g_t = out_gamma + t * num_nodes;
        double sg = 0.0;
        for (int64_t v = 0; v < num_nodes; ++v) {
          const double gv = a_t[v] * beta_cur[static_cast<size_t>(v)];
          g_t[v] = gv;
          sg += gv;
        }
        if (sg > 1e-300) {
          const double invg = 1.0 / sg;
          for (int64_t v = 0; v < num_nodes; ++v) g_t[v] *= invg;
        }
      }
      beta_next.swap(beta_cur);
    }
  }

  // Exact M-sample trajectory generation (ZERO exp() calls!)
  if (causal_only) {
    // Causal collider-free forward filtering: sample independently at each t from alpha[t]
    // (preserves exact marginal b_t^filt(W_t | O_{<=t}) with zero future-pin collider leakage!)
    // Precompute per-step CDFs once
    std::vector<double> cdfs(tv, 0.0);
#pragma omp parallel for schedule(static) if (num_steps >= 8)
    for (int64_t t = 0; t < num_steps; ++t) {
      const double* at = alpha.data() + t * num_nodes;
      double* ct = cdfs.data() + t * num_nodes;
      double acc = 0.0;
      for (int64_t v = 0; v < num_nodes; ++v) {
        acc += at[v];
        ct[v] = acc;
      }
      if (acc > 0.0) {
        const double inv = 1.0 / acc;
        for (int64_t v = 0; v < num_nodes; ++v) ct[v] *= inv;
      }
    }
    // Draw coherent forward Markov counterfactual trajectories from causal alpha (forward ancestral!)
    // At t = 0 sample from alpha_0; for t >= 1 sample x_t from P(x_t | x_{t-1}) * psi_t(x_t) (exact causal prior!).
#pragma omp parallel for schedule(static) if (num_samples >= 128)
    for (int64_t m = 0; m < num_samples; ++m) {
      uint64_t rng = seed + 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(m + 1);
      int32_t* traj = out_trajs + m * num_steps;
      const double* cdf0 = cdfs.data();
      const double u0 = rand_uniform01(rng);
      int32_t cur = static_cast<int32_t>(
          std::lower_bound(cdf0, cdf0 + num_nodes, u0) - cdf0);
      if (cur >= num_nodes) cur = static_cast<int32_t>(num_nodes - 1);
      traj[0] = cur;
      std::vector<double> w_buf;
      for (int64_t t = 1; t < num_steps; ++t) {
        const int32_t pin = pin_nodes ? pin_nodes[t] : -1;
        if (pin >= 0 && pin < num_nodes) {
          cur = pin;
          traj[t] = cur;
          continue;
        }
        const int32_t s = bwd_indptr[cur];
        const int32_t e = bwd_indptr[cur + 1];
        const int32_t deg = e - s;
        if (deg <= 0) {
          traj[t] = cur;
          continue;
        }
        w_buf.resize(static_cast<size_t>(deg));
        const double* psi_t = psi.data() + t * num_nodes;
        double sw = 0.0;
        for (int32_t k = 0; k < deg; ++k) {
          const int32_t nxt = bwd_indices[s + k];
          sw += bwd_w[s + k] * psi_t[nxt];
          w_buf[static_cast<size_t>(k)] = sw;
        }
        if (sw <= 1e-300) {
          // Resample from filtered posterior alpha[t] if particle hit a killed dead-end
          const double* cdft = cdfs.data() + t * num_nodes;
          const double ut = rand_uniform01(rng);
          cur = static_cast<int32_t>(
              std::lower_bound(cdft, cdft + num_nodes, ut) - cdft);
          if (cur >= num_nodes) cur = static_cast<int32_t>(num_nodes - 1);
        } else {
          const double ut = rand_uniform01(rng) * sw;
          int32_t chosen = deg - 1;
          for (int32_t k = 0; k < deg; ++k) {
            if (w_buf[static_cast<size_t>(k)] >= ut) {
              chosen = k;
              break;
            }
          }
          cur = bwd_indices[s + chosen];
        }
        traj[t] = cur;
      }
    }
  } else {
    // Exact Smoothed Bridge backward ancestral sampling: P(X_t = j | X_{t+1} = i) propto alpha_t(j) * P(i | j)
    std::vector<double> cdf_last(static_cast<size_t>(num_nodes), 0.0);
    {
      const double* a_last = alpha.data() + (num_steps - 1) * num_nodes;
      double acc = 0.0;
      for (int64_t v = 0; v < num_nodes; ++v) {
        acc += a_last[v];
        cdf_last[static_cast<size_t>(v)] = acc;
      }
      if (acc > 0.0) {
        const double inv = 1.0 / acc;
        for (int64_t v = 0; v < num_nodes; ++v) cdf_last[static_cast<size_t>(v)] *= inv;
      }
    }

#pragma omp parallel for schedule(static) if (num_samples >= 128)
    for (int64_t m = 0; m < num_samples; ++m) {
      uint64_t rng = seed + 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(m + 1);
      int32_t* traj = out_trajs + m * num_steps;
      const double u_last = rand_uniform01(rng);
      int32_t cur = static_cast<int32_t>(
          std::lower_bound(cdf_last.begin(), cdf_last.end(), u_last) - cdf_last.begin());
      if (cur >= num_nodes) cur = static_cast<int32_t>(num_nodes - 1);
      traj[num_steps - 1] = cur;

      std::vector<double> w_buf;
      for (int64_t t = num_steps - 2; t >= 0; --t) {
        const int32_t s = fwd_indptr[cur];
        const int32_t e = fwd_indptr[cur + 1];
        const int32_t deg = e - s;
        if (deg <= 0) {
          traj[t] = cur;
          continue;
        }
        w_buf.resize(static_cast<size_t>(deg));
        const double* a_t = alpha.data() + t * num_nodes;
        double sw = 0.0;
        for (int32_t k = 0; k < deg; ++k) {
          sw += a_t[fwd_indices[s + k]] * fwd_w[s + k];
          w_buf[static_cast<size_t>(k)] = sw;
        }
        if (sw <= 1e-300) {
          traj[t] = cur;
          continue;
        }
        const double u = rand_uniform01(rng) * sw;
        int32_t chosen = deg - 1;
        for (int32_t k = 0; k < deg; ++k) {
          if (w_buf[static_cast<size_t>(k)] >= u) {
            chosen = k;
            break;
          }
        }
        cur = fwd_indices[s + chosen];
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
  if (n < 1 || n > 5) return;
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
    double max_lw = kNegInf;
    for (int32_t k = 0; k < n_perms; ++k) {
      double lw = 0.0;
      for (int32_t i = 0; i < n; ++i) {
        lw += mat[i * n + perms[k][i]];
      }
      log_w[k] = lw;
      if (lw > max_lw) max_lw = lw;
    }
    double sum_w = 0.0;
    double w[120];
    for (int32_t k = 0; k < n_perms; ++k) {
      w[k] = std::exp(log_w[k] - max_lw);
      sum_w += w[k];
    }
    const double inv = (sum_w > 1e-300) ? (1.0 / sum_w) : (1.0 / static_cast<double>(n_perms));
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
  const double cos_hfov = std::cos(half_hfov_deg * (kPi / 180.0));
  const double tan_vfov = std::tan(half_vfov_deg * (kPi / 180.0));
  const double r_smoke_sq = smoke_radius * smoke_radius;
  const double r_he_sq = he_hole_radius * he_hole_radius;
  const double inv_2sig2 = 0.5 / (acoustic_sigma * acoustic_sigma);

#pragma omp parallel for schedule(static) if (num_steps * num_nodes >= 1024)
  for (int64_t t = 0; t < num_steps; ++t) {
    double* pot_t = out_potentials + t * num_nodes;
    const int32_t sm_s = smoke_offsets[t];
    const int32_t sm_e = smoke_offsets[t + 1];
    const int32_t he_s = he_offsets ? he_offsets[t] : 0;
    const int32_t he_e = he_offsets ? he_offsets[t + 1] : 0;
    const int32_t sn_s = sound_offsets[t];
    const int32_t sn_e = sound_offsets[t + 1];

    const size_t kt = static_cast<size_t>(std::max<int32_t>(0, k_team));
    std::vector<double> fwd_x(kt, 0.0), fwd_y(kt, 0.0), pitch_rad(kt, 0.0), eye_z(kt, 0.0);
    for (int32_t k = 0; k < k_team; ++k) {
      const double yr = static_cast<double>(team_yaws_deg[t * k_team + k]) * (kPi / 180.0);
      const size_t ks = static_cast<size_t>(k);
      fwd_x[ks] = std::cos(yr);
      fwd_y[ks] = std::sin(yr);
      pitch_rad[ks] = static_cast<double>(team_pitches_deg[t * k_team + k]) * (kPi / 180.0);
      const double duck = team_duck
                              ? clamp_val(static_cast<double>(team_duck[t * k_team + k]), 0.0, 1.0)
                              : 0.0;
      eye_z[ks] = static_cast<double>(team_pos[(t * k_team + k) * 3 + 2]) + (64.09 - 18.0 * duck);
    }

    // Precompute wall-attenuated Steam Audio audibility per sound across alive teammates
    std::vector<double> p_heard(static_cast<size_t>(std::max(0, sn_e - sn_s)), 0.0);
    for (int32_t a = sn_s; a < sn_e; ++a) {
      const double sx = sound_xyz[3 * a + 0];
      const double sy = sound_xyz[3 * a + 1];
      const double sz = sound_xyz[3 * a + 2];
      const double hr = std::max(120.0, static_cast<double>(sound_half_ranges[a]));
      const double scale = std::max(hr * 0.18, 40.0);
      const int32_t s_node = sound_nodes ? sound_nodes[a] : -1;
      double best_p = 0.0;
      for (int32_t k = 0; k < k_team; ++k) {
        if (!team_alive[t * k_team + k]) continue;
        const int64_t base = (t * k_team + k) * 3;
        const double dx = team_pos[base + 0] - sx;
        const double dy = team_pos[base + 1] - sy;
        const double dz = team_pos[base + 2] - sz;
        double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (pvs_any_bits && s_node >= 0 && s_node < num_nodes) {
          const int32_t u = team_nodes[t * k_team + k];
          if (u >= 0 && u < num_nodes) {
            const bool vis = ((pvs_any_bits[static_cast<size_t>(u) * pvs_words + (s_node >> 6)] >>
                               (s_node & 63)) &
                              1ULL) != 0ULL;
            if (!vis) dist *= wall_audio_atten;
          }
        }
        const double z = clamp_val((hr - dist) / scale, -20.0, 20.0);
        const double p = 1.0 / (1.0 + std::exp(-z));
        if (p > best_p) best_p = p;
      }
      p_heard[static_cast<size_t>(a - sn_s)] = best_p;
    }

    for (int64_t v = 0; v < num_nodes; ++v) {
      const double nx = node_coords[3 * v + 0];
      const double ny = node_coords[3 * v + 1];
      const double nz_eye = static_cast<double>(node_coords[3 * v + 2]) + 56.0;

      double best_vis_frac = 0.0;
      for (int32_t k = 0; k < k_team && best_vis_frac < 0.999; ++k) {
        if (!team_alive[t * k_team + k] || team_flash[t * k_team + k] > 0.5f) continue;

        // O(1) Dual-Bitset PVS short-circuit (skips wall-occluded nodes in ~0.5 ns!)
        double vis_frac = 1.0;
        if (pvs_any_bits) {
          const int32_t u = team_nodes[t * k_team + k];
          if (u >= 0 && u < num_nodes) {
            const bool any_vis =
                ((pvs_any_bits[static_cast<size_t>(u) * pvs_words + (v >> 6)] >> (v & 63)) &
                 1ULL) != 0ULL;
            if (!any_vis) continue;
            if (pvs_frac_u8) {
              vis_frac = static_cast<double>(pvs_frac_u8[static_cast<size_t>(u) * num_nodes + v]) *
                         (1.0 / 255.0);
              if (vis_frac <= 0.0) continue;
            }
          }
        }

        const int64_t base = (t * k_team + k) * 3;
        const double px = team_pos[base + 0];
        const double py = team_pos[base + 1];
        const double pz = eye_z[k];
        const double dx = nx - px;
        const double dy = ny - py;
        const double dz = nz_eye - pz;
        const double dist2d = std::hypot(dx, dy);
        if (dist2d <= 16.0) continue;
        const double cos_ang = (dx * fwd_x[k] + dy * fwd_y[k]) / dist2d;
        if (cos_ang < cos_hfov) continue;

        // Vertical pitch frustum check (critical on de_nuke / de_vertigo!)
        // Source 2 pitch: negative = looking up, positive = looking down
        const double target_pitch = -std::atan2(dz, dist2d);
        if (std::fabs(target_pitch - pitch_rad[k]) > (half_vfov_deg * (kPi / 180.0))) {
          if (std::fabs(dz) > dist2d * tan_vfov + 64.0) continue;
        }

        // Volumetric elevated smoke check with HE-grenade hole carving
        bool smoked = false;
        if (sm_s < sm_e) {
          const double seg_len_sq = std::max(dx * dx + dy * dy + dz * dz, 1e-6);
          for (int32_t s_i = sm_s; s_i < sm_e; ++s_i) {
            const double scx = smoke_xyz[3 * s_i + 0];
            const double scy = smoke_xyz[3 * s_i + 1];
            const double scz = smoke_xyz[3 * s_i + 2] + 56.0;  // elevated smoke cloud center
            const double tt = clamp_val(
                ((scx - px) * dx + (scy - py) * dy + (scz - pz) * dz) / seg_len_sq, 0.0, 1.0);
            const double cx = px + tt * dx;
            const double cy = py + tt * dy;
            const double cz = pz + tt * dz;
            const double d2 = (cx - scx) * (cx - scx) + (cy - scy) * (cy - scy) +
                              (cz - scz) * (cz - scz);
            if (d2 <= r_smoke_sq) {
              // Check if an active HE blast carved a hole at the intersection point
              bool he_carved = false;
              for (int32_t h_i = he_s; h_i < he_e; ++h_i) {
                const double hx = he_xyz[3 * h_i + 0];
                const double hy = he_xyz[3 * h_i + 1];
                const double hz = he_xyz[3 * h_i + 2] + 40.0;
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
        if (!smoked && vis_frac > best_vis_frac) {
          best_vis_frac = vis_frac;
        }
      }

      double val = best_vis_frac * los_killing_potential;
      for (int32_t a = sn_s; a < sn_e; ++a) {
        const double ph = p_heard[static_cast<size_t>(a - sn_s)];
        if (ph < 0.05) continue;
        const double ddx = nx - sound_xyz[3 * a + 0];
        const double ddy = ny - sound_xyz[3 * a + 1];
        const double ddz = node_coords[3 * v + 2] - sound_xyz[3 * a + 2];
        const double log_lik = -(ddx * ddx + ddy * ddy + ddz * ddz) * inv_2sig2;
        val -= ph * clamp_val(log_lik + 3.0, 0.0, 4.0);
      }
      pot_t[v] = val;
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
  const float kInf = std::numeric_limits<float>::infinity();
#pragma omp parallel for schedule(dynamic, 16) if (num_nodes >= 32)
  for (int64_t src = 0; src < num_nodes; ++src) {
    float* dist = out_dist_matrix + src * num_nodes;
    int32_t* hop = out_next_hop ? (out_next_hop + src * num_nodes) : nullptr;
    for (int64_t v = 0; v < num_nodes; ++v) {
      dist[v] = kInf;
      if (hop) hop[v] = static_cast<int32_t>(src);
    }
    dist[src] = 0.0f;

    using P = std::pair<float, int32_t>;
    std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
    pq.emplace(0.0f, static_cast<int32_t>(src));
    while (!pq.empty()) {
      const auto [d, u] = pq.top();
      pq.pop();
      if (d > dist[u]) continue;
      const int32_t s = out_indptr[u];
      const int32_t e = out_indptr[u + 1];
      for (int32_t k = s; k < e; ++k) {
        const int32_t nxt = out_indices[k];
        if (nxt == u) continue;
        const float nd = d + out_dists[k];
        if (nd < dist[nxt]) {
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

// 15. Non-Reversible 5V Kinetic CTMC Propagation via Exact Jensen Uniformization (ZERO exp/log!).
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
  std::vector<double> cur(state_in, state_in + n_states);
  std::vector<double> nxt(static_cast<size_t>(n_states), 0.0);
  const double exp_neg = std::exp(-gamma_dt);
  double coeff = exp_neg;

  for (int64_t i = 0; i < n_states; ++i) {
    state_out[i] = coeff * cur[static_cast<size_t>(i)];
  }
  for (int32_t k = 1; k <= order_p; ++k) {
    coeff *= gamma_dt / static_cast<double>(k);
#pragma omp parallel for schedule(static) if (n_states >= 512)
    for (int64_t i = 0; i < n_states; ++i) {
      const int32_t s = indptr[i];
      const int32_t e = indptr[i + 1];
      double acc = 0.0;
      for (int32_t idx = s; idx < e; ++idx) {
        acc += cur[static_cast<size_t>(indices[idx])] * p_weights[idx];
      }
      nxt[static_cast<size_t>(i)] = acc;
      state_out[i] += coeff * acc;
    }
    cur.swap(nxt);
  }
  // Renormalize to guarantee exact probability mass == 1.0
  double total = 0.0;
  for (int64_t i = 0; i < n_states; ++i) total += state_out[i];
  if (total > 1e-300) {
    const double inv = 1.0 / total;
    for (int64_t i = 0; i < n_states; ++i) state_out[i] *= inv;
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
  std::vector<double> fwd_x(static_cast<size_t>(num_steps), 0.0);
  std::vector<double> fwd_y(static_cast<size_t>(num_steps), 0.0);
  std::vector<double> fwd_z(static_cast<size_t>(num_steps), 0.0);
  for (int64_t t = 0; t < num_steps; ++t) {
    if (!occluded_mask[t]) continue;
    const double yr = static_cast<double>(player_yaw_deg[t]) * (kPi / 180.0);
    const double pr = static_cast<double>(player_pitch_deg[t]) * (kPi / 180.0);
    fwd_x[static_cast<size_t>(t)] = std::cos(pr) * std::cos(yr);
    fwd_y[static_cast<size_t>(t)] = std::cos(pr) * std::sin(yr);
    fwd_z[static_cast<size_t>(t)] = -std::sin(pr);
  }
  const double inv_2sig2 = 0.5 / (sharpness_deg * sharpness_deg);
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
      if (!occluded_mask[t]) continue;
      const double rx = static_cast<double>(traj[3 * t + 0] - player_pos[3 * t + 0]);
      const double ry = static_cast<double>(traj[3 * t + 1] - player_pos[3 * t + 1]);
      const double rz = static_cast<double>(traj[3 * t + 2] - player_pos[3 * t + 2]);
      if (!std::isfinite(rx) || !std::isfinite(ry) || !std::isfinite(rz)) continue;
      const double dist = std::max(1.0, std::sqrt(rx * rx + ry * ry + rz * rz));
      const double cos_a = clamp_val(
          (rx * fwd_x[static_cast<size_t>(t)] + ry * fwd_y[static_cast<size_t>(t)] +
           rz * fwd_z[static_cast<size_t>(t)]) /
              dist,
          -1.0,
          1.0);
      const double ang = std::acos(cos_a) * rad_to_deg;
      const double align = std::exp(-(ang * ang) * inv_2sig2);
      s_aim += align / (1.0 + dist / 1500.0);

      // Geodesic Time-to-Contact tau_t = D_G(p_node, e_node) / v_run
      const int32_t pn = player_nodes[t];
      const int32_t en = enodes[t];
      double geo_d = dist;
      if (apsp_dist && pn >= 0 && pn < num_nodes && en >= 0 && en < num_nodes) {
        const float gd = apsp_dist[static_cast<size_t>(pn) * num_nodes + en];
        if (std::isfinite(gd)) geo_d = static_cast<double>(gd);
      }
      const double ttc = geo_d / kRunSpeed;
      const double prox = std::exp(-ttc / kTau0);

      // Channel 1: Vulnerability-Hazard ("never caught holding knife/nade/reload when enemy is close")
      const double v_t = static_cast<double>(player_vuln[t]);
      s_vuln -= v_t * prox;
      if (t > 0 && player_vuln[t - 1] > 0.5f && v_t < 0.1) {
        s_vuln += 1.5 * prox;  // pre-emptive weapon-switch readiness right before enemy approaches!
      }

      // Channel 2: Asymmetric Counter-Strafe / Corner-Clearing Readiness
      const double spd = static_cast<double>(player_vel_xy[t]);
      const double cs_ready = (spd < 80.0) ? 1.0 : 0.0;
      const double wide_align = std::exp(-(ang * ang) / (2.0 * 28.0 * 28.0));
      s_clear += prox * (cs_ready * wide_align - 0.35 * (spd / kRunSpeed) * (1.0 - wide_align));

      // Channel 3: Macro Site-Commitment Rotation Alignment
      if (site_affinity && t + 4 < num_steps && pn >= 0 && pn < num_nodes && en >= 0 &&
          en < num_nodes) {
        const int32_t pn_fut = player_nodes[t + 4];
        if (pn_fut >= 0 && pn_fut < num_nodes) {
          const double xi_now = static_cast<double>(site_affinity[pn]);
          const double xi_fut = static_cast<double>(site_affinity[pn_fut]);
          const double xi_en = static_cast<double>(site_affinity[en]);
          s_rot += side_sign * (xi_fut - xi_now) * (xi_en - xi_now);
        }
      }
    }
    out_scores_4ch[4 * k + 0] = s_aim;
    out_scores_4ch[4 * k + 1] = s_vuln;
    out_scores_4ch[4 * k + 2] = s_clear;
    out_scores_4ch[4 * k + 3] = s_rot;
  }
}
