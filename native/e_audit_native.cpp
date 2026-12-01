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

    // Precompute per-teammate forward unit vectors
    double fwd_x[10], fwd_y[10];
    for (int32_t k = 0; k < k_team; ++k) {
      const double yaw_rad = static_cast<double>(team_yaws_deg[t * k_team + k]) * (kPi / 180.0);
      fwd_x[k] = std::cos(yaw_rad);
      fwd_y[k] = std::sin(yaw_rad);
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
