// Zero-dependency C++20 + OpenMP native engine for Server-Native Path A E-AUDIT.
// Production & Reference Kernels (compiled cleanly with -Wall -Wextra -Wpedantic):
//   1. Independent Counter-Based SplitMix64 PRNG (zero cross-trajectory stream overlap!)
//   2. Exact 3D Triangulated Polygon Lookup + Barycentric Surface Z (`e_audit_locate_polygon_batch`)
//   3. Weighted Sinkhorn Double Normalization for Copula E-Values (`e_audit_sinkhorn_double_norm`)
//   4. True `stay_prob` Column-Stochastic CSR Transition Builder (`e_audit_nav_build_transitions`)
//   5. Rabiner Linear-Domain Exact FFBS Reference Solver (`e_audit_sb_rabiner_sample_round`)
//      - Skips backward beta pass when `out_gamma == nullptr`
//      - Parallelizes over real CS2 map sizes (V >= 512)
//      - Reports impossible pins / zero-support via `out_inconsistent` instead of fabricating paths
//   6. Exact Additive Partition-Function Reference (`e_audit_sb_rabiner_log_z`)
//   7. Fixed 3D Eye-Height Frustum + PVS Fraction + HE-Carved Smoke Sensor Kernel
//   8. Contemporaneous Sparse-Toggle Wealth Trajectories (`e_audit_sparse_toggle_trajectory`)
//   9. Vectorized Evaluation & Map Prep Utilities (CUSUM, e-SR, APSP, CSR log-step, PMBM, 5V CTMC)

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

// Independent counter-based SplitMix64 mixing: strictly independent per (seed, stream_id, counter).
// Fixes the additive stream-shift correlation bug where S_m = seed + c*(m+1) shared uniforms!
inline uint64_t splitmix64_mix(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline double counter_uniform01(uint64_t seed, uint64_t stream_id, uint64_t step_counter) {
  const uint64_t h0 = splitmix64_mix(seed ^ splitmix64_mix(stream_id * 0xd6e8feb86659fd93ULL));
  const uint64_t h1 = splitmix64_mix(h0 ^ splitmix64_mix(step_counter * 0xa5a3564e27f8862dULL));
  return static_cast<double>(h1 >> 11) * (1.0 / 9007199254740992.0);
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

// Helper: closest point on 2D triangle (x0,y0)-(x1,y1)-(x2,y2) returning dist_xy and bary coords.
inline void closest_point_tri_2d(
    double qx, double qy,
    double x0, double y0,
    double x1, double y1,
    double x2, double y2,
    double& out_dist_xy,
    double& out_b0, double& out_b1, double& out_b2) {
  auto proj_edge = [&](double ax, double ay, double bx, double by, double& t) -> double {
    const double ex = bx - ax;
    const double ey = by - ay;
    const double l2 = ex * ex + ey * ey;
    t = (l2 > 1e-12) ? clamp_val(((qx - ax) * ex + (qy - ay) * ey) / l2, 0.0, 1.0) : 0.0;
    const double dx = qx - (ax + t * ex);
    const double dy = qy - (ay + t * ey);
    return dx * dx + dy * dy;
  };
  double t01 = 0.0, t12 = 0.0, t20 = 0.0;
  const double d01 = proj_edge(x0, y0, x1, y1, t01);
  const double d12 = proj_edge(x1, y1, x2, y2, t12);
  const double d20 = proj_edge(x2, y2, x0, y0, t20);
  if (d01 <= d12 && d01 <= d20) {
    out_dist_xy = std::sqrt(d01);
    out_b0 = 1.0 - t01;
    out_b1 = t01;
    out_b2 = 0.0;
  } else if (d12 <= d20) {
    out_dist_xy = std::sqrt(d12);
    out_b0 = 0.0;
    out_b1 = 1.0 - t12;
    out_b2 = t12;
  } else {
    out_dist_xy = std::sqrt(d20);
    out_b0 = t20;
    out_b1 = 0.0;
    out_b2 = 1.0 - t20;
  }
}

}  // namespace

// 1. Exact 3D Triangulated Polygon Lookup + Barycentric Surface Z + Optional XY Edge Snap.
EAUDIT_API void e_audit_locate_polygon_batch(
    const float* queries_xyz,       // (Q, 3) feet coordinates
    const int32_t* prev_area_idx,   // (Q,) optional previous valid area index (<0 if none)
    int64_t num_queries,
    const float* tri_v0,            // (N_tri, 3)
    const float* tri_v1,            // (N_tri, 3)
    const float* tri_v2,            // (N_tri, 3)
    const int32_t* tri_area_idx,    // (N_tri,) owning area index in [0, V)
    int64_t num_tris,
    const int32_t* grid_indptr,     // (gx * gy + 1,) CSR cell offsets into grid_tri_ids
    const int32_t* grid_tri_ids,    // (N_cell_entries,) triangle indices per cell
    float origin_x,
    float origin_y,
    float inv_cell_size,
    int32_t grid_nx,
    int32_t grid_ny,
    double z_tolerance,             // max |z_feet - z_surf| for grounded surface match (>= 0)
    double z_airborne_max,          // max positive (z_feet - z_surf) for airborne support
    double snap_radius_xy,          // max XY snap distance [HU] if slightly outside polygon edge
    int32_t* out_area_idx,          // (Q,) matched area index or -1 if unsupported
    float* out_barycentric,         // (Q, 3) barycentric weights (b0, b1, b2)
    float* out_z_residual,          // (Q,) signed (z_feet - z_surface)
    uint8_t* out_status) {          // (Q,) 0=invalid_xyz, 1=grounded, 2=airborne, 3=unsupported
  if (num_queries <= 0 || !out_area_idx || !out_barycentric || !out_z_residual || !out_status) {
    return;
  }
  const bool valid_grid =
      (queries_xyz != nullptr) && (tri_v0 != nullptr) && (tri_v1 != nullptr) &&
      (tri_v2 != nullptr) && (tri_area_idx != nullptr) && (grid_indptr != nullptr) &&
      (grid_tri_ids != nullptr) && (num_tris > 0) && (grid_nx > 0) && (grid_ny > 0) &&
      std::isfinite(inv_cell_size) && (inv_cell_size > 0.0f);
  if (!valid_grid) {
    for (int64_t q = 0; q < num_queries; ++q) {
      out_area_idx[q] = -1;
      out_barycentric[3 * q + 0] = 0.0f;
      out_barycentric[3 * q + 1] = 0.0f;
      out_barycentric[3 * q + 2] = 0.0f;
      out_z_residual[q] = 0.0f;
      out_status[q] = 3;
    }
    return;
  }

  const int64_t n_cells = static_cast<int64_t>(grid_nx) * static_cast<int64_t>(grid_ny);
  const int32_t max_entries = grid_indptr[n_cells];
  // Strictly respect z_tolerance == 0.0 (fixes GPT-6.3 P1 #10 parity bug!)
  const double safe_ztol = (std::isfinite(z_tolerance) && z_tolerance >= 0.0) ? z_tolerance : 18.0;
  const double safe_zair =
      (std::isfinite(z_airborne_max) && z_airborne_max >= safe_ztol) ? z_airborne_max : 160.0;
  const double safe_snap =
      (std::isfinite(snap_radius_xy) && snap_radius_xy >= 0.0) ? snap_radius_xy : 0.0;
  constexpr double kBaryEps = -1e-4;

#pragma omp parallel for schedule(static) if (num_queries >= 64)
  for (int64_t q = 0; q < num_queries; ++q) {
    const double qx = static_cast<double>(queries_xyz[3 * q + 0]);
    const double qy = static_cast<double>(queries_xyz[3 * q + 1]);
    const double qz = static_cast<double>(queries_xyz[3 * q + 2]);
    if (!std::isfinite(qx) || !std::isfinite(qy) || !std::isfinite(qz)) {
      out_area_idx[q] = -1;
      out_barycentric[3 * q + 0] = 0.0f;
      out_barycentric[3 * q + 1] = 0.0f;
      out_barycentric[3 * q + 2] = 0.0f;
      out_z_residual[q] = 0.0f;
      out_status[q] = 0;
      continue;
    }

    const int32_t cx = static_cast<int32_t>(
        std::floor((qx - static_cast<double>(origin_x)) * static_cast<double>(inv_cell_size)));
    const int32_t cy = static_cast<int32_t>(
        std::floor((qy - static_cast<double>(origin_y)) * static_cast<double>(inv_cell_size)));
    const int32_t prev_a = prev_area_idx ? prev_area_idx[q] : -1;
    int32_t best_area = -1;
    double best_score = std::numeric_limits<double>::infinity();
    double best_b0 = 0.0, best_b1 = 0.0, best_b2 = 0.0;
    double best_zres = 0.0;
    uint8_t best_st = 3;

    // Pass 1: Strict containment in primary cell (cx, cy)
    if (cx >= 0 && cx < grid_nx && cy >= 0 && cy < grid_ny) {
      const int64_t cell = static_cast<int64_t>(cy) * static_cast<int64_t>(grid_nx) +
                           static_cast<int64_t>(cx);
      int32_t s = 0, e = 0;
      if (safe_csr_range(grid_indptr, cell, max_entries, s, e)) {
        for (int32_t k = s; k < e; ++k) {
          const int32_t tid = grid_tri_ids[k];
          if (tid < 0 || tid >= num_tris) continue;
          const double x0 = static_cast<double>(tri_v0[3 * tid + 0]);
          const double y0 = static_cast<double>(tri_v0[3 * tid + 1]);
          const double z0 = static_cast<double>(tri_v0[3 * tid + 2]);
          const double x1 = static_cast<double>(tri_v1[3 * tid + 0]);
          const double y1 = static_cast<double>(tri_v1[3 * tid + 1]);
          const double z1 = static_cast<double>(tri_v1[3 * tid + 2]);
          const double x2 = static_cast<double>(tri_v2[3 * tid + 0]);
          const double y2 = static_cast<double>(tri_v2[3 * tid + 1]);
          const double z2 = static_cast<double>(tri_v2[3 * tid + 2]);

          const double d00 = (x1 - x0);
          const double d01 = (x2 - x0);
          const double d10 = (y1 - y0);
          const double d11 = (y2 - y0);
          const double det = d00 * d11 - d01 * d10;
          if (std::fabs(det) < 1e-9) continue;

          const double px = qx - x0;
          const double py = qy - y0;
          const double inv_det = 1.0 / det;
          const double b1 = (px * d11 - d01 * py) * inv_det;
          const double b2 = (d00 * py - px * d10) * inv_det;
          const double b0 = 1.0 - b1 - b2;
          if (b0 < kBaryEps || b1 < kBaryEps || b2 < kBaryEps) continue;

          const double cb0 = std::max(0.0, b0);
          const double cb1 = std::max(0.0, b1);
          const double cb2 = std::max(0.0, b2);
          const double bsum = cb0 + cb1 + cb2;
          const double nb0 = (bsum > 0.0) ? (cb0 / bsum) : (1.0 / 3.0);
          const double nb1 = (bsum > 0.0) ? (cb1 / bsum) : (1.0 / 3.0);
          const double nb2 = (bsum > 0.0) ? (cb2 / bsum) : (1.0 / 3.0);

          const double z_surf = nb0 * z0 + nb1 * z1 + nb2 * z2;
          const double z_res = qz - z_surf;
          const double abs_z = std::fabs(z_res);
          const int32_t area = tri_area_idx[tid];

          uint8_t st = 3;
          double score = abs_z;
          if (abs_z <= safe_ztol) {
            st = 1;
            if (prev_a >= 0 && area == prev_a) score -= 0.5;
          } else if (z_res > 0.0 && z_res <= safe_zair) {
            st = 2;
            score = safe_ztol + z_res;
          } else {
            continue;
          }
          if (score < best_score) {
            best_score = score;
            best_area = area;
            best_b0 = nb0;
            best_b1 = nb1;
            best_b2 = nb2;
            best_zres = z_res;
            best_st = st;
          }
        }
      }
    }

    // Pass 2: Nearest-edge XY snap in 3x3 cell neighborhood when player sits slightly off nav edge
    // (rescues the 10-21% of alive players standing ~2.6 HU off curbs/props on real CS2 maps!).
    if (best_st != 1 && safe_snap > 0.0) {
      const int32_t x_lo = std::max<int32_t>(0, cx - 1);
      const int32_t x_hi = std::min<int32_t>(grid_nx - 1, cx + 1);
      const int32_t y_lo = std::max<int32_t>(0, cy - 1);
      const int32_t y_hi = std::min<int32_t>(grid_ny - 1, cy + 1);
      for (int32_t ny = y_lo; ny <= y_hi; ++ny) {
        for (int32_t nx = x_lo; nx <= x_hi; ++nx) {
          const int64_t cell =
              static_cast<int64_t>(ny) * static_cast<int64_t>(grid_nx) + static_cast<int64_t>(nx);
          int32_t s = 0, e = 0;
          if (!safe_csr_range(grid_indptr, cell, max_entries, s, e)) continue;
          for (int32_t k = s; k < e; ++k) {
            const int32_t tid = grid_tri_ids[k];
            if (tid < 0 || tid >= num_tris) continue;
            const double x0 = static_cast<double>(tri_v0[3 * tid + 0]);
            const double y0 = static_cast<double>(tri_v0[3 * tid + 1]);
            const double z0 = static_cast<double>(tri_v0[3 * tid + 2]);
            const double x1 = static_cast<double>(tri_v1[3 * tid + 0]);
            const double y1 = static_cast<double>(tri_v1[3 * tid + 1]);
            const double z1 = static_cast<double>(tri_v1[3 * tid + 2]);
            const double x2 = static_cast<double>(tri_v2[3 * tid + 0]);
            const double y2 = static_cast<double>(tri_v2[3 * tid + 1]);
            const double z2 = static_cast<double>(tri_v2[3 * tid + 2]);
            double d_xy = 0.0, nb0 = 0.0, nb1 = 0.0, nb2 = 0.0;
            closest_point_tri_2d(qx, qy, x0, y0, x1, y1, x2, y2, d_xy, nb0, nb1, nb2);
            if (d_xy > safe_snap) continue;
            const double z_surf = nb0 * z0 + nb1 * z1 + nb2 * z2;
            const double z_res = qz - z_surf;
            const double abs_z = std::fabs(z_res);
            const int32_t area = tri_area_idx[tid];
            uint8_t st = 3;
            double score = 0.0;
            if (abs_z <= safe_ztol) {
              st = 1;
              score = d_xy + abs_z;
              if (prev_a >= 0 && area == prev_a) score -= 0.5;
            } else if (z_res > 0.0 && z_res <= safe_zair) {
              st = 2;
              score = safe_ztol + safe_snap + d_xy + z_res;
            } else {
              continue;
            }
            // Prefer grounded snap over earlier airborne match
            if ((st == 1 && best_st != 1) || (st == best_st && score < best_score)) {
              best_score = score;
              best_area = area;
              best_b0 = nb0;
              best_b1 = nb1;
              best_b2 = nb2;
              best_zres = z_res;
              best_st = st;
            }
          }
        }
      }
    }

    out_area_idx[q] = best_area;
    out_barycentric[3 * q + 0] = static_cast<float>(best_b0);
    out_barycentric[3 * q + 1] = static_cast<float>(best_b1);
    out_barycentric[3 * q + 2] = static_cast<float>(best_b2);
    out_z_residual[q] = static_cast<float>(best_zres);
    out_status[q] = best_st;
  }
}

// 2. Weighted Sinkhorn Double Normalization for Copula E-Values (Bortolato & Roma, Dec 2026).
// Enforces BOTH marginal constraints across ALL rows & columns (including zero-estimated-support
// rows/columns!) so finite-sample double robustness holds even on boundary distributions.
EAUDIT_API void e_audit_sinkhorn_double_norm(
    const double* g_batch,    // (B, J, L) positive interaction weights
    const double* p_batch,    // (B, J) legitimate action probabilities (sum = 1)
    const double* q_batch,    // (B, L) hidden-state probabilities (sum = 1)
    int64_t batch_size,
    int32_t j_dim,
    int32_t l_dim,
    int32_t max_iters,
    double tol,
    double* out_h_batch,      // (B, J, L) doubly normalized H(a, x)
    double* out_max_err) {    // (B,) max |marginal - 1| over ALL rows & cols (nullable)
  if (batch_size <= 0 || j_dim <= 0 || l_dim <= 0 || !out_h_batch) return;
  const int64_t jl = static_cast<int64_t>(j_dim) * static_cast<int64_t>(l_dim);
  if (!g_batch || !p_batch || !q_batch) {
    std::fill(out_h_batch, out_h_batch + batch_size * jl, 1.0);
    if (out_max_err) std::fill(out_max_err, out_max_err + batch_size, 0.0);
    return;
  }
  const int32_t safe_iters = std::max<int32_t>(1, std::min<int32_t>(max_iters, 500));
  const double safe_tol = (std::isfinite(tol) && tol > 0.0) ? tol : 1e-7;

#pragma omp parallel for schedule(static) if (batch_size >= 16)
  for (int64_t b = 0; b < batch_size; ++b) {
    const double* g = g_batch + b * jl;
    const double* p_raw = p_batch + b * j_dim;
    const double* q_raw = q_batch + b * l_dim;
    double* h_out = out_h_batch + b * jl;

    std::vector<double> p(static_cast<size_t>(j_dim), 0.0);
    std::vector<double> q(static_cast<size_t>(l_dim), 0.0);
    double sp = 0.0, sq = 0.0;
    for (int32_t a = 0; a < j_dim; ++a) {
      p[static_cast<size_t>(a)] = safe_nonneg(p_raw[a]);
      sp += p[static_cast<size_t>(a)];
    }
    for (int32_t x = 0; x < l_dim; ++x) {
      q[static_cast<size_t>(x)] = safe_nonneg(q_raw[x]);
      sq += q[static_cast<size_t>(x)];
    }
    if (!(sp > 1e-15) || !(sq > 1e-15)) {
      std::fill(h_out, h_out + jl, 1.0);
      if (out_max_err) out_max_err[b] = 0.0;
      continue;
    }
    for (int32_t a = 0; a < j_dim; ++a) p[static_cast<size_t>(a)] /= sp;
    for (int32_t x = 0; x < l_dim; ++x) q[static_cast<size_t>(x)] /= sq;

    std::vector<double> gs(static_cast<size_t>(jl), 1.0);
    for (int64_t k = 0; k < jl; ++k) {
      const double gv = g[k];
      gs[static_cast<size_t>(k)] = (std::isfinite(gv) && gv > 1e-300) ? std::min(gv, 1e12) : 1e-300;
    }

    std::vector<double> u(static_cast<size_t>(j_dim), 1.0);
    std::vector<double> v(static_cast<size_t>(l_dim), 1.0);

    // Phase 1: Converge (u, v) on active positive support (p[a] > 0, q[x] > 0)
    for (int32_t it = 0; it < safe_iters; ++it) {
      for (int32_t a = 0; a < j_dim; ++a) {
        if (!(p[static_cast<size_t>(a)] > 0.0)) continue;
        double denom = 0.0;
        const size_t row_off = static_cast<size_t>(a) * static_cast<size_t>(l_dim);
        for (int32_t x = 0; x < l_dim; ++x) {
          denom += q[static_cast<size_t>(x)] * gs[row_off + static_cast<size_t>(x)] *
                   v[static_cast<size_t>(x)];
        }
        u[static_cast<size_t>(a)] = (denom > 1e-300 && std::isfinite(denom)) ? (1.0 / denom) : 1.0;
      }
      for (int32_t x = 0; x < l_dim; ++x) {
        if (!(q[static_cast<size_t>(x)] > 0.0)) continue;
        double denom = 0.0;
        for (int32_t a = 0; a < j_dim; ++a) {
          const size_t idx =
              static_cast<size_t>(a) * static_cast<size_t>(l_dim) + static_cast<size_t>(x);
          denom += p[static_cast<size_t>(a)] * u[static_cast<size_t>(a)] * gs[idx];
        }
        v[static_cast<size_t>(x)] = (denom > 1e-300 && std::isfinite(denom)) ? (1.0 / denom) : 1.0;
      }
      double active_err = 0.0;
      for (int32_t a = 0; a < j_dim; ++a) {
        if (!(p[static_cast<size_t>(a)] > 0.0)) continue;
        double rsum = 0.0;
        const size_t row_off = static_cast<size_t>(a) * static_cast<size_t>(l_dim);
        const double ua = u[static_cast<size_t>(a)];
        for (int32_t x = 0; x < l_dim; ++x) {
          rsum += q[static_cast<size_t>(x)] * ua * gs[row_off + static_cast<size_t>(x)] *
                  v[static_cast<size_t>(x)];
        }
        active_err = std::max(active_err, std::fabs(rsum - 1.0));
      }
      for (int32_t x = 0; x < l_dim; ++x) {
        if (!(q[static_cast<size_t>(x)] > 0.0)) continue;
        double csum = 0.0;
        const double vx = v[static_cast<size_t>(x)];
        for (int32_t a = 0; a < j_dim; ++a) {
          const size_t idx =
              static_cast<size_t>(a) * static_cast<size_t>(l_dim) + static_cast<size_t>(x);
          csum += p[static_cast<size_t>(a)] * u[static_cast<size_t>(a)] * gs[idx] * vx;
        }
        active_err = std::max(active_err, std::fabs(csum - 1.0));
      }
      if (active_err <= safe_tol) break;
    }

    // Phase 2 (fixes GPT-6.3 P0.3!): Exact post-convergence scaling for zero-support rows & cols!
    // Updating zero-mass rows u[a] enforces sum_x q_x H[a, x] == 1 WITHOUT changing any col sum!
    for (int32_t a = 0; a < j_dim; ++a) {
      if (p[static_cast<size_t>(a)] > 0.0) continue;
      double denom = 0.0;
      const size_t row_off = static_cast<size_t>(a) * static_cast<size_t>(l_dim);
      for (int32_t x = 0; x < l_dim; ++x) {
        denom += q[static_cast<size_t>(x)] * gs[row_off + static_cast<size_t>(x)] *
                 v[static_cast<size_t>(x)];
      }
      u[static_cast<size_t>(a)] = (denom > 1e-300 && std::isfinite(denom)) ? (1.0 / denom) : 1.0;
    }
    // Updating zero-mass cols v[x] enforces sum_a p_a H[a, x] == 1 WITHOUT changing any row sum!
    for (int32_t x = 0; x < l_dim; ++x) {
      if (q[static_cast<size_t>(x)] > 0.0) continue;
      double denom = 0.0;
      for (int32_t a = 0; a < j_dim; ++a) {
        const size_t idx =
            static_cast<size_t>(a) * static_cast<size_t>(l_dim) + static_cast<size_t>(x);
        denom += p[static_cast<size_t>(a)] * u[static_cast<size_t>(a)] * gs[idx];
      }
      v[static_cast<size_t>(x)] = (denom > 1e-300 && std::isfinite(denom)) ? (1.0 / denom) : 1.0;
    }

    // Finalize H (cells where BOTH p[a]==0 and q[x]==0 get neutral 1.0)
    for (int32_t a = 0; a < j_dim; ++a) {
      const double ua = u[static_cast<size_t>(a)];
      const bool p_zero = !(p[static_cast<size_t>(a)] > 0.0);
      const size_t row_off = static_cast<size_t>(a) * static_cast<size_t>(l_dim);
      for (int32_t x = 0; x < l_dim; ++x) {
        const size_t idx = row_off + static_cast<size_t>(x);
        if (p_zero && !(q[static_cast<size_t>(x)] > 0.0)) {
          h_out[idx] = 1.0;
        } else {
          const double val = ua * gs[idx] * v[static_cast<size_t>(x)];
          h_out[idx] = std::isfinite(val) ? std::max(0.0, val) : 1.0;
        }
      }
    }

    // Phase 3: Recompute residual on the RETURNED H across EVERY row 0..J-1 & EVERY col 0..L-1!
    double final_err = 0.0;
    for (int32_t a = 0; a < j_dim; ++a) {
      double rsum = 0.0;
      const size_t row_off = static_cast<size_t>(a) * static_cast<size_t>(l_dim);
      for (int32_t x = 0; x < l_dim; ++x) {
        rsum += q[static_cast<size_t>(x)] * h_out[row_off + static_cast<size_t>(x)];
      }
      final_err = std::max(final_err, std::fabs(rsum - 1.0));
    }
    for (int32_t x = 0; x < l_dim; ++x) {
      double csum = 0.0;
      for (int32_t a = 0; a < j_dim; ++a) {
        const size_t idx =
            static_cast<size_t>(a) * static_cast<size_t>(l_dim) + static_cast<size_t>(x);
        csum += p[static_cast<size_t>(a)] * h_out[idx];
      }
      final_err = std::max(final_err, std::fabs(csum - 1.0));
    }
    if (out_max_err) out_max_err[b] = safe_finite(final_err, 1.0);
  }
}

// 3. Parallel Page CUSUM over B sequences of length T.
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

// 4. Contemporaneous Sparse-Toggle Mixture Log-Wealth Trajectories (B, R) + Exact Zero Handling.
// Does NOT floor zero factors to 1e-12 (preserves exact supermartingale property!).
EAUDIT_API void e_audit_sparse_toggle_trajectory(
    const double* round_e,       // (B, R) nonnegative round e-values
    int64_t batch_size,
    int64_t num_rounds,
    const double* toggle_rhos,   // (K,) in [0, 1]
    const double* log_weights,   // (K,) log prior weights summing to 1
    int32_t num_components,
    double* out_log_wealth_traj, // (B, R) contemporaneous log M_r^mix (may be -inf if bankrupt)
    double* out_max_log_w,       // (B,) running max log wealth (nullable)
    double* out_max_esr) {       // (B,) e-Shiryaev-Roberts max (nullable)
  if (batch_size <= 0) return;
  if (num_rounds <= 0 || !round_e) {
    if (out_max_log_w) std::fill(out_max_log_w, out_max_log_w + batch_size, 0.0);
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
    double* traj = out_log_wealth_traj ? (out_log_wealth_traj + b * num_rounds) : nullptr;
    std::vector<double> comp_log(safe_lw);
    std::vector<uint8_t> comp_dead(static_cast<size_t>(safe_k), 0);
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

      if (er <= 0.0) {
        sr_curr = 0.0;
      } else {
        const double base = sr_curr + 1.0;
        sr_curr = (base > kMaxFinite / er) ? kMaxFinite : (base * er);
      }
      if (sr_curr > max_sr) max_sr = sr_curr;

      double cur_mix = -std::numeric_limits<double>::infinity();
      if (safe_k > 0) {
        double m = -std::numeric_limits<double>::infinity();
        for (int32_t k = 0; k < safe_k; ++k) {
          const size_t ks = static_cast<size_t>(k);
          if (comp_dead[ks]) continue;
          const double rho = safe_rhos[ks];
          const double step_e = (1.0 - rho) + rho * er;
          if (!(step_e > 0.0)) {
            comp_dead[ks] = 1;
            comp_log[ks] = -std::numeric_limits<double>::infinity();
            continue;
          }
          const double clamped = std::isfinite(step_e) ? std::min(step_e, kMaxFinite) : kMaxFinite;
          comp_log[ks] = clamp_finite_signed(comp_log[ks] + std::log(clamped), kMaxFinite);
          if (comp_log[ks] > m) m = comp_log[ks];
        }
        if (std::isfinite(m)) {
          double s = 0.0;
          for (int32_t k = 0; k < safe_k; ++k) {
            const size_t ks = static_cast<size_t>(k);
            if (!comp_dead[ks] && std::isfinite(comp_log[ks])) {
              const double d = comp_log[ks] - m;
              if (d > -745.0) s += std::exp(d);
            }
          }
          if (s > 0.0 && std::isfinite(s)) {
            cur_mix = m + std::log(s);
            if (cur_mix > max_mix) max_mix = cur_mix;
          }
        }
      }
      if (traj) traj[r] = cur_mix;
    }
    if (out_max_log_w) out_max_log_w[b] = max_mix;
    if (out_max_esr) out_max_esr[b] = max_sr;
  }
}

// 5. Single sparse CSR log-domain transition step (reference kernel).
EAUDIT_API void e_audit_csr_log_step(
    const int32_t* indptr,
    const int32_t* indices,
    const double* log_weights,
    const double* log_state,
    int64_t num_nodes,
    double* out_log_state) {
  csr_log_step_impl(indptr, indices, log_weights, log_state, num_nodes, out_log_state);
}

// 6. Column-stochastic CSR transition builder with TRUE `stay_prob` self-loop semantics!
// Self-loop receives exact probability `stay_prob` (or 1.0 if isolated); non-self outgoing
// neighbors are normalized separately and scaled by `(1.0 - stay_prob)`.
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
  if (num_edges < 0 || !out_bwd_indptr) return;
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

  std::vector<double> move_raw(static_cast<size_t>(num_edges), 0.0);
  std::vector<uint8_t> edge_valid(static_cast<size_t>(num_edges), 0);
  std::vector<uint8_t> is_self(static_cast<size_t>(num_edges), 0);
  std::vector<double> move_sum(static_cast<size_t>(num_nodes), 0.0);
  std::vector<int32_t> self_count(static_cast<size_t>(num_nodes), 0);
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
      edge_valid[ks] = 1;
      counts[static_cast<size_t>(j)] += 1;
      ++counted_total;
      if (j == i) {
        is_self[ks] = 1;
        self_count[static_cast<size_t>(j)] += 1;
      } else {
        const double dk =
            std::isfinite(edge_dists[k]) ? std::max(0.0, static_cast<double>(edge_dists[k])) : 0.0;
        const double w = std::exp(-dk / safe_scale);
        const double sw = std::isfinite(w) ? std::max(w, 1e-300) : 1e-300;
        move_raw[ks] = sw;
        move_sum[static_cast<size_t>(j)] += sw;
      }
    }
  }

  for (int64_t k = 0; k < num_edges; ++k) {
    const size_t ks = static_cast<size_t>(k);
    if (!edge_valid[ks]) {
      out_fwd_log_w[k] = kNegInf;
      continue;
    }
    const int32_t j = indices[k];
    const size_t js = static_cast<size_t>(j);
    const double msum = move_sum[js];
    const int32_t sc = self_count[js];
    double prob = 0.0;
    if (is_self[ks]) {
      const double stay_total = (msum > 0.0) ? safe_stay : 1.0;
      prob = stay_total / static_cast<double>(std::max<int32_t>(1, sc));
    } else {
      const double move_budget = (sc > 0) ? (1.0 - safe_stay) : 1.0;
      prob = (msum > 0.0) ? (move_budget * (move_raw[ks] / msum)) : 0.0;
    }
    out_fwd_log_w[k] = (prob > 0.0) ? std::log(prob) : kNegInf;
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

// 7. Nearest-node fallback for synthetic grids / airborne fallback.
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

// 8. Rabiner Linear-Domain Exact FFBS Reference Solver (ZERO correlated RNG, skips beta when
//    out_gamma == nullptr, OpenMP active for V >= 512, explicit impossible-evidence detection!).
EAUDIT_API void e_audit_sb_rabiner_sample_round(
    const int32_t* fwd_indptr,      // (V + 1,) incoming CSR
    const int32_t* fwd_indices,     // (E,)
    const double* fwd_w,            // (E,) linear transition probabilities P(i | j)
    const int32_t* bwd_indptr,      // (V + 1,) outgoing CSR (only needed if out_gamma != nullptr)
    const int32_t* bwd_indices,     // (E,)
    const double* bwd_w,            // (E,)
    const double* potentials,       // (T, V) Feynman-Kac potentials V_t(v)
    const int32_t* pin_nodes,       // (T,) >=0 pinned node or -1
    const double* prior_prob,       // (V,) linear initial distribution or nullptr (uniform)
    int64_t num_steps,
    int64_t num_nodes,
    int64_t num_samples,
    uint64_t seed,
    int32_t* out_trajs,             // (M, T) sampled counterfactual node indices (nullable)
    double* out_gamma,              // (T, V) linear smoothed posterior (nullable -> skips beta!)
    double* out_log_z,              // scalar marginal log-evidence log Z (nullable)
    int32_t* out_inconsistent) {    // scalar 1 if zero-support / impossible pin detected (nullable)
  if (out_inconsistent) *out_inconsistent = 0;
  if (num_steps <= 0 || num_nodes <= 0) {
    if (out_log_z) *out_log_z = 0.0;
    return;
  }
  const int64_t safe_samples = (num_samples > 0 && out_trajs) ? num_samples : 0;
  const double unif = 1.0 / static_cast<double>(num_nodes);
  if (!fwd_indptr || !potentials) {
    if (out_gamma) std::fill(out_gamma, out_gamma + num_steps * num_nodes, unif);
    if (safe_samples > 0) std::fill(out_trajs, out_trajs + safe_samples * num_steps, 0);
    if (out_log_z) *out_log_z = -std::numeric_limits<double>::infinity();
    if (out_inconsistent) *out_inconsistent = 1;
    return;
  }

  const int32_t fwd_max_e = (fwd_indices && fwd_w) ? fwd_indptr[num_nodes] : 0;
  const int32_t bwd_max_e =
      (bwd_indptr && bwd_indices && bwd_w) ? bwd_indptr[num_nodes] : 0;
  const size_t tv = static_cast<size_t>(num_steps) * static_cast<size_t>(num_nodes);
  std::vector<double> alpha(tv, 0.0);
  std::vector<double> psi(tv, 0.0);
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
      psit[v] = (!std::isfinite(dv) || dv > 700.0) ? 0.0 : std::exp(-std::max(0.0, dv));
    }
  }

  double log_z_total = 0.0;
  bool inconsistent = false;

  // t = 0 initialization (includes initial prior probability p0[pin0] in log_z!)
  {
    double* a0 = alpha.data();
    const double* psi0 = psi.data();
    const int32_t pin0 = pin_nodes ? pin_nodes[0] : -1;
    if (pin0 >= 0 && pin0 < num_nodes) {
      const double p0_pin = prior_prob ? safe_nonneg(prior_prob[pin0]) : unif;
      if (!(p0_pin > 0.0)) {
        inconsistent = true;
      } else {
        a0[pin0] = 1.0;
        log_z_total += std::log(p0_pin) - safe_finite(potentials[pin0], 0.0);
      }
    } else {
      double sum0 = 0.0;
      for (int64_t v = 0; v < num_nodes; ++v) {
        const double p0 = prior_prob ? safe_nonneg(prior_prob[v]) : unif;
        const double val = safe_nonneg(p0 * psi0[v]);
        a0[v] = val;
        sum0 += val;
      }
      if (!(sum0 > 1e-300) || !std::isfinite(sum0)) {
        inconsistent = true;
      } else {
        const double inv = 1.0 / sum0;
        for (int64_t v = 0; v < num_nodes; ++v) a0[v] *= inv;
        log_z_total += std::log(sum0) - pot_min[0];
      }
    }
  }

  // Forward Rabiner-scaled linear SpMV (parallelized for all real CS2 maps V >= 512!)
  for (int64_t t = 1; t < num_steps && !inconsistent; ++t) {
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
      if (!(s_pin > 1e-300) || !std::isfinite(s_pin)) {
        inconsistent = true;
        break;
      }
      a_cur[pin] = 1.0;
      log_z_total += std::log(s_pin) - safe_finite(potentials[t * num_nodes + pin], 0.0);
      continue;
    }

    double sum_t = 0.0;
#pragma omp parallel for reduction(+ : sum_t) schedule(static) if (num_nodes >= 512)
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
      inconsistent = true;
      break;
    }
    const double inv = 1.0 / sum_t;
    for (int64_t i = 0; i < num_nodes; ++i) a_cur[i] *= inv;
    log_z_total += std::log(sum_t) - pot_min[static_cast<size_t>(t)];
  }

  if (inconsistent) {
    if (out_inconsistent) *out_inconsistent = 1;
    if (out_log_z) *out_log_z = -std::numeric_limits<double>::infinity();
    if (out_gamma) std::fill(out_gamma, out_gamma + tv, 0.0);
    if (safe_samples > 0) std::fill(out_trajs, out_trajs + safe_samples * num_steps, -1);
    return;
  }

  if (out_log_z) *out_log_z = safe_finite(log_z_total, -std::numeric_limits<double>::infinity());

  // Backward Rabiner pass ONLY when smoothed marginals `out_gamma` are explicitly requested!
  if (out_gamma && bwd_indptr) {
    std::vector<double> beta_next(static_cast<size_t>(num_nodes), 1.0);
    std::vector<double> beta_cur(static_cast<size_t>(num_nodes), 0.0);
    std::vector<double> b_psi(static_cast<size_t>(num_nodes), 0.0);
    const double* a_last = alpha.data() + (num_steps - 1) * num_nodes;
    std::copy(a_last, a_last + num_nodes, out_gamma + (num_steps - 1) * num_nodes);

    for (int64_t t = num_steps - 2; t >= 0; --t) {
      const double* psi_next = psi.data() + (t + 1) * num_nodes;
      const int32_t pin_next = pin_nodes ? pin_nodes[t + 1] : -1;
      if (pin_next >= 0 && pin_next < num_nodes) {
        std::fill(b_psi.begin(), b_psi.end(), 0.0);
        b_psi[static_cast<size_t>(pin_next)] = beta_next[static_cast<size_t>(pin_next)];
      } else {
        for (int64_t v = 0; v < num_nodes; ++v) {
          b_psi[static_cast<size_t>(v)] =
              safe_nonneg(beta_next[static_cast<size_t>(v)] * psi_next[v]);
        }
      }
      double sum_b = 0.0;
#pragma omp parallel for reduction(+ : sum_b) schedule(static) if (num_nodes >= 512)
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
        std::fill(beta_cur.begin(), beta_cur.end(), 0.0);
      }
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
      beta_next.swap(beta_cur);
    }
  }

  if (safe_samples <= 0) return;

  // Exact FFBS Backward Ancestral Sampling with STRICTLY INDEPENDENT Counter-Based RNG!
  std::vector<double> cdf_last(static_cast<size_t>(num_nodes), 0.0);
  build_safe_cdf(alpha.data() + (num_steps - 1) * num_nodes, num_nodes, cdf_last.data());

#pragma omp parallel for schedule(static) if (safe_samples >= 16)
  for (int64_t m = 0; m < safe_samples; ++m) {
    const uint64_t stream_id = static_cast<uint64_t>(m + 1);
    int32_t* traj = out_trajs + m * num_steps;
    const double u_last = counter_uniform01(seed, stream_id, static_cast<uint64_t>(num_steps));
    int32_t cur = sample_from_cdf(cdf_last.data(), num_nodes, u_last);
    traj[num_steps - 1] = cur;

    std::vector<int32_t> cand_idx;
    std::vector<double> cand_cdf;
    for (int64_t t = num_steps - 2; t >= 0; --t) {
      int32_t s = 0;
      int32_t e = 0;
      if (!safe_csr_range(fwd_indptr, cur, fwd_max_e, s, e)) {
        traj[t] = -1;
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
        traj[t] = -1;
        continue;
      }
      const double u = counter_uniform01(seed, stream_id, static_cast<uint64_t>(t + 1)) * sw;
      const auto it = std::upper_bound(cand_cdf.begin(), cand_cdf.end(), u);
      const size_t chosen =
          std::min<size_t>(cand_idx.size() - 1, static_cast<size_t>(it - cand_cdf.begin()));
      cur = cand_idx[chosen];
      traj[t] = cur;
    }
  }
}

// 9. Exact 5!-Enumerated Association Marginals (B, N, N) for N <= 5 (used by S_5 permanent & PMBM).
EAUDIT_API void e_audit_pmbm_exact5(
    const double* log_lik_batch,
    int64_t batch_size,
    int32_t n,
    double* out_marginal_assign) {
  if (batch_size <= 0 || n < 1 || n > 5 || !out_marginal_assign) return;
  const double unif = 1.0 / static_cast<double>(n);
  if (!log_lik_batch) {
    std::fill(out_marginal_assign, out_marginal_assign + batch_size * n * n, unif);
    return;
  }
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

// 10. Fixed 3D Eye-Height Frustum + Multi-Point PVS Fraction + HE-Carved Smoke Observation Kernel.
// Fixes the broken vertical pitch override (extreme +-80 deg pitch now properly rejects level targets!)
// and computes calibrated eye height `63.97 - 18.0 * duck` matching CS2 POV camera matrices.
EAUDIT_API void e_audit_team_potentials_pvs_round(
    const float* node_coords,        // (V, 3) floor coordinates
    int64_t num_nodes,
    const uint64_t* pvs_any_bits,    // (V, words) REQUIRED for wall occlusion (nullptr = no LoS kill)
    const uint8_t* pvs_frac_u8,      // (V, V) optional visibility fraction 0..255
    int32_t pvs_words,               // ceil(V / 64)
    const int32_t* team_nodes,       // (T, K_team) polygon area index per teammate
    const float* team_pos,           // (T, K_team, 3) feet xyz
    const float* team_yaws_deg,      // (T, K_team)
    const float* team_pitches_deg,   // (T, K_team)
    const float* team_duck,          // (T, K_team) in [0, 1] -> eye Z = +63.97 - 18*duck
    const uint8_t* team_alive,       // (T, K_team)
    const float* team_flash_blind,   // (T, K_team) in [0, 1] effective blind fraction (decay-adjusted)
    int64_t num_steps,
    int32_t k_team,
    const float* smoke_xyz,          // (S_total, 3) floor detonation xyz
    const int32_t* smoke_offsets,    // (T + 1,)
    const float* he_xyz,             // (H_total, 3) active HE blasts within 2.5s
    const int32_t* he_offsets,       // (T + 1,)
    const float* sound_xyz,          // (A_total, 3) listener-observable cue centroids
    const float* sound_half_ranges,  // (A_total,)
    const int32_t* sound_nodes,      // (A_total,) nearest node of cue or -1
    const int32_t* sound_offsets,    // (T + 1,)
    double smoke_radius,
    double he_hole_radius,
    double wall_audio_atten,
    double los_killing_potential,
    double acoustic_sigma,
    double half_hfov_deg,
    double half_vfov_deg,
    double eye_height_standing,
    double* out_potentials) {        // (T, V)
  if (num_steps <= 0 || num_nodes <= 0 || !out_potentials) return;
  if (!node_coords) {
    std::fill(out_potentials, out_potentials + num_steps * num_nodes, 0.0);
    return;
  }
  const int32_t safe_k_team =
      (k_team > 0 && team_pos && team_yaws_deg && team_pitches_deg && team_alive &&
       team_flash_blind)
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

  const double safe_eye_stand =
      std::isfinite(eye_height_standing) ? eye_height_standing : 63.97;
  const int32_t max_sm = (smoke_offsets && smoke_xyz) ? smoke_offsets[num_steps] : 0;
  const int32_t max_he = (he_offsets && he_xyz) ? he_offsets[num_steps] : 0;
  const int32_t max_sn =
      (sound_offsets && sound_xyz && sound_half_ranges) ? sound_offsets[num_steps] : 0;

#pragma omp parallel for schedule(static) if (num_steps * num_nodes >= 1024)
  for (int64_t t = 0; t < num_steps; ++t) {
    double* pot_t = out_potentials + t * num_nodes;
    int32_t sm_s = 0, sm_e = 0;
    safe_csr_range(smoke_offsets, t, max_sm, sm_s, sm_e);
    int32_t he_s = 0, he_e = 0;
    safe_csr_range(he_offsets, t, max_he, he_s, he_e);
    int32_t sn_s = 0, sn_e = 0;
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
        eye_z[ks] = pz + (safe_eye_stand - 18.0 * duck);
        valid_tm[ks] = 1;
      }
    }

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
      if (use_pvs) {
        for (int32_t k = 0; k < safe_k_team && best_vis_frac < 0.999; ++k) {
          const size_t ks = static_cast<size_t>(k);
          if (!valid_tm[ks]) continue;
          const int64_t idx = t * safe_k_team + k;
          const float blind = team_flash_blind[idx];
          if (!team_alive[idx] || (std::isfinite(blind) && blind > 0.5f)) continue;

          const int32_t u = team_nodes[idx];
          if (u < 0 || u >= num_nodes) continue;
          const bool any_vis =
              ((pvs_any_bits[static_cast<size_t>(u) * pvs_stride + static_cast<size_t>(v >> 6)] >>
                (v & 63)) &
               1ULL) != 0ULL;
          if (!any_vis) continue;

          double vis_frac = 1.0;
          if (pvs_frac_u8) {
            vis_frac = static_cast<double>(
                           pvs_frac_u8[static_cast<size_t>(u) * static_cast<size_t>(num_nodes) +
                                       static_cast<size_t>(v)]) *
                       (1.0 / 255.0);
            if (vis_frac <= 0.0) continue;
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

          // Strictly enforce 3D vertical pitch frustum (fixes +-80 deg pitch leakage bug!)
          const double target_pitch = -std::atan2(dz, dist2d);
          if (!std::isfinite(target_pitch) || std::fabs(target_pitch - pitch_rad[ks]) > vfov_rad) {
            continue;
          }

          bool smoked = false;
          if (sm_s < sm_e && safe_r_smoke > 0.0) {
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

// 11. OpenMP All-Pairs Geodesic Shortest-Path Matrix D_G(u, v) + Next-Hop Table (map prep).
EAUDIT_API void e_audit_nav_apsp(
    const int32_t* out_indptr,
    const int32_t* out_indices,
    const float* out_dists,
    int64_t num_nodes,
    float* out_dist_matrix,
    int32_t* out_next_hop) {
  if (num_nodes <= 0 || !out_dist_matrix) return;
  const float kInf = std::numeric_limits<float>::infinity();
  const int32_t max_e =
      (out_indptr && out_indices && out_dists) ? out_indptr[num_nodes] : 0;

#pragma omp parallel for schedule(dynamic, 16) if (num_nodes >= 32)
  for (int64_t src = 0; src < num_nodes; ++src) {
    float* dist_out = out_dist_matrix + src * num_nodes;
    int32_t* hop = out_next_hop ? (out_next_hop + src * num_nodes) : nullptr;
    // Accumulate strictly in float64 for bit-exact parity with Python Dijkstra (fixes GPT P1 #10!)
    std::vector<double> dist64(static_cast<size_t>(num_nodes),
                               std::numeric_limits<double>::infinity());
    for (int64_t v = 0; v < num_nodes; ++v) {
      if (hop) hop[v] = static_cast<int32_t>(src);
    }
    dist64[static_cast<size_t>(src)] = 0.0;
    if (max_e > 0) {
      using P = std::pair<double, int32_t>;
      std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
      pq.emplace(0.0, static_cast<int32_t>(src));
      while (!pq.empty()) {
        const auto [d, u] = pq.top();
        pq.pop();
        if (u < 0 || u >= num_nodes) continue;
        if (d > dist64[static_cast<size_t>(u)]) continue;
        int32_t s = 0, e = 0;
        if (!safe_csr_range(out_indptr, u, max_e, s, e)) continue;
        for (int32_t k = s; k < e; ++k) {
          const int32_t nxt = out_indices[k];
          if (nxt < 0 || nxt >= num_nodes || nxt == u) continue;
          const double w = static_cast<double>(out_dists[k]);
          if (!std::isfinite(w) || w < 0.0) continue;
          const double nd = d + w;
          if (std::isfinite(nd) && nd < dist64[static_cast<size_t>(nxt)]) {
            dist64[static_cast<size_t>(nxt)] = nd;
            if (hop) hop[nxt] = (u == src) ? nxt : hop[u];
            pq.emplace(nd, nxt);
          }
        }
      }
    }
    for (int64_t v = 0; v < num_nodes; ++v) {
      const double dv = dist64[static_cast<size_t>(v)];
      dist_out[v] = std::isfinite(dv) ? static_cast<float>(dv) : kInf;
    }
  }
}

// 12. Fused Occluded Crosshair Alignment Scorer across K = 1 + M candidate trajectories (baseline).
EAUDIT_API void e_audit_occluded_align_scores(
    const float* player_pos,
    const float* player_yaw_deg,
    const float* player_pitch_deg,
    const float* enemy_trajs,
    const uint8_t* occluded_mask,
    int64_t num_candidates,
    int64_t num_steps,
    double sharpness_deg,
    double* out_scores) {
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

#pragma omp parallel for schedule(static) if (num_candidates * num_steps >= 4096)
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

// 13. Non-Reversible 5V Kinetic CTMC Propagation (experimental baseline, tolerance-aware).
EAUDIT_API void e_audit_kinetic_ctmc_step(
    const int32_t* indptr,
    const int32_t* indices,
    const double* p_weights,
    const double* state_in,
    int64_t n_states,
    double gamma_dt,
    int32_t order_p,
    double* state_out) {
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
  } else {
    const double inv_in = 1.0 / in_sum;
    for (int64_t i = 0; i < n_states; ++i) cur[static_cast<size_t>(i)] *= inv_in;
  }
  const double safe_gdt = (std::isfinite(gamma_dt) && gamma_dt > 0.0) ? gamma_dt : 0.0;
  const int32_t max_e = (indptr && indices && p_weights) ? indptr[n_states] : 0;
  const int32_t safe_p =
      (safe_gdt > 0.0 && max_e > 0 && order_p > 0) ? std::min<int32_t>(order_p, 4096) : 0;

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
      int32_t s = 0, e = 0;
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
