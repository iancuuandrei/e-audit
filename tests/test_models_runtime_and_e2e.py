"""Adversarial Models, Graph-Wiring, CRF Norm, FP16, Exact Resume & Non-Inert Eval Tests."""

from __future__ import annotations

import ast
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from e_audit.cli import build_synthetic_smoke_arena, simulate_synthetic_smoke_round
from e_audit.config import MODEL_PRESETS
from e_audit.eval.audit import audit_round_path_a
from e_audit.eval.visualizer import export_forensic_round_bundle
from e_audit.experimental import (
    Exact5PMBMFilter,
    HybridNorMuonAdamW,
    KineticNavBridge5V,
    RandomizedPhantomProbeAuditor,
)
from e_audit.experimental.kinetic_ctmc import min_poisson_order
from e_audit.models.action_nuisance import CleanActionNuisanceNet
from e_audit.models.enemy_world import EnemyWorldNet, log_matrix_permanent, sigreg_loss
from e_audit.physics.maps import MapContext, build_grid_map_context
from e_audit.runtime.checkpointing import (
    CheckpointDigestMismatchError,
    ConfigMismatchError,
    load_latest_verified_checkpoint,
    load_verified_checkpoint,
    receipt_path_for,
    save_atomic_checkpoint,
)


def _permute_map_context(ctx: MapContext, perm: NDArray[np.int64]) -> MapContext:
    v = ctx.num_nodes
    inv_perm = np.argsort(perm)
    inc: list[list[tuple[int, float]]] = [[] for _ in range(v)]
    for old_dst in range(v):
        new_dst = int(perm[old_dst])
        s, e = int(ctx.indptr[old_dst]), int(ctx.indptr[old_dst + 1])
        for k in range(s, e):
            inc[new_dst].append((int(perm[int(ctx.indices[k])]), float(ctx.edge_dists[k])))
    ip = [0]
    idx_l: list[int] = []
    d_l: list[float] = []
    for new_dst in range(v):
        for new_src, d in sorted(inc[new_dst]):
            idx_l.append(new_src)
            d_l.append(d)
        ip.append(len(idx_l))
    return MapContext(
        map_name=ctx.map_name + "_perm",
        map_build=ctx.map_build,
        area_ids=ctx.area_ids[inv_perm],
        coords=ctx.coords[inv_perm],
        area_sizes=ctx.area_sizes[inv_perm],
        is_ladder_area=ctx.is_ladder_area[inv_perm],
        indptr=np.asarray(ip, dtype=np.int32),
        indices=np.asarray(idx_l, dtype=np.int32),
        edge_dists=np.asarray(d_l, dtype=np.float32),
        tri_v0=ctx.tri_v0,
        tri_v1=ctx.tri_v1,
        tri_v2=ctx.tri_v2,
        tri_area_idx=perm[ctx.tri_area_idx].astype(np.int32),
        grid_indptr=ctx.grid_indptr,
        grid_tri_ids=ctx.grid_tri_ids,
        grid_origin_x=ctx.grid_origin_x,
        grid_origin_y=ctx.grid_origin_y,
        grid_inv_cell_size=ctx.grid_inv_cell_size,
        grid_nx=ctx.grid_nx,
        grid_ny=ctx.grid_ny,
    )


def test_graph_equivariance_wiring_and_non_zero_gnn_gradients() -> None:
    """GPT P0.9 & Opus P0.4 Gate: swapping map graph OR sighting areas MUST change q_hat/p_hat,
    AND 100% of `graph_encoder` parameters MUST receive non-zero gradients from tactical losses!
    """
    torch.manual_seed(0)
    cfg = MODEL_PRESETS["tiny"]
    wm = EnemyWorldNet(cfg)
    am = CleanActionNuisanceNet(cfg)

    ctx_a = build_grid_map_context(4, 4, spacing_units=128.0)
    ctx_b = build_grid_map_context(3, 3, spacing_units=128.0)
    perm = np.random.default_rng(42).permutation(ctx_a.num_nodes).astype(np.int64)
    ctx_perm = _permute_map_context(ctx_a, perm)

    nf_a = torch.from_numpy(ctx_a.build_map_invariant_node_features())
    nf_p = torch.from_numpy(ctx_perm.build_map_invariant_node_features())
    assert torch.allclose(nf_p[perm], nf_a, atol=1e-5)

    es_a, ed_a, ef_a = (torch.from_numpy(x) for x in ctx_a.build_reachable_graph(max_hops=2))
    es_b, ed_b, ef_b = (torch.from_numpy(x) for x in ctx_b.build_reachable_graph(max_hops=2))
    mc_a = torch.from_numpy(ctx_a.coords)
    mc_b = torch.from_numpy(ctx_b.coords)

    tf = torch.randn(1, 6, 5, 12)
    pf = torch.randn(1, 6, 8)
    ac = torch.randn(1, 6, 5, 4)
    sa = torch.full((1, 6, 5), 2.0)
    oa = torch.zeros((1, 6, 5), dtype=torch.long)
    sia1 = torch.full((1, 6, 5), 1, dtype=torch.long)
    sia2 = torch.full((1, 6, 5), 5, dtype=torch.long)

    wm.eval()
    am.eval()
    with torch.no_grad():
        out_a = wm(
            node_feat=nf_a,
            edge_src=es_a,
            edge_dst=ed_a,
            edge_feat=ef_a,
            team_features=tf,
            public_features=pf,
            acoustic_cues=ac,
            sighting_age_sec=sa,
            observer_areas=oa,
            sighting_areas=sia1,
            map_coords=mc_a,
        )
        out_b = wm(
            node_feat=torch.from_numpy(ctx_b.build_map_invariant_node_features()),
            edge_src=es_b,
            edge_dst=ed_b,
            edge_feat=ef_b,
            team_features=tf,
            public_features=pf,
            acoustic_cues=ac,
            sighting_age_sec=sa,
            observer_areas=oa,
            sighting_areas=sia1,
            map_coords=mc_b,
        )
        out_s2 = wm(
            node_feat=nf_a,
            edge_src=es_a,
            edge_dst=ed_a,
            edge_feat=ef_a,
            team_features=tf,
            public_features=pf,
            acoustic_cues=ac,
            sighting_age_sec=sa,
            observer_areas=oa,
            sighting_areas=sia2,
            map_coords=mc_a,
        )
        assert not torch.allclose(out_a["tactical_sector_logits"], out_b["tactical_sector_logits"])
        assert not torch.allclose(out_a["tactical_dist_logits"], out_b["tactical_dist_logits"])
        assert not torch.allclose(out_a["macro_sector_logits"], out_b["macro_sector_logits"])
        assert not torch.allclose(out_a["clearing_threat_logits"], out_b["clearing_threat_logits"])
        assert not torch.allclose(out_a["tactical_sector_logits"], out_s2["tactical_sector_logits"])
        assert not torch.allclose(out_a["macro_sector_logits"], out_s2["macro_sector_logits"])

        a1 = am(tf, pf, ac, sa, node_feat=nf_a, observer_areas=oa, sighting_areas=sia1)
        a2 = am(tf, pf, ac, sa, node_feat=nf_a, observer_areas=oa, sighting_areas=sia2)
        assert not torch.allclose(a1["aim_log_probs"], a2["aim_log_probs"])
        for ch_key in (
            "aim_log_probs",
            "readiness_log_probs",
            "rotation_log_probs",
            "clearing_log_probs",
            "utility_log_probs",
        ):
            assert ch_key in a1
            assert torch.allclose(torch.exp(a1[ch_key]).sum(dim=-1), torch.ones(1, 6, 5), atol=1e-5)

    # Backprop strictly through tactical heads -> 100% of graph_encoder params get nonzero grad!
    wm.train()
    wm.zero_grad()
    out_grad = wm(
        node_feat=nf_a,
        edge_src=es_a,
        edge_dst=ed_a,
        edge_feat=ef_a,
        team_features=tf,
        public_features=pf,
        acoustic_cues=ac,
        sighting_age_sec=sa,
        observer_areas=oa,
        sighting_areas=sia1,
        map_coords=mc_a,
    )
    (
        out_grad["tactical_sector_logits"].square().mean()
        + out_grad["tactical_dist_logits"].square().mean()
        + out_grad["macro_sector_logits"].square().mean()
        + out_grad["clearing_threat_logits"].square().mean()
    ).backward()
    for name, p in wm.graph_encoder.named_parameters():
        assert p.grad is not None and float(p.grad.abs().sum().item()) > 0.0, (
            f"Zero GNN grad on {name}!"
        )


def test_gpt_p08_exhaustive_crf_path_normalization_and_rectangular_permanent() -> None:
    """GPT P0.8: 2-state self-loop mass=1, missing-init mass=1, rect (1x2) NLL=log(2)."""
    cfg = MODEL_PRESETS["tiny"]
    wm = EnemyWorldNet(cfg).eval()

    # 1. Two-state self-loop-only graph: all 4 length-2 paths MUST sum to exact 1.000000!
    init_lp = torch.log(torch.tensor([[[[0.3, 0.7]]]], dtype=torch.float32))  # (1, 1, 1, 2)
    edge_lp = torch.zeros((1, 1, 1, 2), dtype=torch.float32)  # self-loops 0->0 and 1->1 have p=1
    es = torch.tensor([0, 1], dtype=torch.long)
    ed = torch.tensor([0, 1], dtype=torch.long)
    alive = torch.ones((1, 2, 1), dtype=torch.bool)

    mass_4 = 0.0
    for a0, a1 in itertools.product(range(2), repeat=2):
        areas = torch.tensor([[[a0], [a1]]], dtype=torch.long)
        ll = wm.compute_path_log_likelihoods(
            init_lp, edge_lp, es, ed, areas, alive, escape_prob=0.1
        )
        mass_4 += math.exp(float(ll.item()))
    assert abs(mass_4 - 1.0) < 1e-6, f"2-state path likelihood unnormalized: {mass_4}"

    # 2. Missing initial observation `[-1, 0]` and `[-1, 1]` MUST sum to exact 1.0 (NOT 2.0!)
    mass_miss = 0.0
    for a1 in (0, 1):
        areas = torch.tensor([[[-1], [a1]]], dtype=torch.long)
        ll = wm.compute_path_log_likelihoods(
            init_lp, edge_lp, es, ed, areas, alive, escape_prob=0.1
        )
        mass_miss += math.exp(float(ll.item()))
    assert abs(mass_miss - 1.0) < 1e-6, f"Missing-init path likelihood unnormalized: {mass_miss}"

    # 2b. GPT R2 P2: isolated zero-out-degree graph & duplicate edges ALSO normalize to exact 1.0!
    es_empty = torch.empty(0, dtype=torch.long)
    ed_empty = torch.empty(0, dtype=torch.long)
    el_empty = torch.empty((1, 1, 1, 0), dtype=torch.float32)
    mass_empty = 0.0
    for a0, a1 in itertools.product(range(2), repeat=2):
        areas = torch.tensor([[[a0], [a1]]], dtype=torch.long)
        ll = wm.compute_path_log_likelihoods(init_lp, el_empty, es_empty, ed_empty, areas, alive)
        mass_empty += math.exp(float(ll.item()))
    assert abs(mass_empty - 1.0) < 1e-6, f"Empty-graph path likelihood unnormalized: {mass_empty}"

    es_dup = torch.tensor([0, 0, 1], dtype=torch.long)
    ed_dup = torch.tensor([0, 0, 1], dtype=torch.long)
    el_dup = torch.log(torch.tensor([[[[0.5, 0.5, 1.0]]]], dtype=torch.float32))
    mass_dup = 0.0
    for a0, a1 in itertools.product(range(2), repeat=2):
        areas = torch.tensor([[[a0], [a1]]], dtype=torch.long)
        ll = wm.compute_path_log_likelihoods(init_lp, el_dup, es_dup, ed_dup, areas, alive)
        mass_dup += math.exp(float(ll.item()))
    assert abs(mass_dup - 1.0) < 1e-6, f"Duplicate-edge path likelihood unnormalized: {mass_dup}"

    # 3. Rectangular N=1, R=2 role assignment with path probs (0.1, 0.9) -> exact NLL == log(2)!
    plan_lp = torch.zeros((1, 1), dtype=torch.float32)
    role_w = torch.zeros((1, 1, 1, 2), dtype=torch.float32)
    path_ll_1 = torch.log(torch.tensor([[[[0.1, 0.9]]]], dtype=torch.float32))
    path_ll_2 = torch.log(torch.tensor([[[[0.9, 0.1]]]], dtype=torch.float32))
    nll_1 = float(wm.exact_permanent_joint_nll(plan_lp, role_w, path_ll_1).item())
    nll_2 = float(wm.exact_permanent_joint_nll(plan_lp, role_w, path_ll_2).item())
    assert abs(nll_1 - math.log(2.0)) < 1e-6
    assert abs(nll_2 - math.log(2.0)) < 1e-6

    # 4. Exact 3x3 permanent & SIGReg gradient check (non-standardized!)
    log_b = torch.randn(3, 3, dtype=torch.float64)
    q_tab = torch.softmax(torch.randn(3, 2, dtype=torch.float64), dim=-1)
    log_den = log_matrix_permanent(log_b)
    tot = 0.0
    for wt in itertools.product(range(2), repeat=3):
        ll = torch.stack([torch.log(q_tab)[:, wt[i]] for i in range(3)], dim=0)
        tot += math.exp(float((log_matrix_permanent(log_b + ll) - log_den).item()))
    assert abs(tot - 1.0) < 1e-12
    z = torch.randn(32, 16, requires_grad=True)
    sl = sigreg_loss(z, num_slices=64)
    sl.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()


@pytest.mark.parametrize("amp_dtype", [torch.float16, torch.bfloat16])
def test_gpt_p010_fp16_and_bf16_autocast_forward_backward(amp_dtype: torch.dtype) -> None:
    """GPT P0.10 & Opus P1 #11 Gate: FP16 and BF16 autocast MUST NOT overflow `c10::Half`!"""
    cfg = MODEL_PRESETS["tiny"]
    wm = EnemyWorldNet(cfg)
    am = CleanActionNuisanceNet(cfg)
    ctx = build_grid_map_context(4, 4, spacing_units=128.0)
    nf = torch.from_numpy(ctx.build_map_invariant_node_features())
    es, ed, ef = (torch.from_numpy(x) for x in ctx.build_reachable_graph(max_hops=2))
    mc = torch.from_numpy(ctx.coords)

    tf = torch.randn(1, 6, 5, 12)
    pf = torch.randn(1, 6, 8)
    ac = torch.randn(1, 6, 5, 4)
    sa = torch.full((1, 6, 5), 1.0)
    oa = torch.zeros((1, 6, 5), dtype=torch.long)
    sia = torch.ones((1, 6, 5), dtype=torch.long)
    en_a = torch.zeros((1, 6, 5), dtype=torch.long)
    en_al = torch.ones((1, 6, 5), dtype=torch.bool)

    with torch.amp.autocast(device_type="cpu", dtype=amp_dtype):
        wo = wm(
            node_feat=nf,
            edge_src=es,
            edge_dst=ed,
            edge_feat=ef,
            team_features=tf,
            public_features=pf,
            acoustic_cues=ac,
            sighting_age_sec=sa,
            observer_areas=oa,
            sighting_areas=sia,
            map_coords=mc,
        )
        ao = am(tf, pf, ac, sa, node_feat=nf, observer_areas=oa, sighting_areas=sia)
        pll = wm.compute_path_log_likelihoods(
            wo["init_log_probs"], wo["edge_log_probs"], es, ed, en_a, en_al
        )
        loss = (
            wm.exact_permanent_joint_nll(wo["plan_log_probs"], wo["role_log_weights"], pll)
            + wo["tactical_sector_logits"].square().mean()
            + ao["aim_log_probs"].square().mean()
        )
    assert wo["init_log_probs"].dtype == torch.float32
    assert torch.isfinite(loss)
    loss.backward()
    for p in list(wm.parameters()) + list(am.parameters()):
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_exact_parameter_resume_parity_halftime_eval_and_non_inert_ablations(
    tmp_path: Path,
) -> None:
    """GPT P1 #8 (exact weights on resume!), P0.5/P0.6/P0.11 & Opus P0.2/P0.3/P1 #1 Gate!"""
    cfg = MODEL_PRESETS["tiny"]
    m1 = CleanActionNuisanceNet(cfg)
    opt1 = torch.optim.AdamW(m1.parameters(), lr=1e-3)
    ckpt = tmp_path / "ckpt.pt"
    bak = tmp_path / "ckpt.prev.pt"
    save_atomic_checkpoint(
        ckpt, model=m1, optimizer=opt1, cfg=cfg, step=1, epoch=0, split_manifest_sha256="abc123"
    )
    # Empty expected split_manifest_sha256 MUST fail (GPT P2!)
    with pytest.raises(ConfigMismatchError):
        load_verified_checkpoint(ckpt, model=m1, cfg=cfg, split_manifest_sha256="")

    receipt_path_for(ckpt).unlink()
    with pytest.raises(CheckpointDigestMismatchError):
        load_verified_checkpoint(ckpt, model=m1, cfg=cfg)

    save_atomic_checkpoint(
        ckpt,
        model=m1,
        optimizer=opt1,
        cfg=cfg,
        step=1,
        epoch=0,
        backup_path=bak,
        split_manifest_sha256="h1",
    )
    save_atomic_checkpoint(
        ckpt,
        model=m1,
        optimizer=opt1,
        cfg=cfg,
        step=2,
        epoch=0,
        backup_path=bak,
        split_manifest_sha256="h1",
    )
    ckpt.write_bytes(b"corrupted")
    with pytest.warns(RuntimeWarning):
        p_rec = load_latest_verified_checkpoint(
            ckpt, bak, model=m1, cfg=cfg, split_manifest_sha256="h1"
        )
    assert int(p_rec["step"]) == 1

    scripts_dir = str(Path("scripts").resolve())
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from evaluate_audit import (  # type: ignore[import-not-found]
        evaluate_shards,
        run_experiments_matrix,
    )
    from prepare_shards import prepare_synthetic_smoke_shards  # type: ignore[import-not-found]
    from train_world_model import train_path_a  # type: ignore[import-not-found]

    shards_dir = tmp_path / "shards"
    prepare_synthetic_smoke_shards(shards_dir, cfg, rounds_per_split=2)

    # 1. GPT P1 #8: Uninterrupted `0..6` vs Pause at `3` (`total_steps=6`) & Resume `3..6`
    #    MUST produce BIT-FOR-BIT IDENTICAL model parameters & applied LRs!
    #    Pin single CPU thread to eliminate non-associative multithreaded scatter_add_ jitter.
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        ckpt_u = tmp_path / "run_u"
        sum_u = train_path_a(
            shards_dir=shards_dir,
            checkpoint_dir=ckpt_u,
            cfg=cfg,
            steps=6,
            total_steps=6,
            save_every=3,
            resume_mode="never",
            device_arg="cpu",
            seed=11,
        )
        ckpt_r = tmp_path / "run_r"
        train_path_a(
            shards_dir=shards_dir,
            checkpoint_dir=ckpt_r,
            cfg=cfg,
            steps=3,
            total_steps=6,
            save_every=3,
            resume_mode="never",
            device_arg="cpu",
            seed=11,
        )
        sum_r = train_path_a(
            shards_dir=shards_dir,
            checkpoint_dir=ckpt_r,
            cfg=cfg,
            steps=6,
            total_steps=6,
            save_every=3,
            resume_mode="required",
            device_arg="cpu",
            seed=11,
        )
    finally:
        torch.set_num_threads(prev_threads)

    assert sum_u["completed_target_updates"] and sum_r["completed_target_updates"]
    assert "val_loss" in sum_u["val_metrics"]
    assert abs(float(sum_u["final_lr"]) - float(sum_r["final_lr"])) < 1e-12
    # Backup ring MUST hold step 3 (NOT clobbered by a duplicate save of step 6!)
    bak_payload = torch.load(
        ckpt_r / "world_latest.prev.pt", map_location="cpu", weights_only=False
    )
    assert int(bak_payload["update_steps"]) == 3

    w_u = torch.load(ckpt_u / "world_latest.pt", map_location="cpu", weights_only=False)["model"]
    w_r = torch.load(ckpt_r / "world_latest.pt", map_location="cpu", weights_only=False)["model"]
    for k in w_u:
        assert torch.equal(w_u[k], w_r[k]), f"Bitwise weight divergence on resume for {k}!"

    # 2. GPT R2 P0.1/P0.2/P0.4 & Opus R2 P0:
    #    - Eval-only budget change does NOT break `config_sha256` on trained checkpoints!
    import dataclasses

    cfg_b48 = dataclasses.replace(cfg, aim_decision_budget=48, alpha_fpr=0.01)
    assert (
        evaluate_shards(
            shards_dir=shards_dir, cfg=cfg_b48, checkpoint_dir=ckpt_r, eval_splits=("val",)
        )["nuisance_source"]
        == "trained_models"
    )

    #    - Strict `--splits` fails loudly if ANY requested split is missing (even if 1 exists)!
    with pytest.raises(RuntimeError, match="missing splits"):
        evaluate_shards(shards_dir=shards_dir, cfg=cfg, eval_splits=("cal", "nonexistent_split"))

    # Write synthetic CS2CD-style annotation file matching `test_esp` match_id & verify AUROC join!
    man = json.loads((shards_dir / "split_manifest.json").read_text(encoding="utf-8"))
    # Verify POSIX forward-slash paths & per-shard SHA-256 present on every entry
    assert all("\\" not in e["shard_relpath"] and e.get("shard_sha256") for e in man["entries"])
    esp_mids = sorted({e["match_id"] for e in man["entries"] if e["split"] == "test_esp"})
    clean_mids = sorted({e["match_id"] for e in man["entries"] if e["split"] == "test_clean"})
    ann_file = tmp_path / "ann.json"
    ann_payload = {
        mid: {"cheater_steamids": ["sim_p0"], "partition": "cs2cd_with_cheater"} for mid in esp_mids
    }
    ann_payload.update(
        {mid: {"cheater_steamids": [], "partition": "cs2cd_no_cheater"} for mid in clean_mids}
    )
    ann_file.write_text(json.dumps(ann_payload), encoding="utf-8")

    # Stage 2 (`val`/`dev`-only) MUST NOT expose annotations!
    ev_val_only = evaluate_shards(
        shards_dir=shards_dir,
        cfg=cfg,
        checkpoint_dir=ckpt_r,
        eval_splits=("val",),
        annotations_path=ann_file,
    )
    assert ev_val_only["splits"]["val"]["annotations"] == {}

    ev_res = evaluate_shards(
        shards_dir=shards_dir, cfg=cfg, checkpoint_dir=ckpt_r, annotations_path=ann_file
    )
    assert ev_res["splits"]["test_esp"]["num_independent_matches"] == 2
    assert ev_res["splits"]["test_esp"]["num_audited_accounts"] == 20
    assert ev_res["splits"]["test_esp"]["annotations"]["num_cheater_accounts"] == 2
    assert ev_res["splits"]["test_esp"]["annotations"]["unmatched_cheater_accounts"] == 0
    assert "pro" in ev_res["split_conformal_by_domain"]

    # 3. GPT R2 P0.11 & Opus R2 P1: Non-inert `experiments.yaml` + fail-closed missing base ckpt!
    mat_nockpt = run_experiments_matrix(
        experiments_yaml=Path("configs/experiments.yaml"),
        shards_dir=shards_dir,
        cfg=cfg,
        checkpoint_dir=None,
        pvs_cache_dir=None,
        annotations_path=None,
        cal_contamination=0.0,
        device_arg="cpu",
    )["ablation_results"]
    assert mat_nockpt["A3_no_acoustic_obs"]["status"] == "skipped_missing_matched_checkpoint"
    assert mat_nockpt["A5_no_teammate_state"]["status"] == "skipped_missing_matched_checkpoint"
    assert mat_nockpt["A6_ecrt_comparator"]["nuisance_source"] == "ffbs_smoother"
    assert (
        mat_nockpt["A8_empirical_trajectory_bank"]["nuisance_source"] == "empirical_trajectory_bank"
    )
    assert (
        "bank_coverage_fraction"
        in mat_nockpt["A8_empirical_trajectory_bank"]["splits"]["test_clean"]
    )

    mat = run_experiments_matrix(
        experiments_yaml=Path("configs/experiments.yaml"),
        shards_dir=shards_dir,
        cfg=cfg,
        checkpoint_dir=ckpt_r,
        pvs_cache_dir=None,
        annotations_path=None,
        cal_contamination=0.0,
        device_arg="cpu",
    )["ablation_results"]
    assert mat["A0_copula_world_4hz"]["status"] == "executed"
    assert mat["A1_world_8hz_rate"]["status"] == "skipped_missing_matched_shards"
    assert mat["A2_jepa_sigreg_aux"]["status"] == "skipped_missing_matched_checkpoint"
    assert mat["A4_no_smoke_occlusion"]["status"] == "skipped_missing_matched_shards"
    assert mat["A5_no_teammate_state"]["status"] == "executed"

    # 4. GPT R2 P0.4: Copying a `test_esp` NPZ over a `train` NPZ MUST fail shard SHA-256 verify!
    train_entry = next(e for e in man["entries"] if e["split"] == "train")
    esp_entry = next(e for e in man["entries"] if e["split"] == "test_esp")
    train_p = shards_dir / train_entry["shard_relpath"]
    orig_bytes = train_p.read_bytes()
    try:
        train_p.write_bytes((shards_dir / esp_entry["shard_relpath"]).read_bytes())
        with pytest.raises(ValueError, match="Shard content tamper/mismatch"):
            evaluate_shards(shards_dir=shards_dir, cfg=cfg, eval_splits=("train",))
    finally:
        train_p.write_bytes(orig_bytes)

    # 5. GPT R3 P0.3 & P1s:
    #    - Incomplete checkpoint MUST fail closed on locked `test_esp` eval!
    #    - Cross-GPU empty `{}` GradScaler payload MUST load cleanly into enabled GradScaler!
    #    - JEPA + SIGReg resume with periodic `eval_every` validation MUST match bitwise!
    inc_dir = tmp_path / "incomplete_ckpt"
    inc_dir.mkdir()
    joint_inc = torch.nn.ModuleDict(
        {"world": EnemyWorldNet(cfg), "action": CleanActionNuisanceNet(cfg)}
    )
    opt_inc = torch.optim.AdamW(joint_inc.parameters(), lr=1e-3)
    save_atomic_checkpoint(
        inc_dir / "world_latest.pt",
        model=joint_inc,
        optimizer=opt_inc,
        cfg=cfg,
        step=1,
        update_steps=1,
        epoch=0,
        split_manifest_sha256=man["split_manifest_sha256"],
        extra_meta={"target_updates": 6000, "completed_target_updates": False},
        scaler=torch.amp.GradScaler("cpu", enabled=False),
    )
    with pytest.raises(RuntimeError, match="incomplete checkpoint"):
        evaluate_shards(
            shards_dir=shards_dir, cfg=cfg, checkpoint_dir=inc_dir, eval_splits=("test_esp",)
        )
    # Dev/val split or explicit override succeeds AND empty scaler loads into enabled GradScaler!
    assert (
        evaluate_shards(
            shards_dir=shards_dir,
            cfg=cfg,
            checkpoint_dir=inc_dir,
            eval_splits=("val",),
            account_scores_out=tmp_path / "val_accts.json",
        )["nuisance_source"]
        == "trained_models"
    )
    val_accts = json.loads((tmp_path / "val_accts.json").read_text(encoding="utf-8"))["accounts"]
    assert len(val_accts) > 0
    load_verified_checkpoint(
        inc_dir / "world_latest.pt",
        model=joint_inc,
        cfg=cfg,
        split_manifest_sha256=man["split_manifest_sha256"],
        scaler=torch.amp.GradScaler("cpu", enabled=True),
    )

    # Exact JEPA + SIGReg bitwise resume EVEN WITH `eval_every=2` validation!
    cfg_jepa = dataclasses.replace(cfg, jepa_aux_weight=0.1, sigreg_weight=0.05)
    prev_th2 = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        j_u = tmp_path / "jepa_u"
        train_path_a(
            shards_dir=shards_dir,
            checkpoint_dir=j_u,
            cfg=cfg_jepa,
            steps=4,
            total_steps=4,
            save_every=2,
            eval_every=2,
            log_every=0,
            resume_mode="never",
            device_arg="cpu",
            seed=29,
        )
        j_r = tmp_path / "jepa_r"
        train_path_a(
            shards_dir=shards_dir,
            checkpoint_dir=j_r,
            cfg=cfg_jepa,
            steps=2,
            total_steps=4,
            save_every=2,
            eval_every=2,
            log_every=0,
            resume_mode="never",
            device_arg="cpu",
            seed=29,
        )
        train_path_a(
            shards_dir=shards_dir,
            checkpoint_dir=j_r,
            cfg=cfg_jepa,
            steps=4,
            total_steps=4,
            save_every=2,
            eval_every=2,
            log_every=0,
            resume_mode="required",
            device_arg="cpu",
            seed=29,
        )
    finally:
        torch.set_num_threads(prev_th2)
    wj_u = torch.load(j_u / "world_latest.pt", map_location="cpu", weights_only=False)["model"]
    wj_r = torch.load(j_r / "world_latest.pt", map_location="cpu", weights_only=False)["model"]
    for k in wj_u:
        assert torch.equal(wj_u[k], wj_r[k]), f"JEPA+SIGReg val RNG drift on resume for {k}!"

    # Verify real trained checkpoint loads cleanly into `audit_round_path_a` + visualizer!
    wm_tr = EnemyWorldNet(cfg).eval()
    am_tr = CleanActionNuisanceNet(cfg).eval()
    joint_tr = torch.nn.ModuleDict({"world": wm_tr, "action": am_tr})
    joint_tr.load_state_dict(w_r)
    arena = build_synthetic_smoke_arena()
    rnd = simulate_synthetic_smoke_round(arena, steps=12, esp_tracking=False, seed=7)
    sums, views = audit_round_path_a(rnd, arena, cfg, world_model=wm_tr, action_model=am_tr, seed=7)
    bundle = export_forensic_round_bundle(
        tmp_path / "forensic.json",
        map_ctx=arena,
        ticks=views.ticks,
        player_xyz=views.player_xyz[:, 0],
        true_enemy_xyz=views.enemy_xyz[:, 0],
        counterfactual_xyz=np.zeros((4, views.ticks.shape[0], 3), dtype=np.float32),
        round_evalue=sums[0].copula_combined_evalue,
        cum_log_wealth=0.0,
        channel_evalues=sums[0].channel_evalues,
    )
    assert len(json.loads(bundle.read_text(encoding="utf-8"))["player_xyz"][0]) == 3


def test_experimental_poisson_tail_and_notebooks_valid() -> None:
    """GPT P2: `min_poisson_order(100.0)` tail <= 1e-9, experimental modules & notebook AST."""
    order_100 = min_poisson_order(100.0, tail_tol=1e-9)
    assert order_100 >= 155
    tail = 1.0 - sum(
        math.exp(-100.0 + k * math.log(100.0) - math.lgamma(k + 1)) for k in range(order_100 + 1)
    )
    assert tail <= 1e-9

    pmbm = Exact5PMBMFilter(max_enemies=3)
    marg = pmbm.exact_association_marginals_batch(np.full((1, 3, 3), -np.inf, dtype=np.float64))
    assert np.allclose(marg, 1.0 / 3.0, atol=1e-6)

    arena = build_grid_map_context(4, 4, spacing_units=128.0)
    k5 = KineticNavBridge5V(arena)
    st0 = np.zeros(k5.n_states, dtype=np.float64)
    st0[0] = 1.0
    assert abs(float(np.sum(k5.propagate_step(st0, dt_sec=1.0, tail_tol=1e-9))) - 1.0) < 1e-7

    w = torch.nn.Parameter(torch.zeros(64, 64))
    w.grad = torch.randn(64, 64)
    opt = HybridNorMuonAdamW([w], [], lr=1.0, muon_weight_decay=0.0)
    opt.step()
    assert abs(float(w.detach().pow(2).mean().sqrt().item()) - 0.2) < 1e-3

    aud = RandomizedPhantomProbeAuditor()
    picks = {
        aud.select_secret_phantom(np.zeros((16, 4, 3), dtype=np.float32))[0] for _ in range(20)
    }
    assert len(picks) > 1

    nbs = sorted(Path("notebooks").glob("*.ipynb"))
    assert len(nbs) == 2
    for nb_path in nbs:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))
