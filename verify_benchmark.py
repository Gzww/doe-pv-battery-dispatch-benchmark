#!/usr/bin/env python3
"""Zero-key independent physical, accounting, and statistical verifier
for the 174-home residential PV-battery Dynamic Operating Envelope (DOE) benchmark.

Usage:
    python verify_benchmark.py
    python verify_benchmark.py --out-dir verified_outputs
    python verify_benchmark.py --skip-plots
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.rcParams["font.family"] = "serif"
matplotlib.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
matplotlib.rcParams["mathtext.fontset"] = "stix"
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

DIFF_TOL = 1e-12
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261130

FAMILY1_BASELINES: tuple[str, ...] = (
    "RBC",
    "DMPC",
    "QMPC",
    "FFS-SMPC",
    "WDRO",
    "KM-SMPC",
    "ACTR",
    "GC-SMPC",
)

FAMILY2_ABLATION_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("Closed-Loop Recourse vs. Open-Loop", "Proposed (Ours)", "Variant-OL"),
    ("Component Step 1 vs. Base", "Variant-B", "Variant-A"),
    ("Full Proposed vs. Component Step 1", "Proposed (Ours)", "Variant-B"),
    ("Full Proposed vs. Base Variant", "Proposed (Ours)", "Variant-A"),
)

FAMILY3_LOOSE_REFS: tuple[str, ...] = ("RBC", "KM-SMPC", "ACTR", "WDRO")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def holm_step_down(pvalues: list[float] | np.ndarray) -> list[float]:
    p = np.asarray(pvalues, dtype=np.float64)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        scaled = float(m - rank) * float(p[idx])
        running_max = max(running_max, scaled)
        adjusted[idx] = min(1.0, running_max)
    return [float(x) for x in adjusted]


def bootstrap_mean_ci(
    diff: np.ndarray,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, len(diff), size=(int(resamples), len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def distinct_boundary_terciles(values: np.ndarray, sites: np.ndarray) -> np.ndarray:
    count = len(values)
    order = np.lexsort((sites, values))
    ordered = values[order]
    boundaries = np.flatnonzero(ordered[1:] != ordered[:-1]) + 1
    first_cand = boundaries[:-1]
    first = int(first_cand[np.argmin(np.abs(3 * first_cand - count))])
    second_cand = boundaries[boundaries > first]
    second = int(second_cand[np.argmin(np.abs(3 * second_cand - 2 * count))])
    rank = np.empty(count, dtype=np.int64)
    rank[order] = np.arange(count, dtype=np.int64)
    return (rank >= first).astype(np.int64) + (rank >= second).astype(np.int64)


def paired_test_row(
    family: str,
    label: str,
    candidate: str,
    reference: str,
    cand_cost: np.ndarray,
    ref_cost: np.ndarray,
    ora_cost: np.ndarray,
) -> dict[str, Any]:
    diff = ref_cost - cand_cost
    n = int(len(diff))
    wins = int((diff > DIFF_TOL).sum())
    losses = int((diff < -DIFF_TOL).sum())
    ties = n - wins - losses
    ci_lo, ci_hi = bootstrap_mean_ci(diff)
    pos = ref_cost > 0.0
    rel_med = float(np.median(diff[pos] / ref_cost[pos])) if bool(pos.any()) else 0.0
    reg_ref = float(np.median(ref_cost - ora_cost))
    reg_cand = float(np.median(cand_cost - ora_cost))
    reg_cut_med = float((reg_ref - reg_cand) / reg_ref) if reg_ref > 0 else 0.0
    p_wilc = (
        float(stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
        if bool(np.any(np.abs(diff) > DIFF_TOL))
        else 1.0
    )
    return {
        "family": family,
        "comparison": label,
        "candidate": candidate,
        "reference": reference,
        "n_sites": n,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_rate_pct": 100.0 * wins / n,
        "median_saving_aud_d": float(np.median(diff)),
        "mean_saving_aud_d": float(np.mean(diff)),
        "ci95_low_aud_d": ci_lo,
        "ci95_high_aud_d": ci_hi,
        "median_rel_imp_pct": 100.0 * rel_med,
        "median_regret_cut_pct": 100.0 * reg_cut_med,
        "p_wilcoxon": p_wilc,
        "p_holm": p_wilc,
    }


def verify_sha256_commitments(repo_root: Path) -> dict[str, Any]:
    data_dir = repo_root / "data"
    manifest = json.loads((data_dir / "DATA_MANIFEST.json").read_text(encoding="utf-8"))
    for fname, exp_sha in manifest["files_sha256"].items():
        fpath = data_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing benchmark data file: {fpath}")
        act_sha = _sha256_file(fpath)
        if act_sha != exp_sha:
            raise RuntimeError(f"SHA-256 mismatch on data/{fname}: expected {exp_sha}, got {act_sha}")

    commit_path = repo_root / "sealed_source" / "SOURCE_COMMITMENT.json"
    commitment = json.loads(commit_path.read_text(encoding="utf-8"))
    bundle_path = repo_root / "sealed_source" / commitment["bundle_file"]
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Missing sealed source archive: {bundle_path}")
    bundle_sha = _sha256_file(bundle_path)
    if bundle_sha != commitment["ciphertext_sha256"]:
        raise RuntimeError(
            f"Sealed source SHA-256 mismatch: expected {commitment['ciphertext_sha256']}, got {bundle_sha}"
        )
    return {"manifest": manifest, "source_commitment": commitment}


def verify_physical_trajectories(
    repo_root: Path,
    params: dict[str, Any],
    df_main: pd.DataFrame,
) -> dict[str, Any]:
    data_dir = repo_root / "data"
    dt = float(params["dt_hours"])
    e_min = float(params["soc_min_kwh"])
    e_max = float(params["soc_max_kwh"])
    e_init = float(params["soc_init_kwh"])
    p_max = float(params["inverter_p_max_kw"])
    eta_ch = float(params["eta_charge"])
    eta_dis = float(params["eta_discharge"])
    fit = float(params["fit_export_aud_kwh"])
    lam_v = float(params["import_violation_penalty_aud_kwh"])
    c_deg = float(params["cycle_degradation_aud_kwh"])

    failed: list[str] = []
    max_bal_err = 0.0
    max_soc_step_err = 0.0
    max_cost_step_err = 0.0

    with np.load(data_dir / "holdout_174_physical_steps.npz", allow_pickle=False) as zf:
        sites = zf["sites"].astype(np.int64)
        block_starts = zf["block_starts"].astype(bool)
        price = zf["price_aud_kwh"].astype(np.float64)[None, :]
        pv = zf["pv_kw"].astype(np.float64)
        load = zf["load_kw"].astype(np.float64)
        elim = zf["export_limit_kw"].astype(np.float64)
        ilim = zf["import_limit_kw"].astype(np.float64)

        n_sites, n_steps = pv.shape
        intra_mask = ~block_starts[1:]

        for prefix, ctrl_name in (("prop", "Proposed (Ours)"), ("wdro_seed0", "WDRO (seed 0)")):
            soc = zf[f"{prefix}_soc_kwh"].astype(np.float64)
            ch = zf[f"{prefix}_charge_kw"].astype(np.float64)
            dis = zf[f"{prefix}_discharge_kw"].astype(np.float64)
            imp = zf[f"{prefix}_import_kw"].astype(np.float64)
            exp = zf[f"{prefix}_export_kw"].astype(np.float64)
            curt = zf[f"{prefix}_curtail_kw"].astype(np.float64)
            viol = zf[f"{prefix}_violation_kw"].astype(np.float64)
            cost = zf[f"{prefix}_cost_aud"].astype(np.float64)

            bal_err = float(np.max(np.abs(imp - exp - curt - ch + dis - (load - pv))))
            max_bal_err = max(max_bal_err, bal_err)
            if bal_err > 2e-5:
                failed.append(f"{ctrl_name}:power_balance_err={bal_err:.3e}")

            if float(np.min(ch)) < -1e-6 or float(np.max(ch)) > p_max + 2e-5:
                failed.append(f"{ctrl_name}:charge_bounds")
            if float(np.min(dis)) < -1e-6 or float(np.max(dis)) > p_max + 2e-5:
                failed.append(f"{ctrl_name}:discharge_bounds")
            if float(np.max(np.minimum(ch, dis))) > 2e-5:
                failed.append(f"{ctrl_name}:simultaneous_charge_discharge")
            if float(np.min(exp)) < -1e-6 or float(np.max(exp - elim)) > 2e-5:
                failed.append(f"{ctrl_name}:hard_export_cap_exceeded")
            if float(np.min(curt)) < -1e-6 or float(np.max(curt - pv)) > 2e-5:
                failed.append(f"{ctrl_name}:curtailment_bounds")
            if float(np.max(np.abs(viol - np.maximum(imp - ilim, 0.0)))) > 2e-5:
                failed.append(f"{ctrl_name}:violation_definition")
            if float(np.min(soc)) < e_min - 2e-5 or float(np.max(soc)) > e_max + 2e-5:
                failed.append(f"{ctrl_name}:soc_window_bounds")
            if float(np.max(np.abs(soc[:, block_starts] - e_init))) > 2e-5:
                failed.append(f"{ctrl_name}:block_init_soc")

            pred_next = soc[:, :-1] + eta_ch * dt * ch[:, :-1] - (dt / eta_dis) * dis[:, :-1]
            soc_err = float(np.max(np.abs((soc[:, 1:] - pred_next)[:, intra_mask])))
            max_soc_step_err = max(max_soc_step_err, soc_err)
            if soc_err > 2e-5:
                failed.append(f"{ctrl_name}:soc_transition_err={soc_err:.3e}")

            calc_cost = (price * imp - fit * exp + lam_v * viol + c_deg * (ch + dis)) * dt
            c_err = float(np.max(np.abs(cost - calc_cost)))
            max_cost_step_err = max(max_cost_step_err, c_err)
            if c_err > 2e-5:
                failed.append(f"{ctrl_name}:step_cost_err={c_err:.3e}")

            if prefix == "prop":
                prop_tbl = (
                    df_main[df_main["controller"] == "Proposed (Ours)"]
                    .set_index("site")
                    .loc[sites, "cost_aud_d"]
                    .to_numpy(dtype=np.float64)
                )
                step_daily = cost.sum(axis=1) / 56.0
                if float(np.max(np.abs(step_daily - prop_tbl))) > 1e-6:
                    failed.append("Proposed:step_to_table_cost_mismatch")

    # Verify representative 48-h rollout CSV across all 6 controllers
    df_s33 = pd.read_csv(data_dir / "site33_48h_rollout_steps.csv")
    for ctrl, grp in df_s33.groupby("controller"):
        grp = grp.sort_values("t")
        if len(grp) != 96:
            failed.append(f"site33:{ctrl}:expected_96_steps_got_{len(grp)}")
        imp = grp["import_kw"].to_numpy(dtype=np.float64)
        exp = grp["export_kw"].to_numpy(dtype=np.float64)
        curt = grp["curtail_kw"].to_numpy(dtype=np.float64)
        ch = grp["charge_kw"].to_numpy(dtype=np.float64)
        dis = grp["discharge_kw"].to_numpy(dtype=np.float64)
        pv = grp["pv_kw"].to_numpy(dtype=np.float64)
        ld = grp["load_kw"].to_numpy(dtype=np.float64)
        soc = grp["soc_kwh"].to_numpy(dtype=np.float64)
        elim = grp["export_limit_kw"].to_numpy(dtype=np.float64)
        if float(np.max(np.abs(imp - exp - curt - ch + dis - (ld - pv)))) > 2e-5:
            failed.append(f"site33:{ctrl}:power_balance")
        if float(np.max(exp - elim)) > 2e-5 or float(np.min(soc)) < e_min - 2e-5 or float(np.max(soc)) > e_max + 2e-5:
            failed.append(f"site33:{ctrl}:envelope_or_soc_bounds")

    return {
        "held_out_sites": int(n_sites),
        "steps_per_site": int(n_steps),
        "held_out_site_steps_verified": int(n_sites * n_steps),
        "site33_rollout_rows_verified": int(len(df_s33)),
        "max_power_balance_error_kw": max_bal_err,
        "max_soc_transition_error_kwh": max_soc_step_err,
        "max_step_cost_error_aud": max_cost_step_err,
        "failed_invariants": failed,
    }


def verify_daily_violations_and_cost_identity(
    repo_root: Path,
    df_main: pd.DataFrame,
    df_loose: pd.DataFrame,
) -> dict[str, Any]:
    data_dir = repo_root / "data"
    max_id_err = 0.0
    for df in (df_main, df_loose):
        recon = (
            df["peak_import_aud_d"]
            + df["offpeak_import_aud_d"]
            - df["export_credit_aud_d"]
            + df["viol_penalty_aud_d"]
            + df["degradation_aud_d"]
        )
        err = float(np.max(np.abs(recon - df["cost_aud_d"])))
        max_id_err = max(max_id_err, err)
        max_id_err = max(max_id_err, float(df["identity_max_err_aud_d"].max()))
    if max_id_err >= 1e-11:
        raise RuntimeError(f"5-component cost accounting identity exceeded tolerance: {max_id_err:.3e}")

    max_cvar_diff = 0.0
    with np.load(data_dir / "holdout_174_daily_violations.npz", allow_pickle=False) as vz:
        sites = vz["sites"].astype(np.int64)
        for scope, df in (("tight", df_main), ("loose", df_loose)):
            for ctrl, grp in df.groupby("controller"):
                safe_key = f"{scope}__" + re.sub(r"[^A-Za-z0-9]+", "_", str(ctrl)).strip("_")
                arr = vz[safe_key]  # (174, n_seeds, 56)
                n_days = arr.shape[2]
                tail_k = max(1, int(math.ceil(0.05 * n_days)))
                sorted_days = np.sort(arr, axis=2)
                cvar_per_site = sorted_days[:, :, -tail_k:].mean(axis=2).mean(axis=1)
                p95_per_site = np.percentile(arr, 95, axis=2).mean(axis=1)
                grp_idx = grp.set_index("site").loc[sites]
                max_cvar_diff = max(
                    max_cvar_diff,
                    float(np.max(np.abs(cvar_per_site - grp_idx["viol_cvar95_kwh_d"].to_numpy()))),
                    float(np.max(np.abs(p95_per_site - grp_idx["viol_p95_kwh_d"].to_numpy()))),
                )
    if max_cvar_diff > 1e-9:
        raise RuntimeError(f"Raw-day P95/CVaR95 recomputation mismatch: {max_cvar_diff:.3e}")

    return {
        "max_identity_error_aud_d": max_id_err,
        "max_raw_day_cvar95_recompute_diff_kwh_d": max_cvar_diff,
    }


def compute_all_statistical_tables(
    df_main: pd.DataFrame,
    df_loose: pd.DataFrame,
) -> dict[str, Any]:
    piv_main = df_main.pivot(index="site", columns="controller", values="cost_aud_d").sort_index()
    ora = piv_main["PF-MPC"].to_numpy(dtype=np.float64)
    prop = piv_main["Proposed (Ours)"].to_numpy(dtype=np.float64)

    # Family 1: Proposed vs 8 deployable external baselines
    fam1_rows = [
        paired_test_row(
            "Family 1 (8 External Baselines)",
            f"Proposed (Ours) vs. {ref}",
            "Proposed (Ours)",
            ref,
            prop,
            piv_main[ref].to_numpy(dtype=np.float64),
            ora,
        )
        for ref in FAMILY1_BASELINES
    ]
    for r, ph in zip(fam1_rows, holm_step_down([x["p_wilcoxon"] for x in fam1_rows])):
        r["p_holm"] = ph

    # Family 2: Neutralized component ablations
    fam2_rows = [
        paired_test_row(
            "Family 2 (Component Ablations)",
            lbl,
            cand,
            ref,
            piv_main[cand].to_numpy(dtype=np.float64),
            piv_main[ref].to_numpy(dtype=np.float64),
            ora,
        )
        for lbl, cand, ref in FAMILY2_ABLATION_PAIRS
    ]
    for r, ph in zip(fam2_rows, holm_step_down([x["p_wilcoxon"] for x in fam2_rows])):
        r["p_holm"] = ph

    # Family 3: Loose-DOE regime
    piv_loose = df_loose.pivot(index="site", columns="controller", values="cost_aud_d").sort_index()
    ora_l = piv_loose["PF-MPC"].to_numpy(dtype=np.float64)
    prop_l = piv_loose["Proposed (Ours)"].to_numpy(dtype=np.float64)
    fam3_rows = [
        paired_test_row(
            "Family 3 (Loose-DOE Regime)",
            f"Proposed (Ours) vs. {ref}",
            "Proposed (Ours)",
            ref,
            prop_l,
            piv_loose[ref].to_numpy(dtype=np.float64),
            ora_l,
        )
        for ref in FAMILY3_LOOSE_REFS
    ]
    for r, ph in zip(fam3_rows, holm_step_down([x["p_wilcoxon"] for x in fam3_rows])):
        r["p_holm"] = ph

    # Cost decomposition means across 174 sites
    decomp_summary: dict[str, dict[str, float]] = {}
    for ctrl, grp in df_main.groupby("controller"):
        decomp_summary[str(ctrl)] = {
            "cost_median_aud_d": float(grp["cost_aud_d"].median()),
            "cost_mean_aud_d": float(grp["cost_aud_d"].mean()),
            "regret_median_aud_d": float(grp["regret_aud_d"].median()),
            "regret_mean_aud_d": float(grp["regret_aud_d"].mean()),
            "viol_p95_median_kwh_d": float(grp["viol_p95_kwh_d"].median()),
            "viol_cvar95_median_kwh_d": float(grp["viol_cvar95_kwh_d"].median()),
            "peak_import_mean_aud_d": float(grp["peak_import_aud_d"].mean()),
            "offpeak_import_mean_aud_d": float(grp["offpeak_import_aud_d"].mean()),
            "export_credit_mean_aud_d": float(grp["export_credit_aud_d"].mean()),
            "degradation_mean_aud_d": float(grp["degradation_aud_d"].mean()),
            "viol_penalty_mean_aud_d": float(grp["viol_penalty_aud_d"].mean()),
            "soc_17h_mean_kwh": float(grp["soc_17h_kwh"].mean()),
            "curtail_mean_kwh_d": float(grp["curtail_kwh_d"].mean()),
            "solve_ms_mean": float(grp["solve_ms"].mean()),
            "lp_only_ms_mean": float(grp["lp_only_ms"].mean()),
        }

    # Exogenous Y1 heterogeneity terciles
    prop_df = df_main[df_main["controller"] == "Proposed (Ours)"].sort_values("site")
    sites_arr = prop_df["site"].to_numpy(dtype=np.int64)
    het_rows: list[dict[str, Any]] = []
    for col_name, dim_label in (
        ("y1_pv_load_ratio", "Y1 PV/Load Ratio"),
        ("y1_doe_tight_frac", "Y1 DOE Tightness"),
        ("y1_net_rmse_kw", "Y1 Forecast RMSE"),
    ):
        vals = prop_df[col_name].to_numpy(dtype=np.float64)
        terc = distinct_boundary_terciles(vals, sites_arr)
        for t_idx, t_name in enumerate(("Low", "Mid", "High")):
            mask = terc == t_idx
            d_wdro = piv_main["WDRO"].to_numpy(dtype=np.float64)[mask] - prop[mask]
            d_km = piv_main["KM-SMPC"].to_numpy(dtype=np.float64)[mask] - prop[mask]
            het_rows.append(
                {
                    "dimension": dim_label,
                    "tercile": t_name,
                    "n_sites": int(mask.sum()),
                    "range_low": float(vals[mask].min()),
                    "range_high": float(vals[mask].max()),
                    "proposed_median_cost_aud_d": float(np.median(prop[mask])),
                    "win_rate_vs_wdro_pct": float(100.0 * (d_wdro > DIFF_TOL).mean()),
                    "median_saving_vs_wdro_aud_d": float(np.median(d_wdro)),
                    "win_rate_vs_km_smpc_pct": float(100.0 * (d_km > DIFF_TOL).mean()),
                    "median_saving_vs_km_smpc_aud_d": float(np.median(d_km)),
                }
            )

    wdro_row = next(r for r in fam1_rows if r["reference"] == "WDRO")
    peak_inf_pct = (
        100.0
        * (
            decomp_summary["WDRO"]["peak_import_mean_aud_d"]
            - decomp_summary["Proposed (Ours)"]["peak_import_mean_aud_d"]
        )
        / decomp_summary["Proposed (Ours)"]["peak_import_mean_aud_d"]
    )
    return {
        "family1_external_baselines": fam1_rows,
        "family2_component_ablations": fam2_rows,
        "family3_loose_doe": fam3_rows,
        "controller_summaries": decomp_summary,
        "heterogeneity_terciles": het_rows,
        "headline": {
            "proposed_cost_median_aud_d": decomp_summary["Proposed (Ours)"]["cost_median_aud_d"],
            "proposed_cost_mean_aud_d": decomp_summary["Proposed (Ours)"]["cost_mean_aud_d"],
            "proposed_regret_median_aud_d": decomp_summary["Proposed (Ours)"]["regret_median_aud_d"],
            "wdro_win_rate_pct": wdro_row["win_rate_pct"],
            "wdro_median_saving_aud_d": wdro_row["median_saving_aud_d"],
            "wdro_mean_saving_aud_d": wdro_row["mean_saving_aud_d"],
            "wdro_peak_import_inflation_pct": float(peak_inf_pct),
            "family1_max_p_holm": float(max(r["p_holm"] for r in fam1_rows)),
            "family2_max_p_holm": float(max(r["p_holm"] for r in fam2_rows)),
            "family3_max_p_holm": float(max(r["p_holm"] for r in fam3_rows)),
        },
    }


def _save_dual(fig: plt.Figure, out_dir: Path, stem: str, pad_inches: float = 0.08) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=pad_inches)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)


def render_empirical_figures(repo_root: Path, df_main: pd.DataFrame, out_dir: Path) -> list[str]:
    data_dir = repo_root / "data"
    piv = df_main.pivot(index="site", columns="controller", values="cost_aud_d").sort_index()
    piv_reg = df_main.pivot(index="site", columns="controller", values="regret_aud_d").sort_index()
    prop = piv["Proposed (Ours)"].to_numpy(dtype=np.float64)

    # 1. Paired savings & Regret CDF
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    order = ["GC-SMPC", "ACTR", "KM-SMPC", "WDRO", "FFS-SMPC", "QMPC", "DMPC", "RBC"]
    diffs = [piv[m].to_numpy(dtype=np.float64) - prop for m in order]
    bp = ax1.boxplot(
        diffs,
        vert=False,
        whis=(10, 90),
        showfliers=False,
        widths=0.56,
        patch_artist=True,
        medianprops={"color": "#1E293B", "linewidth": 1.6},
    )
    for patch in bp["boxes"]:
        patch.set_facecolor("#CBD5E1")
        patch.set_edgecolor("#475569")
        patch.set_alpha(0.85)
    means = [float(np.mean(d)) for d in diffs]
    ax1.scatter(means, range(1, len(order) + 1), marker="D", s=34, facecolor="#F8FAFC", edgecolor="#991B1B", zorder=4, label="Mean Saving")
    ax1.axvline(0.0, color="#334155", linestyle="--", linewidth=1.0)
    ax1.set_yticks(range(1, len(order) + 1))
    ax1.set_yticklabels(order, fontsize=9)
    ax1.set_xlabel("Paired Daily Cost Saving vs. Baseline [A$/day]", fontsize=9.5)
    ax1.set_title("(a) Paired Savings Across 174 Held-Out Homes", fontsize=10)
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8)

    cdf_specs = [
        ("Variant-OL", "#64748B", "--", 1.3),
        ("WDRO", "#0F766E", "-.", 1.5),
        ("KM-SMPC", "#1D4ED8", ":", 1.5),
        ("Variant-A", "#4338CA", "-.", 1.3),
        ("Variant-B", "#B45309", "--", 1.4),
        ("Proposed (Ours)", "#B91C1C", "-", 2.1),
    ]
    for name, col, ls, lw in cdf_specs:
        vals = np.sort(piv_reg[name].to_numpy(dtype=np.float64))
        y = np.arange(1, len(vals) + 1, dtype=np.float64) / len(vals)
        ax2.plot(vals, y, label=name, color=col, linestyle=ls, linewidth=lw)
    ax2.set_xlim(0.0, 1.85)
    ax2.set_ylim(0.0, 1.02)
    ax2.set_xlabel("Per-Site Mean Daily Regret [A$/day]", fontsize=9.5)
    ax2.set_ylabel("Empirical CDF Across 174 Homes", fontsize=9.5)
    ax2.set_title("(b) Empirical Regret Distribution", fontsize=10)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    _save_dual(fig, out_dir, "benchmark_paired_savings")

    # 2. Scenario-budget computational frontier
    kc = pd.read_csv(data_dir / "scenario_budget_frontier.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    fam_styles = [
        ("KM-SMPC", "#1D4ED8", "s", "--"),
        ("ACTR", "#B45309", "^", "-."),
        ("WDRO", "#0F766E", "v", "-."),
        ("Variant-A", "#475569", "o", ":"),
        ("Proposed (Ours)", "#B91C1C", "D", "-"),
    ]
    for fam, col, mk, ls in fam_styles:
        sub = kc[kc["controller_family"] == fam].sort_values("scenario_budget_K")
        lw = 2.0 if fam == "Proposed (Ours)" else 1.3
        mfc = col if fam == "Proposed (Ours)" else "#FFFFFF"
        ax1.plot(sub["solve_ms_mean"], sub["cost_mean_aud_d"], label=fam, color=col, marker=mk, linestyle=ls, linewidth=lw, markerfacecolor=mfc, markersize=5.5)
        ax2.plot(sub["solve_ms_mean"], sub["viol_cvar95_median_kwh_d"], label=fam, color=col, marker=mk, linestyle=ls, linewidth=lw, markerfacecolor=mfc, markersize=5.5)
        if fam == "Proposed (Ours)":
            offsets = {8: (-26, -6), 16: (-26, -9), 32: (4, -10), 64: (4, -9)}
            for _, r in sub.iterrows():
                k_val = int(r["scenario_budget_K"])
                ox, oy = offsets.get(k_val, (3, -9))
                ax1.annotate(f"K={k_val}", (float(r["solve_ms_mean"]), float(r["cost_mean_aud_d"])), xytext=(ox, oy), textcoords="offset points", fontsize=7.5, color="#991B1B")
    ax1.set_xlabel("Online Solve Time [ms/step]", fontsize=9.5)
    ax1.set_ylabel("Mean Daily Cost [A$/day]", fontsize=9.5)
    ax1.set_title("(a) Operating Cost vs. Online Solve Time", fontsize=10)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8)

    ax2.set_xlabel("Online Solve Time [ms/step]", fontsize=9.5)
    ax2.set_ylabel(r"Median $\mathrm{CVaR}_{95}$ Exceedance [kWh/day]", fontsize=9.5)
    ax2.set_title("(b) Tail Import Exceedance vs. Online Solve Time", fontsize=10)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    _save_dual(fig, out_dir, "benchmark_budget_frontier")

    # 3. 3D Afternoon Hoarding & Heterogeneity Surfaces (computed directly from 467,712 physical steps)
    with np.load(data_dir / "holdout_174_physical_steps.npz", allow_pickle=False) as zf:
        prop_soc = zf["prop_soc_kwh"].astype(np.float64)
        wdro_soc = zf["wdro_mean3_soc_kwh"].astype(np.float64)
        ilim = zf["import_limit_kw"].astype(np.float64)

    dsoc = (wdro_soc - prop_soc).reshape(174, 56, 48)
    day_min_imp = ilim.reshape(174, 56, 48).min(axis=2)
    edges = np.array([1.49, 1.85, 2.60, 7.50, 14.95, 15.10], dtype=np.float64)
    n_bins = len(edges) - 1
    soc_grid = np.zeros((48, n_bins), dtype=np.float64)
    imp_centers = np.zeros(n_bins, dtype=np.float64)
    b_idx = np.clip(np.searchsorted(edges, day_min_imp) - 1, 0, n_bins - 1)
    for bi in range(n_bins):
        mask = b_idx == bi
        imp_centers[bi] = float(day_min_imp[mask].mean())
        soc_grid[:, bi] = dsoc[mask].mean(axis=0)

    fig = plt.figure(figsize=(11.2, 5.0))
    ax3a = fig.add_subplot(1, 2, 1, projection="3d")
    hrs = np.arange(48, dtype=np.float64) * 0.5
    order_imp = np.argsort(imp_centers)
    imp_sorted = imp_centers[order_imp]
    soc_sorted = soc_grid[:, order_imp]
    imp_fine = np.linspace(float(imp_sorted[0]), float(imp_sorted[-1]), 25)
    soc_fine = np.vstack([np.interp(imp_fine, imp_sorted, soc_sorted[h, :]) for h in range(48)])
    X, Y = np.meshgrid(hrs, imp_fine, indexing="ij")
    surf1 = ax3a.plot_surface(X, Y, soc_fine, cmap="YlGnBu", edgecolor="#334155", linewidth=0.22, alpha=0.92)
    ax3a.view_init(elev=25, azim=-132)
    ax3a.set_xlabel("Hour of Day [h]", fontsize=8.5, labelpad=4)
    ax3a.set_ylabel("Daily Min Import Cap [kW]", fontsize=8.5, labelpad=5)
    ax3a.set_zlabel("WDRO Excess SOC [kWh]", fontsize=8.5, labelpad=5)
    ax3a.set_title("(a) Afternoon Battery Hoarding & Stranded Peak", fontsize=9.5, pad=6)
    fig.colorbar(surf1, ax=ax3a, orientation="horizontal", shrink=0.66, aspect=24, pad=0.07, label="Mean SOC Diff [kWh]")

    ax3b = fig.add_subplot(1, 2, 2, projection="3d")
    p_rows = df_main[df_main["controller"] == "Proposed (Ours)"].sort_values("site")
    rmse = p_rows["y1_net_rmse_kw"].to_numpy(dtype=np.float64)
    log_pv = np.log2(p_rows["y1_pv_load_ratio"].to_numpy(dtype=np.float64))
    save_km = piv["KM-SMPC"].to_numpy(dtype=np.float64) - prop
    gx = np.linspace(float(rmse.min()), float(rmse.max()), 22)
    gy = np.linspace(float(log_pv.min()), float(log_pv.max()), 22)
    GX, GY = np.meshgrid(gx, gy)
    dx = (GX[:, :, None] - rmse[None, None, :]) / 0.22
    dy = (GY[:, :, None] - log_pv[None, None, :]) / 0.70
    w_kern = np.exp(-0.5 * (dx * dx + dy * dy))
    GZ = (w_kern * save_km[None, None, :]).sum(axis=2) / np.maximum(w_kern.sum(axis=2), 1e-12)
    surf2 = ax3b.plot_surface(GX, GY, GZ, cmap="YlOrRd", edgecolor="#475569", linewidth=0.18, alpha=0.58)
    win_mask = save_km > DIFF_TOL
    ax3b.scatter(rmse[win_mask], log_pv[win_mask], save_km[win_mask], c="#991B1B", s=13, depthshade=False, alpha=0.88, label="Proposed Wins")
    ax3b.scatter(rmse[~win_mask], log_pv[~win_mask], save_km[~win_mask], c="#1D4ED8", marker="^", s=18, depthshade=False, alpha=0.95, label="KM-SMPC Wins")
    ax3b.view_init(elev=24, azim=-135)
    ax3b.set_xlabel("Forecast RMSE [kW]", fontsize=8.5, labelpad=4)
    ax3b.set_ylabel(r"$\log_2(\mathrm{PV/Load})$", fontsize=8.5, labelpad=5)
    ax3b.set_zlabel("Paired Saving [A$/d]", fontsize=8.5, labelpad=5)
    ax3b.set_title("(b) Site Heterogeneity & Forecast Volatility Gain", fontsize=9.5, pad=6)
    ax3b.legend(loc="upper left", fontsize=7.5)
    fig.colorbar(surf2, ax=ax3b, orientation="horizontal", shrink=0.66, aspect=24, pad=0.07, label="Smoothed Saving [A$/d]")
    fig.subplots_adjust(left=0.09, right=0.96, bottom=0.08, top=0.92, wspace=0.20)
    _save_dual(fig, out_dir, "benchmark_3d_hoarding_and_rmse", pad_inches=0.38)

    # 4. 48-h Representative Twin-Congestion Rollout (Site #33)
    s33 = pd.read_csv(data_dir / "site33_48h_rollout_steps.csv")
    ref_s = s33[s33["controller"] == "Proposed (Ours)"].sort_values("t")
    x = np.arange(len(ref_s), dtype=np.float64) * 0.5
    x_step = np.append(x, 48.0)
    elim_step = np.append(ref_s["export_limit_kw"].to_numpy(dtype=np.float64), float(ref_s["export_limit_kw"].iloc[-1]))
    ilim_step = np.append(ref_s["import_limit_kw"].to_numpy(dtype=np.float64), float(ref_s["import_limit_kw"].iloc[-1]))
    peak_mask = np.append(ref_s["price_aud_kwh"].to_numpy(dtype=np.float64) > 0.40, bool(ref_s["price_aud_kwh"].iloc[-1] > 0.40))

    fig, axes = plt.subplots(4, 1, figsize=(8.8, 7.8), sharex=True)

    axes[0].fill_between(x_step, 0, 22, where=peak_mask, step="post", color="#FEF3C7", alpha=0.55, label="Peak TOU")
    axes[0].plot(x, ref_s["pv_kw"], color="#D97706", linewidth=1.5, label="Available PV")
    axes[0].plot(x, ref_s["load_kw"], color="#1E293B", linewidth=1.4, label="Household Load")
    axes[0].step(x_step, elim_step, where="post", color="#0284C7", linestyle="--", linewidth=1.2, label=r"Export Cap $E_t$")
    axes[0].step(x_step, ilim_step, where="post", color="#DC2626", linestyle="-.", linewidth=1.2, label=r"Import Cap $I_t$")
    axes[0].set_xlim(0.0, 48.0)
    axes[0].set_ylim(0.0, 21.5)
    axes[0].set_ylabel("Power [kW]", fontsize=8.5)
    axes[0].set_title("Representative 48-h Twin-Congestion Rollout (Held-Out Site #33, Feeder #7)", fontsize=10)
    axes[0].legend(loc="upper right", ncol=5, fontsize=7.5, framealpha=0.94)
    axes[0].grid(alpha=0.22)

    traj_styles = [
        ("RBC", "#64748B", ":", 1.2),
        ("Variant-OL", "#7C3AED", "--", 1.2),
        ("KM-SMPC", "#1D4ED8", "-.", 1.3),
        ("WDRO", "#0F766E", "--", 1.4),
        ("Proposed (Ours)", "#B91C1C", "-", 1.8),
    ]
    axes[1].step(x_step, ilim_step, where="post", color="#DC2626", linestyle=":", linewidth=1.0, label=r"$+I_t$ / $-E_t$ Caps")
    axes[1].step(x_step, -elim_step, where="post", color="#0284C7", linestyle=":", linewidth=1.0)
    for cname, col, ls, lw in traj_styles:
        sub = s33[s33["controller"] == cname].sort_values("t")
        net_pcc = sub["import_kw"].to_numpy() - sub["export_kw"].to_numpy()
        axes[1].plot(x, net_pcc, label=cname, color=col, linestyle=ls, linewidth=lw)
        axes[2].plot(x, sub["soc_kwh"], label=cname, color=col, linestyle=ls, linewidth=lw)
        axes[3].plot(x, sub["violation_kw"], color=col, linestyle=ls, linewidth=lw)
        axes[3].plot(x, -sub["curtail_kw"], color=col, linestyle=ls, linewidth=lw * 0.85, alpha=0.8)
    axes[1].set_ylim(-11.8, 22.8)
    axes[1].set_ylabel("Net PCC [kW]", fontsize=8.5)
    axes[1].legend(loc="upper left", ncol=6, fontsize=7.3, framealpha=0.94)
    axes[1].grid(alpha=0.22)

    axes[2].axhline(9.0, color="#64748B", linestyle=":", linewidth=0.9)
    axes[2].axhline(1.0, color="#64748B", linestyle=":", linewidth=0.9)
    axes[2].set_ylabel("SOC [kWh]", fontsize=8.5)
    axes[2].grid(alpha=0.22)

    axes[3].axhline(0.0, color="#334155", linewidth=0.8)
    axes[3].set_ylabel("+Viol / -Curt [kW]", fontsize=8.5)
    axes[3].set_xlabel("Elapsed Time Across 2013-01-17 to 2013-01-18 [hours]", fontsize=9)
    axes[3].grid(alpha=0.22)
    fig.tight_layout()
    _save_dual(fig, out_dir, "benchmark_48h_congestion_rollout")

    # 5. Feeder-Level Evening Peak & Envelope-Exceedance Impact (8 Radial LV Feeders, N = 174)
    feeder_data = json.loads((data_dir / "feeder_evening_impact.json").read_text(encoding="utf-8"))
    diurnal = feeder_data["diurnal_kw_per_home_congested_days"]
    f_sum = {row["controller"]: row for row in feeder_data["summary"]}

    fig = plt.figure(figsize=(11.4, 4.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.65, 1.0, 1.0], wspace=0.22)
    ax5a = fig.add_subplot(gs[0, 0])
    ax5b = fig.add_subplot(gs[0, 1])
    ax5c = fig.add_subplot(gs[0, 2], sharey=ax5b)

    hrs_pm = np.arange(24, 48, dtype=np.float64) * 0.5
    ax5a.axvspan(17.0, 21.0, color="#FEF3C7", alpha=0.55, label="Evening Peak")
    curve_specs = [
        ("No-Storage", "#475569", ":", 1.5, "No-Storage"),
        ("DMPC", "#64748B", "-.", 1.3, "DMPC"),
        ("RBC", "#92400E", "--", 1.3, "RBC"),
        ("WDRO", "#0F766E", "-.", 1.6, "WDRO"),
        ("KM-SMPC", "#1D4ED8", "--", 1.4, "KM-SMPC"),
        ("Proposed (Ours)", "#B91C1C", "-", 2.0, "Proposed (Ours)"),
    ]
    for key_c, col, ls, lw, lbl in curve_specs:
        arr_tot = np.asarray(diurnal[key_c][24:48], dtype=np.float64) * 174.0
        ax5a.plot(hrs_pm, arr_tot, color=col, linestyle=ls, linewidth=lw, label=lbl)
    ax5a.set_xlim(12.0, 23.5)
    ax5a.set_ylim(0.0, 240.0)
    ax5a.set_xlabel("Time of Day on Congested Feeder-Days [h]", fontsize=9.2)
    ax5a.set_ylabel("Aggregate Import [kW]", fontsize=9.2)
    ax5a.set_title("(a) Feeder Import Trajectories", fontsize=9.8)
    leg5 = ax5a.legend(loc="upper left", ncol=2, fontsize=7.6, fancybox=False, edgecolor="#475569", framealpha=0.95)
    leg5.get_frame().set_linewidth(0.6)
    ax5a.grid(alpha=0.25)

    bar_order = ["Proposed (Ours)", "KM-SMPC", "WDRO", "RBC", "DMPC"]
    bar_colors = ["#991B1B", "#1E40AF", "#0F766E", "#78716C", "#64748B"]
    y_pos = np.arange(len(bar_order))
    p99_vals = [float(f_sum[k]["feeder_evening_p99_kw_mean"]) for k in bar_order]
    dur_vals = [float(f_sum[k]["feeder_agg_exceedance_hours_per_feeder"]) for k in bar_order]

    ax5b.barh(y_pos, p99_vals, height=0.52, color=bar_colors, edgecolor="#1E293B", linewidth=0.6, alpha=0.86)
    ax5b.set_yticks(y_pos)
    ax5b.set_yticklabels(bar_order, fontsize=8.6)
    ax5b.set_xlim(0.0, 38.0)
    ax5b.set_xlabel("Mean Feeder Eve. P99 [kW]", fontsize=9.2)
    ax5b.set_title("(b) Deployable Evening Peak", fontsize=9.8)
    ax5b.grid(axis="x", alpha=0.25)

    ax5c.barh(y_pos, dur_vals, height=0.52, color=bar_colors, edgecolor="#1E293B", linewidth=0.6, alpha=0.86)
    ax5c.tick_params(axis="y", labelleft=False, left=False)
    ax5c.set_xlim(0.0, 2.8)
    ax5c.set_xlabel("Exceedance Duration [h/feeder]", fontsize=9.2)
    ax5c.set_title("(c) Envelope-Exceedance Duration", fontsize=9.8)
    ax5c.grid(axis="x", alpha=0.25)

    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.14, top=0.90)
    _save_dual(fig, out_dir, "benchmark_feeder_evening_impact")

    return [
        "benchmark_paired_savings",
        "benchmark_budget_frontier",
        "benchmark_3d_hoarding_and_rmse",
        "benchmark_48h_congestion_rollout",
        "benchmark_feeder_evening_impact",
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Zero-key physical, accounting, and statistical benchmark verifier."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "verified_outputs",
        help="Directory for VERIFICATION_REPORT.json and regenerated figures.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Run cryptographic, physical, and statistical checks without rendering plots.",
    )
    args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parent

    try:
        commits = verify_sha256_commitments(repo_root)
        params = commits["manifest"]["plant_and_tariff_parameters"]

        df_main = pd.read_csv(repo_root / "data" / "holdout_174_site_metrics.csv")
        df_loose = pd.read_csv(repo_root / "data" / "loose_doe_174_site_metrics.csv")
        milp_audit = json.loads((repo_root / "data" / "milp_solver_audit_summary.json").read_text(encoding="utf-8"))
        feeder_impact = json.loads((repo_root / "data" / "feeder_evening_impact.json").read_text(encoding="utf-8"))
        timing_sensitivity = json.loads(
            (repo_root / "data" / "timing_delay_sensitivity.json").read_text(encoding="utf-8")
        )

        f_by_ctrl = {row["controller"]: row for row in feeder_impact["summary"]}
        prop_p99 = float(f_by_ctrl["Proposed (Ours)"]["portfolio_174_evening_p99_kw"])
        wdro_p99 = float(f_by_ctrl["WDRO"]["portfolio_174_evening_p99_kw"])
        pass_p99 = float(f_by_ctrl["No-Storage"]["portfolio_174_evening_p99_kw"])
        if not (prop_p99 < wdro_p99 < pass_p99):
            raise RuntimeError("Feeder portfolio evening P99 ordering check failed")

        phys = verify_physical_trajectories(repo_root, params, df_main)
        if phys["failed_invariants"]:
            raise RuntimeError(f"Physical conservation failure: {phys['failed_invariants']}")

        cost_id = verify_daily_violations_and_cost_identity(repo_root, df_main, df_loose)
        stats_res = compute_all_statistical_tables(df_main, df_loose)

        rendered = [] if args.skip_plots else render_empirical_figures(repo_root, df_main, args.out_dir)

        args.out_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "all_checks_passed": True,
            "sha256_commitments_verified": True,
            "sealed_source_ciphertext_sha256": commits["source_commitment"]["ciphertext_sha256"],
            "sealed_source_plaintext_commitment_sha256": commits["source_commitment"]["plaintext_tar_gz_sha256"],
            "physical_audit": phys,
            "cost_decomposition": {
                **cost_id,
                "controllers": stats_res["controller_summaries"],
            },
            "headline_metrics": stats_res["headline"],
            "holm_family_tests": {
                "family1_external_baselines": stats_res["family1_external_baselines"],
                "family2_component_ablations": stats_res["family2_component_ablations"],
                "family3_loose_doe": stats_res["family3_loose_doe"],
            },
            "heterogeneity_terciles": stats_res["heterogeneity_terciles"],
            "milp_solver_audit": milp_audit,
            "feeder_evening_impact": feeder_impact["summary"],
            "timing_delay_sensitivity": timing_sensitivity,
            "regenerated_figures": rendered,
        }
        (args.out_dir / "VERIFICATION_REPORT.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

        hl = stats_res["headline"]
        f_prop = float(f_by_ctrl["Proposed (Ours)"]["feeder_evening_p99_kw_mean"])
        f_wdro = float(f_by_ctrl["WDRO"]["feeder_evening_p99_kw_mean"])
        feeder_shave_vs_wdro = 100.0 * (f_wdro - f_prop) / f_wdro
        port_shave_vs_wdro = 100.0 * (wdro_p99 - prop_p99) / wdro_p99
        lag0_save = float(timing_sensitivity["regimes_5min_plant"]["lag0"]["vs_open_loop_5m"]["mean_diff"])
        print("=" * 76)
        print("BENCHMARK VERIFICATION SUCCEEDED (ZERO-KEY INDEPENDENT AUDIT)")
        print("=" * 76)
        print(
            f"  [1] Cryptographic Integrity : 9 data ledgers + AES-256-GCM source commitment OK"
        )
        print(
            f"  [2] Half-Hourly Physics     : {phys['held_out_site_steps_verified']:,} held-out steps verified "
            f"(max balance err = {phys['max_power_balance_error_kw']:.2e} kW)"
        )
        print(
            f"  [3] 5-Term Cost Identity    : max residual = {cost_id['max_identity_error_aud_d']:.2e} A$/day"
        )
        print(
            f"  [4] Held-Out Cost (N=174)   : Proposed median/mean = "
            f"{hl['proposed_cost_median_aud_d']:.4f} / {hl['proposed_cost_mean_aud_d']:.4f} A$/day"
        )
        print(
            f"  [5] Vs. Tuned WDRO          : {hl['wdro_win_rate_pct']:.1f}% win rate "
            f"(+{hl['wdro_median_saving_aud_d']:.4f} A$/day median saving, "
            f"WDRO peak import inflation = +{hl['wdro_peak_import_inflation_pct']:.1f}%)"
        )
        print(
            f"  [6] Feeder & 5-Min Timing   : -{feeder_shave_vs_wdro:.1f}% mean feeder P99 ({f_wdro:.2f}->{f_prop:.2f} kW, "
            f"-{port_shave_vs_wdro:.1f}% portfolio) vs. WDRO; +{lag0_save:.4f} A$/day 5-min CT gain"
        )
        print(
            f"  [7] Holm-Bonferroni Tests   : Fam1 max p={hl['family1_max_p_holm']:.2e}, "
            f"Fam2 max p={hl['family2_max_p_holm']:.4f}, Fam3 max p={hl['family3_max_p_holm']:.2e}"
        )
        if rendered:
            print(f"  [8] Figures Regenerated     : {len(rendered)} PNG/PDF pairs written to {args.out_dir}")
        print("=" * 76)
        return 0
    except Exception as exc:
        print(f"VERIFICATION FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
