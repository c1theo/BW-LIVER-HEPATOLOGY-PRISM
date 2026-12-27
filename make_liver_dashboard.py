"""Generate crisp 300-DPI 4-panel Clinical Hepatology, Cirrhosis Prognostics,
and Cross-Continent Transfer Dashboard for BW-LIVER-HEPATOLOGY-PRISM across ALL 3
Official Verbatim UCI Cohorts (1,616 Patients across USA, Germany, and India).
Portable relative paths only; zero em/en dashes; zero @ symbols.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"


def build_dashboard() -> Path:
    s = json.loads((RES_DIR / "liver_prism_summary.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.0), dpi=300)
    fig.patch.set_facecolor("white")

    # --- Panel A: Cohort 1 Mayo Clinic UCI #878 (418 pts) Strict Baseline TFS AUROC & C-Index ---
    ax = axes[0, 0]
    m1 = s["cohort1_uci878_mayo_418"]["track_a1_tfs_metrics"]
    lk = s["cohort1_uci878_mayo_418"]["track_a2_ndays_leakage_audit"]
    ord1 = [
        ("Clinical_ALBI", "Clinical ALBI Score"),
        ("Clinical_MayoScore", "Clinical Mayo PBC Score"),
        ("B0_LogReg_L2", "L2 LogReg"),
        ("F4_Hepatic_ResMLP", "Hepatic-ResMLP (GPU)"),
        ("Abl_NoPortalSigns", "Abl: No Portal Signs"),
        ("Abl_NoHepaticIndices", "Abl: No Hepatic Scores"),
        ("F1_LightGBM", "LightGBM"),
        ("F3_XGBoost", "XGBoost"),
        ("F2_CatBoost", "CatBoost"),
        ("Abl_NoNeural", "Abl: No Neural"),
        ("Abl_EqualAvg", "Abl: Equal Avg"),
        ("BW_LIVER_PRISM", "BW-LIVER-PRISM"),
    ]
    yp = np.arange(len(ord1))
    aucs = [m1[k]["auroc"] for k, _ in ord1]
    cidx = [m1[k]["c_index_death"] for k, _ in ord1]
    cols = [
        "#94A3B8", "#64748B", "#64748B", "#6366F1", "#F59E0B", "#F59E0B",
        "#3B82F6", "#3B82F6", "#3B82F6", "#0EA5E9", "#0EA5E9", "#059669",
    ]
    bars = ax.barh(yp, aucs, height=0.66, color=cols)
    ax.axvline(lk["leaked_lgb_auroc"], color="#DC2626", linestyle="--", linewidth=1.3,
               label=f"Leaked N_Days Audit ({lk['leaked_lgb_auroc']:.4f}, +{lk['auroc_inflation_pp']:.1f} pp)")
    ax.set_yticks(yp)
    ax.set_yticklabels([lbl for _, lbl in ord1], fontsize=7.1)
    lo_x = 0.68
    hi_x = 0.90
    ax.set_xlim(lo_x, hi_x)
    ax.set_ylim(-0.6, len(ord1) + 0.8)
    ax.set_xlabel("Strict Pre-Follow-Up 5-Fold AUROC (Mayo Clinic N = 418)")
    ax.set_title("A. Mayo UCI-878 Cirrhosis Prognosis (AUROC & Harrell C-Index)")
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v, ci, col in zip(bars, aucs, cidx, cols):
        tcol = "#0F172A" if col in ("#94A3B8", "#F59E0B") else "white"
        ax.text(v - 0.003, b.get_y() + b.get_height() / 2, f"{v:.4f} (C {ci:.3f})", va="center", ha="right", fontsize=6.2, fontweight="bold", color=tcol)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995), frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.5)

    # --- Panel B: Cohort 2 Hannover MHH UCI #571 (615 pts) 4-Stage HCV Fibrosis/Cirrhosis ---
    ax = axes[0, 1]
    m2 = s["cohort2_uci571_hcv_615"]["cv5_metrics"]
    ord2 = [
        ("B0_LogReg_L2", "L2 LogReg"),
        ("F4_Hepatic_ResMLP", "Hepatic-ResMLP (GPU)"),
        ("Abl_NoHepaticRatios", "Abl: No Hepatic Ratios"),
        ("F1_LightGBM", "LightGBM"),
        ("F3_XGBoost", "XGBoost"),
        ("F2_CatBoost", "CatBoost"),
        ("Abl_NoNeural", "Abl: No Neural"),
        ("Abl_EqualAvg", "Abl: Equal Avg"),
        ("BW_LIVER_PRISM", "BW-LIVER-PRISM"),
    ]
    yp2 = np.arange(len(ord2))
    mf1_2 = [m2[k]["macro_f1"] for k, _ in ord2]
    ll_2 = [m2[k]["logloss"] for k, _ in ord2]
    cols2 = ["#64748B", "#6366F1", "#F59E0B", "#3B82F6", "#3B82F6", "#3B82F6", "#0EA5E9", "#0EA5E9", "#059669"]
    bars2 = ax.barh(yp2, mf1_2, height=0.62, color=cols2)
    ax.set_yticks(yp2)
    ax.set_yticklabels([lbl for _, lbl in ord2], fontsize=7.3)
    lo_x2 = max(0.45, min(mf1_2) - 0.06)
    ax.set_xlim(lo_x2, min(1.06, max(mf1_2) + 0.16))
    ax.set_xlabel("5-Fold 4-Stage Macro-F1 (Donor / Hepatitis / Fibrosis / Cirrhosis)")
    ax.set_title("B. Hannover UCI-571 HCV Multi-Stage Fibrosis & Cirrhosis (N = 615)")
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v, ll in zip(bars2, mf1_2, ll_2):
        ax.text(v + 0.004, b.get_y() + b.get_height() / 2, f"{v:.4f} (LL {ll:.3f})", va="center", ha="left", fontsize=6.6, fontweight="bold", color="#0F172A")

    # --- Panel C: Multi-Cohort Out-of-Fold Mondrian Conformal Coverage (90% & 95% Targets) ---
    ax = axes[1, 0]
    mc1_90 = s["cohort1_uci878_mayo_418"]["mondrian_conformal_tfs"]["alpha_0.10"]
    mc1_95 = s["cohort1_uci878_mayo_418"]["mondrian_conformal_tfs"]["alpha_0.05"]
    mc2_90 = s["cohort2_uci571_hcv_615"]["mondrian_conformal_4class"]["alpha_0.10"]
    mc2_95 = s["cohort2_uci571_hcv_615"]["mondrian_conformal_4class"]["alpha_0.05"]
    mc3_90 = s["cohort3_uci225_ilpd_583"]["mondrian_conformal_ilpd"]["alpha_0.10"]
    mc3_95 = s["cohort3_uci225_ilpd_583"]["mondrian_conformal_ilpd"]["alpha_0.05"]

    c_lbls = [
        "Mayo C1\nCensored",
        "Mayo C1\nDeath/Tx",
        "HCV C2\n4-Class All",
        "HCV C2\nCirrhosis",
        "ILPD C3\nControl",
        "ILPD C3\nLiver Dis",
    ]
    v90 = [
        mc1_90["cov_neg"] * 100.0,
        mc1_90["cov_pos"] * 100.0,
        mc2_90["cov_overall"] * 100.0,
        mc2_90["cov_c3"] * 100.0,
        mc3_90["cov_neg"] * 100.0,
        mc3_90["cov_pos"] * 100.0,
    ]
    v95 = [
        mc1_95["cov_neg"] * 100.0,
        mc1_95["cov_pos"] * 100.0,
        mc2_95["cov_overall"] * 100.0,
        mc2_95["cov_c3"] * 100.0,
        mc3_95["cov_neg"] * 100.0,
        mc3_95["cov_pos"] * 100.0,
    ]
    xc = np.arange(len(c_lbls))
    w = 0.36
    b90 = ax.bar(xc - w / 2, v90, width=w, color="#0EA5E9", label="90% Target (0.0% Empty Sets)")
    b95 = ax.bar(xc + w / 2, v95, width=w, color="#059669", label="95% Target (0.0% Empty Sets)")
    ax.axhline(90.0, color="#0284C7", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.axhline(95.0, color="#065F46", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.set_xticks(xc)
    ax.set_xticklabels(c_lbls, fontsize=7.0)
    ax.set_ylim(78.0, 106.5)
    ax.set_ylabel("Class-Conditional Empirical Coverage (%)")
    ax.set_title("C. Out-of-Fold Mondrian Conformal Hepatology Triage (3 Cohorts)")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v in zip(b90, v90):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.45, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.1, color="#0369A1", fontweight="bold")
    for b, v in zip(b95, v95):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.45, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.1, color="#065F46", fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995), ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.5)

    # --- Panel D: Cohort 3 ILPD (583) & Cohort 4 Zero-Shot Cross-Continent Transfer ---
    ax = axes[1, 1]
    m3 = s["cohort3_uci225_ilpd_583"]["cv5_metrics"]
    c4 = s["cohort4_cross_continent_zero_shot"]

    d_lbls = [
        "ILPD\nALBI",
        "ILPD\nPRISM",
        "DE->IN\nPRISM",
        "IN->DE\nPRISM*",
        "IN->DE\nXGB (Cirr)",
        "DE+IN->US\nPRISM",
    ]
    d_vals = [
        m3["Clinical_ALBI"]["auroc"],
        m3["BW_LIVER_PRISM"]["auroc"],
        c4["germany_to_india_583"]["BW_LIVER_PRISM"]["auroc"],
        c4["india_to_germany_615"]["BW_LIVER_PRISM"]["any_hcv_auroc"],
        c4["india_to_germany_615"]["F3_XGBoost"]["cirrhosis_auroc"],
        c4["eurasia_to_usa_mayo_418"]["BW_LIVER_PRISM"]["tfs_auroc"],
    ]
    d_cols = ["#94A3B8", "#059669", "#3B82F6", "#EF4444", "#0EA5E9", "#6366F1"]
    xd = np.arange(len(d_lbls))
    bd = ax.bar(xd, d_vals, width=0.58, color=d_cols, alpha=0.92)
    ax.axhline(0.50, color="#64748B", linestyle="--", linewidth=1.0, label="Random Chance (0.50) | *Neural/Linear Shift Failure")
    ax.set_xticks(xd)
    ax.set_xticklabels(d_lbls, fontsize=6.8)
    ax.set_ylim(0.40, 1.03)
    ax.set_ylabel("ROC-AUC (Unit-Harmonized Hepatic Labs)")
    ax.set_title("D. ILPD UCI-225 & Zero-Shot 3-Continent Transfer (DE / IN / USA)")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v in zip(bd, d_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.014, f"{v:.4f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#0F172A")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995), frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.3)

    fig.suptitle(
        "BespokeWorks BW-LIVER-HEPATOLOGY-PRISM: 3-Continent Clinical Hepatology, Cirrhosis & Transfer (1,616 Patients)",
        fontsize=11.0,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    out_path = RES_DIR / "fig1_bw_liver_hepatology_prism_dashboard.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved 300-DPI Liver Hepatology dashboard -> {out_path} ({out_path.stat().st_size:,} B)")
    return out_path


if __name__ == "__main__":
    build_dashboard()
