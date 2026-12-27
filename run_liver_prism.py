"""BW-LIVER-HEPATOLOGY-PRISM: Multi-Cohort Official UCI Clinical Hepatology & Cirrhosis
Prognostics Across ALL 3 Official Verbatim UCI Cohorts (1,616 Clinical Patients across 3 Continents):
  - Cohort 1: UCI #878 Mayo Clinic Primary Biliary Cirrhosis Survival (418 patients, USA)
      * Track A1: Strict enrollment baseline (ZERO N_Days leakage), 11 arms incl. Dickson Mayo PBC
        Score, Johnson ALBI Score, 5 orthogonal families (RTX 4060 Hepatic_ResMLP), Harrell's C-index,
        Mondrian Conformal 90%/95% triage, live +1e9 corruption drift = 0.000000e+00, 5-seed null.
      * Track A2: Post-enrollment N_Days temporal-leakage audit.
      * Track A3: 3-Class Competing-Risk Status (Censored vs Liver Transplant vs Death).
  - Cohort 2: UCI #571 Hannover MHH HCV Multi-Stage Fibrosis & Cirrhosis (615 patients, Germany)
      * 4-Stage clinical hepatology triage (Donor/Non-HCV vs Hepatitis vs Fibrosis vs Cirrhosis),
        9 arms, binary Any-HCV & Cirrhosis-vs-All AUROC, 4-class Mondrian Conformal 90%/95%.
  - Cohort 3: UCI #225 Indian Liver Patient Dataset (ILPD, 583 patients, Andhra Pradesh, India)
      * Binary clinical liver disease screening, 9 arms incl. ALBI, DeLong & Wilcoxon NLL, Mondrian 90%/95%.
  - Cohort 4: Bidirectional Zero-Shot Cross-Continent Domain-Shift Transfer Audit
      * Germany (UCI #571, 615) <-> India (UCI #225, 583) on strictly unit-harmonized 8-lab panel
        (raw + Saerens Bayes prior-shift calibration) + Germany+India -> USA Mayo Clinic (UCI #878) 6-lab transfer.

Strict zero-leakage; 0 TabPFN weights; $0.00 cloud spend; single-threaded CPU GBDTs + RTX 4060 GPU.
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import hashlib
import json
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from liver_models import (
    DEVICE,
    apply_simplex_stack_binary,
    apply_simplex_stack_multiclass,
    bayes_prior_shift_recalibrate,
    binary_metrics,
    build_cohort1_mayo_features,
    build_cohort2_hcv_features,
    build_cohort3_ilpd_features,
    build_universal_6lab_features,
    build_universal_8lab_features,
    fit_predict_family,
    fit_simplex_stack_binary,
    fit_simplex_stack_multiclass,
    harrell_c_index,
    mondrian_conformal_binary_oof,
    mondrian_conformal_multiclass_oof,
    multiclass_metrics,
    paired_delong_auroc,
    paired_wilcoxon_nll_binary,
    paired_wilcoxon_nll_multiclass,
    set_all_seeds,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"

UCI_URLS = {
    "uci_878_cirrhosis_survival.csv": "https://archive.ics.uci.edu/static/public/878/data.csv",
    "uci_571_hcv_fibrosis.csv": "https://archive.ics.uci.edu/static/public/571/data.csv",
    "uci_225_ilpd_liver.csv": "https://archive.ics.uci.edu/static/public/225/data.csv",
}
FAMILIES = ["B0_LogReg_L2", "F1_LightGBM", "F2_CatBoost", "F3_XGBoost", "F4_Hepatic_ResMLP"]


def ensure_data_and_verify_pins() -> Dict[str, dict]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    man_path = DATA_DIR / "manifest_liver_sha256.json"
    pinned = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}
    out = {}
    for fname, url in UCI_URLS.items():
        p = DATA_DIR / fname
        if not p.exists():
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                p.write_bytes(r.read())
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if fname in pinned:
            assert sha == pinned[fname]["sha256"], f"SHA-256 mismatch on {fname}"
        out[fname] = {"source_url": url, "bytes": len(raw), "sha256": sha}
    if not man_path.exists():
        man_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_binary_5fold_suite(
    X_df: pd.DataFrame,
    y: np.ndarray,
    ablation_drops: Dict[str, List[str]],
    clinical_score_cols: Dict[str, str],
    n_splits: int = 5,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, Dict[str, float], float]:
    """Run strictly zero-leakage nested 5-fold CV for all 5 families, clinical score baselines,
    LightGBM ablations, EqualAvg, NoNeural, and inside-fold NLL logit simplex BW_LIVER_PRISM.
    """
    n = len(y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.zeros(n, dtype=int)
    for fi, (_, va_idx) in enumerate(skf.split(X_df, y)):
        folds[va_idx] = fi

    X_all = X_df.to_numpy(dtype=np.float64)
    preds: Dict[str, np.ndarray] = {f: np.zeros(n, dtype=np.float64) for f in FAMILIES}
    for nm in list(clinical_score_cols.keys()) + list(ablation_drops.keys()):
        preds[nm] = np.zeros(n, dtype=np.float64)
    preds["Abl_NoNeural"] = np.zeros(n, dtype=np.float64)
    preds["Abl_EqualAvg"] = np.zeros(n, dtype=np.float64)
    preds["BW_LIVER_PRISM"] = np.zeros(n, dtype=np.float64)

    w_folds = []
    t_folds = []

    for fi in range(n_splits):
        tr_idx = np.where(folds != fi)[0]
        va_idx = np.where(folds == fi)[0]
        X_tr, y_tr = X_all[tr_idx], y[tr_idx]
        X_va = X_all[va_idx]

        # 1. Clinical score single-feature calibrated baselines (strictly fit on train fold)
        for cname, col in clinical_score_cols.items():
            s_tr = X_df[col].iloc[tr_idx].to_numpy(dtype=np.float64)
            s_va = X_df[col].iloc[va_idx].to_numpy(dtype=np.float64)
            med = float(np.nanmedian(s_tr))
            s_tr = np.where(np.isnan(s_tr), med, s_tr).reshape(-1, 1)
            s_va = np.where(np.isnan(s_va), med, s_va).reshape(-1, 1)
            lr = LogisticRegression(C=1.0, max_iter=500)
            lr.fit(s_tr, y_tr)
            preds[cname][va_idx] = np.clip(lr.predict_proba(s_va)[:, 1], 1e-6, 1.0 - 1e-6)

        # 2. Inner 4-fold CV strictly inside outer train fold to learn simplex weights leak-free
        inner_skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed + 100 + fi)
        in_oof = {f: np.zeros(len(tr_idx), dtype=np.float64) for f in FAMILIES}
        for ii, (itr, iva) in enumerate(inner_skf.split(X_tr, y_tr)):
            for fam in FAMILIES:
                in_oof[fam][iva] = fit_predict_family(
                    fam, X_tr[itr], y_tr[itr], X_tr[iva], n_classes=2, seed=seed + 10 * fi + ii
                )

        # Fit simplex weights on inner OOF ONLY
        w_all, temp_all, bias_all = fit_simplex_stack_binary([in_oof[f] for f in FAMILIES], y_tr)
        w_no_nn, temp_nn, bias_nn = fit_simplex_stack_binary([in_oof[f] for f in FAMILIES[:4]], y_tr)
        w_folds.append(w_all)
        t_folds.append(temp_all)

        # Fit all 5 families on full outer train fold -> predict outer val fold
        va_fam = []
        for fam in FAMILIES:
            pv = fit_predict_family(fam, X_tr, y_tr, X_va, n_classes=2, seed=seed + fi)
            preds[fam][va_idx] = pv
            va_fam.append(pv)

        preds["Abl_EqualAvg"][va_idx] = np.mean(va_fam, axis=0)
        preds["Abl_NoNeural"][va_idx] = apply_simplex_stack_binary(va_fam[:4], w_no_nn, temp_nn, bias_nn)
        preds["BW_LIVER_PRISM"][va_idx] = apply_simplex_stack_binary(va_fam, w_all, temp_all, bias_all)

        # 3. Feature-group ablations (LightGBM backbone)
        for aname, drop_cols in ablation_drops.items():
            keep = [c for c in X_df.columns if c not in drop_cols]
            X_ab_tr = X_df[keep].iloc[tr_idx].to_numpy(dtype=np.float64)
            X_ab_va = X_df[keep].iloc[va_idx].to_numpy(dtype=np.float64)
            preds[aname][va_idx] = fit_predict_family("F1_LightGBM", X_ab_tr, y_tr, X_ab_va, n_classes=2, seed=seed + fi)

    mean_w = {f: float(np.mean([wf[i] for wf in w_folds])) for i, f in enumerate(FAMILIES)}
    mean_t = float(np.mean(t_folds))
    return preds, folds, mean_w, mean_t


def run_multiclass_5fold_suite(
    X_df: pd.DataFrame,
    y: np.ndarray,
    n_classes: int,
    ablation_drops: Dict[str, List[str]],
    n_splits: int = 5,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, Dict[str, float], float]:
    n = len(y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.zeros(n, dtype=int)
    for fi, (_, va_idx) in enumerate(skf.split(X_df, y)):
        folds[va_idx] = fi

    X_all = X_df.to_numpy(dtype=np.float64)
    preds: Dict[str, np.ndarray] = {f: np.zeros((n, n_classes), dtype=np.float64) for f in FAMILIES}
    for nm in list(ablation_drops.keys()) + ["Abl_NoNeural", "Abl_EqualAvg", "BW_LIVER_PRISM"]:
        preds[nm] = np.zeros((n, n_classes), dtype=np.float64)

    w_folds = []
    t_folds = []

    for fi in range(n_splits):
        tr_idx = np.where(folds != fi)[0]
        va_idx = np.where(folds == fi)[0]
        X_tr, y_tr = X_all[tr_idx], y[tr_idx]
        X_va = X_all[va_idx]

        inner_skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed + 200 + fi)
        in_oof = {f: np.zeros((len(tr_idx), n_classes), dtype=np.float64) for f in FAMILIES}
        for ii, (itr, iva) in enumerate(inner_skf.split(X_tr, y_tr)):
            for fam in FAMILIES:
                in_oof[fam][iva] = fit_predict_family(
                    fam, X_tr[itr], y_tr[itr], X_tr[iva], n_classes=n_classes, seed=seed + 10 * fi + ii
                )

        w_all, temp_all = fit_simplex_stack_multiclass([in_oof[f] for f in FAMILIES], y_tr)
        w_no_nn, temp_nn = fit_simplex_stack_multiclass([in_oof[f] for f in FAMILIES[:4]], y_tr)
        w_folds.append(w_all)
        t_folds.append(temp_all)

        va_fam = []
        for fam in FAMILIES:
            pv = fit_predict_family(fam, X_tr, y_tr, X_va, n_classes=n_classes, seed=seed + fi)
            preds[fam][va_idx] = pv
            va_fam.append(pv)

        preds["Abl_EqualAvg"][va_idx] = np.mean(va_fam, axis=0)
        preds["Abl_NoNeural"][va_idx] = apply_simplex_stack_multiclass(va_fam[:4], w_no_nn, temp_nn)
        preds["BW_LIVER_PRISM"][va_idx] = apply_simplex_stack_multiclass(va_fam, w_all, temp_all)

        for aname, drop_cols in ablation_drops.items():
            keep = [c for c in X_df.columns if c not in drop_cols]
            X_ab_tr = X_df[keep].iloc[tr_idx].to_numpy(dtype=np.float64)
            X_ab_va = X_df[keep].iloc[va_idx].to_numpy(dtype=np.float64)
            preds[aname][va_idx] = fit_predict_family("F1_LightGBM", X_ab_tr, y_tr, X_ab_va, n_classes=n_classes, seed=seed + fi)

    mean_w = {f: float(np.mean([wf[i] for wf in w_folds])) for i, f in enumerate(FAMILIES)}
    mean_t = float(np.mean(t_folds))
    return preds, folds, mean_w, mean_t


def hostile_corruption_drift_check(df_raw: pd.DataFrame, folds: np.ndarray) -> float:
    """Verify live +1e9 corruption of ALL fold-0 test rows produces exact 0.000000e+00 drift on train rows."""
    X_clean, _, _ = build_cohort1_mayo_features(df_raw)
    df_cor = df_raw.copy()
    tst_mask = folds == 0
    for c in ["Bilirubin", "Albumin", "Copper", "Alk_Phos", "SGOT", "Platelets", "Prothrombin"]:
        df_cor[c] = pd.to_numeric(df_cor[c], errors="coerce")
        df_cor.loc[tst_mask, c] = 1e9
    X_cor, _, _ = build_cohort1_mayo_features(df_cor)
    tr_mask = ~tst_mask
    a = np.nan_to_num(X_clean.loc[tr_mask].to_numpy(dtype=np.float64), nan=-999.0)
    b = np.nan_to_num(X_cor.loc[tr_mask].to_numpy(dtype=np.float64), nan=-999.0)
    return float(np.max(np.abs(a - b)))


def run_all() -> None:
    t0 = time.time()
    set_all_seeds(42)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    man = ensure_data_and_verify_pins()
    print(f"[BW-LIVER-HEPATOLOGY-PRISM] Device={DEVICE} | Verified 3 official UCI CSVs")

    # =========================================================================
    # COHORT 1: UCI #878 Mayo Clinic PBC Cirrhosis Survival (N = 418, USA)
    # =========================================================================
    df_mayo = pd.read_csv(DATA_DIR / "uci_878_cirrhosis_survival.csv", na_values=["NaNN", "NA", "?", ""])
    X_mayo, mayo_idx_cols, mayo_portal_cols = build_cohort1_mayo_features(df_mayo)
    # Primary binary clinical endpoint: Transplant-Free Survival Failure (Death D or Transplant CL vs Censored C)
    y_mayo_bin = (df_mayo["Status"].isin(["D", "CL"])).astype(int).to_numpy()
    y_mayo_3c = df_mayo["Status"].map({"C": 0, "CL": 1, "D": 2}).astype(int).to_numpy()
    n_days = pd.to_numeric(df_mayo["N_Days"], errors="coerce").to_numpy(dtype=np.float64)
    ev_death = (df_mayo["Status"] == "D").astype(int).to_numpy()

    print(f"[Cohort 1 Mayo UCI #878] N={len(df_mayo)}, Adverse(D+CL)={y_mayo_bin.sum()} ({y_mayo_bin.mean()*100:.1f}%), Feats={X_mayo.shape[1]}")
    c1_preds, c1_folds, c1_w, c1_t = run_binary_5fold_suite(
        X_mayo,
        y_mayo_bin,
        ablation_drops={
            "Abl_NoHepaticIndices": mayo_idx_cols,
            "Abl_NoPortalSigns": mayo_portal_cols,
        },
        clinical_score_cols={
            "Clinical_MayoScore": "mayo_pbc_score",
            "Clinical_ALBI": "albi_score",
        },
        n_splits=5,
        seed=42,
    )
    c1_drift = hostile_corruption_drift_check(df_mayo, c1_folds)
    c1_metrics = {}
    for k, p in c1_preds.items():
        m = binary_metrics(y_mayo_bin, p)
        m["c_index_death"] = harrell_c_index(n_days, ev_death, p)
        m["c_index_tfs"] = harrell_c_index(n_days, y_mayo_bin, p)
        c1_metrics[k] = m

    c1_tests = {}
    p_prism_c1 = c1_preds["BW_LIVER_PRISM"]
    for k, p in c1_preds.items():
        if k == "BW_LIVER_PRISM":
            continue
        c1_tests[k] = {
            "delong_auroc": paired_delong_auroc(y_mayo_bin, p_prism_c1, p),
            "wilcoxon_nll": paired_wilcoxon_nll_binary(y_mayo_bin, p_prism_c1, p),
        }

    c1_mc = {
        "alpha_0.10": mondrian_conformal_binary_oof(y_mayo_bin, p_prism_c1, c1_folds, 0.10),
        "alpha_0.05": mondrian_conformal_binary_oof(y_mayo_bin, p_prism_c1, c1_folds, 0.05),
    }

    # Track A2: Hostile Temporal-Leakage Audit (what happens if N_Days is illegally leaked into features?)
    X_mayo_leak = X_mayo.copy()
    X_mayo_leak["LEAKED_N_Days"] = n_days
    leak_oof = np.zeros(len(y_mayo_bin), dtype=np.float64)
    for fi in range(5):
        tr, va = c1_folds != fi, c1_folds == fi
        leak_oof[va] = fit_predict_family(
            "F1_LightGBM", X_mayo_leak.to_numpy(dtype=np.float64)[tr], y_mayo_bin[tr],
            X_mayo_leak.to_numpy(dtype=np.float64)[va], n_classes=2, seed=42 + fi
        )
    leak_m = binary_metrics(y_mayo_bin, leak_oof)
    ndays_infl_pp = (leak_m["auroc"] - c1_metrics["F1_LightGBM"]["auroc"]) * 100.0

    # Track A3: 3-Class Competing-Risk Status (C=0, CL=1, D=2)
    c1_3c_preds, c1_3c_folds, c1_3c_w, c1_3c_t = run_multiclass_5fold_suite(
        X_mayo, y_mayo_3c, n_classes=3, ablation_drops={}, n_splits=5, seed=42
    )
    c1_3c_metrics = {k: multiclass_metrics(y_mayo_3c, p, 3) for k, p in c1_3c_preds.items()}

    # 5-Seed Shuffled-Target Null on Cohort 1
    null_aucs = {}
    X_m_np = X_mayo.to_numpy(dtype=np.float64)
    for sd in range(100, 105):
        rng = np.random.default_rng(sd)
        y_shuf = rng.permutation(y_mayo_bin)
        p_null = np.zeros(len(y_mayo_bin), dtype=np.float64)
        skf_n = StratifiedKFold(n_splits=5, shuffle=True, random_state=sd)
        for fi, (tr, va) in enumerate(skf_n.split(X_m_np, y_shuf)):
            p_null[va] = fit_predict_family("F1_LightGBM", X_m_np[tr], y_shuf[tr], X_m_np[va], n_classes=2, seed=sd + fi)
        null_aucs[f"seed_{sd}"] = float(roc_auc_score(y_shuf, p_null))
    c1_null = {
        "per_seed_auroc": null_aucs,
        "mean_auroc": float(np.mean(list(null_aucs.values()))),
        "std_auroc": float(np.std(list(null_aucs.values()))),
    }
    print(f"  -> C1 BW_LIVER_PRISM AUROC={c1_metrics['BW_LIVER_PRISM']['auroc']:.4f}, LL={c1_metrics['BW_LIVER_PRISM']['logloss']:.4f}, C-idx={c1_metrics['BW_LIVER_PRISM']['c_index_death']:.4f}, Mayo={c1_metrics['Clinical_MayoScore']['auroc']:.4f}, Null={c1_null['mean_auroc']:.4f}, Drift={c1_drift:.1e}")

    # =========================================================================
    # COHORT 2: UCI #571 Hannover MHH HCV Multi-Stage Fibrosis & Cirrhosis (N = 615, Germany)
    # =========================================================================
    df_hcv = pd.read_csv(DATA_DIR / "uci_571_hcv_fibrosis.csv", na_values=["NA", "?", ""])
    X_hcv, hcv_ratio_cols = build_cohort2_hcv_features(df_hcv)
    cat_map = {
        "0=Blood Donor": 0,
        "0s=suspect Blood Donor": 0,
        "1=Hepatitis": 1,
        "2=Fibrosis": 2,
        "3=Cirrhosis": 3,
    }
    y_hcv_4c = df_hcv["Category"].map(cat_map).astype(int).to_numpy()
    y_hcv_bin = (y_hcv_4c > 0).astype(int)
    y_hcv_cirr = (y_hcv_4c == 3).astype(int)

    print(f"[Cohort 2 HCV UCI #571] N={len(df_hcv)}, Classes={np.bincount(y_hcv_4c).tolist()}, Feats={X_hcv.shape[1]}")
    c2_preds, c2_folds, c2_w, c2_t = run_multiclass_5fold_suite(
        X_hcv,
        y_hcv_4c,
        n_classes=4,
        ablation_drops={"Abl_NoHepaticRatios": hcv_ratio_cols},
        n_splits=5,
        seed=42,
    )
    c2_metrics = {}
    for k, p in c2_preds.items():
        m = multiclass_metrics(y_hcv_4c, p, 4)
        p_any = 1.0 - p[:, 0]
        p_cirr = p[:, 3]
        m["any_hcv_auroc"] = float(roc_auc_score(y_hcv_bin, p_any))
        m["any_hcv_auprc"] = float(binary_metrics(y_hcv_bin, p_any)["auprc"])
        m["cirrhosis_auroc"] = float(roc_auc_score(y_hcv_cirr, p_cirr))
        c2_metrics[k] = m

    c2_tests = {}
    p_prism_c2 = c2_preds["BW_LIVER_PRISM"]
    for k, p in c2_preds.items():
        if k == "BW_LIVER_PRISM":
            continue
        c2_tests[k] = paired_wilcoxon_nll_multiclass(y_hcv_4c, p_prism_c2, p)

    c2_mc = {
        "alpha_0.10": mondrian_conformal_multiclass_oof(y_hcv_4c, p_prism_c2, c2_folds, 4, 0.10),
        "alpha_0.05": mondrian_conformal_multiclass_oof(y_hcv_4c, p_prism_c2, c2_folds, 4, 0.05),
    }
    print(f"  -> C2 BW_LIVER_PRISM MAUC={c2_metrics['BW_LIVER_PRISM']['macro_auroc']:.4f}, MF1={c2_metrics['BW_LIVER_PRISM']['macro_f1']:.4f}, Acc={c2_metrics['BW_LIVER_PRISM']['accuracy']*100:.2f}%, LL={c2_metrics['BW_LIVER_PRISM']['logloss']:.4f}")

    # =========================================================================
    # COHORT 3: UCI #225 Indian Liver Patient Dataset (ILPD, N = 583, India)
    # =========================================================================
    df_ilpd = pd.read_csv(DATA_DIR / "uci_225_ilpd_liver.csv", na_values=["NA", "?", ""])
    X_ilpd, ilpd_ratio_cols = build_cohort3_ilpd_features(df_ilpd)
    y_ilpd = (df_ilpd["Selector"] == 1).astype(int).to_numpy()

    print(f"[Cohort 3 ILPD UCI #225] N={len(df_ilpd)}, LiverDisease={y_ilpd.sum()} ({y_ilpd.mean()*100:.1f}%), Feats={X_ilpd.shape[1]}")
    c3_preds, c3_folds, c3_w, c3_t = run_binary_5fold_suite(
        X_ilpd,
        y_ilpd,
        ablation_drops={"Abl_NoHepaticRatios": ilpd_ratio_cols},
        clinical_score_cols={"Clinical_ALBI": "albi_score"},
        n_splits=5,
        seed=42,
    )
    c3_metrics = {k: binary_metrics(y_ilpd, p) for k, p in c3_preds.items()}
    c3_tests = {}
    p_prism_c3 = c3_preds["BW_LIVER_PRISM"]
    for k, p in c3_preds.items():
        if k == "BW_LIVER_PRISM":
            continue
        c3_tests[k] = {
            "delong_auroc": paired_delong_auroc(y_ilpd, p_prism_c3, p),
            "wilcoxon_nll": paired_wilcoxon_nll_binary(y_ilpd, p_prism_c3, p),
        }
    c3_mc = {
        "alpha_0.10": mondrian_conformal_binary_oof(y_ilpd, p_prism_c3, c3_folds, 0.10),
        "alpha_0.05": mondrian_conformal_binary_oof(y_ilpd, p_prism_c3, c3_folds, 0.05),
    }
    print(f"  -> C3 BW_LIVER_PRISM AUROC={c3_metrics['BW_LIVER_PRISM']['auroc']:.4f}, AUPRC={c3_metrics['BW_LIVER_PRISM']['auprc']:.4f}, LL={c3_metrics['BW_LIVER_PRISM']['logloss']:.4f}, ALBI={c3_metrics['Clinical_ALBI']['auroc']:.4f}")

    # =========================================================================
    # COHORT 4: Bidirectional Zero-Shot Cross-Continent Transfer Audit
    # Germany (UCI #571) <-> India (UCI #225) + -> USA Mayo Clinic (UCI #878)
    # =========================================================================
    print("[Cohort 4 Cross-Continent Zero-Shot Transfer] Germany <-> India <-> USA")
    U_de = build_universal_8lab_features(df_hcv, "hcv571").to_numpy(dtype=np.float64)
    U_in = build_universal_8lab_features(df_ilpd, "ilpd225").to_numpy(dtype=np.float64)

    def _fit_zero_shot_prism(X_src: np.ndarray, y_src: np.ndarray, X_tgt: np.ndarray, seed_base: int) -> Dict[str, np.ndarray]:
        skf_s = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed_base)
        oof_s = {f: np.zeros(len(y_src), dtype=np.float64) for f in FAMILIES}
        for fi, (tr, va) in enumerate(skf_s.split(X_src, y_src)):
            for fam in FAMILIES:
                oof_s[fam][va] = fit_predict_family(fam, X_src[tr], y_src[tr], X_src[va], n_classes=2, seed=seed_base + fi)
        w_s, t_s, b_s = fit_simplex_stack_binary([oof_s[f] for f in FAMILIES], y_src)
        out_p = {}
        tgt_list = []
        for fam in FAMILIES:
            pt = fit_predict_family(fam, X_src, y_src, X_tgt, n_classes=2, seed=seed_base)
            out_p[fam] = pt
            tgt_list.append(pt)
        out_p["Abl_EqualAvg"] = np.mean(tgt_list, axis=0)
        out_p["BW_LIVER_PRISM"] = apply_simplex_stack_binary(tgt_list, w_s, t_s, b_s)
        return out_p

    zs_de2in = _fit_zero_shot_prism(U_de, y_hcv_bin, U_in, seed_base=701)
    zs_in2de = _fit_zero_shot_prism(U_in, y_ilpd, U_de, seed_base=702)

    pi_de = float(y_hcv_bin.mean())
    pi_in = float(y_ilpd.mean())
    zs_de2in_res = {}
    for k, p in zs_de2in.items():
        p_cal = bayes_prior_shift_recalibrate(p, pi_de, pi_in)
        zs_de2in_res[k] = {
            "auroc": float(roc_auc_score(y_ilpd, p)),
            "auprc": float(binary_metrics(y_ilpd, p)["auprc"]),
            "brier_raw": float(brier_score_loss(y_ilpd, p)),
            "brier_prior_adjusted": float(brier_score_loss(y_ilpd, p_cal)),
        }
    zs_in2de_res = {}
    for k, p in zs_in2de.items():
        p_cal = bayes_prior_shift_recalibrate(p, pi_in, pi_de)
        zs_in2de_res[k] = {
            "any_hcv_auroc": float(roc_auc_score(y_hcv_bin, p)),
            "any_hcv_auprc": float(binary_metrics(y_hcv_bin, p)["auprc"]),
            "cirrhosis_auroc": float(roc_auc_score(y_hcv_cirr, p)),
            "brier_raw": float(brier_score_loss(y_hcv_bin, p)),
            "brier_prior_adjusted": float(brier_score_loss(y_hcv_bin, p_cal)),
        }

    # 3-Continent Severity Transfer: Train on Germany + India (6 universal labs) -> Zero-Shot USA Mayo Clinic Mortality/TFS
    U6_de = build_universal_6lab_features(df_hcv, "hcv571").to_numpy(dtype=np.float64)
    U6_in = build_universal_6lab_features(df_ilpd, "ilpd225").to_numpy(dtype=np.float64)
    U6_us = build_universal_6lab_features(df_mayo, "mayo878").to_numpy(dtype=np.float64)
    X_eurasia = np.vstack([U6_de, U6_in])
    y_eurasia = np.concatenate([y_hcv_bin, y_ilpd])
    zs_to_usa = _fit_zero_shot_prism(X_eurasia, y_eurasia, U6_us, seed_base=703)
    zs_to_usa_res = {}
    for k, p in zs_to_usa.items():
        zs_to_usa_res[k] = {
            "tfs_auroc": float(roc_auc_score(y_mayo_bin, p)),
            "death_auroc": float(roc_auc_score(ev_death, p)),
            "c_index_death": harrell_c_index(n_days, ev_death, p),
        }

    print(
        f"  -> DE->IN PRISM AUROC={zs_de2in_res['BW_LIVER_PRISM']['auroc']:.4f} (Brier {zs_de2in_res['BW_LIVER_PRISM']['brier_raw']:.3f}->{zs_de2in_res['BW_LIVER_PRISM']['brier_prior_adjusted']:.3f})"
        f" | IN->DE AnyHCV={zs_in2de_res['BW_LIVER_PRISM']['any_hcv_auroc']:.4f}, Cirrh={zs_in2de_res['BW_LIVER_PRISM']['cirrhosis_auroc']:.4f}"
        f" | DE+IN->USA Mayo TFS={zs_to_usa_res['BW_LIVER_PRISM']['tfs_auroc']:.4f}"
    )

    # =========================================================================
    # Persist Deterministic Replay NPZ + Summary JSON
    # =========================================================================
    npz_dict = {
        "c1_y_bin": y_mayo_bin,
        "c1_y_3c": y_mayo_3c,
        "c1_folds": c1_folds,
        "c1_n_days": n_days,
        "c1_ev_death": ev_death,
        "c1_leak_ndays_prob": leak_oof,
        "c2_y_4c": y_hcv_4c,
        "c2_folds": c2_folds,
        "c3_y_bin": y_ilpd,
        "c3_folds": c3_folds,
    }
    for k, p in c1_preds.items():
        npz_dict[f"c1_prob_{k}"] = p
    for k, p in c1_3c_preds.items():
        npz_dict[f"c1_3c_prob_{k}"] = p
    for k, p in c2_preds.items():
        npz_dict[f"c2_prob_{k}"] = p
    for k, p in c3_preds.items():
        npz_dict[f"c3_prob_{k}"] = p
    for k, p in zs_de2in.items():
        npz_dict[f"c4_de2in_{k}"] = p
    for k, p in zs_in2de.items():
        npz_dict[f"c4_in2de_{k}"] = p
    for k, p in zs_to_usa.items():
        npz_dict[f"c4_eurasia2usa_{k}"] = p

    replay_path = RES_DIR / "liver_prism_replay.npz"
    np.savez_compressed(replay_path, **npz_dict)
    replay_sha = hashlib.sha256(replay_path.read_bytes()).hexdigest()

    summary = {
        "benchmark_id": "liver-hepatology-uci",
        "device": str(DEVICE),
        "runtime_sec": round(time.time() - t0, 2),
        "total_clinical_patients": int(len(df_mayo) + len(df_hcv) + len(df_ilpd)),
        "data_manifest": man,
        "cohort1_uci878_mayo_418": {
            "n_patients": int(len(df_mayo)),
            "n_adverse_tfs": int(y_mayo_bin.sum()),
            "prevalence_adverse_tfs": float(y_mayo_bin.mean()),
            "status_counts": {"C": int((y_mayo_3c == 0).sum()), "CL": int((y_mayo_3c == 1).sum()), "D": int((y_mayo_3c == 2).sum())},
            "n_features": int(X_mayo.shape[1]),
            "hostile_test_corruption_drift": c1_drift,
            "mean_simplex_weights": c1_w,
            "mean_stack_temp": c1_t,
            "track_a1_tfs_metrics": c1_metrics,
            "paired_tests_vs_prism": c1_tests,
            "mondrian_conformal_tfs": c1_mc,
            "track_a2_ndays_leakage_audit": {
                "leaked_lgb_auroc": leak_m["auroc"],
                "honest_lgb_auroc": c1_metrics["F1_LightGBM"]["auroc"],
                "auroc_inflation_pp": float(ndays_infl_pp),
                "leaked_lgb_logloss": leak_m["logloss"],
            },
            "track_a3_3class_competing_risk": {
                "mean_simplex_weights": c1_3c_w,
                "metrics": c1_3c_metrics,
            },
            "null_shuffled_5seed": c1_null,
        },
        "cohort2_uci571_hcv_615": {
            "n_patients": int(len(df_hcv)),
            "n_classes": 4,
            "class_counts": {str(i): int((y_hcv_4c == i).sum()) for i in range(4)},
            "class_names": ["0_Donor_NonHCV", "1_Hepatitis", "2_Fibrosis", "3_Cirrhosis"],
            "n_features": int(X_hcv.shape[1]),
            "mean_simplex_weights": c2_w,
            "mean_stack_temp": c2_t,
            "cv5_metrics": c2_metrics,
            "paired_wilcoxon_nll_vs_prism": c2_tests,
            "mondrian_conformal_4class": c2_mc,
        },
        "cohort3_uci225_ilpd_583": {
            "n_patients": int(len(df_ilpd)),
            "n_liver_disease": int(y_ilpd.sum()),
            "prevalence_liver_disease": float(y_ilpd.mean()),
            "n_features": int(X_ilpd.shape[1]),
            "mean_simplex_weights": c3_w,
            "mean_stack_temp": c3_t,
            "cv5_metrics": c3_metrics,
            "paired_tests_vs_prism": c3_tests,
            "mondrian_conformal_ilpd": c3_mc,
        },
        "cohort4_cross_continent_zero_shot": {
            "shared_8lab_features": int(U_de.shape[1]),
            "germany_to_india_583": zs_de2in_res,
            "india_to_germany_615": zs_in2de_res,
            "eurasia_to_usa_mayo_418": zs_to_usa_res,
            "prevalence_shift": {"germany_hcv": pi_de, "india_ilpd": pi_in},
        },
        "artifacts": {
            "replay_npz": {
                "path": "results/liver_prism_replay.npz",
                "bytes": int(replay_path.stat().st_size),
                "sha256": replay_sha,
            }
        },
    }
    sum_path = RES_DIR / "liver_prism_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved summary ({sum_path.stat().st_size:,} B) & replay ({replay_path.stat().st_size:,} B) in {summary['runtime_sec']:.1f}s")


if __name__ == "__main__":
    run_all()
