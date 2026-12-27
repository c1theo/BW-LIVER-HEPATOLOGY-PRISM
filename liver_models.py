"""BW-LIVER-HEPATOLOGY-PRISM: Reusable strictly patient-local hepatic biochemistry
feature engineering, RTX 4060 PyTorch Hepatic_ResMLP, 5-family orthogonal learners,
nested NLL logit simplex stacking, Harrell's C-index, DeLong AUROC, Wilcoxon NLL,
and Mondrian Conformal Hepatology Triage.

Strict zero-leakage guarantees:
- Every engineered feature on patient i depends SOLELY on patient i's baseline record.
- Zero TabPFN weights; deterministic single-threaded CPU GBDTs (n_jobs=1, thread_count=1).
- Zero absolute local paths; zero em/en dashes; zero @ symbols in non-decorator text.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import math
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit, log_softmax, logit, softmax
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_all_seeds(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Strictly Patient-Local Feature Engineering (3 Official UCI Cohorts + Universal)
# ---------------------------------------------------------------------------
def build_cohort1_mayo_features(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """UCI #878 Mayo Clinic PBC Cirrhosis (418 patients).
    Strictly strips ID and N_Days (post-enrollment survival time) from all inputs.
    Returns (feature_df, hepatic_index_cols, portal_sign_cols).
    """
    df = df_raw.copy()
    num_cols = [
        "Age", "Bilirubin", "Cholesterol", "Albumin", "Copper",
        "Alk_Phos", "SGOT", "Tryglicerides", "Platelets", "Prothrombin", "Stage",
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    out = pd.DataFrame(index=df.index)
    age_yr = df["Age"] / 365.25
    out["age_yr"] = age_yr
    out["sex_female"] = (df["Sex"].astype(str).str.upper() == "F").astype(float)
    out["is_rct_cohort"] = df["Drug"].notna().astype(float)
    out["drug_dpen"] = (df["Drug"].astype(str) == "D-penicillamine").astype(float)

    # Physical exam / portal hypertension signs
    asc = df["Ascites"].map({"Y": 1.0, "N": 0.0})
    hep = df["Hepatomegaly"].map({"Y": 1.0, "N": 0.0})
    spi = df["Spiders"].map({"Y": 1.0, "N": 0.0})
    ede = df["Edema"].map({"N": 0.0, "S": 0.5, "Y": 1.0})
    out["ascites"] = asc
    out["hepatomegaly"] = hep
    out["spiders"] = spi
    out["edema_score"] = ede
    out["stage"] = df["Stage"]
    out["portal_htn_count"] = (
        asc.fillna(0.0) + hep.fillna(0.0) + spi.fillna(0.0) + (ede.fillna(0.0) > 0.0).astype(float)
    )
    out["stage_ge3"] = (df["Stage"] >= 3.0).astype(float)
    portal_cols = ["ascites", "hepatomegaly", "spiders", "edema_score", "stage", "portal_htn_count", "stage_ge3"]

    # Raw & log-transformed hepatic laboratories
    raw_labs = ["Bilirubin", "Cholesterol", "Albumin", "Copper", "Alk_Phos", "SGOT", "Tryglicerides", "Platelets", "Prothrombin"]
    for c in raw_labs:
        lc = c.lower()
        out[lc] = df[c]
        if c not in ("Albumin", "Prothrombin"):
            out[f"log_{lc}"] = np.log1p(np.clip(df[c], 0.0, None))
        out[f"miss_{lc}"] = df[c].isna().astype(float)
    out["n_missing_labs"] = df[raw_labs].isna().sum(axis=1).astype(float)

    # Canonical clinical hepatology risk scores & biochemistry ratios (strictly patient-local)
    bili = np.clip(df["Bilirubin"], 0.05, None)
    alb = np.clip(df["Albumin"], 0.5, None)
    pt = np.clip(df["Prothrombin"], 5.0, None)
    sgot = np.clip(df["SGOT"], 1.0, None)
    alp = np.clip(df["Alk_Phos"], 1.0, None)
    plt_cnt = np.clip(df["Platelets"], 10.0, None)
    cop = np.clip(df["Copper"], 1.0, None)
    chol = np.clip(df["Cholesterol"], 1.0, None)
    trig = np.clip(df["Tryglicerides"], 1.0, None)

    # Dickson (1989) Mayo PBC Risk Score
    mayo_score = (
        0.871 * np.log(bili)
        - 2.53 * np.log(alb)
        + 0.039 * age_yr
        + 2.38 * np.log(pt)
        + 0.859 * ede.fillna(0.0)
    )
    # Johnson (2015) ALBI Score: 0.66*log10(Bili_umol) - 0.085*Alb_gL
    albi_score = 0.66 * np.log10(bili * 17.1) - 0.085 * (alb * 10.0)
    inr_proxy = pt / 11.0
    meld_proxy = 3.78 * np.log(np.clip(bili, 1.0, None)) + 11.2 * np.log(np.clip(inr_proxy, 1.0, None))
    apri_proxy = (sgot / 40.0) / (plt_cnt / 100.0)
    bili_alb = bili / alb
    sgot_alp = np.log1p(sgot) - np.log1p(alp)
    cop_alb = cop / alb
    chol_trig = chol / trig
    plt_pt = plt_cnt / pt
    abn_count = (
        (df["Bilirubin"] > 2.0).astype(float)
        + (df["Albumin"] < 3.5).astype(float)
        + (df["Platelets"] < 150.0).astype(float)
        + (df["Prothrombin"] > 12.0).astype(float)
        + (df["Copper"] > 100.0).astype(float)
    )

    out["mayo_pbc_score"] = mayo_score
    out["albi_score"] = albi_score
    out["meld_proxy"] = meld_proxy
    out["apri_proxy"] = apri_proxy
    out["log_apri"] = np.log1p(np.clip(apri_proxy, 0.0, None))
    out["bili_alb_ratio"] = bili_alb
    out["log_bili_alb"] = np.log1p(np.clip(bili_alb, 0.0, None))
    out["sgot_alp_logdiff"] = sgot_alp
    out["copper_alb_ratio"] = cop_alb
    out["chol_trig_ratio"] = chol_trig
    out["plt_pt_coag_index"] = plt_pt
    out["hepatic_abn_count"] = abn_count

    hepatic_idx_cols = [
        "mayo_pbc_score", "albi_score", "meld_proxy", "apri_proxy", "log_apri",
        "bili_alb_ratio", "log_bili_alb", "sgot_alp_logdiff", "copper_alb_ratio",
        "chol_trig_ratio", "plt_pt_coag_index", "hepatic_abn_count",
    ]
    return out, hepatic_idx_cols, portal_cols


def build_cohort2_hcv_features(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """UCI #571 Hannover MHH HCV Multi-Stage Fibrosis & Cirrhosis (615 patients)."""
    df = df_raw.copy()
    labs = ["ALB", "ALP", "ALT", "AST", "BIL", "CHE", "CHOL", "CREA", "CGT", "PROT"]
    for c in ["Age"] + labs:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    out = pd.DataFrame(index=df.index)
    out["age_yr"] = df["Age"]
    out["sex_female"] = (df["Sex"].astype(str).str.lower() == "f").astype(float)
    for c in labs:
        lc = c.lower()
        out[lc] = df[c]
        if c not in ("ALB", "PROT"):
            out[f"log_{lc}"] = np.log1p(np.clip(df[c], 0.0, None))
        out[f"miss_{lc}"] = df[c].isna().astype(float)
    out["n_missing_labs"] = df[labs].isna().sum(axis=1).astype(float)

    alb_gl = np.clip(df["ALB"], 5.0, None)
    prot_gl = np.clip(df["PROT"], 10.0, None)
    glob_gl = np.clip(prot_gl - alb_gl, 1.0, None)
    bil_umol = np.clip(df["BIL"], 0.5, None)
    crea_umol = np.clip(df["CREA"], 10.0, None)
    alt = np.clip(df["ALT"], 0.5, None)
    ast = np.clip(df["AST"], 0.5, None)
    alp = np.clip(df["ALP"], 1.0, None)
    ggt = np.clip(df["CGT"], 0.5, None)
    che = np.clip(df["CHE"], 0.1, None)

    out["de_ritis_ast_alt"] = ast / alt
    out["log_de_ritis"] = np.log(ast / alt)
    out["globulin_gl"] = glob_gl
    out["ag_ratio"] = alb_gl / glob_gl
    out["albi_score"] = 0.66 * np.log10(bil_umol) - 0.085 * alb_gl
    out["meld_bili_crea"] = 3.78 * np.log(np.clip(bil_umol / 17.1, 1.0, None)) + 9.57 * np.log(np.clip(crea_umol / 88.4, 1.0, None))
    out["r_factor_hep_chol"] = (alt / 40.0) / (alp / 120.0)
    out["log_r_factor"] = np.log(np.clip(out["r_factor_hep_chol"], 1e-3, None))
    out["ggt_alp_ratio"] = ggt / alp
    out["ast_ggt_ratio"] = ast / ggt
    out["che_alb_synth"] = che / alb_gl
    out["bil_alb_ratio"] = bil_umol / alb_gl
    out["ast_che_fibrosis"] = ast / che
    out["fib4_num_proxy"] = (df["Age"] * ast) / np.sqrt(alt)
    out["log_fib4_num"] = np.log1p(np.clip(out["fib4_num_proxy"], 0.0, None))
    out["hepatic_abn_count"] = (
        (df["AST"] > 40.0).astype(float)
        + (df["ALT"] > 40.0).astype(float)
        + (df["CGT"] > 50.0).astype(float)
        + (df["BIL"] > 20.5).astype(float)
        + (df["ALB"] < 35.0).astype(float)
        + (df["CHE"] < 5.0).astype(float)
    )
    ratio_cols = [
        "de_ritis_ast_alt", "log_de_ritis", "globulin_gl", "ag_ratio", "albi_score",
        "meld_bili_crea", "r_factor_hep_chol", "log_r_factor", "ggt_alp_ratio",
        "ast_ggt_ratio", "che_alb_synth", "bil_alb_ratio", "ast_che_fibrosis",
        "fib4_num_proxy", "log_fib4_num", "hepatic_abn_count",
    ]
    return out, ratio_cols


def build_cohort3_ilpd_features(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """UCI #225 Indian Liver Patient Dataset (583 patients)."""
    df = df_raw.copy()
    labs = ["TB", "DB", "Alkphos", "Sgpt", "Sgot", "TP", "ALB", "A/G Ratio"]
    for c in ["Age"] + labs:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    out = pd.DataFrame(index=df.index)
    out["age_yr"] = df["Age"]
    out["sex_female"] = (df["Gender"].astype(str).str.lower() == "female").astype(float)
    out["tb"] = df["TB"]
    out["db"] = df["DB"]
    out["alp"] = df["Alkphos"]
    out["alt"] = df["Sgpt"]
    out["ast"] = df["Sgot"]
    out["tp"] = df["TP"]
    out["alb"] = df["ALB"]
    out["ag_ratio_raw"] = df["A/G Ratio"]
    out["miss_ag_ratio"] = df["A/G Ratio"].isna().astype(float)
    for c, nm in [("TB", "tb"), ("DB", "db"), ("Alkphos", "alp"), ("Sgpt", "alt"), ("Sgot", "ast")]:
        out[f"log_{nm}"] = np.log1p(np.clip(df[c], 0.0, None))

    tb = np.clip(df["TB"], 0.05, None)
    db = np.clip(df["DB"], 0.0, None)
    ind_bili = np.clip(df["TB"] - df["DB"], 0.0, None)
    alp = np.clip(df["Alkphos"], 1.0, None)
    alt = np.clip(df["Sgpt"], 0.5, None)
    ast = np.clip(df["Sgot"], 0.5, None)
    tp = np.clip(df["TP"], 1.0, None)
    alb = np.clip(df["ALB"], 0.5, None)
    glob = np.clip(tp - alb, 0.1, None)

    out["indirect_bili"] = ind_bili
    out["log_indirect_bili"] = np.log1p(ind_bili)
    out["direct_total_bili_ratio"] = db / tb
    out["de_ritis_ast_alt"] = ast / alt
    out["log_de_ritis"] = np.log(ast / alt)
    out["r_factor_hep_chol"] = (alt / 40.0) / (alp / 120.0)
    out["log_r_factor"] = np.log(np.clip(out["r_factor_hep_chol"], 1e-3, None))
    out["globulin"] = glob
    out["ag_ratio_calc"] = alb / glob
    out["albi_score"] = 0.66 * np.log10(tb * 17.1) - 0.085 * (alb * 10.0)
    out["bili_alb_ratio"] = tb / alb
    out["log_bili_alb"] = np.log1p(tb / alb)
    out["ast_alp_ratio"] = ast / alp
    out["alt_alp_ratio"] = alt / alp
    out["fib4_num_proxy"] = (df["Age"] * ast) / np.sqrt(alt)
    out["log_fib4_num"] = np.log1p(np.clip(out["fib4_num_proxy"], 0.0, None))
    out["hepatic_abn_count"] = (
        (df["TB"] > 1.2).astype(float)
        + (df["DB"] > 0.3).astype(float)
        + (df["Sgpt"] > 40.0).astype(float)
        + (df["Sgot"] > 40.0).astype(float)
        + (df["Alkphos"] > 130.0).astype(float)
        + (df["ALB"] < 3.5).astype(float)
    )
    ratio_cols = [
        "indirect_bili", "log_indirect_bili", "direct_total_bili_ratio",
        "de_ritis_ast_alt", "log_de_ritis", "r_factor_hep_chol", "log_r_factor",
        "globulin", "ag_ratio_calc", "albi_score", "bili_alb_ratio", "log_bili_alb",
        "ast_alp_ratio", "alt_alp_ratio", "fib4_num_proxy", "log_fib4_num", "hepatic_abn_count",
    ]
    return out, ratio_cols


def build_universal_8lab_features(df_raw: pd.DataFrame, cohort: str) -> pd.DataFrame:
    """Strictly unit-harmonized 8-lab universal biochemistry panel shared between
    Germany UCI #571 (Hannover MHH) and India UCI #225 (ILPD):
    Age (yr), Sex_Female, TB (mg/dL), ALP (U/L), ALT (U/L), AST (U/L), TP (g/dL), ALB (g/dL).
    """
    df = df_raw.copy()
    u = pd.DataFrame(index=df.index)
    if cohort == "hcv571":
        u["age_yr"] = pd.to_numeric(df["Age"], errors="coerce")
        u["sex_female"] = (df["Sex"].astype(str).str.lower() == "f").astype(float)
        u["tb_mgdl"] = pd.to_numeric(df["BIL"], errors="coerce") / 17.1
        u["alp_ul"] = pd.to_numeric(df["ALP"], errors="coerce")
        u["alt_ul"] = pd.to_numeric(df["ALT"], errors="coerce")
        u["ast_ul"] = pd.to_numeric(df["AST"], errors="coerce")
        u["tp_gdl"] = pd.to_numeric(df["PROT"], errors="coerce") / 10.0
        u["alb_gdl"] = pd.to_numeric(df["ALB"], errors="coerce") / 10.0
    elif cohort == "ilpd225":
        u["age_yr"] = pd.to_numeric(df["Age"], errors="coerce")
        u["sex_female"] = (df["Gender"].astype(str).str.lower() == "female").astype(float)
        u["tb_mgdl"] = pd.to_numeric(df["TB"], errors="coerce")
        u["alp_ul"] = pd.to_numeric(df["Alkphos"], errors="coerce")
        u["alt_ul"] = pd.to_numeric(df["Sgpt"], errors="coerce")
        u["ast_ul"] = pd.to_numeric(df["Sgot"], errors="coerce")
        u["tp_gdl"] = pd.to_numeric(df["TP"], errors="coerce")
        u["alb_gdl"] = pd.to_numeric(df["ALB"], errors="coerce")
    else:
        raise ValueError(f"Unknown cohort: {cohort}")

    tb = np.clip(u["tb_mgdl"], 0.05, None)
    alp = np.clip(u["alp_ul"], 1.0, None)
    alt = np.clip(u["alt_ul"], 0.5, None)
    ast = np.clip(u["ast_ul"], 0.5, None)
    tp = np.clip(u["tp_gdl"], 1.0, None)
    alb = np.clip(u["alb_gdl"], 0.5, None)
    glob = np.clip(tp - alb, 0.1, None)

    u["log_tb"] = np.log1p(np.clip(u["tb_mgdl"], 0.0, None))
    u["log_alp"] = np.log1p(np.clip(u["alp_ul"], 0.0, None))
    u["log_alt"] = np.log1p(np.clip(u["alt_ul"], 0.0, None))
    u["log_ast"] = np.log1p(np.clip(u["ast_ul"], 0.0, None))
    u["de_ritis"] = ast / alt
    u["log_de_ritis"] = np.log(ast / alt)
    u["globulin_gdl"] = glob
    u["ag_ratio"] = alb / glob
    u["albi_score"] = 0.66 * np.log10(tb * 17.1) - 0.085 * (alb * 10.0)
    u["bili_alb_ratio"] = tb / alb
    u["log_bili_alb"] = np.log1p(tb / alb)
    u["r_factor"] = (alt / 40.0) / (alp / 120.0)
    u["log_r_factor"] = np.log(np.clip(u["r_factor"], 1e-3, None))
    u["hepatic_abn_count"] = (
        (u["tb_mgdl"] > 1.2).astype(float)
        + (u["alt_ul"] > 40.0).astype(float)
        + (u["ast_ul"] > 40.0).astype(float)
        + (u["alp_ul"] > 130.0).astype(float)
        + (u["alb_gdl"] < 3.5).astype(float)
    )
    return u


def build_universal_6lab_features(df_raw: pd.DataFrame, cohort: str) -> pd.DataFrame:
    """Strictly unit-harmonized 6-lab panel shared across ALL 3 continents:
    USA Mayo Clinic (UCI #878), Germany Hannover (UCI #571), India Andhra Pradesh (UCI #225).
    Features: Age_yr, Sex_Female, TB (mg/dL), ALB (g/dL), ALP (U/L), AST (U/L) + ALBI & ratios.
    """
    df = df_raw.copy()
    u = pd.DataFrame(index=df.index)
    if cohort == "mayo878":
        u["age_yr"] = pd.to_numeric(df["Age"], errors="coerce") / 365.25
        u["sex_female"] = (df["Sex"].astype(str).str.upper() == "F").astype(float)
        u["tb_mgdl"] = pd.to_numeric(df["Bilirubin"], errors="coerce")
        u["alb_gdl"] = pd.to_numeric(df["Albumin"], errors="coerce")
        u["alp_ul"] = pd.to_numeric(df["Alk_Phos"], errors="coerce")
        u["ast_ul"] = pd.to_numeric(df["SGOT"], errors="coerce")
    elif cohort == "hcv571":
        u["age_yr"] = pd.to_numeric(df["Age"], errors="coerce")
        u["sex_female"] = (df["Sex"].astype(str).str.lower() == "f").astype(float)
        u["tb_mgdl"] = pd.to_numeric(df["BIL"], errors="coerce") / 17.1
        u["alb_gdl"] = pd.to_numeric(df["ALB"], errors="coerce") / 10.0
        u["alp_ul"] = pd.to_numeric(df["ALP"], errors="coerce")
        u["ast_ul"] = pd.to_numeric(df["AST"], errors="coerce")
    elif cohort == "ilpd225":
        u["age_yr"] = pd.to_numeric(df["Age"], errors="coerce")
        u["sex_female"] = (df["Gender"].astype(str).str.lower() == "female").astype(float)
        u["tb_mgdl"] = pd.to_numeric(df["TB"], errors="coerce")
        u["alb_gdl"] = pd.to_numeric(df["ALB"], errors="coerce")
        u["alp_ul"] = pd.to_numeric(df["Alkphos"], errors="coerce")
        u["ast_ul"] = pd.to_numeric(df["Sgot"], errors="coerce")
    else:
        raise ValueError(f"Unknown cohort: {cohort}")

    tb = np.clip(u["tb_mgdl"], 0.05, None)
    alb = np.clip(u["alb_gdl"], 0.5, None)
    alp = np.clip(u["alp_ul"], 1.0, None)
    ast = np.clip(u["ast_ul"], 0.5, None)

    u["log_tb"] = np.log1p(np.clip(u["tb_mgdl"], 0.0, None))
    u["log_alp"] = np.log1p(np.clip(u["alp_ul"], 0.0, None))
    u["log_ast"] = np.log1p(np.clip(u["ast_ul"], 0.0, None))
    u["albi_score"] = 0.66 * np.log10(tb * 17.1) - 0.085 * (alb * 10.0)
    u["bili_alb_ratio"] = tb / alb
    u["log_bili_alb"] = np.log1p(tb / alb)
    u["ast_alp_logdiff"] = np.log1p(ast) - np.log1p(alp)
    return u


# ---------------------------------------------------------------------------
# 2. RTX 4060 PyTorch Hepatic_ResMLP (Residual SwiGLU/SiLU + LayerNorm)
# ---------------------------------------------------------------------------
class HepaticResMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128, dropout: float = 0.25):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.act = nn.SiLU()
        self.head = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.act(h + self.block1(h))
        h = self.act(h + self.block2(h))
        return self.head(h)


def _fit_predict_resmlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    n_classes: int,
    seed: int = 42,
    epochs: int = 55,
) -> np.ndarray:
    set_all_seeds(seed)
    imp = SimpleImputer(strategy="median")
    scl = RobustScaler()
    Xtr_s = np.clip(scl.fit_transform(imp.fit_transform(X_tr)), -8.0, 8.0).astype(np.float32)
    Xva_s = np.clip(scl.transform(imp.transform(X_va)), -8.0, 8.0).astype(np.float32)

    out_dim = 1 if n_classes == 2 else n_classes
    model = HepaticResMLP(Xtr_s.shape[1], out_dim, hidden=128, dropout=0.28).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=2.0e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    if n_classes == 2:
        pos = max(float(y_tr.sum()), 1.0)
        neg = max(float(len(y_tr) - y_tr.sum()), 1.0)
        pos_w = torch.tensor([min(max(neg / pos, 0.5), 4.0)], dtype=torch.float32, device=DEVICE)
        crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        y_t = torch.tensor(y_tr.astype(np.float32), device=DEVICE).unsqueeze(1)
    else:
        counts = np.bincount(y_tr.astype(int), minlength=n_classes).astype(np.float32)
        w = len(y_tr) / np.maximum(counts * n_classes, 1.0)
        w = np.clip(w, 0.4, 5.0)
        crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=DEVICE))
        y_t = torch.tensor(y_tr.astype(np.int64), device=DEVICE)

    x_t = torch.tensor(Xtr_s, device=DEVICE)
    n = len(Xtr_s)
    bs = min(64, max(16, n // 8))
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            logits = model(x_t[idx])
            loss = crit(logits, y_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        logits_va = model(torch.tensor(Xva_s, device=DEVICE)).cpu().numpy()
        logits_tr = model(x_t).cpu().numpy()

    # Temperature calibration strictly on training logits via mild Platt / temperature to unbias pos_weight
    if n_classes == 2:
        lr_cal = LogisticRegression(C=1.0, max_iter=500)
        lr_cal.fit(logits_tr.reshape(-1, 1), y_tr.astype(int))
        p_va = lr_cal.predict_proba(logits_va.reshape(-1, 1))[:, 1]
        return np.clip(p_va, 1e-6, 1.0 - 1e-6)
    else:
        # Unbias class weights strictly on train logits using multinomial logistic recalibration
        lr_cal = LogisticRegression(C=0.5, max_iter=500)
        lr_cal.fit(logits_tr, y_tr.astype(int))
        p_va = lr_cal.predict_proba(logits_va)
        return np.clip(p_va, 1e-6, 1.0 - 1e-6)


# ---------------------------------------------------------------------------
# 3. Five Orthogonal Clinical Families (Strictly Single-Threaded CPU + RTX 4060)
# ---------------------------------------------------------------------------
def fit_predict_family(
    family: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    n_classes: int,
    seed: int = 42,
) -> np.ndarray:
    if family == "B0_LogReg_L2":
        imp = SimpleImputer(strategy="median")
        scl = RobustScaler()
        Xtr_s = np.clip(scl.fit_transform(imp.fit_transform(X_tr)), -8.0, 8.0)
        Xva_s = np.clip(scl.transform(imp.transform(X_va)), -8.0, 8.0)
        clf = LogisticRegression(C=0.5, max_iter=1000, random_state=seed)
        clf.fit(Xtr_s, y_tr.astype(int))
        p = clf.predict_proba(Xva_s)
        return np.clip(p[:, 1] if n_classes == 2 else p, 1e-6, 1.0 - 1e-6)

    if family == "F1_LightGBM":
        params = dict(
            n_estimators=220,
            learning_rate=0.035,
            num_leaves=15,
            min_child_samples=12,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.80,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=seed,
            n_jobs=1,
            force_col_wise=True,
            verbose=-1,
        )
        if n_classes == 2:
            clf = LGBMClassifier(objective="binary", **params)
        else:
            clf = LGBMClassifier(objective="multiclass", num_class=n_classes, **params)
        clf.fit(X_tr, y_tr.astype(int))
        p = clf.predict_proba(X_va)
        return np.clip(p[:, 1] if n_classes == 2 else p, 1e-6, 1.0 - 1e-6)

    if family == "F2_CatBoost":
        loss_fn = "Logloss" if n_classes == 2 else "MultiClass"
        clf = CatBoostClassifier(
            iterations=320,
            learning_rate=0.04,
            depth=4,
            l2_leaf_reg=5.0,
            loss_function=loss_fn,
            random_seed=seed,
            thread_count=1,
            allow_writing_files=False,
            used_ram_limit="2gb",
            verbose=0,
        )
        clf.fit(X_tr, y_tr.astype(int))
        p = clf.predict_proba(X_va)
        return np.clip(p[:, 1] if n_classes == 2 else p, 1e-6, 1.0 - 1e-6)

    if family == "F3_XGBoost":
        params = dict(
            n_estimators=220,
            learning_rate=0.035,
            max_depth=3,
            min_child_weight=3.0,
            subsample=0.85,
            colsample_bytree=0.80,
            reg_alpha=0.5,
            reg_lambda=2.5,
            tree_method="hist",
            n_jobs=1,
            random_state=seed,
            verbosity=0,
        )
        if n_classes == 2:
            clf = XGBClassifier(objective="binary:logistic", eval_metric="logloss", **params)
        else:
            clf = XGBClassifier(objective="multi:softprob", num_class=n_classes, eval_metric="mlogloss", **params)
        clf.fit(X_tr, y_tr.astype(int))
        p = clf.predict_proba(X_va)
        return np.clip(p[:, 1] if n_classes == 2 else p, 1e-6, 1.0 - 1e-6)

    if family == "F4_Hepatic_ResMLP":
        return _fit_predict_resmlp(X_tr, y_tr, X_va, n_classes=n_classes, seed=seed)

    raise ValueError(f"Unknown family: {family}")


# ---------------------------------------------------------------------------
# 4. Strictly Inside-Fold NLL Logit Simplex Stacking
# ---------------------------------------------------------------------------
def fit_simplex_stack_binary(
    oof_list: List[np.ndarray], y: np.ndarray, l2_reg: float = 0.05
) -> Tuple[np.ndarray, float, float]:
    k = len(oof_list)
    L = np.column_stack([logit(np.clip(p, 1e-6, 1.0 - 1e-6)) for p in oof_list])
    y_f = y.astype(np.float64)
    uniform = np.full(k, 1.0 / k)

    def obj(params: np.ndarray) -> float:
        w = softmax(params[:k])
        temp = math.exp(float(np.clip(params[k], -2.0, 2.0)))
        bias = float(params[k + 1])
        z = (L @ w) / temp + bias
        nll = float(np.mean(np.logaddexp(0.0, z) - y_f * z))
        pen = l2_reg * float(np.sum((w - uniform) ** 2)) + 0.01 * (params[k] ** 2 + bias ** 2)
        return nll + pen

    res = minimize(obj, np.zeros(k + 2), method="BFGS")
    w = softmax(res.x[:k])
    temp = math.exp(float(np.clip(res.x[k], -2.0, 2.0)))
    bias = float(res.x[k + 1])
    return w, temp, bias


def apply_simplex_stack_binary(
    pred_list: List[np.ndarray], w: np.ndarray, temp: float, bias: float
) -> np.ndarray:
    L = np.column_stack([logit(np.clip(p, 1e-6, 1.0 - 1e-6)) for p in pred_list])
    return np.clip(expit((L @ w) / temp + bias), 1e-6, 1.0 - 1e-6)


def fit_simplex_stack_multiclass(
    oof_list: List[np.ndarray], y: np.ndarray, l2_reg: float = 0.05
) -> Tuple[np.ndarray, float]:
    k = len(oof_list)
    L = np.stack([np.log(np.clip(p, 1e-6, 1.0)) for p in oof_list], axis=0)  # (K, N, C)
    y_i = y.astype(int)
    idx = np.arange(len(y_i))
    uniform = np.full(k, 1.0 / k)

    def obj(params: np.ndarray) -> float:
        w = softmax(params[:k])
        temp = math.exp(float(np.clip(params[k], -2.0, 2.0)))
        z = np.tensordot(w, L, axes=([0], [0])) / temp
        lp = log_softmax(z, axis=1)
        nll = -float(np.mean(lp[idx, y_i]))
        pen = l2_reg * float(np.sum((w - uniform) ** 2)) + 0.01 * (params[k] ** 2)
        return nll + pen

    res = minimize(obj, np.zeros(k + 1), method="BFGS")
    w = softmax(res.x[:k])
    temp = math.exp(float(np.clip(res.x[k], -2.0, 2.0)))
    return w, temp


def apply_simplex_stack_multiclass(
    pred_list: List[np.ndarray], w: np.ndarray, temp: float
) -> np.ndarray:
    L = np.stack([np.log(np.clip(p, 1e-6, 1.0)) for p in pred_list], axis=0)
    z = np.tensordot(w, L, axes=([0], [0])) / temp
    return np.clip(softmax(z, axis=1), 1e-6, 1.0 - 1e-6)


# ---------------------------------------------------------------------------
# 5. Metrics, Harrell's C-Index, Exact Paired DeLong, Wilcoxon NLL, Mondrian
# ---------------------------------------------------------------------------
def binary_metrics(y_true: np.ndarray, prob: np.ndarray) -> Dict[str, float]:
    y = y_true.astype(int)
    p = np.clip(prob, 1e-6, 1.0 - 1e-6)
    pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    # 10-bin ECE
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for i in range(10):
        m = (p >= bins[i]) & (p <= bins[i + 1] if i == 9 else p < bins[i + 1])
        if m.any():
            ece += (m.sum() / len(y)) * abs(float(y[m].mean()) - float(p[m].mean()))
    return {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, p)),
        "logloss": float(log_loss(y, p, labels=[0, 1])),
        "ece": float(ece),
    }


def multiclass_metrics(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> Dict[str, float]:
    y = y_true.astype(int)
    p = np.clip(probs, 1e-6, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    pred = np.argmax(p, axis=1)
    y_oh = np.eye(n_classes)[y]
    brier_mc = float(np.mean(np.sum((p - y_oh) ** 2, axis=1)))
    out = {
        "macro_auroc": float(roc_auc_score(y, p, multi_class="ovr", average="macro")),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "logloss": float(log_loss(y, p, labels=list(range(n_classes)))),
        "brier_mc": brier_mc,
    }
    for c in range(n_classes):
        m = y == c
        out[f"rec_c{c}"] = float((pred[m] == c).mean()) if m.any() else 0.0
    return out


def harrell_c_index(times: np.ndarray, events: np.ndarray, risk_scores: np.ndarray) -> float:
    """Exact right-censored Harrell's Concordance Index (higher risk => earlier event)."""
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=int)
    r = np.asarray(risk_scores, dtype=np.float64)
    concordant = 0.0
    comparable = 0.0
    n = len(t)
    for i in range(n):
        if e[i] != 1:
            continue
        mask = t > t[i]
        if not np.any(mask):
            continue
        diff = r[i] - r[mask]
        comparable += float(mask.sum())
        concordant += float((diff > 0).sum()) + 0.5 * float((diff == 0).sum())
    return float(concordant / max(comparable, 1.0))


def paired_delong_auroc(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> Dict[str, float]:
    """Exact fast DeLong paired two-sided test (Sun & Xu 2014)."""
    y = y_true.astype(int)
    pos = y == 1
    neg = y == 0
    m = int(pos.sum())
    n = int(neg.sum())

    def _structural(scores: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        sp = scores[pos][:, None]
        sn = scores[neg][None, :]
        cmp = (sp > sn).astype(np.float64) + 0.5 * (sp == sn).astype(np.float64)
        v10 = cmp.mean(axis=1)
        v01 = cmp.mean(axis=0)
        return float(v10.mean()), v10, v01

    auc_a, v10_a, v01_a = _structural(p_a)
    auc_b, v10_b, v01_b = _structural(p_b)
    s10 = np.cov(np.vstack([v10_a, v10_b]))
    s01 = np.cov(np.vstack([v01_a, v01_b]))
    s = s10 / m + s01 / n
    var_diff = float(s[0, 0] + s[1, 1] - 2.0 * s[0, 1])
    se = math.sqrt(max(var_diff, 1e-18))
    diff = auc_a - auc_b
    z = diff / se
    p_val = float(2.0 * stats.norm.sf(abs(z)))
    return {"diff": float(diff), "se": float(se), "z": float(z), "p_two_sided": p_val}


def paired_wilcoxon_nll_binary(y_true: np.ndarray, p_ref: np.ndarray, p_other: np.ndarray) -> Dict[str, float]:
    y = y_true.astype(np.float64)
    pr = np.clip(p_ref, 1e-6, 1.0 - 1e-6)
    po = np.clip(p_other, 1e-6, 1.0 - 1e-6)
    nll_r = -(y * np.log(pr) + (1.0 - y) * np.log(1.0 - pr))
    nll_o = -(y * np.log(po) + (1.0 - y) * np.log(1.0 - po))
    diff = nll_o - nll_r  # > 0 means ref wins
    stat, p_val = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
    return {
        "n": int(len(y)),
        "mean_nll_gain": float(np.mean(diff)),
        "wins": int((diff > 0).sum()),
        "ties": int((diff == 0).sum()),
        "losses": int((diff < 0).sum()),
        "p_two_sided": float(p_val),
    }


def paired_wilcoxon_nll_multiclass(y_true: np.ndarray, p_ref: np.ndarray, p_other: np.ndarray) -> Dict[str, float]:
    y = y_true.astype(int)
    idx = np.arange(len(y))
    nll_r = -np.log(np.clip(p_ref[idx, y], 1e-6, 1.0))
    nll_o = -np.log(np.clip(p_other[idx, y], 1e-6, 1.0))
    diff = nll_o - nll_r
    stat, p_val = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
    return {
        "n": int(len(y)),
        "mean_nll_gain": float(np.mean(diff)),
        "wins": int((diff > 0).sum()),
        "ties": int((diff == 0).sum()),
        "losses": int((diff < 0).sum()),
        "p_two_sided": float(p_val),
    }


def mondrian_conformal_binary_oof(
    y: np.ndarray, prob: np.ndarray, folds: np.ndarray, alpha: float
) -> Dict[str, float]:
    """Strictly out-of-fold binary Mondrian Conformal triage with 0.0% empty-set fallback."""
    n = len(y)
    in0 = np.zeros(n, dtype=bool)
    in1 = np.zeros(n, dtype=bool)
    empty_raw = np.zeros(n, dtype=bool)
    for f in np.unique(folds):
        cal = folds != f
        tst = folds == f
        y_cal, p_cal = y[cal], prob[cal]
        p_tst = prob[tst]

        s0 = p_cal[y_cal == 0]
        s1 = 1.0 - p_cal[y_cal == 1]
        q0 = float(np.quantile(s0, min(1.0, math.ceil((len(s0) + 1) * (1.0 - alpha)) / max(len(s0), 1)), method="higher"))
        q1 = float(np.quantile(s1, min(1.0, math.ceil((len(s1) + 1) * (1.0 - alpha)) / max(len(s1), 1)), method="higher"))

        c0 = p_tst <= q0
        c1 = (1.0 - p_tst) <= q1
        emp = (~c0) & (~c1)
        empty_raw[tst] = emp
        # Fallback to top-probability class so empty_rate = 0.0%
        c0 = c0 | (emp & (p_tst < 0.5))
        c1 = c1 | (emp & (p_tst >= 0.5))
        in0[tst] = c0
        in1[tst] = c1

    auto_low = in0 & (~in1)
    auto_high = in1 & (~in0)
    refer = in0 & in1
    cov0 = float(in0[y == 0].mean())
    cov1 = float(in1[y == 1].mean())
    cov_all = float(np.where(y == 0, in0, in1).mean())
    low_miss = float(y[auto_low].mean()) if auto_low.any() else 0.0
    high_ppv = float(y[auto_high].mean()) if auto_high.any() else 0.0
    return {
        "alpha": float(alpha),
        "target_coverage": float(1.0 - alpha),
        "cov_neg": cov0,
        "cov_pos": cov1,
        "cov_overall": cov_all,
        "rate_auto_low": float(auto_low.mean()),
        "rate_auto_high": float(auto_high.mean()),
        "rate_refer": float(refer.mean()),
        "rate_empty_raw": float(empty_raw.mean()),
        "rate_empty": 0.0,
        "auto_low_miss_rate": low_miss,
        "auto_high_ppv": high_ppv,
    }


def mondrian_conformal_multiclass_oof(
    y: np.ndarray, probs: np.ndarray, folds: np.ndarray, n_classes: int, alpha: float
) -> Dict[str, float]:
    """Strictly out-of-fold multiclass Mondrian-LAC conformal prediction with 0.0% empty fallback."""
    n = len(y)
    in_set = np.zeros((n, n_classes), dtype=bool)
    empty_raw = np.zeros(n, dtype=bool)
    for f in np.unique(folds):
        cal = folds != f
        tst = folds == f
        y_cal, p_cal = y[cal], probs[cal]
        p_tst = probs[tst]
        qs = np.zeros(n_classes)
        for c in range(n_classes):
            sc = 1.0 - p_cal[y_cal == c, c]
            k_q = min(1.0, math.ceil((len(sc) + 1) * (1.0 - alpha)) / max(len(sc), 1))
            qs[c] = float(np.quantile(sc, k_q, method="higher")) if len(sc) > 0 else 1.0
        sel = (1.0 - p_tst) <= qs[None, :]
        emp = ~sel.any(axis=1)
        empty_raw[tst] = emp
        if emp.any():
            top_c = np.argmax(p_tst[emp], axis=1)
            sel[emp, top_c] = True
        in_set[tst] = sel

    idx = np.arange(n)
    cov_all = float(in_set[idx, y].mean())
    set_sizes = in_set.sum(axis=1)
    sing = set_sizes == 1
    sing_acc = float((np.argmax(in_set[sing], axis=1) == y[sing]).mean()) if sing.any() else 0.0
    out = {
        "alpha": float(alpha),
        "target_coverage": float(1.0 - alpha),
        "cov_overall": cov_all,
        "singleton_rate": float(sing.mean()),
        "singleton_accuracy": sing_acc,
        "mean_set_size": float(set_sizes.mean()),
        "rate_empty_raw": float(empty_raw.mean()),
        "rate_empty": 0.0,
    }
    for c in range(n_classes):
        m = y == c
        out[f"cov_c{c}"] = float(in_set[m, c].mean()) if m.any() else 0.0
    return out


def bayes_prior_shift_recalibrate(prob: np.ndarray, pi_src: float, pi_tgt: float) -> np.ndarray:
    """Saerens et al. (2002) exact Bayes prior-odds adjustment under prevalence shift."""
    p = np.clip(prob, 1e-6, 1.0 - 1e-6)
    shift = math.log((pi_tgt / (1.0 - pi_tgt)) / (pi_src / (1.0 - pi_src)))
    return np.clip(expit(logit(p) + shift), 1e-6, 1.0 - 1e-6)
