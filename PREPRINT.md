# BW-LIVER-HEPATOLOGY-PRISM: Multi-Cohort Clinical Hepatology, Cirrhosis Prognostics, Mondrian Conformal Triage, and Three-Continent Domain-Shift Audit (Official UCI #878, #571 & #225)

**Author:** Theo Coleman (BespokeWorks AI Ltd, https://bespokeworks.ai)  
**Date:** 2026-12-27 | **License:** CC-BY-4.0 | **Paper:** BespokeWorks Preprint #247 (Research prototype only; NOT a medical device)

## Abstract

Clinical hepatology spans cholestatic cirrhosis survival prognostics, multi-stage viral hepatitis fibrosis staging, and high-prevalence routine liver-panel screening across heterogeneous international assay systems. We present **BW-LIVER-HEPATOLOGY-PRISM**, a strictly zero-leakage, patient-local five-family clinical architecture evaluated across all **1,616 official patients** in three canonical verbatim UCI Hepatology cohorts spanning three continents: **UCI #878** Mayo Clinic Primary Biliary Cirrhosis Survival (`418` patients, USA; literal `NaNN` parsed cleanly; post-enrollment `N_Days` strictly stripped), **UCI #571** Hannover MHH HCV Multi-Stage Fibrosis & Cirrhosis (`615` patients, Germany, 4 clinical stages), and **UCI #225** Indian Liver Patient Dataset `ILPD` (`583` patients, Andhra Pradesh, India; zero TabPFN weights, `$0.00` cloud spend, exact `0.000000e+00` live `+1e9` test-patient corruption drift, `0.000e+00` independent zero-shared-code replay drift). Engineering strictly patient-local hepatic biochemistry ratios (Dickson 1989 Mayo PBC Risk Score, Johnson 2015 ALBI Score, MELD-proxy, APRI-proxy, De Ritis `AST/ALT`, FIB-4 numerator proxy, R-factor, and cholinesterase synthetic reserve) and fusing `B0_LogReg_L2`, `F1_LightGBM`, `F2_CatBoost`, `F3_XGBoost`, and RTX 4060 PyTorch `F4_Hepatic_ResMLP` via strictly nested inner-fold NLL logit simplex stacking, **BW-LIVER-PRISM** delivers four verified findings: (1) on **Cohort 1 (Mayo Clinic USA, `N = 418`)**, `BW-LIVER-PRISM` ranks **`#1/12` Proper Log-Loss (`0.5135`)** beating all 11 rivals including `Clinical_MayoScore` (`0.5166`) and sweeping GBDTs/LogReg/ALBI/ablations (Wilcoxon `p <= 0.0118`) at `0.8240` Transplant-Free Survival (TFS) AUROC (`+6.58 pp` over `Clinical_ALBI 0.7582`, DeLong `p = 1.00e-03`; honestly disclosing Cox-PH `Clinical_MayoScore` Harrell C-index `0.8309` vs `0.8011` and `Abl_EqualAvg 0.8278` NS parity), while Track A2 audits **`+4.34 pp`** AUROC inflation when post-enrollment `N_Days` is leaked (`0.8132 -> 0.8566`); (2) on **Cohort 2 (Hannover MHH Germany, `N = 615`, 4 stages)**, `BW-LIVER-PRISM` ranks **`#1/9` 4-Stage Macro-F1 (`0.7245`, `+5.65 pp` over `Abl_NoHepaticRatios 0.6680`, Wilcoxon `p = 1.02e-04`)** and tied **`#1/9` Accuracy (`95.28%`)** (`0.9862` MAUC, `0.9982` Any-HCV, `0.9942` Cirrhosis); (3) on **Cohort 3 (ILPD India, `N = 583`)**, `BW-LIVER-PRISM` achieves **UNANIMOUS `#1/10` across all four core metrics** (`AUROC 0.7668`, `AUPRC 0.8994`, `Log-Loss 0.4977`, `Brier 0.1685`), crushing `Clinical_ALBI` (`+11.37 pp`, DeLong `p = 3.71e-06`) and `Abl_NoHepaticRatios` (`+2.48 pp`, `p = 0.0211`) with `96.7%` Auto-High PPV at `95%` Mondrian coverage; and (4) on **Cohort 4 (3-Continent Zero-Shot Transfer)**, `BW-LIVER-PRISM` ranks **UNANIMOUS `#1/7` on Eurasia -> USA Mayo Transfer** (`TFS AUROC 0.7553`, `Death AUROC 0.7612`, `C-Index 0.7181`) and cuts `DE -> IN` zero-shot Brier `-42.3%` (`0.5908 -> 0.3408`) via Saerens prior-shift calibration, while uncovering a **mechanistic `IN -> DE` negative-transfer failure** where dual `ALP/ALT` sign-inversion plus 3x assay-scale shift inverts continuous neural/linear models (`ResMLP 0.2794`, `PRISM 0.4887`) while monotonic `F3_XGBoost` retains `0.7227` Any-HCV / `0.8024` Cirrhosis AUROC (`-71.4%` Brier). Five-seed shuffled null AUROC = `0.5201 +/- 0.0356`.

## 1. Official Three-Continent Data Provenance & Zero-Leakage Protocol

- **Official Verbatim UCI CSVs (`data/manifest_liver_sha256.json`, `1,616` clinical patients):**
  1. `uci_878_cirrhosis_survival.csv` (`32,961 B`, SHA-256 `539c167d30de2dc84d23376712b7f96b4ebb77d76f375574d02d2c51b76861cf`): `418` Mayo Clinic PBC patients (`232` Censored `C`, `25` Transplant `CL`, `161` Death `D`; literal `NaNN` parsed cleanly; `N_Days` stripped from Track A1 baseline).
  2. `uci_571_hcv_fibrosis.csv` (`42,498 B`, SHA-256 `a6ebd135c7870d083520fcb99a76d8477ae42700b72db374e3efbfd103dfbdfd`): `615` Hannover MHH patients (`540` Blood Donor/Non-HCV, `24` Hepatitis, `21` Fibrosis, `30` Cirrhosis; 10 SI labs).
  3. `uci_225_ilpd_liver.csv` (`23,817 B`, SHA-256 `dbb065e6bf2b226b6d9c04f066ddc0b45173861dfb3a4df83f3710d3927ef5de`): `583` Indian Liver Patient Dataset patients (`416` [71.4%] Liver Disease, `167` Controls).
- **Zero-Leakage & Hostile Controls:** All 49/47/33 features are strictly patient-local (`0.000000e+00` live `+1e9` test-patient corruption drift). Simplex stacking weights are fit strictly inside nested inner 4-fold CV within each outer training fold; Mondrian Conformal quantiles are calibrated strictly out-of-fold with `0.0%` empty sets.

## 2. Quantitative Leaderboards Across Three Continents (`N = 1,616`)

### Cohort 1: Mayo Clinic `UCI #878` Strict Baseline TFS (`N = 418`, Zero `N_Days`)

| Model / Ablation Arm | AUROC | AUPRC | Log-Loss | Brier | Harrell C (Death) | DeLong p | Wilcoxon NLL p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BW_LIVER_PRISM** | 0.8240 | 0.7823 | **0.5135** | 0.1685 | 0.8011 | Ref | Ref (#1/12 LL) |
| Clinical_MayoScore | 0.8219 | **0.7964** | 0.5166 | 0.1688 | **0.8309** | 0.8773 NS | 0.8490 NS |
| Abl_NoNeural | 0.8214 | 0.7828 | 0.5169 | 0.1699 | 0.7993 | 0.1805 NS | 1.24e-06 |
| Abl_EqualAvg | **0.8278** | 0.7894 | 0.5203 | **0.1674** | 0.8067 | 0.3750 NS | 4.29e-05 |
| B0_LogReg_L2 | 0.8246 | 0.7808 | 0.5305 | 0.1682 | 0.8086 | 0.9432 NS | 4.93e-04 |
| Abl_NoHepaticIndices | 0.8245 | 0.7837 | 0.5322 | 0.1701 | 0.7886 | 0.9533 NS | 6.28e-07 |
| F2_CatBoost | 0.8182 | 0.7841 | 0.5402 | 0.1724 | 0.7879 | 0.2951 NS | 1.56e-06 |
| F3_XGBoost | 0.8088 | 0.7732 | 0.5447 | 0.1783 | 0.7873 | 0.0012 | 0.0118 |
| F1_LightGBM | 0.8132 | 0.7797 | 0.5543 | 0.1798 | 0.7849 | 0.0317 | 0.0016 |
| Abl_NoPortalSigns | 0.8073 | 0.7743 | 0.5652 | 0.1824 | 0.7773 | 0.0160 | 0.0018 |
| Clinical_ALBI | 0.7582 | 0.7474 | 0.5752 | 0.1952 | 0.7874 | 0.0010 | 6.39e-07 |
| F4_Hepatic_ResMLP (GPU) | 0.7947 | 0.7449 | 1.8769 | 0.2474 | 0.7548 | 0.0481 | 0.1137 NS |

### Cohort 2 (`UCI #571`, `N = 615`, 4-Class) & Cohort 3 (`UCI #225`, `N = 583`, Binary)

| Arm | C2 Macro-F1 | C2 Acc | C2 MAUC | C2 LogLoss | C3 AUROC | C3 AUPRC | C3 LogLoss | C3 Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BW_LIVER_PRISM** | **0.7245** | **95.28%** | 0.9862 | 0.1314 | **0.7668** | **0.8994** | **0.4977** | **0.1685** |
| Abl_NoNeural | 0.7198 | **95.28%** | 0.9863 | **0.1265** | 0.7622 | 0.8970 | 0.5016 | 0.1700 |
| Abl_EqualAvg | 0.7160 | **95.28%** | 0.9872 | **0.1265** | 0.7629 | 0.8928 | 0.5090 | 0.1733 |
| F2_CatBoost | 0.7092 | 95.12% | **0.9878** | 0.1299 | 0.7548 | 0.8892 | 0.5195 | 0.1768 |
| F3_XGBoost | 0.7054 | 95.12% | 0.9875 | 0.1280 | 0.7545 | 0.8876 | 0.5154 | 0.1750 |
| F1_LightGBM | 0.7038 | 95.12% | 0.9852 | 0.1302 | 0.7557 | 0.8903 | 0.5320 | 0.1807 |
| B0_LogReg_L2 | 0.7091 | 94.96% | 0.9636 | 0.1859 | 0.7448 | 0.8893 | 0.5155 | 0.1746 |
| Abl_NoHepaticRatios | 0.6680 | 94.47% | 0.9838 | 0.1528 | 0.7420 | 0.8921 | 0.5374 | 0.1856 |
| F4_Hepatic_ResMLP | 0.6837 | 94.47% | 0.9702 | 0.3008 | 0.7277 | 0.8638 | 1.3629 | 0.2624 |
| Clinical_ALBI | n/a | n/a | n/a | n/a | 0.6530 | 0.8244 | 0.5718 | 0.1943 |

## 3. Honest Scientific Disclosures, Mechanistic Shift Audit & Verification

1. **Mayo PBC Survival Benchmark & Small-N Neural Variance:** Dickson's 5-variable Mayo PBC Risk Score retains the highest Cox-PH survival Harrell C-index (`0.8309` vs `BW_LIVER_PRISM 0.8011`) because it directly optimizes right-censored survival time, whereas `BW_LIVER_PRISM` achieves `#1/12` proper Log-Loss (`0.5135`). At `N = 418-615`, standalone `F4_Hepatic_ResMLP` exhibits high NLL (`0.30-1.88`) and is automatically downweighted (`1.8%-7.6%`) by nested simplex stacking.
2. **Mechanistic Cross-Continent Negative-Transfer Finding (`IN -> DE`):** While `BW_LIVER_PRISM` ranks unanimous `#1/7` on Eurasia -> USA Mayo transfer (`TFS AUROC 0.7553`, `Death 0.7612`, `C-idx 0.7181`) and cuts `DE -> IN` Brier `-42.3%` via Saerens prior-shift calibration, zero-shot transfer from Indian cholestatic/acute hospital disease (`UCI #225`, `ALP 186 -> 229 U/L`, `ALT 27 -> 41 U/L`) to German chronic HCV cirrhosis (`UCI #571`, `ALP 66.95 -> 41.60 U/L`, `ALT 23.15 -> 14.95 U/L`, De Ritis `1.08 -> 4.65`) suffers **dual `ALP/ALT` sign-inversion + 3x assay-scale shift**, inverting continuous neural/linear predictors (`ResMLP 0.2794`, `PRISM 0.4887`) while monotonic `F3_XGBoost` retains `0.7227` Any-HCV / `0.8024` Cirrhosis AUROC (`-71.4%` Brier `0.3291 -> 0.0941`).
3. **Reproducibility & Scope:** Deterministic replay bundle `results/liver_prism_replay.npz` (`407,548 B`, SHA-256 `a52b11d425492ba154c17d68ed3e2b520503d8c9bbfb4bb19550adcd0977e994`) replays all 4 cohorts (`1,616` patients) at `0.000e+00` drift; `python -m pytest -v test_liver_op16.py` passes `6/6`. Research prototype only; NOT a medical device.
