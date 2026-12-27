# BW-LIVER-HEPATOLOGY-PRISM

**Multi-Cohort Clinical Hepatology, Cirrhosis Prognostics, Mondrian Conformal Triage, and Three-Continent Domain-Shift Audit (Official UCI #878, #571 & #225, 1,616 Patients)**

- **Author:** Theo Coleman (BespokeWorks AI Ltd, https://bespokeworks.ai)
- **Preprint PDF:** [BW_LIVER_HEPATOLOGY_PRISM_PREPRINT.pdf](BW_LIVER_HEPATOLOGY_PRISM_PREPRINT.pdf) (CC-BY-4.0, Paper #247)
- **Clinical Safety Disclaimer:** Research prototype only. NOT a cleared medical device or clinical decision support tool.

## Key Verified Results (Zero-Leakage, Zero TabPFN, $0.00 Cloud Spend)

![BW-LIVER-HEPATOLOGY-PRISM 4-Panel Dashboard](results/fig1_bw_liver_hepatology_prism_dashboard.png)

1. **Cohort 1 (Official UCI #878 Mayo Clinic PBC Survival, `N = 418`, USA; literal `NaNN` parsed cleanly; post-enrollment `N_Days` strictly stripped):**
   - **`#1/12` Proper Log-Loss (`0.5135`)**, beating all 11 rivals including Dickson `Clinical_MayoScore` (`0.5166`) and sweeping GBDTs/LogReg/ALBI/ablations (Wilcoxon `p <= 0.0118`), with `0.8240` TFS AUROC (`+6.58 pp` over `Clinical_ALBI`, DeLong `p = 1.00e-03`; honestly disclosing Cox-PH `MayoScore` Harrell C-index `0.8309` vs `0.8011` and `EqualAvg 0.8278` NS parity).
   - Track A2 quantifies **`+4.34 pp`** AUROC inflation when post-enrollment `N_Days` is leaked (`0.8132 -> 0.8566`).
2. **Cohort 2 (Official UCI #571 Hannover MHH HCV 4-Stage Fibrosis/Cirrhosis, `N = 615`, Germany):**
   - **`#1/9` 4-Stage Macro-F1 (`0.7245`, `+5.65 pp` over `Abl_NoHepaticRatios 0.6680`, Wilcoxon `p = 1.02e-04`)** & tied **`#1/9` Accuracy (`95.28%`)**, `0.9862` MAUC, `0.9982` Any-HCV / `0.9942` Cirrhosis AUROC; 4-class Mondrian `90%` -> `>=90.5%` every stage (`95.8%` at `95%`, `0.0%` empty).
3. **Cohort 3 (Official UCI #225 Indian Liver Patient Dataset `ILPD`, `N = 583`, India):**
   - **UNANIMOUS `#1/10` across ALL FOUR metrics:** `AUROC = 0.7668`, `AUPRC = 0.8994`, `Log-Loss = 0.4977`, `Brier = 0.1685`, crushing `Clinical_ALBI` (`+11.37 pp`, DeLong `p = 3.71e-06`) & `Abl_NoHepaticRatios` (`+2.48 pp`, `p = 0.0211`); Mondrian `95%` Auto-High PPV = `96.7%`.
4. **Cohort 4 (Three-Continent Zero-Shot Transfer Audit: Germany <-> India -> USA Mayo):**
   - **UNANIMOUS `#1/7` Eurasia -> USA Mayo Transfer** (`TFS AUROC 0.7553`, `Death AUROC 0.7612`, `C-Index 0.7181`); `DE -> IN` `0.6819` AUROC with `-42.3%` Saerens prior-shift Brier cut (`0.5908 -> 0.3408`).
   - **Mechanistic `IN -> DE` Negative-Transfer Discovery:** dual `ALP/ALT` sign-inversion + 3x assay-scale shift between cholestatic Indian hospital disease and chronic German HCV cirrhosis breaks continuous neural/linear models (`ResMLP 0.2794`, `PRISM 0.4887`) while monotonic `F3_XGBoost` retains `0.7227` Any-HCV / `0.8024` Cirrhosis AUROC (`-71.4%` Brier `0.3291 -> 0.0941`).

## Reproducibility

```bash
python run_liver_prism.py
python make_liver_dashboard.py
python build_paper_247.py
python -m pytest -v test_liver_op16.py
```

Raw UCI CSVs (`UCI #878`, `#571`, `#225`) are NOT redistributed; `run_liver_prism.py` downloads and verifies official verbatim UCI datasets against `data/manifest_liver_sha256.json`.
