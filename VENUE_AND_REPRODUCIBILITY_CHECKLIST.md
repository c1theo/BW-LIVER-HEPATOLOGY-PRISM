# Venue & Reproducibility Checklist: Paper #247 (BW-LIVER-HEPATOLOGY-PRISM)

- **Target Venues:** npj Digital Medicine, Journal of Hepatology, Hepatology Communications, ML4H / CHIL.
- **License:** CC-BY-4.0 (Preprint & Figure) | MIT (Code).
- **Clinical Safety Disclaimer:** Research prototype only; NOT a cleared medical device or clinical decision support tool.
- **Official Verbatim UCI SHA-256 Pins (`data/manifest_liver_sha256.json`):**
  - `uci_878_cirrhosis_survival.csv` (`32,961 B`): `539c167d30de2dc84d23376712b7f96b4ebb77d76f375574d02d2c51b76861cf`
  - `uci_571_hcv_fibrosis.csv` (`42,498 B`): `a6ebd135c7870d083520fcb99a76d8477ae42700b72db374e3efbfd103dfbdfd`
  - `uci_225_ilpd_liver.csv` (`23,817 B`): `dbb065e6bf2b226b6d9c04f066ddc0b45173861dfb3a4df83f3710d3927ef5de`
- **Deterministic Replay Bundle:** `results/liver_prism_replay.npz` (`407,548 B`, SHA-256 `a52b11d425492ba154c17d68ed3e2b520503d8c9bbfb4bb19550adcd0977e994`).
- **Verification Suite:** `python -m pytest -v test_liver_op16.py` (`6/6` PASS: SHA-256 CSV pins, live `+1e9` test-patient corruption drift `0.000000e+00`, `0.000e+00` independent zero-shared-code 4-cohort + Harrell C-index replay across `1,616` patients, Mondrian `90%/95%` conformal + `N_Days` leakage + Saerens prior-shift verification, 5-seed null `0.5201 +/- 0.0356`, generic hygiene & zero TabPFN AST audit).
- **Public Verification Repo:** `https://github.com/c1theo/BW-LIVER-HEPATOLOGY-PRISM`
- **Compute & Budget Disclosure:** Local RTX 4060 8GB + CPU (`OMP/OPENBLAS/MKL_NUM_THREADS=1`), `$0.00` cloud spend, `0` Colab VMs, `0` TabPFN weights.
