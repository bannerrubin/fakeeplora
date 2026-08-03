# Changelog

All notable changes to this repository are documented here. The format
adheres to [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [1.0.0] — 2026-08-03

### Added
- Complete FA-KeepLoRA reference implementation (7 core scripts in
  `trainer/`)
- Pre-trained FA-KeepLoRA v3 adapter + SVD init at `out/fa_keeplora_v3/`
- Pre-computed evaluation results for all 13 rows of paper Table 3
  under `out/eval_real_full/`
- Runbook with end-to-end reproduction commands (`RUNBOOK.md`)
- Smoke-test CI workflow (`.github/workflows/smoke.yml`)
- Issue templates (`.github/ISSUE_TEMPLATE/`)
- `LICENSE` (MIT)
- `requirements.txt`
- `.gitignore`

### Notes
- The bf16-merged model files (`out/fa_keeplora_v3/fa_v3_merged/`,
  ~15 GB) are NOT included in the repo. They can be regenerated
  with `trainer/merge_fa_keeplora.py` from the included adapter.
- v1 and v2 adapter weights are NOT included (each is a 2.2 GB fp32
  LoRA pair). The headline numbers are recoverable from
  `out/eval_real_full/fa_v1_repair.summary.json` /
  `fa_v2_repair.summary.json`.
- The full submission covers paper §4.2 (Table 3, 13 rows), §4.3
  (Table 4, 5-way ablation), and §4.5 (M2 stage-by-stage breakdown).
