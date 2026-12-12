# Report & Reproducibility Index (`INT3405E1_xdd`)

This directory contains the LaTeX report and curated machine-readable JSON summaries backing every table and figure in [neurips_2026_hvac_report.tex](neurips_2026_hvac_report.tex).

## Report Source
- `report/neurips_2026_hvac_report.tex` — Final NeurIPS 2026 course project report (compatible with `pdfLaTeX`, `XeLaTeX`, and `LuaLaTeX` on Overleaf).
- `docs/rl-progress.md` — Full chronological Vietnamese development and experiment log.

## Controllers & Submission Notebooks
| Family | Controllers | Code / Kit | Submission Notebook |
| --- | --- | --- | --- |
| 1. Starter-Kit | `pid`, `pid_water` | `smart_buildings/baselines/pid.py`, `pid_plus.py` | `notebooks/submit_pid_water_kaggle.ipynb` |
| 2. Model-Free RL | `PID + PPO (8192)` | `smart_buildings/team/rl/*`, `scripts/ppo/train_ppo.py` | `notebooks/train_ppo_kaggle.ipynb`, `notebooks/submit_ppo_kaggle.ipynb` |
| 3. Dual-Max PI | `A1`–`A10` | `smart_buildings/baselines/supervisory_pid.py`, `demand_recovery_policy.py`, `band_pid_policy.py`, `dual_max_policy.py`, `kits/a1-kit.zip` – `kits/a10-kit.zip` | `kaggle_submission.ipynb` |
| 4. Demand / Ensemble | `KAC`, `SADR v14`, `SADR+SH`, `CtrlX+SH`, `CtrlX+FlowMix` | `smart_buildings/team/rl/ctrlx_airflow.py`, `scripts/kit/build_ctrlx_notebook.py`, `scripts/tuning/tune_sadr_notebook.py` | `notebooks/submit_kac_kaggle.ipynb`, `notebooks/submit_sadr_v14_kaggle.ipynb`, `notebooks/submit_sadr_sh_kaggle.ipynb`, `notebooks/submit_ctrlx_sh_kaggle.ipynb`, `notebooks/submit_ctrlx_flowmix_kaggle.ipynb` |
| 5. Grey-Box / POMDP | `Safe-HBD v4` (`0.00942`), `SG-POMDP-MPC` (`0.00937`) | `smart_buildings/baselines/hbd_policy.py`, `sg_pomdp_policy.py`, `transfer_policy.py`, `kits/hbd-kit.zip`, `kits/sg_pomdp-kit.zip` | `kaggle_submission.ipynb` |

## Curated Result Files (`report/results/`)
- `kaggle_submission_history_20261202.json` — Early Kaggle submission ledger + 30-day `atlanta_2` gateway checks (`PID`, `pid_water`, `PPO`, `KAC`, `SADR`, `CtrlX`).
- `ppo_occupancy_ab_20261125.json` — Residual PPO occupancy scaling ablation (`1.0` vs `125.0`, Table 3a).
- `ppo_score_gap_20261129_*.json` — Residual PPO reward decomposition, recirculation deadzone, and simultaneous hot/cold zone audits (Table 2b, Figure 3).
- `sadr_optimization_20261130.json` — `SADR + SH` sustained-heat cooling verification.
- `ctrlx_stop_heating_20261201.json` — `CtrlX + SH` verification.
- `ctrlx_flowmix_20261206.json` — `CtrlX + FlowMix` return-air mixing verification.
- `hbd_dev10_week1.json`, `hbd_optuna_dev10.json`, `hbd_hot_verify.json`, `hbd_v4_verify_2016.json` — `Safe-HBD v4` ablations, dynamic grid pruning, Optuna hot-regime overfitting study, and 7-scenario verification (Tables 2c–d, 3d–e, 4).
- `sg_pomdp_10scen_2016.json` — Paired 10-scenario × 2,016-step validation (`Safe-HBD v4` vs `SG-POMDP-MPC`, including unseen `minneapolis_1` & `minneapolis_5`, Tables 2e, 5).
- `atlanta2_30d_milestones.json` — 30-day (8,640-step) `building_train_1/atlanta_2` milestones for `A9`, `2-Regime HBD Ref.`, `Safe-HBD v4`, and `SG-POMDP-MPC` (Table 1).
- `sg_pomdp_30d_and_kaggle_verified.json` — Complete Kaggle CLI verified progression (`0.06753` → `0.00942` → `0.00937`) and 30-day full-month paired verification (`b7/phoenix_3`, `UNSEEN/b1_minneapolis_1`, `b1/atlanta_2`, Tables 1, 2f, 5).
