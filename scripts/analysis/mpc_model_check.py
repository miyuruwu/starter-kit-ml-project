"""Direction B gate: can a simple learned thermal model beat persistence?

Step 1 (log):  roll the A9 controller on a scenario and log, per step and zone, the zone
               temperature, applied damper/reheat/supply-air-temperature commands, outside
               temperature, hour and head count.
Step 2 (fit):  fit a pooled ridge model of the one-step temperature change on those inputs
               (first 70% of the time for training), then forecast the held-out 30% for
               1-step and 12-step (1 h) horizons using the *logged future commands* (the best
               case for an MPC) and compare with persistence (forecast = current temperature).

    PYTHONPATH=. python scripts/analysis/mpc_model_check.py log  building_train_1/fairbanks_1 2016
    PYTHONPATH=. python scripts/analysis/mpc_model_check.py fit
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "mpc"
H = 12  # 12 steps = 1 h


def log_run(scenario: str, steps: int, variant: str = "a9") -> None:
    from smart_buildings import evaluate as ev
    from smart_buildings.baselines.dual_max_policy import A4_VARIANTS, A4Policy

    cfg = ROOT / "smart_buildings" / "training_scenarios" / scenario
    env = ev.load_hybrid_environment(cfg / "config.gin")
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, cfg)
    pol = A4Policy(meta, env.action_spec(), **A4_VARIANTS[variant])
    tracker.reset()
    obs = tracker.last_obs
    rows = []  # per step: temps(Z), damper(Z), reheat(Z), sat(Z), oat(Z), hour, occ
    for _ in range(steps):
        act = ev.validate_action(pol.get_action(obs), env.action_spec())
        cont = np.asarray(act["continuous_action"], dtype=float)
        T, D, R, S, O = [], [], [], [], []
        for a in pol.ahus:
            oat = pol._outside_temp(obs, a["oat_idx"])
            for o, d, r in a["zones"]:
                T.append(pol.map._denormalize_zone_temp(float(obs[o])))
                D.append(cont[d] if d is not None else 0.0)
                R.append(cont[r] if r is not None else 0.0)
                S.append(cont[a["temp_idx"]])
                O.append(oat if oat is not None else np.nan)
        hour = pol._hour(obs)
        occ = float(obs[pol.occ_idx]) if pol.occ_idx is not None else 0.0
        rows.append(np.concatenate([T, D, R, S, O, [hour if hour is not None else np.nan, occ]]))
        obs, _, term, trunc, _ = tracker.step(act)
        if term or trunc:
            break
    OUT.mkdir(parents=True, exist_ok=True)
    nz = sum(len(a["zones"]) for a in pol.ahus)
    np.savez(OUT / (scenario.replace("/", "_") + ".npz"), data=np.array(rows), nz=nz)
    print("logged", scenario, np.array(rows).shape, flush=True)


def features(T, D, R, S, O, hour, occ):
    """Inputs for dT = T[t+1] - T[t] per zone at time t (arrays are (time, zones))."""
    d_out = np.where(np.isnan(O), 0.0, O - T)
    h = 2 * np.pi * hour / 24.0
    zone_occ = np.broadcast_to(occ[:, None] / 125.0, T.shape)
    cols = [d_out, D, D * (S - 0.0), R * (D + 1.0), np.broadcast_to(np.sin(h)[:, None], T.shape),
            np.broadcast_to(np.cos(h)[:, None], T.shape), zone_occ, np.ones_like(T)]
    return np.stack(cols, axis=-1)


def fit() -> None:
    files = sorted(OUT.glob("*.npz"))
    train_X, train_y, tests = [], [], []
    for f in files:
        z = np.load(f)
        data, nz = z["data"], int(z["nz"])
        T, D, R, S, O = (data[:, i * nz:(i + 1) * nz] for i in range(5))
        hour, occ = data[:, 5 * nz], data[:, 5 * nz + 1]
        X = features(T, D, R, S, O, hour, occ)
        n = len(T)
        cut = int(0.7 * n)
        dT = T[1:] - T[:-1]
        train_X.append(X[:cut - 1].reshape(-1, X.shape[-1]))
        train_y.append(dT[:cut - 1].reshape(-1))
        tests.append((f.stem, T, X, cut))
    Xtr, ytr = np.concatenate(train_X), np.concatenate(train_y)
    ok = np.isfinite(Xtr).all(1) & np.isfinite(ytr)
    lam = 1e-3
    A = Xtr[ok].T @ Xtr[ok] + lam * np.eye(Xtr.shape[1])
    w = np.linalg.solve(A, Xtr[ok].T @ ytr[ok])
    res = {"weights": w.tolist(), "per_scenario": {}}
    for name, T, X, cut in tests:
        n = len(T)
        e1_m, e1_p, eh_m, eh_p = [], [], [], []
        for t in range(cut, n - H):
            pred = T[t].copy()
            for k in range(H):  # open-loop with the logged future commands
                x = X[t + k].copy()
                x[:, 0] = np.where(np.isnan(x[:, 0]), 0.0, x[:, 0] + (T[t + k] - pred))  # d_out uses predicted T
                pred = pred + x @ w
                if k == 0:
                    e1_m.append(np.abs(pred - T[t + 1]).mean())
                    e1_p.append(np.abs(T[t] - T[t + 1]).mean())
            eh_m.append(np.abs(pred - T[t + H]).mean())
            eh_p.append(np.abs(T[t] - T[t + H]).mean())
        res["per_scenario"][name] = {
            "mae_1step_model": float(np.mean(e1_m)), "mae_1step_persist": float(np.mean(e1_p)),
            "mae_1h_model": float(np.mean(eh_m)), "mae_1h_persist": float(np.mean(eh_p)),
        }
        print(name, {k: round(v, 4) for k, v in res["per_scenario"][name].items()}, flush=True)
    (OUT / "result.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "log":
        log_run(sys.argv[2], int(sys.argv[3]))
    else:
        fit()
