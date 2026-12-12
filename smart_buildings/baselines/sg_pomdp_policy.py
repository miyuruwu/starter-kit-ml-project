"""Spatial-Graph POMDP + Pontryagin MPC + Bellman Value Controller (SG-POMDP-MPC).

Integrates four structural research directions beyond 1-step HBD:
1. Spatial-Graph Thermal Observer + Full-Day Exact-DP Occupancy Belief Tracker:
   - Extracts floor area, exterior facade length L_ext, and inter-zone shared wall
     matrix W_int directly from `zone_map` (pure NumPy, zero external dependencies).
   - Online regularized RLS identifies building-specific exterior/interior wall U-values
     with bumpless transfer into zone load residuals, reducing thermal innovation noise.
   - Tracks BOTH morning arrivals (06:00-12:55) and afternoon departures (13:00-18:55)
     via exact log-domain Forward-Backward Dynamic Programming constrained to sum(dn) == dN.
   - Supports calibrated occupancy likelihood scoring (trained on ground-truth simulator
     occupancy labels), morning Bayesian standby for confirmed-empty zones, immediate
     afternoon release of never-occupied / single-occupant zones, and POMDP expected
     comfort weighting.
2. Per-Zone Pontryagin Bang-Off-Bang Preconditioning & End-of-Day Coasting:
   - Computes per-zone physical recovery time tau_z so core/fast zones and idle AHUs
     remain OFF instead of starting 3-hour building-wide linear ramps.
   - Pre-charges hot-water tank right before earliest heating sprint while AHUs are OFF.
   - Exact step-18:55 free shutoff (scored at 19:00 when comfort_mode=False & occ=0)
     plus smooth end-of-day margin coasting.
3. Physics-Guided Bellman Continuation Value Gradient (ADP):
   - Injects a lightweight pure-NumPy continuation value gradient lambda_z(s) into the
     dispatcher objective: min [ stage_cost(a) + sum_z lambda_z * (T_after - T_float) ].
4. Exact Continuous & Flow-Weighted Multi-AHU/HWS Solver:
   - 2-pass airflow-weighted return air mixing (using candidate dampers, not last_flow).
   - Continuous local refinement of (P, SAT, r) around winning coarse grid points
     (exact binding static pressure + fine economizer recirculation).
   - Exact time-of-use electric/gas marginal reward ratio, n_ahu-scaled comfort weight,
     exact pump efficiency (0.98), and 2-pass joint multi-AHU HWS differential pressure.
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping

import numpy as np


def _natural_key(text: str) -> list[int | str]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(text))]


def _logsumexp_pair(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    m = np.maximum(a, b)
    finite = np.isfinite(m)
    m_safe = np.where(finite, m, 0.0)
    a_safe = np.where(finite, a, -np.inf)
    b_safe = np.where(finite, b, -np.inf)
    s = np.exp(a_safe - m_safe) + np.exp(b_safe - m_safe)
    return np.where(finite, m_safe + np.log(np.maximum(s, 1e-300)), -np.inf)


def _extract_zone_graph(
    zone_map: Any,
    zones: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (area_m2, ext_perim_m, W_int_m) from 2D zone_map in pure NumPy."""
    nz = len(zones)
    fallback_area = np.full(nz, 120.0, dtype=float)
    fallback_ext = np.zeros(nz, dtype=float)
    fallback_w = np.zeros((nz, nz), dtype=float)
    if zone_map is None:
        return fallback_area, fallback_ext, fallback_w
    try:
        grid = np.asarray(zone_map)
        if grid.ndim != 2 or grid.size > 6_000_000:
            return fallback_area, fallback_ext, fallback_w
        interior = grid == 0
        h, w = grid.shape
        label = np.zeros((h, w), dtype=np.int32)
        sizes: list[int] = []
        for start in np.flatnonzero(interior.ravel()):
            r0, c0 = divmod(int(start), w)
            if label[r0, c0]:
                continue
            tag = len(sizes) + 1
            label[r0, c0] = tag
            stack = [(r0, c0)]
            count = 0
            while stack:
                r, c = stack.pop()
                count += 1
                for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if 0 <= rr < h and 0 <= cc < w and interior[rr, cc] and not label[rr, cc]:
                        label[rr, cc] = tag
                        stack.append((rr, cc))
            sizes.append(count)
        if len(sizes) != nz:
            return fallback_area, fallback_ext, fallback_w

        # Map connected-component tag (1..nz) -> zone index (0..nz-1)
        tag_to_z = np.full(nz + 1, -1, dtype=np.int32)
        areas = fallback_area.copy()
        for i, zone in enumerate(zones):
            found = re.search(r"(\d+)$", zone)
            number = int(found.group(1)) - 1 if found else i
            if 0 <= number < nz:
                areas[i] = max(4.0, 0.04 * sizes[number])
                tag_to_z[number + 1] = i
        if np.any(tag_to_z[1:] < 0):
            return areas, fallback_ext, fallback_w

        # Pure-NumPy 4-iteration Manhattan dilation of exterior space (grid == 2)
        near_ext = (grid == 2).copy()
        for _ in range(4):
            d = near_ext.copy()
            d[1:, :] |= near_ext[:-1, :]
            d[:-1, :] |= near_ext[1:, :]
            d[:, 1:] |= near_ext[:, :-1]
            d[:, :-1] |= near_ext[:, 1:]
            near_ext = d

        # Exterior-facing room boundary pixels (0.2 m per CV side)
        # Room boundary pixel: label > 0 and at least one 4-neighbor has different label
        is_room = label > 0
        bndry = is_room.copy()
        inner = np.zeros_like(is_room)
        inner[1:-1, 1:-1] = (
            (label[1:-1, 1:-1] == label[:-2, 1:-1])
            & (label[1:-1, 1:-1] == label[2:, 1:-1])
            & (label[1:-1, 1:-1] == label[1:-1, :-2])
            & (label[1:-1, 1:-1] == label[1:-1, 2:])
        )
        bndry &= ~inner
        ext_bndry_tags = label[bndry & near_ext]
        ext_counts = np.bincount(ext_bndry_tags, minlength=nz + 1)
        ext_perim = np.zeros(nz, dtype=float)
        for tag in range(1, nz + 1):
            ext_perim[tag_to_z[tag]] = 0.2 * float(ext_counts[tag])

        # Shared interior partition walls across 1-2 wall pixels (without double-counting d=2 & d=3)
        w_int = np.zeros((nz, nz), dtype=float)
        wall = grid == 1
        # Horizontal: d=2 (1-px wall) first, then d=3 (2-px wall) only where middle is 2 walls
        a2, b2 = label[:, :-2], label[:, 2:]
        m2 = (a2 > 0) & (b2 > 0) & (a2 != b2) & wall[:, 1:-1]
        if np.any(m2):
            ua, vb = tag_to_z[a2[m2]], tag_to_z[b2[m2]]
            np.add.at(w_int, (ua, vb), 0.2)
            np.add.at(w_int, (vb, ua), 0.2)
        a3, b3 = label[:, :-3], label[:, 3:]
        m3 = (a3 > 0) & (b3 > 0) & (a3 != b3) & wall[:, 1:-2] & wall[:, 2:-1]
        if np.any(m3):
            ua, vb = tag_to_z[a3[m3]], tag_to_z[b3[m3]]
            np.add.at(w_int, (ua, vb), 0.2)
            np.add.at(w_int, (vb, ua), 0.2)
        # Vertical
        a2, b2 = label[:-2, :], label[2:, :]
        m2 = (a2 > 0) & (b2 > 0) & (a2 != b2) & wall[1:-1, :]
        if np.any(m2):
            ua, vb = tag_to_z[a2[m2]], tag_to_z[b2[m2]]
            np.add.at(w_int, (ua, vb), 0.2)
            np.add.at(w_int, (vb, ua), 0.2)
        a3, b3 = label[:-3, :], label[3:, :]
        m3 = (a3 > 0) & (b3 > 0) & (a3 != b3) & wall[1:-2, :] & wall[2:-1, :]
        if np.any(m3):
            ua, vb = tag_to_z[a3[m3]], tag_to_z[b3[m3]]
            np.add.at(w_int, (ua, vb), 0.2)
            np.add.at(w_int, (vb, ua), 0.2)
        np.fill_diagonal(w_int, 0.0)
        return areas, ext_perim, w_int
    except Exception:
        return fallback_area, fallback_ext, fallback_w


# Exact hourly electricity-to-gas marginal reward ratio (weekday/weekend),
# derived from ElectricityEnergyCost + NaturalGasEnergyCost with w_e=0.2, w_c=0.2.
_WEEKDAY_ELEC_GAS_RATIO = np.array([
    1.93, 1.93, 1.93, 1.93, 1.93, 1.93,  # 00-05 (16c/kWh)
    2.00, 2.01, 2.02, 2.03, 2.03, 2.03,  # 06-11 (18c/kWh)
    2.11, 2.12, 2.12, 2.12, 2.11, 2.10, 2.09,  # 12-18 (20c/kWh)
    1.95, 1.94, 1.94, 1.94, 1.93,        # 19-23 (16c/kWh)
], dtype=float)

# Base calibrated defaults (derived from HBD v4 mild/cold/hot regimes)
_BASE_PARAMS: dict[str, float] = {
    "BASE_MARGIN": 0.0,
    "COMFORT_W_PER_K": 34146.45207138393,
    "DISTURBANCE_RATE": 0.8470960704817884,
    "ELECTRIC_WEIGHT": 2.2324403158352517,
    "EMPTY_CONFIRM_HOURS": 0.25,
    "GAIN_RATE": 0.043431718316063114,
    "GAIN_STEP_W_PER_M2": 6.289992966766509,
    "HOT_WATER_ACTIVE": 319.85197276668424,
    "HOT_WATER_BOOST": 350.0,
    "HOT_WATER_IDLE": 313.5136189691242,
    "LEAD_BASE_HOURS": 0.13784002531625686,
    "LEAD_HOURS_PER_K": 0.0,
    "LEAD_MAX_HOURS": 4.127870798703885,
    "LEAD_MIN_HOURS": 0.7457654240881219,
    "MARGIN_SIGMA": 1.3727398620470603,
    "MASS_RATE": 0.025952373733113678,
    "MASS_W_PER_M2K": 12.469445627915878,
    "MAX_MARGIN": 0.36608535682345944,
    "OCC_RELEASE_COLD": 7.1495120412468705,
    "OCC_RELEASE_WARM": 10.46399271245116,
    "SETBACK_COLD": 13.196069061652349,
    "SETBACK_WARM": 12.41439924287902,
    "ZONE_J_PER_M2K": 3892.270160151098,
}

_COLD_PARAMS: dict[str, float] = {
    **_BASE_PARAMS,
    "LEAD_BASE_HOURS": 0.20,
    "LEAD_HOURS_PER_K": 0.11,
    "LEAD_MAX_HOURS": 3.0,
    "LEAD_MIN_HOURS": 0.50,
}

_HOT_PARAMS: dict[str, float] = {
    **_BASE_PARAMS,
    "MARGIN_SIGMA": 1.8506,
    "OCC_RELEASE_WARM": 12.6609,
    "SETBACK_WARM": 14.6534,
}


class SGPOMDPPolicy:
    """Spatial-Graph POMDP + Pontryagin MPC + Bellman Value + Exact Continuous Solver."""

    name = "sg_pomdp"

    AIR_WK = 1.2 * 1006.0
    COIL_WK = 4180.0 * 1000.0 * 0.108 / 3600.0
    WATER_FLOW_1BAR = 0.108 / 3600.0
    DISCHARGE_LIMIT = 308.15
    DESIGN_PRESSURE = 2000.0
    PRESSURE_FLOOR = 200.0
    DAMPER_FLOOR = 0.10
    RECIRCULATION_CAP = 0.70
    FAN_EFFICIENCY = 0.90
    PUMP_EFFICIENCY = 0.98
    COOLING_COP = 3.5
    STEP_SECONDS = 300.0
    PERSON_W = 70.0

    PRESSURES = np.array([200.0, 260.0, 340.0, 450.0, 600.0, 800.0, 1100.0, 1500.0, 2000.0])
    SETPOINTS = np.array([285.0, 286.5, 288.0, 290.0, 292.0, 294.0, 296.0, 298.0, 301.0, 305.0])
    RECIRCULATIONS = np.array([0.70, 0.50, 0.25, 0.0])

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        *,
        # --- Ablation switches for the 4 research directions ---
        spatial_graph: bool = True,          # Dir 1A: zone_map L_ext + W_int + online RLS
        bayesian_occ: bool = True,           # Dir 1B: Full-day exact-DP arrival+departure belief
        morning_standby: bool = False,       # Dir 1C: Morning Bayesian standby (disabled: arrival-hazard fp)
        pontryagin_precond: bool = True,     # Dir 2A: Per-zone Bang-Off-Bang sprint preconditioning
        eod_coasting: bool = True,           # Dir 2B: Exact 18:55 free shutoff + EOD margin coasting
        bellman_value: bool = True,          # Dir 3:  Continuation value gradient lambda_z(s)
        exact_solver: bool = True,           # Dir 4:  2-pass flow-mix + continuous (P,SAT,r) + joint HWS
        # --- Calibrated hyperparameters (LOSO-validated across 4 climates) ---
        release_prob_thresh: float = 0.995,
        release_prob_max: float = 0.999,
        morning_empty_thresh: float = 0.985,
        morning_standby_cold_max: float = 1.2,
        morning_standby_warm_max: float = 0.8,
        morning_min_occ_for_standby: float = 18.0,
        morning_standby_risk_scale: float = 35.0,
        pomdp_weight_scaling: bool = False,
        occ_sigma_floor: float = 0.13,
        occ_nu: float = 12.0,
        occ_score_temp: float = 1.0,
        occ_hetero_coil: float = 0.30,
        occ_hetero_ext: float = 0.15,
        occ_noisy_gate: float = 0.28,
        occ_noisy_mult: float = 1.35,
        precond_buffer_steps: float = 3.0,
        precond_safety_mult: float = 1.25,
        precond_min_steps: float = 4.0,
        tank_precharge_steps: float = 0.0,
        eod_taper_minutes: float = 25.0,
        bellman_weights: tuple[float, ...] | None = None,
        bellman_precool_k: float = 1.0,
        skip_weekend: bool = True,
        cold_threshold_c: float = -16.0,
        hot_threshold_c: float = 22.0,
        hysteresis_k: float = 4.0,
        tau_hours: float = 24.0,
    ) -> None:
        self.meta = dict(building_meta_data)
        self.action_spec = action_spec

        # Feature switches
        self.spatial_graph = bool(spatial_graph)
        self.bayesian_occ = bool(bayesian_occ)
        self.morning_standby = bool(morning_standby)
        self.pontryagin_precond = bool(pontryagin_precond)
        self.eod_coasting = bool(eod_coasting)
        self.bellman_value = bool(bellman_value)
        self.exact_solver = bool(exact_solver)

        # Calibrated knobs
        self.release_prob_thresh = float(release_prob_thresh)
        self.release_prob_max = float(release_prob_max)
        self.morning_empty_thresh = float(morning_empty_thresh)
        self.morning_standby_cold_max = float(morning_standby_cold_max)
        self.morning_standby_warm_max = float(morning_standby_warm_max)
        self.morning_min_occ_for_standby = float(morning_min_occ_for_standby)
        self.morning_standby_risk_scale = float(morning_standby_risk_scale)
        self.pomdp_weight_scaling = bool(pomdp_weight_scaling)
        self.occ_sigma_floor = float(occ_sigma_floor)
        self.occ_nu = float(occ_nu)
        self.occ_score_temp = float(occ_score_temp)
        self.occ_hetero_coil = float(occ_hetero_coil)
        self.occ_hetero_ext = float(occ_hetero_ext)
        self.occ_noisy_gate = float(occ_noisy_gate)
        self.occ_noisy_mult = float(occ_noisy_mult)
        self.precond_buffer_steps = float(precond_buffer_steps)
        self.precond_safety_mult = float(precond_safety_mult)
        self.precond_min_steps = float(precond_min_steps)
        self.tank_precharge_steps = float(tank_precharge_steps)
        self.eod_taper_minutes = float(eod_taper_minutes)
        self.skip_weekend = bool(skip_weekend)
        self.cold_threshold_k = 273.15 + float(cold_threshold_c)
        self.hot_threshold_k = 273.15 + float(hot_threshold_c)
        self.hysteresis_k = float(hysteresis_k)
        self.alpha_ema = 1.0 / max(1.0, float(tau_hours) * 12.0)

        # Continuation value gradient weights: [w_eod_heat, w_eod_cool, w_diurnal_precool, w_mass_cold]
        self.bellman_w = (
            np.asarray(bellman_weights, dtype=float)
            if bellman_weights is not None
            else np.array([0.0, 0.0, 0.0, 0.0], dtype=float)
        )
        self.bellman_precool_k = float(bellman_precool_k)

        self.regime_sets = {
            "cold": dict(_COLD_PARAMS),
            "mild": dict(_BASE_PARAMS),
            "hot": dict(_HOT_PARAMS),
        }

        meta = self.meta
        self.n_continuous = int(meta["n_continuous_action"])
        self.n_discrete = int(meta["n_discrete_action"])
        names = [str(name) for name in meta["observation_field_names"]]
        self.n_obs = len(names)
        self.col = {name: i for i, name in enumerate(names)}
        self.obs_norm = meta.get("observation_normalization_metadata", {}) or {}
        self.act_norm = meta.get("action_normalization_metadata", {}) or {}

        zone_actions = meta["zone_action_indices"]
        self.zones = sorted(zone_actions, key=_natural_key)
        self.nz = len(self.zones)
        index_of = {zone: i for i, zone in enumerate(self.zones)}
        self.damper_slot = np.array(
            [zone_actions[z]["supply_air_damper_percentage_command"] for z in self.zones], dtype=int
        )
        self.valve_slot = np.array(
            [zone_actions[z]["reheat_valve_percentage_command"] for z in self.zones], dtype=int
        )
        self.temp_col = np.array(
            [self.col[f"{z}_zone_air_temperature_sensor"] for z in self.zones], dtype=int
        )
        self.flow_col = np.array(
            [self.col.get(f"{z}_supply_air_flowrate_setpoint", -1) for z in self.zones], dtype=int
        )

        assignments = meta.get("ahu_zone_assignments") or meta.get("aha_zone_assignments") or {}
        self.ahus = sorted(assignments, key=_natural_key)
        self.na = len(self.ahus)
        self.members: list[np.ndarray] = []
        self.zone_ahu = np.zeros(self.nz, dtype=int)
        self.outside_col: list[int | None] = []
        for a, ahu in enumerate(self.ahus):
            group = np.array(
                [
                    index_of[str(room).replace("room_", "VAV_")]
                    for room in assignments[ahu]
                    if str(room).replace("room_", "VAV_") in index_of
                ],
                dtype=int,
            )
            self.members.append(group)
            self.zone_ahu[group] = a
            self.outside_col.append(
                self._find_col(f"ahs_{ahu}_outside_air_temperature_sensor", "outside_air_temperature_sensor")
            )

        self.sat_slot = list(meta["temp_indices"])
        self.pressure_slot = list(meta["pressure_indices"])
        self.recirc_slot = list(meta["recirculation_indices"])
        self.water_slot = list(meta["water_indices"])
        self.water_col = self._find_col("hws_supply_water_temperature_sensor", "supply_water_temperature_sensor")
        self.now_col = self.col.get("comfort_mode_now")
        self.count_col = self.col.get("num_occupants")
        self.comfort = tuple(float(v) for v in meta["comfort_temp_window"])
        self.day_start = float(meta.get("morning_start_hour", 6))
        self.day_end = float(meta.get("evening_start_hour", 19))

        # Direction 1A: Extract spatial geometry (area, exterior perimeter, shared wall matrix)
        self.area, self.ext_perim, self.w_int = _extract_zone_graph(meta.get("zone_map"), self.zones)
        self.deg_int = self.w_int.sum(axis=1)
        self.has_graph = bool(self.spatial_graph and (np.any(self.ext_perim > 0) or np.any(self.deg_int > 0)))

        # Coarse AHU operating grid
        p, s, r = np.meshgrid(self.PRESSURES, self.SETPOINTS, self.RECIRCULATIONS, indexing="ij")
        self.grid_p = p.ravel()
        self.grid_s = s.ravel()
        self.grid_r = r.ravel()

        self.reset()

    def _find_col(self, exact: str, suffix: str) -> int | None:
        if exact in self.col:
            return self.col[exact]
        for name, i in self.col.items():
            if name.endswith(suffix):
                return i
        return None

    def _set_constants(self, values: Mapping[str, float]) -> None:
        for k, v in values.items():
            setattr(self, k, float(v))

    def reset(self) -> None:
        self.regime = "mild"
        self._set_constants(self.regime_sets["mild"])
        self.outside_ema: float | None = None
        self.oat_hist: list[float] = []
        self.regime_steps = {"cold": 0, "mild": 0, "hot": 0}
        self.switches = 0

        n = self.nz
        self.k = 0
        self.gain0 = self.STEP_SECONDS / (self.ZONE_J_PER_M2K * self.area)
        self.gain = self.gain0.copy()
        self.load = np.zeros(n, dtype=float)
        self.coupling = self.MASS_W_PER_M2K * self.area
        self.mass: np.ndarray | None = None
        self.mode_step = self.GAIN_STEP_W_PER_M2 * self.area
        self.noise = np.full(n, 0.03, dtype=float)
        self.seen: np.ndarray | None = None
        # applied tuples: (cond, supply, coil, now_flag, mass_now, oat_per_zone)
        self.applied: list[tuple[np.ndarray, np.ndarray, np.ndarray, bool, np.ndarray, np.ndarray]] = []
        self.last_flow = np.full(n, 0.1, dtype=float)
        self.heat_clock = 10**6
        self.boost_until = -1
        self.lead_scale = 1.0
        self.lead_scale_z = np.ones(n, dtype=float)
        self.precond_started = np.zeros(n, dtype=bool)
        self.morning_checked = True
        self.innovation: np.ndarray | None = None
        self.sensitivity: np.ndarray | None = None
        self.prev_seen: np.ndarray | None = None
        self.prev_oat_z: np.ndarray | None = None

        # Direction 1A: Zero-initialized differential spatial-graph feedforward RLS
        # Learns ONLY the incremental dT_out and dT_neighbor heat transfer missed by diagonal load
        self.u_ext = 0.0
        self.u_int = 0.0
        self._rls_P = np.diag([1.0, 2.0]).astype(float)

        # Direction 1B: Full-Day Exact-DP Occupancy Belief state
        self._occ_normalized: str | None = None
        self.count_1: float | None = None
        self.count_2: float | None = None
        self.peak = 0.0
        self.cap_known: int | None = None
        self.day_peak = 0.0
        self.cur_cap = 2
        self.bel = np.zeros((n, self.cur_cap + 1), dtype=float)
        self.bel[:, 0] = 1.0
        self.leaving = False
        self.day_off = False
        self.sense_dead = False
        self.morning_clean = True
        self.mode_change_cooldown = 0
        self.dep_seen_z = np.zeros(n, dtype=int)
        self.samples: list[float] = []
        # Fallback HBD-style counters when bayesian_occ=False
        self.departures = np.zeros(n, dtype=int)
        self.released = np.zeros(n, dtype=bool)

        self.last_action: dict[str, np.ndarray] | None = None
        self._stats: dict[str, float | int] = {
            "arrivals_seen": 0,
            "departures_seen": 0,
            "departures_credited": 0,
            "released_zone_steps": 0,
            "morning_standby_zone_steps": 0,
            "eod_free_shutoffs": 0,
            "ahu_on_steps": 0,
            "ahu_off_steps": 0,
            "shortfall_k": 0.0,
            "grid_evals": 0,
            "grid_calls": 0,
            "guarded_steps": 0,
        }

    # -------------------------------------------------------- regime switching
    def _switch_regime(self, target: str) -> None:
        old_zone_j = self.ZONE_J_PER_M2K
        self._set_constants(self.regime_sets[target])
        self.regime = target
        self.switches += 1
        ratio = old_zone_j / self.ZONE_J_PER_M2K
        self.gain0 = self.STEP_SECONDS / (self.ZONE_J_PER_M2K * self.area)
        self.gain = np.clip(self.gain * ratio, 0.35 * self.gain0, 3.0 * self.gain0)
        self.coupling = self.MASS_W_PER_M2K * self.area

    def _update_regime(self, outside_temps: np.ndarray) -> None:
        valid = outside_temps[np.isfinite(outside_temps)]
        if valid.size == 0:
            self.regime_steps[self.regime] += 1
            return
        now_oat = float(np.mean(valid))
        self.oat_hist.append(now_oat)
        if len(self.oat_hist) > 288:
            del self.oat_hist[0]
        first = self.outside_ema is None
        self.outside_ema = now_oat if first else self.outside_ema + self.alpha_ema * (now_oat - self.outside_ema)
        ema = self.outside_ema
        half = 0.5 * self.hysteresis_k

        target = self.regime
        if first:
            if ema < self.cold_threshold_k:
                target = "cold"
            elif ema > self.hot_threshold_k:
                target = "hot"
            else:
                target = "mild"
        elif self.regime == "mild":
            if ema < self.cold_threshold_k - half:
                target = "cold"
            elif ema > self.hot_threshold_k + half:
                target = "hot"
        elif self.regime == "cold":
            if ema > self.hot_threshold_k + half:
                target = "hot"
            elif ema > self.cold_threshold_k + half:
                target = "mild"
        elif self.regime == "hot":
            if ema < self.cold_threshold_k - half:
                target = "cold"
            elif ema < self.hot_threshold_k - half:
                target = "mild"

        if target != self.regime:
            self._switch_regime(target)
        self.regime_steps[self.regime] += 1

    # --------------------------------------------------------------- decoding
    def _kelvin(self, value: float, key: str, default: float) -> float:
        val = float(value)
        if 150.0 < val < 450.0:
            return val
        info = self.obs_norm.get(key, {})
        mean = float(info.get("sample_mean", default))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 1.0)))))
        val = val * std + mean
        return val if np.isfinite(val) and 150.0 < val < 450.0 else default

    def _zone_temperatures(self, obs: np.ndarray) -> np.ndarray:
        info = self.obs_norm.get("zone_air_temperature_sensor", {})
        mean = float(info.get("sample_mean", 295.0))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 25.0)))))
        raw = obs[self.temp_col]
        value = np.where((raw > 150.0) & (raw < 450.0), raw, raw * std + mean)
        backup = self.seen if self.seen is not None else np.full(self.nz, 295.0)
        return np.where(np.isfinite(value) & (value > 150.0) & (value < 450.0), value, backup)

    def _occupant_count(self, obs: np.ndarray) -> float | None:
        if self.count_col is None:
            return None
        raw = float(obs[self.count_col])
        if not np.isfinite(raw):
            return None
        if self._occ_normalized is None:
            if raw < -0.01:
                self._occ_normalized = "zscore"
            elif abs(raw - round(raw)) > 1e-4:
                if 0.0 < raw < 5.0 and abs(raw * 125.0 - round(raw * 125.0)) < 1e-2:
                    self._occ_normalized = "scale125"
                else:
                    self._occ_normalized = "zscore"
        if self._occ_normalized == "scale125":
            val = raw * 125.0
        elif self._occ_normalized == "zscore":
            info = self.obs_norm.get("num_occupants", {})
            mean = float(info.get("sample_mean", 125.0))
            std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 126.0**2)))))
            val = raw * std + mean
        else:
            val = raw
        if not np.isfinite(val) or val < -0.5:
            return None
        return max(0.0, float(round(val))) if abs(val - round(val)) <= 0.15 else max(0.0, val)

    def _clock(self, obs: np.ndarray) -> tuple[float, int | None]:
        hour = (self.day_start + self.k / 12.0) % 24.0
        day: int | None = None
        if "hod_sin_000" in self.col and "hod_cos_000" in self.col:
            hour = (math.atan2(obs[self.col["hod_sin_000"]], obs[self.col["hod_cos_000"]]) % (2 * math.pi)) * 12.0 / math.pi
        if "dow_sin_000" in self.col and "dow_cos_000" in self.col:
            day = int(
                round((math.atan2(obs[self.col["dow_sin_000"]], obs[self.col["dow_cos_000"]]) % (2 * math.pi)) * 7.0 / (2 * math.pi))
            ) % 7
        return hour, day

    def _hours_to_start(self, hour: float, day: int | None) -> float:
        if day is None or not self.skip_weekend:
            return (self.day_start - hour) % 24.0
        if day <= 4 and hour < self.day_start:
            return self.day_start - hour
        tomorrow = (day + 1) % 7
        if tomorrow <= 4:
            return 24.0 - hour + self.day_start
        return 99.0

    def _encode(self, key: str, value: float | np.ndarray, low: float, high: float) -> float | np.ndarray:
        info = self.act_norm.get(key, {})
        lo = float(info.get("min_native_value", low))
        hi = float(info.get("max_native_value", high))
        nlo = float(info.get("min_normalized_value", -1.0))
        nhi = float(info.get("max_normalized_value", 1.0))
        clipped = np.clip(value, lo, hi)
        return nlo + (clipped - lo) * (nhi - nlo) / max(hi - lo, 1e-9)

    # ---------------------------------------------- Direction 1A: Graph Observer
    def _step_model(self, temperature: np.ndarray, record: tuple, load: np.ndarray) -> np.ndarray:
        conductance, supply, coil, _mode, mass_t, _oat_z = record
        return (temperature + self.gain * (coil + conductance * supply + self.coupling * mass_t + load)) / (
            1.0 + self.gain * (conductance + self.coupling)
        )

    def _mode_load(self, mode: bool) -> np.ndarray:
        return self.load + (self.mode_step if mode else 0.0)

    def _observe(self, reading: np.ndarray, occ_jump_now: bool) -> None:
        self.innovation = None
        self.sensitivity = None
        if self.mass is None:
            self.mass = reading.copy()
        else:
            self.mass = self.mass + self.MASS_RATE * (reading - self.mass)

        if self.seen is not None and len(self.applied) >= 2:
            record = self.applied[-2]
            # Differential spatial-graph feedforward: predict incremental heat shift from dT_out and dT_nbr
            dq_graph = np.zeros(self.nz, dtype=float)
            x_ext_d = np.zeros(self.nz, dtype=float)
            x_int_d = np.zeros(self.nz, dtype=float)
            if self.has_graph and self.prev_seen is not None and self.prev_oat_z is not None:
                d_oat = record[5] - self.prev_oat_z
                d_t = self.seen - self.prev_seen
                x_ext_d = self.ext_perim * d_oat
                x_int_d = (self.w_int @ d_t) - self.deg_int * d_t
                dq_graph = self.u_ext * x_ext_d + self.u_int * x_int_d

            total = self._mode_load(record[3]) + dq_graph
            predicted = self._step_model(self.seen, record, total)
            error = np.clip(reading - predicted, -3.0, 3.0)
            stiffness = (1.0 + self.gain * (record[0] + self.coupling)) / self.gain
            self.innovation = error
            self.sensitivity = 1.0 / stiffness
            self.noise = 0.95 * self.noise + 0.05 * np.minimum(np.abs(error), 1.0)

            changed = len(self.applied) >= 3 and self.applied[-3][3] != record[3]
            if changed:
                self.mode_change_cooldown = 3
                sign = 1.0 if record[3] else -1.0
                self.mode_step = np.clip(self.mode_step + 0.5 * sign * error * stiffness, 0.0, 40.0 * self.area)
            else:
                if self.mode_change_cooldown > 0:
                    self.mode_change_cooldown -= 1
                if self.has_graph and not occ_jump_now and self.prev_seen is not None and self.k >= 6:
                    # Online regularized RLS for differential [u_ext, u_int]
                    y_w = error * stiffness
                    X = np.stack([x_ext_d, x_int_d], axis=1)
                    if float(np.sum(X * X)) > 1e-2:
                        scale = np.array([100.0, 100.0])
                        Xn = X / scale[None, :]
                        yn = y_w / 100.0
                        lam = 0.995
                        P = self._rls_P / lam
                        r_var = 1.0 * max(1, self.nz)
                        H = np.linalg.inv(P) + (Xn.T @ Xn) / r_var + np.diag([1e-2, 1e-2])
                        P_new = np.linalg.inv(H)
                        delta = P_new @ (Xn.T @ yn) / r_var
                        self._rls_P = P_new
                        self.u_ext = float(np.clip(self.u_ext + np.clip(delta[0], -0.1, 0.1), 0.0, 6.0))
                        self.u_int = float(np.clip(self.u_int + np.clip(delta[1], -0.15, 0.15), 0.0, 10.0))

                self.load = self.load + dq_graph + self.DISTURBANCE_RATE * error * stiffness

            drive = record[2] + record[0] * (record[1] - predicted) + self.coupling * (record[4] - predicted) + total
            self.gain = np.clip(
                self.gain
                + self.GAIN_RATE * error * (1.0 + self.gain * (record[0] + self.coupling)) * drive
                / (drive * drive + 400.0**2),
                0.35 * self.gain0,
                3.0 * self.gain0,
            )
            self.prev_oat_z = record[5].copy()
        if self.seen is not None:
            self.prev_seen = self.seen.copy()
        self.seen = reading.copy()

    # ------------------------------ Direction 1B: Full-Day Exact-DP Occupancy
    def _capacity(self) -> int:
        if self.cap_known is not None:
            return max(self.cap_known, int(math.ceil(self.peak / max(1, self.nz) - 1e-9)))
        return max(1, int(math.ceil(self.peak / max(1, self.nz) - 1e-9)))

    def _ensure_bel_cap(self, needed_cap: int) -> None:
        if needed_cap > self.cur_cap:
            pad = np.zeros((self.nz, needed_cap - self.cur_cap), dtype=float)
            self.bel = np.concatenate([self.bel, pad], axis=1)
            self.cur_cap = needed_cap

    def _dp_constrained_update(
        self,
        log_w: np.ndarray,  # shape (nz, max_j + 1)
        total_m: int,
    ) -> np.ndarray:
        """Exact O(nz * m * max_j) log-domain Forward-Backward DP for P(dn_z = j | sum dn = m)."""
        nz, width = log_w.shape
        max_j = width - 1
        # Forward table F[z, s] = log sum_{j_0+..+j_{z-1}=s} prod w
        F = np.full((nz + 1, total_m + 1), -np.inf, dtype=float)
        F[0, 0] = 0.0
        for z in range(nz):
            prev = F[z]
            cur = np.full(total_m + 1, -np.inf, dtype=float)
            for j in range(min(max_j, total_m) + 1):
                lw = log_w[z, j]
                if not np.isfinite(lw):
                    continue
                cur[j:] = _logsumexp_pair(cur[j:], prev[: total_m + 1 - j] + lw)
            F[z + 1] = cur

        log_Z = F[nz, total_m]
        if not np.isfinite(log_Z):
            return np.zeros_like(log_w)

        # Backward table B[z, s] = log sum_{j_z+..+j_{nz-1}=s} prod w
        B = np.full((nz + 1, total_m + 1), -np.inf, dtype=float)
        B[nz, 0] = 0.0
        for z in range(nz - 1, -1, -1):
            nxt = B[z + 1]
            cur = np.full(total_m + 1, -np.inf, dtype=float)
            for j in range(min(max_j, total_m) + 1):
                lw = log_w[z, j]
                if not np.isfinite(lw):
                    continue
                cur[j:] = _logsumexp_pair(cur[j:], nxt[: total_m + 1 - j] + lw)
            B[z] = cur

        # Marginal P(dn_z = j | sum = m)
        post = np.zeros((nz, width), dtype=float)
        for z in range(nz):
            fz = F[z]
            bz = B[z + 1]
            for j in range(min(max_j, total_m) + 1):
                lw = log_w[z, j]
                if not np.isfinite(lw):
                    continue
                rem = total_m - j
                # log sum_{s=0..rem} exp(fz[s] + bz[rem - s])
                terms = fz[: rem + 1] + bz[rem::-1]
                m_t = float(np.max(terms))
                if np.isfinite(m_t):
                    lse = m_t + math.log(float(np.sum(np.exp(terms - m_t))))
                    post[z, j] = math.exp(min(0.0, lw + lse - log_Z))
        # Normalize each row cleanly
        row_s = post.sum(axis=1, keepdims=True)
        return np.where(row_s > 1e-12, post / np.maximum(row_s, 1e-12), 0.0)

    def _sense(self, count: float | None, hour: float) -> None:
        if self.sense_dead or count is None:
            return
        if abs(count - round(count)) > 1e-3:
            self.sense_dead = True
            self.released[:] = False
            self.bel[:] = 0.0
            self.bel[:, 1] = 1.0
            return

        count = float(round(count))
        previous, older = self.count_1, self.count_2
        self.count_2, self.count_1 = previous, count
        if previous is None:
            return

        if count == 0.0 and previous == 0.0:
            # End of workday: lock true capacity if we saw a full day
            if self.day_peak > 0.0 and self.leaving:
                self.cap_known = max(1, int(math.ceil(self.peak / max(1, self.nz) - 1e-9)))
            self.day_peak = 0.0
            self.departures[:] = 0
            self.released[:] = False
            self.dep_seen_z[:] = 0
            self.bel[:] = 0.0
            self.bel[:, 0] = 1.0
            self.leaving = False
            self.day_off = False
            self.morning_clean = True
            return

        self.peak = max(self.peak, count)
        self.day_peak = max(self.day_peak, count)
        if self.cap_known is not None and count > self.nz * self.cap_known:
            self.cap_known = int(math.ceil(count / max(1, self.nz) - 1e-9))

        if older is None or previous == older:
            return

        change = previous - older
        if change > 0.0 and self.leaving:
            self.day_off = True
            self.released[:] = False
        if change < 0.0:
            if not self.leaving and self.bayesian_occ and self.cap_known is None and self.day_peak <= self.nz:
                # Day-1 cap=1 collapse: if peak never exceeded nz before departures start, collapse k>=2 into k=1
                if self.cur_cap >= 2:
                    self.bel[:, 1] += self.bel[:, 2:].sum(axis=1)
                    self.bel[:, 2:] = 0.0
            self.leaving = True
            self._stats["departures_seen"] += int(round(-change))
        else:
            self._stats["arrivals_seen"] += int(round(change))

        if self.innovation is None or self.sensitivity is None:
            if self.bayesian_occ and change > 0.0:
                self._diffuse_unobserved_arrival(int(round(abs(change))))
            return

        moved = int(round(abs(change)))
        raw = math.copysign(1.0, change) * self.innovation / (self.PERSON_W * self.sensitivity)
        surprise = raw - np.median(raw)
        for group in self.members:
            if group.size >= 4:
                surprise[group] = raw[group] - np.median(raw[group])

        # Calibrate thermal signature on clean single-person events (both arrivals & departures!)
        if moved == 1 and self.nz >= 3:
            order = np.argsort(surprise)
            best, second = float(surprise[order[-1]]), float(surprise[order[-2]])
            spread = 1.4826 * float(np.median(np.abs(surprise)))
            if 0.3 < best < 3.0 and best > 6.5 * spread and best > 2.5 * max(second, 0.0):
                self.samples.append(best)
                if len(self.samples) > 400:
                    del self.samples[0]

        if not self.bayesian_occ:
            # Legacy HBD afternoon-only detector for exact paired ablation
            if change > 0.0 or self.day_off or len(self.samples) < 8:
                return
            people = surprise / float(np.median(self.samples))
            if 1.4826 * float(np.median(np.abs(people))) > 0.30:
                return
            credit = np.zeros(self.nz, dtype=int)
            for zone in range(self.nz):
                val = float(people[zone])
                if val >= 0.62:
                    if val <= 1.50:
                        credit[zone] = 1
                    elif abs(val - round(val)) <= 0.42:
                        credit[zone] = int(round(val))
                    else:
                        return
                elif val > 0.45:
                    return
            cap = self._capacity()
            if int(credit.sum()) != moved or np.any(self.departures + credit > cap):
                return
            self.departures += credit
            self._stats["departures_credited"] += moved
            self.released |= self.departures >= cap
            return

        # --- Full-Day Exact-DP Bayesian Belief Update (Arrivals AND Departures!) ---
        if self.day_off:
            return

        # Physical prior signature is ~1.05 even before 8 samples accumulate
        sig = float(np.median(self.samples)) if len(self.samples) >= 3 else 1.05
        s = surprise / max(sig, 0.3)
        sigma_base = float(np.clip(1.4826 * np.median(np.abs(s)), self.occ_sigma_floor, 0.45))

        # Conservation-law guard: if a morning arrival happens during a mode-switch transient
        # (e.g. 06:00 mode_step jump) or very noisy step, diffuse uniformly instead of misattributing
        # it and leaving an occupied room stuck at bel[:, 0] = 1.0 all day!
        if change > 0.0 and (self.mode_change_cooldown > 0 or sigma_base > 0.25):
            self._diffuse_unobserved_arrival(moved)
            return

        # Heteroscedastic per-zone noise scale: zones with active reheat or high exterior ratio have wider sigma
        coil_act = np.minimum(1.0, self.applied[-2][2] / 1500.0) if len(self.applied) >= 2 else np.zeros(self.nz)
        ext_r = np.minimum(1.0, (self.ext_perim / np.maximum(self.area, 1.0)) / 0.4)
        sigma = sigma_base * (1.0 + self.occ_hetero_coil * coil_act + self.occ_hetero_ext * ext_r)
        # Extra conservatism on noisy steps so uncertain arrivals/departures don't create overconfident posteriors
        if sigma_base > self.occ_noisy_gate:
            sigma = sigma * self.occ_noisy_mult
        cap_work = self.cap_known if self.cap_known is not None else max(2, self._capacity())
        if self.leaving and self.cap_known is None and self.day_peak <= self.nz:
            cap_work = 1
        self._ensure_bel_cap(cap_work)
        C = self.cur_cap

        # Cap max simultaneous moves per single zone
        max_j = min(moved, C)
        log_w = np.full((self.nz, max_j + 1), -np.inf, dtype=float)
        # Transition probability table per (z, k_old, j) -> joint prior * likelihood
        p_event = min(0.25, max(0.01, moved / max(1.0, self.nz * cap_work)))
        nu = self.occ_nu
        temp = self.occ_score_temp

        # Precompute binomial coefficients up to C
        comb = np.zeros((C + 1, C + 1), dtype=float)
        for n_i in range(C + 1):
            for k_i in range(n_i + 1):
                comb[n_i, k_i] = float(math.comb(n_i, k_i))

        if change > 0.0:
            # ARRIVAL: k_new = k_old + j <= cap_work
            for j in range(max_j + 1):
                # Prior P(dn_z = j) = sum_{k=0}^{cap_work-j} bel[z, k] * C(cap_work-k, j) * p^j * (1-p)^(cap_work-k-j)
                pr = np.zeros(self.nz, dtype=float)
                for k in range(cap_work - j + 1):
                    slots = cap_work - k
                    pr += self.bel[:, k] * (comb[slots, j] * (p_event**j) * ((1.0 - p_event) ** (slots - j)))
                # Student-t log-likelihood
                r = (s - float(j)) / sigma
                ll = -0.5 * nu * np.log1p((r * r) / nu) / temp
                valid = pr > 1e-12
                log_w[:, j] = np.where(valid, np.log(np.maximum(pr, 1e-300)) + ll, -np.inf)

            post_j = self._dp_constrained_update(log_w, moved)
            if post_j.sum() < 0.5:
                self._diffuse_unobserved_arrival(moved)
                return
            # Update belief: bel_new[z, k_new] = sum_{j} post_j[z, j] * P(k_old = k_new - j | dn_z = j)
            new_bel = np.zeros_like(self.bel)
            for j in range(max_j + 1):
                # Conditional weight of each k_old given dn_z = j
                w_k = np.zeros((self.nz, cap_work - j + 1), dtype=float)
                for k in range(cap_work - j + 1):
                    slots = cap_work - k
                    w_k[:, k] = self.bel[:, k] * (comb[slots, j] * (p_event**j) * ((1.0 - p_event) ** (slots - j)))
                ws = w_k.sum(axis=1, keepdims=True)
                cond = np.where(ws > 1e-15, w_k / np.maximum(ws, 1e-15), 0.0)
                for k in range(cap_work - j + 1):
                    new_bel[:, k + j] += post_j[:, j] * cond[:, k]
            rs = new_bel.sum(axis=1, keepdims=True)
            self.bel = np.where(rs > 1e-12, new_bel / np.maximum(rs, 1e-12), self.bel)
        else:
            # DEPARTURE: k_new = k_old - j >= 0
            for j in range(max_j + 1):
                pr = np.zeros(self.nz, dtype=float)
                for k in range(j, C + 1):
                    pr += self.bel[:, k] * (comb[k, j] * (p_event**j) * ((1.0 - p_event) ** (k - j)))
                r = (s - float(j)) / sigma
                ll = -0.5 * nu * np.log1p((r * r) / nu) / temp
                valid = pr > 1e-12
                log_w[:, j] = np.where(valid, np.log(np.maximum(pr, 1e-300)) + ll, -np.inf)

            post_j = self._dp_constrained_update(log_w, moved)
            if post_j.sum() < 0.5:
                return
            # Track zones that received a high-confidence direct physical departure pulse
            if post_j.shape[1] >= 2:
                dep_prob = post_j[:, 1:].sum(axis=1)
                self.dep_seen_z += (dep_prob >= 0.85).astype(int)
            new_bel = np.zeros_like(self.bel)
            for j in range(max_j + 1):
                w_k = np.zeros((self.nz, C + 1), dtype=float)
                for k in range(j, C + 1):
                    w_k[:, k] = self.bel[:, k] * (comb[k, j] * (p_event**j) * ((1.0 - p_event) ** (k - j)))
                ws = w_k.sum(axis=1, keepdims=True)
                cond = np.where(ws > 1e-15, w_k / np.maximum(ws, 1e-15), 0.0)
                for k in range(j, C + 1):
                    new_bel[:, k - j] += post_j[:, j] * cond[:, k]
            rs = new_bel.sum(axis=1, keepdims=True)
            self.bel = np.where(rs > 1e-12, new_bel / np.maximum(rs, 1e-12), self.bel)
            self._stats["departures_credited"] += moved

    def _diffuse_unobserved_arrival(self, moved: int) -> None:
        """Preserve sum(E[n_z]) == count on noisy/mode-switch morning arrival steps via Binomial diffusion."""
        self.morning_clean = False
        cap_work = self.cap_known if self.cap_known is not None else max(2, self._capacity())
        self._ensure_bel_cap(cap_work)
        ks = np.arange(self.cur_cap + 1, dtype=float)
        mu = self.bel @ ks
        open_slots = float(np.sum(np.maximum(0.0, cap_work - mu)))
        p_u = min(1.0, float(moved) / max(1.0, open_slots))
        new_bel = np.zeros_like(self.bel)
        for k in range(self.cur_cap + 1):
            slots = max(0, cap_work - k)
            if slots == 0:
                new_bel[:, k] += self.bel[:, k]
            else:
                for j in range(slots + 1):
                    prob = float(math.comb(slots, j)) * (p_u**j) * ((1.0 - p_u) ** (slots - j))
                    new_bel[:, k + j] += self.bel[:, k] * prob
        rs = new_bel.sum(axis=1, keepdims=True)
        self.bel = np.where(rs > 1e-12, new_bel / np.maximum(rs, 1e-12), self.bel)

    # ---------------------------------------------- Directions 1C & 2: Targets
    def _zone_expected_occ(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (expected_occ_z, p_empty_z)."""
        if not self.bayesian_occ:
            p_empty = self.released.astype(float)
            mu = np.where(self.released, 0.0, float(self._capacity()))
            return mu, p_empty
        ks = np.arange(self.cur_cap + 1, dtype=float)
        mu = self.bel @ ks
        p_empty = self.bel[:, 0]
        return mu, p_empty

    def _per_zone_precond_hours(
        self,
        estimate: np.ndarray,
        comfort_low: np.ndarray,
        comfort_high: np.ndarray,
        load: np.ndarray,
        mass_now: np.ndarray,
        outside_z: np.ndarray,
        water: float,
        max_flow: np.ndarray,
    ) -> np.ndarray:
        """Direction 2A: Per-zone Pontryagin physical sprint time (hours)."""
        gap_heat = np.maximum(comfort_low - estimate, 0.0)
        gap_cool = np.maximum(estimate - comfort_high, 0.0)
        gap = np.maximum(gap_heat, gap_cool)
        if not np.any(gap > 0.01):
            return np.zeros(self.nz, dtype=float)

        # Midpoint temperatures during sprint so thermal mass drag & coil/air delta-T are realistic
        t_mid_heat = 0.5 * (estimate + comfort_low)
        t_mid_cool = 0.5 * (estimate + comfort_high)
        q_passive_heat = load + self.coupling * (mass_now - t_mid_heat)
        q_passive_cool = load + self.coupling * (mass_now - t_mid_cool)

        # Efficient-dispatch airflow during sprint (~800-1100 Pa -> ~0.70*max_flow)
        g_air_sprint = self.AIR_WK * max_flow * 0.70
        water_eff = min(342.0, 0.45 * water + 0.55 * 342.0)
        hot_d = min(self.DISCHARGE_LIMIT, water_eff)
        # Heating capacity limited by discharge temp & coil
        q_heat_cap = np.minimum(
            g_air_sprint * np.maximum(hot_d - t_mid_heat, 2.0),
            self.COIL_WK * math.sqrt(15.0) * np.maximum(water_eff - 288.0, 8.0),
        )
        # Cooling capacity at SAT = 285 K
        q_cool_cap = g_air_sprint * np.maximum(t_mid_cool - 285.0, 2.0)

        # Effective 1-step temperature change (K/step) at sprint midpoint
        denom = 1.0 + self.gain * (g_air_sprint + self.coupling)
        dT_heat = np.maximum(0.14, self.gain * np.maximum(q_heat_cap + q_passive_heat, 350.0) / denom)
        dT_cool = np.maximum(0.16, self.gain * np.maximum(q_cool_cap - q_passive_cool, 350.0) / denom)

        cold_tank_steps = max(0.0, (335.0 - water) / 15.0)
        steps_heat = np.where(gap_heat > 0.01, gap_heat / dT_heat + cold_tank_steps, 0.0)
        steps_cool = np.where(gap_cool > 0.01, gap_cool / dT_cool, 0.0)
        raw_steps = np.maximum(steps_heat, steps_cool)
        # Include full precond_buffer_steps (1-step sensor lag + 1-step actuator lag + 1-step arrival margin)
        sprint_steps = np.where(
            raw_steps > 0.0,
            np.maximum(
                self.precond_min_steps,
                raw_steps * self.precond_safety_mult * self.lead_scale_z + self.precond_buffer_steps,
            ),
            0.0,
        )
        return np.clip(sprint_steps / 12.0, 0.0, self.LEAD_MAX_HOURS)

    def _targets(
        self,
        obs: np.ndarray,
        estimate: np.ndarray,
        hour: float,
        day: int | None,
        count: float | None,
        load: np.ndarray,
        mass_now: np.ndarray,
        outside_z: np.ndarray,
        water: float,
        max_flow: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, bool, bool, np.ndarray, bool]:
        """Return (low, high, now, engaged, comfort_weights_z, tank_precharge)."""
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)

        # Direction 2B: Smooth end-of-day margin taper (last 35 min before 18:55)
        if self.eod_coasting and now:
            mins_left = (self.day_end - hour) * 60.0
            if mins_left <= 5.5:
                # Exact step 18:55 -> scored at 19:00 when comfort_mode=False & total_occ=0!
                self._stats["eod_free_shutoffs"] += 1
                idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
                idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
                return idle_low, idle_high, now, False, np.zeros(self.nz), False
            if mins_left < self.eod_taper_minutes:
                taper = max(0.0, (mins_left - 5.0) / max(1.0, self.eod_taper_minutes - 5.0))
                margin = margin * taper

        comfort_low = self.comfort[0] + margin
        comfort_high = self.comfort[1] - margin
        idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
        idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)

        # Base exact comfort weight per zone: never weaken below COMFORT_W_PER_K on small buildings,
        # scale up proportionally on large buildings (>4 AHUs) to match 80k*n_ahu energy scaling.
        base_cw = self.COMFORT_W_PER_K * (max(1.0, self.na / 4.0) if self.exact_solver else 1.0)
        cw = np.full(self.nz, base_cw, dtype=float)

        if now:
            self.precond_started[:] = False
            elapsed = (hour - self.day_start) % 24.0
            if not self.morning_checked and elapsed < 0.5:
                late_z = np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])
                if not self.pontryagin_precond:
                    late = float(np.max(late_z))
                    self.lead_scale = float(np.clip(self.lead_scale * (1.3 if late > 0.25 else 0.96), 0.5, 4.0))
                self.lead_scale_z = np.clip(
                    self.lead_scale_z * np.where(late_z > 0.15, 1.18, 0.97),
                    0.50,
                    3.0,
                )
                self.morning_checked = True

            # Faster empty-holiday confirmation on large buildings (if count==0 after 10 min on nz>=50)
            confirm_h = self.EMPTY_CONFIRM_HOURS
            if count is not None and count <= 0.5 and elapsed >= confirm_h:
                return idle_low, idle_high, now, False, np.zeros(self.nz), False

            low, high = comfort_low.copy(), comfort_high.copy()
            # Direction 3: Free-economizer morning thermal-mass precooling on hot diurnal days
            if (
                self.bellman_value
                and self.bellman_precool_k > 0.0
                and len(self.oat_hist) >= 144
                and 6.0 <= hour <= 10.5
            ):
                oat_max_24 = max(self.oat_hist)
                if oat_max_24 > 304.0:
                    # Only lower cooling target for zones where outside air is genuinely cooler than zone
                    # so cooling uses free economizer air (zero chiller!) to store coolth in concrete slab.
                    can_free_cool = (outside_z < comfort_high - 2.5) & (outside_z < estimate - 2.0)
                    if np.any(can_free_cool):
                        shift = min(self.bellman_precool_k, max(0.0, (oat_max_24 - 304.0) * 0.20))
                        target_hi = np.maximum(comfort_low + 0.4, comfort_high - shift)
                        high = np.where(can_free_cool, np.minimum(high, target_hi), high)
            mu, p_empty = self._zone_expected_occ()

            if not self.sense_dead and not self.day_off:
                if self.bayesian_occ:
                    # Afternoon (or after arrival window >= 13:00): NO new arrivals possible!
                    if self.leaving or hour >= 13.0:
                        # Exact POMDP 1/N_total comfort-risk scaling: as building empties late in the day,
                        # 1 false positive weighs (1 / count) more heavily in productivity regret -> raise threshold!
                        ref_occ = max(1.0, 0.5 * max(self.day_peak, float(self.nz)))
                        occ_frac = min(1.0, max(0.0, (count if count is not None else ref_occ) / ref_occ))
                        eps_base = max(1e-6, 1.0 - self.release_prob_thresh)
                        eps_min = max(1e-6, 1.0 - self.release_prob_max)
                        dyn_thresh = 1.0 - max(eps_min, eps_base * occ_frac)
                        # Two-tier safety gate:
                        # (1) Zones with a confirmed afternoon departure pulse release at dyn_thresh.
                        # (2) "Never-occupied" zones (dep_seen_z == 0) ONLY release if morning tracking
                        #     had zero noisy/mode-switch arrivals (morning_clean) and p_empty >= 0.998!
                        gone = (self.dep_seen_z > 0) & (p_empty >= dyn_thresh)
                        if self.morning_clean:
                            gone |= p_empty >= max(dyn_thresh, 0.998)
                        if np.any(gone):
                            low = np.where(gone, self.comfort[0] - self.OCC_RELEASE_COLD, low)
                            high = np.where(gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
                            self._stats["released_zone_steps"] += int(gone.sum())
                        if self.pomdp_weight_scaling:
                            # Exact POMDP expected comfort weight: proportional to E[n_z] / mean(E[n_z])
                            occ_tot = max(1.0, float(mu.sum()))
                            # True marginal reward per K scales with n_z / N_total
                            # Relative to full building (mean_occ = nz * cap / nz = cap):
                            rel = np.clip((mu / occ_tot) * float(self.nz), 0.05, 4.0)
                            cw = np.where(gone, base_cw * 0.25, base_cw * rel)
                    elif self.morning_standby and count is not None and count >= self.morning_min_occ_for_standby:
                        # Morning arrival window (06:00-12:55): Bayesian risk-optimal standby for empty zones!
                        empty_m = p_empty >= self.morning_empty_thresh
                        if np.any(empty_m):
                            cap_w = float(self.cap_known if self.cap_known is not None else max(2, self._capacity()))
                            h_arr = 1.0 - (1.0 - 1.0 / 36.0) ** cap_w
                            # Risk of 1 K standby scales with h_arr / count (higher when few people in building)
                            risk = self.morning_standby_risk_scale * h_arr / max(1.0, count)
                            # Fraction of max standby offset allowed (0 at high risk, -> 1 as count grows)
                            frac = 1.0 / (1.0 + risk)
                            sb_cold = self.morning_standby_cold_max * frac
                            sb_warm = self.morning_standby_warm_max * frac
                            low = np.where(empty_m, self.comfort[0] - sb_cold, low)
                            high = np.where(empty_m, self.comfort[1] + sb_warm, high)
                            self._stats["morning_standby_zone_steps"] += int(empty_m.sum())
                        if self.pomdp_weight_scaling:
                            # Occupied morning zones get full weight; empty zones get standby weight
                            cw = np.where(empty_m, base_cw * 0.35, base_cw)
                else:
                    if self.leaving and self.released.any():
                        gone = self.released
                        low = np.where(gone, self.comfort[0] - self.OCC_RELEASE_COLD, low)
                        high = np.where(gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
                        self._stats["released_zone_steps"] += int(gone.sum())
            return low, high, now, True, cw, False

        # --- Preconditioning (outside comfort hours) ---
        wait = self._hours_to_start(hour, day)
        if not self.pontryagin_precond:
            gap = float(np.max(np.maximum(comfort_low - estimate, estimate - comfort_high)))
            lead = float(
                np.clip(
                    (self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(gap, 0.0)) * self.lead_scale,
                    self.LEAD_MIN_HOURS,
                    self.LEAD_MAX_HOURS,
                )
            )
            if wait <= lead:
                self.morning_checked = False
                steps_left = max(1.0, wait * 12.0 - 3.0)
                low = np.where(estimate < comfort_low, estimate + (comfort_low - estimate) / steps_left, comfort_low)
                high = np.where(estimate > comfort_high, estimate - (estimate - comfort_high) / steps_left, comfort_high)
                return np.minimum(low, comfort_low), np.maximum(high, comfort_high), now, True, cw, False
            return idle_low, idle_high, now, False, np.zeros(self.nz), False

        # Reset latch if we are far from morning start (e.g. evening/night)
        if wait > self.LEAD_MAX_HOURS + 0.5:
            self.precond_started[:] = False

        # Direction 2A: Per-Zone Pontryagin Sprint Preconditioning with Hold Latch
        lead_z = self._per_zone_precond_hours(
            estimate, comfort_low, comfort_high, load, mass_now, outside_z, water, max_flow
        )
        max_lead = float(np.max(lead_z)) if lead_z.size else 0.0
        any_heat_gap = bool(np.any(estimate < comfort_low - 0.5))
        tank_pre = bool(
            self.tank_precharge_steps > 0.0
            and any_heat_gap
            and (wait <= max_lead + self.tank_precharge_steps / 12.0)
            and (wait < 6.0)
        )

        # Latch each zone active once its sprint window opens (never drop back to setback once it reaches comfort!)
        # Also guard against drifting out of comfort in the final 10 minutes before 06:00.
        floating_pre = (estimate + self.gain * (load + self.coupling * mass_now)) / (1.0 + self.gain * self.coupling)
        will_miss = (floating_pre < comfort_low) | (floating_pre > comfort_high)
        newly_active = ((lead_z > 0.0) & (wait <= lead_z)) | ((wait <= 0.17) & will_miss)
        self.precond_started |= newly_active
        active_z = self.precond_started
        if np.any(active_z):
            self.morning_checked = False
            steps_left = max(1.0, wait * 12.0 - self.precond_buffer_steps)
            ramp_low = np.where(estimate < comfort_low, estimate + (comfort_low - estimate) / steps_left, comfort_low)
            ramp_high = np.where(estimate > comfort_high, estimate - (estimate - comfort_high) / steps_left, comfort_high)
            low = np.where(active_z, np.minimum(ramp_low, comfort_low), idle_low)
            high = np.where(active_z, np.maximum(ramp_high, comfort_high), idle_high)
            cw_pre = cw * 2.0 if wait <= 0.25 else cw
            return low, high, now, True, cw_pre, tank_pre

        return idle_low, idle_high, now, False, np.zeros(self.nz), tank_pre

    # ------------------------------ Direction 3: Continuation Value Gradient
    def _continuation_gradient(
        self,
        group: np.ndarray,
        temp: np.ndarray,
        mass: np.ndarray,
        outside: float,
        hour: float,
        now_flag: bool,
        p_empty: np.ndarray,
    ) -> np.ndarray:
        """Return lambda_z (W_equiv / K) = dV/dT_z for zones in `group`."""
        if not self.bellman_value or not np.any(self.bellman_w != 0.0):
            return np.zeros(group.size, dtype=float)
        w0, w1, w2, w3 = self.bellman_w[:4]
        lam = np.zeros(group.size, dtype=float)
        if not now_flag:
            return lam
        occ_f = 1.0 - p_empty[group]
        # Feature 1: End-of-day coasting pull (positive lambda discourages heating, negative discourages cooling)
        mins_left = max(0.0, (self.day_end - hour) * 60.0)
        eod_f = max(0.0, 1.0 - mins_left / 45.0)
        if eod_f > 0.0:
            if outside < 290.0:
                lam += w0 * eod_f * self.area[group]  # >0: penalize pushing T higher near 19:00
            elif outside > 298.0:
                lam -= w1 * eod_f * self.area[group]  # <0: penalize pushing T lower near 19:00
        # Feature 2: Cool-morning economizer precooling of thermal mass on diurnal hot days
        if len(self.oat_hist) >= 144 and 6.0 <= hour <= 10.0 and outside < 294.5:
            oat_max_24 = max(self.oat_hist)
            if oat_max_24 > 302.0:
                lam += w2 * occ_f * (oat_max_24 - 302.0) * self.area[group]
        # Feature 3: Slab thermal mass coupling adjustment in cold weather
        if outside < 275.0:
            lam += w3 * occ_f * (temp - mass) * self.area[group]
        return lam

    # ---------------------------------------------------- dynamic grid pruning
    def _select_grid(
        self,
        back: float,
        outside: float,
        any_heat: bool,
        any_cool: bool,
        min_high: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        max_mixed = max(back, outside)
        above = self.SETPOINTS[self.SETPOINTS >= max_mixed]
        s_cap = float(above[0]) if above.size else float(self.SETPOINTS[-1])
        mask = self.grid_s <= s_cap + 1e-6
        if any_heat and not any_cool:
            if max_mixed <= min_high - 0.5:
                mask &= np.abs(self.grid_s - s_cap) < 1e-6
            else:
                mask &= self.grid_s >= 292.0
            if outside < back - 0.5:
                mask &= self.grid_r >= 0.50
        elif any_cool and not any_heat:
            if outside > back + 0.5:
                mask &= self.grid_r >= 0.50
        if not np.any(mask):
            return self.grid_p, self.grid_s, self.grid_r
        return self.grid_p[mask], self.grid_s[mask], self.grid_r[mask]

    # ------------------------- Direction 4: Exact Continuous + Flow-Mix Dispatch
    def _eval_candidates(
        self,
        p: np.ndarray,
        s: np.ndarray,
        r: np.ndarray,
        temp: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
        need_low: np.ndarray,
        need_high: np.ndarray,
        gain: np.ndarray,
        tie_eff: np.ndarray,
        pull_eff: np.ndarray,
        floating: np.ndarray,
        outside: float,
        water: float,
        max_flow: np.ndarray,
        back_init: float | np.ndarray,
        cw_group: np.ndarray,
        elec_w: float,
        lam_group: np.ndarray,
        min_dp_other: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized evaluation of (p, s, r) candidates; returns (cost, conductance, supply, coil, miss, full)."""
        mixed = r * back_init + (1.0 - r) * outside
        supply = np.minimum(s, mixed)[:, None]  # (C, 1)
        full = self.AIR_WK * max_flow[None, :] * np.sqrt(p / self.DESIGN_PRESSURE)[:, None]
        least = self.DAMPER_FLOOR * full
        hot = min(self.DISCHARGE_LIMIT, water)
        lo, hi = low[None, :], high[None, :]
        nl, nh = need_low[None, :], need_high[None, :]

        heat = least * (supply - lo) < nl
        span = np.maximum(hot - lo, 0.5)
        water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)
        useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
        g_heat = np.clip(np.maximum(least, nl / span), least, np.minimum(full, useful))
        warm_air = supply > lo + 0.5
        g_warm = np.clip(nl / np.maximum(supply - lo, 0.5), least, full)
        g_heat = np.where(warm_air, g_warm, g_heat)
        coil = np.clip(
            nl + g_heat * (lo - supply),
            0.0,
            np.minimum(g_heat * np.maximum(hot - supply, 0.0), water_cap),
        )

        cool = least * (supply - hi) > nh
        g_cool = np.where(
            supply < hi - 0.3,
            np.clip(-nh / np.maximum(hi - supply, 0.3), least, full),
            np.where(supply < temp[None, :], full, least),
        )

        conductance = np.where(heat, g_heat, np.where(cool, g_cool, least))
        coil = np.where(heat, coil, 0.0)
        after = (temp[None, :] + gain[None, :] * (coil + conductance * supply + pull_eff[None, :])) / (
            1.0 + gain[None, :] * (conductance + tie_eff[None, :])
        )
        miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)

        air = conductance.sum(axis=1)
        fan = air / self.AIR_WK * np.maximum(p, self.PRESSURE_FLOOR) / self.FAN_EFFICIENCY * (2.0 - r)
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP
        comfort_cost = (miss * cw_group[None, :]).sum(axis=1)
        bellman_term = ((after - floating[None, :]) * lam_group[None, :]).sum(axis=1)

        lift_c = np.maximum(water - supply, 1.0)
        want_c = coil / (self.COIL_WK * lift_c)
        dp_c = np.clip(np.maximum(min_dp_other, (np.max(want_c, axis=1) ** 2) * 1.03), 0.0, 20.0)
        pump_eff = self.PUMP_EFFICIENCY if self.exact_solver else 0.65
        pump_w = want_c.sum(axis=1) * self.WATER_FLOW_1BAR * (dp_c * 1e5) / pump_eff

        cost = elec_w * (fan + chiller + pump_w) + coil.sum(axis=1) + comfort_cost + bellman_term
        return cost, conductance, supply, coil, miss, full

    def _dispatch(
        self,
        group: np.ndarray,
        temp: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
        load: np.ndarray,
        mass: np.ndarray,
        outside: float,
        water: float,
        max_flow: np.ndarray,
        engaged: bool,
        cw_group: np.ndarray,
        elec_w: float,
        lam_group: np.ndarray,
        nbr_heat_group: np.ndarray,
        g_extra_group: np.ndarray,
        min_dp_other: float = 0.0,
    ) -> dict[str, Any]:
        gain = self.gain[group]
        tie = self.coupling[group]
        tie_eff = tie + g_extra_group
        pull_eff = load + tie * mass + nbr_heat_group
        need_low = (low - temp) / gain + tie_eff * low - pull_eff
        need_high = (high - temp) / gain + tie_eff * high - pull_eff
        floating = (temp + gain * pull_eff) / (1.0 + gain * tie_eff)
        miss_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
        cost_off = float((miss_off * cw_group).sum())

        off = {
            "run": 0,
            "pressure": 0.0,
            "setpoint": 305.0,
            "recirc": self.RECIRCULATION_CAP,
            "damper": np.full(group.size, self.DAMPER_FLOOR),
            "conductance": np.zeros(group.size),
            "supply": np.full(group.size, outside),
            "coil": np.zeros(group.size),
            "miss": float(miss_off.sum()),
        }
        if cost_off <= 0.0 or not engaged:
            return off

        weights = self.last_flow[group]
        back = float(np.sum(weights * temp) / max(float(np.sum(weights)), 1e-9))

        any_heat = bool(np.any(floating < low))
        any_cool = bool(np.any(floating > high))
        p, s, r = self._select_grid(back, outside, any_heat, any_cool, float(np.min(high)))
        self._stats["grid_evals"] += int(p.size)
        self._stats["grid_calls"] += 1

        cost, conductance, supply, coil, miss, full = self._eval_candidates(
            p, s, r, temp, low, high, need_low, need_high, gain, tie_eff, pull_eff, floating,
            outside, water, max_flow, back, cw_group, elec_w, lam_group, min_dp_other,
        )

        if self.exact_solver and p.size > 0:
            # Direction 4: 2-pass exact flow-weighted return air + compact continuous (P, SAT, r) refinement
            k_top = min(4, p.size)
            top_idx = np.argpartition(cost, k_top - 1)[:k_top]
            ref_p = list(p[top_idx])
            ref_s = list(s[top_idx])
            ref_r = list(r[top_idx])
            for idx in top_idx[:2]:
                pi, si, ri = float(p[idx]), float(s[idx]), float(r[idx])
                # Exact binding static pressure matching max(damper) == 1.0
                damp = np.clip(conductance[idx] / np.maximum(full[idx], 1e-9), self.DAMPER_FLOOR, 1.0)
                max_d = float(np.max(damp))
                p_bind = float(np.clip(pi * (max_d * max_d) * 1.01, self.PRESSURE_FLOOR, self.DESIGN_PRESSURE))
                if abs(p_bind - pi) > 8.0:
                    ref_p.append(p_bind)
                    ref_s.append(si)
                    ref_r.append(ri)
                # Fine continuous recirculation (economizer precision)
                if outside < back:
                    for dr in (-0.10, 0.10):
                        rn = float(np.clip(ri + dr, 0.0, self.RECIRCULATION_CAP))
                        if abs(rn - ri) > 1e-3:
                            ref_p.append(p_bind)
                            ref_s.append(si)
                            ref_r.append(rn)
                # Fine SAT steps (+/- 0.75 K)
                for ds in (-0.75, 0.75):
                    sn = float(np.clip(si + ds, 285.0, 305.0))
                    ref_p.append(p_bind)
                    ref_s.append(sn)
                    ref_r.append(ri)

            rp = np.asarray(ref_p, dtype=float)
            rs = np.asarray(ref_s, dtype=float)
            rr = np.asarray(ref_r, dtype=float)
            self._stats["grid_evals"] += int(rp.size)

            # Pass 2a: evaluate to get exact candidate dampers -> exact flow-weighted return air
            _, cond2, _, _, _, _ = self._eval_candidates(
                rp, rs, rr, temp, low, high, need_low, need_high, gain, tie_eff, pull_eff, floating,
                outside, water, max_flow, back, cw_group, elec_w, lam_group, min_dp_other,
            )
            back_exact = (cond2 @ temp) / np.maximum(cond2.sum(axis=1), 1e-9)
            # Pass 2b: final exact evaluation with exact flow-weighted return air
            cost, conductance, supply, coil, miss, full = self._eval_candidates(
                rp, rs, rr, temp, low, high, need_low, need_high, gain, tie_eff, pull_eff, floating,
                outside, water, max_flow, back_exact, cw_group, elec_w, lam_group, min_dp_other,
            )
            p, s, r = rp, rs, rr

        best = int(np.argmin(cost))
        if cost_off <= cost[best]:
            return off

        return {
            "run": 1,
            "pressure": float(p[best]),
            "setpoint": float(s[best]),
            "recirc": float(r[best]),
            "damper": np.clip(conductance[best] / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0),
            "conductance": conductance[best],
            "supply": np.full(group.size, float(supply[best, 0])),
            "coil": coil[best],
            "miss": float(miss[best].sum()),
        }

    # ----------------------------------------------------------------- action
    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        try:
            action = self._decide(obs)
            self.last_action = action
            return action
        except Exception:
            self._stats["guarded_steps"] += 1
            self.k += 1
            if self.last_action is not None:
                return self.last_action
            continuous = np.zeros(self.n_continuous, dtype=np.float32)
            continuous[self.valve_slot] = -1.0
            return {
                "continuous_action": continuous,
                "discrete_action": np.ones(self.n_discrete, dtype=np.int32),
            }

    def _decide(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        arr = np.asarray(obs, dtype=float).reshape(-1)

        outside_raw = np.array(
            [
                self._kelvin(arr[c], "outside_air_temperature_sensor", np.nan) if c is not None else np.nan
                for c in self.outside_col
            ],
            dtype=float,
        )
        self._update_regime(outside_raw)
        fallback_oat = float(np.nanmean(outside_raw)) if np.any(np.isfinite(outside_raw)) else 290.0
        outside = np.where(np.isfinite(outside_raw), outside_raw, fallback_oat)
        outside_z = outside[self.zone_ahu]

        count = self._occupant_count(arr)
        occ_jump_now = (
            self.count_1 is not None
            and self.count_2 is not None
            and abs(self.count_1 - self.count_2) > 0.5
        )

        reading = self._zone_temperatures(arr)
        self._observe(reading, occ_jump_now)

        hour, day = self._clock(arr)
        try:
            self._sense(count, hour)
        except Exception:
            self.sense_dead = True
            self.released[:] = False

        now_flag = bool(arr[self.now_col] > 0.5) if self.now_col is not None else True

        # Compensate 1-step sensor lag
        estimate = reading
        if self.applied:
            estimate = self._step_model(reading, self.applied[-1], self._mode_load(self.applied[-1][3]))
            estimate = np.clip(estimate, reading - 6.0, reading + 6.0)
        mass_now = self.mass + self.MASS_RATE * (estimate - self.mass)

        water = (
            self._kelvin(arr[self.water_col], "supply_water_temperature_sensor", 330.0)
            if self.water_col is not None
            else 330.0
        )
        max_flow = np.full(self.nz, 2.0, dtype=float)
        known = self.flow_col >= 0
        if np.any(known):
            listed = arr[self.flow_col[known]]
            max_flow[known] = np.where(np.isfinite(listed) & (listed > 0.01) & (listed < 100.0), listed, 2.0)

        load = self._mode_load(now_flag)
        low, high, _now, engaged, cw_all, tank_pre = self._targets(
            arr, estimate, hour, day, count, load, mass_now, outside_z, water, max_flow
        )

        # Exact time-of-use electricity/gas weight ratio
        if self.exact_solver:
            h_idx = int(hour) % 24
            elec_w = float(_WEEKDAY_ELEC_GAS_RATIO[h_idx]) if (day is None or day <= 4) else 1.93
        else:
            elec_w = self.ELECTRIC_WEIGHT

        # Spatial-graph terms are already folded differentially into self.load (no double-counting!)
        g_extra_all = np.zeros(self.nz, dtype=float)
        nbr_heat_all = np.zeros(self.nz, dtype=float)

        _, p_empty = self._zone_expected_occ()

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        conductance = np.zeros(self.nz, dtype=float)
        supply = np.full(self.nz, 290.0, dtype=float)
        coil = np.zeros(self.nz, dtype=float)

        plans: list[dict[str, Any] | None] = [None] * self.na
        for a, group in enumerate(self.members):
            if not group.size:
                continue
            lam_g = self._continuation_gradient(
                group, estimate[group], mass_now[group], float(outside[a]), hour, now_flag, p_empty
            )
            plans[a] = self._dispatch(
                group,
                estimate[group],
                low[group],
                high[group],
                load[group],
                mass_now[group],
                float(outside[a]),
                water,
                max_flow[group],
                engaged,
                cw_all[group],
                elec_w,
                lam_g,
                nbr_heat_all[group],
                g_extra_all[group],
                min_dp_other=0.0,
            )

        # Direction 4: 2nd-pass joint HWS coupling if multiple AHUs are heating
        if self.exact_solver and self.na > 1 and engaged:
            ahu_dps = []
            for a, group in enumerate(self.members):
                pl = plans[a]
                if pl is not None and pl["run"] and np.any(pl["coil"] > 1.0):
                    lift_a = np.maximum(water - pl["supply"], 1.0)
                    want_a = pl["coil"] / (self.COIL_WK * lift_a)
                    ahu_dps.append(float(np.clip((np.max(want_a) ** 2) * 1.03, 0.0, 20.0)))
                else:
                    ahu_dps.append(0.0)
            if sum(dp > 0.2 for dp in ahu_dps) >= 2:
                max_dp = max(ahu_dps)
                for a, group in enumerate(self.members):
                    if not group.size or ahu_dps[a] >= max_dp - 0.05:
                        continue
                    # Re-dispatch AHU knowing pump head is already at least max_dp
                    lam_g = self._continuation_gradient(
                        group, estimate[group], mass_now[group], float(outside[a]), hour, now_flag, p_empty
                    )
                    plans[a] = self._dispatch(
                        group,
                        estimate[group],
                        low[group],
                        high[group],
                        load[group],
                        mass_now[group],
                        float(outside[a]),
                        water,
                        max_flow[group],
                        engaged,
                        cw_all[group],
                        elec_w,
                        lam_g,
                        nbr_heat_all[group],
                        g_extra_all[group],
                        min_dp_other=max_dp,
                    )

        for a, group in enumerate(self.members):
            pl = plans[a]
            if pl is None or not group.size:
                continue
            if a < self.n_discrete:
                discrete[a] = pl["run"]
            self._stats["ahu_on_steps" if pl["run"] else "ahu_off_steps"] += 1
            self._stats["shortfall_k"] += pl["miss"]

            name = self.ahus[a]
            continuous[self.sat_slot[a]] = self._encode(f"{name}_supply_air_temperature_setpoint", pl["setpoint"], 285.0, 305.0)
            continuous[self.pressure_slot[a]] = self._encode(f"{name}_supply_air_static_pressure_setpoint", pl["pressure"], 0.0, 2000.0)
            continuous[self.recirc_slot[a]] = self._encode(f"{name}_recirculation_percentage_command", pl["recirc"], 0.0, 1.0)
            continuous[self.damper_slot[group]] = self._encode("supply_air_damper_percentage_command", pl["damper"], 0.0, 1.0)
            conductance[group] = pl["conductance"]
            supply[group] = pl["supply"]
            coil[group] = pl["coil"]

        # Shared hot water loop dispatch
        lift = np.maximum(water - supply, 1.0)
        want = coil / (self.COIL_WK * lift)
        pressure = float(np.clip((np.max(want) ** 2) * 1.03, 0.0, 20.0)) if np.any(coil > 1.0) else 0.0
        if pressure > 0.0:
            valve = np.clip(want / math.sqrt(pressure), 0.0, 1.0)
            if self.n_discrete > self.na:
                discrete[-1] = 1
            self.heat_clock = 0
        else:
            valve = np.zeros(self.nz, dtype=float)
            self.heat_clock += 1

        delivered = np.minimum(
            self.COIL_WK * math.sqrt(pressure) * valve * np.maximum(water - supply, 0.0),
            conductance * np.maximum(self.DISCHARGE_LIMIT - supply, 0.0),
        )
        continuous[self.valve_slot] = self._encode("reheat_valve_percentage_command", valve, 0.0, 1.0)

        if self.water_slot:
            if pressure > 9.0:
                self.boost_until = self.k + 36
            target = self.HOT_WATER_IDLE
            if tank_pre:
                target = self.HOT_WATER_BOOST
            elif self.heat_clock < 24:
                target = self.HOT_WATER_BOOST if self.k < self.boost_until else self.HOT_WATER_ACTIVE
            continuous[self.water_slot[0]] = self._encode("supply_water_temperature_setpoint", target, 310.0, 350.0)

        if len(self.pressure_slot) > self.na:
            continuous[self.pressure_slot[-1]] = self._encode("differential_pressure_setpoint", pressure, 0.0, 20.0)

        self.applied.append((conductance, supply, delivered, now_flag, mass_now, outside_z))
        if len(self.applied) > 4:
            del self.applied[0]
        moving = conductance / self.AIR_WK
        if np.any(moving > 0.0):
            self.last_flow = np.where(moving > 0.0, moving, 1e-3)
        self.k += 1

        return {
            "continuous_action": np.clip(np.nan_to_num(continuous, nan=-1.0), -1.0, 1.0).astype(np.float32),
            "discrete_action": discrete.astype(np.int32),
        }

    def stats(self) -> dict[str, Any]:
        total_steps = max(1, sum(self.regime_steps.values()))
        calls = max(1, int(self._stats["grid_calls"]))
        return {
            **self._stats,
            "avg_grid_points": round(float(self._stats["grid_evals"]) / calls, 1),
            "u_ext_est": round(float(self.u_ext), 3),
            "u_int_est": round(float(self.u_int), 3),
            "regime_cold_share": round(self.regime_steps["cold"] / total_steps, 4),
            "regime_mild_share": round(self.regime_steps["mild"] / total_steps, 4),
            "regime_hot_share": round(self.regime_steps["hot"] / total_steps, 4),
            "regime_switches": self.switches,
            "occupancy_signature": float(np.median(self.samples)) if self.samples else 0.0,
            "occupancy_capacity": self._capacity(),
            "occupancy_lead_scale": round(self.lead_scale, 3),
        }

    def experiment_diagnostics(self) -> dict[str, Any]:
        return self.stats()


SG_POMDP_VARIANTS: dict[str, dict[str, Any]] = {
    # All 4 directions enabled
    "default": {},
    # Pure HBD-equivalent baseline (all 4 directions OFF -> verifies parity!)
    "hbd_equiv": dict(
        spatial_graph=False,
        bayesian_occ=False,
        morning_standby=False,
        pontryagin_precond=False,
        eod_coasting=False,
        bellman_value=False,
        exact_solver=False,
        pomdp_weight_scaling=False,
    ),
    # Individual direction ablations (each ON alone vs hbd_equiv)
    "dir1_graph_only": dict(
        spatial_graph=True, bayesian_occ=False, morning_standby=False,
        pontryagin_precond=False, eod_coasting=False, bellman_value=False, exact_solver=False,
        pomdp_weight_scaling=False,
    ),
    "dir1_bayes_occ": dict(
        spatial_graph=True, bayesian_occ=True, morning_standby=False,
        pontryagin_precond=False, eod_coasting=False, bellman_value=False, exact_solver=False,
        pomdp_weight_scaling=False,
    ),
    "dir1_full_morning": dict(
        spatial_graph=True, bayesian_occ=True, morning_standby=True,
        pontryagin_precond=False, eod_coasting=False, bellman_value=False, exact_solver=False,
        pomdp_weight_scaling=True,
    ),
    "dir2_pontryagin": dict(
        spatial_graph=True, bayesian_occ=False, morning_standby=False,
        pontryagin_precond=True, eod_coasting=True, bellman_value=False, exact_solver=False,
        pomdp_weight_scaling=False,
    ),
    "dir4_exact_solver": dict(
        spatial_graph=False, bayesian_occ=False, morning_standby=False,
        pontryagin_precond=False, eod_coasting=False, bellman_value=False, exact_solver=True,
        pomdp_weight_scaling=False,
    ),
}
