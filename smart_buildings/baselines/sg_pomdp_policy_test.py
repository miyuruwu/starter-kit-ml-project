"""Unit tests for SGPOMDPPolicy (Spatial-Graph POMDP + Pontryagin MPC + Continuous Solver)."""

from __future__ import annotations

import itertools
import math
import unittest

import numpy as np

from smart_buildings.baselines.sg_pomdp_policy import (
    SG_POMDP_VARIANTS,
    SGPOMDPPolicy,
    _extract_zone_graph,
)


def _make_2x2_zone_map() -> np.ndarray:
    """Create a clean 2x2 room layout surrounded by walls (1) and exterior (2)."""
    # Grid: exterior border (2), exterior wall (1), two 5x5 rooms per axis separated by 1 wall pixel
    # Row/col indices:
    # 0: ext(2), 1: wall(1), 2..6: room A/B, 7: wall(1), 8..12: room C/D, 13: wall(1), 14: ext(2)
    grid = np.full((15, 15), 2, dtype=np.int32)
    grid[1:14, 1:14] = 1
    grid[2:7, 2:7] = 0
    grid[2:7, 8:13] = 0
    grid[8:13, 2:7] = 0
    grid[8:13, 8:13] = 0
    return grid


def _make_dummy_meta(zone_map: np.ndarray | None = None) -> dict:
    obs_names = [
        "VAV_1_zone_air_temperature_sensor",
        "VAV_2_zone_air_temperature_sensor",
        "VAV_3_zone_air_temperature_sensor",
        "VAV_4_zone_air_temperature_sensor",
        "VAV_1_supply_air_flowrate_setpoint",
        "VAV_2_supply_air_flowrate_setpoint",
        "VAV_3_supply_air_flowrate_setpoint",
        "VAV_4_supply_air_flowrate_setpoint",
        "ahs_ahu_1_outside_air_temperature_sensor",
        "ahs_ahu_2_outside_air_temperature_sensor",
        "hws_supply_water_temperature_sensor",
        "comfort_mode_now",
        "num_occupants",
        "hod_sin_000",
        "hod_cos_000",
        "dow_sin_000",
        "dow_cos_000",
    ]
    return {
        "n_continuous_action": 16,
        "n_discrete_action": 3,
        "observation_field_names": obs_names,
        "observation_normalization_metadata": {},
        "action_normalization_metadata": {},
        "zone_action_indices": {
            f"VAV_{i+1}": {
                "supply_air_damper_percentage_command": 2 * i,
                "reheat_valve_percentage_command": 2 * i + 1,
            }
            for i in range(4)
        },
        "ahu_zone_assignments": {
            "ahu_1": ["room_1", "room_2"],
            "ahu_2": ["room_3", "room_4"],
        },
        "temp_indices": [8, 9],
        "pressure_indices": [10, 11, 15],
        "recirculation_indices": [12, 13],
        "water_indices": [14],
        "comfort_temp_window": [294.0, 297.0],
        "morning_start_hour": 6,
        "evening_start_hour": 19,
        "zone_map": zone_map,
    }


def _make_obs(
    meta: dict,
    *,
    zone_temps: tuple[float, float, float, float] = (295.5, 295.5, 295.5, 295.5),
    oat: float = 290.0,
    water: float = 325.0,
    comfort_now: float = 1.0,
    occupants: float = 4.0,
    hour: float = 12.0,
    day: int = 1,
) -> np.ndarray:
    col = {name: i for i, name in enumerate(meta["observation_field_names"])}
    obs = np.zeros(len(col), dtype=np.float64)
    for i, t in enumerate(zone_temps):
        obs[col[f"VAV_{i+1}_zone_air_temperature_sensor"]] = t
        obs[col[f"VAV_{i+1}_supply_air_flowrate_setpoint"]] = 2.0
    obs[col["ahs_ahu_1_outside_air_temperature_sensor"]] = oat
    obs[col["ahs_ahu_2_outside_air_temperature_sensor"]] = oat
    obs[col["hws_supply_water_temperature_sensor"]] = water
    obs[col["comfort_mode_now"]] = comfort_now
    obs[col["num_occupants"]] = occupants
    ang_h = hour * np.pi / 12.0
    obs[col["hod_sin_000"]] = np.sin(ang_h)
    obs[col["hod_cos_000"]] = np.cos(ang_h)
    ang_d = day * 2.0 * np.pi / 7.0
    obs[col["dow_sin_000"]] = np.sin(ang_d)
    obs[col["dow_cos_000"]] = np.cos(ang_d)
    return obs


class SGPOMDPPolicyTest(unittest.TestCase):
    def test_spatial_graph_extraction(self) -> None:
        zm = _make_2x2_zone_map()
        zones = ["VAV_1", "VAV_2", "VAV_3", "VAV_4"]
        area, ext_p, w_int = _extract_zone_graph(zm, zones)
        # Each 5x5 room has 25 CVs * 0.04 = 1.0 m2 -> floored at 4.0 m2
        self.assertTrue(np.allclose(area, 4.0))
        # Every corner room touches exterior along two sides
        self.assertTrue(np.all(ext_p > 0.0))
        # Symmetric adjacency: room 1 shares wall with 2 and 3, not 4
        self.assertTrue(np.allclose(w_int, w_int.T))
        self.assertGreater(w_int[0, 1], 0.0)
        self.assertGreater(w_int[0, 2], 0.0)
        self.assertEqual(w_int[0, 3], 0.0)

    def test_dp_constrained_update_exact_match_bruteforce(self) -> None:
        meta = _make_dummy_meta(_make_2x2_zone_map())
        pol = SGPOMDPPolicy(meta)
        rng = np.random.default_rng(7)
        # 4 zones, max_j = 2, total_m = 3
        log_w = rng.normal(0.0, 1.5, size=(4, 3))
        log_w[2, 2] = -np.inf  # forbidden transition
        post = pol._dp_constrained_update(log_w, total_m=3)

        # Brute-force exact marginalization
        exact = np.zeros((4, 3), dtype=float)
        Z = 0.0
        for combo in itertools.product(range(3), repeat=4):
            if sum(combo) != 3:
                continue
            lw = sum(log_w[z, combo[z]] for z in range(4))
            if not np.isfinite(lw):
                continue
            w = math.exp(lw)
            Z += w
            for z in range(4):
                exact[z, combo[z]] += w
        exact /= Z

        self.assertTrue(np.allclose(post, exact, atol=1e-9))
        # Expected sum equals total_m = 3 exactly
        exp_sum = float((post * np.arange(3)[None, :]).sum())
        self.assertAlmostEqual(exp_sum, 3.0, places=9)

    def test_step_1855_free_shutoff(self) -> None:
        meta = _make_dummy_meta(_make_2x2_zone_map())
        pol = SGPOMDPPolicy(meta, **SG_POMDP_VARIANTS["default"])
        obs = _make_obs(meta, zone_temps=(299.5, 299.5, 299.5, 299.5), oat=310.0, comfort_now=1.0, occupants=2.0, hour=18.92)
        act = pol.get_action(obs)
        # At 18:55, all AHUs and HWS must shut off cleanly
        self.assertTrue(np.all(act["discrete_action"] == 0))
        self.assertEqual(pol.stats()["eod_free_shutoffs"], 1)

    def test_per_zone_pontryagin_precond_selectivity(self) -> None:
        meta = _make_dummy_meta(_make_2x2_zone_map())
        pol = SGPOMDPPolicy(meta, **SG_POMDP_VARIANTS["default"])
        # Zone 1 is very cold (280 K), Zones 2-4 are already at 294.5 K; time = 05:48 (12 min before 06:00)
        obs = _make_obs(
            meta,
            zone_temps=(280.0, 294.5, 294.5, 294.5),
            oat=255.0,
            water=340.0,
            comfort_now=0.0,
            occupants=0.0,
            hour=5.80,
            day=1,
        )
        act = pol.get_action(obs)
        # AHU 1 (serves zone 1) turns ON, AHU 2 (serves zones 3, 4 already warm) stays OFF!
        self.assertEqual(int(act["discrete_action"][0]), 1)
        self.assertEqual(int(act["discrete_action"][1]), 0)

    def test_action_validity_and_reset(self) -> None:
        meta = _make_dummy_meta(_make_2x2_zone_map())
        pol = SGPOMDPPolicy(meta, **SG_POMDP_VARIANTS["default"])
        for h in [4.0, 6.0, 9.0, 12.0, 15.0, 18.92, 21.0]:
            obs = _make_obs(meta, hour=h, comfort_now=1.0 if 6 <= h < 19 else 0.0, occupants=4.0 if 6 <= h < 19 else 0.0)
            act = pol.get_action(obs)
            self.assertEqual(act["continuous_action"].shape, (16,))
            self.assertEqual(act["discrete_action"].shape, (3,))
            self.assertEqual(act["continuous_action"].dtype, np.float32)
            self.assertEqual(act["discrete_action"].dtype, np.int32)
            self.assertTrue(np.all(np.isfinite(act["continuous_action"])))
            self.assertTrue(np.all((act["continuous_action"] >= -1.0) & (act["continuous_action"] <= 1.0)))
        self.assertEqual(pol.stats()["guarded_steps"], 0)
        pol.reset()
        self.assertEqual(pol.k, 0)

    def test_conservation_law_arrival_diffusion(self) -> None:
        meta = _make_dummy_meta(_make_2x2_zone_map())
        pol = SGPOMDPPolicy(meta, **SG_POMDP_VARIANTS["default"])
        self.assertTrue(pol.morning_clean)
        pol._diffuse_unobserved_arrival(moved=2)
        self.assertFalse(pol.morning_clean)
        mu, p_empty = pol._zone_expected_occ()
        # Expected occupancy must conserve sum(mu) == 2 and drop p_empty below 0.998
        self.assertAlmostEqual(float(mu.sum()), 2.0, places=6)
        self.assertTrue(np.all(p_empty < 0.90))

    def test_precond_started_latch_holds_comfort(self) -> None:
        meta = _make_dummy_meta(_make_2x2_zone_map())
        pol = SGPOMDPPolicy(meta, **SG_POMDP_VARIANTS["default"])
        # Step 1 (05:45): Zone 1 cold (285 K) -> latches precond_started[0] = True
        obs1 = _make_obs(meta, zone_temps=(285.0, 295.0, 295.0, 295.0), oat=260.0, water=340.0, comfort_now=0.0, occupants=0.0, hour=5.75, day=1)
        pol.get_action(obs1)
        self.assertTrue(bool(pol.precond_started[0]))
        # Step 2 (05:50): Zone 1 reaches 294.2 K -> latch MUST remain True until 06:00
        obs2 = _make_obs(meta, zone_temps=(294.2, 295.0, 295.0, 295.0), oat=260.0, water=340.0, comfort_now=0.0, occupants=0.0, hour=5.83, day=1)
        pol.get_action(obs2)
        self.assertTrue(bool(pol.precond_started[0]))
        # Step 3 (06:00): comfort_now=1.0 resets latch
        obs3 = _make_obs(meta, zone_temps=(294.2, 295.0, 295.0, 295.0), oat=260.0, water=340.0, comfort_now=1.0, occupants=1.0, hour=6.0, day=1)
        pol.get_action(obs3)
        self.assertFalse(bool(np.any(pol.precond_started)))

    def test_transfer_policy_uses_sg_pomdp_cleanly(self) -> None:
        from smart_buildings.baselines import transfer_policy
        from smart_buildings.baselines.transfer_policy import TransferPolicy

        self.assertEqual(transfer_policy.SUBMISSION_POLICY, "sg_pomdp")
        self.assertEqual(transfer_policy.SUBMISSION_VARIANT, "default")
        self.assertIs(TransferPolicy.__mro__[1], SGPOMDPPolicy)
        meta = _make_dummy_meta(_make_2x2_zone_map())
        pol = TransferPolicy(meta)
        act = pol.get_action(_make_obs(meta))
        self.assertEqual(act["continuous_action"].shape, (16,))
        self.assertEqual(act["discrete_action"].shape, (3,))
        self.assertEqual(pol.controller_errors, 0)


if __name__ == "__main__":
    unittest.main()
