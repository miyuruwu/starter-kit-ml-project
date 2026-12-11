"""Unit tests for HybridHBDPolicy fixes and TransferPolicy integration."""

from __future__ import annotations

import unittest

import numpy as np

from smart_buildings.baselines.hbd_policy import (
    DEFAULT_REGIMES,
    HBD_VARIANTS,
    HybridHBDPolicy,
    _COLD_REGIME,
    _HOT_SAFE_REGIME,
    _MILD_DEFAULTS,
)
from smart_buildings.baselines.transfer_policy import TransferPolicy


def _make_dummy_meta(*, include_second_oat: bool = True) -> dict:
    obs_names = [
        "VAV_1_zone_air_temperature_sensor",
        "VAV_2_zone_air_temperature_sensor",
        "VAV_1_supply_air_flowrate_setpoint",
        "VAV_2_supply_air_flowrate_setpoint",
        "ahs_ahu_1_outside_air_temperature_sensor",
        "hws_supply_water_temperature_sensor",
        "comfort_mode_now",
        "num_occupants",
        "hod_sin_000",
        "hod_cos_000",
        "dow_sin_000",
        "dow_cos_000",
    ]
    if include_second_oat:
        obs_names.append("ahs_ahu_2_outside_air_temperature_sensor")

    return {
        "n_continuous_action": 12,
        "n_discrete_action": 3,
        "observation_field_names": obs_names,
        "observation_normalization_metadata": {},
        "action_normalization_metadata": {},
        "zone_action_indices": {
            "VAV_1": {
                "supply_air_damper_percentage_command": 0,
                "reheat_valve_percentage_command": 1,
            },
            "VAV_2": {
                "supply_air_damper_percentage_command": 2,
                "reheat_valve_percentage_command": 3,
            },
        },
        "ahu_zone_assignments": {
            "ahu_1": ["room_1"],
            "ahu_2": ["room_2"],
        },
        "temp_indices": [4, 5],
        "pressure_indices": [6, 7, 11],
        "recirculation_indices": [8, 9],
        "water_indices": [10],
        "comfort_temp_window": [294.15, 297.15],
        "morning_start_hour": 6,
        "evening_start_hour": 19,
    }


def _make_obs(
    meta: dict,
    *,
    zone_temps: tuple[float, float] = (295.5, 295.5),
    oat1: float = 290.0,
    oat2: float | None = 290.0,
    water: float = 325.0,
    comfort_now: float = 1.0,
    occupants: float = 2.0,
    hour: float = 12.0,
    day: int = 1,
) -> np.ndarray:
    col = {name: i for i, name in enumerate(meta["observation_field_names"])}
    obs = np.zeros(len(col), dtype=np.float64)
    obs[col["VAV_1_zone_air_temperature_sensor"]] = zone_temps[0]
    obs[col["VAV_2_zone_air_temperature_sensor"]] = zone_temps[1]
    obs[col["VAV_1_supply_air_flowrate_setpoint"]] = 1.0
    obs[col["VAV_2_supply_air_flowrate_setpoint"]] = 1.0
    obs[col["ahs_ahu_1_outside_air_temperature_sensor"]] = oat1
    if "ahs_ahu_2_outside_air_temperature_sensor" in col and oat2 is not None:
        obs[col["ahs_ahu_2_outside_air_temperature_sensor"]] = oat2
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


class HybridHBDPolicyTest(unittest.TestCase):
    def test_after_hours_stragglers_do_not_engage_comfort(self) -> None:
        meta = _make_dummy_meta()
        policy = HybridHBDPolicy(meta, **HBD_VARIANTS["default"])
        # 19:00, comfort_mode_now == 0, but num_occupants still > 0 (1-step lag / stragglers)
        obs = _make_obs(
            meta,
            zone_temps=(299.0, 299.0),
            oat1=305.0,
            oat2=305.0,
            comfort_now=0.0,
            occupants=3.0,
            hour=19.0,
            day=1,
        )
        low, high, now, engaged = policy._targets(obs, np.array([299.0, 299.0]), 19.0, 1, 3.0)
        self.assertFalse(now)
        self.assertFalse(engaged)
        self.assertLess(low[0], 294.15 - 10.0)
        self.assertGreater(high[0], 297.15 + 10.0)

        action = policy.get_action(obs)
        # Both AHUs and boiler pump should stay OFF
        self.assertTrue(np.all(action["discrete_action"] == 0))

    def test_cold_regime_switches_at_minus_16c_and_restores_lead(self) -> None:
        meta = _make_dummy_meta()
        policy = HybridHBDPolicy(meta, **HBD_VARIANTS["default"])
        self.assertEqual(policy.cold_threshold_k, 273.15 - 16.0)

        # Cold start at -20 C should immediately enter cold regime
        cold_k = 273.15 - 20.0
        obs = _make_obs(meta, oat1=cold_k, oat2=cold_k, comfort_now=1.0, hour=10.0)
        policy.get_action(obs)
        self.assertEqual(policy.regime, "cold")
        self.assertAlmostEqual(policy.LEAD_HOURS_PER_K, 0.11)
        self.assertAlmostEqual(policy.LEAD_BASE_HOURS, 0.2)
        self.assertAlmostEqual(policy.LEAD_MIN_HOURS, 0.5)
        self.assertAlmostEqual(policy.LEAD_MAX_HOURS, 3.0)
        self.assertAlmostEqual(policy.COMFORT_W_PER_K, _MILD_DEFAULTS["COMFORT_W_PER_K"])
        self.assertAlmostEqual(policy.ELECTRIC_WEIGHT, _MILD_DEFAULTS["ELECTRIC_WEIGHT"])

    def test_hot_safe_regime_preserves_comfort_electric_ratio(self) -> None:
        meta = _make_dummy_meta()
        policy = HybridHBDPolicy(meta, **HBD_VARIANTS["default"])
        hot_k = 273.15 + 30.0
        obs = _make_obs(meta, oat1=hot_k, oat2=hot_k, comfort_now=1.0, hour=12.0)
        policy.get_action(obs)
        self.assertEqual(policy.regime, "hot")
        self.assertAlmostEqual(policy.COMFORT_W_PER_K, _MILD_DEFAULTS["COMFORT_W_PER_K"])
        self.assertAlmostEqual(policy.ELECTRIC_WEIGHT, _MILD_DEFAULTS["ELECTRIC_WEIGHT"])
        self.assertAlmostEqual(policy.LEAD_MIN_HOURS, _MILD_DEFAULTS["LEAD_MIN_HOURS"])
        self.assertAlmostEqual(policy.MARGIN_SIGMA, _HOT_SAFE_REGIME["MARGIN_SIGMA"])
        self.assertAlmostEqual(policy.SETBACK_WARM, _HOT_SAFE_REGIME["SETBACK_WARM"])
        self.assertAlmostEqual(policy.OCC_RELEASE_WARM, _HOT_SAFE_REGIME["OCC_RELEASE_WARM"])

    def test_missing_oat_sensor_does_not_bias_regime_ema(self) -> None:
        meta = _make_dummy_meta(include_second_oat=False)
        policy = HybridHBDPolicy(meta, **HBD_VARIANTS["default"])
        # Force second AHU outside_col to None explicitly to simulate missing OAT sensor
        policy.outside_col = [policy.outside_col[0], None]

        # Real sensor is -20 C (253.15 K). If None were replaced by 290 K before EMA,
        # mean would be 271.575 K (-1.575 C) -> mild instead of cold!
        cold_k = 273.15 - 20.0
        obs = _make_obs(meta, oat1=cold_k, oat2=None, comfort_now=1.0, hour=10.0)
        policy.get_action(obs)
        self.assertAlmostEqual(policy.outside_ema, cold_k, places=6)
        self.assertEqual(policy.regime, "cold")

    def test_default_regimes_clean_and_transfer_policy_runs(self) -> None:
        self.assertEqual(set(DEFAULT_REGIMES.keys()), {"cold", "mild", "hot"})
        self.assertEqual(DEFAULT_REGIMES["cold"], _COLD_REGIME)
        self.assertEqual(DEFAULT_REGIMES["mild"], _MILD_DEFAULTS)
        self.assertEqual(DEFAULT_REGIMES["hot"], _HOT_SAFE_REGIME)

        meta = _make_dummy_meta()
        policy = TransferPolicy(meta)
        obs = _make_obs(meta)
        action = policy.get_action(obs)
        self.assertEqual(action["continuous_action"].shape, (12,))
        self.assertEqual(action["discrete_action"].shape, (3,))
        self.assertEqual(action["continuous_action"].dtype, np.float32)
        self.assertEqual(action["discrete_action"].dtype, np.int32)
        self.assertTrue(np.all(np.isfinite(action["continuous_action"])))
        self.assertEqual(policy.controller_errors, 0)
        policy.reset()
        self.assertEqual(policy.regime, "mild")


if __name__ == "__main__":
    unittest.main()
