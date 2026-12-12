"""Air-side search adapted from Wu's TransferPolicy bundled with CtrlX."""

import math

import numpy as np


def extend_ctrlx_airflow(base):
    """Use candidate airflow to estimate return-air mixing in CtrlX."""

    class AirflowCtrlX(base):
        def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
            zone_temp = temperature[group]
            floating = zone_temp + free[group]
            lower, upper = low[group], high[group]
            response = self.theta[group, 5]
            capacity = max_flow[group]
            area_return = float(np.average(zone_temp, weights=self.zone_area[group]))
            cool_need = np.maximum(floating - upper, 0.0) * 1000.0 / response
            heat_need = np.maximum(lower - floating, 0.0) * 1000.0 / response
            needs_cooling = np.any(cool_need)
            if not needs_cooling and not np.any(heat_need):
                return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

            targets = np.array([285.0, 287.0, 289.0, 291.0, 293.0, 295.0, 297.0, 299.0, 302.0, 305.0])
            targets = np.append(targets, np.clip(upper.min() - 1.5, 285.0, 305.0))
            setpoint = np.repeat(targets, 2)
            recirc = np.full_like(setpoint, self.MAX_RECIRCULATION)
            if outside < area_return - 0.5:
                recirc[1::2] = np.clip((targets - outside) / (area_return - outside), 0.0, self.MAX_RECIRCULATION)
                if outside < 285.0 and needs_cooling:
                    # The mixed air can be colder than the lowest active coil setpoint.
                    # Compare how much fan power and reheat that extra outside air costs.
                    recirc = np.concatenate((recirc, recirc[1] * np.array([0.0, 1 / 3, 2 / 3])))
                    setpoint = np.concatenate((setpoint, [285.0, 285.0, 285.0]))

            heating_flow = heat_need / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lower, 0.5))
            coil_capacity = self.WATER_VALVE_CAPACITY * math.sqrt(20.0)
            return_temp = np.full_like(setpoint, area_return)
            iterations = 3 if np.ptp(zone_temp) > 0.05 else 1
            for iteration in range(iterations):
                mixed = outside + recirc * (return_temp - outside)
                supply = np.minimum(mixed, setpoint)
                air = supply[:, None]
                cooling_flow = cool_need / (self.AIR_CAPACITY * np.maximum(upper - air, 0.05))
                max_coil_heat = coil_capacity * np.maximum(water - air, 0.0)
                air_headroom = np.maximum(self.MAX_DISCHARGE_K - air, 0.0)
                usable_heating_flow = max_coil_heat / (self.AIR_CAPACITY * np.maximum(air_headroom, 0.1))
                needed_flow = np.maximum(cooling_flow, np.minimum(heating_flow, usable_heating_flow))
                flow_fraction = np.max(needed_flow / capacity, axis=1)
                pressure = np.clip(self.DESIGN_PRESSURE * flow_fraction**2, self.MIN_PRESSURE, self.DESIGN_PRESSURE)
                full_open_flow = capacity * np.sqrt(pressure[:, None] / self.DESIGN_PRESSURE)
                damper = np.clip(needed_flow / full_open_flow, self.MIN_DAMPER, 1.0)
                flow = damper * full_open_flow
                total_flow = flow.sum(axis=1)
                if iteration + 1 < iterations:
                    flow_return = (flow @ zone_temp) / total_flow
                    return_temp = 0.35 * return_temp + 0.65 * flow_return

            conductance = self.AIR_CAPACITY * flow
            requested_heat = (lower - floating) * 1000.0 / response + conductance * (lower - air)
            reheat = np.clip(requested_heat, 0.0, np.minimum(conductance * air_headroom, max_coil_heat))
            predicted = (floating + response * (conductance * air + reheat) / 1000.0) / (
                1.0 + response * conductance / 1000.0
            )
            violation = np.maximum(lower - predicted, 0.0) + np.maximum(predicted - upper, 0.0)
            off_violation = np.maximum(lower - floating, 0.0) + np.maximum(floating - upper, 0.0)
            comfort_cost = self.parameters["comfort_cost"]
            penalty = comfort_cost * (violation + 2.0 * violation**2).sum(axis=1)
            off_cost = comfort_cost * (off_violation + 2.0 * off_violation**2).sum()
            fan = total_flow * pressure * (2.0 - recirc) / 0.9
            chiller = total_flow * self.AIR_CAPACITY * np.maximum(mixed - supply, 0.0) / 3.5
            weight_electric, weight_gas = self._energy_weights()
            score = weight_electric * (fan + chiller) + weight_gas * reheat.sum(axis=1) + penalty
            best = int(np.argmin(score))

            if off_cost <= score[best]:
                return {
                    "run": 0,
                    "pressure": 0.0,
                    "setpoint": 305.0,
                    "recirc": self.MAX_RECIRCULATION,
                    "damper": np.full(group.size, self.MIN_DAMPER),
                    "conductance": np.zeros(group.size),
                    "supply": np.full(group.size, mixed[best]),
                    "reheat": np.zeros(group.size),
                }
            return {
                "run": 1,
                "pressure": float(pressure[best]),
                "setpoint": float(setpoint[best]),
                "recirc": float(recirc[best]),
                "damper": damper[best],
                "conductance": conductance[best],
                "supply": np.full(group.size, supply[best]),
                "reheat": reheat[best],
            }

    return AirflowCtrlX
