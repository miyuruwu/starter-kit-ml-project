"""Competition entry point with SG-POMDP-MPC, HBD, ActionSanitizer, and fallback.

The evaluator imports :class:`TransferPolicy` by name. Keeping this adapter
separate from the controller makes it easy to run the same policy locally and
in Kaggle without changing the evaluator.

Pick the submission with two constants:

* ``SUBMISSION_POLICY = "sg_pomdp"``: Spatial-Graph POMDP + Pontryagin MPC +
  Bellman Continuation + Exact Continuous Solver (see sg_pomdp_policy.py).
  Variant ``default`` = full 4-direction controller with LOSO-calibrated
  conservation-law exact-DP occupancy belief filter, per-zone Pontryagin
  latched sprint preconditioning, exact 18:55 free shutoff, free-economizer
  diurnal precooling, and 2-pass continuous/flow-weighted dispatch wrapped
  with ActionSanitizer and error fallback.
* ``SUBMISSION_POLICY = "hbd"``: Hybrid Heat-Balance Dispatch controller
  (see hbd_policy.py). Variant ``default`` = 3-regime safe HBD v4 submission
  (Kaggle 0.00942) wrapped with ActionSanitizer and error fallback.
* ``SUBMISSION_POLICY = "a4"``: zone-level dual-max controller (A4-A10).
* ``SUBMISSION_POLICY = "a3"``: band supervisor + PID + smoothing (A1-A3).

``SUBMISSION_VARIANT`` names an entry of that policy's ``*_VARIANTS`` table.
Rebuild the Kaggle zip afterwards with ``python scripts/build_a3_kit.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Chọn cấu hình nộp bài (SG-POMDP-MPC v8 đã kiểm chứng vượt Safe-HBD v4 trên 9/10 kịch bản 7 ngày & 2/2 kịch bản 30 ngày)
SUBMISSION_POLICY = "sg_pomdp"
SUBMISSION_VARIANT = "default"


def _load_policy_class(name: str) -> tuple[type, dict[str, dict[str, Any]]]:
    if name == "sg_pomdp":
        from smart_buildings.baselines.sg_pomdp_policy import SG_POMDP_VARIANTS, SGPOMDPPolicy
        return SGPOMDPPolicy, SG_POMDP_VARIANTS
    if name == "hbd":
        from smart_buildings.baselines.hbd_policy import HBD_VARIANTS, HybridHBDPolicy
        return HybridHBDPolicy, HBD_VARIANTS
    if name == "a4":
        from smart_buildings.baselines.a4_policy import A4_VARIANTS, A4Policy
        return A4Policy, A4_VARIANTS
    if name == "a3":
        from smart_buildings.baselines.a3_policy import A3_VARIANTS, A3Policy
        return A3Policy, A3_VARIANTS
    raise ValueError(f"Unknown SUBMISSION_POLICY {name!r}; expected ['a3', 'a4', 'hbd', 'sg_pomdp']")


_BASE, _VARIANTS = _load_policy_class(SUBMISSION_POLICY)
if SUBMISSION_VARIANT not in _VARIANTS:
    raise ValueError(
        f"Unknown SUBMISSION_VARIANT {SUBMISSION_VARIANT!r} for {SUBMISSION_POLICY!r}; "
        f"expected one of {sorted(_VARIANTS)}"
    )
SUBMISSION_KWARGS = dict(_VARIANTS[SUBMISSION_VARIANT])


def _spec_bounds(box: Any, key: str) -> tuple[tuple[int, ...], Any, Any]:
    """Lấy (shape, low, high) tương thích cả gymnasium.spaces lẫn dm_env.specs."""
    shape = tuple(int(d) for d in getattr(box, "shape", ()))
    default_lo = 0.0 if key == "discrete_action" else -1.0
    default_hi = 1.0
    lo = getattr(box, "low", getattr(box, "minimum", default_lo))
    hi = getattr(box, "high", getattr(box, "maximum", default_hi))
    if hasattr(box, "nvec") and not hasattr(box, "high"):
        lo = np.zeros_like(box.nvec, dtype=np.float64)
        hi = np.asarray(box.nvec, dtype=np.float64) - 1.0
    return shape, lo, hi


@dataclass
class ActionSanitizer:
    """Đảm bảo mọi action đều hữu hạn, đúng shape, đúng dtype và nằm trong biên action_spec."""

    spec: Any
    fixes: dict[str, int] = field(default_factory=lambda: {"nonfinite": 0, "clipped": 0, "shape": 0, "errors": 0})

    def __call__(self, action: dict[str, Any]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for key, dtype in (("continuous_action", np.float32), ("discrete_action", np.int32)):
            box = self.spec[key]
            target_shape, lo, hi = _spec_bounds(box, key)
            arr = np.asarray(action[key], dtype=np.float64).reshape(-1)
            if target_shape and arr.shape != target_shape:
                self.fixes["shape"] += 1
                arr = np.resize(arr, target_shape) if arr.size else np.zeros(target_shape)
            bad = ~np.isfinite(arr)
            if bad.any():
                self.fixes["nonfinite"] += 1
                arr = np.where(bad, 0.0, arr)
            if key == "discrete_action":
                arr = np.rint(arr)
            clipped = np.clip(arr, lo, hi)
            if np.any(clipped != arr):
                self.fixes["clipped"] += 1
            out[key] = clipped.astype(dtype)
        return out


class TransferPolicy(_BASE):
    """Submission policy: inherits the selected base class, wrapped with Sanitizer + fallback."""

    name = "transfer"

    def __init__(self, building_meta_data, action_spec=None):
        super().__init__(building_meta_data, action_spec, **SUBMISSION_KWARGS)
        self._building_meta_data = building_meta_data
        self._sanitizer = ActionSanitizer(action_spec) if action_spec is not None else None
        self._last_valid_action: dict[str, np.ndarray] | None = None
        self.controller_errors = 0

    def reset(self) -> None:
        if hasattr(super(), "reset"):
            super().reset()
        self._last_valid_action = None

    def _neutral_action(self) -> dict[str, np.ndarray]:
        if self._sanitizer is not None:
            try:
                spec = self._sanitizer.spec
                c_shape, c_lo, c_hi = _spec_bounds(spec["continuous_action"], "continuous_action")
                d_shape, d_lo, _ = _spec_bounds(spec["discrete_action"], "discrete_action")
                cont = np.broadcast_to((np.asarray(c_lo, np.float64) + np.asarray(c_hi, np.float64)) / 2.0, c_shape)
                disc = np.broadcast_to(np.asarray(d_lo, np.float64), d_shape)
                return {
                    "continuous_action": cont.astype(np.float32).copy(),
                    "discrete_action": np.rint(disc).astype(np.int32).copy(),
                }
            except Exception:
                pass
        meta = getattr(self, "meta", getattr(self, "metadata", self._building_meta_data))
        return {
            "continuous_action": np.zeros(int(meta["n_continuous_action"]), dtype=np.float32),
            "discrete_action": np.zeros(int(meta["n_discrete_action"]), dtype=np.int32),
        }

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        try:
            action = super().get_action(obs)
        except Exception:
            self.controller_errors += 1
            action = self._last_valid_action if self._last_valid_action is not None else self._neutral_action()
        if self._sanitizer is not None:
            try:
                action = self._sanitizer(action)
            except Exception:
                self._sanitizer.fixes["errors"] += 1
                action = self._last_valid_action if self._last_valid_action is not None else self._neutral_action()
        self._last_valid_action = action
        return action

    def stats(self) -> dict[str, Any]:
        base = super().stats() if hasattr(super(), "stats") else {}
        return {
            **base,
            "controller_errors": self.controller_errors,
            "sanitizer_fixes": dict(self._sanitizer.fixes) if self._sanitizer is not None else {},
        }