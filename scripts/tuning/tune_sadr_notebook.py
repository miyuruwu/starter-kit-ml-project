"""Build opt-in tuning variants of the exact SADR notebook scored on Kaggle."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


SCORED_POLICY_SHA256 = "f05935c2f6786c26d8db6fb99f90689cf7843cdef4f46920443db9a106d246ef"
OPTIMIZED_POLICY_SHA256 = "2301188d44c3b6cf7d9bdcd813db6b0007b713823271f60329cdf394235d7e8b"
VARIANTS = {
    "night_setback": (('"night_low_ext": 10.0,', '"night_low_ext": 12.0,'),),
    "cooling_margin": (
        ('hi_occ = hi_s - p["margin_occ"]', 'hi_occ = hi_s - max(0.05, p["margin_occ"] - 0.14)'),
    ),
    "warm_weather_cooling": (
        (
            'hi_occ = hi_s - p["margin_occ"]',
            '# Relax the margin gradually when outdoor air is too warm for free cooling.\n'
            '            outdoor_zone = oat[self.z_a]\n'
            '            warm = np.where(np.isfinite(outdoor_zone),\n'
            '                            np.clip((outdoor_zone - hi_s) / 2.0, 0.0, 1.0), 0.0)\n'
            '            hi_occ = hi_s - np.maximum(0.05, p["margin_occ"] - 0.14 * warm)',
        ),
    ),
    "sustained_heat_cooling": (
        (
            'hi_occ = hi_s - p["margin_occ"]',
            '# Reduce the margin only when recent nights and current outdoor air are warm.\n'
            '            recent_low = (min(self.oat_min_hist)\n'
            '                          if len(self.oat_min_hist) == self.oat_min_hist.maxlen else -np.inf)\n'
            '            outdoor_zone = oat[self.z_a]\n'
            '            outdoor_zone = np.where(np.isfinite(outdoor_zone), outdoor_zone, -np.inf)\n'
            '            warm = np.clip((np.minimum(recent_low + 2.0, outdoor_zone) - hi_s) / 2.0, 0.0, 1.0)\n'
            '            hi_occ = hi_s - np.maximum(0.05, p["margin_occ"] - 0.14 * warm)',
        ),
    ),
    "shorter_preheat": (('"mpr_safety": 1.3,', '"mpr_safety": 1.2,'),),
    "earlier_empty_day_release": (
        (
            'if (hod is not None and hod >= p["holiday_check_h"] and not self.seen_occ_today',
            '# A larger building supplies more evidence of a missed arrival per observation.\n'
            '            empty_steps = min(12, max(4, math.ceil(330 / V))) if V else 12\n'
            '            empty_check_hour = self.morning_start + empty_steps / 12.0\n'
            '            if (hod is not None and hod >= empty_check_hour and not self.seen_occ_today',
        ),
    ),
    "warm_group_late_start": (
        (
            'lead_rule = workday_ahead & (hours_to_start <= lead_z)',
            'lead_rule = workday_ahead & (hours_to_start <= lead_z)\n'
            '                if workday_ahead and 1.0 < hours_to_start <= 3.0:\n'
            '                    # A warm group can avoid early ventilation. Keep recovery for colder zones.\n'
            '                    gap = np.maximum(self.comfort_lo - T, 0.0)\n'
            '                    group_gap = (self.member @ gap) / self.ahu_zone_count\n'
            '                    outdoor_zone = oat[self.z_a]\n'
            '                    delay = ((group_gap[self.z_a] <= 3.0) & (gap <= 4.5)\n'
            '                             & np.isfinite(outdoor_zone) & (outdoor_zone < self.comfort_lo)\n'
            '                             & (def_h_z > def_c_z) & (prev_zone_mode[:V] != self.PRECOND))\n'
            '                    lead_rule &= ~delay',
        ),
    ),
    "size_aware_heating_margin": (
        (
            'm_occ_h = p["margin_occ"]\n',
            'm_occ_h = p["margin_occ"]\n'
            '            if self.area_known:\n'
            '                # More temperature headroom costs less heat in a smaller zone.\n'
            '                relative_area = np.median(self.area_m2) / self.area_m2\n'
            '                m_occ_h = m_occ_h * np.clip(np.sqrt(relative_area), 0.65, 1.45)\n',
        ),
    ),
    "guarded_night_release": (
        (
            'frost = float(p.get("frost_floor_k", 0.0))',
            'if not now and not occupied and self.occ_idx >= 0 and hours_to_workday > 4.0:\n'
            '                # Let empty zones drift farther when recovery is several hours away.\n'
            '                # Ease back to the adaptive floor as the next workday approaches.\n'
            '                outdoor_zone = oat[self.z_a]\n'
            '                mild = is_sb & np.isfinite(outdoor_zone) & (outdoor_zone >= 268.15)\n'
            '                release = min((hours_to_workday - 4.0) / 4.0, 1.0)\n'
            '                floor_z -= np.where(mild, release * np.maximum(floor_z - 281.0, 0.0), 0.0)\n'
            '            frost = float(p.get("frost_floor_k", 0.0))',
        ),
    ),
}


def tune(original: Path, output: Path, variants: list[str]) -> None:
    if original.resolve() == output.resolve():
        raise ValueError("Choose an output path separate from the scored notebook")
    notebook = json.loads(original.read_text(encoding="utf-8"))
    policy = next(cell for cell in notebook["cells"] if cell.get("id") == "sadr-v14")
    source = "".join(policy["source"])
    if sha256(source.encode("utf-8")).hexdigest() not in {SCORED_POLICY_SHA256, OPTIMIZED_POLICY_SHA256}:
        raise ValueError("Use one of the verified scoring versions of the SADR notebook")

    for variant in variants:
        for before, after in VARIANTS[variant]:
            if source.count(before) != 1:
                raise ValueError(f"Unexpected source for {variant}: {before}")
            source = source.replace(before, after)
    compile(source, "sadr-v14", "exec")
    policy["source"] = source.splitlines(keepends=True)
    # Kaggle's download retains cell IDs but can report a pre-IDs schema.
    if any("id" in cell for cell in notebook["cells"]):
        notebook["nbformat_minor"] = max(5, notebook["nbformat_minor"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--variant", required=True, choices=VARIANTS, action="append")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    tune(args.original, args.output, args.variant)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
