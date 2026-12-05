"""Synthetic exact first-burr observations, censoring, and currently active reeds."""

import numpy as np


def sample_rows():
    rng = np.random.default_rng(33711)
    rows = []
    for i in range(180):
        density = round(float(rng.uniform(12, 36)), 1)
        abrasive = round(float(rng.uniform(5, 78)), 1)
        rate = round(float(rng.uniform(25, 76)), 1)
        life_scale = np.exp(6.75 - .029 * (density - 23) - .019 * (abrasive - 35) - .019 * (rate - 45))
        event_at = float(life_scale * rng.weibull(2.5))
        end_at = float(rng.uniform(275, 1000))
        archive = i < 150
        if i in (153, 171):
            density = 51.0
        elapsed = min(event_at, end_at) if archive else float(rng.uniform(95, 430))
        rows.append({
            "id": f"reed-{i + 1:03d}", "loom": ("warp-a", "warp-b", "warp-c", "warp-d")[i % 4],
            "density_teeth_cm": density, "abrasive_yarn_pct": abrasive, "beatups_per_minute": rate,
            "run_hours": round(max(0.1, elapsed), 2), "needs_by_hours": float(rng.integers(1, 81)),
            "study_record": int(archive), "burr_found": int(archive and event_at <= end_at),
        })
    return rows
