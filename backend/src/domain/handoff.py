"""Prioritize reeds with likely upcoming burrs while retaining manual probes."""

from collections import Counter


def plan(records, capacity: int) -> dict:
    routine = sorted(
        (row for row in records if not row["review"]),
        key=lambda row: (-row["conditional_burr_probability"], row["needs_by_hours"], row["id"]),
    )
    items = routine[:capacity]
    return {
        "capacity_unit": "reed_probe_slots", "items": items,
        "checks_by_loom": dict(sorted(Counter(row["loom"] for row in items).items())),
        "pending_probe_ids": [row["id"] for row in routine[capacity:]],
        "manual_baseline_ids": sorted(row["id"] for row in records if row["review"]),
    }
