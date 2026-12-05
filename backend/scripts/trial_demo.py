"""End-to-end demonstration of the two-version reed-life blind trial.

Run from ``backend/``::

    python -m scripts.trial_demo /tmp/reed-trial-demo

The script uses the public engine API only, prints each protocol step, and
leaves a readable JSON state file plus the input JSON payloads behind.
"""

import json
import os
import sys

from src.domain.trial import TrialError, engine
from src.domain.trial.engine import JUDGED, NO_VERDICT, SEALED
from src.domain.trial.store import Store


def main(root: str) -> int:
    os.makedirs(root, exist_ok=True)
    state_path = os.path.join(root, "state.json")
    store = Store(state_path)

    engine.create_trial(store, "liwan-reed-trial", "aft-v1", "aft-v2")

    # Reeds used while training either version are barred from every blind batch.
    engine.add_reed(store, "tr-001", "loom-a", trained_by=["aft-v1", "aft-v2"])
    engine.add_reed(store, "tr-002", "loom-b", trained_by=["aft-v1"])

    # Primary reeds on two looms, plus pre-arranged same-loom backup order.
    for reed_id in ("r-101", "r-102", "r-103"):
        engine.add_reed(store, reed_id, "loom-a")
    for reed_id in ("r-201", "r-202"):
        engine.add_reed(store, reed_id, "loom-b")
    engine.add_reed(store, "bk-a1", "loom-a", backup=True)
    engine.add_reed(store, "bk-a2", "loom-a", backup=True)
    engine.add_reed(store, "bk-b1", "loom-b", backup=True)

    engine.create_round(store, "shift-01", ["r-101", "r-102", "r-201"])

    def seal(version_id, reed_id, scale):
        engine.seal_prediction(
            store, "shift-01", version_id, reed_id,
            {"distribution": "weibull", "scale": scale, "shape": 2.2},
            at="2026-12-02T06:00:00+00:00",
        )

    # r-102 receives no seal: remediation must swap in bk-a1 in pre-arranged order.
    seal("aft-v1", "r-101", 420.0)
    seal("aft-v2", "r-101", 610.0)
    seal("aft-v1", "r-201", 380.0)
    seal("aft-v2", "r-201", 700.0)

    remediation = engine.remediate(store, "shift-01", at="2026-12-02T07:00:00+00:00")
    print("remediation:", json.dumps(remediation, ensure_ascii=False, indent=2))

    for version_id, scale in (("aft-v1", 400.0), ("aft-v2", 650.0)):
        seal(version_id, "bk-a1", scale)
    view = engine.readback(store, "shift-01")
    assert view["status"] == SEALED, view["status"]

    # Measured hours and burr records are deposited under seal before unblinding.
    outcomes = [
        {"reed_id": "r-101", "hours": 350.0, "burr_found": 1, "burr_record": "first burr at probe"},
        {"reed_id": "bk-a1", "hours": 480.0, "burr_found": 0, "burr_record": None},
        {"reed_id": "r-201", "hours": 290.0, "burr_found": 1, "burr_record": "edge roughness confirmed"},
    ]
    digest = engine.deposit_outcomes(store, "shift-01", outcomes)
    print("sealed outcome sha256:", digest)

    blind_view = engine.readback(store, "shift-01")
    assert blind_view["outcomes_hidden"] and blind_view["outcomes"] is None

    result = engine.unblind(store, "shift-01", at="2026-12-03T08:30:00+00:00")
    print("unblinding:", json.dumps(result, ensure_ascii=False, indent=2))
    assert result["status"] == JUDGED

    final = engine.readback(store, "shift-01")
    print("readback scores:", json.dumps(final["scores"], ensure_ascii=False, indent=2))
    print("replacement reasons:",
          json.dumps([{"reed": c["removed_reed_id"], "reason": c["reason"]}
                      for c in final["replacements"]], ensure_ascii=False))

    # A round on a loom that has no registered backup closes with no verdict,
    # never a false win.  Its outcomes are still unblinded for the record.
    engine.add_reed(store, "r-301", "loom-c")
    engine.create_round(store, "shift-03", ["r-301"])
    no_backup = engine.remediate(store, "shift-03", at="2026-12-03T09:00:00+00:00")
    assert no_backup["status"] == NO_VERDICT, no_backup
    record = engine.unblind(
        store, "shift-03",
        [{"reed_id": "r-301", "hours": 120.0, "burr_found": 0, "burr_record": None}],
        at="2026-12-03T10:00:00+00:00",
    )
    print("no-verdict round:", json.dumps(record, ensure_ascii=False))

    print("summary:", json.dumps(engine.trial_summary(store), ensure_ascii=False, indent=2))
    print("state written to", state_path)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python -m scripts.trial_demo <output-directory>", file=sys.stderr)
        raise SystemExit(2)
    try:
        raise SystemExit(main(sys.argv[1]))
    except TrialError as exc:
        print(f"protocol violation: {exc}", file=sys.stderr)
        raise SystemExit(1)
