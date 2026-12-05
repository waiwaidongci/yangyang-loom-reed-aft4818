"""Command-line interface for the reed-life blind-comparison trial.

Run ``python -m src.domain.trial.cli --help`` from ``backend/``.  Every command
prints one JSON object and exits non-zero with an error object on protocol
violations, so the workflow is scriptable for the two maintenance shifts.
"""

import argparse
import json
import sys

from . import engine
from .errors import TrialError
from .store import Store


def _load_json(path: str):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _emit(payload, code=0):
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return code


def _build_parser():
    parser = argparse.ArgumentParser(
        prog="trial",
        description="两版钢筘寿命模型盲比规程（同批筘、右删失平均 NLL、低者胜）",
    )
    parser.add_argument("--state", required=True, help="trial state JSON file path")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("create-trial", help="create a trial with two model versions")
    p.add_argument("trial_id")
    p.add_argument("version_a")
    p.add_argument("version_b")

    p = sub.add_parser("add-reed", help="register a reed; trained reeds are excluded from blind batches")
    p.add_argument("reed_id")
    p.add_argument("loom")
    p.add_argument("--trained-by", default="", help="comma-separated version ids that trained on this reed")
    p.add_argument("--backup", action="store_true", help="mark as an ordered same-loom backup reed")

    p = sub.add_parser("create-round", help="open a blind round on a shared batch of reed ids")
    p.add_argument("round_id")
    p.add_argument("reeds_json", help="JSON file containing a list of reed ids")

    p = sub.add_parser("seal", help="seal one version's survival parameters for one reed")
    p.add_argument("round_id")
    p.add_argument("version_id")
    p.add_argument("reed_id")
    p.add_argument("params_json", help="JSON file with distribution parameters")
    p.add_argument("--at", dest="at", default=None, help="explicit ISO-8601 seal timestamp")

    p = sub.add_parser("remediate", help="replace unsealed slots with same-loom backup reeds")
    p.add_argument("round_id")
    p.add_argument("--at", dest="at", default=None)

    p = sub.add_parser("deposit-outcomes", help="seal measured hours/burr records before unblinding")
    p.add_argument("round_id")
    p.add_argument("outcomes_json", help="JSON file: list of {reed_id,hours,burr_found,burr_record?}")

    p = sub.add_parser("unblind", help="reveal outcomes and score the round")
    p.add_argument("round_id")
    p.add_argument("--outcomes", dest="outcomes_json", default=None,
                   help="JSON file with outcomes; omit when outcomes were deposited")
    p.add_argument("--at", dest="at", default=None, help="first-unblinding timestamp")

    p = sub.add_parser("readback", help="auditable round view (outcomes redacted while blind)")
    p.add_argument("round_id")

    sub.add_parser("summary", help="trial-wide round summary")
    sub.add_parser("audit", help="full ordered audit trail")
    return parser


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    store = Store(args.state)
    try:
        command = args.command
        if command == "create-trial":
            payload = engine.create_trial(store, args.trial_id, args.version_a, args.version_b)
        elif command == "add-reed":
            trained_by = [part for part in args.trained_by.split(",") if part]
            engine.add_reed(store, args.reed_id, args.loom, trained_by=trained_by, backup=args.backup)
            payload = {"reed_id": args.reed_id, "loom": args.loom, "backup": args.backup}
        elif command == "create-round":
            payload = engine.create_round(store, args.round_id, _load_json(args.reeds_json))
        elif command == "seal":
            payload = engine.seal_prediction(
                store, args.round_id, args.version_id, args.reed_id,
                _load_json(args.params_json), at=args.at,
            )
        elif command == "remediate":
            payload = engine.remediate(store, args.round_id, at=args.at)
        elif command == "deposit-outcomes":
            digest = engine.deposit_outcomes(store, args.round_id, _load_json(args.outcomes_json))
            payload = {"round_id": args.round_id, "sealed_outcomes_sha256": digest}
        elif command == "unblind":
            outcomes = _load_json(args.outcomes_json) if args.outcomes_json else None
            payload = engine.unblind(store, args.round_id, outcomes=outcomes, at=args.at)
        elif command == "readback":
            payload = engine.readback(store, args.round_id)
        elif command == "summary":
            payload = engine.trial_summary(store)
        elif command == "audit":
            payload = {"events": engine.audit_trail(store)}
        else:  # pragma: no cover - argparse already rejects unknown commands
            parser.error(f"Unknown command {command!r}")
            return 2
    except (TrialError, ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        return _emit({"error": type(exc).__name__, "message": str(exc)}, code=1)
    return _emit(payload)


if __name__ == "__main__":
    sys.exit(main())
