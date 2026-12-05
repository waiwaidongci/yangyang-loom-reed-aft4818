"""Blind-comparison protocol engine for two reed-life model versions.

Rule mapping (see README「两版寿命模型盲比」):

* 同批筘盲比            -> every round scores both versions on one shared reed set.
* 含右删失的平均 NLL    -> exact events use density, censored reeds use survival.
* 低者胜，平分并列      -> compare means with an exact-tie tolerance.
* 避开训练用筘          -> reeds tagged ``trained_by`` any version are never eligible.
* 揭盲前藏住时数/毛刺   -> readback redacts outcomes until the round is unblinded.
* 封存与首次揭盲并发    -> seals stamped at or before the unblinding time stay valid.
* 没封齐换同机台备用筘  -> remediation walks each loom's ordered backup list.
* 凑不齐就不判胜        -> the round closes as ``no_verdict``.
* 中断再恢复            -> all state is persisted; reed ids and seals are frozen on unblinding.
"""

import hashlib
import json
from copy import deepcopy

from .distributions import nll as nll_point
from .distributions import validate_params
from .errors import TrialError
from .store import Store
from .validation import check_id, check_outcome, now_utc, parse_time

# Round lifecycle states.
PLANNED = "planned"          # reeds assigned, awaiting sealed predictions
SEALED = "sealed"            # every reed sealed by both versions, not yet unblinded
JUDGED = "judged"            # unblinded and scored; a winner or a draw
NO_VERDICT = "no_verdict"    # unblinded without a complete comparable batch
OPEN_STATES = (PLANNED, SEALED)
TERMINAL_STATES = (JUDGED, NO_VERDICT)

TIE_REL_TOL = 1e-12
TIE_ABS_TOL = 1e-12


def _audit(state, event: str, **details) -> None:
    state["audit_seq"] += 1
    state.setdefault("audit", []).append(
        {"seq": state["audit_seq"], "at": now_utc().isoformat(), "event": event, "details": details}
    )


def _get_round(state, round_id: str) -> dict:
    for round_item in state["rounds"]:
        if round_item["id"] == round_id:
            return round_item
    raise TrialError(f"Round {round_id!r} does not exist.")


def _get_reed(state, reed_id: str) -> dict:
    for reed in state["reeds"]:
        if reed["id"] == reed_id:
            return reed
    raise TrialError(f"Reed {reed_id!r} is not registered.")


def _version_ids(state) -> list:
    return [version["id"] for version in state["versions"]]


def _round_missing(round_item: dict, versions: list) -> list:
    """Reed ids with at least one missing seal, deduplicated in batch order."""
    sealed = {(entry["reed_id"], entry["version_id"]) for entry in round_item["seals"]}
    return [
        reed_id
        for reed_id in dict.fromkeys(round_item["reed_ids"])
        if any((reed_id, version_id) not in sealed for version_id in versions)
    ]


def _missing_detail(round_item: dict, versions: list) -> list:
    sealed = {(entry["reed_id"], entry["version_id"]) for entry in round_item["seals"]}
    return [
        {"reed_id": reed_id,
         "missing_versions": [v for v in versions if (reed_id, v) not in sealed]}
        for reed_id in _round_missing(round_item, versions)
    ]


def _is_eligible(state, reed: dict, used_in_round: set) -> bool:
    if reed["id"] in used_in_round:
        return False
    if reed["trained_by"]:
        return False
    return True


def _same_loom_backups(state, loom: str, used_in_round: set):
    """Pre-arranged backup order: only reeds on this loom's backup list.

    Rank comes from the registered ``backup_order``; the reed id is a stable
    tie-break.  Reeds already in the batch, previously removed, or used in
    training are never offered as replacements.
    """
    rank = {reed_id: index for index, reed_id in enumerate(state["backup_order"].get(loom, []))}
    candidates = [
        reed
        for reed in state["reeds"]
        if reed["loom"] == loom
        and reed["id"] in rank
        and _is_eligible(state, reed, used_in_round)
    ]
    return sorted(candidates, key=lambda reed: (rank[reed["id"]], reed["id"]))


def _sealed_complete(round_item: dict, versions: list) -> bool:
    return not _round_missing(round_item, versions)


def _canonical_json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _fingerprint(value) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


# --------------------------------------------------------------------------- #
# Trial setup
# --------------------------------------------------------------------------- #

def create_trial(store: Store, trial_id: str, version_a: str, version_b: str) -> dict:
    check_id("trial_id", trial_id)
    check_id("version_a", version_a)
    check_id("version_b", version_b)
    if version_a == version_b:
        raise TrialError("The two model versions must have distinct ids.")
    with store.new_state() as state:
        state.update(
            {
                "trial_id": trial_id,
                "versions": [{"id": version_a}, {"id": version_b}],
                "reeds": [],
                "backup_order": {},
                "rounds": [],
            }
        )
        _audit(state, "trial_created", trial_id=trial_id, versions=[version_a, version_b])
        return {"trial_id": trial_id, "state_path": store.path}


def add_version(store: Store, version_id: str) -> None:
    check_id("version_id", version_id)
    with store.locked() as state:
        if version_id in _version_ids(state):
            raise TrialError(f"Version {version_id!r} is already registered.")
        if len(state["versions"]) >= 2:
            raise TrialError("A blind trial compares exactly two versions.")
        state["versions"].append({"id": version_id})
        _audit(state, "version_added", version_id=version_id)


def add_reed(store: Store, reed_id: str, loom: str, trained_by=None, backup=False) -> None:
    check_id("reed_id", reed_id)
    check_id("loom", loom)
    trained_by = list(trained_by or [])
    for version_id in trained_by:
        check_id("trained_by", version_id)
    with store.locked() as state:
        known_versions = set(_version_ids(state))
        unknown = [version_id for version_id in trained_by if version_id not in known_versions]
        if unknown:
            raise TrialError(f"Unknown model versions in trained_by: {unknown}.")
        if any(reed["id"] == reed_id for reed in state["reeds"]):
            raise TrialError(f"Reed {reed_id!r} is already registered.")
        state["reeds"].append(
            {
                "id": reed_id,
                "loom": loom,
                "trained_by": sorted(set(trained_by)),
                "backup": bool(backup),
            }
        )
        if backup:
            order = state["backup_order"].setdefault(loom, [])
            if reed_id not in order:
                order.append(reed_id)
        _audit(
            state,
            "reed_added",
            reed_id=reed_id,
            loom=loom,
            trained_by=sorted(set(trained_by)),
            backup=bool(backup),
        )


def create_round(store: Store, round_id: str, reed_ids: list) -> dict:
    for reed_id in reed_ids:
        check_id("reed_id", reed_id)
    if len(reed_ids) != len(set(reed_ids)):
        raise TrialError("A round cannot list the same reed twice.")
    with store.locked() as state:
        if any(round_item["id"] == round_id for round_item in state["rounds"]):
            raise TrialError(f"Round {round_id!r} already exists.")
        unknown = [reed_id for reed_id in reed_ids if not any(reed["id"] == reed_id for reed in state["reeds"])]
        if unknown:
            raise TrialError(f"Unknown reeds: {unknown}.")
        blocked = []
        for reed_id in reed_ids:
            reed = _get_reed(state, reed_id)
            if reed["trained_by"]:
                blocked.append({"reed_id": reed_id, "trained_by": reed["trained_by"]})
        if blocked:
            raise TrialError(f"Reeds used in training may not enter a blind batch: {blocked}.")
        round_item = {
            "id": round_id,
            "status": PLANNED,
            "reed_ids": list(reed_ids),
            "seals": [],
            "superseded_seals": [],
            "replacements": [],
            "removed_reed_ids": [],
            "sealed_outcomes": None,
            "outcomes": None,
            "unblinded_at": None,
            "scores": None,
            "winner": None,
            "no_verdict_reason": None,
        }
        state["rounds"].append(round_item)
        _audit(state, "round_created", round_id=round_id, reed_ids=list(reed_ids))
        return {"round_id": round_id, "reed_ids": list(reed_ids)}


# --------------------------------------------------------------------------- #
# Sealing predictions
# --------------------------------------------------------------------------- #

def seal_prediction(store: Store, round_id: str, version_id: str, reed_id: str,
                    params: dict, at=None) -> dict:
    check_id("round_id", round_id)
    check_id("version_id", version_id)
    check_id("reed_id", reed_id)
    normalised = validate_params(params)
    stamped = parse_time(at) if at is not None else now_utc()
    with store.locked() as state:
        round_item = _get_round(state, round_id)
        if round_item["status"] not in OPEN_STATES:
            raise TrialError(f"Round {round_id!r} is {round_item['status']}; predictions are frozen.")
        if version_id not in _version_ids(state):
            raise TrialError(f"Unknown model version {version_id!r}.")
        if reed_id not in round_item["reed_ids"]:
            raise TrialError(
                f"Reed {reed_id!r} is not in the current blind batch of round {round_id!r}."
            )
        existing = next(
            (entry for entry in round_item["seals"]
             if entry["reed_id"] == reed_id and entry["version_id"] == version_id),
            None,
        )
        if existing is not None:
            round_item["superseded_seals"].append(deepcopy(existing))
            round_item["seals"].remove(existing)
        round_item["seals"].append(
            {
                "reed_id": reed_id,
                "version_id": version_id,
                "params": normalised,
                "sealed_at": stamped.isoformat(),
            }
        )
        if _sealed_complete(round_item, _version_ids(state)):
            round_item["status"] = SEALED
        action = "prediction_resealed" if existing is not None else "prediction_sealed"
        _audit(state, action, round_id=round_id, version_id=version_id, reed_id=reed_id,
               sealed_at=stamped.isoformat())
        return {"round_id": round_id, "status": round_item["status"], "missing": _round_missing(
            round_item, _version_ids(state))}


# --------------------------------------------------------------------------- #
# Remediation: same-loom backup reeds in pre-arranged order
# --------------------------------------------------------------------------- #

def remediate(store: Store, round_id: str, at=None) -> dict:
    check_id("round_id", round_id)
    stamped = parse_time(at) if at is not None else now_utc()
    with store.locked() as state:
        round_item = _get_round(state, round_id)
        if round_item["status"] not in OPEN_STATES:
            raise TrialError(f"Round {round_id!r} is {round_item['status']}; no remediation allowed.")
        versions = _version_ids(state)
        missing = _round_missing(round_item, versions)
        if not missing:
            return {"round_id": round_id, "status": round_item["status"], "replacements": [],
                    "no_verdict_reason": None}

        used = set(round_item["reed_ids"])
        changes = []
        for slot_reed_id in missing:  # one replacement per reed slot
            slot_reed = _get_reed(state, slot_reed_id)
            excluded = used | set(round_item["removed_reed_ids"])
            backups = _same_loom_backups(state, slot_reed["loom"], excluded)
            if not backups:
                round_item["status"] = NO_VERDICT
                round_item["no_verdict_reason"] = (
                    f"no eligible backup reed on loom {slot_reed['loom']!r} to replace {slot_reed_id!r}"
                )
                _audit(state, "round_no_verdict", round_id=round_id,
                       reason=round_item["no_verdict_reason"], at=stamped.isoformat())
                return {
                    "round_id": round_id,
                    "status": NO_VERDICT,
                    "replacements": changes,
                    "no_verdict_reason": round_item["no_verdict_reason"],
                }
            replacement = backups[0]
            dropped_seals = [
                deepcopy(entry) for entry in round_item["seals"] if entry["reed_id"] == slot_reed_id
            ]
            round_item["seals"] = [
                entry for entry in round_item["seals"] if entry["reed_id"] != slot_reed_id
            ]
            round_item["reed_ids"] = [
                replacement["id"] if reed_id == slot_reed_id else reed_id
                for reed_id in round_item["reed_ids"]
            ]
            round_item["removed_reed_ids"].append(slot_reed_id)
            used.add(replacement["id"])
            change = {
                "at": stamped.isoformat(),
                "loom": slot_reed["loom"],
                "removed_reed_id": slot_reed_id,
                "replacement_reed_id": replacement["id"],
                "reason": "both versions must be sealed on the shared batch; a seal was missing",
                "dropped_seals": dropped_seals,
            }
            round_item["replacements"].append(change)
            changes.append(change)
            _audit(state, "reed_replaced", round_id=round_id, **{
                key: value for key, value in change.items() if key != "at"
            }, at=stamped.isoformat())

        round_item["status"] = SEALED if _sealed_complete(round_item, versions) else PLANNED
        return {"round_id": round_id, "status": round_item["status"], "replacements": changes,
                "no_verdict_reason": None}


# --------------------------------------------------------------------------- #
# Sealing measured outcomes before the first unblinding
# --------------------------------------------------------------------------- #

def deposit_outcomes(store: Store, round_id: str, outcomes) -> str:
    check_id("round_id", round_id)
    if not isinstance(outcomes, list) or not outcomes:
        raise TrialError("Outcomes must be a non-empty list.")
    normalised = []
    for item in outcomes:
        check_id("outcome_reed_id", item["reed_id"])
        normalised.append({"reed_id": item["reed_id"], **check_outcome(item)})
    with store.locked() as state:
        round_item = _get_round(state, round_id)
        if round_item["status"] not in OPEN_STATES:
            raise TrialError(f"Round {round_id!r} is already unblinded.")
        ids = [item["reed_id"] for item in normalised]
        if len(ids) != len(set(ids)):
            raise TrialError("Duplicate reed ids in deposited outcomes.")
        unknown = [reed_id for reed_id in ids if reed_id not in round_item["reed_ids"]]
        if unknown:
            raise TrialError(f"Deposited outcomes reference reeds outside this round: {unknown}.")
        missing = [reed_id for reed_id in round_item["reed_ids"] if reed_id not in ids]
        if missing:
            raise TrialError(f"Deposited outcomes must cover every reed; missing: {missing}.")
        payload = sorted(normalised, key=lambda item: item["reed_id"])
        digest = _fingerprint(payload)
        round_item["sealed_outcomes"] = {
            "sha256": digest,
            "outcomes": payload,
            "deposited_at": now_utc().isoformat(),
        }
        _audit(state, "outcomes_deposited", round_id=round_id, sha256=digest)
        return digest


# --------------------------------------------------------------------------- #
# Scoring and unblinding
# --------------------------------------------------------------------------- #

def _score_round(round_item: dict, versions: list) -> dict:
    outcomes = {item["reed_id"]: item for item in round_item["outcomes"]}
    per_reed = []
    totals = {version_id: 0.0 for version_id in versions}
    for reed_id in round_item["reed_ids"]:
        observed = outcomes[reed_id]
        row = {"reed_id": reed_id, "hours": observed["hours"], "burr_found": observed["burr_found"]}
        for version_id in versions:
            seal = next(
                entry for entry in round_item["seals"]
                if entry["reed_id"] == reed_id and entry["version_id"] == version_id
            )
            value = nll_point(seal["params"], observed["hours"], observed["burr_found"])
            totals[version_id] += value
            row[f"{version_id}_nll"] = value
        per_reed.append(row)
    n = len(round_item["reed_ids"])
    means = {version_id: totals[version_id] / n for version_id in versions}
    a, b = versions
    delta = means[a] - means[b]
    if abs(delta) <= max(TIE_ABS_TOL, TIE_REL_TOL * max(abs(means[a]), abs(means[b]))):
        winner = None
        decision = "draw"
    elif means[a] < means[b]:
        winner, decision = a, "lower_mean_nll"
    else:
        winner, decision = b, "lower_mean_nll"
    return {
        "mean_nll": means,
        "per_reed": per_reed,
        "reed_count": n,
        "decision": decision,
        "winner": winner,
        "tie_tolerance": {"rel": TIE_REL_TOL, "abs": TIE_ABS_TOL},
    }


def _resolve_outcomes(round_item: dict, outcomes):
    if round_item["sealed_outcomes"] is not None:
        if outcomes is not None:
            raise TrialError("Outcomes were pre-sealed; unblind without passing a second copy.")
        return deepcopy(round_item["sealed_outcomes"]["outcomes"]), "sealed_deposit"
    if outcomes is None:
        raise TrialError("Provide outcomes at unblinding time (or deposit them beforehand).")
    if not isinstance(outcomes, list) or not outcomes:
        raise TrialError("Outcomes must be a non-empty list.")
    observed = []
    for item in outcomes:
        check_id("outcome_reed_id", item["reed_id"])
        observed.append({"reed_id": item["reed_id"], **check_outcome(item)})
    ids = [item["reed_id"] for item in observed]
    if len(ids) != len(set(ids)):
        raise TrialError("Duplicate reed ids in outcomes.")
    if set(ids) != set(round_item["reed_ids"]):
        raise TrialError("Unblinding outcomes must cover exactly the current reed set.")
    return sorted(observed, key=lambda item: item["reed_id"]), "unblinding_input"


def unblind(store: Store, round_id: str, outcomes=None, at=None) -> dict:
    check_id("round_id", round_id)
    stamped = parse_time(at) if at is not None else now_utc()
    with store.locked() as state:
        round_item = _get_round(state, round_id)
        if round_item["status"] == JUDGED:
            raise TrialError(f"Round {round_id!r} is already judged.")
        if round_item.get("outcomes") is not None and round_item["status"] == NO_VERDICT:
            raise TrialError(f"Round {round_id!r} was already unblinded without a verdict.")
        versions = _version_ids(state)
        observed, source = _resolve_outcomes(round_item, outcomes)

        # A no_verdict round never had a complete comparable batch: outcomes are
        # revealed for the record, but no scoring or winner is produced.
        if round_item["status"] == NO_VERDICT:
            round_item["outcomes"] = observed
            round_item["unblinded_at"] = stamped.isoformat()
            reason = round_item["no_verdict_reason"]
            _audit(state, "round_unblinded_no_verdict", round_id=round_id, at=stamped.isoformat(),
                   outcome_source=source, reason=reason)
            return {"round_id": round_id, "status": NO_VERDICT,
                    "no_verdict_reason": reason, "outcome_source": source}

        missing = _round_missing(round_item, versions)
        if missing:
            raise TrialError(
                f"Run remediation before unblinding; seals missing for {sorted(set(missing))}."
            )
        # Concurrent sealing is allowed: every seal must be stamped at or before
        # the first unblinding time.  Seals arriving later break the blind rule.
        late = [
            entry["reed_id"]
            for entry in round_item["seals"]
            if parse_time(entry["sealed_at"]) > stamped
        ]
        if late:
            raise TrialError(
                f"Seals stamped after the unblinding time are not blind: {sorted(set(late))}."
            )

        round_item["outcomes"] = observed
        round_item["unblinded_at"] = stamped.isoformat()
        round_item["scores"] = _score_round(round_item, versions)
        round_item["winner"] = round_item["scores"]["winner"]
        round_item["status"] = JUDGED
        _audit(
            state,
            "round_unblinded_judged",
            round_id=round_id,
            at=stamped.isoformat(),
            outcome_source=source,
            mean_nll=round_item["scores"]["mean_nll"],
            winner=round_item["winner"],
            decision=round_item["scores"]["decision"],
        )
        return {
            "round_id": round_id,
            "status": JUDGED,
            "winner": round_item["winner"],
            "mean_nll": round_item["scores"]["mean_nll"],
        }


# --------------------------------------------------------------------------- #
# Readback: scores and replacement reasons are auditable, outcomes stay hidden
# --------------------------------------------------------------------------- #

def readback(store: Store, round_id: str) -> dict:
    check_id("round_id", round_id)
    state = store.load()
    round_item = _get_round(state, round_id)
    versions = _version_ids(state)
    is_open = round_item["status"] in OPEN_STATES
    sealed_count = len(round_item["seals"])

    view = {
        "round_id": round_item["id"],
        "status": round_item["status"],
        "versions": versions,
        "reed_ids": list(round_item["reed_ids"]),
        "sealed_count": sealed_count,
        "expected_seals": len(round_item["reed_ids"]) * len(versions),
        "missing_seals": _missing_detail(round_item, versions),
        "sealed_prediction_params": [
            {
                "reed_id": entry["reed_id"],
                "version_id": entry["version_id"],
                "params": entry["params"],
                "sealed_at": entry["sealed_at"],
            }
            for entry in sorted(round_item["seals"], key=lambda e: (e["reed_id"], e["version_id"]))
        ],
        "superseded_seal_count": len(round_item["superseded_seals"]),
        "replacements": deepcopy(round_item["replacements"]),
        "no_verdict_reason": round_item["no_verdict_reason"],
        "outcomes_sealed_before_unblinding": round_item["sealed_outcomes"] is not None,
        "outcomes_hidden": is_open,
    }
    if is_open:
        # Measured hours and burr records are locked away until the first unblinding.
        view["outcomes"] = None
        view["scores"] = None
        view["winner"] = None
        view["unblinded_at"] = None
        if round_item["sealed_outcomes"] is not None:
            view["sealed_outcomes_sha256"] = round_item["sealed_outcomes"]["sha256"]
            view["sealed_outcomes_deposited_at"] = round_item["sealed_outcomes"]["deposited_at"]
    else:
        view["outcomes"] = deepcopy(round_item["outcomes"])
        view["scores"] = deepcopy(round_item["scores"])
        view["winner"] = round_item["winner"]
        view["unblinded_at"] = round_item["unblinded_at"]
    return view


def trial_summary(store: Store) -> dict:
    state = store.load()
    rounds = []
    for round_item in state["rounds"]:
        rounds.append(
            {
                "round_id": round_item["id"],
                "status": round_item["status"],
                "reed_count": len(round_item["reed_ids"]),
                "winner": round_item["winner"],
                "mean_nll": None if round_item["scores"] is None else round_item["scores"]["mean_nll"],
                "no_verdict_reason": round_item["no_verdict_reason"],
            }
        )
    return {
        "trial_id": state["trial_id"],
        "versions": _version_ids(state),
        "reed_count": len(state["reeds"]),
        "rounds": rounds,
    }


def audit_trail(store: Store) -> list:
    return deepcopy(store.load()["audit"])
