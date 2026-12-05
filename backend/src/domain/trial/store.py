"""JSON state persistence with atomic writes and an inter-process file lock."""

import json
import os
import tempfile
from contextlib import contextmanager

try:
    import fcntl  # POSIX only; the deployment target is Linux containers.
except ImportError:  # pragma: no cover
    fcntl = None

from .errors import TrialError

STATE_VERSION = 1


class Store:
    """Owns the trial state file and serialises mutating operations."""

    def __init__(self, path: str):
        self.path = os.path.abspath(path)

    def load(self) -> dict:
        try:
            with open(self.path, encoding="utf-8") as handle:
                state = json.load(handle)
        except FileNotFoundError as exc:
            raise TrialError(f"No trial state at {self.path}; create a trial first.") from exc
        except json.JSONDecodeError as exc:
            raise TrialError(f"Trial state at {self.path} is corrupt: {exc}.") from exc
        if state.get("version") != STATE_VERSION:
            raise TrialError(f"Unsupported state version {state.get('version')!r}.")
        return state

    def write(self, state: dict) -> None:
        directory = os.path.dirname(self.path) or "."
        os.makedirs(directory, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".trial-", suffix=".tmp", dir=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(state, handle, ensure_ascii=False, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.path)
        except BaseException:
            os.unlink(tmp)
            raise

    @contextmanager
    def locked(self):
        """Yield live state inside an exclusive lock; persist on clean exit."""
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        lock_path = self.path + ".lock"
        with open(lock_path, "a+", encoding="utf-8") as lock_handle:
            if fcntl is not None:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            try:
                if not os.path.exists(self.path):
                    raise TrialError(f"No trial state at {self.path}; create a trial first.")
                state = self.load()
                yield state
                self.write(state)
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    @contextmanager
    def new_state(self):
        """Lock guard used while creating the very first state file."""
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        lock_path = self.path + ".lock"
        with open(lock_path, "a+", encoding="utf-8") as lock_handle:
            if fcntl is not None:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            try:
                if os.path.exists(self.path):
                    raise TrialError(f"Trial state already exists at {self.path}.")
                state = {"version": STATE_VERSION, "audit_seq": 0}
                yield state
                self.write(state)
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
