"""Run trusted implementations (references, correct variants, mutants) on argument lists, in a child process.

Only code this package generated is ever executed. A model's output is data: arguments and expected values.
The child bounds every call with a timer, so a mutant that loops forever is recorded as a timeout, and the
parent bounds the whole child, so nothing it runs can hang the caller.

Run as a script, this file is the child: it reads one JSON request on stdin and writes one JSON reply.
"""

from __future__ import annotations

import copy
import json
import os
import resource
import signal
import subprocess
import sys

_CHILD = os.path.abspath(__file__)


class SandboxError(RuntimeError):
    """The machinery failed, not an implementation: a score cannot be given, so the caller retries or stops."""


def run(entry: str, sources: list[str], calls: list[list], per_call_s: float = 0.5, mem_mb: int = 1024) -> list:
    """Return, for each source, one result per call: {"ok": value}, {"raise": name}, {"timeout": 1} or
    {"error": reason} for a source that failed to load."""
    if not sources:
        return []
    request = json.dumps(
        {"entry": entry, "sources": sources, "calls": calls, "per_call_s": per_call_s, "mem_mb": mem_mb}
    )
    budget = 10 + per_call_s * len(sources) * max(1, len(calls))
    try:
        # Isolated as -I would be (no user site, no site, no script dir on sys.path, a clean environment), but
        # with the hash seed fixed: -I ignores PYTHONHASHSEED, and set order must not differ between runs.
        done = subprocess.run(
            [sys.executable, "-s", "-S", "-P", _CHILD],
            input=request,
            capture_output=True,
            text=True,
            timeout=budget,
            env={"PYTHONHASHSEED": "0"},
        )
    except subprocess.TimeoutExpired as exc:
        raise SandboxError(f"the child outlived its {budget:.0f}s budget") from exc
    if done.returncode != 0 or not done.stdout:
        raise SandboxError(f"the child failed (exit {done.returncode}): {done.stderr[-500:]}")
    return json.loads(done.stdout)


def _child() -> None:
    class _Timeout(BaseException):  # BaseException: an implementation's `except Exception` cannot swallow it
        pass

    def _alarm(_signum, _frame):
        raise _Timeout()

    request = json.load(sys.stdin)
    try:
        limit = request["mem_mb"] << 20
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    except (ValueError, OSError, AttributeError):
        pass  # macOS does not enforce RLIMIT_AS; the per-call timer still bounds every call
    sys.setrecursionlimit(5000)
    signal.signal(signal.SIGALRM, _alarm)

    def norm(value):
        if isinstance(value, tuple | list):
            return [norm(v) for v in value]
        if isinstance(value, dict):
            return {str(k): norm(v) for k, v in value.items()}
        if isinstance(value, float):
            return round(value, 9)
        if value is None or isinstance(value, bool | int | str):
            return value
        return repr(value)

    replies = []
    for source in request["sources"]:
        namespace: dict = {}
        try:
            exec(compile(source, "<impl>", "exec"), namespace)  # noqa: S102 - our own generated source
            fn = namespace[request["entry"]]
        except Exception as exc:  # noqa: BLE001
            replies.append([{"error": "load:" + type(exc).__name__}] * len(request["calls"]))
            continue
        results = []
        for args in request["calls"]:
            result = None
            try:
                signal.setitimer(signal.ITIMER_REAL, request["per_call_s"])
                try:
                    result = {"ok": norm(fn(*copy.deepcopy(args)))}
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
            except _Timeout:  # also when the timer fires after the call returned: the result already made stands
                result = result or {"timeout": 1}
            except RecursionError:
                result = {"raise": "RecursionError"}
            except MemoryError:
                result = {"raise": "MemoryError"}
            except Exception as exc:  # noqa: BLE001
                result = {"raise": type(exc).__name__}
            results.append(result)
        replies.append(results)
    json.dump(replies, sys.stdout)


if __name__ == "__main__":
    _child()
