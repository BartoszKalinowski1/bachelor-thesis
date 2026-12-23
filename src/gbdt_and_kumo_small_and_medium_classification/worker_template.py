"""The loop every worker runs. Replace prefetch and run_unit with the project's own.

A units file lists one unit id per line (for example `adult__17`). Each Slurm array task runs
one shard of it (`--shard i/K`); a re-submission skips every unit that already has a result.
"""
import argparse
import json
import time
import traceback
from pathlib import Path

RESULTS = Path("results")


def prefetch(units: list[str]) -> None:
    """Download everything the units share (datasets, model weights), once, before the array.

    Downloads only. On Topola run it on the login node (`--prefetch-only`); on Rysy the
    environment-build job runs it. CPU-heavy preparation belongs in a job of its own.
    """


def run_unit(unit: str) -> dict:
    """Do one unit's work and return its result as plain data."""
    raise NotImplementedError


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--units-file", required=True)
    p.add_argument("--prefetch-only", action="store_true")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--budget-minutes", type=float, default=60)
    p.add_argument("--log", default="log.jsonl")
    a = p.parse_args()
    units = [u.strip() for u in open(a.units_file) if u.strip()]
    if a.prefetch_only:
        prefetch(units)
        return 0
    i, k = (int(v) for v in a.shard.split("/"))
    start = time.monotonic()
    RESULTS.mkdir(exist_ok=True)
    log = open(a.log, "a")

    def emit(row: dict) -> None:
        line = json.dumps(row)
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    for n, unit in enumerate(units):
        if n % k != i:
            continue
        target = RESULTS / f"{unit}.json"
        if target.exists():                          # done by this or an earlier submission
            continue
        if (time.monotonic() - start) / 60 > a.budget_minutes:
            emit({"status": "budget_used", "minutes": round((time.monotonic() - start) / 60, 1)})
            return 0
        t0 = time.perf_counter()
        try:
            result = run_unit(unit)
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(result))
            tmp.replace(target)                      # never leave a half-written result
            emit({"unit": unit, "status": "ok", "seconds": round(time.perf_counter() - t0, 1)})
        except Exception as exc:                     # one unit's failure must not end the worker
            emit({"unit": unit, "status": "failed", "seconds": round(time.perf_counter() - t0, 1),
                  "error": repr(exc)[:300], "trace": traceback.format_exc()[-600:]})
    emit({"status": "done", "minutes": round((time.monotonic() - start) / 60, 1)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
