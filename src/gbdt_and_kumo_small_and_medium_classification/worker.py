"""Worker: liczy jednostki Kumo i GBDT (szkielet z worker_template.py)."""
import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

RESULTS = Path("results")


# Jednostki: kumo__<small|medium>__<seed> albo gbdt__<model>__<seed>
KUMO = {"small": ("Kumo Tabular (small)", 2000), "medium": ("Kumo Tabular (medium, est=8)", 1000)}
KUMO_EST = 8


def load_kumo(size, device):
    import sdm
    cls = getattr(sdm, "KumoTabular", None)
    if cls is None:
        from sdm.models import KumoTabular as cls
    return cls(task=C.TASK, size=size, device=device)


def prefetch(units: list[str]) -> None:
    """Pobiera wagi Kumo (tylko pobranie i wczytanie, bez obliczeń)."""
    for size in sorted({u.split("__")[1] for u in units if u.startswith("kumo__")}):
        load_kumo(size, "cpu")
        print("Wagi gotowe:", size, flush=True)


def record(family, model, variant, regime, mode, seed, ctype, level, train_s, pred_s, params, metrics):
    return {"Dataset": C.DATASET, "Split": C.SPLIT, "Family": family, "Model": model, "Variant": variant,
            "Regime": regime, "Tuning_Mode": mode, "Corrupt_Val": False, "Seed": seed,
            "Data_State": "dirty" if level else "clean", "Corruption": ctype, "Level": level,
            "Train_Time_Sec": round(train_s, 2), "Pred_Time_Sec": round(pred_s, 4),
            "Best_Params": json.dumps(params), **metrics}


def variants():
    yield "clean", 0.0
    for ctype in C.CORRUPTION_TYPES:
        for lvl in C.CORRUPTION_LEVELS:
            yield ctype, lvl


def eval_kumo(kumo_mdl, X_ctx_in, y_ctx_in, seed, chunk):
    import gc, torch, sdm
    device = "cuda"
    d_ctx = X_ctx_in.reset_index(drop=True).copy()
    d_ctx["target"] = np.asarray(y_ctx_in)
    d_te = C.X_test.reset_index(drop=True).copy()
    d_te["target"] = np.asarray(C.y_test)
    df_both = pd.concat([d_ctx, d_te], ignore_index=True)

    for c in C.NUMERIC_FEATURES:
        if c in df_both.columns:
            df_both[c] = pd.to_numeric(df_both[c], errors="coerce").astype("float32")
    if not C.IS_CLF:
        df_both["target"] = pd.to_numeric(df_both["target"], errors="coerce").astype("float32")

    overrides = {c: "categorical" for c in C.features if str(c).startswith("cat_")}
    if C.IS_CLF:
        overrides["target"] = "categorical"

    stypes = sdm.infer_stypes(df_both, overrides=overrides)
    table = sdm.TableTensor.from_pandas(df=df_both, stypes=stypes, device=device)
    ctx_tab, qry_tab = table[:len(d_ctx)], table[len(d_ctx):]

    t0 = time.time()
    outs = []
    with torch.no_grad():
        for xq in qry_tab.drop_columns("target").split(chunk):
            kw = dict(
                x_context=ctx_tab.drop_columns("target"),
                y_context=ctx_tab["target"],
                x_query=xq,
                generator=torch.Generator(device=device).manual_seed(int(seed)),
            )
            kw["num_estimators"] = KUMO_EST
            outs.append(kumo_mdl(**kw))
    elapsed = time.time() - t0

    if C.IS_CLF:
        probs = pd.concat([o.to_pandas() for o in outs], ignore_index=True)
        probs.columns = probs.columns.astype(str)
        metrics = C.calc_test_metrics(probs["1"].to_numpy())
    else:
        def _get_q(qn):
            return np.concatenate([o[qn].numerical.squeeze(-1).cpu().numpy() for o in outs])
        pred = _get_q("q500")
        lo = hi = None
        try:
            lo, hi = _get_q("q050"), _get_q("q950")
        except Exception:
            pass
        metrics = C.calc_test_metrics(pred, lo, hi)

    del table, ctx_tab, qry_tab, outs
    if device == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return metrics, elapsed


def run_kumo(size, seed):
    import torch
    assert torch.cuda.is_available(), "Kumo wymaga GPU"
    label, chunk = KUMO[size]
    model, rows = load_kumo(size, "cuda"), []
    for ctype, lvl in variants():
        X, y = C.corrupt_data(C.X_ctx, C.y_ctx, ctype, lvl, seed)   # level 0 = czysta kopia
        metrics, sec = eval_kumo(model, X, y, seed, chunk)
        rows.append(record("Foundation", label, "zero_shot", "context_only", "zero_shot",
                           seed, ctype, lvl, 0.0, sec, {}, metrics))
        print(label, seed, ctype, lvl, metrics, flush=True)
    return rows


def run_gbdt(name, seed):
    rows, val = [], (C.X_val_clean, C.y_val_clean)

    def add(mdl, variant, mode, ctype, lvl, train_s, params):
        t = time.time()
        pred = C.predict_gbdt(mdl)
        sec = time.time() - t
        metrics = C.calc_test_metrics(pred)
        rows.append(record("GBDT", name, variant, "context_only", mode,
                           seed, ctype, lvl, train_s, sec, params, metrics))
        print(name, seed, variant, ctype, lvl, metrics, flush=True)

    t = time.time()
    mdl = C.fit_gbdt(name, {}, C.X_ctx, C.y_ctx, *val, seed, untuned_default=True)
    add(mdl, "untuned", "default", "clean", 0.0, time.time() - t, {})
    best, params, sec, _ = C.tune_gbdt(name, C.X_ctx, C.y_ctx, *val, seed=seed,
                                       n_trials=C.N_TRIALS_CLEAN, timeout_sec=None)
    add(best, "tuned", C.GBDT_TUNING_MODE, "clean", 0.0, sec, params)
    for ctype, lvl in list(variants())[1:]:
        X, y = C.corrupt_data(C.X_ctx, C.y_ctx, ctype, lvl, seed)
        t = time.time()
        mdl = C.fit_gbdt(name, params, X, y, *val, seed)
        add(mdl, "tuned", C.GBDT_TUNING_MODE, ctype, lvl, time.time() - t, params)
    return rows


def run_unit(unit: str) -> dict:
    kind, name, seed = unit.split("__")
    C.load_prepared()
    fn = run_kumo if kind == "kumo" else run_gbdt
    return {"records": fn(name, int(seed))}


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
