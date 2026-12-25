"""Worker for Kumo Tabular ablation (size x num_estimators) on Rysy GPU."""
import argparse
import gc
import importlib
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error

TASK = "regression"
SPLIT = "default"
KUMO_CHUNKS = (1000, 500, 250)

PREPARED_ROOT = Path("inputs") / "prepared"
RESULTS = Path("results")

_DATA_CACHE: dict[str, tuple] = {}
_MODEL_CACHE: dict[str, object] = {"key": None, "model": None}


def _import_sdm():
    import sdm
    return sdm


def _get_kumo_cls(sdm_mod):
    cls = getattr(sdm_mod, "KumoTabular", None)
    if cls is None:
        cls = getattr(importlib.import_module("sdm.models"), "KumoTabular")
    return cls


def prefetch(units: list[str]) -> None:
    """Download model weights for all Kumo sizes present in units.txt."""
    sizes = sorted({u.split("__")[1] for u in units if len(u.split("__")) == 6})
    if not sizes:
        sizes = ["medium", "large"]

    sdm_mod = _import_sdm()
    KumoCls = _get_kumo_cls(sdm_mod)
    for sz in sizes:
        print(f"[prefetch] Pobieranie wag KumoTabular (size={sz})...", flush=True)
        mdl = KumoCls(task=TASK, size=sz, device="cpu")
        del mdl
        gc.collect()

    datasets = sorted({u.split("__")[0] for u in units if len(u.split("__")) == 6})
    for ds in datasets:
        p = PREPARED_ROOT / ds / "X_ctx.parquet"
        if not p.exists():
            print(f"[UWAGA] Brak przygotowanych danych: {p} — prześlij je przez rsync przed sbatch.", flush=True)


def _load_prepared(dataset: str):
    if dataset not in _DATA_CACHE:
        pdir = PREPARED_ROOT / dataset
        X_ctx = pd.read_parquet(pdir / "X_ctx.parquet")
        X_test = pd.read_parquet(pdir / "X_test.parquet")
        y_ctx = np.load(pdir / "y_ctx.npy")
        y_test = np.load(pdir / "y_test.npy")
        features = list(X_ctx.columns)
        num_cols = [c for c in features if c.startswith(("num_", "bin_"))]
        cat_cols = [c for c in features if c.startswith("cat_")]
        _DATA_CACHE[dataset] = (X_ctx, y_ctx, X_test, y_test, features, num_cols, cat_cols)
    return _DATA_CACHE[dataset]


def _get_model(sdm_mod, size: str, device: str):
    key = (size, device)
    if _MODEL_CACHE["key"] != key:
        if _MODEL_CACHE["model"] is not None:
            del _MODEL_CACHE["model"]
            _MODEL_CACHE["model"] = None
            _MODEL_CACHE["key"] = None
            if device == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
        KumoCls = _get_kumo_cls(sdm_mod)
        _MODEL_CACHE["model"] = KumoCls(task=TASK, size=size, device=device)
        _MODEL_CACHE["key"] = key
    return _MODEL_CACHE["model"]


def corrupt_data(frame, y_values, corruption, level, seed, num_cols, cat_cols):
    out = frame.copy(deep=True)
    target = np.asarray(y_values, dtype=float).copy()
    rng_local = np.random.default_rng(seed)
    n = len(out)
    if n == 0 or level <= 0 or corruption == "clean":
        return out, target

    if num_cols:
        out[num_cols] = out[num_cols].astype("float64")

    if corruption == "label_noise":
        mask = rng_local.random(n) < level
        sd = float(np.nanstd(target))
        if sd > 0:
            target[mask] += rng_local.normal(0.0, level * sd, mask.sum())

    elif corruption in ("mcar", "mar", "mnar"):
        cols_present = num_cols + cat_cols
        for col in cols_present:
            if col in cat_cols:
                out[col] = out[col].astype("float64")
            if corruption == "mcar":
                mask = rng_local.random(n) < level
            else:
                vals = pd.to_numeric(out[col], errors="coerce")
                if corruption == "mar":
                    other = next((c for c in cols_present if c != col), None)
                    source = pd.to_numeric(out[other], errors="coerce") if other else vals
                else:
                    source = vals
                med = source.median() if source.notna().any() else 0.0
                z = source.fillna(med).to_numpy(dtype=float)
                sd = np.std(z)
                z = (z - np.mean(z)) / (sd if sd > 0 else 1.0)
                probs = 1.0 / (1.0 + np.exp(-np.clip(z, -12, 12)))
                probs = probs / max(probs.mean(), 1e-9) * level
                mask = rng_local.random(n) < np.clip(probs, 0.0, min(1.0, level * 3.0))
            out.loc[mask, col] = np.nan

    elif corruption == "numeric_noise":
        for col in num_cols:
            vals = pd.to_numeric(out[col], errors="coerce")
            sd = float(vals.std())
            if np.isfinite(sd) and sd > 0:
                mask = rng_local.random(n) < level
                out.loc[mask, col] = vals.loc[mask] + rng_local.normal(0.0, level * sd, mask.sum())

    elif corruption == "scale_error":
        for col in num_cols:
            mask = rng_local.random(n) < level
            out.loc[mask, col] = pd.to_numeric(out.loc[mask, col], errors="coerce") * 100.0

    elif corruption == "category_noise":
        for col in cat_cols:
            vals = out[col].dropna().unique()
            if len(vals) > 1:
                mask = rng_local.random(n) < level
                out.loc[mask, col] = rng_local.choice(vals, mask.sum())
    else:
        raise ValueError(f"Nieznany typ korupcji: {corruption}")

    return out, target


def run_unit(unit: str) -> dict:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sdm_mod = _import_sdm()

    ds, size, est_str, seed_str, corruption, lvl_str = unit.split("__")
    num_est = int(est_str.removeprefix("est"))
    seed = int(seed_str.removeprefix("s"))
    level = int(lvl_str) / 100.0
    data_state = "clean" if corruption == "clean" else "dirty"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "Oczekiwano GPU (CUDA) na klastrze Rysy."

    X_ctx, y_ctx, X_test, y_test, features, num_cols, cat_cols = _load_prepared(ds)
    X_in, y_in = corrupt_data(X_ctx, y_ctx, corruption, level, seed, num_cols, cat_cols)

    d_ctx = X_in.reset_index(drop=True).copy()
    d_ctx["target"] = np.asarray(y_in)
    d_te = X_test.reset_index(drop=True).copy()
    d_te["target"] = np.asarray(y_test)
    df_both = pd.concat([d_ctx, d_te], ignore_index=True)

    for c in num_cols:
        df_both[c] = pd.to_numeric(df_both[c], errors="coerce").astype("float32")
    df_both["target"] = pd.to_numeric(df_both["target"], errors="coerce").astype("float32")

    overrides = {c: "categorical" for c in cat_cols}
    stypes = sdm_mod.infer_stypes(df_both, overrides=overrides)
    table = sdm_mod.TableTensor.from_pandas(df=df_both, stypes=stypes, device=device)
    ctx_tab, qry_tab = table[:len(d_ctx)], table[len(d_ctx):]

    model = _get_model(sdm_mod, size, device)

    outs = None
    used_chunk = None
    elapsed = None
    for chunk in KUMO_CHUNKS:
        try:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            outs = []
            with torch.no_grad():
                for xq in qry_tab.drop_columns("target").split(chunk):
                    outs.append(
                        model(
                            x_context=ctx_tab.drop_columns("target"),
                            y_context=ctx_tab["target"],
                            x_query=xq,
                            num_estimators=num_est,
                            generator=torch.Generator(device=device).manual_seed(seed),
                        )
                    )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            used_chunk = chunk
            break
        except torch.cuda.OutOfMemoryError:
            outs = None
            torch.cuda.empty_cache()
            gc.collect()
            if chunk == KUMO_CHUNKS[-1]:
                raise

    def _get_q(qn):
        return np.concatenate([o[qn].numerical.squeeze(-1).cpu().numpy() for o in outs])

    pred = _get_q("q500")
    record = {
        "Unit": unit,
        "Dataset": ds,
        "Split": SPLIT,
        "Family": "Foundation",
        "Model": f"Kumo Tabular ({size}, est={num_est})",
        "Kumo_Size": size,
        "Num_Estimators": num_est,
        "Variant": "zero_shot",
        "Regime": "context_only",
        "Tuning_Mode": "zero_shot",
        "Corrupt_Val": False,
        "Seed": seed,
        "Data_State": data_state,
        "Corruption": corruption,
        "Level": level,
        "Train_Time_Sec": 0.0,
        "Pred_Time_Sec": round(elapsed, 2),
        "Chunk_Size": used_chunk,
        "GPU": torch.cuda.get_device_name(0),
        "Best_Params": "{}",
        "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
        "MAE": float(mean_absolute_error(y_test, pred)),
    }
    try:
        lo, hi = _get_q("q050"), _get_q("q950")
        record["Pokrycie 90%"] = float(np.mean((y_test >= lo) & (y_test <= hi)))
    except Exception:
        pass

    del table, ctx_tab, qry_tab, outs
    torch.cuda.empty_cache()
    gc.collect()
    return record


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--units-file", required=True)
    p.add_argument("--prefetch-only", action="store_true")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--budget-minutes", type=float, default=60)
    p.add_argument("--log", default="log.jsonl")
    a = p.parse_args()

    with open(a.units_file, encoding="utf-8") as f:
        units = [u.strip() for u in f if u.strip()]

    if a.prefetch_only:
        prefetch(units)
        return 0

    i, k = (int(v) for v in a.shard.split("/"))
    start = time.monotonic()
    RESULTS.mkdir(exist_ok=True)

    with open(a.log, "a", encoding="utf-8") as log:
        def emit(row: dict) -> None:
            line = json.dumps(row)
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()

        for n, unit in enumerate(units):
            if n % k != i:
                continue
            target = RESULTS / f"{unit}.json"
            if target.exists():
                continue
            if (time.monotonic() - start) / 60 > a.budget_minutes:
                emit({"status": "budget_used", "minutes": round((time.monotonic() - start) / 60, 1)})
                return 0
            t0 = time.perf_counter()
            try:
                result = run_unit(unit)
                tmp = target.with_suffix(".tmp")
                tmp.write_text(json.dumps(result), encoding="utf-8")
                tmp.replace(target)
                emit({"unit": unit, "status": "ok", "seconds": round(time.perf_counter() - t0, 1)})
            except Exception as exc:
                emit({
                    "unit": unit,
                    "status": "failed",
                    "seconds": round(time.perf_counter() - t0, 1),
                    "error": repr(exc)[:300],
                    "trace": traceback.format_exc()[-600:],
                })
        emit({"status": "done", "minutes": round((time.monotonic() - start) / 60, 1)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())