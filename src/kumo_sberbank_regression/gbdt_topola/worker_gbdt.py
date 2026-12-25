"""Worker GBDT (LightGBM, XGBoost, CatBoost) dla sberbank-housing na Topoli (CPU)."""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path

import catboost as cb
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error

optuna.logging.set_verbosity(optuna.logging.WARNING)

DATASET = "sberbank-housing"
SPLIT = "default"
OPT_METRIC = "rmse"
CORRUPTION_LEVELS = [0.10, 0.20]
CORRUPTION_TYPES = [
    "label_noise", "mcar", "mar", "mnar",
    "numeric_noise", "scale_error", "category_noise",
]
N_TRIALS_CLEAN = int(os.environ.get("N_TRIALS_CLEAN", 25))
TUNE_TIMEOUT_SEC = int(os.environ.get("TUNE_TIMEOUT_SEC", 1800))
MAX_ESTIMATORS = 1500
EARLY_STOPPING_ROUNDS = 40
N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))

PREPARED_ROOT = Path("inputs") / "prepared"
RESULTS = Path("results")
_DATA_CACHE: dict[str, tuple] = {}


def load_prepared(dataset: str = DATASET):
    if dataset not in _DATA_CACHE:
        pdir = PREPARED_ROOT / dataset
        X_ctx = pd.read_parquet(pdir / "X_ctx.parquet")
        X_val = pd.read_parquet(pdir / "X_val.parquet")
        X_test = pd.read_parquet(pdir / "X_test.parquet")
        y_ctx = np.load(pdir / "y_ctx.npy")
        y_val = np.load(pdir / "y_val.npy")
        y_test = np.load(pdir / "y_test.npy")
        features = list(X_ctx.columns)
        num_cols = [c for c in features if c.startswith(("num_", "bin_"))]
        cat_cols = [c for c in features if c.startswith("cat_")]
        _DATA_CACHE[dataset] = (X_ctx, y_ctx, X_val, y_val, X_test, y_test, num_cols, cat_cols)
    return _DATA_CACHE[dataset]


def corrupt_data(frame, y_values, corruption, level, seed, num_cols, cat_cols):
    """Identyczna funkcja korupcji jak w worker.py (Kumo Tabular na Rysach)."""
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


def suggest_gbdt_params(trial, model_name: str) -> dict:
    if model_name == "LightGBM":
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 150),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    if model_name == "XGBoost":
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 100.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    if model_name == "CatBoost":
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "depth": trial.suggest_int("depth", 4, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-2, 20.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }
    raise ValueError(model_name)


def fit_gbdt(model_name, params, Xtr, ytr, Xva, yva, seed, untuned_default=False):
    p = {} if untuned_default else dict(params)

    if model_name == "LightGBM":
        if untuned_default:
            mdl = lgb.LGBMRegressor(
                n_estimators=300, learning_rate=0.05,
                random_state=seed, n_jobs=N_JOBS, verbose=-1,
            )
            mdl.fit(Xtr, ytr)
            return mdl
        base = {
            "objective": "regression_l1" if OPT_METRIC == "mae" else "regression",
            "n_estimators": MAX_ESTIMATORS, "subsample_freq": 1,
            "random_state": seed, "n_jobs": N_JOBS, "verbose": -1,
        }
        base.update(p)
        mdl = lgb.LGBMRegressor(**base)
        mdl.fit(
            Xtr, ytr, eval_set=[(Xva, yva)],
            eval_metric="mae" if OPT_METRIC == "mae" else "rmse",
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
        )
        return mdl

    if model_name == "XGBoost":
        if untuned_default:
            mdl = xgb.XGBRegressor(
                n_estimators=300, learning_rate=0.05,
                random_state=seed, n_jobs=N_JOBS, tree_method="hist",
            )
            mdl.fit(Xtr, ytr)
            return mdl
        obj = "reg:absoluteerror" if OPT_METRIC == "mae" else "reg:squarederror"
        em = "mae" if OPT_METRIC == "mae" else "rmse"
        base = {
            "objective": obj, "eval_metric": em,
            "n_estimators": MAX_ESTIMATORS, "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "random_state": seed, "n_jobs": N_JOBS, "tree_method": "hist",
        }
        base.update(p)
        mdl = xgb.XGBRegressor(**base)
        mdl.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        return mdl

    if model_name == "CatBoost":
        if untuned_default:
            mdl = cb.CatBoostRegressor(
                iterations=300, learning_rate=0.05, random_seed=seed,
                verbose=0, allow_writing_files=False, thread_count=N_JOBS,
            )
            mdl.fit(Xtr, ytr)
            return mdl
        lf = "MAE" if OPT_METRIC == "mae" else "RMSE"
        base = {
            "loss_function": lf, "eval_metric": lf,
            "iterations": MAX_ESTIMATORS, "bootstrap_type": "Bernoulli",
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS, "random_seed": seed,
            "verbose": 0, "allow_writing_files": False, "thread_count": N_JOBS,
        }
        base.update(p)
        mdl = cb.CatBoostRegressor(**base)
        mdl.fit(Xtr, ytr, eval_set=(Xva, yva), verbose=False)
        return mdl

    raise ValueError(model_name)


def tune_gbdt(model_name, Xtr, ytr, Xva, yva, seed, n_trials, timeout_sec):
    best = {"model": None, "score": np.inf}

    def objective(trial):
        params = suggest_gbdt_params(trial, model_name)
        mdl = fit_gbdt(model_name, params, Xtr, ytr, Xva, yva, seed, untuned_default=False)
        pv = mdl.predict(Xva)
        sc = float(mean_absolute_error(yva, pv)) if OPT_METRIC == "mae" else float(np.sqrt(mean_squared_error(yva, pv)))
        if sc < best["score"]:
            best["score"] = sc
            best["model"] = mdl
        return sc

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    t0 = time.perf_counter()
    study.optimize(objective, n_trials=n_trials, timeout=timeout_sec)
    return best["model"], study.best_params, time.perf_counter() - t0


def _make_record(unit_id, model_name, variant, tuning_mode, seed, data_state, corruption, level, train_sec, pred_sec, best_params, y_test, pred):
    return {
        "Unit": unit_id,
        "Dataset": DATASET,
        "Split": SPLIT,
        "Family": "GBDT",
        "Model": model_name,
        "Kumo_Size": "",
        "Num_Estimators": "",
        "Variant": variant,
        "Regime": "context_only",
        "Tuning_Mode": tuning_mode,
        "Corrupt_Val": False,
        "Seed": seed,
        "Data_State": data_state,
        "Corruption": corruption,
        "Level": level,
        "Train_Time_Sec": round(train_sec, 3),
        "Pred_Time_Sec": round(pred_sec, 4),
        "Chunk_Size": "",
        "GPU": "CPU",
        "Best_Params": json.dumps(best_params),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
        "MAE": float(mean_absolute_error(y_test, pred)),
        "Pokrycie 90%": None,
    }


def run_unit(unit: str) -> dict:
    _, model_name, seed_str = unit.split("__")
    seed = int(seed_str)
    X_ctx, y_ctx, X_val, y_val, X_test, y_test, num_cols, cat_cols = load_prepared(DATASET)
    records = []

    # 1. Untuned baseline na czystych danych (zgodność z klasyfikacją)
    t0 = time.perf_counter()
    mdl_u = fit_gbdt(model_name, {}, X_ctx, y_ctx, X_val, y_val, seed, untuned_default=True)
    tr_u = time.perf_counter() - t0
    tp0 = time.perf_counter()
    pred_u = mdl_u.predict(X_test)
    pr_u = time.perf_counter() - tp0
    records.append(_make_record(
        f"{DATASET}__{model_name}__untuned__s{seed}__clean__0",
        model_name, "untuned", "untuned_default", seed, "clean", "clean", 0.0,
        tr_u, pr_u, {}, y_test, pred_u,
    ))

    # 2. Strojenie Optuną na czystych danych (reuse_clean_tuned)
    best_mdl, best_params, tune_sec = tune_gbdt(
        model_name, X_ctx, y_ctx, X_val, y_val, seed, N_TRIALS_CLEAN, TUNE_TIMEOUT_SEC,
    )
    tp0 = time.perf_counter()
    pred_c = best_mdl.predict(X_test)
    pr_c = time.perf_counter() - tp0
    records.append(_make_record(
        f"{DATASET}__{model_name}__tuned__s{seed}__clean__0",
        model_name, "tuned", "reuse_clean_tuned", seed, "clean", "clean", 0.0,
        tune_sec, pr_c, best_params, y_test, pred_c,
    ))

    # 3. 14 kombinacji korupcji (7 typów x 2 poziomy) z zamrożonymi best_params i czystym X_val
    for corr in CORRUPTION_TYPES:
        for lvl in CORRUPTION_LEVELS:
            X_in, y_in = corrupt_data(X_ctx, y_ctx, corr, lvl, seed, num_cols, cat_cols)
            t0 = time.perf_counter()
            mdl_d = fit_gbdt(model_name, best_params, X_in, y_in, X_val, y_val, seed, untuned_default=False)
            tr_d = time.perf_counter() - t0
            tp0 = time.perf_counter()
            pred_d = mdl_d.predict(X_test)
            pr_d = time.perf_counter() - tp0
            records.append(_make_record(
                f"{DATASET}__{model_name}__tuned__s{seed}__{corr}__{int(round(lvl * 100))}",
                model_name, "tuned", "reuse_clean_tuned", seed, "dirty", corr, lvl,
                tr_d, pr_d, best_params, y_test, pred_d,
            ))

    return {"unit": unit, "records": records}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--units-file", required=True)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--budget-minutes", type=float, default=90)
    p.add_argument("--log", default="log.jsonl")
    a = p.parse_args()

    units = [u.strip() for u in Path(a.units_file).read_text(encoding="utf-8").splitlines() if u.strip()]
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
                    "unit": unit, "status": "failed",
                    "seconds": round(time.perf_counter() - t0, 1),
                    "error": repr(exc)[:300], "trace": traceback.format_exc()[-600:],
                })
        emit({"status": "done", "minutes": round((time.monotonic() - start) / 60, 1)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())