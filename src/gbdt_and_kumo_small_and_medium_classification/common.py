"""Wspólny kod eksperymentu (przeniesiony z notebooka). Bez importu torch/sdm na poziomie modułu."""
import json, os, pickle, time
import numpy as np
import pandas as pd
try:  # biblioteki GBDT są potrzebne tylko na Topoli; kontener Rysów nie ma libgomp
    import lightgbm as lgb
    import xgboost as xgb
    import catboost as cb
except Exception as _exc:  # OSError przy braku libgomp.so.1
    lgb = xgb = cb = None
    print(f"[common] GBDT niedostępne ({_exc!r}); Kumo działa bez nich", flush=True)
import optuna
from sklearn.metrics import roc_auc_score, log_loss, mean_squared_error, mean_absolute_error

optuna.logging.set_verbosity(optuna.logging.WARNING)

DATASET, TASK, SPLIT = "homecredit-default", "classification", "default"
OUT = "data/tabred"                       # surowe dane TabReD
PREPARED = "data/prepared/prepared.pkl"   # wynik prepare.py, jedyne dane potrzebne obliczeniom
IS_CLF = TASK == "classification"

CONTEXT_N, N_TEST, CONTEXT_MODE = 10_000, 20_000, "recent"
CORRUPTION_LEVELS = [0.10, 0.20]
CORRUPTION_TYPES = ["label_noise", "mcar", "mar", "mnar", "numeric_noise", "scale_error", "category_noise"]
CORRUPT_VAL = False
GBDT_TUNING_MODE = "reuse_clean_tuned"
N_TRIALS_CLEAN = int(os.environ.get("N_TRIALS_CLEAN", 25))
MAX_ESTIMATORS, EARLY_STOPPING_ROUNDS = 1500, 40
OPT_METRIC, OPT_DIRECTION, PRIMARY_COL = "logloss", "minimize", "LogLoss"
USE_GPU_FOR_XGBOOST = False               # GBDT liczy się na CPU (Topola)
device = "cpu"
N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))


def load_prepared():
    """Wczytuje dane z prepare.py do zmiennych modułu (X_ctx, X_test, features, ...)."""
    with open(PREPARED, "rb") as f:
        globals().update(pickle.load(f))


# ------------------------- 1. WSTRZYKIWANIE BŁĘDÓW DANYCH -------------------------
def corrupt_data(frame, y_values, corruption, level, seed):
    """Korumpuje wyłącznie kopię danych treningowych/kontekstu; X_test pozostaje zawsze czysty."""
    out = frame.copy(deep=True)
    target = np.asarray(y_values, dtype=float if not IS_CLF else y_values.dtype).copy()
    rng_local = np.random.default_rng(seed)
    n = len(out)
    if n == 0 or level <= 0:
        return out, target

    num_present = [c for c in NUMERIC_FEATURES if c in out.columns]
    if num_present:
        out[num_present] = out[num_present].astype("float64")

    if corruption == "label_noise":
        mask = rng_local.random(n) < level
        if IS_CLF:
            classes = np.unique(target)
            for i in np.flatnonzero(mask):
                alts = classes[classes != target[i]]
                if len(alts):
                    target[i] = rng_local.choice(alts)
        else:
            sd = float(np.nanstd(target))
            if sd > 0:
                target[mask] += rng_local.normal(0.0, level * sd, mask.sum())

    elif corruption in ("mcar", "mar", "mnar"):
        cols_present = [c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES if c in out.columns]
        for col in cols_present:
            if col in CATEGORICAL_FEATURES:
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
        for col in num_present:
            vals = pd.to_numeric(out[col], errors="coerce")
            sd = float(vals.std())
            if np.isfinite(sd) and sd > 0:
                mask = rng_local.random(n) < level
                out.loc[mask, col] = vals.loc[mask] + rng_local.normal(0.0, level * sd, mask.sum())

    elif corruption == "scale_error":
        for col in num_present:
            mask = rng_local.random(n) < level
            out.loc[mask, col] = pd.to_numeric(out.loc[mask, col], errors="coerce") * 100.0

    elif corruption == "category_noise":
        for col in CATEGORICAL_FEATURES:
            if col in out.columns:
                vals = out[col].dropna().unique()
                if len(vals) > 1:
                    mask = rng_local.random(n) < level
                    out.loc[mask, col] = rng_local.choice(vals, mask.sum())
    else:
        raise ValueError(f"Nieznany typ korupcji: {corruption}")

    return out, target


# ------------------------- 2. METRYKI -------------------------
def eval_val_score(y_v, p_v):
    if OPT_METRIC == "mae":
        return float(mean_absolute_error(y_v, p_v))
    if OPT_METRIC == "rmse":
        return float(np.sqrt(mean_squared_error(y_v, p_v)))
    p = np.clip(p_v, 1e-6, 1 - 1e-6)
    if OPT_METRIC == "logloss":
        return float(log_loss(y_v, p))
    if OPT_METRIC == "auc":
        return float(roc_auc_score(y_v, p))
    raise ValueError(OPT_METRIC)


def calc_test_metrics(pred, q05=None, q95=None):
    if IS_CLF:
        p = np.clip(pred, 1e-6, 1 - 1e-6)
        return {"AUC": float(roc_auc_score(y_test, p)), "LogLoss": float(log_loss(y_test, p))}
    out = {
        "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
        "MAE": float(mean_absolute_error(y_test, pred)),
    }
    if q05 is not None and q95 is not None:
        out["Pokrycie 90%"] = float(np.mean((y_test >= q05) & (y_test <= q95)))
    return out


# ------------------------- 3. MODELE GBDT I OPTUNA -------------------------
XGB_CUDA_ACTIVE = bool(USE_GPU_FOR_XGBOOST and device == "cuda")

def suggest_gbdt_params(trial, model_name):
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
    global XGB_CUDA_ACTIVE
    p = {} if untuned_default else dict(params)

    if model_name == "LightGBM":
        if untuned_default:
            base = {"n_estimators": 300, "learning_rate": 0.05, "random_state": seed, "n_jobs": N_JOBS, "verbose": -1}
            mdl = lgb.LGBMClassifier(**base) if IS_CLF else lgb.LGBMRegressor(**base)
            mdl.fit(Xtr, ytr)
            return mdl
        base = {"n_estimators": MAX_ESTIMATORS, "subsample_freq": 1, "random_state": seed, "n_jobs": N_JOBS, "verbose": -1}
        base.update(p)
        if IS_CLF:
            mdl = lgb.LGBMClassifier(objective="binary", **base)
            em = "auc" if OPT_METRIC == "auc" else "binary_logloss"
        else:
            mdl = lgb.LGBMRegressor(objective="regression_l1" if OPT_METRIC == "mae" else "regression", **base)
            em = "mae" if OPT_METRIC == "mae" else "rmse"
        mdl.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric=em, callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
        return mdl

    if model_name == "XGBoost":
        if untuned_default:
            base = {"n_estimators": 300, "learning_rate": 0.05, "random_state": seed, "n_jobs": N_JOBS, "tree_method": "hist"}
            if XGB_CUDA_ACTIVE:
                base["device"] = "cuda"
            mdl = xgb.XGBClassifier(**base) if IS_CLF else xgb.XGBRegressor(**base)
            try:
                mdl.fit(Xtr, ytr)
            except Exception:
                XGB_CUDA_ACTIVE = False
                base.pop("device", None)
                mdl = xgb.XGBClassifier(**base) if IS_CLF else xgb.XGBRegressor(**base)
                mdl.fit(Xtr, ytr)
            return mdl

        base = {
            "n_estimators": MAX_ESTIMATORS, "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "random_state": seed, "n_jobs": N_JOBS, "tree_method": "hist",
        }
        if XGB_CUDA_ACTIVE:
            base["device"] = "cuda"
        base.update(p)

        def _make_xgb(cfg):
            if IS_CLF:
                em = "auc" if OPT_METRIC == "auc" else "logloss"
                return xgb.XGBClassifier(objective="binary:logistic", eval_metric=em, **cfg)
            obj = "reg:absoluteerror" if OPT_METRIC == "mae" else "reg:squarederror"
            em = "mae" if OPT_METRIC == "mae" else "rmse"
            return xgb.XGBRegressor(objective=obj, eval_metric=em, **cfg)

        mdl = _make_xgb(base)
        try:
            mdl.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        except Exception as e:
            if XGB_CUDA_ACTIVE:
                print(f"  [Info] XGBoost CUDA fallback na CPU ({type(e).__name__}).")
                XGB_CUDA_ACTIVE = False
                base.pop("device", None)
                mdl = _make_xgb(base)
                mdl.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
            else:
                raise
        return mdl

    if model_name == "CatBoost":
        if untuned_default:
            base = {
                "iterations": 300, "learning_rate": 0.05, "random_seed": seed,
                "verbose": 0, "allow_writing_files": False, "thread_count": N_JOBS,
            }
            mdl = cb.CatBoostClassifier(**base) if IS_CLF else cb.CatBoostRegressor(**base)
            mdl.fit(Xtr, ytr)
            return mdl
        base = {
            "iterations": MAX_ESTIMATORS, "bootstrap_type": "Bernoulli",
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS, "random_seed": seed,
            "verbose": 0, "allow_writing_files": False, "thread_count": N_JOBS,
        }
        base.update(p)
        if IS_CLF:
            em = "AUC" if OPT_METRIC == "auc" else "Logloss"
            mdl = cb.CatBoostClassifier(loss_function="Logloss", eval_metric=em, **base)
        else:
            lf = "MAE" if OPT_METRIC == "mae" else "RMSE"
            mdl = cb.CatBoostRegressor(loss_function=lf, eval_metric=lf, **base)
        mdl.fit(Xtr, ytr, eval_set=(Xva, yva), verbose=False)
        return mdl

    raise ValueError(model_name)


def tune_gbdt(model_name, Xtr, ytr, Xva, yva, seed, n_trials, timeout_sec, init_params=None):
    best = {"model": None, "score": -np.inf if OPT_DIRECTION == "maximize" else np.inf}

    def objective(trial):
        params = suggest_gbdt_params(trial, model_name)
        mdl = fit_gbdt(model_name, params, Xtr, ytr, Xva, yva, seed)
        pv = mdl.predict_proba(Xva)[:, 1] if IS_CLF else mdl.predict(Xva)
        sc = eval_val_score(yva, pv)
        if (sc > best["score"]) if OPT_DIRECTION == "maximize" else (sc < best["score"]):
            best["score"] = sc
            best["model"] = mdl
        return sc

    study = optuna.create_study(direction=OPT_DIRECTION, sampler=optuna.samplers.TPESampler(seed=seed))
    if init_params:
        study.enqueue_trial(init_params)
    t0 = time.time()
    study.optimize(objective, n_trials=n_trials, timeout=timeout_sec)
    return best["model"], study.best_params, time.time() - t0, len(study.trials)


def predict_gbdt(mdl):
    return np.clip(mdl.predict_proba(X_test)[:, 1], 1e-6, 1 - 1e-6) if IS_CLF else mdl.predict(X_test)
