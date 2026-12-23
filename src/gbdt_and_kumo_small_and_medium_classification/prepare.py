"""Selekcja 100 cech i podział danych. Uruchamiane RAZ (prepare.slurm na Topoli)."""
import glob, pickle
from common import *

hits = glob.glob(f"{OUT}/**/{DATASET}/info.json", recursive=True)
assert hits, f"Brak zbioru {DATASET} w {OUT}"
existing = hits

import os
import json
import glob
import numpy as np
import pandas as pd
import lightgbm as lgb

hits = existing
assert hits, "Nie znaleziono info.json — sprawdź, czy pobieranie w kroku 3 powiodło się."
root = os.path.dirname(hits[0])

with open(hits[0], "r", encoding="utf-8") as f:
    info = json.load(f)

info_task = info.get("task", {}).get("type", "")
if info_task and ((info_task == "regression") != (TASK == "regression")):
    print(f"[UWAGA] info.json zgłasza typ zadania '{info_task}', a ustawiono TASK='{TASK}'.")

def _load_npy(name):
    p = os.path.join(root, f"{name}.npy")
    return np.load(p, allow_pickle=True) if os.path.exists(p) else None

xn, xc, xb, xm, y_raw = _load_npy("x_num"), _load_npy("x_cat"), _load_npy("x_bin"), _load_npy("x_meta"), _load_npy("y")

cols = {}
if xn is not None:
    for i in range(xn.shape[1]):
        cols[f"num_{i}"] = xn[:, i].astype("float32")
if xb is not None:
    for i in range(xb.shape[1]):
        cols[f"bin_{i}"] = xb[:, i].astype("float32")
if xc is not None:
    for i in range(xc.shape[1]):
        cols[f"cat_{i}"] = pd.factorize(xc[:, i])[0].astype("int32")

X = pd.DataFrame(cols)
y = y_raw.astype(int) if TASK == "classification" else y_raw.astype("float32")

tr = np.load(os.path.join(root, "splits", SPLIT, "train.npy"))
va = np.load(os.path.join(root, "splits", SPLIT, "val.npy"))
te = np.load(os.path.join(root, "splits", SPLIT, "test.npy"))

# Selekcja maksymalnie 100 cech (wyłącznie na zbiorze treningowym)
MAX_FEATURES = 100
rng = np.random.default_rng(0)

if X.shape[1] > MAX_FEATURES:
    sel = rng.choice(tr, size=min(20_000, len(tr)), replace=False)
    Est = lgb.LGBMClassifier if TASK == "classification" else lgb.LGBMRegressor
    fs_model = Est(n_estimators=200, learning_rate=0.1, importance_type="gain", verbose=-1, random_state=0)
    fs_model.fit(X.iloc[sel], y[sel])
    imp = pd.Series(fs_model.feature_importances_, index=X.columns).sort_values(ascending=False)
    features = list(imp.index[:MAX_FEATURES])
else:
    features = list(X.columns)

print(f"Katalog        : {root}")
print(f"Zadanie (info) : {info.get('task')}")
print(f"Wymiary X / y  : {X.shape} / {y.shape}")
print(f"train/val/test : {len(tr):,} / {len(va):,} / {len(te):,}")
print(f"Wybrane cechy  : {len(features)} (num/bin={sum(c.startswith(('num_', 'bin_')) for c in features)}, cat={sum(c.startswith('cat_') for c in features)})")

tr_sorted, te_sorted = np.sort(tr), np.sort(te)
if CONTEXT_MODE == "recent":
    ctx_idx = tr_sorted[-CONTEXT_N:]
else:
    ctx_idx = np.sort(rng.choice(tr, size=min(CONTEXT_N, len(tr)), replace=False))

if len(te_sorted) > N_TEST:
    te_idx = te_sorted[np.linspace(0, len(te_sorted) - 1, N_TEST).astype(int)]
else:
    te_idx = te_sorted


data = dict(
    features=features,
    NUMERIC_FEATURES=[c for c in features if c.startswith(("num_", "bin_"))],
    CATEGORICAL_FEATURES=[c for c in features if c.startswith("cat_")],
    X_train_full=X.iloc[tr][features].copy(), y_train_full=np.asarray(y)[tr].copy(),
    X_val_clean=X.iloc[va][features].copy(), y_val_clean=np.asarray(y)[va].copy(),
    X_ctx=X.iloc[ctx_idx][features].copy(), y_ctx=np.asarray(y)[ctx_idx].copy(),
    X_test=X.iloc[te_idx][features].copy(), y_test=np.asarray(y)[te_idx].copy(),
)
os.makedirs(os.path.dirname(PREPARED), exist_ok=True)
with open(PREPARED, "wb") as f:
    pickle.dump(data, f)
print("Zapisano", PREPARED)
