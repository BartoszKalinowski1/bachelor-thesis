import json
import zipfile
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ZIPS_DIR = Path("zips")
RAW_DIR = Path("raw_tabred")
OUT_DIR = Path("inputs/prepared")

TARGET_DATASET = "sberbank-housing"
SPLIT = "default"
MAX_FEATURES = 100
CONTEXT_N = 10_000
N_TEST = 20_000

RAW_DIR.mkdir(parents=True, exist_ok=True)
zips = sorted(ZIPS_DIR.glob("*.zip"))
assert zips, f"Brak plików .zip w katalogu '{ZIPS_DIR.resolve()}'. Wrzuć tam archiwum sberbank-housing."

for zpath in zips:
    print(f"Rozpakowywanie: {zpath.name}")
    with zipfile.ZipFile(zpath, "r") as zf:
        zf.extractall(RAW_DIR)


def _load_npy(root: Path, name: str):
    p = root / f"{name}.npy"
    return np.load(p, allow_pickle=True) if p.exists() else None


hits = [p for p in RAW_DIR.rglob("info.json") if p.parent.name == TARGET_DATASET]
assert hits, f"Nie znaleziono '{TARGET_DATASET}/info.json' po rozpakowaniu."
root = hits[0].parent

xn = _load_npy(root, "x_num")
xc = _load_npy(root, "x_cat")
xb = _load_npy(root, "x_bin")
y_raw = _load_npy(root, "y")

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
y = y_raw.astype("float32")

tr = np.load(root / "splits" / SPLIT / "train.npy")
va = np.load(root / "splits" / SPLIT / "val.npy")
te = np.load(root / "splits" / SPLIT / "test.npy")

rng = np.random.default_rng(0)
if X.shape[1] > MAX_FEATURES:
    sel = rng.choice(tr, size=min(20_000, len(tr)), replace=False)
    fs = lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.1,
        importance_type="gain",
        verbose=-1,
        random_state=0,
    )
    fs.fit(X.iloc[sel], y[sel])
    imp = pd.Series(fs.feature_importances_, index=X.columns).sort_values(ascending=False)
    features = list(imp.index[:MAX_FEATURES])
else:
    features = list(X.columns)

tr_sorted, te_sorted = np.sort(tr), np.sort(te)
ctx_idx = tr_sorted[-CONTEXT_N:]
te_idx = (
    te_sorted[np.linspace(0, len(te_sorted) - 1, N_TEST).astype(int)]
    if len(te_sorted) > N_TEST
    else te_sorted
)

dst = OUT_DIR / TARGET_DATASET
dst.mkdir(parents=True, exist_ok=True)
X.iloc[ctx_idx][features].reset_index(drop=True).to_parquet(dst / "X_ctx.parquet")
X.iloc[va][features].reset_index(drop=True).to_parquet(dst / "X_val.parquet")
X.iloc[te_idx][features].reset_index(drop=True).to_parquet(dst / "X_test.parquet")
np.save(dst / "y_ctx.npy", y[ctx_idx])
np.save(dst / "y_val.npy", y[va])
np.save(dst / "y_test.npy", y[te_idx])
(dst / "meta.json").write_text(
    json.dumps({"dataset": TARGET_DATASET, "task": "regression", "split": SPLIT, "features": features}, indent=2),
    encoding="utf-8",
)

n_num = sum(c.startswith(("num_", "bin_")) for c in features)
n_cat = sum(c.startswith("cat_") for c in features)
print(f"[{TARGET_DATASET}] ctx={len(ctx_idx):,}, val={len(va):,}, test={len(te_idx):,} | cechy={len(features)} (num/bin={n_num}, cat={n_cat})")