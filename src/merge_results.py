import json
from pathlib import Path
import pandas as pd

SRC = Path(__file__).resolve().parent

FOLDERS = [
    SRC / "gbdt_and_kumo_small_and_medium_classification" / "results-rysy",
    SRC / "gbdt_topola" / "results",
    SRC / "kumo_sberbank_regression" / "results-rysy",
]

rows = []
for folder in FOLDERS:
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        recs = data["records"] if isinstance(data, dict) and "records" in data else [data]
        for r in recs:
            r = dict(r)
            r["Source_Folder"] = folder.parent.name
            rows.append(r)

df = pd.DataFrame(rows).rename(columns={"Pokrycie 90%": "Coverage_90"})
out = SRC / "results_all.csv"
df.to_csv(out, index=False)

print(f"Zapisano {out.name}: {df.shape}")
print("\n--- Pokrycie: Dataset x Model x Variant x Regime ---")
print(df.groupby(["Dataset", "Model", "Variant", "Regime"], dropna=False).size().to_string())

print("\n--- Typy korupcji i poziomy ---")
print(df.groupby(["Dataset", "Corruption"])["Level"].unique().to_string())