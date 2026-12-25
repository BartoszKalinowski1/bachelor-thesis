"""Generuje units.txt dla ablacji Kumo Tabular na klastrze Rysy (GPU)."""

DATASET = "sberbank-housing"

# W Colabie masz już small (1, 2, 4, 8) oraz medium (1, 2, 4).
# Zakomentuj ("medium", 8), jeśli nie chcesz go przeliczać ponownie na V100.
CONFIGS = [
    ("medium", 8),
    ("medium", 16),
    ("large", 1),
    ("large", 2),
    ("large", 4),
    ("large", 8),
    ("large", 16),
]

SEEDS = [11, 22, 33, 44, 55]
CORRUPTIONS = [
    "label_noise",
    "mcar",
    "mar",
    "mnar",
    "numeric_noise",
    "scale_error",
    "category_noise",
]
LEVELS_PCT = [10, 20]

units = []
for size, est in CONFIGS:
    for seed in SEEDS:
        units.append(f"{DATASET}__{size}__est{est}__s{seed}__clean__0")
        for ctype in CORRUPTIONS:
            for lvl in LEVELS_PCT:
                units.append(f"{DATASET}__{size}__est{est}__s{seed}__{ctype}__{lvl}")

with open("units.txt", "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(units) + "\n")

print(f"Zapisano {len(units)} jednostek do units.txt")