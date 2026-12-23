"""Skleja results/*.json w CSV i rysuje tabele oraz wykresy (sekcje 7 notebooka). Uruchamiane lokalnie."""
import glob, json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = sys.argv[1] if len(sys.argv) > 1 else "results-icm"
files = glob.glob(f"{folder}/*.json")
print(f"Jednostek z wynikami: {len(files)} / 25")
all_records = [r for f in files for r in json.load(open(f))["records"]]
assert all_records, f"Brak wyników w {folder}"

DATASET, SPLIT = "homecredit-default", "default"
IS_CLF, PRIMARY_COL = True, "LogLoss"
CORRUPTION_LEVELS = [0.10, 0.20]
CORRUPT_VAL, GBDT_TUNING_MODE, GBDT_REGIMES = False, "reuse_clean_tuned", ["context_only"]
INCLUDE_UNTUNED_ON_CLEAN, INCLUDE_UNTUNED_ON_DIRTY = True, False
kumo_label = "Kumo Tabular (small)"
OUTPUT_CSV, PLOT_PNG = "homecredit_5_seeds.csv", "homecredit_5_seeds.png"
pd.DataFrame(all_records).to_csv(OUTPUT_CSV, index=False)


def display(obj):
    print(obj.to_string())


# ==================== 7. TABELE PORÓWNAWCZE I WYKRESY (CZYSTE vs BRUDNE) ====================
if "all_records" in globals() and all_records:
    df_all = pd.DataFrame(all_records)
elif os.path.exists(OUTPUT_CSV):
    df_all = pd.read_csv(OUTPUT_CSV)
else:
    raise FileNotFoundError(f"Brak wyników w pamięci oraz brak pliku '{OUTPUT_CSV}'. Uruchom najpierw krok 6.3.")

df_cur = df_all[
    (df_all["Dataset"] == DATASET)
    & (df_all["Split"] == SPLIT)
    & (
        (df_all["Model"] == kumo_label)
        | (
            (df_all["Regime"].isin(GBDT_REGIMES))
            & (
                ((df_all["Variant"] == "tuned") & (df_all["Tuning_Mode"] == GBDT_TUNING_MODE) & (df_all["Corrupt_Val"] == bool(CORRUPT_VAL)))
                | ((df_all["Variant"] == "untuned") & (INCLUDE_UNTUNED_ON_CLEAN or INCLUDE_UNTUNED_ON_DIRTY))
            )
        )
    )
].copy()

df_cur["Model_Label"] = np.where(
    df_cur["Family"] == "Foundation",
    df_cur["Model"],
    df_cur["Model"] + " (" + df_cur["Variant"] + ", " + df_cur["Regime"] + ")",
)

metric_cols = ["AUC", "LogLoss"] if IS_CLF else [c for c in ["RMSE", "MAE", "Pokrycie 90%"] if c in df_cur.columns]
core_metrics = ["AUC", "LogLoss"] if IS_CLF else ["RMSE", "MAE"]

# --- 1. Tabela na czystych danych (0%) ---
print("=" * 90)
print(f"1. WYNIKI NA CZYSTYCH DANYCH (0% błędów) — {DATASET}")
print("=" * 90)
clean_tbl = (
    df_cur[df_cur["Data_State"] == "clean"]
    .groupby(["Model_Label", "Family"], as_index=False)[metric_cols + ["Train_Time_Sec", "Pred_Time_Sec"]]
    .mean()
    .sort_values(PRIMARY_COL, ascending=(PRIMARY_COL != "AUC"))
)
display(clean_tbl.round(5))

# --- 2. Zestawienie czyste vs brudne + ranking odporności ---
df_dirty = df_cur[df_cur["Data_State"] == "dirty"].copy()
if df_dirty.empty:
    print("Brak rekordów dla danych zabrudzonych — pominięto tabele i wykresy degradacji.")
else:
    clean_ref = (
        df_cur[df_cur["Data_State"] == "clean"]
        .groupby(["Model_Label", "Family"], as_index=False)[core_metrics]
        .mean()
        .rename(columns={m: f"{m}_clean" for m in core_metrics})
    )
    dirty_agg = df_dirty.groupby(["Model_Label", "Family", "Corruption", "Level"], as_index=False)[core_metrics].mean()
    comp = dirty_agg.merge(clean_ref, on=["Model_Label", "Family"], how="left")

    for m in core_metrics:
        sign = -1.0 if m == "AUC" else 1.0
        comp[f"Deg_{m}"] = sign * (comp[m] - comp[f"{m}_clean"])
        comp[f"Rel_Deg_{m}_%"] = 100.0 * comp[f"Deg_{m}"] / comp[f"{m}_clean"].abs().clip(lower=1e-9)

    print("\n" + "=" * 90)
    print(f"2. PODSUMOWANIE: CZYSTE (0%) vs BRUDNE — {PRIMARY_COL} (niższa degradacja % = większa odporność)")
    print("=" * 90)
    rows_summary = []
    for (mlabel, fam), grp in comp.groupby(["Model_Label", "Family"]):
        row = {"Model_Label": mlabel, "Family": fam, f"Clean_0%_{PRIMARY_COL}": grp[f"{PRIMARY_COL}_clean"].iloc[0]}
        for lvl in sorted(CORRUPTION_LEVELS):
            sub = grp[grp["Level"] == lvl]
            if not sub.empty:
                row[f"Dirty_{lvl:.0%}_{PRIMARY_COL}"] = sub[PRIMARY_COL].mean()
        row[f"Mean_Delta_{PRIMARY_COL}"] = grp[f"Deg_{PRIMARY_COL}"].mean()
        row["Mean_Rel_Deg_%"] = grp[f"Rel_Deg_{PRIMARY_COL}_%"].mean()
        row["Worst_Rel_Deg_%"] = grp[f"Rel_Deg_{PRIMARY_COL}_%"].max()
        rows_summary.append(row)

    leaderboard = pd.DataFrame(rows_summary).sort_values("Mean_Rel_Deg_%", ascending=True)
    display(leaderboard.round(5))

    # --- 3. Szczegółowe tabele dla najwyższego poziomu korupcji ---
    max_lvl = max(CORRUPTION_LEVELS)
    print(f"\n3. Bezwzględne {PRIMARY_COL}: CZYSTE (0%) vs każdy typ błędu ({max_lvl:.0%})")
    clean_row = (
        clean_ref[clean_ref["Model_Label"].isin(comp["Model_Label"].unique())]
        .set_index("Model_Label")[f"{PRIMARY_COL}_clean"]
        .to_frame()
        .T
    )
    clean_row.index = ["CLEAN (0%)"]
    corr_rows = comp[comp["Level"] == max_lvl].pivot(index="Corruption", columns="Model_Label", values=PRIMARY_COL)
    abs_table = pd.concat([clean_row, corr_rows])
    display(abs_table.round(5))

    print(f"\n4. Względna degradacja {PRIMARY_COL} (%) przy {max_lvl:.0%} błędów (dodatnia = pogorszenie, niżej = lepiej)")
    rel_table = comp[comp["Level"] == max_lvl].pivot(index="Corruption", columns="Model_Label", values=f"Rel_Deg_{PRIMARY_COL}_%")
    rel_table.loc["ŚREDNIA"] = rel_table.mean()
    display(rel_table.round(2))

    # --- 4. Wykresy porównawcze (3 panele) ---
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.4), dpi=120)
    deg_ylabel = "Spadek AUC (%)" if PRIMARY_COL == "AUC" else f"Wzrost {PRIMARY_COL} (%)"

    # Panel 1: Krzywe degradacji 0% -> 10% -> 20%
    lvl_points = [0.0] + sorted(CORRUPTION_LEVELS)
    for mlabel in leaderboard["Model_Label"]:
        y_vals = [clean_ref.loc[clean_ref["Model_Label"] == mlabel, f"{PRIMARY_COL}_clean"].values[0]]
        for lvl in sorted(CORRUPTION_LEVELS):
            y_vals.append(comp[(comp["Model_Label"] == mlabel) & (comp["Level"] == lvl)][PRIMARY_COL].mean())
        is_kumo = (mlabel == kumo_label)
        axes[0].plot(
            [f"{l:.0%}" for l in lvl_points], y_vals,
            marker="D" if is_kumo else "o",
            linewidth=2.8 if is_kumo else 1.8,
            markersize=7 if is_kumo else 5.5,
            label=mlabel,
        )
    axes[0].set_title(f"Czyste vs Brudne (śr. {PRIMARY_COL})", fontweight="bold")
    axes[0].set_xlabel("Poziom korupcji")
    axes[0].set_ylabel(PRIMARY_COL)
    axes[0].grid(alpha=0.3, linestyle="--")
    axes[0].legend(fontsize=8, frameon=True)

    # Panel 2: Bezwzględne wartości na CLEAN i korupcjach max_lvl
    abs_table.plot(kind="bar", ax=axes[1], width=0.8)
    axes[1].set_title(f"{PRIMARY_COL}: CLEAN (0%) vs korupcje {max_lvl:.0%}", fontweight="bold")
    axes[1].set_ylabel(PRIMARY_COL)
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].grid(axis="y", alpha=0.3, linestyle="--")
    axes[1].legend(fontsize=7.5, frameon=True)

    # Panel 3: Względna degradacja (%) po typie błędu
    rel_table.drop(index="ŚREDNIA").plot(kind="bar", ax=axes[2], width=0.8)
    axes[2].axhline(0, color="black", linewidth=0.9)
    axes[2].set_title(f"Względna degradacja {PRIMARY_COL} (%) przy {max_lvl:.0%}\n(niżej = większa odporność)", fontweight="bold")
    axes[2].set_ylabel(deg_ylabel)
    axes[2].set_xlabel("")
    axes[2].tick_params(axis="x", rotation=35)
    axes[2].grid(axis="y", alpha=0.3, linestyle="--")
    axes[2].legend(fontsize=7.5, frameon=True)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(PLOT_PNG, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Zapisano wyniki do '{OUTPUT_CSV}' oraz wykres do '{PLOT_PNG}'.")

# ==================== 7. PODSUMOWANIE Z ANALIZĄ STABILNOŚCI (5 SEEDÓW, BEZ UNTUNED) ====================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

csv_path = OUTPUT_CSV if "OUTPUT_CSV" in globals() else "tabred_5_seeds.csv"
plot_out = "kumo_vs_gbdt_stability_5_seeds.png"

assert os.path.exists(csv_path), f"Nie znaleziono pliku '{csv_path}'."
df_raw = pd.read_csv(csv_path)

# Filtrujemy wybrany zbiór (jeśli w CSV jest więcej niż jeden) i wyrzucamy warianty niestrojone
if "DATASET" in globals() and DATASET in df_raw["Dataset"].astype(str).unique():
    df_raw = df_raw[df_raw["Dataset"].astype(str) == str(DATASET)]
df = df_raw[df_raw["Variant"] != "untuned"].copy()

metric = (
    PRIMARY_COL
    if "PRIMARY_COL" in globals() and PRIMARY_COL in df.columns
    else ("MAE" if "MAE" in df.columns else ("LogLoss" if "LogLoss" in df.columns else "AUC"))
)
higher_is_better = (metric == "AUC")
deg_sign = -1.0 if higher_is_better else 1.0  # dodatnia degradacja = pogorszenie wyniku
dataset_name = df["Dataset"].iloc[0]

df["Level"] = df["Level"].astype(float).round(4)
df["Model_Label"] = np.where(
    df["Family"] == "Foundation",
    df["Model"].astype(str),
    df["Model"].astype(str) + " (" + df["Regime"].astype(str) + ")",
)

# Kolejność modeli wg średniego wyniku na czystych danych (najlepszy na górze)
clean = df[df["Data_State"] == "clean"].copy()
model_order = (
    clean.groupby("Model_Label")[metric]
    .mean()
    .sort_values(ascending=not higher_is_better)
    .index.tolist()
)

# Degradacja liczona ODDZIELNIE dla każdego seeda względem jego własnego CLEAN (0%)
clean_ref = clean.groupby(["Model_Label", "Seed"])[metric].mean()
dirty = df[df["Data_State"] == "dirty"].copy()
dirty["Clean_Base"] = dirty.set_index(["Model_Label", "Seed"]).index.map(clean_ref)
dirty["Delta"] = deg_sign * (dirty[metric] - dirty["Clean_Base"])
dirty["Rel_Deg_%"] = 100.0 * dirty["Delta"] / dirty["Clean_Base"].abs().clip(lower=1e-9)

fmt_ms = lambda s: f"{s.mean():.5f} ± {s.std(ddof=1):.5f}" if len(s) > 1 else f"{s.mean():.5f}"
fmt_pct = lambda s: f"{s.mean():+.2f}% ± {s.std(ddof=1):.2f}%" if len(s) > 1 else f"{s.mean():+.2f}%"

# ------------------------------------------------------------------
# TABELA 1: Czyste dane (0%) — mean ± std, min, max, rozpiętość
# ------------------------------------------------------------------
t1_rows = []
for m in model_order:
    sub = clean[clean["Model_Label"] == m]
    row = {
        "Model": m,
        "Family": sub["Family"].iloc[0],
        f"{metric} (mean ± std)": fmt_ms(sub[metric]),
        "Min": round(sub[metric].min(), 5),
        "Max": round(sub[metric].max(), 5),
        "Range": round(sub[metric].max() - sub[metric].min(), 5),
        "Train_s": round(sub["Train_Time_Sec"].mean(), 1),
        "Pred_s": round(sub["Pred_Time_Sec"].mean(), 3),
    }
    if "Pokrycie 90%" in sub.columns and sub["Pokrycie 90%"].notna().any():
        row["Pokrycie_90%"] = round(sub["Pokrycie 90%"].mean(), 4)
    t1_rows.append(row)

print("=" * 100)
print(f"1. CZYSTE DANE (0%) — {dataset_name} | rozrzut między {clean['Seed'].nunique()} seedami (tylko modele strojone + Kumo)")
print("=" * 100)
display(pd.DataFrame(t1_rows))

# ------------------------------------------------------------------
# TABELA 2: Podsumowanie stabilności i realny worst-case (per seed)
# ------------------------------------------------------------------
t2_rows = []
for m in model_order:
    c_sub = clean[clean["Model_Label"] == m]
    d10 = dirty[(dirty["Model_Label"] == m) & (dirty["Level"] == 0.10)]
    d20 = dirty[(dirty["Model_Label"] == m) & (dirty["Level"] == 0.20)]
    d_all = dirty[dirty["Model_Label"] == m]

    # Średnia po korupcjach dla każdego seeda -> std między seedami
    d20_per_seed = d20.groupby("Seed")[metric].mean()
    worst_corr_mean = d20.groupby("Corruption")["Rel_Deg_%"].mean().max() if not d20.empty else np.nan

    t2_rows.append({
        "Model": m,
        f"Clean_0% ({metric})": fmt_ms(c_sub[metric]),
        f"Dirty_10% ({metric})": fmt_ms(d10.groupby("Seed")[metric].mean()) if not d10.empty else "-",
        f"Dirty_20% ({metric})": fmt_ms(d20_per_seed) if not d20.empty else "-",
        "Mean_Deg_20% (per seed)": fmt_pct(d20["Rel_Deg_%"]) if not d20.empty else "-",
        "Worst_Corr_Mean_20%": f"{worst_corr_mean:+.2f}%" if pd.notna(worst_corr_mean) else "-",
        "Worst_Single_Seed_Run": f"{d_all['Rel_Deg_%'].max():+.2f}%" if not d_all.empty else "-",
        "Best_Single_Seed_Run": f"{d_all['Rel_Deg_%'].min():+.2f}%" if not d_all.empty else "-",
    })

print("\n" + "=" * 100)
print(f"2. ODPORNOŚĆ I STABILNOŚĆ PER SEED — {metric} (dodatni % = pogorszenie, niższe std = większa stabilność)")
print("=" * 100)
display(pd.DataFrame(t2_rows))

# ------------------------------------------------------------------
# TABELA 3: Względna degradacja (%) przy 20% — mean ± std [min, max]
# ------------------------------------------------------------------
dirty20 = dirty[dirty["Level"] == 0.20].copy()
corr_order = sorted(dirty20["Corruption"].unique())

t3 = pd.DataFrame(index=corr_order + ["ŚREDNIA (wszystkie przebiegi)"], columns=model_order)
for m in model_order:
    sub_m = dirty20[dirty20["Model_Label"] == m]
    for c in corr_order:
        vals = sub_m[sub_m["Corruption"] == c]["Rel_Deg_%"]
        if len(vals) > 1:
            t3.loc[c, m] = f"{vals.mean():+.2f}% ± {vals.std(ddof=1):.2f}% [{vals.min():+.1f}, {vals.max():+.1f}]"
        elif len(vals) == 1:
            t3.loc[c, m] = f"{vals.iloc[0]:+.2f}%"
    t3.loc["ŚREDNIA (wszystkie przebiegi)", m] = (
        f"{sub_m['Rel_Deg_%'].mean():+.2f}% ± {sub_m['Rel_Deg_%'].std(ddof=1):.2f}%"
    )

print("\n" + "=" * 100)
print(f"3. DEGRADACJA WZGLĘDNA {metric} (%) PRZY 20% BŁĘDÓW: mean ± std [min, max] po seedach")
print("=" * 100)
display(t3)

# ------------------------------------------------------------------
# WYKRESY (3 PANELE) ZE SŁUPKAMI BŁĘDU (± STD) I PUNKTAMI POJEDYNCZYCH SEEDÓW
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(22, 6), dpi=130)
colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
color_map = {m: colors[i % len(colors)] for i, m in enumerate(model_order)}

# --- Panel 1: 0% -> 10% -> 20% (średnia + słupki błędu ± std między seedami) ---
ax = axes[0]
levels = [0.0, 0.10, 0.20]
x_base = np.arange(len(levels), dtype=float)
offsets = np.linspace(-0.08, 0.08, len(model_order)) if len(model_order) > 1 else [0.0]

for idx, m in enumerate(model_order):
    means, stds = [], []
    for lv in levels:
        if lv == 0.0:
            s = clean[clean["Model_Label"] == m].groupby("Seed")[metric].mean()
        else:
            s = dirty[(dirty["Model_Label"] == m) & (dirty["Level"] == lv)].groupby("Seed")[metric].mean()
        means.append(s.mean())
        stds.append(s.std(ddof=1) if len(s) > 1 else 0.0)
    ax.errorbar(
        x_base + offsets[idx], means, yerr=stds,
        marker="D" if "Kumo" in m else "o", linewidth=2, capsize=4,
        color=color_map[m], label=m,
    )

ax.set_xticks(x_base)
ax.set_xticklabels(["0%", "10%", "20%"])
ax.set_xlabel("Poziom korupcji")
ax.set_ylabel(metric)
ax.set_title(f"Czyste vs Brudne ({metric}, mean ± std po seedach)", fontweight="bold")
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend(fontsize=8)

# --- Panel 2: Bezwzględne MAE (CLEAN vs 20%) + error bars + kropki seedów ---
ax = axes[1]
cats = ["CLEAN (0%)"] + corr_order
x = np.arange(len(cats))
w = 0.8 / max(len(model_order), 1)

for idx, m in enumerate(model_order):
    pos = x - 0.4 + w * (idx + 0.5)
    means, stds, raw_pts = [], [], []
    for c in cats:
        vals = (
            clean[clean["Model_Label"] == m][metric].to_numpy()
            if c == "CLEAN (0%)"
            else dirty20[(dirty20["Model_Label"] == m) & (dirty20["Corruption"] == c)][metric].to_numpy()
        )
        means.append(np.mean(vals))
        stds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
        raw_pts.append(vals)

    ax.bar(pos, means, width=w, yerr=stds, capsize=2.5, color=color_map[m], alpha=0.85, label=m, error_kw={"elinewidth": 1})
    for xi, pts in zip(pos, raw_pts):
        ax.scatter(np.full_like(pts, xi, dtype=float), pts, color="black", s=10, alpha=0.6, zorder=5)

ax.set_xticks(x)
ax.set_xticklabels(cats, rotation=35, ha="right")
ax.set_ylabel(metric)
ax.set_title(f"{metric}: CLEAN (0%) vs korupcje 20% (± std i seedy)", fontweight="bold")
ax.grid(True, axis="y", linestyle="--", alpha=0.4)
ax.legend(fontsize=8)

# --- Panel 3: Względna degradacja (%) przy 20% per seed + error bars + kropki ---
ax = axes[2]
x3 = np.arange(len(corr_order))
for idx, m in enumerate(model_order):
    pos = x3 - 0.4 + w * (idx + 0.5)
    means, stds, raw_pts = [], [], []
    for c in corr_order:
        vals = dirty20[(dirty20["Model_Label"] == m) & (dirty20["Corruption"] == c)]["Rel_Deg_%"].to_numpy()
        means.append(np.mean(vals))
        stds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
        raw_pts.append(vals)

    ax.bar(pos, means, width=w, yerr=stds, capsize=2.5, color=color_map[m], alpha=0.85, label=m, error_kw={"elinewidth": 1})
    for xi, pts in zip(pos, raw_pts):
        ax.scatter(np.full_like(pts, xi, dtype=float), pts, color="black", s=10, alpha=0.6, zorder=5)

ax.axhline(0, color="black", linewidth=1)
ax.set_xticks(x3)
ax.set_xticklabels(corr_order, rotation=35, ha="right")
ax.set_ylabel(f"Degradacja {metric} (%)")
ax.set_title("Względna degradacja (%) przy 20% (± std i pojedyncze seedy)", fontweight="bold")
ax.grid(True, axis="y", linestyle="--", alpha=0.4)
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(plot_out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Zapisano wykres stabilności do '{plot_out}'.")

