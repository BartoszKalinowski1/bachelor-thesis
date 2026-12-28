from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SRC = Path(__file__).resolve().parent
FIG_DIR = SRC.parent / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SRC / "results_all.csv")
sb = df[(df["Dataset"] == "sberbank-housing") & (df["Variant"] != "untuned")].copy()

# Normalizacja Coverage_90 do [0, 1] jeśli było w %
if sb["Coverage_90"].dropna().max() > 1.5:
    sb["Coverage_90"] = sb["Coverage_90"] / 100.0

# Liczenie względnej degradacji RMSE (%) względem clean dla tego samego (Model, Seed)
clean = sb[sb["Corruption"] == "clean"][["Model", "Seed", "RMSE", "MAE"]].rename(
    columns={"RMSE": "RMSE_clean", "MAE": "MAE_clean"}
)
sb = sb.merge(clean, on=["Model", "Seed"], how="left")
sb["RMSE_deg_pct"] = (sb["RMSE"] - sb["RMSE_clean"]) / sb["RMSE_clean"] * 100.0
sb["MAE_deg_pct"] = (sb["MAE"] - sb["MAE_clean"]) / sb["MAE_clean"] * 100.0

MAIN_MODELS = [
    "Kumo Tabular (large, est=16)",
    "Kumo Tabular (medium, est=8)",
    "CatBoost",
    "LightGBM",
    "XGBoost",
]
CORR_ORDER = ["mcar", "mar", "mnar", "numeric_noise", "scale_error", "category_noise", "label_noise"]
CORR_LABELS = {
    "mcar": "MCAR",
    "mar": "MAR",
    "mnar": "MNAR",
    "numeric_noise": "Numeric noise",
    "scale_error": "Scale error",
    "category_noise": "Category noise",
    "label_noise": "Label noise",
}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

# --- 1. HEATMAPA degradacji RMSE przy 20% ---
sub20 = sb[(sb["Model"].isin(MAIN_MODELS)) & (sb["Level"] == 0.2)]
piv = sub20.pivot_table(index="Model", columns="Corruption", values="RMSE_deg_pct", aggfunc="mean")
piv = piv.reindex(index=MAIN_MODELS, columns=CORR_ORDER)

fig, ax = plt.subplots(figsize=(7.5, 3.2))
im = ax.imshow(piv.values, aspect="auto", cmap="YlOrRd")
ax.set_xticks(range(len(CORR_ORDER)))
ax.set_xticklabels([CORR_LABELS[c] for c in CORR_ORDER], rotation=25, ha="right")
ax.set_yticks(range(len(MAIN_MODELS)))
ax.set_yticklabels(MAIN_MODELS)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        val = piv.values[i, j]
        ax.text(
            j, i, f"{val:+.1f}%", ha="center", va="center", fontsize=8,
            color="white" if val > np.nanmax(piv.values) * 0.6 else "black",
        )
fig.colorbar(im, ax=ax, label="RMSE degradation (%)")
fig.tight_layout()
fig.savefig(FIG_DIR / "sberbank_heatmap_20pct.pdf", bbox_inches="tight")
plt.close(fig)

# --- 2. KRZYWE DEGRADACJI (0%, 10%, 20%) ---
fig, axes = plt.subplots(2, 4, figsize=(11, 5.2), sharey=True)
axes = axes.flatten()
for idx, corr in enumerate(CORR_ORDER):
    ax = axes[idx]
    for m in MAIN_MODELS:
        d0 = sb[(sb["Model"] == m) & (sb["Corruption"] == "clean")]["RMSE_deg_pct"]
        d1 = sb[(sb["Model"] == m) & (sb["Corruption"] == corr) & (sb["Level"] == 0.1)]["RMSE_deg_pct"]
        d2 = sb[(sb["Model"] == m) & (sb["Corruption"] == corr) & (sb["Level"] == 0.2)]["RMSE_deg_pct"]
        xs = [0, 10, 20]
        means = [d0.mean(), d1.mean(), d2.mean()]
        stds = [0.0, d1.std(), d2.std()]
        ax.plot(xs, means, marker="o", label=m, linewidth=1.6)
        ax.fill_between(xs, np.array(means) - np.array(stds), np.array(means) + np.array(stds), alpha=0.15)
    ax.set_title(CORR_LABELS[corr], fontsize=9)
    ax.set_xticks([0, 10, 20])
    ax.grid(alpha=0.25, linestyle="--")
axes[-1].axis("off")
handles, labels = axes[0].get_legend_handles_labels()
axes[-1].legend(handles, labels, loc="center", frameon=False, fontsize=8.5)
fig.supxlabel("Corruption level (%)")
fig.supylabel("RMSE degradation vs. clean (%)")
fig.tight_layout()
fig.savefig(FIG_DIR / "sberbank_degradation_curves.pdf", bbox_inches="tight")
plt.close(fig)

# --- 3. ABLACJA KUMO (liczba estymatorów vs RMSE clean & średni dirty) ---
kumo = sb[sb["Family"] == "Foundation"].copy()
kumo["State"] = np.where(kumo["Corruption"] == "clean", "Clean", "Dirty (mean 10-20%)")
ab = kumo.groupby(["Kumo_Size", "Num_Estimators", "State"])["RMSE"].agg(["mean", "std"]).reset_index()

fig, ax = plt.subplots(figsize=(5.5, 3.3))
for (size, state), g in ab.groupby(["Kumo_Size", "State"]):
    g = g.sort_values("Num_Estimators")
    ls = "-" if state == "Clean" else "--"
    ax.errorbar(
        g["Num_Estimators"], g["mean"], yerr=g["std"], marker="o", linestyle=ls,
        label=f"{size} ({state})", capsize=3,
    )
ax.set_xscale("log", base=2)
ax.set_xticks([1, 2, 4, 8, 16])
ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
ax.set_xlabel("Number of estimators")
ax.set_ylabel("RMSE")
ax.grid(alpha=0.25, linestyle="--")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(FIG_DIR / "sberbank_kumo_ablation.pdf", bbox_inches="tight")
plt.close(fig)

# --- 4. POKRYCIE 90% PI (jeśli są dane) ---
cov_df = sb[(sb["Model"].isin(MAIN_MODELS)) & (sb["Coverage_90"].notna())]
if not cov_df.empty:
    cpiv = cov_df[cov_df["Level"].isin([0.0, 0.2])].pivot_table(
        index="Corruption", columns="Model", values="Coverage_90", aggfunc="mean"
    ).reindex(["clean"] + CORR_ORDER)
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    cpiv.plot(kind="bar", ax=ax, width=0.75)
    ax.axhline(0.90, color="black", linestyle="--", linewidth=1, label="Nominal 90%")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("90% PI coverage")
    ax.set_xlabel("")
    ax.set_xticklabels(["Clean"] + [CORR_LABELS[c] for c in CORR_ORDER], rotation=25, ha="right")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "sberbank_coverage90.pdf", bbox_inches="tight")
    plt.close(fig)

# --- 5. TABELA LATEX + PODSUMOWANIE DO TERMINALA ---
clean_tbl = sb[sb["Corruption"] == "clean"].groupby("Model").agg(
    RMSE_clean=("RMSE", "mean"),
    RMSE_std=("RMSE", "std"),
    MAE_clean=("MAE", "mean"),
    Cov90_clean=("Coverage_90", "mean"),
    Pred_s=("Pred_Time_Sec", "mean"),
)
deg10 = sb[sb["Level"] == 0.1].groupby("Model")["RMSE_deg_pct"].mean().rename("Deg_10pct")
deg20 = sb[sb["Level"] == 0.2].groupby("Model")["RMSE_deg_pct"].mean().rename("Deg_20pct")
summary = clean_tbl.join([deg10, deg20]).sort_values("RMSE_clean")

tex_tbl = summary.copy().rename(columns={
    "RMSE_clean": "RMSE",
    "RMSE_std": "SD",
    "MAE_clean": "MAE",
    "Cov90_clean": r"Cov.\ 90\%",
    "Pred_s": "Pred. (s)",
    "Deg_10pct": r"Deg.\ 10\%",
    "Deg_20pct": r"Deg.\ 20\%",
})

fmt = {
    "RMSE": "{:.4f}".format,
    "SD": "{:.4f}".format,
    "MAE": "{:.4f}".format,
    r"Cov.\ 90\%": lambda x: "--" if pd.isna(x) else f"{x:.4f}",
    "Pred. (s)": "{:.2f}".format,
    r"Deg.\ 10\%": "{:+.2f}".format,
    r"Deg.\ 20\%": "{:+.2f}".format,
}

(FIG_DIR / "sberbank_summary_table.tex").write_text(
    tex_tbl.to_latex(formatters=fmt, escape=False), encoding="utf-8"
)

print("\n=== PODSUMOWANIE SBERBANK (context_only) ===")
print(summary.round(4).to_string())
print("\n=== DEGRADACJA RMSE (%) PRZY 20% PER KORUPCJA ===")
print(piv.round(2).to_string())

if not cov_df.empty:
    print("\n=== COVERAGE 90% (clean vs 20%) ===")
    print(cpiv.round(4).to_string())

print(f"\nWygenerowano pliki w: {FIG_DIR}")