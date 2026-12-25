"""Analiza stabilności (5 seedów), kalibracji i ablacji Kumo Tabular na sberbank-housing."""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
SIZE_RANK = {"small": 0, "medium": 1, "large": 2}


def load_dataframe(csv_path: Path, results_dir: Path) -> pd.DataFrame:
    if csv_path.exists():
        return pd.read_csv(csv_path)

    files = sorted(glob.glob(str(results_dir / "*.json")))
    assert files, f"Brak pliku '{csv_path}' oraz brak JSON-ów w '{results_dir}'."

    rows: list[dict] = []
    for fp in files:
        obj = json.loads(Path(fp).read_text(encoding="utf-8"))
        if isinstance(obj, dict) and "records" in obj:
            rows.extend(obj["records"])
        else:
            rows.append(obj)

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    print(f"Zbudowano '{csv_path.name}' z {len(files)} plików JSON ({len(df)} wierszy).")
    return df


def fmt_ms(s: pd.Series) -> str:
    return f"{s.mean():.5f} ± {s.std(ddof=1):.5f}" if len(s) > 1 else f"{s.mean():.5f}"


def fmt_pct(s: pd.Series) -> str:
    return f"{s.mean():+.2f}% ± {s.std(ddof=1):.2f}%" if len(s) > 1 else f"{s.mean():+.2f}%"


def sort_models(df: pd.DataFrame, metric: str) -> list[str]:
    clean = df[df["Data_State"] == "clean"]
    meta = (
        df.groupby("Model_Label", as_index=False)
        .agg(
            Family=("Family", "first"),
            Kumo_Size=("Kumo_Size", "first"),
            Num_Estimators=("Num_Estimators", "first"),
        )
    )
    clean_mean = clean.groupby("Model_Label")[metric].mean()

    def key_fn(row: pd.Series) -> tuple:
        is_foundation = row["Family"] == "Foundation"
        if is_foundation:
            s_rank = SIZE_RANK.get(str(row["Kumo_Size"]).lower(), 99)
            est = int(row["Num_Estimators"]) if pd.notna(row["Num_Estimators"]) else 999
            return (0, s_rank, est, row["Model_Label"])
        return (1, 0, float(clean_mean.get(row["Model_Label"], np.inf)), row["Model_Label"])

    meta["_sort"] = meta.apply(key_fn, axis=1)
    return meta.sort_values("_sort")["Model_Label"].tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Podsumowanie wyników ablacji Kumo Sberbank.")
    parser.add_argument("--csv", type=Path, default=BASE_DIR / "kumo_sberbank_rysy.csv")
    parser.add_argument("--results-dir", type=Path, default=BASE_DIR / "results")
    parser.add_argument("--out-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--metric", choices=["RMSE", "MAE"], default="RMSE")
    parser.add_argument("--dataset", default="sberbank-housing")
    args = parser.parse_args()

    df_raw = load_dataframe(args.csv, args.results_dir)
    if args.dataset in df_raw["Dataset"].astype(str).unique():
        df_raw = df_raw[df_raw["Dataset"].astype(str) == args.dataset]

    df = df_raw[df_raw["Variant"] != "untuned"].copy()
    metric = args.metric
    other_metric = "MAE" if metric == "RMSE" else "RMSE"
    has_cov = "Pokrycie 90%" in df.columns and df["Pokrycie 90%"].notna().any()

    df["Level"] = df["Level"].astype(float).round(4)
    df["Model_Label"] = np.where(
        df["Family"] == "Foundation",
        df["Model"].astype(str),
        df["Model"].astype(str) + " (" + df["Regime"].astype(str) + ")",
    )

    model_order = sort_models(df, metric)
    clean = df[df["Data_State"] == "clean"].copy()
    dirty = df[df["Data_State"] == "dirty"].copy()
    levels = sorted(dirty["Level"].unique().tolist())
    max_lvl = max(levels)

    # Degradacja liczona ODDZIELNIE dla każdego seeda względem jego własnego CLEAN (0%)
    clean_ref = (
        clean.groupby(["Model_Label", "Seed"], as_index=False)[metric]
        .mean()
        .rename(columns={metric: "Clean_Base"})
    )
    dirty = dirty.merge(clean_ref, on=["Model_Label", "Seed"], how="left")
    dirty["Delta"] = dirty[metric] - dirty["Clean_Base"]  # regresja: wyżej = gorzej
    dirty["Rel_Deg_%"] = 100.0 * dirty["Delta"] / dirty["Clean_Base"].abs().clip(lower=1e-9)

    # ------------------------------------------------------------------
    # TABELA 1: Czyste dane (0%) — mean ± std, min, max, rozpiętość
    # ------------------------------------------------------------------
    t1_rows = []
    for m in model_order:
        sub = clean[clean["Model_Label"] == m]
        row = {
            "Model": m,
            f"{metric} (mean ± std)": fmt_ms(sub[metric]),
            f"{other_metric} (mean ± std)": fmt_ms(sub[other_metric]),
            "Min": round(sub[metric].min(), 5),
            "Max": round(sub[metric].max(), 5),
            "Range": round(sub[metric].max() - sub[metric].min(), 5),
            "Pred_s": round(sub["Pred_Time_Sec"].mean(), 2),
        }
        if has_cov:
            row["Pokrycie_90%"] = fmt_ms(sub["Pokrycie 90%"])
        t1_rows.append(row)

    print("=" * 110)
    print(f"1. CZYSTE DANE (0%) — {args.dataset} | {clean['Seed'].nunique()} seedów | metryka główna: {metric}")
    print("=" * 110)
    print(pd.DataFrame(t1_rows).to_string(index=False))

    # ------------------------------------------------------------------
    # TABELA 2: Odporność i stabilność per seed
    # ------------------------------------------------------------------
    t2_rows = []
    for m in model_order:
        c_sub = clean[clean["Model_Label"] == m]
        d_all = dirty[dirty["Model_Label"] == m]
        d_max = d_all[d_all["Level"] == max_lvl]
        worst_corr_mean = d_max.groupby("Corruption")["Rel_Deg_%"].mean().max() if not d_max.empty else np.nan

        row = {"Model": m, f"Clean_0% ({metric})": fmt_ms(c_sub[metric])}
        for lv in levels:
            d_lv = d_all[d_all["Level"] == lv]
            row[f"Dirty_{lv:.0%} ({metric})"] = fmt_ms(d_lv.groupby("Seed")[metric].mean()) if not d_lv.empty else "-"
        row[f"Mean_Deg_{max_lvl:.0%}"] = fmt_pct(d_max["Rel_Deg_%"]) if not d_max.empty else "-"
        row[f"Worst_Corr_{max_lvl:.0%}"] = f"{worst_corr_mean:+.2f}%" if pd.notna(worst_corr_mean) else "-"
        row["Worst_Run"] = f"{d_all['Rel_Deg_%'].max():+.2f}%" if not d_all.empty else "-"
        row["Best_Run"] = f"{d_all['Rel_Deg_%'].min():+.2f}%" if not d_all.empty else "-"
        t2_rows.append(row)

    print("\n" + "=" * 110)
    print(f"2. ODPORNOŚĆ I STABILNOŚĆ PER SEED — {metric} (dodatni % = pogorszenie, niższe std = stabilniej)")
    print("=" * 110)
    print(pd.DataFrame(t2_rows).to_string(index=False))

    # ------------------------------------------------------------------
    # TABELA 3: Względna degradacja (%) przy max_lvl po typie korupcji
    # ------------------------------------------------------------------
    dirty_max = dirty[dirty["Level"] == max_lvl].copy()
    corr_order = sorted(dirty_max["Corruption"].unique())

    t3 = pd.DataFrame(index=corr_order + ["ŚREDNIA"], columns=model_order)
    for m in model_order:
        sub_m = dirty_max[dirty_max["Model_Label"] == m]
        for c in corr_order:
            vals = sub_m[sub_m["Corruption"] == c]["Rel_Deg_%"]
            t3.loc[c, m] = f"{vals.mean():+.2f}% ± {vals.std(ddof=1):.2f}% [{vals.min():+.1f}, {vals.max():+.1f}]"
        t3.loc["ŚREDNIA", m] = fmt_pct(sub_m["Rel_Deg_%"])

    print("\n" + "=" * 110)
    print(f"3. DEGRADACJA WZGLĘDNA {metric} (%) PRZY {max_lvl:.0%} BŁĘDÓW: mean ± std [min, max] po seedach")
    print("=" * 110)
    print(t3.to_string())

    # ------------------------------------------------------------------
    # TABELA 4: Kalibracja (Pokrycie 90%) przy 0%, 10%, 20%
    # ------------------------------------------------------------------
    if has_cov:
        t4_rows = []
        for m in model_order:
            row = {"Model": m, "Clean_0%": fmt_ms(clean[clean["Model_Label"] == m]["Pokrycie 90%"])}
            for lv in levels:
                sub_lv = dirty[(dirty["Model_Label"] == m) & (dirty["Level"] == lv)]
                row[f"Dirty_{lv:.0%}"] = fmt_ms(sub_lv.groupby("Seed")["Pokrycie 90%"].mean())
            t4_rows.append(row)
        print("\n" + "=" * 110)
        print("4. KALIBRACJA PRZEDZIAŁÓW PREDYKCYJNYCH — Pokrycie 90% (cel nominalny: 0.9000)")
        print("=" * 110)
        print(pd.DataFrame(t4_rows).to_string(index=False))

    # ------------------------------------------------------------------
    # WYKRES 1: Stabilność i degradacja (3 panele jak u Bartka)
    # ------------------------------------------------------------------
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cmap = plt.get_cmap("tab10")
    color_map = {m: cmap(i % 10) for i, m in enumerate(model_order)}

    fig, axes = plt.subplots(1, 3, figsize=(23, 6.2), dpi=150)

    # Panel 1: 0% -> 10% -> 20%
    ax = axes[0]
    all_lvls = [0.0] + levels
    x_base = np.arange(len(all_lvls), dtype=float)
    offsets = np.linspace(-0.10, 0.10, len(model_order)) if len(model_order) > 1 else [0.0]

    for idx, m in enumerate(model_order):
        means, stds = [], []
        for lv in all_lvls:
            if lv == 0.0:
                s = clean[clean["Model_Label"] == m].groupby("Seed")[metric].mean()
            else:
                s = dirty[(dirty["Model_Label"] == m) & (dirty["Level"] == lv)].groupby("Seed")[metric].mean()
            means.append(s.mean())
            stds.append(s.std(ddof=1) if len(s) > 1 else 0.0)
        marker = "D" if "large" in m else ("s" if "medium" in m else "o")
        ax.errorbar(
            x_base + offsets[idx], means, yerr=stds,
            marker=marker, linewidth=1.9, markersize=5.5, capsize=3.5,
            color=color_map[m], label=m,
        )
    ax.set_xticks(x_base)
    ax.set_xticklabels([f"{lv:.0%}" for lv in all_lvls])
    ax.set_xlabel("Poziom korupcji")
    ax.set_ylabel(metric)
    ax.set_title(f"Czyste vs Brudne ({metric}, mean ± std po seedach)", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel 2: Bezwzględne wartości (CLEAN vs max_lvl) + kropki seedów
    ax = axes[1]
    cats = ["CLEAN (0%)"] + corr_order
    x2 = np.arange(len(cats))
    w = 0.82 / max(len(model_order), 1)

    for idx, m in enumerate(model_order):
        pos = x2 - 0.41 + w * (idx + 0.5)
        means, stds, raw_pts = [], [], []
        for c in cats:
            vals = (
                clean[clean["Model_Label"] == m][metric].to_numpy()
                if c == "CLEAN (0%)"
                else dirty_max[(dirty_max["Model_Label"] == m) & (dirty_max["Corruption"] == c)][metric].to_numpy()
            )
            means.append(np.mean(vals))
            stds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
            raw_pts.append(vals)
        ax.bar(pos, means, width=w, yerr=stds, capsize=2, color=color_map[m], alpha=0.85, error_kw={"elinewidth": 0.9})
        for xi, pts in zip(pos, raw_pts):
            ax.scatter(np.full_like(pts, xi, dtype=float), pts, color="black", s=8, alpha=0.55, zorder=5)

    ax.set_xticks(x2)
    ax.set_xticklabels(cats, rotation=35, ha="right")
    ax.set_ylabel(metric)
    ax.set_title(f"{metric}: CLEAN (0%) vs korupcje {max_lvl:.0%} (± std i seedy)", fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)

    # Panel 3: Względna degradacja (%) przy max_lvl per seed + kropki
    ax = axes[2]
    x3 = np.arange(len(corr_order))
    for idx, m in enumerate(model_order):
        pos = x3 - 0.41 + w * (idx + 0.5)
        means, stds, raw_pts = [], [], []
        for c in corr_order:
            vals = dirty_max[(dirty_max["Model_Label"] == m) & (dirty_max["Corruption"] == c)]["Rel_Deg_%"].to_numpy()
            means.append(np.mean(vals))
            stds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
            raw_pts.append(vals)
        ax.bar(pos, means, width=w, yerr=stds, capsize=2, color=color_map[m], alpha=0.85, error_kw={"elinewidth": 0.9})
        for xi, pts in zip(pos, raw_pts):
            ax.scatter(np.full_like(pts, xi, dtype=float), pts, color="black", s=8, alpha=0.55, zorder=5)

    ax.axhline(0, color="black", linewidth=0.9)
    ax.set_xticks(x3)
    ax.set_xticklabels(corr_order, rotation=35, ha="right")
    ax.set_ylabel(f"Degradacja {metric} (%)")
    ax.set_title(f"Względna degradacja (%) przy {max_lvl:.0%} (± std i seedy)", fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(model_order), 4), bbox_to_anchor=(0.5, 1.07), frameon=True, fontsize=9)
    plt.tight_layout()
    plot1 = args.out_dir / f"sberbank_stability_{metric.lower()}.png"
    plt.savefig(plot1, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\nZapisano wykres stabilności -> {plot1}")

    # ------------------------------------------------------------------
    # WYKRES 2: Skalowanie Num_Estimators, czas vs jakość oraz Pokrycie 90%
    # ------------------------------------------------------------------
    kumo_df = df[df["Family"] == "Foundation"].copy()
    if not kumo_df.empty:
        fig2, axes2 = plt.subplots(1, 3 if has_cov else 2, figsize=(20 if has_cov else 14, 5.4), dpi=150)
        size_colors = {"small": "#2ca02c", "medium": "#1f77b4", "large": "#d62728"}

        # Panel A: Skalowanie po Num_Estimators (clean vs dirty max_lvl)
        ax = axes2[0]
        for size in sorted(kumo_df["Kumo_Size"].dropna().unique(), key=lambda s: SIZE_RANK.get(str(s), 99)):
            sub_s = kumo_df[kumo_df["Kumo_Size"] == size]
            ests = sorted(sub_s["Num_Estimators"].unique())
            c_m, c_sd, d_m, d_sd = [], [], [], []
            for e in ests:
                sc = sub_s[(sub_s["Num_Estimators"] == e) & (sub_s["Data_State"] == "clean")].groupby("Seed")[metric].mean()
                sd = sub_s[(sub_s["Num_Estimators"] == e) & (sub_s["Level"] == max_lvl)].groupby("Seed")[metric].mean()
                c_m.append(sc.mean()); c_sd.append(sc.std(ddof=1))
                d_m.append(sd.mean()); d_sd.append(sd.std(ddof=1))
            col = size_colors.get(size, "gray")
            ax.errorbar(ests, c_m, yerr=c_sd, color=col, linestyle="-", marker="o", linewidth=2, capsize=3.5, label=f"{size} (clean 0%)")
            ax.errorbar(ests, d_m, yerr=d_sd, color=col, linestyle="--", marker="D", linewidth=1.8, capsize=3.5, label=f"{size} (dirty {max_lvl:.0%})")
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(kumo_df["Num_Estimators"].unique()))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("Num_Estimators")
        ax.set_ylabel(metric)
        ax.set_title(f"Skalowanie Kumo: {metric} vs liczba estymatorów", fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)

        # Panel B: Kompromis czas predykcji vs jakość (clean & dirty max_lvl)
        ax = axes2[1]
        for size in sorted(kumo_df["Kumo_Size"].dropna().unique(), key=lambda s: SIZE_RANK.get(str(s), 99)):
            sub_s = kumo_df[kumo_df["Kumo_Size"] == size]
            col = size_colors.get(size, "gray")
            for state_lbl, mask, ls, mk in [
                (f"{size} clean", sub_s["Data_State"] == "clean", "-", "o"),
                (f"{size} dirty {max_lvl:.0%}", sub_s["Level"] == max_lvl, "--", "D"),
            ]:
                pts = sub_s[mask].groupby("Num_Estimators", as_index=False)[["Pred_Time_Sec", metric]].mean().sort_values("Num_Estimators")
                ax.plot(pts["Pred_Time_Sec"], pts[metric], color=col, linestyle=ls, marker=mk, linewidth=1.8, label=state_lbl)
                for _, r in pts.iterrows():
                    ax.annotate(f"e={int(r['Num_Estimators'])}", (r["Pred_Time_Sec"], r[metric]), textcoords="offset points", xytext=(4, 4), fontsize=7.5)
        ax.set_xlabel("Średni czas predykcji na jednostkę [s] (V100)")
        ax.set_ylabel(metric)
        ax.set_title(f"Kompromis koszt–jakość ({metric} vs czas GPU)", fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)

        # Panel C: Kalibracja Pokrycie 90%
        if has_cov:
            ax = axes2[2]
            for idx, m in enumerate(model_order):
                means, stds = [], []
                for lv in all_lvls:
                    if lv == 0.0:
                        s = clean[clean["Model_Label"] == m].groupby("Seed")["Pokrycie 90%"].mean()
                    else:
                        s = dirty[(dirty["Model_Label"] == m) & (dirty["Level"] == lv)].groupby("Seed")["Pokrycie 90%"].mean()
                    means.append(s.mean())
                    stds.append(s.std(ddof=1) if len(s) > 1 else 0.0)
                marker = "D" if "large" in m else "s"
                ax.errorbar(
                    x_base + offsets[idx], means, yerr=stds,
                    marker=marker, linewidth=1.9, markersize=5.5, capsize=3.5,
                    color=color_map[m], label=m,
                )
            ax.axhline(0.90, color="black", linestyle=":", linewidth=1.3, label="Cel nominalny (0.90)")
            ax.set_xticks(x_base)
            ax.set_xticklabels([f"{lv:.0%}" for lv in all_lvls])
            ax.set_xlabel("Poziom korupcji")
            ax.set_ylabel("Pokrycie 90%")
            ax.set_title("Kalibracja przedziałów predykcyjnych (Pokrycie 90%)", fontweight="bold")
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(fontsize=7.5)

        for ax in axes2:
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        plt.tight_layout()
        plot2 = args.out_dir / f"sberbank_ablation_calibration_{metric.lower()}.png"
        plt.savefig(plot2, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"Zapisano wykres ablacji i kalibracji -> {plot2}")


if __name__ == "__main__":
    main()