"""Regional sales & logistics profitability: generate data -> checks -> analysis -> charts -> summary.

Usage:  python run.py
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis import (estimate_elasticity, price_scenario, quality_checks, region_pnl,
                          true_group_elasticity, warehouse_scenario, warehouse_summary)
from src.generate_data import ROOT, generate, load_config

warnings.filterwarnings("ignore")

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GREY = "#c9c9c9"
INK, INK2, GRIDC = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.8,
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left",
    "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False,
})
GROUP_COLORS = {"North": BLUE, "South": ORANGE, "Export": AQUA}


def chart_map(pnl, cfg, out):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.grid(False)
    for name, r in pnl.iterrows():
        ax.plot([cfg["plant"]["lon"], r["lon"]], [cfg["plant"]["lat"], r["lat"]], color=GRIDC, lw=1, zorder=1)
    vmax = pnl["contribution_per_m2"].max()
    sc = ax.scatter(pnl["lon"], pnl["lat"], s=pnl["m2"] / pnl["m2"].max() * 1600 + 60,
                    c=pnl["contribution_per_m2"], cmap="Blues", vmin=0, vmax=vmax,
                    edgecolors="white", linewidths=2, zorder=2)
    offsets = {"Bishkek": (-48, 22), "Chui": (30, 22), "Jalal-Abad": (-52, 10), "Osh": (0, -30)}
    for name, r in pnl.iterrows():
        ax.annotate(f"{name}\n${r['contribution_per_m2']:.2f}/m²", (r["lon"], r["lat"]),
                    xytext=offsets.get(name, (0, -28)), textcoords="offset points",
                    ha="center", va="center", fontsize=8, color=INK)
    ax.plot(cfg["plant"]["lon"], cfg["plant"]["lat"], marker="*", ms=16, color=ORANGE, mec="white", zorder=3)
    cb = fig.colorbar(sc, ax=ax, shrink=0.7)
    cb.set_label("Contribution per m² (USD)", color=INK2)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Contribution per m² by region (bubble size = volume, ★ = plant)")
    ax.set_aspect(1.3)
    fig.savefig(out / "01_region_map.png")
    plt.close(fig)


def chart_price_stack(pnl, out):
    p = pnl.sort_values("contribution_per_m2")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    y = np.arange(len(p))
    ax.barh(y, p["cogs_per_m2"], color=GREY, height=0.62, label="Production cost")
    ax.barh(y, p["freight_per_m2"], left=p["cogs_per_m2"], color=ORANGE, height=0.62, label="Freight")
    ax.barh(y, p["contribution_per_m2"], left=p["cogs_per_m2"] + p["freight_per_m2"], color=BLUE,
            height=0.62, label="Contribution")
    for i, (_, r) in enumerate(p.iterrows()):
        ax.text(r["revenue_per_m2"] + 0.04, i, f"{r['margin_pct']:.0f}% margin", va="center", fontsize=8, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(p.index)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, p["revenue_per_m2"].max() * 1.22)
    ax.set_xlabel("USD per m² (bar length = average net selling price)")
    ax.set_title("What each m² sold earns, by region")
    ax.legend(loc="lower right", fontsize=9, ncol=3, bbox_to_anchor=(1, -0.28))
    fig.savefig(out / "02_price_breakdown.png")
    plt.close(fig)


def chart_truck_day(pnl, out):
    p = pnl.sort_values("contribution_per_truck_day")
    fig, ax = plt.subplots(figsize=(9, 4.4))
    colors = [GROUP_COLORS[g] for g in p["group"]]
    ax.barh(p.index, p["contribution_per_truck_day"], color=colors, height=0.62)
    for i, v in enumerate(p["contribution_per_truck_day"]):
        ax.text(v + 40, i, f"${v:,.0f}", va="center", fontsize=8, color=INK)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, p["contribution_per_truck_day"].max() * 1.15)
    ax.set_xlabel("Contribution per truck-day (USD)")
    ax.set_title("Where a truck earns the most per day on the road")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=g) for g, c in GROUP_COLORS.items()], loc="lower right")
    fig.savefig(out / "03_contribution_per_truck_day.png")
    plt.close(fig)


def chart_elasticity(el, true_e, out):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(el))[::-1]
    ax.hlines(y, el["ci_low"], el["ci_high"], color=BLUE, lw=2)
    ax.plot(el["elasticity"], y, "o", color=BLUE, ms=8, mec="white", mew=2, label="Estimate with 95% CI")
    ax.plot([true_e[s] for s in el["segment"]], y, "|", color=ORANGE, ms=18, mew=2.5,
            label="True value planted in the data")
    for yi, (_, r) in zip(y, el.iterrows()):
        ax.text(r["ci_high"] + 0.05, yi, f"{r['elasticity']:.2f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(el["segment"])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Price elasticity of demand (% volume change per 1% price change)")
    ax.set_title("Estimated price elasticity by market")
    ax.set_ylim(-0.6, len(el) - 0.4)
    ax.legend(loc="upper center", fontsize=9, ncol=2, bbox_to_anchor=(0.5, -0.2))
    fig.savefig(out / "04_price_elasticity.png")
    plt.close(fig)


def chart_price_scenario(ps, increase, out):
    p = ps.sort_values("contribution_change_pct")
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.barh(p.index, p["contribution_change_pct"], color=[GROUP_COLORS[g] for g in p["group"]], height=0.62)
    for i, (_, r) in enumerate(p.iterrows()):
        ax.text(r["contribution_change_pct"] + 0.8, i,
                f"{r['contribution_change_pct']:+.0f}% profit, {r['volume_change_pct']:+.0f}% volume",
                va="center", fontsize=8, color=INK)
    ax.axvline(0, color=INK, lw=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(min(0, p["contribution_change_pct"].min()) - 2, p["contribution_change_pct"].max() * 1.45)
    ax.set_xlabel("Change in contribution (%)")
    ax.set_title(f"Effect of a {increase:.0%} regional price increase (e.g. a freight surcharge)")
    fig.savefig(out / "05_price_increase_scenario.png")
    plt.close(fig)


def chart_warehouse(w, ws, out):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    labels = ["Direct delivery\nfrom plant", "Southern hub\n(Osh)"]
    direct = ws["direct_cost_per_year"] / 1e3
    parts = [w["trunk_per_year"].sum() / 1e3, w["last_mile_per_year"].sum() / 1e3,
             w["handling_per_year"].sum() / 1e3, ws["hub_fixed_cost"] / 1e3]
    names = ["Full trucks to hub", "Local delivery", "Handling", "Hub fixed cost"]
    colors = [BLUE, AQUA, YELLOW, GREY]
    ax.barh(1, direct, color=ORANGE, height=0.55)
    ax.text(direct + 8, 1, f"${direct:,.0f}k", va="center", fontsize=9, color=INK)
    left = 0
    for v, n, c in zip(parts, names, colors):
        ax.barh(0, v, left=left, color=c, height=0.55, label=n)
        left += v
    ax.text(left + 8, 0, f"${left:,.0f}k", va="center", fontsize=9, color=INK)
    ax.set_yticks([1, 0])
    ax.set_yticklabels(labels)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(direct, left) * 1.15)
    ax.set_xlabel("Annual logistics cost for Osh, Jalal-Abad and Batken (USD thousands)")
    ax.set_title("Would a southern warehouse pay off?")
    ax.legend(loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.3))
    fig.savefig(out / "06_warehouse_scenario.png")
    plt.close(fig)


def main():
    cfg = load_config()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (ROOT / "data").mkdir(exist_ok=True)

    df = generate(cfg)
    df.to_csv(ROOT / "data" / "orders.csv", index=False)
    qc = quality_checks(df)
    if not qc["passed"]:
        raise SystemExit(f"Data-quality checks failed: {qc}")

    pnl = region_pnl(df, cfg)
    el = estimate_elasticity(df)
    true_e = true_group_elasticity(pnl)
    increase = 0.05
    ps = price_scenario(pnl, el, increase)
    w = warehouse_scenario(df, cfg)
    ws = warehouse_summary(w, cfg)

    pnl.to_csv(out / "region_pnl.csv")
    el.to_csv(out / "elasticity.csv", index=False)
    ps.to_csv(out / "price_scenario.csv")
    w.to_csv(out / "warehouse_scenario.csv")

    chart_map(pnl, cfg, out)
    chart_price_stack(pnl, out)
    chart_truck_day(pnl, out)
    chart_elasticity(el, true_e, out)
    chart_price_scenario(ps, increase, out)
    chart_warehouse(w, ws, out)

    years = df["month"].nunique() / 12
    totals = {"m2_per_year": df["m2"].sum() / years, "revenue_per_year": df["revenue"].sum() / years,
              "contribution_per_year": pnl["contribution"].sum() / years,
              "freight_per_year": df["freight"].sum() / years}
    summary = {"data_quality": qc, "totals": totals,
               "regions": pnl.drop(columns=["lat", "lon"]).round(3).reset_index().to_dict(orient="records"),
               "elasticity": el.round(3).to_dict(orient="records"),
               "true_elasticity": {k: round(v, 3) for k, v in true_e.items()},
               "price_increase": increase,
               "price_scenario": ps.round(3).reset_index().to_dict(orient="records"),
               "warehouse": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in ws.items()}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    write_markdown(pnl, el, true_e, ps, ws, totals, increase, years, out / "summary.md")
    print((out / "summary.md").read_text())


def write_markdown(pnl, el, true_e, ps, ws, totals, increase, years, path):
    L = ["# Results summary", "",
         f"Synthetic data: {years:.0f} years of dealer x month x product orders. All money in USD.", "",
         f"Totals per year: {totals['m2_per_year'] / 1e6:.2f} million m², revenue ${totals['revenue_per_year'] / 1e6:.1f}M, "
         f"freight ${totals['freight_per_year'] / 1e6:.2f}M, contribution ${totals['contribution_per_year'] / 1e6:.2f}M.", "",
         "## Profitability by region (ranked by contribution per truck-day)", "",
         "| Region | km | Volume (k m²/yr) | Net price /m² | Freight /m² | Contribution /m² | Margin | Contribution per truck-day |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in pnl.iterrows():
        L.append(f"| {name} | {r['km']:.0f} | {r['m2'] / years / 1e3:,.0f} | {r['revenue_per_m2']:.2f} | "
                 f"{r['freight_per_m2']:.2f} | {r['contribution_per_m2']:.2f} | {r['margin_pct']:.0f}% | "
                 f"{r['contribution_per_truck_day']:,.0f} |")
    L += ["", "## Price elasticity", "", "| Market | Estimate | 95% CI | True value (synthetic) |", "|---|---:|---:|---:|"]
    for _, r in el.iterrows():
        L.append(f"| {r['segment']} | {r['elasticity']:.2f} | {r['ci_low']:.2f} to {r['ci_high']:.2f} | {true_e[r['segment']]:.2f} |")
    L += ["", f"## A {increase:.0%} price increase by region", "",
          "| Region | Volume change | Contribution change | Contribution change (USD/yr) |", "|---|---:|---:|---:|"]
    for name, r in ps.iterrows():
        L.append(f"| {name} | {r['volume_change_pct']:+.1f}% | {r['contribution_change_pct']:+.1f}% | "
                 f"{r['contribution_change'] / years:+,.0f} |")
    L += ["", "## Southern warehouse (Osh hub)", "",
          f"- Direct delivery today: ${ws['direct_cost_per_year']:,.0f} per year.",
          f"- With a hub: ${ws['hub_cost_per_year']:,.0f} per year, including ${ws['hub_fixed_cost']:,.0f} fixed cost.",
          f"- Annual saving: ${ws['annual_saving']:,.0f}. The hub pays off if its fixed cost is below "
          f"${ws['breakeven_fixed_cost']:,.0f}"
          + (f", or once southern volume grows by {ws['breakeven_volume_growth_pct']:.0f}%." if ws["breakeven_volume_growth_pct"] else ".")]
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
