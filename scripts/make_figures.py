#!/usr/bin/env python3
"""Figures of the paper (PDF), from the run directories and the analysis files.

* convergence.pdf  -- validation loss per federated round (mean over clients and seeds), relative to its value
                      in the last round; one panel per dataset and partition, plus the 40-round SWaT runs.
                      FedeX is not drawn: it trains the same network with the same loss as FedAnomaly, so with
                      the same seed its training is identical (only the anomaly score differs);
* sensitivity.pdf  -- federated HAFedAD against the number of prototypes M (alpha = 0.5) and against the score
                      weight alpha (M chosen by silhouette), PA-F1 and AUPRC, one column per dataset and partition;
* scarce.pdf       -- process partitions trained with a fraction of the normal data (from analysis/scarce.csv):
                      local AUPRC and federated-minus-local AUPRC of every method, one column per dataset.

    python scripts/make_figures.py --results results --analysis analysis/all --out <paper>/figs
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import load_runs  # noqa: E402

# validated categorical slots (dataviz reference palette, light mode); HAFedAD takes slot 1
STYLE = {
    "hafedad": ("HAFedAD", "#257de0", "o"),
    "fedanomaly": ("FedAnomaly, FedeX", "#f47230", "s"),
    "fedex": ("FedeX", "#00b894", "^"),
    "lstmae": ("LSTM-AE", "#f2a600", "D"),
}
METRIC_STYLE = {"pa_f1": ("PA-$F_1$", "#257de0", "o"), "auprc": ("AUPRC", "#f47230", "s")}
BLOCKS = [("swat", "process"), ("swat", "functional"), ("swat", "temporal"),
          ("hai", "process"), ("batadal", "process"), ("batadal", "functional")]
DATASETS = {"swat": "SWaT", "hai": "HAI", "batadal": "BATADAL"}
TEXT, GRID = "#191919", "#e5e5e5"

plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 7, "axes.edgecolor": "#999999", "axes.labelcolor": TEXT, "xtick.color": "#666666",
    "ytick.color": "#666666", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "lines.linewidth": 1.4, "lines.markersize": 3.2,
    "pdf.fonttype": 42, "font.family": "DejaVu Sans",
})


def mean_curve(results: Path, dataset: str, partition: str, method: str, tag: str = "",
               seeds: list[int] | None = None) -> pd.Series:
    name = f"{method}-{tag}" if tag else method
    curves = []
    for path in sorted((results / dataset / partition / name / "federated").glob("seed*/rounds.csv")):
        if seeds is not None and int(path.parent.name[4:]) not in seeds:
            continue
        r = pd.read_csv(path)
        curves.append(r.groupby("round").val_loss.mean())
    return pd.concat(curves, axis=1).mean(axis=1)


def convergence(results: Path, out: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.3), sharey=True)
    panels = BLOCKS + [("swat", "process", "r40")]
    for ax, panel in zip(axes.flat, panels):
        dataset, partition = panel[:2]
        tag = panel[2] if len(panel) > 2 else ""
        for method, (label, color, marker) in STYLE.items():
            if method == "fedex":
                continue  # FedeX trains the same network with the same loss as FedAnomaly: identical curve
            # the 40-round panel uses seed 0, the only seed run for 40 rounds with every method
            c = mean_curve(results, dataset, partition, method, tag, seeds=[0] if tag else None)
            rel = c / c.iloc[-1]
            ax.plot(rel.index, rel.values, color=color, marker=marker, markevery=5 if not tag else 10,
                    label=label, clip_on=False)
        rounds = c.index.max()
        ax.set_xlim(1, rounds)
        ax.set_xticks([1, 10, 20] if rounds == 20 else [1, 10, 20, 30, 40])
        ax.axhline(1.0, color="#999999", linewidth=0.6, zorder=0)
        ax.set_yscale("log")
        ax.set_yticks([0.8, 1, 2, 4])
        ax.set_yticklabels(["0.8", "1", "2", "4"])
        ax.minorticks_off()
        title = f"{DATASETS[dataset]}, {partition}" + (" (40 rounds, seed 0)" if tag else "")
        ax.set_title(title, color=TEXT)
    for ax in axes[1]:
        ax.set_xlabel("Federated round")
    for ax in axes[:, 0]:
        ax.set_ylabel("Validation loss / final")
    leg_ax = axes.flat[-1]
    leg_ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    leg_ax.legend(handles, labels, loc="center", frameon=False)
    fig.tight_layout(pad=0.4, w_pad=0.6, h_pad=0.8)
    fig.savefig(out / "convergence.pdf")
    plt.close(fig)


def sensitivity(results: Path, out: Path) -> None:
    df, _ = load_runs(results)
    h = df[(df.method == "hafedad") & (df.tag == "") & (df["mode"] == "federated") & (df.eval_protocol == "persistent")
           & (df.seed.isin([0, 1, 2]))]
    fig, axes = plt.subplots(2, 6, figsize=(7.2, 3.0), sharey=True)
    for j, (dataset, partition) in enumerate(BLOCKS):
        b = h[(h.dataset == dataset) & (h.partition == partition)]
        # (a) number of prototypes at alpha = 0.5
        a = b[(b.score_mode == "combined") & (b.alpha == 0.5)]
        # (b) alpha with M chosen by silhouette; alpha = 1 is the reconstruction score
        sel = b[(b.n_prototypes == b.selected_m) | (b.score_mode == "reconstruction")].copy()
        sel["alpha"] = sel.alpha.fillna(1.0)
        sel = sel[sel.score_mode.isin(["combined", "prototype", "reconstruction"])]
        for metric, (label, color, marker) in METRIC_STYLE.items():
            m_curve = a.groupby(["n_prototypes", "seed"])[metric].mean().groupby(level=0).mean()
            axes[0, j].plot(m_curve.index, m_curve.values, color=color, marker=marker, label=label)
            a_curve = sel.groupby(["alpha", "seed"])[metric].mean().groupby(level=0).mean()
            axes[1, j].plot(a_curve.index, a_curve.values, color=color, marker=marker, label=label)
        axes[0, j].set_title(f"{DATASETS[dataset]}, {partition}", color=TEXT)
        axes[0, j].set_xticks([1, 2, 4, 6, 8])
        axes[1, j].set_xticks([0, 0.5, 1])
        axes[1, j].axvline(0.5, color="#999999", linewidth=0.6, linestyle=":", zorder=0)
        axes[0, j].set_xlabel("$M$ ($\\alpha=0.5$)")
        axes[1, j].set_xlabel("$\\alpha$ ($M$ by silhouette)")
    for ax in axes.flat:
        ax.set_ylim(0, 1)
    axes[0, 0].set_ylabel("Score")
    axes[1, 0].set_ylabel("Score")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(pad=0.4, w_pad=0.4, h_pad=0.8, rect=(0, 0, 1, 0.95))
    fig.savefig(out / "sensitivity.pdf")
    plt.close(fig)


def scarce(analysis: Path, out: Path) -> None:
    path = analysis / "scarce.csv"
    if not path.exists():
        return
    sc = pd.read_csv(path)
    sc = sc[(sc.partition == "process") & sc.variant.isin(STYLE)]
    datasets = [d for d in ("swat", "hai", "batadal") if d in set(sc.dataset)]
    fig, axes = plt.subplots(2, len(datasets), figsize=(2.4 * len(datasets), 3.3), squeeze=False)
    for j, dataset in enumerate(datasets):
        d = sc[sc.dataset == dataset].pivot_table(index=["variant", "pct"], columns="mode", values="auprc")
        pcts = sorted(d.index.get_level_values("pct").unique())
        for method, (label, color, marker) in STYLE.items():
            if method not in d.index.get_level_values("variant"):
                continue
            m = d.loc[method].sort_index()
            label = "FedAnomaly" if method == "fedanomaly" else label
            axes[0, j].plot(m.index, m.local, color=color, marker=marker, label=label, clip_on=False)
            axes[1, j].plot(m.index, m.federated - m.local, color=color, marker=marker, label=label, clip_on=False)
        axes[1, j].axhline(0.0, color="#999999", linewidth=0.6, zorder=0)
        axes[0, j].set_title(DATASETS[dataset], color=TEXT)
        for ax in axes[:, j]:
            ax.set_xscale("log")
            ax.set_xticks(pcts)
            ax.set_xticklabels([f"{p:g}%" for p in pcts])
            ax.minorticks_off()
        axes[1, j].set_xlabel("Normal training data")
    axes[0, 0].set_ylabel("Local AUPRC")
    axes[1, 0].set_ylabel("Federated $-$ local AUPRC")
    lim = max(abs(v) for ax in axes[1] for v in ax.get_ylim())
    for ax in axes[1]:
        ax.set_ylim(-lim, lim)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(pad=0.4, w_pad=0.8, h_pad=0.8, rect=(0, 0, 1, 0.93))
    fig.savefig(out / "scarce.pdf")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--analysis", type=Path, default=Path("analysis/all"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    convergence(args.results, args.out)
    sensitivity(args.results, args.out)
    scarce(args.analysis, args.out)
    print(f"figures written to {args.out}")


if __name__ == "__main__":
    main()
