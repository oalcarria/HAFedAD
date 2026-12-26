#!/usr/bin/env python3
"""Aggregate all runs under a results directory into tables and statistical tests.

Variability is reported at two levels, which are kept separate:
* across seeds  (training stochasticity): mean +- std of the per-run client-average;
* across clients (structural heterogeneity): mean over seeds of the per-run client std.

Statistical tests (federated configurations):
* paired Wilcoxon signed-rank tests of HAFedAD against every baseline, pairing by (seed, client),
  with Holm correction per block; also pooled over the structural partitions of each dataset and
  over all datasets;
* Friedman test across methods with (dataset, partition, seed) blocks.

Additional experiments (written only when their runs exist):
* scarce training data (tags f1, f5, f20, ...): the process partitions trained with a fraction of the normal
  data, with the full-data runs as the 100% point (scarce.csv, scarce_tests.csv);
* 40 federated rounds (tag r40) against the reported 20 rounds (rounds40.csv, rounds40_tests.csv,
  friedman_r40.json).

HAFedAD main configuration: alpha = 0.5 and the number of prototypes M chosen per client by the
silhouette of the k-means partition of normal latent representations (no attack labels).

Usage: python scripts/summarize.py results --out analysis
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

METRICS = ["pa_f1", "pw_f1", "auprc", "event_recall", "pa_precision", "pa_recall", "delay_sec", "alarm_rate"]
BASELINE_SCORE = {"fedanomaly": "reconstruction", "lstmae": "reconstruction", "fedex": "svdd"}
KEYS = ["dataset", "partition", "method", "tag", "mode"]
BASE_METHODS = [*BASELINE_SCORE, "hafedad"]
FRACTION_TAG = re.compile(r"^(?P<base>.*?)-?f(?P<pct>\d+(?:\.\d+)?)$")


def split_tag(tag: str) -> tuple[str, float]:
    """'f5' -> ('', 5.0), 'nocons-f20' -> ('nocons', 20.0), 'nocons' -> ('nocons', 100.0)."""
    m = FRACTION_TAG.match(tag or "")
    return (m["base"], float(m["pct"])) if m else (tag or "", 100.0)


def _train_steps(info: dict) -> float:
    """Normal training time steps of the dataset, from the size of the training data of each client."""
    cols, raw = info.get("clients", {}), info.get("raw_train_MB", {})
    vals = [raw[c] * 2**20 / (4 * len(cols[c])) for c in raw if cols.get(c)]
    return float(np.median(vals)) if vals else float("nan")


def load_runs(results: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics, runs = [], []
    for path in sorted(results.rglob("metrics.csv")):
        df = pd.read_csv(path)
        info = json.loads((path.parent / "run.json").read_text())
        selected = {
            client: max(sel["silhouette"], key=lambda m: sel["silhouette"][m])
            for client, sel in info.get("model_selection", {}).items()
            if sel.get("silhouette")
        }
        if (df["client"] == "global").any() and len(selected) == 1:
            # temporal partitioning: the global model is evaluated once, its selection is stored under the first client
            selected["global"] = next(iter(selected.values()))
        df["selected_m"] = df["client"].map(lambda c: int(selected[c]) if c in selected else np.nan)
        metrics.append(df)
        cfg = info["config"]
        runs.append(
            {
                **{k: cfg[k] for k in ("dataset", "partition", "method", "mode", "seed")},
                "tag": cfg.get("tag") or "",
                "train_seconds": info["train_seconds"],
                "communication_MB": info.get("communication_MB", 0.0),
                "bytes_per_message": info.get("bytes_per_message", 0),
                "raw_train_MB": sum(info.get("raw_train_MB", {}).values()),
                "train_windows": float(np.mean(list(info["n_train_windows"].values())))
                if info.get("n_train_windows") else float("nan"),
                "train_steps": _train_steps(info),
            }
        )
    if not metrics:
        raise SystemExit(f"no metrics.csv under {results}")
    df = pd.concat(metrics, ignore_index=True)
    df["tag"] = df["tag"].fillna("")
    if "eval_protocol" not in df:
        df["eval_protocol"] = "persistent"
    return df, pd.DataFrame(runs)


def reinit_check(df: pd.DataFrame) -> pd.DataFrame:
    """Effect of evaluating federated models with re-initialised client-specific layers
    (the evaluation protocol of the original implementation) on the same trained models."""
    sub = main_variant(df[(df["mode"] == "federated") & (df.tag == "")], keep_protocols=True)
    if sub.eval_protocol.nunique() < 2:
        return pd.DataFrame()
    g = sub.groupby(["dataset", "partition", "method", "eval_protocol", "seed"])[["pa_f1", "pw_f1", "auprc"]].mean()
    return g.groupby(level=[0, 1, 2, 3]).agg(["mean", "std"]).round(4).reset_index()


def main_variant(df: pd.DataFrame, fixed_m: int | None = None, keep_protocols: bool = False) -> pd.DataFrame:
    """One row per (run, client): the default score of every method."""
    if not keep_protocols:
        df = df[df.eval_protocol == "persistent"]
    parts = []
    for method, score in BASELINE_SCORE.items():
        parts.append(df[(df.method == method) & (df.score_mode == score)])
    h = df[(df.method == "hafedad") & (df.score_mode == "combined") & (df.alpha == 0.5)]
    h = h[h.n_prototypes == (fixed_m if fixed_m else h.selected_m)]
    parts.append(h)
    return pd.concat(parts, ignore_index=True)


def per_run(df: pd.DataFrame) -> pd.DataFrame:
    """Client-average and client-std of each metric for every run."""
    g = df.groupby(KEYS + ["seed"])[METRICS]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=0).add_suffix("_cstd"))
    return out.reset_index()


def seed_table(runs: pd.DataFrame, metric: str = "pa_f1") -> pd.DataFrame:
    g = runs.groupby(KEYS)
    table = pd.DataFrame(
        {
            "n_seeds": g["seed"].nunique(),
            f"{metric}": g[f"{metric}_mean"].mean(),
            f"{metric}_seed_std": g[f"{metric}_mean"].std(ddof=1),
            f"{metric}_client_std": g[f"{metric}_cstd"].mean(),
        }
    )
    lo, hi = zip(*[bootstrap_ci(v.to_numpy()) for _, v in g[f"{metric}_mean"]])
    table[f"{metric}_ci_lo"], table[f"{metric}_ci_hi"] = lo, hi
    return table.reset_index()


def bootstrap_ci(values: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    if len(values) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def holm(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    adjusted, running = np.empty(len(pvalues)), 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[idx])
        adjusted[idx] = min(running, 1.0)
    return adjusted.tolist()


STRUCTURAL = ("process", "functional")


def _wilcoxon_block(sub: pd.DataFrame, metric: str, pair_keys: list[str], dataset: str, partition: str) -> list[dict]:
    """HAFedAD (federated) vs each federated baseline and vs local HAFedAD within one block, Holm-corrected."""
    ref = sub[(sub.method == "hafedad") & (sub["mode"] == "federated")].set_index(pair_keys)[metric]
    comparisons = [(m, "federated") for m in BASELINE_SCORE] + [("hafedad", "local")]
    block = []
    for method, mode in comparisons:
        other = sub[(sub.method == method) & (sub["mode"] == mode)].set_index(pair_keys)[metric]
        paired = pd.concat([ref, other], axis=1, join="inner").dropna()
        if len(paired) < 3:
            continue
        diff = paired.iloc[:, 0] - paired.iloc[:, 1]
        p = stats.wilcoxon(diff, zero_method="zsplit").pvalue if (diff != 0).any() else 1.0
        block.append(
            {
                "dataset": dataset, "partition": partition, "metric": metric,
                "comparison": f"hafedad-federated vs {method}-{mode}",
                "n_pairs": len(paired), "mean_diff": float(diff.mean()),
                "wins": int((diff > 0).sum()), "losses": int((diff < 0).sum()), "p": float(p),
            }
        )
    for row, p_adj in zip(block, holm([r["p"] for r in block])):
        row["p_holm"] = p_adj
    return block


def wilcoxon_tests(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Paired Wilcoxon signed-rank tests at three levels of pooling.

    * per dataset and partition, pairs = (seed, client);
    * per dataset over the structural partitions, pairs = (partition, seed, client);
    * over all datasets and structural partitions, pairs = (dataset, partition, seed, client).
    The pooled levels matter with few seeds: a two-client partition gives only 2 x n_seeds pairs,
    too few for the test to reach significance after Holm correction on its own.
    """
    rows = []
    main = df[df.tag == ""]
    for (dataset, partition), sub in main.groupby(["dataset", "partition"]):
        rows += _wilcoxon_block(sub, metric, ["seed", "client"], dataset, partition)
    structural = main[main.partition.isin(STRUCTURAL)]
    for dataset, sub in structural.groupby("dataset"):
        rows += _wilcoxon_block(sub, metric, ["partition", "seed", "client"], dataset, "structural (pooled)")
    if structural.dataset.nunique() > 1:
        rows += _wilcoxon_block(structural, metric, ["dataset", "partition", "seed", "client"], "all", "structural (pooled)")
    return pd.DataFrame(rows)


def fed_vs_local_tests(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Federated vs local mode of every method, paired by (partition, seed, client), Holm-corrected over the
    methods within each dataset (structural partitions pooled) and over all datasets."""
    main = df[(df.tag == "") & df.partition.isin(STRUCTURAL)]
    blocks = [(d, sub, ["partition", "seed", "client"]) for d, sub in main.groupby("dataset")]
    blocks.append(("all", main, ["dataset", "partition", "seed", "client"]))
    rows = []
    for dataset, sub, keys in blocks:
        block = []
        for method, msub in sub.groupby("method"):
            fed = msub[msub["mode"] == "federated"].set_index(keys)[metric]
            loc = msub[msub["mode"] == "local"].set_index(keys)[metric]
            paired = pd.concat([fed, loc], axis=1, join="inner").dropna()
            if len(paired) < 3:
                continue
            diff = paired.iloc[:, 0] - paired.iloc[:, 1]
            p = stats.wilcoxon(diff, zero_method="zsplit").pvalue if (diff != 0).any() else 1.0
            block.append({"dataset": dataset, "metric": metric, "method": method, "n_pairs": len(paired),
                          "mean_diff": float(diff.mean()), "wins": int((diff > 0).sum()),
                          "losses": int((diff < 0).sum()), "p": float(p)})
        for row, p_adj in zip(block, holm([r["p"] for r in block])):
            row["p_holm"] = p_adj
        rows += block
    return pd.DataFrame(rows)


def friedman_test(runs: pd.DataFrame, metric: str, scope: str = "all") -> dict:
    """Friedman test over independent blocks: one block per dataset and partition, results averaged over seeds
    (seeds of the same partition share the data and are not independent blocks)."""
    fed = runs[(runs.tag == "") & (runs["mode"] == "federated")]
    if scope == "structural":
        fed = fed[fed.partition != "temporal"]
    wide = fed.pivot_table(index=["dataset", "partition"], columns="method", values=f"{metric}_mean",
                           aggfunc="mean").dropna()
    if wide.shape[0] < 2 or wide.shape[1] < 3:
        return {}
    stat, p = stats.friedmanchisquare(*[wide[c] for c in wide.columns])
    ranks = wide.rank(axis=1, ascending=False).mean()
    return {"metric": metric, "scope": scope, "n_blocks": int(wide.shape[0]), "statistic": float(stat),
            "p": float(p), "mean_rank": ranks.round(3).to_dict()}


def ablation_table(df: pd.DataFrame) -> pd.DataFrame:
    """HAFedAD variants obtained from the same trained models plus the retrained no-consistency model."""
    h = df[(df.method == "hafedad") & (df.eval_protocol == "persistent")]
    sel = h.n_prototypes == h.selected_m
    variants = {
        "full (alpha=0.5, M=sil)": (h.tag == "") & (h.score_mode == "combined") & (h.alpha == 0.5) & sel,
        "single prototype (M=1)": (h.tag == "") & (h.score_mode == "combined") & (h.alpha == 0.5) & (h.n_prototypes == 1),
        "reconstruction only": (h.tag == "") & (h.score_mode == "reconstruction"),
        "prototype only (M=sil)": (h.tag == "") & (h.score_mode == "prototype") & sel,
        "no latent consistency": (h.tag == "nocons") & (h.score_mode == "combined") & (h.alpha == 0.5) & sel,
    }
    rows = []
    for name, mask in variants.items():
        runs = per_run(h[mask])
        for (dataset, partition, mode), sub in runs.groupby(["dataset", "partition", "mode"]):
            rows.append({"dataset": dataset, "partition": partition, "mode": mode, "variant": name,
                         "n_seeds": len(sub), **{m: sub[f"{m}_mean"].mean() for m in ("pa_f1", "pw_f1", "auprc", "event_recall", "alarm_rate")},
                         "pa_f1_seed_std": sub["pa_f1_mean"].std(ddof=1)})
    return pd.DataFrame(rows)


def sensitivity_table(df: pd.DataFrame) -> pd.DataFrame:
    h = df[(df.method == "hafedad") & (df.tag == "") & df.n_prototypes.notna() & (df.eval_protocol == "persistent")]
    runs = h.groupby(["dataset", "partition", "mode", "n_prototypes", "alpha", "seed"])[["pa_f1", "auprc"]].mean()
    return runs.groupby(level=[0, 1, 2, 3, 4]).agg(["mean", "std"]).round(4).reset_index()


def paired_test(a: pd.Series, b: pd.Series) -> dict | None:
    """Wilcoxon signed-rank test of a - b over the index values present in both."""
    paired = pd.concat([a, b], axis=1, join="inner").dropna()
    if len(paired) < 3:
        return None
    diff = paired.iloc[:, 0] - paired.iloc[:, 1]
    p = stats.wilcoxon(diff, zero_method="zsplit").pvalue if (diff != 0).any() else 1.0
    return {"n_pairs": len(paired), "mean_diff": float(diff.mean()), "wins": int((diff > 0).sum()),
            "losses": int((diff < 0).sum()), "p": float(p)}


def _with_holm(rows: list[dict]) -> list[dict]:
    for row, p_adj in zip(rows, holm([r["p"] for r in rows])):
        row["p_holm"] = p_adj
    return rows


# ---------------------------------------------------------------- scarce training data
SCARCE_METRICS = ["pa_f1", "pw_f1", "auprc", "event_recall", "alarm_rate"]
SCARCE_VARIANTS = {"": "", "nocons": "-nocons"}  # tag base -> suffix of the variant name


def scarce_frame(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (run, client) with the default score, for every dataset and partition trained with a fraction
    of the normal data; the full-data runs of the same partition are the 100% point."""
    base_pct = df.tag.map(split_tag)
    d = df.assign(base=[b for b, _ in base_pct], pct=[p for _, p in base_pct])
    pairs = d.loc[d.pct < 100, ["dataset", "partition"]].drop_duplicates()
    if pairs.empty:
        return pd.DataFrame()
    d = d.merge(pairs, on=["dataset", "partition"])
    d = main_variant(d[d.base.isin(list(SCARCE_VARIANTS))])
    d["variant"] = d.method + d.base.map(SCARCE_VARIANTS)
    return d


def scarce_table(sc: pd.DataFrame, runs_info: pd.DataFrame) -> pd.DataFrame:
    """Mean over seeds of the client-averaged metrics, with the training windows and steps per client."""
    run = sc.groupby(["dataset", "partition", "variant", "pct", "mode", "seed"])[SCARCE_METRICS].mean()
    g = run.groupby(level=[0, 1, 2, 3, 4])
    out = g.mean().join(g.std(ddof=1).add_suffix("_seed_std")).join(g.size().rename("n_seeds")).reset_index()
    info = runs_info.assign(pct=[split_tag(t)[1] for t in runs_info.tag])
    size = info.groupby(["dataset", "partition", "pct"])[["train_windows", "train_steps"]].mean().reset_index()
    full = size[size.pct == 100].drop(columns=["pct", "train_windows"]).rename(columns={"train_steps": "dataset_steps"})
    size = size.drop(columns="train_steps").merge(full, on=["dataset", "partition"], how="left")
    size["train_steps"] = (size.pct / 100 * size.dataset_steps).round()
    return out.merge(size.drop(columns="dataset_steps"), on=["dataset", "partition", "pct"], how="left")


def scarce_tests(sc: pd.DataFrame) -> pd.DataFrame:
    """Per dataset, partition, and fraction, paired by (seed, client):
    * fvl:  federated minus local mode of every method (Holm over the methods) and pooled over the methods;
    * cmp:  federated HAFedAD minus every federated baseline (Holm over the baselines);
    * cons: federated HAFedAD minus its retrained variant without latent consistency (Holm over the fractions)."""
    keys, rows = ["seed", "client"], []
    for (dataset, partition, pct), sub in sc.groupby(["dataset", "partition", "pct"]):
        fed, loc = sub[sub["mode"] == "federated"], sub[sub["mode"] == "local"]
        for metric in ("pa_f1", "pw_f1", "auprc"):
            meta = {"dataset": dataset, "partition": partition, "pct": pct, "metric": metric}
            block = []
            for m in BASE_METHODS:
                r = paired_test(fed[fed.variant == m].set_index(keys)[metric], loc[loc.variant == m].set_index(keys)[metric])
                if r:
                    block.append({**meta, "test": "fvl", "comparison": m, **r})
            rows += _with_holm(block)
            f, l = fed[fed.variant.isin(BASE_METHODS)], loc[loc.variant.isin(BASE_METHODS)]
            r = paired_test(f.set_index(["variant", *keys])[metric], l.set_index(["variant", *keys])[metric])
            if r:
                rows.append({**meta, "test": "fvl", "comparison": "all", **r, "p_holm": r["p"]})
            ref = fed[fed.variant == "hafedad"].set_index(keys)[metric]
            block = []
            for b in BASELINE_SCORE:
                r = paired_test(ref, fed[fed.variant == b].set_index(keys)[metric])
                if r:
                    block.append({**meta, "test": "cmp", "comparison": b, **r})
            rows += _with_holm(block)
            r = paired_test(ref, fed[fed.variant == "hafedad-nocons"].set_index(keys)[metric])
            if r:
                rows.append({**meta, "test": "cons", "comparison": "nocons", **r})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    cons = out.test == "cons"
    for _, idx in out[cons].groupby(["dataset", "partition", "metric"]).groups.items():
        out.loc[idx, "p_holm"] = holm(out.loc[idx, "p"].tolist())
    return out


# ---------------------------------------------------------------- 40 rounds
def rounds40(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Runs trained for 40 rounds (tag r40) against the same seeds trained for the reported 20 rounds.

    Returns the per-block means, the paired tests of 40 minus 20 rounds per method and mode (pooled over
    datasets, partitions, seeds, and clients), and the Friedman ranks of the federated methods with LSTM-AE
    replaced by its 40-round runs, over the partitions where these runs exist for every seed."""
    m = main_variant(df[df.tag.isin(["", "r40"])])
    r40 = m[m.tag == "r40"]
    if r40.empty:
        return pd.DataFrame(), pd.DataFrame(), []
    keys = ["dataset", "partition", "method", "mode", "seed"]
    have = r40[keys].drop_duplicates()
    both = m.merge(have, on=keys)
    run = both.groupby([*keys, "tag"])[["pa_f1", "pw_f1", "auprc"]].mean()
    table = run.groupby(level=[0, 1, 2, 3, 5]).mean().unstack("tag")
    table.columns = [f"{metric}_{'r40' if tag else 'r20'}" for metric, tag in table.columns]
    table = table.join(run.groupby(level=[0, 1, 2, 3]).size().rename("n_runs") // 2).reset_index()
    tests = []
    pair = ["dataset", "partition", "seed", "client"]
    for (method, mode), sub in both.groupby(["method", "mode"]):
        for metric in ("pa_f1", "pw_f1", "auprc"):
            r = paired_test(sub[sub.tag == "r40"].set_index(pair)[metric], sub[sub.tag == ""].set_index(pair)[metric])
            if r:
                tests.append({"method": method, "mode": mode, "metric": metric, **r})
    ranks = []
    lst = r40[(r40.method == "lstmae") & (r40["mode"] == "federated")]
    seeds = m[(m.tag == "") & (m.method == "lstmae") & (m["mode"] == "federated")].groupby(["dataset", "partition"]).seed.nunique()
    got = lst.groupby(["dataset", "partition"]).seed.nunique()
    blocks = [b for b in got.index if got[b] == seeds.get(b, 0)]
    if len(blocks) >= 2:
        fed = m[(m["mode"] == "federated")].set_index(["dataset", "partition"]).loc[blocks].reset_index()
        for variant, sub in (("r20", fed[fed.tag == ""]),
                             ("r40", pd.concat([fed[(fed.tag == "") & (fed.method != "lstmae")],
                                                fed[(fed.tag == "r40") & (fed.method == "lstmae")]]))):
            runs = sub.groupby(["dataset", "partition", "method", "seed"])[["pa_f1", "pw_f1", "auprc"]].mean()
            means = runs.groupby(level=[0, 1, 2]).mean()
            for metric in ("pa_f1", "pw_f1", "auprc"):
                wide = means[metric].unstack("method").dropna()
                stat, p = stats.friedmanchisquare(*[wide[c] for c in wide.columns])
                ranks.append({"lstmae_rounds": variant, "metric": metric, "n_blocks": int(wide.shape[0]),
                              "p": float(p), "mean_rank": wide.rank(axis=1, ascending=False).mean().round(3).to_dict()})
    return table, pd.DataFrame(tests), ranks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, default=Path("analysis"))
    parser.add_argument("--seeds", default="", help="comma-separated seeds to keep (default: all found)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df, runs_info = load_runs(args.results)
    if args.seeds:
        keep = [int(x) for x in args.seeds.split(",")]
        df, runs_info = df[df.seed.isin(keep)], runs_info[runs_info.seed.isin(keep)]
    main_df = main_variant(df)
    runs = per_run(main_df)
    runs.to_csv(args.out / "runs.csv", index=False)

    tables = [seed_table(runs, m) for m in ("pa_f1", "pw_f1", "auprc", "event_recall")]
    summary = tables[0]
    for t in tables[1:]:
        summary = summary.merge(t.drop(columns="n_seeds"), on=KEYS)
    cost = runs_info.groupby(KEYS)[["train_seconds", "communication_MB", "bytes_per_message", "raw_train_MB"]].mean()
    summary = summary.merge(cost.reset_index(), on=KEYS, how="left")
    summary.to_csv(args.out / "summary.csv", index=False)

    per_client = main_df.groupby(KEYS + ["client"])[["pa_f1", "pw_f1", "auprc"]].agg(["mean", "std"]).round(4)
    per_client.to_csv(args.out / "per_client.csv")

    tests = pd.concat([wilcoxon_tests(main_df, m) for m in ("pa_f1", "pw_f1", "auprc")], ignore_index=True)
    tests.to_csv(args.out / "wilcoxon.csv", index=False)
    pd.concat([fed_vs_local_tests(main_df, m) for m in ("pa_f1", "pw_f1", "auprc")], ignore_index=True).to_csv(
        args.out / "fed_vs_local.csv", index=False)
    cols = KEYS + ["seed", "client", "selected_m", "pa_f1", "pw_f1", "auprc", "event_recall", "delay_sec", "alarm_rate"]
    main_df[[c for c in cols if c in main_df]].to_csv(args.out / "clients.csv", index=False)
    friedman = [friedman_test(runs, m, s) for s in ("all", "structural") for m in ("pa_f1", "pw_f1", "auprc")]
    (args.out / "friedman.json").write_text(json.dumps(friedman, indent=2))

    ablation_table(df).to_csv(args.out / "ablation.csv", index=False)
    sensitivity_table(df).to_csv(args.out / "sensitivity.csv", index=False)
    reinit_check(df).to_csv(args.out / "reinit_check.csv", index=False)
    main_variant(df, fixed_m=4).pipe(per_run).pipe(seed_table).to_csv(args.out / "summary_fixed_m4.csv", index=False)

    sc = scarce_frame(df)
    if len(sc):
        scarce_table(sc, runs_info).to_csv(args.out / "scarce.csv", index=False)
        scarce_tests(sc).to_csv(args.out / "scarce_tests.csv", index=False)
    r40_table, r40_tests, r40_ranks = rounds40(df)
    if len(r40_table):
        r40_table.to_csv(args.out / "rounds40.csv", index=False)
        r40_tests.to_csv(args.out / "rounds40_tests.csv", index=False)
        (args.out / "friedman_r40.json").write_text(json.dumps(r40_ranks, indent=2))

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        cols = KEYS + ["n_seeds", "pa_f1", "pa_f1_seed_std", "pa_f1_client_std", "pw_f1", "auprc"]
        print(summary[cols].round(4).to_string(index=False))
        if len(tests):
            print(tests.round(4).to_string(index=False))
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
