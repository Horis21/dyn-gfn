"""Tables and plots of an epidemic benchmark.

    python benchmark_report.py <dir> [--out <dir>/report] [--metrics a b ...]

``<dir>`` is a run or multirun directory of ``benchmark.py``; every ``results.csv``
below it is used. Written to ``--out``:

* ``results.csv``: all runs, tidy (method x config x seed x t x metric).
* ``summary.csv`` / ``summary.md``: mean and std over seeds of every metric, per
  method, cell and checkpoint; the markdown file shows the main metrics at the last
  checkpoint of every cell.
* ``vs_t/<metric>.png``: metric against the checkpoint ``t`` (base cell).
* ``vs_<hyperparameter>/<metric>.png``: metric at the last checkpoint against every
  swept hyperparameter.
* ``graphs.txt``, ``edge_marginals_<cell>_seed<seed>.png``: the ground-truth graph
  against the most probable sampled graphs / the posterior edge marginals.
* ``theta_errors.csv``, ``theta_<cell>_seed<seed>.md``, ``theta_scatter.png``: inferred
  against ground-truth parameters.
"""

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MAIN_METRICS = [
    "shd_all",
    "bayes_shd_all",
    "auc_all",
    "edge_auroc_all",
    "edge_auprc_all",
    "edge_ece_all",
    "true_graph_prob",
    "graph_entropy",
    "tv_exact_marginal",
    "tv_exact_profile",
    "theta_rmse_all",
    "theta_cover90_all",
    "heldout_ll",
    "forecast_brier",
    "forecast_auroc",
    "forecast_curve_rmse",
    "wall_clock_train_s",
    "likelihood_evaluations",
]
# for every edge set as well
PER_SET = ["shd", "edge_auroc", "theta_rmse"]
CONFIG = [
    "N",
    "K",
    "T",
    "n_epidemics",
    "p_contact",
    "p_intra",
    "p_self",
    "p_contact_edge",
    "test_policy",
    "B",
]
METHOD_ORDER = ["dyn_gfn_hypernet", "dyn_gfn_jsp", "dyn_dibs", "dyn_bcd"]
EDGE_SETS = ("intra", "self", "contact")


def load(root: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(root, "**", "results.csv"), recursive=True))
    files = [f for f in files if os.sep + "report" + os.sep not in f]
    if not files:
        raise SystemExit(f"no results.csv under {root}")
    frames = []
    for path in files:
        frame = pd.read_csv(path)
        frame["run_dir"] = os.path.dirname(path)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def methods_of(table) -> list:
    present = list(table["method"].unique())
    return [m for m in METHOD_ORDER if m in present] + sorted(
        set(present) - set(METHOD_ORDER)
    )


def summarise(table: pd.DataFrame) -> pd.DataFrame:
    """Mean, std and count over seeds per (method, cell, t, metric)."""
    keys = ["method", "cell", "t", "n_transitions", "metric"]
    out = table.groupby(keys, dropna=False)["value"].agg(["mean", "std", "count"])
    return out.reset_index().rename(columns={"count": "n_seeds"})


def last_checkpoint(table: pd.DataFrame) -> pd.DataFrame:
    return table[table["t"] == table.groupby("cell")["t"].transform("max")]


def summary_markdown(table: pd.DataFrame, metrics) -> str:
    """One table per cell: methods x main metrics at the last checkpoint, mean ± std."""
    lines = []
    final = last_checkpoint(table)
    cells = list(final["cell"].unique())
    cells = [c for c in cells if c == "base"] + sorted(c for c in cells if c != "base")
    for cell in cells:
        part = final[final["cell"] == cell]
        config = part.iloc[0]
        described = ", ".join(f"{k}={config[k]}" for k in CONFIG)
        seeds = part["seed"].nunique()
        lines += [
            f"### {cell}",
            "",
            f"{described}; t = {int(config['t'])}; {seeds} seeds",
            "",
        ]
        stats = part.groupby(["method", "metric"])["value"].agg(["mean", "std"])
        shown = [m for m in metrics if m in part["metric"].unique()]
        lines.append("| metric | " + " | ".join(methods_of(part)) + " |")
        lines.append("|---|" + "---|" * len(methods_of(part)))
        for metric in shown:
            cells = []
            for method in methods_of(part):
                if (method, metric) in stats.index:
                    mean, std = stats.loc[(method, metric)]
                    std = 0.0 if np.isnan(std) else std
                    cells.append(f"{mean:.3g} ± {std:.2g}")
                else:
                    cells.append("")
            lines.append(f"| {metric} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def swept_parameters(table: pd.DataFrame, base: str = "base") -> dict:
    """``{hyperparameter: [cells]}``: the cells that differ from the base cell in that
    hyperparameter only (the three edge probabilities count as one, ``edge_prob``)."""
    configs = table.groupby("cell")[CONFIG].first()
    if base not in configs.index:
        return {}
    out = {}
    for cell, row in configs.iterrows():
        if cell == base:
            continue
        changed = [k for k in CONFIG if row[k] != configs.loc[base, k]]
        if set(changed) == {"p_intra", "p_self", "p_contact_edge"}:
            changed = ["edge_prob"]
        if len(changed) == 1:
            out.setdefault(changed[0], [base]).append(cell)
    return out


def line_plot(ax, part, x, methods):
    for method in methods:
        rows = part[part["method"] == method]
        if rows.empty:
            continue
        stats = rows.groupby(x)["value"].agg(["mean", "std"]).sort_index()
        std = stats["std"].fillna(0.0)
        ax.plot(stats.index, stats["mean"], marker="o", label=method)
        ax.fill_between(
            stats.index, stats["mean"] - std, stats["mean"] + std, alpha=0.2
        )
    ax.set_xlabel(x)
    ax.grid(alpha=0.3)


def plot_metric(part, x, metric, methods, path, title):
    if part.empty or part["value"].notna().sum() == 0:
        return
    fig, ax = plt.subplots(figsize=(5, 3.6))
    line_plot(ax, part, x, methods)
    ax.set_ylabel(metric)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def artifact_dir(run_dir: str, t: int) -> str:
    return os.path.join(run_dir, "artifacts", f"t{int(t):03d}")


def final_runs(table: pd.DataFrame) -> pd.DataFrame:
    """One row per run with its last checkpoint: method, cell, seed, t, run_dir."""
    final = last_checkpoint(table)
    return (
        final.groupby(["cell", "seed", "method"], sort=False)[["t", "run_dir"]]
        .first()
        .reset_index()
    )


def write_graph_comparisons(runs: pd.DataFrame, out: str):
    """``graphs.txt``: ground truth against the most probable sampled graphs of every
    method (last checkpoint), for every cell and seed."""
    chunks = []
    for (cell, seed), part in runs.groupby(["cell", "seed"], sort=False):
        chunks.append("=" * 78 + f"\ncell={cell} seed={seed}\n" + "=" * 78)
        for row in part.itertuples():
            path = os.path.join(artifact_dir(row.run_dir, row.t), "graphs.txt")
            if os.path.exists(path):
                chunks.append(open(path).read())
    with open(os.path.join(out, "graphs.txt"), "w") as f:
        f.write("\n".join(chunks))


def plot_edge_marginals(
    runs: pd.DataFrame, table: pd.DataFrame, out: str, cell: str, seed
):
    """Heat maps ``[child, parent]`` of the ground truth and of the posterior edge
    marginals of every method, one row per edge set."""
    part = runs[(runs["cell"] == cell) & (runs["seed"] == seed)]
    panels = {}
    for method in methods_of(part):
        row = part[part["method"] == method].iloc[0]
        path = os.path.join(artifact_dir(row.run_dir, row.t), "edge_marginals.npy")
        if os.path.exists(path):
            panels[method] = np.load(path)
    truth_path = os.path.join(
        artifact_dir(part.iloc[0].run_dir, part.iloc[0].t), "truth.npy"
    )
    if not panels or not os.path.exists(truth_path):
        return
    panels = {"ground truth": np.load(truth_path), **panels}
    A = next(iter(panels.values())).shape[-1]
    names = [f"X{k}" for k in range(A - 1)] + ["Inf"]
    fig, axes = plt.subplots(
        3, len(panels), figsize=(2.2 * len(panels), 6.3), squeeze=False
    )
    for col, (title, values) in enumerate(panels.items()):
        for e, edge_set in enumerate(EDGE_SETS):
            ax = axes[e, col]
            image = ax.imshow(values[e], vmin=0, vmax=1, cmap="Blues")
            ax.set_xticks(range(A), names, fontsize=6)
            ax.set_yticks(range(A), names, fontsize=6)
            if e == 0:
                ax.set_title(title, fontsize=8)
            if col == 0:
                ax.set_ylabel(f"{edge_set}\nchild", fontsize=7)
            if e == 2:
                ax.set_xlabel("parent", fontsize=7)
    fig.colorbar(image, ax=axes, shrink=0.6, label="P(edge)")
    fig.suptitle(
        f"ground truth vs posterior edge marginals ({cell}, seed {seed})", fontsize=9
    )
    fig.savefig(os.path.join(out, f"edge_marginals_{cell}_seed{seed}.png"), dpi=130)
    plt.close(fig)


def load_theta(runs: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for row in runs.itertuples():
        path = os.path.join(artifact_dir(row.run_dir, row.t), "theta_table.csv")
        if os.path.exists(path):
            frames.append(pd.read_csv(path))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def theta_markdown(theta: pd.DataFrame, cell: str, seed) -> str:
    """Per parameter: the true value and every method's posterior mean ± std (over the
    samples that contain the edge) and edge probability."""
    part = theta[(theta["cell"] == cell) & (theta["seed"] == seed)]
    methods = methods_of(part)
    keys = ["group", "child", "parent"]
    lines = [
        f"### Parameters, {cell}, seed {seed} (last checkpoint)",
        "",
        "`parent = -1` is a bias; attribute index `K` is `Inf`. Each method cell is "
        "posterior mean ± std (P(edge)); blank if the method never samples the edge.",
        "",
        "| group | child | parent | true | " + " | ".join(methods) + " |",
        "|---|---|---|---|" + "---|" * len(methods),
    ]
    for key, rows in part.groupby(keys, sort=False):
        true = rows["true"].dropna()
        cells = []
        for method in methods:
            row = rows[rows["method"] == method]
            if row.empty or np.isnan(row.iloc[0]["mean"]):
                cells.append("")
            else:
                r = row.iloc[0]
                cells.append(f"{r['mean']:.2f} ± {r['std']:.2f} ({r['edge_prob']:.2f})")
        shown = f"{true.iloc[0]:.2f}" if len(true) else "no edge"
        lines.append(
            f"| {key[0]} | {key[1]} | {key[2]} | {shown} | " + " | ".join(cells) + " |"
        )
    return "\n".join(lines) + "\n"


def plot_theta_scatter(theta: pd.DataFrame, out: str):
    """Posterior mean against the generating value for every true parameter of every
    run (last checkpoint), one panel per method; bars are the posterior std."""
    true = theta[theta["true_edge"]].dropna(subset=["mean"])
    if true.empty:
        return
    methods = methods_of(true)
    fig, axes = plt.subplots(
        1, len(methods), figsize=(3.2 * len(methods), 3.4), squeeze=False
    )
    low, high = true["true"].min() - 0.3, true["true"].max() + 0.3
    for ax, method in zip(axes[0], methods):
        part = true[true["method"] == method]
        for group, rows in part.groupby("group"):
            ax.errorbar(
                rows["true"],
                rows["mean"],
                yerr=rows["std"],
                fmt="o",
                ms=3,
                lw=0.7,
                alpha=0.7,
                label=group,
            )
        ax.plot([low, high], [low, high], "k--", lw=0.8)
        rmse = np.sqrt((part["error"] ** 2).mean())
        ax.set_title(f"{method}\nRMSE {rmse:.2f}", fontsize=8)
        ax.set_xlabel("true value")
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("posterior mean")
    axes[0, 0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "theta_scatter.png"), dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", help="run or multirun directory of benchmark.py")
    parser.add_argument(
        "--out", default=None, help="output folder (default <root>/report)"
    )
    parser.add_argument("--metrics", nargs="*", default=None, help="metrics to plot")
    parser.add_argument("--base", default="base", help="name of the base cell")
    args = parser.parse_args()
    out = args.out or os.path.join(args.root, "report")
    os.makedirs(out, exist_ok=True)

    table = load(args.root)
    table.drop(columns="run_dir").to_csv(os.path.join(out, "results.csv"), index=False)
    available = set(table["metric"].unique())
    metrics = args.metrics or MAIN_METRICS + [
        f"{m}_{s}" for m in PER_SET for s in EDGE_SETS
    ]
    metrics = [m for m in metrics if m in available]
    methods = methods_of(table)

    summarise(table).to_csv(os.path.join(out, "summary.csv"), index=False)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("# Epidemic benchmark: last checkpoint, mean ± std over seeds\n\n")
        f.write(summary_markdown(table, metrics))

    base = args.base if args.base in set(table["cell"]) else table["cell"].iloc[0]
    for metric in metrics:
        rows = table[table["metric"] == metric]
        plot_metric(
            rows[rows["cell"] == base],
            "t",
            metric,
            methods,
            os.path.join(out, "vs_t", f"{metric}.png"),
            f"{metric} vs observed slices t (cell {base})",
        )
    final = last_checkpoint(table)
    for parameter, cells in swept_parameters(table, base).items():
        column = "p_intra" if parameter == "edge_prob" else parameter
        for metric in metrics:
            rows = final[(final["metric"] == metric) & final["cell"].isin(cells)]
            plot_metric(
                rows,
                column,
                metric,
                methods,
                os.path.join(out, f"vs_{parameter}", f"{metric}.png"),
                f"{metric} vs {parameter} (last checkpoint)",
            )

    runs = final_runs(table)
    write_graph_comparisons(runs, out)
    theta = load_theta(runs)
    if not theta.empty:
        theta.to_csv(os.path.join(out, "theta_errors.csv"), index=False)
        plot_theta_scatter(theta, out)
    for (cell, seed), _ in runs.groupby(["cell", "seed"], sort=False):
        if cell != base:
            continue
        plot_edge_marginals(runs, table, out, cell, seed)
        if not theta.empty:
            with open(os.path.join(out, f"theta_{cell}_seed{seed}.md"), "w") as f:
                f.write(theta_markdown(theta, cell, seed))
    print(f"{len(table)} rows from {table['run_dir'].nunique()} runs -> {out}")


if __name__ == "__main__":
    main()
