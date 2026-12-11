from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


VARIANTS = {
    "standard": "普通共享网络",
    "cognitive": "认知版共享网络",
}
METRICS = ["net_income", "final_chips", "rebuy_count", "buyin_count"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run standard and cognitive shared-personality deep RL and compare them statistically."
    )
    parser.add_argument("--train-sessions", type=int, default=100)
    parser.add_argument("--eval-sessions", type=int, default=100)
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--output-root", default="outputs_deep_rl_model_comparison")
    parser.add_argument("--pretrained", default="")
    parser.add_argument("--rollout-steps", type=int, default=3)
    parser.add_argument("--rollout-weight", type=float, default=0.20)
    parser.add_argument("--planning-cost", type=float, default=0.01)
    parser.add_argument("--counterfactual-decisions", type=int, default=4)
    parser.add_argument("--counterfactual-alternatives", type=int, default=2)
    parser.add_argument("--prior-anchor-start", type=float, default=0.08)
    parser.add_argument("--prior-anchor-end", type=float, default=0.02)
    parser.add_argument("--diversity-weight", type=float, default=0.05)
    parser.add_argument("--diversity-margin", type=float, default=0.03)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    return parser.parse_args()


def run_variant(args: argparse.Namespace, variant: str, root: Path) -> Path:
    output_dir = root / variant
    trainer = Path(__file__).with_name("train_deep_rl_all_personalities.py")
    command = [
        sys.executable,
        str(trainer),
        "--train-sessions",
        str(args.train_sessions),
        "--eval-sessions",
        str(args.eval_sessions),
        "--games",
        str(args.games),
        "--seed",
        str(args.seed),
        "--output-dir",
        str(output_dir),
        "--rollout-steps",
        str(args.rollout_steps),
        "--rollout-weight",
        str(args.rollout_weight),
        "--prior-anchor-start",
        str(args.prior_anchor_start),
        "--prior-anchor-end",
        str(args.prior_anchor_end),
        "--diversity-weight",
        str(args.diversity_weight),
        "--diversity-margin",
        str(args.diversity_margin),
    ]
    if variant == "cognitive":
        command.extend([
            "--cognitive",
            "--planning-cost", str(args.planning_cost),
            "--counterfactual-decisions", str(args.counterfactual_decisions),
            "--counterfactual-alternatives", str(args.counterfactual_alternatives),
        ])
        if args.pretrained:
            command.extend(["--pretrained", args.pretrained])

    print(f"\n===== 开始运行：{VARIANTS[variant]} =====")
    print(" ".join(command))
    subprocess.run(command, cwd=Path(__file__).parent, check=True)
    return output_dir


def critical_value(confidence_level: float, degrees_of_freedom: int) -> float:
    alpha = 1.0 - confidence_level
    try:
        from scipy.stats import t as student_t

        return float(student_t.ppf(1.0 - alpha / 2.0, degrees_of_freedom))
    except ImportError:
        # With 100 evaluation sessions, this is very close to the t critical value.
        return 1.96


def evaluation_statistics(
    financials: pd.DataFrame,
    variant: str,
    confidence_level: float,
) -> pd.DataFrame:
    evaluation = financials[financials["training"] == False].copy()
    rows: list[dict] = []
    group_columns = ["player", "player_label", "plot_label"]
    for keys, group in evaluation.groupby(group_columns, sort=False):
        player, player_label, plot_label = keys
        for metric in METRICS:
            values = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy(dtype=float)
            n = len(values)
            mean = float(np.mean(values)) if n else np.nan
            std = float(np.std(values, ddof=1)) if n > 1 else np.nan
            sem = std / np.sqrt(n) if n > 1 else np.nan
            critical = critical_value(confidence_level, n - 1) if n > 1 else np.nan
            margin = critical * sem if n > 1 else np.nan
            rows.append(
                {
                    "variant": variant,
                    "variant_label": VARIANTS[variant],
                    "player": player,
                    "player_label": player_label,
                    "plot_label": plot_label,
                    "metric": metric,
                    "n": n,
                    "mean": mean,
                    "std": std,
                    "sem": sem,
                    "ci95_low": mean - margin if n > 1 else np.nan,
                    "ci95_high": mean + margin if n > 1 else np.nan,
                    "median": float(np.median(values)) if n else np.nan,
                    "q25": float(np.percentile(values, 25)) if n else np.nan,
                    "q75": float(np.percentile(values, 75)) if n else np.nan,
                    "min": float(np.min(values)) if n else np.nan,
                    "max": float(np.max(values)) if n else np.nan,
                }
            )
    return pd.DataFrame(rows)


def paired_net_income_statistics(
    standard: pd.DataFrame,
    cognitive: pd.DataFrame,
    confidence_level: float,
) -> pd.DataFrame:
    keys = ["session", "player"]
    left = standard[standard["training"] == False][keys + ["player_label", "plot_label", "net_income"]]
    right = cognitive[cognitive["training"] == False][keys + ["net_income"]]
    merged = left.merge(right, on=keys, suffixes=("_standard", "_cognitive"))
    rows: list[dict] = []
    for keys_value, group in merged.groupby(["player", "player_label", "plot_label"], sort=False):
        player, player_label, plot_label = keys_value
        values = (
            group["net_income_cognitive"] - group["net_income_standard"]
        ).to_numpy(dtype=float)
        n = len(values)
        mean = float(np.mean(values)) if n else np.nan
        std = float(np.std(values, ddof=1)) if n > 1 else np.nan
        sem = std / np.sqrt(n) if n > 1 else np.nan
        critical = critical_value(confidence_level, n - 1) if n > 1 else np.nan
        margin = critical * sem if n > 1 else np.nan
        rows.append(
            {
                "player": player,
                "player_label": player_label,
                "plot_label": plot_label,
                "paired_n": n,
                "cognitive_minus_standard_mean_net_income": mean,
                "std_difference": std,
                "sem_difference": sem,
                "ci95_low": mean - margin if n > 1 else np.nan,
                "ci95_high": mean + margin if n > 1 else np.nan,
                "median_difference": float(np.median(values)) if n else np.nan,
            }
        )
    return pd.DataFrame(rows)


def plot_comparison(
    statistics: pd.DataFrame,
    paired: pd.DataFrame,
    output: Path,
) -> None:
    order = (
        statistics[statistics["metric"] == "net_income"]
        .drop_duplicates("plot_label")["plot_label"]
        .tolist()
    )
    fig, axes = plt.subplots(2, 2, figsize=(18, 12), constrained_layout=True)
    x = np.arange(len(order))
    width = 0.36
    colors = {"standard": "#4c78a8", "cognitive": "#f58518"}

    for axis, metric, title, ylabel in [
        (axes[0, 0], "net_income", "Evaluation net income with 95% CI", "Net income"),
        (axes[0, 1], "final_chips", "Evaluation final chips with 95% CI", "Final chips"),
        (axes[1, 0], "rebuy_count", "Evaluation rebuy count with 95% CI", "Rebuys"),
    ]:
        for offset, variant in [(-width / 2, "standard"), (width / 2, "cognitive")]:
            data = statistics[
                (statistics["metric"] == metric) & (statistics["variant"] == variant)
            ].set_index("plot_label").reindex(order)
            means = data["mean"].to_numpy(dtype=float)
            lower = means - data["ci95_low"].to_numpy(dtype=float)
            upper = data["ci95_high"].to_numpy(dtype=float) - means
            axis.bar(
                x + offset,
                means,
                width,
                yerr=np.vstack([lower, upper]),
                capsize=4,
                label=VARIANTS[variant],
                color=colors[variant],
            )
        axis.set_xticks(x, order, rotation=45, ha="right")
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.25)

    axis = axes[1, 1]
    paired_data = paired.set_index("plot_label").reindex(order)
    means = paired_data["cognitive_minus_standard_mean_net_income"].to_numpy(dtype=float)
    lower = means - paired_data["ci95_low"].to_numpy(dtype=float)
    upper = paired_data["ci95_high"].to_numpy(dtype=float) - means
    axis.bar(x, means, yerr=np.vstack([lower, upper]), capsize=4, color="#54a24b")
    axis.axhline(0, color="black", linewidth=1)
    axis.set_xticks(x, order, rotation=45, ha="right")
    axis.set_title("Cognitive minus standard net income, paired 95% CI")
    axis.set_ylabel("Net income difference")
    axis.grid(axis="y", alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2)
    fig.suptitle("Standard versus cognitive shared-personality deep RL", fontsize=16)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)

    output_dirs = {
        variant: run_variant(args, variant, root) for variant in VARIANTS
    }
    financials_by_variant = {
        variant: pd.read_csv(output_dir / "personality_session_financials.csv")
        for variant, output_dir in output_dirs.items()
    }

    statistics = pd.concat(
        [
            evaluation_statistics(data, variant, args.confidence_level)
            for variant, data in financials_by_variant.items()
        ],
        ignore_index=True,
    )
    paired = paired_net_income_statistics(
        financials_by_variant["standard"],
        financials_by_variant["cognitive"],
        args.confidence_level,
    )
    combined = pd.concat(
        [data.assign(variant=variant) for variant, data in financials_by_variant.items()],
        ignore_index=True,
    )

    statistics.to_csv(root / "evaluation_statistics_95ci.csv", index=False)
    paired.to_csv(root / "paired_net_income_statistics_95ci.csv", index=False)
    combined.to_csv(root / "combined_evaluation_financials.csv", index=False)
    plot_comparison(statistics, paired, root / "model_comparison_95ci.png")

    print("\nEvaluation means with 95% confidence intervals:")
    print(
        statistics[statistics["metric"] == "net_income"]
        [["variant_label", "player_label", "n", "mean", "std", "ci95_low", "ci95_high"]]
        .to_string(index=False)
    )
    print(f"\nSaved comparison results to: {root.resolve()}")


if __name__ == "__main__":
    main()
