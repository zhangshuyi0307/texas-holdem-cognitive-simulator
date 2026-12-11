from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run controlled multi-seed cognitive RL experiments.")
    parser.add_argument("--seeds", default="20261210,20261211,20261212")
    parser.add_argument("--train-sessions", type=int, default=10)
    parser.add_argument("--eval-sessions", type=int, default=10)
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--output-root", default="outputs_cognitive_multi_seed")
    parser.add_argument("--pretrained", default="")
    parser.add_argument("--rollout-steps", type=int, default=3)
    parser.add_argument("--rollout-weight", type=float, default=0.20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).with_name("train_deep_rl_all_personalities.py")

    for seed in seeds:
        output = root / f"seed_{seed}"
        command = [
            sys.executable,
            "-u",
            str(script),
            "--cognitive",
            "--train-sessions", str(args.train_sessions),
            "--eval-sessions", str(args.eval_sessions),
            "--games", str(args.games),
            "--seed", str(seed),
            "--output-dir", str(output),
            "--rollout-steps", str(args.rollout_steps),
            "--rollout-weight", str(args.rollout_weight),
        ]
        if args.pretrained:
            command.extend(["--pretrained", args.pretrained])
        print(f"starting seed={seed}")
        subprocess.run(command, check=True)

    rows = []
    for seed in seeds:
        path = root / f"seed_{seed}" / "personality_session_financials.csv"
        frame = pd.read_csv(path)
        frame["run_seed"] = seed
        rows.append(frame)
    all_financials = pd.concat(rows, ignore_index=True)
    evaluation = all_financials[all_financials["training"] == False].copy()

    grouped = evaluation.groupby("player_label")
    summary = grouped[["net_income", "rebuy_count", "final_chips"]].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]

    winners = evaluation.copy()
    winners["winner"] = winners.groupby(["run_seed", "session"])["final_chips"].transform("max") == winners["final_chips"]
    win_rate = winners.groupby("player_label")["winner"].mean().rename("win_rate")
    summary = summary.join(win_rate)
    summary = summary.sort_values("net_income_mean", ascending=False)
    all_financials.to_csv(root / "all_seed_financials.csv", index=False)
    summary.to_csv(root / "multi_seed_summary.csv")
    print("\nMulti-seed evaluation summary:")
    print(summary.to_string())
    print(f"Saved to: {root.resolve()}")


if __name__ == "__main__":
    main()
