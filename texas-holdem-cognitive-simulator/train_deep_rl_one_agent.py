from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import deep_rl_policy as deep
import simulate_texas_holdem_four_players as holdem


DEFAULT_OUTPUT = "outputs_deep_rl_one_agent"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train one neural poker agent against seven fixed cognitive agents.")
    parser.add_argument("--train-hands", type=int, default=5000)
    parser.add_argument("--eval-hands", type=int, default=500)
    parser.add_argument("--target-player", default="allin_lover", choices=[config.name for config in holdem.PLAYERS])
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    return parser.parse_args()


def player_index(name: str) -> int:
    return next(i for i, config in enumerate(holdem.PLAYERS) if config.name == name)


def attach_policy(memory, target: int, policy: deep.DeepCorrectionPolicy) -> None:
    memory[target]["deep_controller"] = policy


def run_hands(
    count: int,
    target: int,
    memory,
    policy: deep.DeepCorrectionPolicy,
    seed: int,
    training: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    policy.evaluation_mode = not training
    rng = np.random.default_rng(seed)
    stacks = [holdem.STARTING_STACK] * len(holdem.PLAYERS)
    dealer = 0
    hand_rows = []
    action_rows = []
    for hand_number in range(1, count + 1):
        policy.begin_hand()
        start_stacks = stacks[:]
        _, actions, stacks = holdem.play_hand(rng, hand_number, dealer, stacks, memory)
        reward = stacks[target] - start_stacks[target]
        if training:
            report = policy.finish_hand(reward)
            report_dict = report.__dict__ if report else {}
        else:
            policy.clear_hand()
            report_dict = {}
        target_actions = [row for row in actions if row["player"] == holdem.PLAYERS[target].name]
        for row in target_actions:
            action_rows.append({
                "hand": hand_number,
                "player": row["player"],
                "action": row["action"],
                "estimated_strength": row["estimated_strength"],
                "deep_policy_used": row.get("deep_policy_used", 0.0),
            })
        winner = int(np.argmax(stacks))
        hand_rows.append({
            "hand": hand_number,
            "target_player": holdem.PLAYERS[target].name,
            "target_reward": reward,
            "target_stack": stacks[target],
            "winner": holdem.PLAYERS[winner].name,
            "training": training,
            **report_dict,
        })
        # Keep the first milestone focused on decisions, while preventing a busted
        # fixed opponent from disappearing from the table permanently.
        for index, stack in enumerate(stacks):
            if stack <= 0:
                stacks[index] = holdem.STARTING_STACK
        dealer = (dealer + 1) % len(holdem.PLAYERS)
    return pd.DataFrame(hand_rows), pd.DataFrame(action_rows)


def make_plot(train_df: pd.DataFrame, eval_df: pd.DataFrame, action_df: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    if not train_df.empty:
        axes[0, 0].plot(train_df["hand"], train_df["target_reward"].rolling(100, min_periods=1).mean())
    axes[0, 0].set_title("Training reward: 100-hand rolling mean")
    axes[0, 0].set_xlabel("Hand")
    axes[0, 0].set_ylabel("Target net chips per hand")
    if not eval_df.empty:
        axes[0, 1].hist(eval_df["target_reward"], bins=25, alpha=0.8)
    axes[0, 1].set_title("Evaluation reward distribution")
    axes[0, 1].set_xlabel("Target net chips per hand")
    axes[0, 1].set_ylabel("Count")
    if not action_df.empty:
        rates = action_df["action"].value_counts(normalize=True).reindex(["fold", "call", "check", "raise", "allin"], fill_value=0)
        axes[1, 0].bar(rates.index, rates.values)
    axes[1, 0].set_title("Target action mix in evaluation")
    axes[1, 0].set_ylabel("Proportion")
    if not eval_df.empty:
        eval_df["target_stack"].plot(ax=axes[1, 1])
    axes[1, 1].set_title("Target stack in evaluation")
    axes[1, 1].set_xlabel("Evaluation hand")
    axes[1, 1].set_ylabel("Stack")
    fig.suptitle("One-agent deep reinforcement learning poker prototype")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    target = player_index(args.target_player)
    policy = deep.DeepCorrectionPolicy(seed=args.seed)

    train_memory = holdem.initialize_player_memory(len(holdem.PLAYERS))
    attach_policy(train_memory, target, policy)
    train_df, _ = run_hands(args.train_hands, target, train_memory, policy, args.seed, True)
    policy.save(output / "deep_policy.pt")

    eval_memory = holdem.initialize_player_memory(len(holdem.PLAYERS))
    attach_policy(eval_memory, target, policy)
    eval_df, eval_action_df = run_hands(args.eval_hands, target, eval_memory, policy, args.seed + 1, False)

    train_df.to_csv(output / "training_metrics.csv", index=False)
    eval_df.to_csv(output / "evaluation_metrics.csv", index=False)
    eval_action_df.to_csv(output / "evaluation_actions.csv", index=False)
    make_plot(train_df, eval_df, eval_action_df, output / "deep_rl_summary.png")

    action_mix = eval_action_df["action"].value_counts(normalize=True).to_dict() if not eval_action_df.empty else {}
    print(f"Target player: {args.target_player}")
    print(f"Training hands: {args.train_hands}; evaluation hands: {args.eval_hands}")
    print(f"Mean training reward: {train_df['target_reward'].mean():.3f}")
    print(f"Mean evaluation reward: {eval_df['target_reward'].mean():.3f}")
    print(f"Evaluation action mix: {action_mix}")
    print(f"Saved to: {output.resolve()}")


if __name__ == "__main__":
    main()
