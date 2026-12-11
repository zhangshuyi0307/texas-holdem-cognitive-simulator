from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import deep_rl_policy as deep
import simulate_texas_holdem_300_repetitions as continuous
import simulate_texas_holdem_four_players as holdem


DEFAULT_OUTPUT = "outputs_deep_rl_continuous"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train one neural poker agent across complete continuous 300-stage sessions."
    )
    parser.add_argument("--train-sessions", type=int, default=10)
    parser.add_argument("--eval-sessions", type=int, default=3)
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--target-player", default="allin_lover", choices=[config.name for config in holdem.PLAYERS])
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    return parser.parse_args()


def target_index(name: str) -> int:
    return next(i for i, config in enumerate(holdem.PLAYERS) if config.name == name)


def session_objective(final_net_income: float, rebuy_count: int) -> tuple[float, float, float]:
    """Return interpretable net-income, rebuy, and combined learning objectives."""
    net_component = np.sign(final_net_income) * np.log1p(abs(final_net_income) / continuous.BUYIN_COST)
    rebuy_component = -np.log1p(rebuy_count)
    combined = 0.80 * net_component + 0.20 * rebuy_component
    normalized = float(np.tanh(np.clip(combined / 4.0, -3.0, 3.0)))
    return float(net_component), float(rebuy_component), normalized


def append_initial_buyins(records: list[dict], n_games: int) -> None:
    for config in holdem.PLAYERS:
        records.append(
            {
                "game": 1,
                "player": config.name,
                "player_label": config.label,
                "plot_label": config.plot_label,
                "cost": continuous.BUYIN_COST,
                "chips_added": continuous.BUYIN_CHIPS,
                "buy_probability": 1.0,
                "forced": False,
                "reason": "initial_buyin",
                "total_cost_after": continuous.BUYIN_COST,
                "stack_after": continuous.BUYIN_CHIPS,
            }
        )


def run_one_session(
    n_games: int,
    target: int,
    policy: deep.DeepCorrectionPolicy,
    seed: int,
    training: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n_players = len(holdem.PLAYERS)
    stacks = [continuous.BUYIN_CHIPS] * n_players
    total_costs = [continuous.BUYIN_COST] * n_players
    player_memory = holdem.initialize_player_memory(n_players)
    player_memory[target]["deep_controller"] = policy
    dealer = 0
    session_hand = 0
    all_actions = []
    stack_records = []
    game_summaries = []
    rebuy_records = []
    append_initial_buyins(rebuy_records, n_games)

    policy.evaluation_mode = not training
    policy.begin_episode()

    for game_number in range(1, n_games + 1):
        continuous.handle_rebuys_before_game(
            game_number, stacks, total_costs, player_memory, rng, rebuy_records
        )
        start_stacks = stacks[:]
        target_remaining = continuous.target_remaining_for_game(game_number)
        hands_in_game = 0
        while (
            continuous.active_count(stacks) > target_remaining
            and hands_in_game < continuous.MAX_HANDS_PER_CONTINUOUS_GAME
        ):
            hands_in_game += 1
            session_hand += 1
            blind_hand_number = hands_in_game + continuous.blind_offset_for_stacks(stacks)
            _, action_records, stacks = holdem.play_hand(
                rng,
                blind_hand_number,
                dealer,
                stacks,
                player_memory,
            )
            for record in action_records:
                record["game"] = game_number
                record["hand_in_game"] = hands_in_game
                record["session_hand"] = session_hand
                if record["player"] == holdem.PLAYERS[target].name:
                    all_actions.append(record.copy())
            for player, config in enumerate(holdem.PLAYERS):
                stack_records.append(
                    {
                        "game": game_number,
                        "hand_in_game": hands_in_game,
                        "session_hand": session_hand,
                        "player": config.name,
                        "player_label": config.label,
                        "plot_label": config.plot_label,
                        "stack": stacks[player],
                        "total_cost": total_costs[player],
                        "net_income": stacks[player] - total_costs[player],
                    }
                )
            dealer = (dealer + 1) % n_players

        game_summaries.append(
            continuous.complete_game_summary(
                game_number,
                start_stacks,
                stacks[:],
                total_costs,
                hands_in_game,
                target_remaining,
            )
        )

    for player, config in enumerate(holdem.PLAYERS):
        player_rebuys = [row for row in rebuy_records if row["player"] == config.name]
        paid_rebuys = [row for row in player_rebuys if row["cost"] > 0 and row["reason"] != "initial_buyin"]
        final_rows = {
            "player": config.name,
            "player_label": config.label,
            "plot_label": config.plot_label,
            "final_chips": stacks[player],
            "total_buyin_cost": total_costs[player],
            "net_income": stacks[player] - total_costs[player],
            "buyin_count": sum(row["cost"] > 0 for row in player_rebuys),
            "rebuy_count": len(paid_rebuys),
            "forced_rebuy_count": sum(bool(row["forced"]) for row in paid_rebuys),
            "declined_rebuy_count": sum(row["chips_added"] == 0 for row in player_rebuys),
        }
        if player == target:
            target_summary = final_rows

    net_component, rebuy_component, normalized_reward = session_objective(
        target_summary["net_income"], target_summary["rebuy_count"]
    )
    update_report = policy.finish_episode(normalized_reward) if training else None
    session_row = {
        "seed": seed,
        "training": training,
        "games": n_games,
        "target_player": holdem.PLAYERS[target].name,
        "final_chips": target_summary["final_chips"],
        "total_buyin_cost": target_summary["total_buyin_cost"],
        "net_income": target_summary["net_income"],
        "rebuy_count": target_summary["rebuy_count"],
        "forced_rebuy_count": target_summary["forced_rebuy_count"],
        "net_income_component": net_component,
        "rebuy_component": rebuy_component,
        "learning_reward": normalized_reward,
        "decisions": update_report.decisions if update_report else 0,
        "loss": update_report.loss if update_report else np.nan,
        "policy_loss": update_report.policy_loss if update_report else np.nan,
        "value_loss": update_report.value_loss if update_report else np.nan,
        "entropy": update_report.entropy if update_report else np.nan,
    }
    return (
        pd.DataFrame([session_row]),
        pd.DataFrame(all_actions),
        pd.DataFrame(stack_records),
        pd.DataFrame(game_summaries),
        pd.DataFrame(rebuy_records),
    )


def plot_results(session_df: pd.DataFrame, actions_df: pd.DataFrame, output: Path) -> None:
    train = session_df[session_df["training"] == True]
    evaluation = session_df[session_df["training"] == False]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    if not train.empty:
        axes[0, 0].plot(train["session"], train["net_income"], marker="o", label="train")
        axes[0, 0].plot(train["session"], train["net_income"].rolling(5, min_periods=1).mean(), label="train rolling mean")
    if not evaluation.empty:
        axes[0, 0].scatter(evaluation["session"], evaluation["net_income"], label="evaluation")
    axes[0, 0].axhline(0, color="black", linewidth=1)
    axes[0, 0].set_title("Final net income per continuous 300-stage session")
    axes[0, 0].set_xlabel("Session")
    axes[0, 0].set_ylabel("Net income")
    axes[0, 0].legend()

    if not evaluation.empty:
        axes[0, 1].hist(evaluation["net_income"], bins=max(3, min(10, len(evaluation))), alpha=0.8)
    axes[0, 1].set_title("Evaluation net-income distribution")
    axes[0, 1].set_xlabel("Net income")
    axes[0, 1].set_ylabel("Sessions")

    if not session_df.empty:
        for label, data in session_df.groupby("training"):
            axes[1, 0].plot(data["session"], data["rebuy_count"], marker="o", label="train" if label else "evaluation")
    axes[1, 0].set_title("Buy-in / rebuy count")
    axes[1, 0].set_xlabel("Session")
    axes[1, 0].set_ylabel("Rebuys")
    axes[1, 0].legend()

    if not actions_df.empty:
        mix = actions_df["action"].value_counts(normalize=True).reindex(["fold", "call", "check", "raise", "allin"], fill_value=0)
        axes[1, 1].bar(mix.index, mix.values)
    axes[1, 1].set_title("Target evaluation action mix")
    axes[1, 1].set_ylabel("Proportion")
    fig.suptitle("Deep RL across continuous 300-stage poker sessions")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    target = target_index(args.target_player)
    policy = deep.DeepCorrectionPolicy(seed=args.seed)

    session_rows = []
    action_rows = []
    stack_rows = []
    game_rows = []
    rebuy_rows = []
    for session in range(1, args.train_sessions + 1):
        summary, actions, stacks, games, rebuys = run_one_session(
            args.games, target, policy, args.seed + session - 1, True
        )
        summary["session"] = session
        session_rows.append(summary)
        action_rows.append(actions.assign(session=session))
        stack_rows.append(stacks.assign(session=session))
        game_rows.append(games.assign(session=session))
        rebuy_rows.append(rebuys.assign(session=session))
        print(f"finished training session {session}/{args.train_sessions}")

    policy.save(output / "deep_policy_continuous.pt")
    for session in range(1, args.eval_sessions + 1):
        summary, actions, stacks, games, rebuys = run_one_session(
            args.games, target, policy, args.seed + args.train_sessions + session - 1, False
        )
        summary["session"] = args.train_sessions + session
        session_rows.append(summary)
        action_rows.append(actions.assign(session=args.train_sessions + session))
        stack_rows.append(stacks.assign(session=args.train_sessions + session))
        game_rows.append(games.assign(session=args.train_sessions + session))
        rebuy_rows.append(rebuys.assign(session=args.train_sessions + session))
        print(f"finished evaluation session {session}/{args.eval_sessions}")

    sessions_df = pd.concat(session_rows, ignore_index=True)
    actions_df = pd.concat(action_rows, ignore_index=True) if any(not x.empty for x in action_rows) else pd.DataFrame()
    stacks_df = pd.concat(stack_rows, ignore_index=True)
    games_df = pd.concat(game_rows, ignore_index=True)
    rebuys_df = pd.concat(rebuy_rows, ignore_index=True)
    sessions_df.to_csv(output / "continuous_session_metrics.csv", index=False)
    actions_df.to_csv(output / "continuous_target_actions.csv", index=False)
    stacks_df.to_csv(output / "continuous_stack_traces.csv", index=False)
    games_df.to_csv(output / "continuous_game_summaries.csv", index=False)
    rebuys_df.to_csv(output / "continuous_rebuys.csv", index=False)
    plot_results(sessions_df, actions_df, output / "deep_rl_continuous_summary.png")

    evaluation = sessions_df[sessions_df["training"] == False]
    print("\nContinuous deep RL summary:")
    print(evaluation[["session", "net_income", "rebuy_count", "final_chips", "total_buyin_cost"]].to_string(index=False))
    print(f"Saved to: {output.resolve()}")


if __name__ == "__main__":
    main()
