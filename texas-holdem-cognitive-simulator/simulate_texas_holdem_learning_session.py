from __future__ import annotations

import copy
import os
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import simulate_texas_holdem_four_players as holdem


SEED = 20260801
TRAIN_GAMES = 1000
TEST_GAMES = 200
MAX_HANDS_PER_GAME = 220
OUTPUT_DIR = "outputs_learning_session"


def set_learning_enabled(player_memory, enabled: bool) -> None:
    for memory in player_memory:
        memory["learning_enabled"] = enabled


def play_one_game(rng, player_memory, game_number: int, phase: str):
    stacks = [holdem.STARTING_STACK] * len(holdem.PLAYERS)
    dealer = game_number % len(holdem.PLAYERS)
    hand_records = []
    action_records = []
    stack_records = []
    hands_played = 0

    while sum(stack > 0 for stack in stacks) > 1 and hands_played < MAX_HANDS_PER_GAME:
        hands_played += 1
        records, actions, stacks = holdem.play_hand(
            rng,
            hands_played,
            dealer,
            stacks,
            player_memory,
        )
        for record in records:
            record["phase"] = phase
            record["game"] = game_number
            record["hand_in_game"] = hands_played
            hand_records.append(record)
        for record in actions:
            record["phase"] = phase
            record["game"] = game_number
            record["hand_in_game"] = hands_played
            player_index = next(
                i for i, config in enumerate(holdem.PLAYERS)
                if config.name == record["player"]
            )
            record["plot_label"] = holdem.PLAYERS[player_index].plot_label
            action_records.append(record)
        for player, config in enumerate(holdem.PLAYERS):
            stack_records.append(
                {
                    "phase": phase,
                    "game": game_number,
                    "hand_in_game": hands_played,
                    "player": config.name,
                    "player_label": config.label,
                    "plot_label": config.plot_label,
                    "stack": stacks[player],
                    "net_chips": stacks[player] - holdem.STARTING_STACK,
                }
            )
        dealer = (dealer + 1) % len(holdem.PLAYERS)

    winner = int(np.argmax(stacks))
    return {
        "phase": phase,
        "game": game_number,
        "hands_played": hands_played,
        "winner": holdem.PLAYERS[winner].name,
        "winner_label": holdem.PLAYERS[winner].label,
        "winner_plot_label": holdem.PLAYERS[winner].plot_label,
        "winner_stack": stacks[winner],
        "finished_by_one_player": sum(stack > 0 for stack in stacks) == 1,
        "final_stacks": stacks,
        "hands": hand_records,
        "actions": action_records,
        "stacks": stack_records,
    }


def summarize_phase(game_results, phase: str) -> pd.DataFrame:
    winner_counts = Counter(result["winner"] for result in game_results)
    rows = []
    for player, config in enumerate(holdem.PLAYERS):
        final_stacks = [result["final_stacks"][player] for result in game_results]
        net_chips = [stack - holdem.STARTING_STACK for stack in final_stacks]
        rows.append(
            {
                "phase": phase,
                "player": config.name,
                "player_label": config.label,
                "plot_label": config.plot_label,
                "games": len(game_results),
                "wins": winner_counts[config.name],
                "win_rate": winner_counts[config.name] / max(len(game_results), 1),
                "mean_final_stack": float(np.mean(final_stacks)),
                "mean_net_chips": float(np.mean(net_chips)),
                "total_net_chips": int(np.sum(net_chips)),
                "std_final_stack": float(np.std(final_stacks)),
            }
        )
    return pd.DataFrame(rows).sort_values(["win_rate", "mean_net_chips"], ascending=False)


def q_summary(player_memory) -> pd.DataFrame:
    rows = []
    for player, config in enumerate(holdem.PLAYERS):
        contexts = sorted({key[0] for key in player_memory[player]["q_values"]})
        for context in contexts:
            values = {
                family: holdem.q_value(player_memory, player, config, context, family)
                for family in holdem.ACTION_FAMILIES
            }
            best_action = max(values, key=values.get)
            row = {
                "player": config.name,
                "player_label": config.label,
                "plot_label": config.plot_label,
                "context": context,
                "best_learned_action": best_action,
            }
            for family in holdem.ACTION_FAMILIES:
                row[f"q_{family}"] = values[family]
                row[f"updates_{family}"] = player_memory[player]["q_updates"].get(
                    (context, family),
                    0,
                )
            rows.append(row)
    return pd.DataFrame(rows)


def action_rate_summary(actions_df: pd.DataFrame) -> pd.DataFrame:
    if actions_df.empty:
        return pd.DataFrame()
    rows = []
    for label, data in actions_df.groupby("plot_label"):
        total = max(len(data), 1)
        rows.append(
            {
                "plot_label": label,
                "fold_rate": float((data["action"] == "fold").sum() / total),
                "call_check_rate": float(data["action"].isin(["call", "check"]).sum() / total),
                "raise_rate": float((data["action"] == "raise").sum() / total),
                "allin_rate": float((data["action"] == "allin").sum() / total),
                "bluff_rate": float(data["is_bluff_attempt"].fillna(False).sum() / total),
            }
        )
    return pd.DataFrame(rows)


def plot_results(train_summary, test_summary, train_games_df, test_games_df, q_df, test_actions_df):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)

    test_order = test_summary.sort_values("win_rate", ascending=True)
    axes[0, 0].barh(test_order["plot_label"], test_order["win_rate"])
    axes[0, 0].set_title("Test win rate after 1000 training games")
    axes[0, 0].set_xlabel("Win rate in 200 test games")

    net_order = test_summary.sort_values("mean_net_chips", ascending=True)
    axes[0, 1].barh(net_order["plot_label"], net_order["mean_net_chips"])
    axes[0, 1].axvline(0, color="black", linewidth=1)
    axes[0, 1].set_title("Mean net chips in test games")
    axes[0, 1].set_xlabel("Mean final stack - 1000")

    train_roll = train_games_df.copy()
    train_roll["win_value"] = 1
    pivot = train_roll.pivot_table(
        index="game",
        columns="winner_plot_label",
        values="win_value",
        aggfunc="sum",
        fill_value=0,
    )
    rolling = pivot.rolling(window=50, min_periods=10).mean()
    for label in rolling.columns:
        axes[1, 0].plot(rolling.index, rolling[label], label=label)
    axes[1, 0].set_title("Training rolling win rate")
    axes[1, 0].set_xlabel("Training game")
    axes[1, 0].set_ylabel("50-game rolling rate")
    axes[1, 0].legend(fontsize=7)

    action_rates = action_rate_summary(test_actions_df)
    if not action_rates.empty:
        action_rates = action_rates.set_index("plot_label").loc[test_summary["plot_label"]]
        bottom = np.zeros(len(action_rates))
        x = np.arange(len(action_rates))
        for col, label in [
            ("fold_rate", "fold"),
            ("call_check_rate", "call/check"),
            ("raise_rate", "raise"),
            ("allin_rate", "all-in"),
        ]:
            axes[1, 1].bar(x, action_rates[col], bottom=bottom, label=label)
            bottom += action_rates[col].to_numpy()
        axes[1, 1].set_xticks(x, action_rates.index, rotation=35, ha="right")
        axes[1, 1].set_title("Action mix in test games")
        axes[1, 1].set_ylabel("Action proportion")
        axes[1, 1].legend(fontsize=8)

    fig.savefig(f"{OUTPUT_DIR}/learning_test_summary.png", dpi=200)

    if not q_df.empty:
        q_best = (
            q_df.sort_values("context")
            .groupby(["plot_label", "best_learned_action"])
            .size()
            .reset_index(name="contexts")
        )
        fig2, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
        pivot_q = q_best.pivot_table(
            index="plot_label",
            columns="best_learned_action",
            values="contexts",
            fill_value=0,
        )
        pivot_q = pivot_q.loc[test_summary["plot_label"]]
        pivot_q.plot(kind="bar", stacked=True, ax=ax)
        ax.set_title("What each player learned: best Q action by context")
        ax.set_xlabel("")
        ax.set_ylabel("Number of learned contexts")
        fig2.savefig(f"{OUTPUT_DIR}/learned_q_action_profile.png", dpi=200)

    plt.show()


def run_learning_session(
    train_games: int = TRAIN_GAMES,
    test_games: int = TEST_GAMES,
    seed: int = SEED,
    show_plots: bool = True,
):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_players = len(holdem.PLAYERS)
    player_memory = holdem.initialize_player_memory(n_players)

    set_learning_enabled(player_memory, True)
    train_results = []
    train_hands = []
    train_actions = []
    train_stacks = []
    for game in range(1, train_games + 1):
        result = play_one_game(rng, player_memory, game, "train")
        train_results.append(result)
        train_hands.extend(result["hands"])
        train_actions.extend(result["actions"])
        train_stacks.extend(result["stacks"])
        if game % 100 == 0:
            print(f"finished training {game}/{train_games} games")

    trained_memory = copy.deepcopy(player_memory)
    eval_memory = copy.deepcopy(trained_memory)
    set_learning_enabled(eval_memory, False)

    test_results = []
    test_hands = []
    test_actions = []
    test_stacks = []
    for game in range(1, test_games + 1):
        result = play_one_game(rng, eval_memory, game, "test")
        test_results.append(result)
        test_hands.extend(result["hands"])
        test_actions.extend(result["actions"])
        test_stacks.extend(result["stacks"])
        if game % 50 == 0:
            print(f"finished testing {game}/{test_games} games")

    train_games_df = pd.DataFrame(
        [
            {
                key: value
                for key, value in result.items()
                if key not in ["hands", "actions", "stacks", "final_stacks"]
            }
            | {
                f"final_stack_{holdem.PLAYERS[i].name}": result["final_stacks"][i]
                for i in range(n_players)
            }
            for result in train_results
        ]
    )
    test_games_df = pd.DataFrame(
        [
            {
                key: value
                for key, value in result.items()
                if key not in ["hands", "actions", "stacks", "final_stacks"]
            }
            | {
                f"final_stack_{holdem.PLAYERS[i].name}": result["final_stacks"][i]
                for i in range(n_players)
            }
            for result in test_results
        ]
    )
    train_summary = summarize_phase(train_results, "train")
    test_summary = summarize_phase(test_results, "test")
    q_df = q_summary(trained_memory)

    train_hands_df = pd.DataFrame(train_hands)
    train_actions_df = pd.DataFrame(train_actions)
    train_stacks_df = pd.DataFrame(train_stacks)
    test_hands_df = pd.DataFrame(test_hands)
    test_actions_df = pd.DataFrame(test_actions)
    test_stacks_df = pd.DataFrame(test_stacks)

    train_games_df.to_csv(f"{OUTPUT_DIR}/train_1000_games.csv", index=False)
    test_games_df.to_csv(f"{OUTPUT_DIR}/test_200_games.csv", index=False)
    train_summary.to_csv(f"{OUTPUT_DIR}/train_summary.csv", index=False)
    test_summary.to_csv(f"{OUTPUT_DIR}/test_summary.csv", index=False)
    q_df.to_csv(f"{OUTPUT_DIR}/learned_q_values.csv", index=False)
    train_hands_df.to_csv(f"{OUTPUT_DIR}/train_hands.csv", index=False)
    train_actions_df.to_csv(f"{OUTPUT_DIR}/train_actions.csv", index=False)
    train_stacks_df.to_csv(f"{OUTPUT_DIR}/train_stack_traces.csv", index=False)
    test_hands_df.to_csv(f"{OUTPUT_DIR}/test_hands.csv", index=False)
    test_actions_df.to_csv(f"{OUTPUT_DIR}/test_actions.csv", index=False)
    test_stacks_df.to_csv(f"{OUTPUT_DIR}/test_stack_traces.csv", index=False)

    print("\nTraining summary:")
    print(train_summary[["player_label", "wins", "win_rate", "mean_net_chips"]].to_string(index=False))
    print("\nTest summary after learning:")
    print(test_summary[["player_label", "wins", "win_rate", "mean_net_chips"]].to_string(index=False))

    winner = test_summary.iloc[0]
    print(
        f"\nBest test player: {winner['plot_label']} "
        f"with win_rate={winner['win_rate']:.3f}, "
        f"mean_net_chips={winner['mean_net_chips']:.1f}"
    )

    if show_plots:
        plot_results(train_summary, test_summary, train_games_df, test_games_df, q_df, test_actions_df)

    return {
        "train_games": train_games_df,
        "test_games": test_games_df,
        "train_summary": train_summary,
        "test_summary": test_summary,
        "q_values": q_df,
        "train_actions": train_actions_df,
        "test_actions": test_actions_df,
    }


if __name__ == "__main__":
    run_learning_session()
