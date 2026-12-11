import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import simulate_texas_holdem_four_players as holdem


BASE_SEED = 20260801
N_GAMES = 300
BUYIN_COST = 1000
BUYIN_CHIPS = 1000
MAX_HANDS_PER_CONTINUOUS_GAME = 500


def active_count(stacks):
    return sum(stack > 0 for stack in stacks)


def blind_offset_for_stacks(stacks):
    active_stacks = [stack for stack in stacks if stack > 0]
    if not active_stacks:
        return 0
    average_stack = max(float(np.mean(active_stacks)), holdem.STARTING_STACK)
    if average_stack <= holdem.STARTING_STACK:
        return 0
    level_boost = int(np.log(average_stack / holdem.STARTING_STACK) / np.log(holdem.BLIND_GROWTH))
    return max(0, level_boost * holdem.BLIND_LEVEL_HANDS)


def target_remaining_for_game(game_number: int) -> int:
    if game_number <= 290:
        return 3
    if game_number <= 295:
        return 2
    return 1


def final_ten_rebuy_decision(player, game_number, stacks, total_costs, player_memory, rng):
    config = holdem.PLAYERS[player]
    remaining_games = N_GAMES - game_number + 1
    current_stack = stacks[player]
    current_net = current_stack - total_costs[player]
    total_chips = max(sum(stacks), 1)
    chip_share = current_stack / total_chips
    table_leader_stack = max(stacks)
    behind_leader = max(0, table_leader_stack - current_stack) / max(total_chips, 1)
    foldability = holdem.opponent_foldability_info(
        player_memory,
        player,
        [stacks[i] <= 0 for i in range(len(stacks))],
    )["opponent_foldability_belief"]
    allin_reputation = holdem.opponent_allin_reputation_belief(
        player_memory,
        player,
        [stacks[i] <= 0 for i in range(len(stacks))],
    )

    name = config.name
    reason = "default_late_rebuy"
    buy_probability = 0.50

    if name == "conservative_rational":
        if current_net < -1800 or remaining_games <= 3 and behind_leader > 0.35:
            buy_probability = 0.10
            reason = "protect_bankroll_bad_expectation"
        elif current_net > 500:
            buy_probability = 0.28
            reason = "already_profitable_profit_protection"
        else:
            buy_probability = 0.48
            reason = "selective_positive_expectation"
    elif name == "tight_aggressive":
        if current_net < -2200 and remaining_games <= 4:
            buy_probability = 0.18
            reason = "too_late_for_selective_style"
        elif allin_reputation > 0.18:
            buy_probability = 0.42
            reason = "can_wait_to_trap_aggressive_table"
        else:
            buy_probability = 0.52
            reason = "disciplined_rebuy"
    elif name == "loss_gain_sensitive":
        if current_net > 600:
            buy_probability = 0.16
            reason = "protect_existing_gain"
        elif current_net < -2600:
            buy_probability = 0.20
            reason = "large_loss_avoid_more_pain"
        else:
            buy_probability = 0.64
            reason = "near_break_even_chase_recovery"
    elif name == "calling_station":
        if current_net < -3200 and remaining_games <= 3:
            buy_probability = 0.34
            reason = "loss_too_large_even_for_caller"
        else:
            buy_probability = 0.78
            reason = "wants_to_keep_seeing_cards"
    elif name == "bluffer":
        if foldability > 0.52:
            buy_probability = 0.74
            reason = "table_still_bluffable"
        elif current_net < -2600:
            buy_probability = 0.28
            reason = "table_not_foldable_and_losing"
        else:
            buy_probability = 0.50
            reason = "uncertain_bluff_space"
    elif name == "loose_aggressive":
        if current_net < -3600 and remaining_games <= 2:
            buy_probability = 0.30
            reason = "too_few_hands_for_pressure"
        else:
            buy_probability = 0.78
            reason = "believes_pressure_can_recover"
    elif name == "impulsive_aggressive":
        if current_net < -5200 and remaining_games == 1:
            buy_probability = 0.42
            reason = "late_extreme_loss_partial_cooling"
        else:
            buy_probability = 0.90
            reason = "revenge_comeback_impulse"
    elif name == "allin_lover":
        if allin_reputation > 0.26 and current_net < -3200 and remaining_games <= 3:
            buy_probability = 0.38
            reason = "recognized_and_punished"
        else:
            buy_probability = 0.86
            reason = "one_big_pot_can_flip_result"

    if chip_share > 0.20 and current_net > 0:
        buy_probability *= 0.75
        reason += "_less_need_when_ahead"
    buy_probability = float(np.clip(buy_probability, 0.02, 0.98))
    will_buy = bool(rng.random() < buy_probability)
    return will_buy, buy_probability, reason


def record_rebuy(rebuy_records, game_number, player, reason, buy_probability, forced, total_costs, stacks):
    stacks[player] += BUYIN_CHIPS
    total_costs[player] += BUYIN_COST
    rebuy_records.append(
        {
            "game": game_number,
            "player": holdem.PLAYERS[player].name,
            "player_label": holdem.PLAYERS[player].label,
            "plot_label": holdem.PLAYERS[player].plot_label,
            "cost": BUYIN_COST,
            "chips_added": BUYIN_CHIPS,
            "buy_probability": buy_probability,
            "forced": forced,
            "reason": reason,
            "total_cost_after": total_costs[player],
            "stack_after": stacks[player],
        }
    )


def handle_rebuys_before_game(game_number, stacks, total_costs, player_memory, rng, rebuy_records):
    for player, stack in enumerate(stacks):
        if stack > 0:
            continue
        if game_number <= 290:
            record_rebuy(
                rebuy_records,
                game_number,
                player,
                "regular_game_auto_rebuy",
                1.0,
                False,
                total_costs,
                stacks,
            )
        else:
            will_buy, probability, reason = final_ten_rebuy_decision(
                player,
                game_number,
                stacks,
                total_costs,
                player_memory,
                rng,
            )
            if will_buy:
                record_rebuy(
                    rebuy_records,
                    game_number,
                    player,
                    reason,
                    probability,
                    False,
                    total_costs,
                    stacks,
                )
            else:
                rebuy_records.append(
                    {
                        "game": game_number,
                        "player": holdem.PLAYERS[player].name,
                        "player_label": holdem.PLAYERS[player].label,
                        "plot_label": holdem.PLAYERS[player].plot_label,
                        "cost": 0,
                        "chips_added": 0,
                        "buy_probability": probability,
                        "forced": False,
                        "reason": f"declined_{reason}",
                        "total_cost_after": total_costs[player],
                        "stack_after": stacks[player],
                    }
                )

    if game_number < N_GAMES and active_count(stacks) <= 1:
        for player, stack in enumerate(stacks):
            if stack <= 0:
                record_rebuy(
                    rebuy_records,
                    game_number,
                    player,
                    "forced_rebuy_to_keep_session_alive",
                    1.0,
                    True,
                    total_costs,
                    stacks,
                )


def complete_game_summary(game_number, start_stacks, end_stacks, total_costs, hands_in_game, target_remaining):
    chip_leader = int(np.argmax(end_stacks))
    net_income = [end_stacks[i] - total_costs[i] for i in range(len(end_stacks))]
    net_leader = int(np.argmax(net_income))
    return {
        "game": game_number,
        "target_remaining": target_remaining,
        "hands_in_game": hands_in_game,
        "active_start": active_count(start_stacks),
        "active_end": active_count(end_stacks),
        "chip_leader": holdem.PLAYERS[chip_leader].name,
        "chip_leader_label": holdem.PLAYERS[chip_leader].label,
        "chip_leader_stack": end_stacks[chip_leader],
        "net_leader": holdem.PLAYERS[net_leader].name,
        "net_leader_label": holdem.PLAYERS[net_leader].label,
        "net_leader_income": net_income[net_leader],
        "total_chips": sum(end_stacks),
        "total_buyin_cost": sum(total_costs),
    }


def run_continuous_session(
    n_games=N_GAMES,
    seed=BASE_SEED,
    show_plots=True,
    output_dir="outputs_300_repetitions_standard_rules",
):
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_players = len(holdem.PLAYERS)
    stacks = [BUYIN_CHIPS] * n_players
    total_costs = [BUYIN_COST] * n_players
    player_memory = holdem.initialize_player_memory(n_players)
    dealer = 0
    session_hand = 0

    all_hands = []
    all_actions = []
    stack_records = []
    game_summaries = []
    rebuy_records = []

    for player, config in enumerate(holdem.PLAYERS):
        rebuy_records.append(
            {
                "game": 1,
                "player": config.name,
                "player_label": config.label,
                "plot_label": config.plot_label,
                "cost": BUYIN_COST,
                "chips_added": BUYIN_CHIPS,
                "buy_probability": 1.0,
                "forced": False,
                "reason": "initial_buyin",
                "total_cost_after": total_costs[player],
                "stack_after": stacks[player],
            }
        )

    for game_number in range(1, n_games + 1):
        handle_rebuys_before_game(game_number, stacks, total_costs, player_memory, rng, rebuy_records)
        start_stacks = stacks[:]
        target_remaining = target_remaining_for_game(game_number)
        hands_in_game = 0

        while (
            active_count(stacks) > target_remaining
            and hands_in_game < MAX_HANDS_PER_CONTINUOUS_GAME
        ):
            hands_in_game += 1
            session_hand += 1
            blind_hand_number = hands_in_game + blind_offset_for_stacks(stacks)
            hand_records, action_records, stacks = holdem.play_hand(
                rng,
                blind_hand_number,
                dealer,
                stacks,
                player_memory,
            )
            for record in hand_records:
                record["game"] = game_number
                record["blind_hand_number"] = record["hand"]
                record["hand_in_game"] = hands_in_game
                record["session_hand"] = session_hand
                all_hands.append(record)
            for record in action_records:
                record["game"] = game_number
                record["blind_hand_number"] = record["hand"]
                record["hand_in_game"] = hands_in_game
                record["session_hand"] = session_hand
                all_actions.append(record)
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
            next_button = holdem.next_active_seat(dealer, stacks)
            if next_button is not None:
                dealer = next_button

        game_summaries.append(
            complete_game_summary(
                game_number,
                start_stacks,
                stacks[:],
                total_costs,
                hands_in_game,
                target_remaining,
            )
        )

        if game_number % 25 == 0:
            print(f"finished {game_number}/{n_games} continuous games")

    hands_df = pd.DataFrame(all_hands)
    actions_df = pd.DataFrame(all_actions)
    stacks_df = pd.DataFrame(stack_records)
    rebuys_df = pd.DataFrame(rebuy_records)
    games_df = pd.DataFrame(game_summaries)

    final_rows = []
    for player, config in enumerate(holdem.PLAYERS):
        player_rebuys = rebuys_df[rebuys_df["player"] == config.name]
        paid_rebuys = player_rebuys[
            (player_rebuys["cost"] > 0)
            & (player_rebuys["reason"] != "initial_buyin")
        ]
        final_chips = stacks[player]
        total_cost = total_costs[player]
        final_rows.append(
            {
                "player": config.name,
                "player_label": config.label,
                "plot_label": config.plot_label,
                "final_chips": final_chips,
                "cashout_value": final_chips,
                "total_buyin_cost": total_cost,
                "net_income": final_chips - total_cost,
                "buyin_count": int((player_rebuys["cost"] > 0).sum()),
                "rebuy_count": int(len(paid_rebuys)),
                "forced_rebuy_count": int(player_rebuys["forced"].sum()),
                "declined_rebuy_count": int((player_rebuys["chips_added"] == 0).sum()),
            }
        )
    financials = pd.DataFrame(final_rows)
    financials["chip_rank"] = financials["final_chips"].rank(method="min", ascending=False).astype(int)
    financials["net_income_rank"] = financials["net_income"].rank(method="min", ascending=False).astype(int)
    financials = financials.sort_values(["net_income", "final_chips"], ascending=False)

    hands_df.to_csv(os.path.join(output_dir, "texas_holdem_continuous_hands.csv"), index=False)
    actions_df.to_csv(os.path.join(output_dir, "texas_holdem_continuous_actions.csv"), index=False)
    stacks_df.to_csv(os.path.join(output_dir, "texas_holdem_continuous_stack_traces.csv"), index=False)
    games_df.to_csv(os.path.join(output_dir, "texas_holdem_continuous_games.csv"), index=False)
    rebuys_df.to_csv(os.path.join(output_dir, "texas_holdem_continuous_rebuys.csv"), index=False)
    financials.to_csv(os.path.join(output_dir, "texas_holdem_continuous_financials.csv"), index=False)
    financials.to_csv(os.path.join(output_dir, "texas_holdem_300_group_summary.csv"), index=False)
    games_df.to_csv(os.path.join(output_dir, "texas_holdem_300_game_summary.csv"), index=False)
    stacks_df.to_csv(os.path.join(output_dir, "texas_holdem_300_stack_traces.csv"), index=False)

    print(f"\nContinuous {n_games}-game financial summary:")
    print(
        financials[
            [
                "player_label",
                "final_chips",
                "total_buyin_cost",
                "net_income",
                "buyin_count",
                "rebuy_count",
                "forced_rebuy_count",
                "declined_rebuy_count",
                "chip_rank",
                "net_income_rank",
            ]
        ].to_string(index=False)
    )

    chip_winner = financials.sort_values("final_chips", ascending=False).iloc[0]
    net_winner = financials.sort_values("net_income", ascending=False).iloc[0]
    print(
        f"\nMost chips: {chip_winner['plot_label']} = {chip_winner['final_chips']} chips"
    )
    print(
        f"Most net income: {net_winner['plot_label']} = {net_winner['net_income']} money"
    )

    if show_plots:
        plot_continuous_results(financials, stacks_df, rebuys_df, games_df, output_dir)

    return {
        "hands": hands_df,
        "actions": actions_df,
        "stacks": stacks_df,
        "games": games_df,
        "rebuys": rebuys_df,
        "financials": financials,
    }


def plot_continuous_results(
    financials,
    stacks_df,
    rebuys_df,
    games_df,
    output_dir="outputs_300_repetitions_standard_rules",
):
    order = financials.sort_values("net_income", ascending=False)["plot_label"].tolist()
    plot_financials = financials.set_index("plot_label").loc[order].reset_index()
    y_pos = np.arange(len(plot_financials))

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)

    axes[0, 0].barh(y_pos, plot_financials["final_chips"])
    axes[0, 0].set_title("Final chips after continuous 300 games")
    axes[0, 0].set_xlabel("Chips")
    axes[0, 0].set_yticks(y_pos, plot_financials["plot_label"])
    axes[0, 0].invert_yaxis()

    axes[0, 1].barh(y_pos, plot_financials["net_income"])
    axes[0, 1].axvline(0, color="black", linewidth=1)
    axes[0, 1].set_title("Net income after cashout")
    axes[0, 1].set_xlabel("Cashout value - buy-in cost")
    axes[0, 1].set_yticks(y_pos, plot_financials["plot_label"])
    axes[0, 1].invert_yaxis()

    axes[1, 0].barh(y_pos, plot_financials["total_buyin_cost"])
    axes[1, 0].set_title("Total buy-in cost")
    axes[1, 0].set_xlabel("Money spent")
    axes[1, 0].set_yticks(y_pos, plot_financials["plot_label"])
    axes[1, 0].invert_yaxis()

    axes[1, 1].barh(y_pos, plot_financials["rebuy_count"])
    axes[1, 1].set_title("Rebuy count")
    axes[1, 1].set_xlabel("Times bought after initial buy-in")
    axes[1, 1].set_yticks(y_pos, plot_financials["plot_label"])
    axes[1, 1].invert_yaxis()

    fig.savefig(os.path.join(output_dir, "texas_holdem_continuous_financial_summary.png"), dpi=200)

    fig2, ax = plt.subplots(figsize=(11, 5))
    if not stacks_df.empty:
        game_trace = (
            stacks_df.sort_values("session_hand")
            .groupby(["game", "plot_label"])
            .tail(1)
            .sort_values("game")
        )
        for label, label_data in game_trace.groupby("plot_label"):
            ax.plot(label_data["game"], label_data["net_income"], label=label)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("Net income trajectory across continuous games")
    ax.set_xlabel("Game")
    ax.set_ylabel("Net income")
    ax.legend(fontsize=8)
    fig2.savefig(os.path.join(output_dir, "texas_holdem_continuous_net_income_trajectory.png"), dpi=200)

    plt.show()


def run_repetitions():
    return run_continuous_session()


if __name__ == "__main__":
    run_continuous_session()
