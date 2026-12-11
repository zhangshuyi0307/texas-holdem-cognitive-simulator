from __future__ import annotations

import argparse
import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import deep_rl_policy as deep
import cognitive_rl_policy as cognitive
import simulate_texas_holdem_300_repetitions as continuous
import simulate_texas_holdem_four_players as holdem


DEFAULT_OUTPUT = "outputs_deep_rl_all_personalities"
PLAYER_NAMES = [config.name for config in holdem.PLAYERS]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train all eight personalities with shared deep RL.")
    parser.add_argument("--train-sessions", type=int, default=10)
    parser.add_argument("--eval-sessions", type=int, default=3)
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--cognitive", action="store_true", help="Use GRU memory, consequence prediction and latent rollouts.")
    parser.add_argument("--pretrained", default="", help="Optional cognitive policy checkpoint to load before RL.")
    parser.add_argument("--rollout-steps", type=int, default=3)
    parser.add_argument("--rollout-weight", type=float, default=0.20)
    parser.add_argument("--prior-anchor-start", type=float, default=0.08)
    parser.add_argument("--prior-anchor-end", type=float, default=0.02)
    parser.add_argument("--diversity-weight", type=float, default=0.05)
    parser.add_argument("--diversity-margin", type=float, default=0.03)
    parser.add_argument("--counterfactual-decisions", type=int, default=4)
    parser.add_argument("--counterfactual-alternatives", type=int, default=2)
    parser.add_argument("--planning-cost", type=float, default=0.01)
    return parser.parse_args()


def initial_buyins(records: list[dict]) -> None:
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


def run_one_session(engine: deep.SharedPersonalityPolicy, n_games: int, seed: int, training: bool):
    rng = np.random.default_rng(seed)
    stacks = [continuous.BUYIN_CHIPS] * len(holdem.PLAYERS)
    total_costs = [continuous.BUYIN_COST] * len(holdem.PLAYERS)
    memory = holdem.initialize_player_memory(len(holdem.PLAYERS))
    controllers = [engine.controller(name) for name in PLAYER_NAMES]
    for index, controller in enumerate(controllers):
        memory[index]["deep_controller"] = controller
        memory[index]["subjective_regret_only"] = True
    engine.evaluation_mode = not training
    cognitive_run = isinstance(engine, cognitive.CognitiveSharedPersonalityPolicy)
    if cognitive_run:
        engine.begin_episode(seed)
    else:
        engine.begin_episode()
    dealer = 0
    session_hand = 0
    action_rows, stack_rows, game_rows, rebuy_rows = [], [], [], []
    initial_buyins(rebuy_rows)
    pending_rebuy_cost = np.zeros(len(holdem.PLAYERS))
    player_indices = {name: i for i, name in enumerate(PLAYER_NAMES)}

    for game_number in range(1, n_games + 1):
        previous_rebuy_count = len(rebuy_rows)
        continuous.handle_rebuys_before_game(
            game_number, stacks, total_costs, memory, rng, rebuy_rows
        )
        for row in rebuy_rows[previous_rebuy_count:]:
            if row["cost"] > 0:
                pending_rebuy_cost[player_indices[row["player"]]] += row["cost"]
        start_stacks = stacks[:]
        target_remaining = continuous.target_remaining_for_game(game_number)
        hands_in_game = 0
        while (
            continuous.active_count(stacks) > target_remaining
            and hands_in_game < continuous.MAX_HANDS_PER_CONTINUOUS_GAME
        ):
            hands_in_game += 1
            session_hand += 1
            hand_start_stacks = stacks[:]
            replay_enabled = cognitive_run and engine.replay_decisions > 0 and engine.replay_alternatives > 0
            if replay_enabled:
                hand_rng_state = copy.deepcopy(rng.bit_generator.state)
                hand_memory_snapshot = copy.deepcopy([
                    {key: value for key, value in item.items() if key != "deep_controller"}
                    for item in memory
                ])
            if hasattr(engine, "begin_hand"):
                engine.begin_hand()
            blind_hand_number = hands_in_game + continuous.blind_offset_for_stacks(stacks)
            _, actions, stacks = holdem.play_hand(
                rng, blind_hand_number, dealer, stacks, memory
            )
            counterfactuals = []
            if replay_enabled and actions:
                counterfactuals = holdem.counterfactual_hand_branches(
                    hand_rng_state,
                    blind_hand_number,
                    dealer,
                    hand_start_stacks,
                    stacks[:],
                    hand_memory_snapshot,
                    actions,
                    max_decisions=engine.replay_decisions,
                    max_alternatives=engine.replay_alternatives,
                )
            if training or cognitive_run:
                hand_rewards, experienced = {}, {}
                for player in {player_indices[row["player"]] for row in actions}:
                    profile = deep.PERSONALITY_REWARD_PROFILES[PLAYER_NAMES[player]]
                    delta = (stacks[player] - hand_start_stacks[player]) / continuous.BUYIN_CHIPS
                    rebuy = pending_rebuy_cost[player] / continuous.BUYIN_COST
                    stack_change = np.log1p(stacks[player] / continuous.BUYIN_CHIPS) - np.log1p(
                        hand_start_stacks[player] / continuous.BUYIN_CHIPS
                    )
                    hand_rewards[player] = float(np.tanh(
                        profile["net"] * delta - profile["rebuy"] * rebuy + profile["stack"] * stack_change
                    ))
                    experienced[player] = float(np.tanh(delta))
                    pending_rebuy_cost[player] = 0
                if cognitive_run:
                    engine.finish_hand_rewards(hand_rewards, actions, experienced_rewards=experienced)
                else:
                    engine.finish_hand_rewards(hand_rewards)
            branches_by_decision = {}
            for branch in counterfactuals:
                branches_by_decision.setdefault(branch["decision_id"], []).append(branch["regret"])
            for record in actions:
                enriched = record.copy()
                record_player = next(
                    index for index, config in enumerate(holdem.PLAYERS)
                    if config.name == record["player"]
                )
                enriched.update({
                    "game": game_number,
                    "hand_in_game": hands_in_game,
                    "session_hand": session_hand,
                    "plot_label": holdem.PLAYERS[record_player].plot_label,
                })
                if cognitive_run:
                    regrets = branches_by_decision.get(record["decision_id"], [])
                    enriched["offline_replay_branches"] = len(regrets)
                    enriched["offline_replay_best_regret_chips"] = max(regrets) if regrets else np.nan
                action_rows.append(enriched)
            for player, config in enumerate(holdem.PLAYERS):
                stack_rows.append(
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
            dealer = (dealer + 1) % len(holdem.PLAYERS)
        summary = continuous.complete_game_summary(
            game_number, start_stacks, stacks[:], total_costs, hands_in_game, target_remaining
        )
        game_rows.append(summary)

    financial_rows = []
    reward_map = {}
    reward_info_map = {}
    for player, config in enumerate(holdem.PLAYERS):
        player_rebuys = [row for row in rebuy_rows if row["player"] == config.name]
        paid_rebuys = [
            row for row in player_rebuys
            if row["cost"] > 0 and row["reason"] != "initial_buyin"
        ]
        final_chips = stacks[player]
        total_cost = total_costs[player]
        net_income = final_chips - total_cost
        reward = engine.personality_reward(
            config.name, net_income, len(paid_rebuys), final_chips
        )
        reward_map[player] = reward["learning_reward"]
        reward_info_map[player] = (config, final_chips, total_cost, net_income, player_rebuys, paid_rebuys, reward)
    reports = engine.finish_episodes(reward_map) if training else {}
    for player, info in reward_info_map.items():
        config, final_chips, total_cost, net_income, player_rebuys, paid_rebuys, reward = info
        report = reports.get(player)
        financial_rows.append(
            {
                "player": config.name,
                "player_label": config.label,
                "plot_label": config.plot_label,
                "final_chips": final_chips,
                "total_buyin_cost": total_cost,
                "net_income": net_income,
                "buyin_count": sum(row["cost"] > 0 for row in player_rebuys),
                "rebuy_count": len(paid_rebuys),
                "forced_rebuy_count": sum(bool(row["forced"]) for row in paid_rebuys),
                "declined_rebuy_count": sum(row["chips_added"] == 0 for row in player_rebuys),
                **reward,
                "decisions": report.decisions if report else 0,
                "loss": report.loss if report else np.nan,
                "policy_loss": report.policy_loss if report else np.nan,
                "value_loss": report.value_loss if report else np.nan,
                "entropy": report.entropy if report else np.nan,
                "prior_anchor_loss": report.prior_anchor_loss if report else np.nan,
                "diversity_loss": report.diversity_loss if report else np.nan,
                "transition_loss": report.transition_loss if report else np.nan,
                "consequence_loss": report.consequence_loss if report else np.nan,
            }
        )
    return (
        pd.DataFrame(financial_rows),
        pd.DataFrame(action_rows),
        pd.DataFrame(stack_rows),
        pd.DataFrame(game_rows),
        pd.DataFrame(rebuy_rows),
    )


def plot_results(financials: pd.DataFrame, actions: pd.DataFrame, output: Path) -> None:
    evaluation = financials[financials["training"] == False]
    training = financials[financials["training"] == True]
    order = [config.plot_label for config in holdem.PLAYERS]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)

    means = evaluation.groupby("plot_label")["net_income"].mean().reindex(order)
    axes[0, 0].barh(order, means.values)
    axes[0, 0].axvline(0, color="black", linewidth=1)
    axes[0, 0].set_title("Evaluation mean net income")
    axes[0, 0].set_xlabel("Net income")

    rebuy_means = evaluation.groupby("plot_label")["rebuy_count"].mean().reindex(order)
    axes[0, 1].barh(order, rebuy_means.values)
    axes[0, 1].set_title("Evaluation mean rebuy count")
    axes[0, 1].set_xlabel("Rebuys")

    for label, data in training.groupby("plot_label"):
        axes[1, 0].plot(data["session"], data["net_income"], marker="o", label=label)
    axes[1, 0].axhline(0, color="black", linewidth=1)
    axes[1, 0].set_title("Training net income by session")
    axes[1, 0].set_xlabel("Training session")
    axes[1, 0].set_ylabel("Net income")
    axes[1, 0].legend(fontsize=7)

    if not actions.empty and not evaluation.empty:
        evaluation_actions = actions[actions["session"].isin(evaluation["session"].unique())]
        table = pd.crosstab(evaluation_actions["plot_label"], evaluation_actions["action"], normalize="index")
        table = table.reindex(order).fillna(0).reindex(columns=["fold", "call", "check", "raise", "allin"], fill_value=0)
        bottom = np.zeros(len(table))
        for action in table.columns:
            axes[1, 1].bar(table.index, table[action], bottom=bottom, label=action)
            bottom += table[action].to_numpy()
        axes[1, 1].tick_params(axis="x", labelrotation=45)
        axes[1, 1].legend(fontsize=8)
    axes[1, 1].set_title("Evaluation action mix by personality")
    axes[1, 1].set_ylabel("Proportion")
    fig.suptitle("Eight-personality shared-backbone deep RL")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if not 0 <= args.rollout_steps <= 4 or min(
        args.planning_cost, args.counterfactual_decisions, args.counterfactual_alternatives
    ) < 0:
        raise SystemExit("Use --rollout-steps 0..4 and non-negative planning cost and replay limits.")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if args.cognitive:
        engine = cognitive.CognitiveSharedPersonalityPolicy(
            PLAYER_NAMES,
            rollout_steps=args.rollout_steps,
            rollout_weight=args.rollout_weight,
            seed=args.seed,
            prior_anchor_start=args.prior_anchor_start,
            prior_anchor_end=args.prior_anchor_end,
            diversity_coefficient=args.diversity_weight,
            diversity_margin=args.diversity_margin,
        )
        if args.pretrained:
            engine.load(args.pretrained)
        engine.planning_cost = args.planning_cost
        engine.replay_decisions = args.counterfactual_decisions
        engine.replay_alternatives = args.counterfactual_alternatives
    else:
        engine = deep.SharedPersonalityPolicy(
            PLAYER_NAMES,
            seed=args.seed,
            prior_anchor_start=args.prior_anchor_start,
            prior_anchor_end=args.prior_anchor_end,
            diversity_coefficient=args.diversity_weight,
            diversity_margin=args.diversity_margin,
        )
    financial_rows, action_rows, stack_rows, game_rows, rebuy_rows = [], [], [], [], []

    for session in range(1, args.train_sessions + 1):
        financial, actions, stacks, games, rebuys = run_one_session(
            engine, args.games, args.seed + session - 1, True
        )
        financial["session"] = session
        financial["training"] = True
        financial["seed"] = args.seed + session - 1
        action_rows.append(actions.assign(session=session, training=True))
        stack_rows.append(stacks.assign(session=session, training=True))
        game_rows.append(games.assign(session=session, training=True))
        rebuy_rows.append(rebuys.assign(session=session, training=True))
        financial_rows.append(financial)
        print(f"finished training session {session}/{args.train_sessions}")

    engine.save(output / "shared_personality_policy.pt")
    for evaluation_session in range(1, args.eval_sessions + 1):
        session_number = args.train_sessions + evaluation_session
        financial, actions, stacks, games, rebuys = run_one_session(
            engine, args.games, args.seed + session_number - 1, False
        )
        financial["session"] = session_number
        financial["training"] = False
        financial["seed"] = args.seed + session_number - 1
        action_rows.append(actions.assign(session=session_number, training=False))
        stack_rows.append(stacks.assign(session=session_number, training=False))
        game_rows.append(games.assign(session=session_number, training=False))
        rebuy_rows.append(rebuys.assign(session=session_number, training=False))
        financial_rows.append(financial)
        print(f"finished evaluation session {evaluation_session}/{args.eval_sessions}")

    financials = pd.concat(financial_rows, ignore_index=True)
    actions = pd.concat(action_rows, ignore_index=True)
    stacks = pd.concat(stack_rows, ignore_index=True)
    games = pd.concat(game_rows, ignore_index=True)
    rebuys = pd.concat(rebuy_rows, ignore_index=True)
    financials.to_csv(output / "personality_session_financials.csv", index=False)
    actions.to_csv(output / "all_personality_actions.csv", index=False)
    stacks.to_csv(output / "all_personality_stack_traces.csv", index=False)
    games.to_csv(output / "all_personality_game_summaries.csv", index=False)
    rebuys.to_csv(output / "all_personality_rebuys.csv", index=False)
    plot_results(financials, actions, output / "all_personalities_deep_rl_summary.png")

    evaluation = financials[financials["training"] == False]
    print("\nEvaluation mean results:")
    print(
        evaluation.groupby("player_label")[["final_chips", "net_income", "rebuy_count"]]
        .mean()
        .sort_values("net_income", ascending=False)
        .to_string()
    )
    print(f"Saved to: {output.resolve()}")


if __name__ == "__main__":
    main()
