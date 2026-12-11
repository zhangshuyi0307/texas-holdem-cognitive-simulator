from __future__ import annotations

import copy
import itertools
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


SEED = 20260801
MAX_HANDS_PER_GAME = 5000
STARTING_STACK = 1000
BASE_SMALL_BLIND = 5
BASE_BIG_BLIND = 10
BLIND_LEVEL_HANDS = 25
BLIND_GROWTH = 1.35
RECENCY_DECAY = 0.985
MAX_MEMORY_DISTORTION_RATE = 0.08
ALLIN_REPUTATION_DECAY = 0.995
OVER_ALLIN_REPUTATION_BASELINE = 0.08

RANKS = list(range(2, 15))
SUITS = ["c", "d", "h", "s"]
RANK_LABELS = {
    11: "J",
    12: "Q",
    13: "K",
    14: "A",
}


def blinds_for_hand(hand_number: int) -> tuple[int, int]:
    level = max(0, (hand_number - 1) // BLIND_LEVEL_HANDS)
    big_blind = int(round(BASE_BIG_BLIND * (BLIND_GROWTH ** level) / 5) * 5)
    big_blind = max(BASE_BIG_BLIND, big_blind)
    small_blind = max(BASE_SMALL_BLIND, big_blind // 2)
    return small_blind, big_blind


@dataclass
class PlayerConfig:
    name: str
    label: str
    plot_label: str
    learning_note: str
    call_looseness: float
    raise_threshold: float
    allin_threshold: float
    bluff_rate: float
    allin_bias: float
    risk_aversion: float
    temperature: float
    experience_weight: float = 0.30
    future_weight: float = 0.45
    loss_aversion: float = 1.00
    gain_preference: float = 1.00
    social_sensitivity: float = 0.25


PLAYERS = [
    PlayerConfig(
        name="impulsive_aggressive",
        label="激进冲动型",
        plot_label="Impulsive aggressive",
        learning_note="下注多、容易被中等强牌和情绪性冲动推向大额下注。",
        call_looseness=0.18,
        raise_threshold=0.54,
        allin_threshold=0.78,
        bluff_rate=0.12,
        allin_bias=0.08,
        risk_aversion=0.10,
        temperature=0.12,
        experience_weight=0.22,
        future_weight=0.38,
        loss_aversion=0.75,
        gain_preference=1.20,
        social_sensitivity=0.18,
    ),
    PlayerConfig(
        name="conservative_rational",
        label="保守理性型",
        plot_label="Conservative rational",
        learning_note="更看重牌力和底池赔率，少诈唬，弱牌更常弃牌。",
        call_looseness=-0.08,
        raise_threshold=0.72,
        allin_threshold=0.93,
        bluff_rate=0.02,
        allin_bias=0.01,
        risk_aversion=0.42,
        temperature=0.04,
        experience_weight=0.38,
        future_weight=0.58,
        loss_aversion=1.45,
        gain_preference=0.90,
        social_sensitivity=0.22,
    ),
    PlayerConfig(
        name="allin_lover",
        label="All-in偏好型",
        plot_label="All-in lover",
        learning_note="比其他人更容易把中高牌力推进到 all-in。",
        call_looseness=0.10,
        raise_threshold=0.58,
        allin_threshold=0.62,
        bluff_rate=0.06,
        allin_bias=0.22,
        risk_aversion=0.04,
        temperature=0.10,
        experience_weight=0.20,
        future_weight=0.32,
        loss_aversion=0.65,
        gain_preference=1.35,
        social_sensitivity=0.12,
    ),
    PlayerConfig(
        name="bluffer",
        label="诈唬型",
        plot_label="Bluffer",
        learning_note="弱牌也会主动施压，但面对大额跟注不一定愿意摊牌。",
        call_looseness=0.03,
        raise_threshold=0.62,
        allin_threshold=0.86,
        bluff_rate=0.24,
        allin_bias=0.04,
        risk_aversion=0.22,
        temperature=0.14,
        experience_weight=0.28,
        future_weight=0.42,
        loss_aversion=0.95,
        gain_preference=1.15,
        social_sensitivity=0.35,
    ),
    PlayerConfig(
        name="calling_station",
        label="跟注型",
        plot_label="Calling station",
        learning_note="很不喜欢弃牌，容易一路跟到底，像沉没成本和好奇心驱动的玩家。",
        call_looseness=0.30,
        raise_threshold=0.88,
        allin_threshold=0.97,
        bluff_rate=0.01,
        allin_bias=0.005,
        risk_aversion=0.08,
        temperature=0.09,
        experience_weight=0.18,
        future_weight=0.30,
        loss_aversion=0.70,
        gain_preference=0.95,
        social_sensitivity=0.10,
    ),
    PlayerConfig(
        name="loose_aggressive",
        label="松凶型",
        plot_label="Loose aggressive",
        learning_note="入池范围很宽，而且频繁主动加注；它不是单纯冲动，而是用压力换取弃牌率。",
        call_looseness=0.22,
        raise_threshold=0.48,
        allin_threshold=0.82,
        bluff_rate=0.18,
        allin_bias=0.06,
        risk_aversion=0.14,
        temperature=0.11,
        experience_weight=0.30,
        future_weight=0.50,
        loss_aversion=0.85,
        gain_preference=1.30,
        social_sensitivity=0.42,
    ),
    PlayerConfig(
        name="loss_gain_sensitive",
        label="损失厌恶+获得偏好型",
        plot_label="Loss/gain sensitive",
        learning_note="以当前筹码为参照点：害怕继续亏损，但看到高收益机会时又会被收益吸引。",
        call_looseness=0.04,
        raise_threshold=0.62,
        allin_threshold=0.88,
        bluff_rate=0.04,
        allin_bias=0.03,
        risk_aversion=0.32,
        temperature=0.08,
        experience_weight=0.36,
        future_weight=0.56,
        loss_aversion=1.55,
        gain_preference=1.32,
        social_sensitivity=0.28,
    ),
    PlayerConfig(
        name="tight_aggressive",
        label="紧凶型",
        plot_label="Tight aggressive",
        learning_note="平时只玩较强起手牌，但一旦入池会更主动加注，属于选择性进攻。",
        call_looseness=-0.12,
        raise_threshold=0.68,
        allin_threshold=0.88,
        bluff_rate=0.06,
        allin_bias=0.03,
        risk_aversion=0.30,
        temperature=0.05,
        experience_weight=0.42,
        future_weight=0.62,
        loss_aversion=1.20,
        gain_preference=1.08,
        social_sensitivity=0.30,
    ),
]


def card_label(card: tuple[int, str]) -> str:
    rank, suit = card
    return f"{RANK_LABELS.get(rank, str(rank))}{suit}"


def new_deck(rng: np.random.Generator) -> list[tuple[int, str]]:
    deck = [(rank, suit) for rank in RANKS for suit in SUITS]
    rng.shuffle(deck)
    return deck


def straight_high(ranks: list[int]) -> int | None:
    unique = sorted(set(ranks), reverse=True)
    if 14 in unique:
        unique.append(1)
    for window in zip(unique, unique[1:], unique[2:], unique[3:], unique[4:]):
        if window[0] - window[4] == 4 and len(set(window)) == 5:
            return 5 if window[0] == 5 else window[0]
    return None


def evaluate_five(cards: list[tuple[int, str]]) -> tuple:
    ranks = [rank for rank, _ in cards]
    suits = [suit for _, suit in cards]
    counts = {rank: ranks.count(rank) for rank in set(ranks)}
    by_count = sorted(counts.items(), key=lambda x: (x[1], x[0]), reverse=True)
    flush = len(set(suits)) == 1
    straight = straight_high(ranks)

    if flush and straight:
        return (8, straight)

    if by_count[0][1] == 4:
        quad = by_count[0][0]
        kicker = max(rank for rank in ranks if rank != quad)
        return (7, quad, kicker)

    if by_count[0][1] == 3 and by_count[1][1] == 2:
        return (6, by_count[0][0], by_count[1][0])

    if flush:
        return (5, *sorted(ranks, reverse=True))

    if straight:
        return (4, straight)

    if by_count[0][1] == 3:
        trips = by_count[0][0]
        kickers = sorted([rank for rank in ranks if rank != trips], reverse=True)
        return (3, trips, *kickers)

    if by_count[0][1] == 2 and by_count[1][1] == 2:
        high_pair = max(by_count[0][0], by_count[1][0])
        low_pair = min(by_count[0][0], by_count[1][0])
        kicker = max(rank for rank in ranks if rank not in [high_pair, low_pair])
        return (2, high_pair, low_pair, kicker)

    if by_count[0][1] == 2:
        pair = by_count[0][0]
        kickers = sorted([rank for rank in ranks if rank != pair], reverse=True)
        return (1, pair, *kickers)

    return (0, *sorted(ranks, reverse=True))


def best_hand(cards: list[tuple[int, str]]) -> tuple:
    return max(evaluate_five(list(combo)) for combo in itertools.combinations(cards, 5))


def hand_name(score: tuple) -> str:
    names = {
        8: "straight_flush",
        7: "four_of_a_kind",
        6: "full_house",
        5: "flush",
        4: "straight",
        3: "three_of_a_kind",
        2: "two_pair",
        1: "one_pair",
        0: "high_card",
    }
    return names[score[0]]


def preflop_strength(hole: list[tuple[int, str]]) -> float:
    ranks = sorted([hole[0][0], hole[1][0]], reverse=True)
    suited = hole[0][1] == hole[1][1]
    pair = ranks[0] == ranks[1]
    connected = abs(ranks[0] - ranks[1]) <= 2

    if pair:
        base = 0.48 + ranks[0] / 28
    else:
        base = (ranks[0] + ranks[1]) / 32
        if suited:
            base += 0.08
        if connected:
            base += 0.05
        if ranks[0] == 14:
            base += 0.05

    return float(np.clip(base, 0.05, 0.98))


def postflop_strength(hole: list[tuple[int, str]], community: list[tuple[int, str]]) -> float:
    cards = hole + community
    score = best_hand(cards)
    category_base = {
        8: 0.99,
        7: 0.96,
        6: 0.91,
        5: 0.84,
        4: 0.78,
        3: 0.69,
        2: 0.58,
        1: 0.40,
        0: 0.20,
    }[score[0]]

    high_card_bonus = max(rank for rank, _ in cards) / 100
    draw_bonus = 0.0

    suit_counts = {suit: [rank for rank, s in cards if s == suit] for suit in SUITS}
    if any(len(ranks) == 4 for ranks in suit_counts.values()) and len(community) < 5:
        draw_bonus += 0.08

    rank_set = set(rank for rank, _ in cards)
    if 14 in rank_set:
        rank_set.add(1)
    for start in range(1, 11):
        window = set(range(start, start + 5))
        if len(window & rank_set) == 4 and len(community) < 5:
            draw_bonus += 0.06
            break

    return float(np.clip(category_base + high_card_bonus + draw_bonus, 0.02, 0.99))


def estimate_strength(hole, community) -> float:
    if not community:
        return preflop_strength(hole)
    return postflop_strength(hole, community)


ACTION_FAMILIES = ["fold", "continue", "attack", "allin"]


def action_family(action: str) -> str:
    if action == "fold":
        return "fold"
    if action in ["call", "check"]:
        return "continue"
    if action == "raise":
        return "attack"
    return "allin"


def strength_bucket(strength: float) -> str:
    if strength < 0.28:
        return "trash"
    if strength < 0.48:
        return "weak"
    if strength < 0.68:
        return "medium"
    if strength < 0.84:
        return "strong"
    return "premium"


def aggression_bucket(opponent_aggression: float) -> str:
    if opponent_aggression < 0.34:
        return "passive_table"
    if opponent_aggression > 0.58:
        return "aggressive_table"
    return "balanced_table"


def price_bucket(pot_odds: float, pressure: float) -> str:
    if pot_odds <= 0.01 and pressure <= 0.02:
        return "free"
    if pot_odds < 0.16 and pressure < 0.10:
        return "cheap"
    if pot_odds < 0.32 and pressure < 0.28:
        return "fair_price"
    return "expensive"


def stack_bucket(stack: int, big_blind: int) -> str:
    blind_units = stack / max(big_blind, 1)
    if blind_units < 10:
        return "desperate_stack"
    if blind_units < 28:
        return "short_stack"
    if blind_units > 90:
        return "deep_stack"
    return "normal_stack"


def foldability_bucket(opponent_foldability: float) -> str:
    if opponent_foldability < 0.36:
        return "sticky_opponents"
    if opponent_foldability > 0.58:
        return "foldable_opponents"
    return "mixed_opponents"


def cognitive_context(
    stage: str,
    strength: float,
    opponent_aggression: float,
    pot_odds: float = 0.0,
    pressure: float = 0.0,
    stack: int = STARTING_STACK,
    big_blind: int = BASE_BIG_BLIND,
    opponent_foldability: float = 0.5,
) -> str:
    return "|".join(
        [
            stage,
            strength_bucket(strength),
            price_bucket(pot_odds, pressure),
            stack_bucket(stack, big_blind),
            aggression_bucket(opponent_aggression),
            foldability_bucket(opponent_foldability),
        ]
    )


def preferred_action_families(config: PlayerConfig) -> list[str]:
    if config.name == "calling_station":
        return ["continue"]
    if config.name in ["loose_aggressive", "bluffer", "impulsive_aggressive"]:
        return ["attack"]
    if config.name == "allin_lover":
        return ["allin", "attack"]
    if config.name == "tight_aggressive":
        return ["fold", "attack"]
    if config.name == "loss_gain_sensitive":
        return ["continue", "attack"]
    if config.name == "conservative_rational":
        return ["fold", "continue"]
    return ["continue"]


def learning_profile(config: PlayerConfig) -> dict[str, float]:
    profiles = {
        "conservative_rational": {
            "learning_rate": 0.16,
            "exploration": 0.04,
            "q_influence": 0.55,
            "loss_weight": 1.20,
            "gain_weight": 0.90,
        },
        "tight_aggressive": {
            "learning_rate": 0.14,
            "exploration": 0.06,
            "q_influence": 0.50,
            "loss_weight": 1.05,
            "gain_weight": 1.00,
        },
        "loss_gain_sensitive": {
            "learning_rate": 0.15,
            "exploration": 0.07,
            "q_influence": 0.50,
            "loss_weight": 1.45,
            "gain_weight": 1.18,
        },
        "calling_station": {
            "learning_rate": 0.10,
            "exploration": 0.08,
            "q_influence": 0.42,
            "loss_weight": 0.90,
            "gain_weight": 1.00,
        },
        "bluffer": {
            "learning_rate": 0.12,
            "exploration": 0.12,
            "q_influence": 0.46,
            "loss_weight": 0.95,
            "gain_weight": 1.15,
        },
        "loose_aggressive": {
            "learning_rate": 0.11,
            "exploration": 0.14,
            "q_influence": 0.44,
            "loss_weight": 0.90,
            "gain_weight": 1.10,
        },
        "impulsive_aggressive": {
            "learning_rate": 0.08,
            "exploration": 0.18,
            "q_influence": 0.36,
            "loss_weight": 0.80,
            "gain_weight": 1.22,
        },
        "allin_lover": {
            "learning_rate": 0.09,
            "exploration": 0.16,
            "q_influence": 0.40,
            "loss_weight": 0.85,
            "gain_weight": 1.25,
        },
    }
    return profiles.get(
        config.name,
        {
            "learning_rate": 0.10,
            "exploration": 0.10,
            "q_influence": 0.40,
            "loss_weight": 1.00,
            "gain_weight": 1.00,
        },
    )


def initial_q_bias(config: PlayerConfig, family: str) -> float:
    if family in preferred_action_families(config):
        return 0.18
    if config.name == "calling_station" and family == "fold":
        return -0.14
    if config.name == "conservative_rational" and family == "allin":
        return -0.20
    if config.name == "allin_lover" and family == "allin":
        return 0.28
    if config.name == "bluffer" and family == "attack":
        return 0.24
    if config.name == "tight_aggressive" and family == "continue":
        return -0.08
    return 0.0


def q_key(context: str, family: str) -> tuple[str, str]:
    return (context, family)


def q_value(player_memory, player: int, config: PlayerConfig, context: str, family: str) -> float:
    key = q_key(context, family)
    return float(player_memory[player]["q_values"].get(key, initial_q_bias(config, family)))


def initialize_player_memory(n_players: int):
    return [
        {
            "aggressive": np.ones(n_players, dtype=float),
            "passive": np.ones(n_players, dtype=float),
            "bluffish": np.ones(n_players, dtype=float),
            "honest": np.ones(n_players, dtype=float),
            "allin_reputation": np.ones(n_players, dtype=float),
            "non_allin_reputation": np.ones(n_players, dtype=float),
            "allin_success_reputation": np.ones(n_players, dtype=float),
            "allin_failure_reputation": np.ones(n_players, dtype=float),
            "foldable": np.ones(n_players, dtype=float),
            "sticky": np.ones(n_players, dtype=float),
            "action_success": {},
            "action_failure": {},
            "regret_bias": 0.0,
            "tilt_level": 0.0,
            "cooldown_level": 0.0,
            "revenge_target": -1,
            "q_values": {},
            "q_updates": {},
            "learning_enabled": False,
        }
        for _ in range(n_players)
    ]


def action_success_belief(player_memory, player: int, context: str, family: str) -> float:
    memory = player_memory[player]
    key = (context, family)
    successes = memory["action_success"].get(key, 1.0)
    failures = memory["action_failure"].get(key, 1.0)
    return float(successes / (successes + failures))


def distorted_action_belief(
    player_memory,
    player: int,
    config: PlayerConfig,
    context: str,
    family: str,
    hand_number: int,
) -> tuple[float, float]:
    belief = action_success_belief(player_memory, player, context, family)
    memory_strength = action_memory_strength(player_memory, player, context, family)
    if hand_number < 100:
        return belief, 0.0

    preferred = family in preferred_action_families(config)
    distortion_rate = min(
        MAX_MEMORY_DISTORTION_RATE,
        0.02 + 0.06 * memory_strength,
    )
    target = 0.68 if preferred else 0.44
    distorted = (1.0 - distortion_rate) * belief + distortion_rate * target
    return float(distorted), float(distortion_rate)


def action_memory_strength(player_memory, player: int, context: str, family: str) -> float:
    memory = player_memory[player]
    key = (context, family)
    successes = memory["action_success"].get(key, 1.0)
    failures = memory["action_failure"].get(key, 1.0)
    learned_trials = max(0.0, successes + failures - 2.0)
    return float(np.clip(learned_trials / 12.0, 0.0, 1.0))


def softmax_choice(rng: np.random.Generator, values: dict[str, float], temperature: float) -> str:
    labels = list(values.keys())
    raw = np.array([values[label] for label in labels], dtype=float)
    raw = raw - np.max(raw)
    probs = np.exp(raw / max(temperature, 0.03))
    probs = probs / probs.sum()
    return str(rng.choice(labels, p=probs))


def decay_action_memory(player_memory) -> None:
    for memory in player_memory:
        for store_name in ["action_success", "action_failure"]:
            store = memory[store_name]
            for key, value in list(store.items()):
                store[key] = 1.0 + (value - 1.0) * RECENCY_DECAY
        for array_name in [
            "allin_reputation",
            "non_allin_reputation",
            "allin_success_reputation",
            "allin_failure_reputation",
            "foldable",
            "sticky",
        ]:
            memory[array_name][:] = 1.0 + (memory[array_name] - 1.0) * ALLIN_REPUTATION_DECAY
        memory["regret_bias"] *= 0.86
        memory["tilt_level"] *= 0.72
        memory["cooldown_level"] *= 0.82


def observe_action(player_memory, actor: int, action: str, is_bluff: bool, strength: float) -> None:
    aggressive_action = action in ["raise", "allin"]
    passive_action = action in ["fold", "call", "check"]
    if not aggressive_action and not passive_action:
        return

    for observer, memory in enumerate(player_memory):
        if observer == actor:
            continue
        if aggressive_action:
            memory["aggressive"][actor] += 1
        else:
            memory["passive"][actor] += 1
        if action == "allin":
            memory["allin_reputation"][actor] += 1.2
        elif action in ["fold", "call", "check", "raise"]:
            memory["non_allin_reputation"][actor] += 0.35
        if action == "fold":
            memory["foldable"][actor] += 0.8
        elif action in ["call", "raise", "allin"]:
            memory["sticky"][actor] += 0.55
        if memory.get("subjective_regret_only"):
            # Bluff intent and private strength are not public betting cues.
            continue
        if is_bluff:
            memory["bluffish"][actor] += 0.7
        elif aggressive_action and strength >= 0.66:
            memory["honest"][actor] += 0.4
        elif passive_action:
            memory["honest"][actor] += 0.15


def update_action_outcomes(
    player_memory,
    action_records,
    start_stacks,
    end_stacks,
    folded,
    hole_cards,
    community,
) -> None:
    decay_action_memory(player_memory)
    net_gains = [end_stacks[i] - start_stacks[i] for i in range(len(PLAYERS))]
    biggest_winner = int(np.argmax(net_gains)) if net_gains else -1
    for record in action_records:
        player = next(
            i for i, config in enumerate(PLAYERS)
            if config.name == record["player"]
        )
        context = record.get("cognitive_context")
        if not context:
            continue
        family = action_family(record["action"])
        key = (context, family)
        net_gain = end_stacks[player] - start_stacks[player]
        weight = 1.0 + min(abs(net_gain) / max(STARTING_STACK, 1) * 2.0, 2.50)
        if end_stacks[player] <= 0:
            weight += 1.0
        if net_gain > 0:
            player_memory[player]["action_success"][key] = (
                player_memory[player]["action_success"].get(key, 1.0) + weight
            )
        else:
            player_memory[player]["action_failure"][key] = (
                player_memory[player]["action_failure"].get(key, 1.0) + weight
            )
        if player_memory[player].get("learning_enabled", False):
            config = PLAYERS[player]
            profile = learning_profile(config)
            raw_reward = net_gain / max(abs(start_stacks[player]), STARTING_STACK, 1)
            if raw_reward >= 0:
                raw_reward *= profile["gain_weight"]
            else:
                raw_reward *= profile["loss_weight"]
            reward = float(np.tanh(np.clip(raw_reward, -3.0, 3.0)))
            old_q = q_value(player_memory, player, config, context, family)
            new_q = old_q + profile["learning_rate"] * (reward - old_q)
            q_store = player_memory[player]["q_values"]
            q_store[key] = float(np.clip(new_q, -1.5, 1.5))
            update_store = player_memory[player]["q_updates"]
            update_store[key] = update_store.get(key, 0) + 1
        if family == "allin":
            for observer, memory in enumerate(player_memory):
                if observer == player:
                    continue
                if net_gain > 0:
                    memory["allin_success_reputation"][player] += 0.45 * weight
                else:
                    memory["allin_failure_reputation"][player] += 0.45 * weight

    for player, config in enumerate(PLAYERS):
        net_gain = net_gains[player]
        loss_ratio = max(0.0, -net_gain / max(STARTING_STACK, 1))
        gain_ratio = max(0.0, net_gain / max(STARTING_STACK, 1))
        tilt_multiplier = {
            "impulsive_aggressive": 0.58,
            "allin_lover": 0.46,
            "loss_gain_sensitive": 0.38,
            "loose_aggressive": 0.32,
            "bluffer": 0.28,
            "calling_station": 0.20,
            "tight_aggressive": 0.12,
            "conservative_rational": 0.08,
        }.get(config.name, 0.20)
        cooldown_multiplier = {
            "conservative_rational": 0.42,
            "tight_aggressive": 0.36,
            "loss_gain_sensitive": 0.28,
            "allin_lover": 0.22,
            "impulsive_aggressive": 0.16,
        }.get(config.name, 0.20)
        player_memory[player]["tilt_level"] = float(np.clip(
            player_memory[player]["tilt_level"] + loss_ratio * tilt_multiplier - gain_ratio * 0.16,
            0.0,
            1.0,
        ))
        if loss_ratio > 0.18 and biggest_winner >= 0 and biggest_winner != player:
            player_memory[player]["revenge_target"] = biggest_winner
        if net_gain < 0 and any(record["player"] == config.name and record["action"] == "allin" for record in action_records):
            player_memory[player]["cooldown_level"] = float(np.clip(
                player_memory[player]["cooldown_level"] + cooldown_multiplier * (0.5 + loss_ratio),
                0.0,
                1.0,
            ))

    if len(community) >= 5:
        for player, did_fold in enumerate(folded):
            if not did_fold or not hole_cards[player] or player_memory[player].get("subjective_regret_only"):
                continue
            # A player may notice their own draw on a public board, but does
            # not get opponents' mucked cards or guaranteed alternative wins.
            hypothetical_strength = estimate_strength(hole_cards[player], community)
            if hypothetical_strength > 0.84:
                player_memory[player]["regret_bias"] = min(
                    1.0,
                    player_memory[player]["regret_bias"] + 0.32,
                )


def opponent_aggression_belief(player_memory, observer: int, folded: list[bool]) -> float:
    memory = player_memory[observer]
    beliefs = []
    for opponent in range(len(PLAYERS)):
        if opponent == observer or folded[opponent]:
            continue
        aggressive = memory["aggressive"][opponent]
        passive = memory["passive"][opponent]
        beliefs.append(aggressive / (aggressive + passive))
    if not beliefs:
        return 0.5
    return float(np.mean(beliefs))


def opponent_bluff_belief(player_memory, observer: int, folded: list[bool]) -> float:
    memory = player_memory[observer]
    beliefs = []
    for opponent in range(len(PLAYERS)):
        if opponent == observer or folded[opponent]:
            continue
        bluffish = memory["bluffish"][opponent]
        honest = memory["honest"][opponent]
        beliefs.append(bluffish / (bluffish + honest))
    if not beliefs:
        return 0.5
    return float(np.mean(beliefs))


def opponent_foldability_info(player_memory, observer: int, folded: list[bool]) -> dict:
    memory = player_memory[observer]
    beliefs = []
    best_target = -1
    best_score = -1.0
    for opponent in range(len(PLAYERS)):
        if opponent == observer or folded[opponent]:
            continue
        foldable = memory["foldable"][opponent]
        sticky = memory["sticky"][opponent]
        belief = float(foldable / (foldable + sticky))
        beliefs.append(belief)
        if belief > best_score:
            best_score = belief
            best_target = opponent
    if not beliefs:
        return {
            "opponent_foldability_belief": 0.5,
            "targeted_player": "",
            "targeted_player_label": "",
            "bluff_victim_preference": 0.0,
        }
    preference = float(np.clip((best_score - 0.48) / 0.34, 0.0, 1.0))
    return {
        "opponent_foldability_belief": float(np.mean(beliefs)),
        "targeted_player": PLAYERS[best_target].name if best_target >= 0 else "",
        "targeted_player_label": PLAYERS[best_target].label if best_target >= 0 else "",
        "bluff_victim_preference": preference,
    }


def opponent_allin_reputation_belief(player_memory, observer: int, folded: list[bool]) -> float:
    memory = player_memory[observer]
    beliefs = []
    for opponent in range(len(PLAYERS)):
        if opponent == observer or folded[opponent]:
            continue
        allin = memory["allin_reputation"][opponent]
        non_allin = memory["non_allin_reputation"][opponent]
        beliefs.append(allin / (allin + non_allin))
    if not beliefs:
        return OVER_ALLIN_REPUTATION_BASELINE
    return float(np.mean(beliefs))


def revenge_target_info(player_memory, observer: int, folded: list[bool]) -> dict:
    target = int(player_memory[observer].get("revenge_target", -1))
    tilt_level = float(player_memory[observer]["tilt_level"])
    if target < 0 or target == observer or target >= len(PLAYERS) or folded[target]:
        return {
            "revenge_target": "",
            "revenge_target_label": "",
            "revenge_pressure": 0.0,
        }
    return {
        "revenge_target": PLAYERS[target].name,
        "revenge_target_label": PLAYERS[target].label,
        "revenge_pressure": float(np.clip(tilt_level, 0.0, 1.0)),
    }


def player_allin_reputation_beliefs(player_memory, observer: int, target: int) -> tuple[float, float]:
    memory = player_memory[observer]
    allin = memory["allin_reputation"][target]
    non_allin = memory["non_allin_reputation"][target]
    allin_rate_belief = float(allin / (allin + non_allin))
    successes = memory["allin_success_reputation"][target]
    failures = memory["allin_failure_reputation"][target]
    allin_success_belief = float(successes / (successes + failures))
    return allin_rate_belief, allin_success_belief


def allin_lover_threat_info(player_memory, observer: int, folded: list[bool], stacks: list[int]) -> dict:
    target = next((i for i, config in enumerate(PLAYERS) if config.name == "allin_lover"), None)
    if target is None:
        return {
            "allin_lover_target": "",
            "allin_lover_target_label": "",
            "allin_lover_threat": 0.0,
            "allin_lover_success_belief": 0.5,
            "targets_allin_lover": False,
            "allin_lover_targeting_style": "none",
        }

    rate_belief, success_belief = player_allin_reputation_beliefs(player_memory, observer, target)
    total_stack = max(sum(stacks), 1)
    stack_share = stacks[target] / total_stack
    stack_pressure = float(np.clip((stack_share - 0.125) / 0.25, 0.0, 1.0))
    skilled_allin_signal = float(np.clip((success_belief - 0.48) / 0.22, 0.0, 1.0))
    visible_allin_signal = float(np.clip((rate_belief - 0.06) / 0.20, 0.0, 1.0))
    threat = float(np.clip(
        0.45 * skilled_allin_signal
        + 0.35 * stack_pressure
        + 0.20 * visible_allin_signal,
        0.0,
        1.0,
    ))
    targeter = PLAYERS[observer].name
    targets_allin_lover = (
        observer != target
        and not folded[target]
        and stacks[target] > 0
        and targeter in ["conservative_rational", "impulsive_aggressive"]
        and threat >= 0.52
    )
    if not targets_allin_lover:
        style = "none"
    elif targeter == "conservative_rational":
        style = "rational_allin_hunter"
    else:
        style = "impulsive_allin_hunter"
    return {
        "allin_lover_target": PLAYERS[target].name,
        "allin_lover_target_label": PLAYERS[target].label,
        "allin_lover_threat": threat,
        "allin_lover_success_belief": success_belief,
        "targets_allin_lover": bool(targets_allin_lover),
        "allin_lover_targeting_style": style,
    }


def table_impression(opponent_aggression: float, opponent_bluff: float) -> str:
    if opponent_bluff > 0.56:
        return "bluffy_table"
    if opponent_aggression > 0.58:
        return "aggressive_table"
    if opponent_aggression < 0.34:
        return "passive_table"
    return "balanced_table"


def chip_leader_target_info(stacks: list[int], player: int) -> dict:
    leader = int(np.argmax(stacks))
    leader_stack = int(stacks[leader])
    own_stack = int(stacks[player])
    total_stack = max(sum(stacks), 1)
    leader_gap_ratio = max(0.0, (leader_stack - own_stack) / total_stack)
    targets_leader = leader != player and leader_stack > own_stack
    if not targets_leader:
        style = "none"
    elif PLAYERS[player].name == "conservative_rational":
        style = "rational_targeting"
    elif PLAYERS[player].name == "tight_aggressive":
        style = "rational_targeting"
    else:
        style = "impulsive_targeting" if PLAYERS[player].name == "impulsive_aggressive" else "mild_targeting"
    return {
        "chip_leader_index": leader,
        "chip_leader": PLAYERS[leader].name,
        "chip_leader_label": PLAYERS[leader].label,
        "chip_leader_stack": leader_stack,
        "leader_gap_ratio": float(leader_gap_ratio),
        "targets_chip_leader": bool(targets_leader),
        "leader_targeting_style": style,
    }


def stop_loss_profile(config: PlayerConfig) -> dict[str, float]:
    profiles = {
        "conservative_rational": {
            "sensitivity": 0.98,
            "override_threshold": 0.44,
            "comeback_drive": 0.04,
            "cheap_call_tolerance": 0.10,
        },
        "tight_aggressive": {
            "sensitivity": 0.78,
            "override_threshold": 0.50,
            "comeback_drive": 0.10,
            "cheap_call_tolerance": 0.16,
        },
        "loss_gain_sensitive": {
            "sensitivity": 0.86,
            "override_threshold": 0.48,
            "comeback_drive": 0.22,
            "cheap_call_tolerance": 0.12,
        },
        "calling_station": {
            "sensitivity": 0.30,
            "override_threshold": 0.80,
            "comeback_drive": 0.08,
            "cheap_call_tolerance": 0.42,
        },
        "bluffer": {
            "sensitivity": 0.44,
            "override_threshold": 0.66,
            "comeback_drive": 0.18,
            "cheap_call_tolerance": 0.20,
        },
        "loose_aggressive": {
            "sensitivity": 0.34,
            "override_threshold": 0.72,
            "comeback_drive": 0.26,
            "cheap_call_tolerance": 0.24,
        },
        "impulsive_aggressive": {
            "sensitivity": 0.18,
            "override_threshold": 0.86,
            "comeback_drive": 0.42,
            "cheap_call_tolerance": 0.18,
        },
        "allin_lover": {
            "sensitivity": 0.20,
            "override_threshold": 0.84,
            "comeback_drive": 0.48,
            "cheap_call_tolerance": 0.14,
        },
    }
    return profiles.get(
        config.name,
        {
            "sensitivity": 0.45,
            "override_threshold": 0.65,
            "comeback_drive": 0.15,
            "cheap_call_tolerance": 0.18,
        },
    )


def decide_action(
    rng: np.random.Generator,
    player_memory,
    player_index: int,
    config: PlayerConfig,
    strength: float,
    stage: str,
    to_call: int,
    pot: int,
    stack: int,
    big_blind: int,
    hand_number: int,
    opponent_aggression: float = 0.5,
    opponent_bluff: float = 0.5,
    opponent_foldability: float = 0.5,
    bluff_victim_preference: float = 0.0,
    targeted_player: str = "",
    targeted_player_label: str = "",
    revenge_pressure: float = 0.0,
    revenge_target: str = "",
    revenge_target_label: str = "",
    opponent_allin_reputation: float = OVER_ALLIN_REPUTATION_BASELINE,
    allin_lover_threat: float = 0.0,
    allin_lover_success_belief: float = 0.5,
    targets_allin_lover: bool = False,
    allin_lover_targeting_style: str = "none",
    leader_gap_ratio: float = 0.0,
    targets_chip_leader: bool = False,
    leader_targeting_style: str = "none",
    forced_family: str | None = None,
    decision_id: int | None = None,
    raise_allowed: bool = True,
) -> tuple[str, int, bool, dict]:
    if stack <= 0:
        return "allin", 0, False, {}

    fatigue_level = float(np.clip((hand_number - 45) / 180, 0.0, 1.0))
    pot_odds = to_call / max(pot + to_call, 1)
    strength_noise = config.temperature * (1.0 + 0.55 * fatigue_level) + 0.025 * fatigue_level
    if player_memory[player_index].get("subjective_regret_only"):
        strength_noise = 0.06 * (1.0 + 0.10 * fatigue_level)
    noisy_strength = float(np.clip(strength + rng.normal(0, strength_noise), 0, 1))
    pressure = max(0.0, to_call / max(stack + to_call, 1))
    call_looseness = config.call_looseness
    raise_threshold = config.raise_threshold
    allin_threshold = config.allin_threshold
    bluff_rate = config.bluff_rate
    risk_aversion = config.risk_aversion
    stop_profile = stop_loss_profile(config)
    stop_loss_sensitivity = stop_profile["sensitivity"]
    stop_loss_override_threshold = stop_profile["override_threshold"]
    comeback_drive = stop_profile["comeback_drive"]
    cheap_call_tolerance = stop_profile["cheap_call_tolerance"]

    context = cognitive_context(
        stage,
        noisy_strength,
        opponent_aggression,
        pot_odds,
        pressure,
        stack,
        big_blind,
        opponent_foldability,
    )
    memory_strengths = {
        family: action_memory_strength(player_memory, player_index, context, family)
        for family in ACTION_FAMILIES
    }
    distorted = {
        family: distorted_action_belief(
            player_memory,
            player_index,
            config,
            context,
            family,
            hand_number,
        )
        for family in ACTION_FAMILIES
    }
    beliefs = {family: distorted[family][0] for family in ACTION_FAMILIES}
    memory_distortion_rate = max(distorted[family][1] for family in ACTION_FAMILIES)
    memory_gain = {
        family: config.experience_weight * (beliefs[family] - 0.5) * (0.50 + memory_strengths[family])
        for family in ACTION_FAMILIES
    }
    desperation_pressure = float(np.clip((big_blind * 10 - stack) / max(big_blind * 10, 1), 0.0, 1.0))
    high_confidence_win = noisy_strength >= 0.90
    regret_bias = float(player_memory[player_index]["regret_bias"])
    impression = table_impression(opponent_aggression, opponent_bluff)
    over_allin_pressure = float(np.clip(
        (opponent_allin_reputation - OVER_ALLIN_REPUTATION_BASELINE) / 0.24,
        0.0,
        1.0,
    ))
    weak_hand_pressure = float(np.clip((0.58 - noisy_strength) / 0.38, 0.0, 1.0))
    bad_price_pressure = float(np.clip((pot_odds - 0.22) / 0.36, 0.0, 1.0))
    table_pressure = float(np.clip(
        0.55 * pressure + 0.25 * opponent_aggression + 0.20 * over_allin_pressure,
        0.0,
        1.0,
    ))
    comeback_pressure = float(np.clip((STARTING_STACK - stack) / max(STARTING_STACK, 1), 0.0, 1.0))
    cheap_call_relief = cheap_call_tolerance if to_call > 0 and pot_odds < 0.18 else 0.0
    stop_loss_pressure = float(np.clip(
        stop_loss_sensitivity * (0.48 * weak_hand_pressure + 0.34 * bad_price_pressure + 0.18 * table_pressure)
        - comeback_drive * comeback_pressure
        - cheap_call_relief,
        0.0,
        1.0,
    ))
    pot_odds_discipline = float(np.clip(stop_loss_sensitivity * bad_price_pressure, 0.0, 1.0))
    tilt_level = float(player_memory[player_index]["tilt_level"])
    cooldown_level = float(player_memory[player_index]["cooldown_level"])
    style_adaptation_rate = {
        "conservative_rational": 0.74,
        "tight_aggressive": 0.68,
        "bluffer": 0.60,
        "loose_aggressive": 0.54,
        "loss_gain_sensitive": 0.50,
        "allin_lover": 0.44,
        "calling_station": 0.28,
        "impulsive_aggressive": 0.24,
    }.get(config.name, 0.40)
    late_session_pressure = float(np.clip((hand_number - 60) / 120, 0.0, 1.0))
    fear_of_loss = float(np.clip((stack - STARTING_STACK) / max(STARTING_STACK, 1), 0.0, 1.0))
    profit_protection = float(np.clip(
        late_session_pressure * fear_of_loss * {
            "conservative_rational": 0.75,
            "tight_aggressive": 0.46,
            "loss_gain_sensitive": 0.82,
            "calling_station": 0.20,
            "bluffer": 0.18,
            "loose_aggressive": 0.16,
            "impulsive_aggressive": 0.08,
            "allin_lover": 0.06,
        }.get(config.name, 0.25),
        0.0,
        1.0,
    ))
    comeback_urge = float(np.clip(
        comeback_drive * comeback_pressure * (0.35 + 0.65 * late_session_pressure),
        0.0,
        1.0,
    ))
    revenge_drive = float(np.clip(
        revenge_pressure * {
            "impulsive_aggressive": 0.82,
            "allin_lover": 0.48,
            "loose_aggressive": 0.42,
            "loss_gain_sensitive": 0.32,
            "bluffer": 0.24,
            "tight_aggressive": 0.16,
            "conservative_rational": 0.08,
            "calling_station": 0.06,
        }.get(config.name, 0.20),
        0.0,
        1.0,
    ))

    if opponent_aggression > 0.58:
        if noisy_strength >= 0.66:
            call_looseness += config.social_sensitivity * 0.25
            raise_threshold -= config.social_sensitivity * 0.10
        elif noisy_strength < 0.48:
            call_looseness -= config.social_sensitivity * 0.25
            risk_aversion += config.social_sensitivity * 0.20
        bluff_rate *= 1.0 - min(config.social_sensitivity * 0.60, 0.50)
    elif opponent_aggression < 0.34:
        call_looseness += config.social_sensitivity * 0.08
        raise_threshold -= config.social_sensitivity * 0.16
        bluff_rate += config.social_sensitivity * 0.08

    if impression == "bluffy_table":
        fold_value_adjustment = -0.16 * config.social_sensitivity
        call_looseness += 0.18 * config.social_sensitivity
        raise_threshold -= 0.06 * config.social_sensitivity
    else:
        fold_value_adjustment = 0.0

    foldability_pressure = float(np.clip((opponent_foldability - 0.45) / 0.35, 0.0, 1.0))
    if config.name == "bluffer":
        bluff_rate += 0.16 * bluff_victim_preference * style_adaptation_rate
        raise_threshold -= 0.10 * bluff_victim_preference * style_adaptation_rate
    elif config.name == "loose_aggressive":
        raise_threshold -= 0.08 * foldability_pressure * style_adaptation_rate
    elif config.name == "tight_aggressive" and foldability_pressure > 0.45:
        bluff_rate += 0.035 * style_adaptation_rate
    elif config.name == "calling_station" and opponent_foldability < 0.38:
        call_looseness += 0.08

    bluff_now = rng.random() < bluff_rate and noisy_strength < 0.48

    continue_score = noisy_strength + call_looseness - risk_aversion * pot_odds
    call_gain = noisy_strength * (pot + to_call) / max(stack + pot + to_call, 1)
    call_loss = (1.0 - noisy_strength) * pot_odds
    attack_fold_equity = max(0.08, 0.45 - opponent_aggression * 0.45)
    attack_showdown = noisy_strength * 0.75
    allin_upside = noisy_strength * (pot + stack) / max(stack + pot, 1)
    allin_downside = (1.0 - noisy_strength) * (stack / max(STARTING_STACK, 1))

    fold_value = (
        memory_gain["fold"]
        - 0.12 * max(0.0, noisy_strength - 0.55)
        + 0.20 * pressure
        + fold_value_adjustment
    )
    continue_value = (
        continue_score
        + config.future_weight * (config.gain_preference * call_gain - config.loss_aversion * call_loss)
        + memory_gain["continue"]
    )
    attack_value = (
        noisy_strength
        + (0.72 - raise_threshold)
        + config.future_weight * (attack_fold_equity + attack_showdown)
        + memory_gain["attack"]
        - config.loss_aversion * 0.18 * pressure
    )
    stack_exposure = stack / max(STARTING_STACK, 1)
    allin_value = (
        0.55 * noisy_strength
        + config.allin_bias * 0.90
        + 0.40 * (0.80 - allin_threshold)
        + 0.60 * config.future_weight * (config.gain_preference * allin_upside - config.loss_aversion * allin_downside)
        + memory_gain["allin"]
        - config.loss_aversion * (0.65 + 0.45 * stack_exposure)
    )

    if stop_loss_pressure > 0:
        if to_call > 0:
            fold_value += 0.44 * stop_loss_pressure
            continue_value -= 0.34 * stop_loss_pressure
        else:
            continue_value += 0.10 * stop_loss_pressure
        attack_value -= 0.42 * stop_loss_pressure
        allin_value -= 0.56 * stop_loss_pressure
        bluff_rate *= 1.0 - min(0.65, stop_loss_pressure)

    if profit_protection > 0:
        fold_value += 0.30 * profit_protection
        continue_value += 0.08 * profit_protection
        attack_value -= 0.18 * profit_protection
        allin_value -= 0.32 * profit_protection

    if comeback_urge > 0:
        fold_value -= 0.16 * comeback_urge
        continue_value += 0.06 * comeback_urge
        attack_value += 0.18 * comeback_urge
        allin_value += 0.22 * comeback_urge

    if stage == "preflop" and noisy_strength < 0.72:
        allin_value -= 0.45
    if stack > big_blind * 25 and noisy_strength < 0.80:
        allin_value -= 0.35

    if desperation_pressure > 0:
        fold_value -= 0.35 * desperation_pressure
        continue_value += 0.10 * desperation_pressure
        attack_value += 0.42 * desperation_pressure
        allin_value += 0.75 * desperation_pressure

    if regret_bias > 0:
        fold_value -= 0.30 * regret_bias
        continue_value += 0.16 * regret_bias
        attack_value += 0.10 * regret_bias

    if tilt_level > 0:
        fold_value -= 0.12 * tilt_level
        attack_value += 0.18 * tilt_level
        allin_value += 0.20 * tilt_level
    if cooldown_level > 0:
        attack_value -= 0.08 * cooldown_level
        allin_value -= 0.22 * cooldown_level
    if revenge_drive > 0:
        fold_value -= 0.10 * revenge_drive
        attack_value += 0.20 * revenge_drive
        allin_value += 0.12 * revenge_drive

    if impression == "bluffy_table":
        continue_value += 0.12 * config.social_sensitivity
        attack_value += 0.08 * config.social_sensitivity
    elif impression == "passive_table":
        attack_value += 0.10 * config.social_sensitivity
    elif impression == "aggressive_table":
        allin_value += 0.06 * config.social_sensitivity if noisy_strength > 0.72 else -0.08 * config.social_sensitivity

    trap_opportunity = (
        config.name in ["conservative_rational", "tight_aggressive"]
        and noisy_strength >= 0.76
        and (opponent_aggression > 0.54 or opponent_allin_reputation > 0.13 or over_allin_pressure > 0.30)
        and to_call <= max(big_blind * 3, 1)
    )
    if trap_opportunity:
        continue_value += 0.24 * style_adaptation_rate
        attack_value -= 0.10 * style_adaptation_rate
        allin_value -= 0.16 * style_adaptation_rate

    allin_counter_skill = {
        "conservative_rational": 0.80,
        "tight_aggressive": 0.72,
        "loss_gain_sensitive": 0.46,
        "calling_station": 0.24,
        "bluffer": 0.20,
        "loose_aggressive": 0.24,
        "impulsive_aggressive": 0.14,
        "allin_lover": 0.10,
    }.get(config.name, 0.20)
    if over_allin_pressure > 0:
        if noisy_strength >= 0.70:
            fold_value -= 0.24 * allin_counter_skill * over_allin_pressure
            continue_value += 0.20 * allin_counter_skill * over_allin_pressure
            attack_value += 0.26 * allin_counter_skill * over_allin_pressure
            if noisy_strength >= 0.84:
                allin_value += 0.10 * allin_counter_skill * over_allin_pressure
        elif noisy_strength < 0.52:
            fold_value += 0.14 * allin_counter_skill * over_allin_pressure
            attack_value -= 0.10 * allin_counter_skill * over_allin_pressure

    if targets_allin_lover:
        hunter_pressure = float(np.clip(allin_lover_threat, 0.0, 1.0))
        if allin_lover_targeting_style == "rational_allin_hunter":
            if noisy_strength >= 0.72:
                fold_value -= 0.32 * hunter_pressure
                continue_value += 0.18 * hunter_pressure
                attack_value += 0.34 * hunter_pressure
                allin_value += 0.10 * hunter_pressure if noisy_strength >= 0.86 else 0.0
            else:
                fold_value += 0.22 * hunter_pressure
                continue_value -= 0.08 * hunter_pressure
                attack_value -= 0.12 * hunter_pressure
        elif allin_lover_targeting_style == "impulsive_allin_hunter":
            fold_value -= 0.16 * hunter_pressure
            continue_value += 0.08 * hunter_pressure
            attack_value += 0.26 * hunter_pressure
            allin_value += 0.16 * hunter_pressure if noisy_strength >= 0.62 else 0.0
    else:
        hunter_pressure = 0.0

    if targets_chip_leader:
        targeting_pressure = float(np.clip(leader_gap_ratio * 2.2, 0.0, 0.65))
        if leader_targeting_style == "rational_targeting":
            if noisy_strength >= 0.68:
                attack_value += 0.26 * targeting_pressure
                allin_value += 0.10 * targeting_pressure if noisy_strength >= 0.84 else 0.0
                fold_value -= 0.08 * targeting_pressure
            else:
                fold_value += 0.12 * targeting_pressure
                continue_value -= 0.05 * targeting_pressure
                attack_value -= 0.08 * targeting_pressure
        elif leader_targeting_style == "impulsive_targeting":
            fold_value -= 0.16 * targeting_pressure
            continue_value += 0.05 * targeting_pressure
            attack_value += 0.30 * targeting_pressure
            allin_value += 0.18 * targeting_pressure if noisy_strength >= 0.58 else 0.04 * targeting_pressure
        elif leader_targeting_style == "mild_targeting":
            if noisy_strength >= 0.66:
                fold_value -= 0.04 * targeting_pressure
                attack_value += 0.10 * targeting_pressure
            elif noisy_strength < 0.48:
                fold_value += 0.04 * targeting_pressure
    else:
        targeting_pressure = 0.0

    if high_confidence_win:
        fold_value -= 0.45
        continue_value += 0.12
        attack_value += 0.55
        allin_value += 0.65

    if config.name == "calling_station":
        continue_value += 0.28
        attack_value -= 0.18
        allin_value -= 0.25
    elif config.name == "loose_aggressive":
        continue_value += 0.08
        attack_value += 0.28
        allin_value += 0.05 if noisy_strength > 0.62 else -0.10
    elif config.name == "tight_aggressive":
        fold_value += 0.20 if noisy_strength < 0.54 else -0.06
        attack_value += 0.30 if noisy_strength > 0.64 else -0.20
        allin_value += 0.12 if noisy_strength > 0.76 else -0.16
    elif config.name == "allin_lover":
        disguise_pressure = float(np.clip(0.18 + 0.42 * over_allin_pressure + 0.18 * fatigue_level, 0.0, 0.70))
        continue_value += 0.08 if noisy_strength < 0.55 else 0.0
        attack_value += 0.10 if 0.52 <= noisy_strength < 0.70 else 0.0
        allin_value += 0.38 if noisy_strength > 0.76 else -0.20
        allin_value += 0.18 * disguise_pressure if noisy_strength > 0.68 else -0.10 * disguise_pressure
    elif config.name == "loss_gain_sensitive":
        below_reference = stack < STARTING_STACK
        fold_value += 0.12 if below_reference and noisy_strength < 0.58 else 0.0
        attack_value += 0.16 if noisy_strength > 0.67 else -0.05
        allin_value += 0.16 if noisy_strength > 0.78 else -0.18

    if bluff_now:
        attack_value += 0.35
        if config.name in ["impulsive_aggressive", "bluffer", "loose_aggressive"]:
            allin_value += 0.08

    profile = learning_profile(config)
    q_influence = profile["q_influence"]
    q_fold = q_value(player_memory, player_index, config, context, "fold")
    q_continue = q_value(player_memory, player_index, config, context, "continue")
    q_attack = q_value(player_memory, player_index, config, context, "attack")
    q_allin = q_value(player_memory, player_index, config, context, "allin")
    fold_value += q_influence * q_fold
    continue_value += q_influence * q_continue
    attack_value += q_influence * q_attack
    allin_value += q_influence * q_allin

    short_stack = stack <= big_blind * 15
    premium_allin = noisy_strength > allin_threshold and (stage != "preflop" or noisy_strength > 0.82)
    allin_personality_push = config.name == "allin_lover" and noisy_strength > 0.72
    allow_allin = short_stack or premium_allin or allin_personality_push or high_confidence_win

    # Keep the legacy rule policy intact; mask unsupported neural choices.
    values = {"continue": continue_value, "attack": attack_value}
    if allow_allin:
        values["allin"] = allin_value
    if to_call > 0:
        values["fold"] = fold_value

    decision_temperature = max(
        0.04,
        config.temperature + 0.04 + 0.10 * fatigue_level + profile["exploration"],
    )
    deep_info = {}
    deep_controller = player_memory[player_index].get("deep_controller")
    legal_families = [
        family for family in values
        if family not in {"attack", "allin"} or (raise_allowed and stack > to_call)
    ]
    if deep_controller is not None and forced_family is None:
        deep_features = {
            "stage": stage,
            "strength": noisy_strength,
            "pot_odds": pot_odds,
            "pressure": pressure,
            "stack_ratio": stack / max(STARTING_STACK, 1),
            "pot_ratio": pot / max(stack + pot, 1),
            "opponent_aggression": opponent_aggression,
            "opponent_bluff": opponent_bluff,
            "opponent_foldability": opponent_foldability,
            "fatigue": fatigue_level,
            "stop_loss_pressure": stop_loss_pressure,
            "regret_bias": regret_bias,
            "tilt_level": tilt_level,
            "cooldown_level": cooldown_level,
            "opponent_allin_reputation": opponent_allin_reputation,
            "leader_gap_ratio": leader_gap_ratio,
            "revenge_pressure": revenge_pressure,
            "late_session_pressure": late_session_pressure,
            "high_confidence_win": high_confidence_win,
            "_decision_id": -1 if decision_id is None else decision_id,
        }
        chosen_family, deep_info = deep_controller.choose(
            deep_features,
            values,
            legal_families,
            decision_temperature,
            deterministic=getattr(deep_controller, "evaluation_mode", False),
        )
    else:
        chosen_family = forced_family or softmax_choice(rng, values, temperature=decision_temperature)
    stop_loss_override = (
        stop_loss_pressure >= stop_loss_override_threshold
        and noisy_strength < 0.60
        and not high_confidence_win
        and desperation_pressure < 0.65
        and forced_family is None
    )
    if stop_loss_override:
        chosen_family = "fold" if to_call > 0 else "continue"
        bluff_now = False
        if deep_info:
            deep_info["deep_policy_overridden"] = 1.0
    trap_attempt = bool(trap_opportunity and chosen_family == "continue")
    sticky_opponent_pressure = float(np.clip((0.50 - opponent_foldability) * 2.5, 0.0, 0.90))
    value_bet_pressure = 0.0
    if noisy_strength >= (0.72 if stage in ["preflop", "flop"] else 0.66):
        value_bet_pressure = sticky_opponent_pressure
        if config.name in ["conservative_rational", "tight_aggressive"]:
            value_bet_pressure += 0.12 * sticky_opponent_pressure
        elif config.name in ["bluffer", "loose_aggressive"]:
            value_bet_pressure += 0.06 * sticky_opponent_pressure
        value_bet_pressure = float(np.clip(value_bet_pressure, 0.0, 1.0))

    info = {
        "decision_id": -1 if decision_id is None else decision_id,
        "legal_families": "|".join(legal_families),
        "perceived_strength": noisy_strength,
        "public_policy_observations": bool(player_memory[player_index].get("subjective_regret_only")),
        "cognitive_context": context,
        "chosen_family": chosen_family,
        "belief_fold": beliefs["fold"],
        "belief_continue": beliefs["continue"],
        "belief_attack": beliefs["attack"],
        "belief_allin": beliefs["allin"],
        "q_fold": q_fold,
        "q_continue": q_continue,
        "q_attack": q_attack,
        "q_allin": q_allin,
        "value_fold": fold_value,
        "value_continue": continue_value,
        "value_attack": attack_value,
        "value_allin": allin_value,
        "attention_fatigue": fatigue_level,
        "regret_bias": regret_bias,
        "tilt_level": tilt_level,
        "cooldown_level": cooldown_level,
        "revenge_target": revenge_target,
        "revenge_target_label": revenge_target_label,
        "revenge_pressure": revenge_pressure,
        "revenge_drive": revenge_drive,
        "opponent_bluff_belief": opponent_bluff,
        "opponent_foldability_belief": opponent_foldability,
        "targeted_player": targeted_player,
        "targeted_player_label": targeted_player_label,
        "bluff_victim_preference": bluff_victim_preference,
        "foldability_pressure": foldability_pressure,
        "pot_odds_discipline": pot_odds_discipline,
        "opponent_allin_reputation": opponent_allin_reputation,
        "opponent_impression": impression,
        "style_adaptation_rate": style_adaptation_rate,
        "fear_of_loss": fear_of_loss,
        "profit_protection": profit_protection,
        "late_session_pressure": late_session_pressure,
        "comeback_urge": comeback_urge,
        "trap_opportunity": trap_opportunity,
        "trap_attempt": trap_attempt,
        "over_allin_reputation_pressure": over_allin_pressure,
        "allin_counter_skill": allin_counter_skill,
        "stop_loss_pressure": stop_loss_pressure,
        "stop_loss_sensitivity": stop_loss_sensitivity,
        "stop_loss_override_threshold": stop_loss_override_threshold,
        "comeback_pressure": comeback_pressure,
        "comeback_drive": comeback_drive,
        "cheap_call_relief": cheap_call_relief,
        "weak_hand_pressure": weak_hand_pressure,
        "bad_price_pressure": bad_price_pressure,
        "stop_loss_override": stop_loss_override,
        "allin_lover_threat": allin_lover_threat,
        "allin_lover_success_belief": allin_lover_success_belief,
        "targets_allin_lover": targets_allin_lover,
        "allin_lover_targeting_style": allin_lover_targeting_style,
        "allin_lover_hunter_pressure": hunter_pressure,
        "targets_chip_leader": targets_chip_leader,
        "leader_gap_ratio": leader_gap_ratio,
        "leader_targeting_style": leader_targeting_style,
        "leader_targeting_pressure": targeting_pressure,
        "memory_distortion_rate": memory_distortion_rate,
        "memory_strength_fold": memory_strengths["fold"],
        "memory_strength_continue": memory_strengths["continue"],
        "memory_strength_attack": memory_strengths["attack"],
        "memory_strength_allin": memory_strengths["allin"],
        "desperation_pressure": desperation_pressure,
        "high_confidence_win": high_confidence_win,
        "sticky_opponent_pressure": sticky_opponent_pressure,
        "value_bet_pressure": value_bet_pressure,
        **deep_info,
    }

    if chosen_family == "fold":
        return "fold", 0, False, info

    if chosen_family == "allin":
        return "allin", stack, bluff_now, info

    if chosen_family == "attack":
        if stack <= to_call:
            return "call", stack, bluff_now, info
        multiplier = 3 if stage == "preflop" else 2
        if config.name in ["loose_aggressive", "tight_aggressive"]:
            multiplier += 1
        raise_target = to_call + int(big_blind * rng.integers(multiplier, multiplier + 5))
        if value_bet_pressure > 0:
            pot_fraction = rng.uniform(0.55, 1.15)
            if stage in ["turn", "river"]:
                pot_fraction += 0.15
            pot_sized_raise = to_call + int(pot * pot_fraction * (0.65 + value_bet_pressure))
            stack_pressure_raise = to_call + int(stack * rng.uniform(0.12, 0.28) * value_bet_pressure)
            raise_target = max(raise_target, pot_sized_raise, stack_pressure_raise)
            if noisy_strength >= 0.88 and sticky_opponent_pressure > 0.45:
                allin_trigger = pot + to_call >= stack * 0.42 or rng.random() < 0.18 * value_bet_pressure
                if allin_trigger:
                    return "allin", stack, bluff_now, info
        raise_amount = min(stack, max(to_call + big_blind, raise_target))
        if raise_amount >= stack:
            return "allin", stack, bluff_now, info
        return "raise", raise_amount, bluff_now, info

    if to_call > 0:
        return "call", min(stack, to_call), False, info

    return "check", 0, False, info


def active_players(folded, stacks, contributions):
    return [i for i in range(len(PLAYERS)) if not folded[i] and (stacks[i] > 0 or contributions[i] > 0)]


def commit(player, amount, stacks, contributions, round_bets):
    paid = min(int(amount), int(stacks[player]))
    stacks[player] -= paid
    contributions[player] += paid
    round_bets[player] += paid
    return paid


def apply_betting_action(
    action,
    amount,
    player,
    stacks,
    contributions,
    round_bets,
    folded,
    current_bet,
    last_full_raise,
    big_blind,
    raise_allowed=True,
):
    """Apply one legal no-limit Hold'em action.

    ``amount`` is the amount the policy wants to put in now, not the final
    total for the street.  The helper converts that request into a legal
    payment and distinguishes a full raise from a short all-in raise.
    """
    if action in ["raise", "allin"] and not raise_allowed:
        action = "call" if current_bet > round_bets[player] else "check"

    paid = 0
    raised = False
    full_raise = False

    if action == "fold":
        folded[player] = True
        return action, paid, current_bet, last_full_raise, raised, full_raise

    to_call = max(0, current_bet - round_bets[player])

    if action in ["check", "call"]:
        paid = commit(player, min(to_call, stacks[player]), stacks, contributions, round_bets)
        return action, paid, current_bet, last_full_raise, raised, full_raise

    if action == "allin":
        paid = commit(player, stacks[player], stacks, contributions, round_bets)
        total_after = round_bets[player]
        increment = total_after - current_bet
        if increment > 0:
            current_bet = total_after
            raised = True
            if increment >= last_full_raise:
                last_full_raise = increment
                full_raise = True
        return action, paid, current_bet, last_full_raise, raised, full_raise

    if action == "raise":
        minimum_total = (
            current_bet + last_full_raise if current_bet > 0 else big_blind
        )
        requested_payment = min(max(int(amount), 0), stacks[player])
        total_after = round_bets[player] + requested_payment

        if total_after < minimum_total:
            if round_bets[player] + stacks[player] < minimum_total:
                action = "allin"
                paid = commit(player, stacks[player], stacks, contributions, round_bets)
                total_after = round_bets[player]
            else:
                requested_payment = minimum_total - round_bets[player]
                paid = commit(player, requested_payment, stacks, contributions, round_bets)
                total_after = round_bets[player]
        else:
            paid = commit(player, requested_payment, stacks, contributions, round_bets)
            total_after = round_bets[player]

        increment = total_after - current_bet
        if increment > 0:
            current_bet = total_after
            raised = True
            if increment >= last_full_raise:
                last_full_raise = increment
                full_raise = True
        return action, paid, current_bet, last_full_raise, raised, full_raise

    raise ValueError(f"Unknown action: {action}")


def refund_uncalled_excess(stacks, contributions, folded, round_bets):
    """Return a live player's unmatched excess bet at the end of a street."""
    live = [i for i in range(len(PLAYERS)) if not folded[i]]
    if not live:
        return 0

    highest = max(round_bets[i] for i in live)
    leaders = [i for i in live if round_bets[i] == highest]
    if len(leaders) != 1:
        return 0

    leader = leaders[0]
    opponent_bets = [round_bets[i] for i in live if i != leader]
    second_highest = max(opponent_bets, default=0)
    excess = max(0, highest - second_highest)
    if excess <= 0:
        return 0

    stacks[leader] += excess
    contributions[leader] -= excess
    round_bets[leader] -= excess
    return excess


def next_active_seat(start_index: int, stacks: list[int], excluded: set[int] | None = None) -> int | None:
    excluded = excluded or set()
    n_players = len(stacks)
    for offset in range(1, n_players + 1):
        seat = (start_index + offset) % n_players
        if stacks[seat] > 0 and seat not in excluded:
            return seat
    return None


def betting_round(
    rng,
    stage,
    start_index,
    hole_cards,
    community,
    stacks,
    contributions,
    folded,
    big_blind,
    action_records,
    hand_number,
    player_memory,
    decision_state=None,
    replay_actions=None,
):
    decision_state = decision_state if decision_state is not None else {"next_id": 0}
    replay_actions = replay_actions or {}
    n_players = len(PLAYERS)
    round_bets = [0] * n_players
    current_bet = 0
    need_action = {i for i in range(n_players) if not folded[i] and stacks[i] > 0}
    cursor = start_index
    steps = 0
    last_full_raise = big_blind
    acted_this_round = set()
    raise_blocked = set()

    while need_action and len([i for i in range(n_players) if not folded[i]]) > 1 and steps < 200:
        player = cursor % n_players
        cursor += 1
        steps += 1

        if player not in need_action or folded[player] or stacks[player] <= 0:
            continue

        to_call = max(0, current_bet - round_bets[player])
        raise_allowed = player not in raise_blocked
        pot = sum(contributions)
        strength = estimate_strength(hole_cards[player], community)
        aggression_belief = opponent_aggression_belief(player_memory, player, folded)
        bluff_belief = opponent_bluff_belief(player_memory, player, folded)
        foldability_info = opponent_foldability_info(player_memory, player, folded)
        revenge_info = revenge_target_info(player_memory, player, folded)
        allin_reputation = opponent_allin_reputation_belief(player_memory, player, folded)
        leader_info = chip_leader_target_info(stacks, player)
        allin_lover_info = allin_lover_threat_info(player_memory, player, folded, stacks)
        action, amount, is_bluff, cognitive_info = decide_action(
            rng,
            player_memory,
            player,
            PLAYERS[player],
            strength,
            stage,
            to_call,
            pot,
            stacks[player],
            big_blind,
            hand_number,
            aggression_belief,
            bluff_belief,
            foldability_info["opponent_foldability_belief"],
            foldability_info["bluff_victim_preference"],
            foldability_info["targeted_player"],
            foldability_info["targeted_player_label"],
            revenge_info["revenge_pressure"],
            revenge_info["revenge_target"],
            revenge_info["revenge_target_label"],
            allin_reputation,
            allin_lover_info["allin_lover_threat"],
            allin_lover_info["allin_lover_success_belief"],
            allin_lover_info["targets_allin_lover"],
            allin_lover_info["allin_lover_targeting_style"],
            leader_info["leader_gap_ratio"],
            leader_info["targets_chip_leader"],
            leader_info["leader_targeting_style"],
            forced_family=replay_actions.get(decision_state["next_id"]),
            decision_id=decision_state["next_id"],
            raise_allowed=raise_allowed,
        )
        requested_action = action
        action, paid, current_bet, last_full_raise, raised, full_raise = apply_betting_action(
            action,
            amount,
            player,
            stacks,
            contributions,
            round_bets,
            folded,
            current_bet,
            last_full_raise,
            big_blind,
            raise_allowed,
        )
        if action != requested_action and requested_action in ["raise", "allin"]:
            is_bluff = False
        acted_this_round.add(player)

        action_records.append(
            {
                "hand": hand_number,
                "decision_id": decision_state["next_id"],
                "stage": stage,
                "player": PLAYERS[player].name,
                "player_label": PLAYERS[player].label,
                "action": action,
                "paid": paid,
                "to_call": to_call,
                "big_blind": big_blind,
                "pot_before_action": pot,
                "stack_after_action": stacks[player],
                "estimated_strength": strength,
                "opponent_aggression_belief": aggression_belief,
                "opponent_bluff_belief": bluff_belief,
                "opponent_foldability_belief": foldability_info["opponent_foldability_belief"],
                "targeted_player": foldability_info["targeted_player"],
                "targeted_player_label": foldability_info["targeted_player_label"],
                "opponent_allin_reputation": allin_reputation,
                "revenge_target": revenge_info["revenge_target"],
                "revenge_target_label": revenge_info["revenge_target_label"],
                "allin_lover_target": allin_lover_info["allin_lover_target"],
                "allin_lover_target_label": allin_lover_info["allin_lover_target_label"],
                "chip_leader": leader_info["chip_leader"],
                "chip_leader_label": leader_info["chip_leader_label"],
                "chip_leader_stack": leader_info["chip_leader_stack"],
                **cognitive_info,
                "is_bluff_attempt": is_bluff,
                "hole_cards": " ".join(card_label(c) for c in hole_cards[player]),
                "community": " ".join(card_label(c) for c in community),
            }
        )
        observe_action(player_memory, player, action, is_bluff, strength)
        decision_state["next_id"] += 1

        if folded[player] or stacks[player] <= 0:
            need_action.discard(player)
        elif round_bets[player] >= current_bet:
            need_action.discard(player)

        if raised:
            if full_raise:
                raise_blocked.clear()
            else:
                raise_blocked.update(acted_this_round - {player})
            need_action = {
                i for i in range(n_players)
                if i != player and not folded[i] and stacks[i] > 0
            }

    refund_uncalled_excess(stacks, contributions, folded, round_bets)


def award_uncontested(stacks, contributions, folded):
    winners = [i for i in range(len(PLAYERS)) if not folded[i]]
    if len(winners) == 1:
        stacks[winners[0]] += sum(contributions)
        return winners
    return []


def distribute_side_pots(stacks, contributions, folded, hole_cards, community, dealer=0):
    pot_entries = []
    levels = sorted(set(c for c in contributions if c > 0))

    previous = 0
    for level in levels:
        pot = sum(max(0, min(c, level) - previous) for c in contributions)
        if pot <= 0:
            previous = level
            continue
        eligible = [
            i
            for i, c in enumerate(contributions)
            if c >= level and not folded[i]
        ]

        if not eligible:
            # A folded high contributor can leave a dead-money layer above
            # every live player's contribution. That layer belongs to the
            # highest lower pot that still has eligible live players.
            if pot_entries:
                pot_entries[-1]["pot"] += pot
            previous = level
            continue

        scores = {i: best_hand(hole_cards[i] + community) for i in eligible}
        best_score = max(scores.values())
        winners = [i for i, score in scores.items() if score == best_score]
        pot_entries.append({
            "pot": pot,
            "winners": winners,
            "best_score": best_score,
        })
        previous = level

    winners_by_pot = []
    for entry in pot_entries:
        pot = entry["pot"]
        winners = entry["winners"]
        best_score = entry["best_score"]
        share = pot // len(winners)
        remainder = pot - share * len(winners)
        for winner in winners:
            stacks[winner] += share
        if remainder:
            odd_chip_winner = min(
                winners,
                key=lambda player: (player - dealer - 1) % len(PLAYERS),
            )
            stacks[odd_chip_winner] += remainder
        winners_by_pot.append((pot, winners, best_score))

    return winners_by_pot


def play_hand(
    rng,
    hand_number,
    dealer,
    stacks,
    player_memory,
    replay_actions=None,
):
    replay_actions = replay_actions or {}
    decision_state = {"next_id": 0}
    deck = new_deck(rng)
    n_players = len(PLAYERS)
    if stacks[dealer] <= 0:
        next_button = next_active_seat(dealer, stacks)
        if next_button is None:
            return [], [], stacks
        dealer = next_button

    # Hold'em deals one card at a time clockwise, beginning left of the button.
    hole_cards = [[] for _ in range(n_players)]
    dealing_order = [
        (dealer + offset) % n_players
        for offset in range(1, n_players + 1)
        if stacks[(dealer + offset) % n_players] > 0
    ]
    for _ in range(2):
        for player in dealing_order:
            hole_cards[player].append(deck.pop())
    community = []
    contributions = [0] * n_players
    folded = [stacks[i] <= 0 for i in range(n_players)]
    action_records = []
    hand_start_stacks = stacks[:]

    active_at_start = [i for i, stack in enumerate(stacks) if stack > 0]
    if len(active_at_start) <= 1:
        return [], [], stacks

    small_blind, big_blind = blinds_for_hand(hand_number)
    sb = next_active_seat(dealer, stacks)
    bb = next_active_seat(sb if sb is not None else dealer, stacks, {sb} if sb is not None else set())
    if sb is None or bb is None:
        return [], [], stacks
    commit(sb, small_blind, stacks, contributions, [0] * n_players)
    commit(bb, big_blind, stacks, contributions, [0] * n_players)

    # Preflop blinds count as current round bets.
    preflop_round = [0] * n_players
    preflop_round[sb] = min(small_blind, contributions[sb])
    preflop_round[bb] = min(big_blind, contributions[bb])

    # Use normal betting_round after copying blind bets into its local state by
    # calling a small blind-aware helper for preflop.
    folded_snapshot = folded[:]
    round_bets = [0] * n_players
    round_bets[sb] = contributions[sb]
    round_bets[bb] = contributions[bb]
    current_bet = max(round_bets)
    need_action = {i for i in range(n_players) if not folded[i] and stacks[i] > 0 and round_bets[i] < current_bet}
    need_action.update(i for i in range(n_players) if not folded[i] and stacks[i] > 0 and i not in [sb, bb])
    cursor = (bb + 1) % n_players
    steps = 0
    last_full_raise = big_blind
    acted_this_round = set()
    raise_blocked = set()

    while need_action and len([i for i in range(n_players) if not folded[i]]) > 1 and steps < 200:
        player = cursor % n_players
        cursor += 1
        steps += 1
        if player not in need_action or folded[player] or stacks[player] <= 0:
            continue
        to_call = max(0, current_bet - round_bets[player])
        raise_allowed = player not in raise_blocked
        pot = sum(contributions)
        strength = estimate_strength(hole_cards[player], community)
        aggression_belief = opponent_aggression_belief(player_memory, player, folded)
        bluff_belief = opponent_bluff_belief(player_memory, player, folded)
        foldability_info = opponent_foldability_info(player_memory, player, folded)
        revenge_info = revenge_target_info(player_memory, player, folded)
        allin_reputation = opponent_allin_reputation_belief(player_memory, player, folded)
        leader_info = chip_leader_target_info(stacks, player)
        allin_lover_info = allin_lover_threat_info(player_memory, player, folded, stacks)
        action, amount, is_bluff, cognitive_info = decide_action(
            rng,
            player_memory,
            player,
            PLAYERS[player],
            strength,
            "preflop",
            to_call,
            pot,
            stacks[player],
            big_blind,
            hand_number,
            aggression_belief,
            bluff_belief,
            foldability_info["opponent_foldability_belief"],
            foldability_info["bluff_victim_preference"],
            foldability_info["targeted_player"],
            foldability_info["targeted_player_label"],
            revenge_info["revenge_pressure"],
            revenge_info["revenge_target"],
            revenge_info["revenge_target_label"],
            allin_reputation,
            allin_lover_info["allin_lover_threat"],
            allin_lover_info["allin_lover_success_belief"],
            allin_lover_info["targets_allin_lover"],
            allin_lover_info["allin_lover_targeting_style"],
            leader_info["leader_gap_ratio"],
            leader_info["targets_chip_leader"],
            leader_info["leader_targeting_style"],
            forced_family=replay_actions.get(decision_state["next_id"]),
            decision_id=decision_state["next_id"],
            raise_allowed=raise_allowed,
        )
        requested_action = action
        action, paid, current_bet, last_full_raise, raised, full_raise = apply_betting_action(
            action,
            amount,
            player,
            stacks,
            contributions,
            round_bets,
            folded,
            current_bet,
            last_full_raise,
            big_blind,
            raise_allowed,
        )
        if action != requested_action and requested_action in ["raise", "allin"]:
            is_bluff = False
        acted_this_round.add(player)

        action_records.append(
            {
                "hand": hand_number,
                "decision_id": decision_state["next_id"],
                "stage": "preflop",
                "player": PLAYERS[player].name,
                "player_label": PLAYERS[player].label,
                "action": action,
                "paid": paid,
                "to_call": to_call,
                "big_blind": big_blind,
                "pot_before_action": pot,
                "stack_after_action": stacks[player],
                "estimated_strength": strength,
                "opponent_aggression_belief": aggression_belief,
                "opponent_bluff_belief": bluff_belief,
                "opponent_foldability_belief": foldability_info["opponent_foldability_belief"],
                "targeted_player": foldability_info["targeted_player"],
                "targeted_player_label": foldability_info["targeted_player_label"],
                "opponent_allin_reputation": allin_reputation,
                "revenge_target": revenge_info["revenge_target"],
                "revenge_target_label": revenge_info["revenge_target_label"],
                "allin_lover_target": allin_lover_info["allin_lover_target"],
                "allin_lover_target_label": allin_lover_info["allin_lover_target_label"],
                "chip_leader": leader_info["chip_leader"],
                "chip_leader_label": leader_info["chip_leader_label"],
                "chip_leader_stack": leader_info["chip_leader_stack"],
                **cognitive_info,
                "is_bluff_attempt": is_bluff,
                "hole_cards": " ".join(card_label(c) for c in hole_cards[player]),
                "community": "",
            }
        )
        observe_action(player_memory, player, action, is_bluff, strength)
        decision_state["next_id"] += 1

        if folded[player] or stacks[player] <= 0:
            need_action.discard(player)
        elif round_bets[player] >= current_bet:
            need_action.discard(player)
        if raised:
            if full_raise:
                raise_blocked.clear()
            else:
                raise_blocked.update(acted_this_round - {player})
            need_action = {
                i for i in range(n_players)
                if i != player and not folded[i] and stacks[i] > 0
            }

    refund_uncalled_excess(stacks, contributions, folded, round_bets)

    stages = [
        ("flop", 3),
        ("turn", 1),
        ("river", 1),
    ]

    for stage, n_cards in stages:
        if len([i for i in range(n_players) if not folded[i]]) <= 1:
            break
        deck.pop()  # burn one card before every flop, turn, and river
        for _ in range(n_cards):
            community.append(deck.pop())
        if len([i for i in range(n_players) if not folded[i] and stacks[i] > 0]) > 1:
            betting_round(
                rng,
                stage,
                (dealer + 1) % n_players,
                hole_cards,
                community,
                stacks,
                contributions,
                folded,
                big_blind,
                action_records,
                hand_number,
                player_memory,
                decision_state,
                replay_actions,
            )

    hand_records = []
    if len([i for i in range(n_players) if not folded[i]]) == 1:
        winners = award_uncontested(stacks, contributions, folded)
        for winner in winners:
            hand_records.append(
                {
                    "hand": hand_number,
                    "winner": PLAYERS[winner].name,
                    "winner_label": PLAYERS[winner].label,
                    "win_type": "uncontested",
                    "pot_won": sum(contributions),
                    "board": " ".join(card_label(c) for c in community),
                    "best_hand": "",
                    "stacks_after": str(dict(zip([p.name for p in PLAYERS], stacks))),
                }
            )
    else:
        if len(community) < 5:
            while len(community) < 5:
                community.append(deck.pop())
        pots = distribute_side_pots(
            stacks,
            contributions,
            folded,
            hole_cards,
            community,
            dealer,
        )
        for pot, winners, score in pots:
            for winner in winners:
                hand_records.append(
                    {
                        "hand": hand_number,
                        "winner": PLAYERS[winner].name,
                        "winner_label": PLAYERS[winner].label,
                        "win_type": "showdown",
                        "pot_won": pot / len(winners),
                        "board": " ".join(card_label(c) for c in community),
                        "best_hand": hand_name(score),
                        "stacks_after": str(dict(zip([p.name for p in PLAYERS], stacks))),
                    }
                )

    update_action_outcomes(
        player_memory,
        action_records,
        hand_start_stacks,
        stacks,
        folded,
        hole_cards,
        community,
    )
    return hand_records, action_records, stacks


def counterfactual_hand_branches(
    rng_state,
    hand_number: int,
    dealer: int,
    hand_start_stacks: list[int],
    actual_final_stacks: list[int],
    player_memory: list[dict],
    action_records: list[dict],
    max_decisions: int = 6,
    max_alternatives: int = 2,
) -> list[dict]:
    """Replay a few decision points on the same deal and random stream.

    Lock the observed prefix; after the intervention use the rule policies,
    not the original actions indexed by position in the now-divergent hand.
    Results are retrospective diagnostics, never observations for the agent.
    """
    if not action_records:
        return []

    actual_plan = {
        int(record["decision_id"]): record["chosen_family"]
        for record in action_records
    }
    candidates = []
    seen_players = set()
    for record in action_records:
        decision_id = int(record.get("decision_id", -1))
        player_name = record.get("player")
        legal = str(record.get("legal_families", "")).split("|")
        alternatives = [
            family for family in legal
            if family and family not in {record["chosen_family"], action_family(record["action"])}
        ]
        if decision_id < 0 or not alternatives:
            continue
        # Cover personalities first, then allow a few additional branches.
        priority = 0 if player_name not in seen_players else 1
        candidates.append((priority, decision_id, record, alternatives))
        seen_players.add(player_name)
    candidates.sort(key=lambda item: (item[0], item[1]))

    actual_deltas = [
        float(actual_final_stacks[i] - hand_start_stacks[i])
        for i in range(len(actual_final_stacks))
    ]
    results = []
    for _, decision_id, record, alternatives in candidates[:max_decisions]:
        for alternative in alternatives[:max_alternatives]:
            plan = {key: value for key, value in actual_plan.items() if key < decision_id}
            plan[decision_id] = alternative
            replay_rng = np.random.default_rng()
            replay_rng.bit_generator.state = copy.deepcopy(rng_state)
            replay_memory = copy.deepcopy(player_memory)
            replay_stacks = list(hand_start_stacks)
            _, replay_actions, replay_stacks = play_hand(
                replay_rng,
                hand_number,
                dealer,
                replay_stacks,
                replay_memory,
                replay_actions=plan,
            )
            if len(replay_actions) <= decision_id:
                continue
            prefix_keys = ("stage", "player", "action", "paid", "is_bluff_attempt")
            if any(
                old[key] != new[key]
                for old, new in zip(action_records[:decision_id], replay_actions[:decision_id])
                for key in prefix_keys
            ):
                continue
            intervention = replay_actions[decision_id]
            if (
                (intervention["player"], intervention["stage"]) != (record["player"], record["stage"])
                or (intervention["action"], intervention["paid"]) == (record["action"], record["paid"])
            ):
                continue
            player_index = next(
                (index for index, player in enumerate(PLAYERS) if player.name == record.get("player")),
                None,
            )
            if player_index is None:
                continue
            counterfactual_delta = float(replay_stacks[player_index] - hand_start_stacks[player_index])
            results.append({
                "hand": hand_number,
                "decision_id": decision_id,
                "player": record.get("player"),
                "player_label": record.get("player_label"),
                "actual_family": record["chosen_family"],
                "counterfactual_family": alternative,
                "actual_delta": actual_deltas[player_index],
                "counterfactual_delta": counterfactual_delta,
                "regret": float(max(0.0, counterfactual_delta - actual_deltas[player_index])),
            })
    return results


def simulate(seed=SEED, max_hands=MAX_HANDS_PER_GAME):
    rng = np.random.default_rng(seed)
    stacks = [STARTING_STACK] * len(PLAYERS)
    player_memory = initialize_player_memory(len(PLAYERS))
    all_hands = []
    all_actions = []
    stack_records = []
    dealer = 0

    for hand_number in range(1, max_hands + 1):
        if sum(stack > 0 for stack in stacks) <= 1:
            break
        hand_records, action_records, stacks = play_hand(rng, hand_number, dealer, stacks, player_memory)
        all_hands.extend(hand_records)
        all_actions.extend(action_records)
        for i, config in enumerate(PLAYERS):
            stack_records.append(
                {
                    "hand": hand_number,
                    "player": config.name,
                    "player_label": config.label,
                    "plot_label": config.plot_label,
                    "stack": stacks[i],
                }
            )
        next_button = next_active_seat(dealer, stacks)
        if next_button is not None:
            dealer = next_button

    return pd.DataFrame(all_hands), pd.DataFrame(all_actions), pd.DataFrame(stack_records)


def build_outputs(hands, actions, stacks):
    os.makedirs("outputs", exist_ok=True)
    hands.to_csv("outputs/texas_holdem_hands.csv", index=False)
    actions.to_csv("outputs/texas_holdem_actions.csv", index=False)
    stacks.to_csv("outputs/texas_holdem_stacks.csv", index=False)

    action_summary = actions.groupby(["player", "player_label"]).agg(
        actions=("action", "count"),
        folds=("action", lambda x: (x == "fold").sum()),
        calls=("action", lambda x: (x == "call").sum()),
        checks=("action", lambda x: (x == "check").sum()),
        raises=("action", lambda x: (x == "raise").sum()),
        allins=("action", lambda x: (x == "allin").sum()),
        bluff_attempts=("is_bluff_attempt", "sum"),
        mean_strength_when_acted=("estimated_strength", "mean"),
    ).reset_index()
    action_summary["allin_rate"] = action_summary["allins"] / action_summary["actions"]
    action_summary["bluff_attempt_rate"] = action_summary["bluff_attempts"] / action_summary["actions"]

    final_stacks = stacks.sort_values("hand").groupby(["player", "player_label"]).tail(1)
    final_stacks = final_stacks[["player", "player_label", "plot_label", "stack"]].rename(columns={"stack": "final_stack"})

    win_summary = hands.groupby(["winner", "winner_label"]).agg(
        pots_won=("hand", "count"),
        total_pot_won=("pot_won", "sum"),
        showdown_wins=("win_type", lambda x: (x == "showdown").sum()),
        uncontested_wins=("win_type", lambda x: (x == "uncontested").sum()),
    ).reset_index().rename(columns={"winner": "player", "winner_label": "player_label"})

    summary = final_stacks.merge(action_summary, on=["player", "player_label"], how="left")
    summary = summary.merge(win_summary, on=["player", "player_label"], how="left").fillna(0)
    summary.to_csv("outputs/texas_holdem_player_summary.csv", index=False)

    print("\nPlayer settings:")
    for player in PLAYERS:
        print(f"- {player.label} ({player.name}): {player.learning_note}")

    print("\nFinal summary:")
    print(summary[[
        "player_label",
        "final_stack",
        "allins",
        "allin_rate",
        "bluff_attempts",
        "bluff_attempt_rate",
        "total_pot_won",
    ]])

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    for player, player_data in stacks.groupby("plot_label"):
        axes[0, 0].plot(player_data["hand"], player_data["stack"], label=player)
    axes[0, 0].set_title("Chip stacks over hands")
    axes[0, 0].set_xlabel("Hand")
    axes[0, 0].set_ylabel("Stack")
    axes[0, 0].legend(fontsize=8)

    summary.plot(x="plot_label", y="final_stack", kind="bar", ax=axes[0, 1], legend=False)
    axes[0, 1].set_title("Final stack")
    axes[0, 1].set_xlabel("Player type")
    axes[0, 1].set_ylabel("Chips")
    axes[0, 1].tick_params(axis="x", rotation=25)

    summary.plot(x="plot_label", y="allin_rate", kind="bar", ax=axes[1, 0], legend=False)
    axes[1, 0].set_title("All-in action rate")
    axes[1, 0].set_xlabel("Player type")
    axes[1, 0].set_ylabel("All-in / actions")
    axes[1, 0].tick_params(axis="x", rotation=25)

    summary.plot(x="plot_label", y="bluff_attempt_rate", kind="bar", ax=axes[1, 1], legend=False)
    axes[1, 1].set_title("Bluff attempt rate")
    axes[1, 1].set_xlabel("Player type")
    axes[1, 1].set_ylabel("Bluff attempts / actions")
    axes[1, 1].tick_params(axis="x", rotation=25)

    plt.tight_layout()
    plt.savefig("outputs/texas_holdem_four_player_overview.png", dpi=200)
    plt.show()


def main():
    hands, actions, stacks = simulate()
    build_outputs(hands, actions, stacks)


if __name__ == "__main__":
    main()
