from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import cognitive_rl_policy as cognitive
import deep_rl_policy as base
import simulate_texas_holdem_four_players as holdem


ACTION_TO_INDEX = {"fold": 0, "call": 1, "check": 1, "raise": 2, "allin": 3}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pretrain the cognitive poker policy from logged trajectories.")
    parser.add_argument("--actions", required=True)
    parser.add_argument("--financials", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-rows", type=int, default=100000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--validation-ratio", type=float, default=0.20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20261209)
    return parser.parse_args()


def as_float(row: pd.Series, name: str, default: float = 0.0) -> float:
    value = row.get(name, default)
    try:
        value = float(value)
        return value if np.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def as_bool(row: pd.Series, name: str) -> bool:
    return str(row.get(name, "False")).lower() == "true"


def row_features(row: pd.Series) -> np.ndarray:
    stage = str(row.get("stage", "preflop"))
    stack = max(as_float(row, "stack_after_action", 1000.0) + as_float(row, "paid"), 0.0)
    pot = max(as_float(row, "pot_before_action", 0.0), 0.0)
    to_call = max(as_float(row, "to_call"), 0.0)
    return base.observation_vector({
        "stage": stage,
        "strength": as_float(row, "perceived_strength", as_float(row, "estimated_strength", 0.0)),
        "pot_odds": to_call / max(pot + to_call, 1.0),
        "pressure": to_call / max(stack + to_call, 1.0),
        "stack_ratio": stack / 1000.0,
        "pot_ratio": pot / max(stack + pot, 1.0),
        "opponent_aggression": as_float(row, "opponent_aggression_belief", 0.5),
        "opponent_bluff": (
            as_float(row, "opponent_bluff_belief", 0.5)
            if as_bool(row, "public_policy_observations") else 0.5
        ),
        "opponent_foldability": as_float(row, "opponent_foldability_belief", 0.5),
        "fatigue": as_float(row, "attention_fatigue", 0.0),
        "stop_loss_pressure": as_float(row, "stop_loss_pressure", 0.0),
        "regret_bias": 0.0,
        "tilt_level": as_float(row, "tilt_level", 0.0),
        "cooldown_level": as_float(row, "cooldown_level", 0.0),
        "opponent_allin_reputation": as_float(row, "opponent_allin_reputation", 0.08),
        "leader_gap_ratio": as_float(row, "leader_gap_ratio", 0.0),
        "revenge_pressure": as_float(row, "revenge_pressure", 0.0),
        "late_session_pressure": as_float(row, "late_session_pressure", 0.0),
        "high_confidence_win": as_bool(row, "high_confidence_win"),
    })


def load_data(actions_path: Path, financials_path: Path, max_rows: int):
    financials = pd.read_csv(financials_path)
    reward_map = {}
    session_level_data = {"session", "training", "player"}.issubset(financials.columns)
    game_level_data = {"game", "player"}.issubset(financials.columns)
    player_level_data = {"player", "net_income"}.issubset(financials.columns)
    if session_level_data:
        for row in financials.itertuples(index=False):
            key = (int(row.session), str(row.training), str(row.player))
            reward_map[key] = float(np.tanh(float(row.net_income) / 4000.0))
    elif game_level_data:
        # The standard continuous simulator has game-level financials rather
        # than train/evaluation session columns.
        for row in financials.itertuples(index=False):
            key = (int(row.game), str(row.player))
            reward_map[key] = float(np.tanh(float(row.net_income) / 4000.0))
    elif player_level_data:
        for row in financials.itertuples(index=False):
            key = str(row.player)
            reward_map[key] = float(np.tanh(float(row.net_income) / 4000.0))
    else:
        raise ValueError(
            "Financials must contain either session/training/player or game/player columns."
        )

    features, actions, personalities, rewards = [], [], [], []
    feature_columns = [
        "stage", "player", "action", "estimated_strength", "perceived_strength",
        "public_policy_observations",
        "stack_after_action", "pot_before_action", "paid", "to_call",
        "opponent_aggression_belief", "opponent_bluff_belief", "opponent_foldability_belief",
        "attention_fatigue", "stop_loss_pressure", "regret_bias", "tilt_level",
        "cooldown_level", "opponent_allin_reputation", "leader_gap_ratio", "revenge_pressure",
        "late_session_pressure", "high_confidence_win",
    ]
    action_columns = set(pd.read_csv(actions_path, nrows=0).columns)
    identity_columns = (
        ["session", "training"]
        if session_level_data
        else (["game"] if game_level_data else [])
    )
    required_columns = [
        column for column in feature_columns + identity_columns
        if column in action_columns
    ]
    for required in ["stage", "player", "action", *identity_columns]:
        if required not in required_columns:
            raise ValueError(f"Actions file is missing required column: {required}")

    for chunk in pd.read_csv(actions_path, usecols=required_columns, chunksize=25000):
        chunk = chunk[chunk["action"].isin(ACTION_TO_INDEX)]
        for _, row in chunk.iterrows():
            player = str(row["player"])
            if player not in {p.name for p in holdem.PLAYERS}:
                continue
            features.append(row_features(row))
            actions.append(ACTION_TO_INDEX[str(row["action"])])
            personalities.append(next(i for i, p in enumerate(holdem.PLAYERS) if p.name == player))
            if session_level_data:
                key = (int(row["session"]), str(row["training"]), player)
            elif game_level_data:
                key = (int(row["game"]), player)
            else:
                key = player
            rewards.append(reward_map.get(key, 0.0))
            if len(features) >= max_rows:
                break
        if len(features) >= max_rows:
            break
    return (
        torch.tensor(np.asarray(features), dtype=torch.float32),
        torch.tensor(actions, dtype=torch.long),
        torch.tensor(personalities, dtype=torch.long),
        torch.tensor(rewards, dtype=torch.float32),
    )


def stratified_split(personalities, actions, validation_ratio: float, seed: int):
    """Keep each personality/action combination represented in validation."""
    rng = np.random.default_rng(seed)
    labels = personalities.numpy() * len(base.ACTION_FAMILIES) + actions.numpy()
    train_indices = []
    validation_indices = []
    for label in np.unique(labels):
        group = np.flatnonzero(labels == label)
        rng.shuffle(group)
        n_validation = int(round(len(group) * validation_ratio))
        if len(group) > 1:
            n_validation = max(1, min(n_validation, len(group) - 1))
        else:
            n_validation = 0
        validation_indices.extend(group[:n_validation].tolist())
        train_indices.extend(group[n_validation:].tolist())
    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)
    return np.asarray(train_indices, dtype=int), np.asarray(validation_indices, dtype=int)


def run_epoch(
    model,
    optimizer,
    features,
    actions,
    personalities,
    rewards,
    indices,
    batch_size: int,
    training: bool,
):
    model.train(training)
    generator = np.random.default_rng(len(indices) + (1 if training else 17))
    ordered = np.asarray(indices, dtype=int).copy()
    if training:
        generator.shuffle(ordered)

    total_loss = 0.0
    total_correct = 0
    total_seen = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for start in range(0, len(ordered), batch_size):
            batch_indices = torch.as_tensor(ordered[start:start + batch_size], dtype=torch.long)
            batch_features = features[batch_indices]
            batch_actions = actions[batch_indices]
            batch_personalities = personalities[batch_indices]
            batch_rewards = rewards[batch_indices]
            hidden = model.encode_step(
                batch_features,
                torch.zeros(len(batch_indices), 128, dtype=batch_features.dtype),
            )
            loss = torch.zeros((), dtype=torch.float32)
            correct = 0
            seen = 0
            for personality_index in range(len(holdem.PLAYERS)):
                mask = batch_personalities == personality_index
                if not bool(mask.any()):
                    continue
                selected_hidden = hidden[mask]
                selected_actions = batch_actions[mask]
                context = selected_hidden + 0.15 * model.state_projection(
                    selected_hidden.new_tensor(cognitive.INITIAL_STATE).expand(len(selected_hidden), -1)
                )
                logits, _ = model.policy_value(context, personality_index)
                policy_loss = nn.CrossEntropyLoss()(logits, selected_actions)
                action_eye = torch.eye(
                    len(base.ACTION_FAMILIES), dtype=selected_hidden.dtype
                )[selected_actions]
                next_hidden = model.transition(
                    torch.cat([selected_hidden, action_eye], dim=-1), selected_hidden
                )
                consequence = model.consequence_head(next_hidden).squeeze(-1).tanh()
                consequence_loss = 0.10 * (
                    consequence - batch_rewards[mask]
                ).pow(2).mean()
                loss = loss + policy_loss + consequence_loss
                correct += int((logits.argmax(dim=-1) == selected_actions).sum().item())
                seen += int(mask.sum().item())

            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += float(loss.item()) * max(seen, 1)
            total_correct += correct
            total_seen += seen

    return (
        total_loss / max(total_seen, 1),
        total_correct / max(total_seen, 1),
    )


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    features, actions, personalities, rewards = load_data(
        Path(args.actions), Path(args.financials), args.max_rows
    )
    if len(features) == 0:
        raise RuntimeError("No usable action rows were found.")

    train_indices, validation_indices = stratified_split(
        personalities,
        actions,
        float(np.clip(args.validation_ratio, 0.05, 0.45)),
        args.seed,
    )
    if len(validation_indices) == 0:
        raise RuntimeError("Not enough rows for a validation split.")

    model = cognitive.CognitiveActorCritic(len(holdem.PLAYERS))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )
    n = len(features)

    metrics = []
    best_validation_accuracy = -1.0
    best_state = None
    stale_epochs = 0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(
            model, optimizer, features, actions, personalities, rewards,
            train_indices, args.batch_size, True,
        )
        validation_loss, validation_accuracy = run_epoch(
            model, optimizer, features, actions, personalities, rewards,
            validation_indices, args.batch_size, False,
        )
        scheduler.step(validation_accuracy)
        learning_rate = optimizer.param_groups[0]["lr"]
        metrics.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
                "learning_rate": learning_rate,
            }
        )
        print(
            f"epoch {epoch}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_accuracy={train_accuracy:.3f} "
            f"val_loss={validation_loss:.4f} val_accuracy={validation_accuracy:.3f} "
            f"lr={learning_rate:.2e}"
        )
        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            best_state = {
                key: value.detach().clone()
                for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"early stopping after {epoch} epochs")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    metrics_path = output.parent / "pretraining_metrics.csv"
    pd.DataFrame(metrics).to_csv(metrics_path, index=False)
    torch.save({
        "cognitive_version": cognitive.CHECKPOINT_VERSION,
        "model": model.state_dict(),
        "personality_names": [p.name for p in holdem.PLAYERS],
        "training_updates": 0,
        "pretraining_rows": n,
        "training_rows": len(train_indices),
        "validation_rows": len(validation_indices),
        "best_validation_accuracy": best_validation_accuracy,
    }, output)
    print(
        f"saved={output.resolve()} rows={n} "
        f"best_validation_accuracy={best_validation_accuracy:.3f}"
    )
    print(f"metrics={metrics_path.resolve()}")


if __name__ == "__main__":
    main()
