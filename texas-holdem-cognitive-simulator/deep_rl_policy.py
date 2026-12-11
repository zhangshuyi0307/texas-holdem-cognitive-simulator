from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical


ACTION_FAMILIES = ["fold", "continue", "attack", "allin"]
OBSERVATION_SIZE = 22


def observation_vector(features: dict[str, float | str]) -> np.ndarray:
    """Convert the interpretable poker state into a fixed neural-network input."""
    stage = str(features.get("stage", "preflop"))
    values = [
        features.get("strength", 0.0),
        features.get("pot_odds", 0.0),
        features.get("pressure", 0.0),
        features.get("stack_ratio", 1.0),
        features.get("pot_ratio", 0.0),
        features.get("opponent_aggression", 0.5),
        features.get("opponent_bluff", 0.5),
        features.get("opponent_foldability", 0.5),
        features.get("fatigue", 0.0),
        features.get("stop_loss_pressure", 0.0),
        features.get("regret_bias", 0.0),
        features.get("tilt_level", 0.0),
        features.get("cooldown_level", 0.0),
        features.get("opponent_allin_reputation", 0.08),
        features.get("leader_gap_ratio", 0.0),
        features.get("revenge_pressure", 0.0),
        features.get("late_session_pressure", 0.0),
        float(features.get("high_confidence_win", False)),
        float(stage == "preflop"),
        float(stage == "flop"),
        float(stage == "turn"),
        float(stage == "river"),
    ]
    return np.asarray(values, dtype=np.float32)


class ActorCritic(nn.Module):
    def __init__(self, observation_size: int = OBSERVATION_SIZE) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(observation_size, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
        )
        self.policy_head = nn.Linear(128, len(ACTION_FAMILIES))
        self.value_head = nn.Linear(128, 1)

    def forward(self, observations: torch.Tensor):
        hidden = self.body(observations)
        return self.policy_head(hidden), self.value_head(hidden).squeeze(-1)


@dataclass
class UpdateReport:
    loss: float
    policy_loss: float
    value_loss: float
    entropy: float
    reward: float
    decisions: int
    prior_anchor_loss: float = 0.0
    diversity_loss: float = 0.0
    transition_loss: float = 0.0
    consequence_loss: float = 0.0


class DeepCorrectionPolicy:
    """A small actor-critic policy that learns corrections to rule-based values."""

    def __init__(
        self,
        learning_rate: float = 3e-4,
        correction_scale: float = 0.55,
        entropy_coefficient: float = 0.01,
        seed: int = 20261109,
    ) -> None:
        torch.manual_seed(seed)
        self.model = ActorCritic()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.correction_scale = correction_scale
        self.entropy_coefficient = entropy_coefficient
        self.trajectory: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.training_updates = 0
        self.evaluation_mode = False

    def begin_hand(self) -> None:
        self.trajectory.clear()

    def begin_episode(self) -> None:
        """Clear the trajectory at the start of one complete continuous session."""
        self.trajectory.clear()

    def choose(
        self,
        features: dict[str, float | str],
        base_values: dict[str, float],
        legal_families: list[str],
        temperature: float,
        deterministic: bool = False,
    ) -> tuple[str, dict[str, float]]:
        observation = torch.as_tensor(observation_vector(features), dtype=torch.float32).unsqueeze(0)
        neural_logits, value = self.model(observation)
        base = torch.tensor(
            [float(base_values.get(family, -10.0)) for family in ACTION_FAMILIES],
            dtype=torch.float32,
        ).unsqueeze(0)
        legal_mask = torch.tensor(
            [family in legal_families for family in ACTION_FAMILIES],
            dtype=torch.bool,
        ).unsqueeze(0)
        combined_logits = base + self.correction_scale * neural_logits
        combined_logits = combined_logits.masked_fill(~legal_mask, -1e9)
        distribution = Categorical(logits=combined_logits / max(float(temperature), 0.10))
        action_tensor = torch.argmax(distribution.logits, dim=-1) if deterministic else distribution.sample()
        action_index = int(action_tensor.item())
        action = ACTION_FAMILIES[action_index]
        log_probability = distribution.log_prob(action_tensor).squeeze(0)
        entropy = distribution.entropy().squeeze(0)
        if not deterministic:
            self.trajectory.append((log_probability, value.squeeze(0), entropy))
        info = {
            "deep_policy_used": 1.0,
            "deep_policy_action": float(action_index),
            "deep_policy_value": float(value.item()),
            "deep_policy_logprob": float(log_probability.item()),
            "deep_policy_entropy": float(entropy.item()),
        }
        return action, info

    def finish_hand(self, raw_reward: float) -> UpdateReport | None:
        if not self.trajectory:
            return None
        reward = float(np.tanh(np.clip(raw_reward / 1000.0, -3.0, 3.0)))
        log_probs = torch.stack([item[0] for item in self.trajectory])
        values = torch.stack([item[1] for item in self.trajectory])
        entropies = torch.stack([item[2] for item in self.trajectory])
        returns = torch.full_like(values, reward)
        advantages = returns - values.detach()
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-6)
        policy_loss = -(log_probs * advantages).mean()
        value_loss = 0.5 * (values - returns).pow(2).mean()
        entropy = entropies.mean()
        loss = policy_loss + value_loss - self.entropy_coefficient * entropy
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        report = UpdateReport(
            loss=float(loss.item()),
            policy_loss=float(policy_loss.item()),
            value_loss=float(value_loss.item()),
            entropy=float(entropy.item()),
            reward=reward,
            decisions=len(self.trajectory),
        )
        self.training_updates += 1
        self.trajectory.clear()
        return report

    def finish_episode(self, normalized_reward: float) -> UpdateReport | None:
        """Update once using the final objective of a complete 300-stage session."""
        if not self.trajectory:
            return None
        reward = float(np.clip(normalized_reward, -1.0, 1.0))
        log_probs = torch.stack([item[0] for item in self.trajectory])
        values = torch.stack([item[1] for item in self.trajectory])
        entropies = torch.stack([item[2] for item in self.trajectory])
        returns = torch.full_like(values, reward)
        advantages = returns - values.detach()
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-6)
        policy_loss = -(log_probs * advantages).mean()
        value_loss = 0.5 * (values - returns).pow(2).mean()
        entropy = entropies.mean()
        loss = policy_loss + value_loss - self.entropy_coefficient * entropy
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        report = UpdateReport(
            loss=float(loss.item()),
            policy_loss=float(policy_loss.item()),
            value_loss=float(value_loss.item()),
            entropy=float(entropy.item()),
            reward=reward,
            decisions=len(self.trajectory),
        )
        self.training_updates += 1
        self.trajectory.clear()
        return report

    def clear_hand(self) -> None:
        self.trajectory.clear()

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "training_updates": self.training_updates,
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.training_updates = int(checkpoint.get("training_updates", 0))


# Small, deliberately soft priors. The existing rule-based values remain the
# main personality signal; these values only nudge the neural policy early in
# training and are annealed down over time.
PERSONALITY_PRIORS = {
    "conservative_rational": [0.22, 0.14, -0.08, -0.20],
    "tight_aggressive": [0.08, -0.04, 0.22, 0.08],
    "allin_lover": [-0.08, 0.00, 0.10, 0.28],
    "bluffer": [-0.10, 0.00, 0.22, 0.07],
    "calling_station": [-0.12, 0.24, -0.10, -0.15],
    "loose_aggressive": [-0.12, 0.05, 0.28, 0.15],
    "loss_gain_sensitive": [0.16, 0.12, 0.06, -0.04],
    "impulsive_aggressive": [-0.14, 0.00, 0.22, 0.22],
}


# Reward differences are intentionally moderate. Net income stays primary;
# the other terms express each personality's tolerance for rebuying and risk.
PERSONALITY_REWARD_PROFILES = {
    "conservative_rational": {"net": 1.10, "rebuy": 0.34, "stack": 0.18},
    "tight_aggressive": {"net": 1.05, "rebuy": 0.27, "stack": 0.18},
    "allin_lover": {"net": 0.95, "rebuy": 0.08, "stack": 0.12},
    "bluffer": {"net": 1.00, "rebuy": 0.16, "stack": 0.14},
    "calling_station": {"net": 0.95, "rebuy": 0.12, "stack": 0.12},
    "loose_aggressive": {"net": 0.98, "rebuy": 0.10, "stack": 0.12},
    "loss_gain_sensitive": {"net": 1.12, "rebuy": 0.32, "stack": 0.18},
    "impulsive_aggressive": {"net": 0.90, "rebuy": 0.07, "stack": 0.10},
}


def prior_anchor_loss(logits: torch.Tensor, personality_name: str) -> torch.Tensor:
    """Keep each head softly aligned with its personality prior."""
    prior = torch.as_tensor(
        PERSONALITY_PRIORS.get(personality_name, [0.0] * len(ACTION_FAMILIES)),
        dtype=logits.dtype,
        device=logits.device,
    )
    target = torch.softmax(prior, dim=-1).expand_as(logits)
    return F.kl_div(
        torch.log_softmax(logits, dim=-1),
        target,
        reduction="batchmean",
    )


def personality_diversity_loss(
    model: nn.Module,
    hidden_states: torch.Tensor,
    n_personalities: int,
    margin: float = 0.03,
) -> torch.Tensor:
    """Penalize policy heads only when their action distributions are too similar."""
    if n_personalities < 2 or hidden_states.numel() == 0:
        return hidden_states.new_zeros(())

    probabilities = [
        torch.softmax(model.policy_heads[index](hidden_states), dim=-1)
        for index in range(n_personalities)
    ]
    losses = []
    for left in range(n_personalities):
        for right in range(left + 1, n_personalities):
            p = probabilities[left].clamp_min(1e-7)
            q = probabilities[right].clamp_min(1e-7)
            midpoint = ((p + q) / 2.0).clamp_min(1e-7)
            js = 0.5 * (
                (p * (p.log() - midpoint.log())).sum(dim=-1)
                + (q * (q.log() - midpoint.log())).sum(dim=-1)
            )
            losses.append(F.relu(margin - js).pow(2).mean())
    return torch.stack(losses).mean()


class SharedPersonalityActorCritic(nn.Module):
    """Shared state encoder with one policy/value head per personality."""

    def __init__(self, n_personalities: int, observation_size: int = OBSERVATION_SIZE) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(observation_size, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
        )
        self.policy_heads = nn.ModuleList(
            [nn.Linear(128, len(ACTION_FAMILIES)) for _ in range(n_personalities)]
        )
        self.value_heads = nn.ModuleList([nn.Linear(128, 1) for _ in range(n_personalities)])

    def forward(self, observations: torch.Tensor, personality_index: int):
        hidden = self.body(observations)
        logits = self.policy_heads[personality_index](hidden)
        value = self.value_heads[personality_index](hidden).squeeze(-1)
        return logits, value


class SharedPersonalityPolicy:
    """Eight personality controllers sharing a learned representation."""

    def __init__(
        self,
        personality_names: list[str],
        learning_rate: float = 3e-4,
        prior_start: float = 0.70,
        prior_end: float = 0.20,
        prior_anneal_updates: int = 200,
        neural_scale_start: float = 0.35,
        neural_scale_end: float = 0.75,
        entropy_coefficient: float = 0.01,
        prior_anchor_start: float = 0.08,
        prior_anchor_end: float = 0.02,
        diversity_coefficient: float = 0.05,
        diversity_margin: float = 0.03,
        seed: int = 20261209,
    ) -> None:
        torch.manual_seed(seed)
        self.personality_names = list(personality_names)
        self.personality_indices = {
            name: index for index, name in enumerate(self.personality_names)
        }
        self.model = SharedPersonalityActorCritic(len(self.personality_names))
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.prior_start = prior_start
        self.prior_end = prior_end
        self.prior_anneal_updates = max(1, prior_anneal_updates)
        self.neural_scale_start = neural_scale_start
        self.neural_scale_end = neural_scale_end
        self.entropy_coefficient = entropy_coefficient
        self.prior_anchor_start = prior_anchor_start
        self.prior_anchor_end = prior_anchor_end
        self.diversity_coefficient = diversity_coefficient
        self.diversity_margin = diversity_margin
        self.training_updates = 0
        self.evaluation_mode = False
        self.trajectories = [[] for _ in self.personality_names]
        self.last_reports = {}

    def controller(self, personality_name: str):
        return PersonalityController(self, self.personality_indices[personality_name], personality_name)

    def begin_episode(self) -> None:
        for trajectory in self.trajectories:
            trajectory.clear()
        self.last_reports = {}

    def begin_hand(self) -> None:
        """Keep the standard model's hand-level update interface aligned."""
        return None

    def schedule(self) -> tuple[float, float]:
        progress = min(1.0, self.training_updates / self.prior_anneal_updates)
        prior_weight = self.prior_start + (self.prior_end - self.prior_start) * progress
        neural_scale = self.neural_scale_start + (self.neural_scale_end - self.neural_scale_start) * progress
        return float(prior_weight), float(neural_scale)

    def prior_anchor_coefficient(self) -> float:
        progress = min(1.0, self.training_updates / self.prior_anneal_updates)
        return float(
            self.prior_anchor_start
            + (self.prior_anchor_end - self.prior_anchor_start) * progress
        )

    def choose(
        self,
        personality_index: int,
        personality_name: str,
        features: dict[str, float | str],
        base_values: dict[str, float],
        legal_families: list[str],
        temperature: float,
    ) -> tuple[str, dict[str, float]]:
        observation = torch.as_tensor(
            observation_vector(features), dtype=torch.float32
        ).unsqueeze(0)
        hidden = self.model.body(observation)
        neural_logits = self.model.policy_heads[personality_index](hidden)
        value = self.model.value_heads[personality_index](hidden).squeeze(-1)
        base = torch.tensor(
            [float(base_values.get(family, -10.0)) for family in ACTION_FAMILIES],
            dtype=torch.float32,
        ).unsqueeze(0)
        prior = torch.tensor(
            [PERSONALITY_PRIORS.get(personality_name, [0.0] * 4)],
            dtype=torch.float32,
        )
        prior_weight, neural_scale = self.schedule()
        combined_logits = base + prior_weight * prior + neural_scale * neural_logits
        legal_mask = torch.tensor(
            [[family in legal_families for family in ACTION_FAMILIES]], dtype=torch.bool
        )
        combined_logits = combined_logits.masked_fill(~legal_mask, -1e9)
        distribution = Categorical(logits=combined_logits / max(float(temperature), 0.10))
        if self.evaluation_mode:
            action_tensor = torch.argmax(distribution.logits, dim=-1)
        else:
            action_tensor = distribution.sample()
        action_index = int(action_tensor.item())
        action = ACTION_FAMILIES[action_index]
        log_probability = distribution.log_prob(action_tensor).squeeze(0)
        entropy = distribution.entropy().squeeze(0)
        if not self.evaluation_mode:
            self.trajectories[personality_index].append(
                (
                    log_probability,
                    value.squeeze(0),
                    entropy,
                    neural_logits,
                    hidden.detach(),
                )
            )
        info = {
            "deep_policy_used": 1.0,
            "deep_policy_personality_index": float(personality_index),
            "deep_policy_action": float(action_index),
            "deep_policy_value": float(value.item()),
            "deep_policy_logprob": float(log_probability.item()),
            "deep_policy_entropy": float(entropy.item()),
            "personality_prior_weight": prior_weight,
            "neural_correction_scale": neural_scale,
        }
        return action, info

    def finish_episode(self, personality_index: int, normalized_reward: float) -> UpdateReport | None:
        trajectory = self.trajectories[personality_index]
        if not trajectory:
            return None
        reward = float(np.clip(normalized_reward, -1.0, 1.0))
        log_probs = torch.stack([item[0] for item in trajectory])
        values = torch.stack([item[1] for item in trajectory])
        entropies = torch.stack([item[2] for item in trajectory])
        logits = torch.cat([item[3] for item in trajectory], dim=0)
        returns = torch.full_like(values, reward)
        advantages = returns - values.detach()
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-6)
        policy_loss = -(log_probs * advantages).mean()
        value_loss = 0.5 * (values - returns).pow(2).mean()
        entropy = entropies.mean()
        anchor_loss = prior_anchor_loss(logits, self.personality_names[personality_index])
        loss = (
            policy_loss
            + value_loss
            + self.prior_anchor_coefficient() * anchor_loss
            - self.entropy_coefficient * entropy
        )
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        report = UpdateReport(
            loss=float(loss.item()),
            policy_loss=float(policy_loss.item()),
            value_loss=float(value_loss.item()),
            entropy=float(entropy.item()),
            reward=reward,
            decisions=len(trajectory),
            prior_anchor_loss=float(anchor_loss.item()),
        )
        self.last_reports[personality_index] = report
        self.training_updates += 1
        trajectory.clear()
        return report

    def finish_episodes(self, normalized_rewards: dict[int, float]) -> dict[int, UpdateReport]:
        """Aggregate all personality losses before one shared-backbone update."""
        active = []
        for personality_index, trajectory in enumerate(self.trajectories):
            if not trajectory or personality_index not in normalized_rewards:
                continue
            reward = float(np.clip(normalized_rewards[personality_index], -1.0, 1.0))
            log_probs = torch.stack([item[0] for item in trajectory])
            values = torch.stack([item[1] for item in trajectory])
            entropies = torch.stack([item[2] for item in trajectory])
            logits = torch.cat([item[3] for item in trajectory], dim=0)
            returns = torch.full_like(values, reward)
            advantages = returns - values.detach()
            if len(advantages) > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-6)
            policy_loss = -(log_probs * advantages).mean()
            value_loss = 0.5 * (values - returns).pow(2).mean()
            entropy = entropies.mean()
            anchor_loss = prior_anchor_loss(logits, self.personality_names[personality_index])
            loss = (
                policy_loss
                + value_loss
                + self.prior_anchor_coefficient() * anchor_loss
                - self.entropy_coefficient * entropy
            )
            active.append(
                (
                    personality_index,
                    reward,
                    loss,
                    policy_loss,
                    value_loss,
                    entropy,
                    anchor_loss,
                    len(trajectory),
                )
            )
        if not active:
            return dict(self.last_reports)
        hidden_samples = torch.cat(
            [item[4] for _, trajectory in enumerate(self.trajectories) if trajectory for item in trajectory],
            dim=0,
        )
        if len(hidden_samples) > 64:
            hidden_samples = hidden_samples[:: max(1, len(hidden_samples) // 64)][:64]
        diversity = personality_diversity_loss(
            self.model,
            hidden_samples,
            len(self.personality_names),
            self.diversity_margin,
        )
        total_loss = sum(item[2] for item in active) / len(active)
        total_loss = total_loss + self.diversity_coefficient * diversity
        self.optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        reports = {}
        for personality_index, reward, loss, policy_loss, value_loss, entropy, anchor_loss, decisions in active:
            report = UpdateReport(
                loss=float(loss.item()),
                policy_loss=float(policy_loss.item()),
                value_loss=float(value_loss.item()),
                entropy=float(entropy.item()),
                reward=reward,
                decisions=decisions,
                prior_anchor_loss=float(anchor_loss.item()),
                diversity_loss=float(diversity.item()),
            )
            reports[personality_index] = report
            self.last_reports[personality_index] = report
            self.trajectories[personality_index].clear()
        self.training_updates += 1
        return reports

    def finish_hand_rewards(self, normalized_rewards: dict[int, float]) -> dict[int, UpdateReport]:
        """Use the same hand-level reward schedule as the cognitive model."""
        return self.finish_episodes(normalized_rewards)

    def personality_reward(
        self,
        personality_name: str,
        net_income: float,
        rebuy_count: int,
        final_chips: float,
    ) -> dict[str, float]:
        profile = PERSONALITY_REWARD_PROFILES.get(
            personality_name, {"net": 1.0, "rebuy": 0.18, "stack": 0.14}
        )
        net_component = np.sign(net_income) * np.log1p(abs(net_income) / 1000.0)
        rebuy_component = -np.log1p(max(rebuy_count, 0))
        stack_component = np.log1p(max(final_chips, 0.0) / 1000.0)
        combined = (
            profile["net"] * net_component
            + profile["rebuy"] * rebuy_component
            + profile["stack"] * stack_component
        )
        normalized = float(np.tanh(np.clip(combined / 4.0, -3.0, 3.0)))
        return {
            "net_reward_component": float(net_component),
            "rebuy_reward_component": float(rebuy_component),
            "stack_reward_component": float(stack_component),
            "learning_reward": normalized,
            "reward_weight_net": profile["net"],
            "reward_weight_rebuy": profile["rebuy"],
            "reward_weight_stack": profile["stack"],
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "personality_names": self.personality_names,
                "training_updates": self.training_updates,
            },
            path,
        )


class PersonalityController:
    def __init__(self, engine: SharedPersonalityPolicy, personality_index: int, personality_name: str) -> None:
        self.engine = engine
        self.personality_index = personality_index
        self.personality_name = personality_name

    def choose(self, features, base_values, legal_families, temperature, deterministic=False):
        previous_mode = self.engine.evaluation_mode
        if deterministic:
            self.engine.evaluation_mode = True
        result = self.engine.choose(
            self.personality_index,
            self.personality_name,
            features,
            base_values,
            legal_families,
            temperature,
        )
        self.engine.evaluation_mode = previous_mode
        return result

    def finish_episode(self, normalized_reward: float) -> UpdateReport | None:
        return self.engine.finish_episode(self.personality_index, normalized_reward)
