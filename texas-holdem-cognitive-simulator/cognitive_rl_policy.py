from __future__ import annotations

from collections import deque
from pathlib import Path
import warnings

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

import deep_rl_policy as base


CHECKPOINT_VERSION = 2
# Calibration is based only on outcomes a player actually experienced.
INITIAL_STATE = (0.0, 0.25, 0.0, 0.0, 0.15, 0.0)
ATTENTION_BUDGET = 16
EPISODIC_CAPACITY = 32
MEMORY_NOISE = 0.02


class CognitiveActorCritic(nn.Module):
    """Shared actor-critic with recurrent memory and latent action rollouts."""

    def __init__(self, n_personalities: int, observation_size: int = base.OBSERVATION_SIZE) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(observation_size, 128),
            nn.Tanh(),
        )
        self.memory = nn.GRUCell(128, 128)
        self.policy_heads = nn.ModuleList(
            [nn.Linear(128, len(base.ACTION_FAMILIES)) for _ in range(n_personalities)]
        )
        self.value_heads = nn.ModuleList([nn.Linear(128, 1) for _ in range(n_personalities)])
        # Predicts the consequence of an action in latent state space.
        self.transition = nn.GRUCell(128 + len(base.ACTION_FAMILIES), 128)
        self.consequence_head = nn.Linear(128, 1)
        self.long_term = nn.Embedding(n_personalities, 128)
        nn.init.zeros_(self.long_term.weight)
        self.attention = nn.Linear(observation_size + 128 + len(INITIAL_STATE), observation_size)
        self.state_projection = nn.Linear(len(INITIAL_STATE), 128, bias=False)
        self.planner = nn.Linear(128 + len(INITIAL_STATE) + len(base.ACTION_FAMILIES), 7)
        nn.init.zeros_(self.planner.weight)
        with torch.no_grad():
            self.planner.bias.copy_(torch.tensor([1.0, 0.5, 0.1, 0.1, 0.0, -0.2, -0.4]))

    def encode_step(self, observations: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        return self.attend(observations, hidden)[0]

    def attend(self, observations, hidden, state=None, noise=None):
        if state is None:
            state = observations.new_tensor(INITIAL_STATE).expand(len(observations), -1)
        scores = self.attention(torch.cat([observations, hidden, state], dim=-1))
        attention = torch.sigmoid(scores)
        budget = torch.zeros_like(scores).scatter_(
            -1, scores.topk(ATTENTION_BUDGET, dim=-1).indices, 1.0
        )
        # Soft weights within the limited set let the active cues be learned.
        strength = (0.90 + 0.10 * state[:, 5:6] - 0.10 * state[:, 2:3]).clamp(0.80, 1.0)
        gated = observations * (budget * (0.75 + 0.25 * attention)) * strength
        encoded = self.encoder(gated)
        updated = self.memory(encoded, hidden)
        if noise is not None:
            updated = updated + noise
        return updated, (attention * budget).sum(dim=-1) / ATTENTION_BUDGET, gated.detach()

    def policy_value(self, hidden: torch.Tensor, personality_index: int):
        context = hidden + self.long_term.weight[personality_index]
        logits = self.policy_heads[personality_index](context)
        value = self.value_heads[personality_index](context).squeeze(-1)
        return logits, value

    def rollout_values(
        self,
        hidden: torch.Tensor,
        personality_index: int,
        steps: int,
        repeats: int,
        legal_mask: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """Imagine short action sequences without changing the real game state."""
        result = hidden.new_zeros(1, len(base.ACTION_FAMILIES))
        if not steps or not repeats:
            return result
        indices = legal_mask[0].nonzero(as_tuple=True)[0]
        current = hidden.expand(len(indices) * repeats, -1)
        actions = indices.repeat_interleave(repeats)
        for depth in range(steps):
            if depth:
                logits, _ = self.policy_value(current, personality_index)
                # Future legality is not observed; use only the current action set.
                probs = logits.masked_fill(~legal_mask, -torch.inf).softmax(dim=-1)
                actions = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
            current = self.predict_next(current, actions)
        result[0, indices] = self.consequence_head(current).tanh().reshape(len(indices), repeats).mean(dim=-1)
        return result

    def predict_next(self, hidden, actions):
        one_hot = F.one_hot(actions, len(base.ACTION_FAMILIES)).to(hidden.dtype)
        return self.transition(torch.cat([hidden, one_hot], dim=-1), hidden)


class CognitiveSharedPersonalityPolicy:
    """Eight personality heads with memory, consequence prediction and rollouts."""

    def __init__(
        self,
        personality_names: list[str],
        learning_rate: float = 3e-4,
        prior_start: float = 0.70,
        prior_end: float = 0.20,
        prior_anneal_updates: int = 200,
        neural_scale_start: float = 0.35,
        neural_scale_end: float = 0.75,
        rollout_steps: int = 3,
        rollout_weight: float = 0.20,
        entropy_coefficient: float = 0.01,
        prior_anchor_start: float = 0.08,
        prior_anchor_end: float = 0.02,
        diversity_coefficient: float = 0.05,
        diversity_margin: float = 0.03,
        seed: int = 20261209,
    ) -> None:
        torch.manual_seed(seed)
        self.personality_names = list(personality_names)
        self.personality_indices = {name: i for i, name in enumerate(self.personality_names)}
        self.model = CognitiveActorCritic(len(self.personality_names))
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.prior_start = prior_start
        self.prior_end = prior_end
        self.prior_anneal_updates = max(1, prior_anneal_updates)
        self.neural_scale_start = neural_scale_start
        self.neural_scale_end = neural_scale_end
        if not 0 <= rollout_steps <= 4:
            raise ValueError("The maximum planning depth must be between 0 and 4.")
        self.rollout_steps = rollout_steps
        self.rollout_weight = rollout_weight
        self.entropy_coefficient = entropy_coefficient
        self.prior_anchor_start = prior_anchor_start
        self.prior_anchor_end = prior_anchor_end
        self.diversity_coefficient = diversity_coefficient
        self.diversity_margin = diversity_margin
        self.seed = seed
        self.generator = torch.Generator().manual_seed(seed)
        self.planning_cost = 0.01
        self.replay_decisions = 4
        self.replay_alternatives = 2
        self.training_updates = 0
        self.evaluation_mode = False
        self.trajectories = [[] for _ in self.personality_names]
        self.last_reports = {}
        self.begin_episode()

    def controller(self, personality_name: str):
        return CognitivePersonalityController(
            self, self.personality_indices[personality_name], personality_name
        )

    def begin_episode(self, seed: int | None = None) -> None:
        self.generator.manual_seed(self.seed if seed is None else seed)
        self.hidden_states = [torch.zeros(1, 128) for _ in self.personality_names]
        self.states = [INITIAL_STATE for _ in self.personality_names]
        self.episodes = [deque(maxlen=EPISODIC_CAPACITY) for _ in self.personality_names]
        self.last_reports = {}
        self.begin_hand()

    def begin_hand(self) -> None:
        """Start a hand-level learning segment while retaining session memory."""
        for trajectory in self.trajectories:
            trajectory.clear()
        self.pending_decisions = [None for _ in self.personality_names]

    def retrieve(self, personality_index, observation):
        bank = self.episodes[personality_index]
        result = observation.new_zeros(1, len(base.ACTION_FAMILIES))
        if not bank:
            return result
        cues, actions, outcomes = zip(*bank)
        similarities = F.cosine_similarity(torch.cat(cues), observation)
        top = similarities.topk(min(3, len(bank)))
        weights = top.values.softmax(dim=0)
        for index, weight in zip(top.indices.tolist(), weights):
            result[0, actions[index]] += weight * outcomes[index]
        return result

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
            base.observation_vector(features), dtype=torch.float32
        ).unsqueeze(0)
        previous_hidden = self.hidden_states[personality_index]
        state = observation.new_tensor([self.states[personality_index]])
        valence, arousal, fatigue, regret, error, attention = self.states[personality_index]
        noise_std = MEMORY_NOISE * (1.0 + 0.10 * fatigue + 0.10 * max(0.0, arousal - 0.8))
        noise = torch.randn(previous_hidden.shape, generator=self.generator) * noise_std
        hidden, focus, attended = self.model.attend(observation, previous_hidden, state, noise)
        pending = self.pending_decisions[personality_index]
        if pending is not None and not self.evaluation_mode:
            pending["actual_next"] = hidden.detach()
        self.hidden_states[personality_index] = hidden.detach()
        context = hidden + 0.15 * self.model.state_projection(state)
        neural_logits, value = self.model.policy_value(context, personality_index)
        base_values_tensor = torch.tensor(
            [float(base_values.get(family, -10.0)) for family in base.ACTION_FAMILIES],
            dtype=torch.float32,
        ).unsqueeze(0)
        prior = torch.tensor(
            [base.PERSONALITY_PRIORS.get(personality_name, [0.0] * 4)],
            dtype=torch.float32,
        )
        prior_weight, neural_scale = self.schedule()
        legal_mask = torch.tensor(
            [[family in legal_families for family in base.ACTION_FAMILIES]], dtype=torch.bool
        )
        options = [(0, 0), (1, 1), (2, 1), (2, 2), (3, 1), (3, 2), (4, 2)]
        allowed_plans = [i for i, (depth, _) in enumerate(options) if depth <= self.rollout_steps]
        plan_logits = self.model.planner(torch.cat([
            context, state, legal_mask.to(context.dtype),
        ], dim=-1))
        if len(legal_families) < 2 or self.rollout_weight == 0:
            allowed_plans = [0]
        plan_logits = plan_logits[:, allowed_plans]
        plan = Categorical(logits=plan_logits)
        plan_index = (
            plan_logits.argmax(dim=-1)
            if self.evaluation_mode
            else torch.multinomial(plan.probs, 1, generator=self.generator).flatten()
        )
        depth, repeats = options[allowed_plans[int(plan_index.item())]]
        retrieved = self.retrieve(personality_index, attended)
        with torch.no_grad():
            rollout_values = self.model.rollout_values(
                hidden, personality_index, depth, repeats, legal_mask, self.generator
            )
            first_steps = self.model.predict_next(
                hidden.expand(len(base.ACTION_FAMILIES), -1),
                torch.arange(len(base.ACTION_FAMILIES)),
            )
            forecast = self.model.consequence_head(first_steps).squeeze(-1).tanh()
        # Prediction calibration tempers trust, not the learned planning budget.
        trust = 1.0 / (1.0 + 2.0 * error)
        combined = (
            base_values_tensor
            + prior_weight * prior
            + neural_scale * neural_logits
            + 0.10 * retrieved
            + trust * self.rollout_weight * rollout_values
        )
        combined = combined.masked_fill(~legal_mask, -1e9)
        distribution = Categorical(logits=combined / max(float(temperature), 0.10))
        if self.evaluation_mode:
            action_tensor = torch.argmax(distribution.logits, dim=-1)
        else:
            action_tensor = torch.multinomial(distribution.probs, 1, generator=self.generator).flatten()
        action_index = int(action_tensor.item())
        action = base.ACTION_FAMILIES[action_index]
        log_probability = distribution.log_prob(action_tensor).squeeze(0)
        entropy = distribution.entropy().squeeze(0)
        decision = {
                "log_probability": log_probability,
                "value": value.squeeze(0),
                "entropy": entropy,
                "planning_logprob": plan.log_prob(plan_index).squeeze(0),
                "planning_entropy": plan.entropy().squeeze(0),
                "planning_cost": self.planning_cost * depth * repeats * len(legal_families),
                "neural_logits": neural_logits,
                "hidden": hidden,
                "action_index": action_index,
                "observation": attended,
                "forecast": forecast,
                "imagined": rollout_values[0],
                "legal": legal_mask[0],
                "depth": depth,
                "focus": float(focus.item()),
                "decision_id": int(features.get("_decision_id", -1)),
                "overridden": False,
            }
        self.trajectories[personality_index].append(decision)
        self.pending_decisions[personality_index] = decision
        info = {
            "deep_policy_used": 1.0,
            "deep_policy_personality_index": float(personality_index),
            "deep_policy_action": float(action_index),
            "deep_policy_value": float(value.item()),
            "deep_policy_logprob": float(log_probability.item()),
            "deep_policy_entropy": float(entropy.item()),
            "personality_prior_weight": prior_weight,
            "neural_correction_scale": neural_scale,
            "cognitive_memory_norm": float(hidden.norm().item()),
            "cognitive_rollout_value": float(rollout_values[0, action_index].item()),
            "cognitive_transition_prediction_used": float(depth > 0),
            "cognitive_planning_depth": depth,
            "cognitive_planning_repeats": repeats,
            "cognitive_planning_cost": decision["planning_cost"],
            "cognitive_prediction_error_ema": error,
            "cognitive_rollout_trust": trust,
            "cognitive_regret": regret,
            "cognitive_attention": attention,
            "cognitive_attention_strength": decision["focus"],
            "cognitive_fatigue": fatigue,
            "cognitive_valence": valence,
            "cognitive_arousal": arousal,
            "cognitive_memory_noise": noise_std,
            "cognitive_episodes_available": len(self.episodes[personality_index]),
        }
        return action, info

    def _update_trajectories(self, normalized_rewards: dict[int, float]):
        active = []
        for personality_index, trajectory in enumerate(self.trajectories):
            if not trajectory or personality_index not in normalized_rewards:
                continue
            reward = float(np.clip(normalized_rewards[personality_index], -1.0, 1.0))
            log_probs = torch.stack([item["log_probability"] for item in trajectory])
            values = torch.stack([item["value"] for item in trajectory])
            entropies = torch.stack([item["entropy"] for item in trajectory])
            logits = torch.cat([item["neural_logits"] for item in trajectory], dim=0)
            returns = torch.full_like(values, reward)
            advantages = returns - values.detach()
            effective = values.new_tensor([not item["overridden"] for item in trajectory])
            policy_loss = -(log_probs * advantages * effective).mean()
            plan_log_probs = torch.stack([item["planning_logprob"] for item in trajectory])
            plan_entropy = torch.stack([item["planning_entropy"] for item in trajectory]).mean()
            costs = values.new_tensor([item["planning_cost"] for item in trajectory])
            planning_loss = -(plan_log_probs * (advantages - costs) * effective).mean()
            planning_loss = planning_loss - self.entropy_coefficient * plan_entropy
            value_loss = 0.5 * (values - returns).pow(2).mean()
            predicted = self.model.predict_next(
                torch.cat([item["hidden"] for item in trajectory]),
                torch.tensor([item["action_index"] for item in trajectory]),
            )
            next_indices = [i for i, item in enumerate(trajectory) if "actual_next" in item]
            transition_loss = (
                F.smooth_l1_loss(predicted[next_indices], torch.cat([
                    trajectory[i]["actual_next"] for i in next_indices
                ]))
                if next_indices else values.new_zeros(())
            )
            observed = values.new_tensor([item["experienced_reward"] for item in trajectory])
            consequence_loss = F.smooth_l1_loss(
                self.model.consequence_head(predicted).squeeze(-1).tanh(), observed
            )
            entropy = entropies.mean()
            anchor_loss = base.prior_anchor_loss(
                logits, self.personality_names[personality_index]
            )
            loss = (
                policy_loss
                + planning_loss
                + value_loss
                + 0.25 * transition_loss
                + 0.10 * consequence_loss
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
                    transition_loss,
                    consequence_loss,
                    len(trajectory),
                )
            )
        if not active:
            return {}
        hidden_samples = torch.cat(
            [item["hidden"].detach() for trajectory in self.trajectories for item in trajectory],
            dim=0,
        )
        if len(hidden_samples) > 64:
            hidden_samples = hidden_samples[:: max(1, len(hidden_samples) // 64)][:64]
        diversity = base.personality_diversity_loss(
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
        for personality_index, reward, loss, policy_loss, value_loss, entropy, anchor_loss, transition_loss, consequence_loss, decisions in active:
            report = base.UpdateReport(
                loss=float(loss.item()),
                policy_loss=float(policy_loss.item()),
                value_loss=float(value_loss.item()),
                entropy=float(entropy.item()),
                reward=reward,
                decisions=decisions,
                prior_anchor_loss=float(anchor_loss.item()),
                diversity_loss=float(diversity.item()),
                transition_loss=float(transition_loss.item()),
                consequence_loss=float(consequence_loss.item()),
            )
            reports[personality_index] = report
            self.last_reports[personality_index] = report
        self.training_updates += 1
        return reports

    def finish_hand_rewards(self, normalized_rewards, actions=(), *, experienced_rewards=None):
        """Update affect from observed feedback even when policy weights are frozen."""
        experienced_rewards = normalized_rewards if experienced_rewards is None else experienced_rewards
        executed = {record["decision_id"]: record for record in actions}
        for index, trajectory in enumerate(self.trajectories):
            if not trajectory or index not in normalized_rewards:
                continue
            reward = float(experienced_rewards.get(index, normalized_rewards[index]))
            errors, regrets = [], []
            for item in trajectory:
                action = executed.get(item["decision_id"])
                if action and action.get("deep_policy_overridden"):
                    item["overridden"] = True
                    item["action_index"] = base.ACTION_FAMILIES.index(action["chosen_family"])
                item["experienced_reward"] = reward
                chosen = item["action_index"]
                chosen_forecast = (
                    item["imagined"][chosen]
                    if item["depth"] and not item["overridden"] else item["forecast"][chosen]
                )
                errors.append(abs(float(chosen_forecast) - reward))
                if item["depth"] and not item["overridden"]:
                    imagined = item["imagined"]
                    alternatives = item["legal"].clone()
                    alternatives[chosen] = False
                    if alternatives.any():
                        # Subjective regret: compare imagined alternatives, not revealed cards.
                        regrets.append(max(0.0, float(imagined[alternatives].max()) - reward))
                self.episodes[index].append((item["observation"], chosen, reward))
            valence, arousal, fatigue, regret, error, attention = self.states[index]
            surprise = float(np.mean(errors))
            regret_now = float(np.mean(regrets)) if regrets else 0.0
            extreme = abs(reward) > 0.95 and surprise > 0.8
            rate = 0.25 if extreme else 0.08
            self.states[index] = (
                (1 - rate) * valence + rate * reward,
                (1 - rate) * arousal + rate * min(1.0, surprise + regret_now),
                min(1.0, 0.995 * fatigue + min(len(trajectory), 8) * 0.003),
                0.88 * regret + 0.12 * regret_now,
                0.90 * error + 0.10 * surprise,
                0.90 * attention + 0.10 * float(np.mean([item["focus"] for item in trajectory])),
            )
        reports = {} if self.evaluation_mode else self._update_trajectories(normalized_rewards)
        self.begin_hand()
        return reports

    def finish_episodes(self, normalized_rewards: dict[int, float]):
        """Backward-compatible session finalizer for callers using old scripts."""
        if any(self.trajectories):
            self.finish_hand_rewards(normalized_rewards)
        return dict(self.last_reports)

    def personality_reward(self, personality_name: str, net_income: float, rebuy_count: int, final_chips: float):
        profile = base.PERSONALITY_REWARD_PROFILES.get(
            personality_name, {"net": 1.0, "rebuy": 0.18, "stack": 0.14}
        )
        net_component = np.sign(net_income) * np.log1p(abs(net_income) / 1000.0)
        rebuy_component = -np.log1p(max(rebuy_count, 0))
        stack_component = np.log1p(max(final_chips, 0.0) / 1000.0)
        combined = profile["net"] * net_component + profile["rebuy"] * rebuy_component + profile["stack"] * stack_component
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
        torch.save({
            "cognitive_version": CHECKPOINT_VERSION,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "personality_names": self.personality_names,
            "training_updates": self.training_updates,
            "rollout_steps": self.rollout_steps,
            "rollout_weight": self.rollout_weight,
        }, path)

    def load(self, path: str | Path) -> None:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if list(checkpoint["personality_names"]) != self.personality_names:
            raise ValueError("Checkpoint personality order does not match the current model.")
        if checkpoint.get("cognitive_version") != CHECKPOINT_VERSION:
            incompatible = self.model.load_state_dict(checkpoint["model"], strict=False)
            new_layers = ("long_term.", "attention.", "state_projection.", "planner.")
            if incompatible.unexpected_keys or any(
                not key.startswith(new_layers) for key in incompatible.missing_keys
            ):
                raise ValueError("Incompatible cognitive policy checkpoint.")
            warnings.warn(
                "Legacy checkpoint: new attention, long-term and planning layers are untrained. "
                "Re-run pretraining for the new long-term representations.", stacklevel=2,
            )
            return
        self.model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.training_updates = int(checkpoint.get("training_updates", 0))


class CognitivePersonalityController:
    def __init__(self, engine: CognitiveSharedPersonalityPolicy, personality_index: int, personality_name: str) -> None:
        self.engine = engine
        self.personality_index = personality_index
        self.personality_name = personality_name

    @property
    def evaluation_mode(self):
        return self.engine.evaluation_mode

    def choose(self, features, base_values, legal_families, temperature, deterministic=False):
        previous_mode = self.engine.evaluation_mode
        if deterministic:
            self.engine.evaluation_mode = True
        try:
            with torch.set_grad_enabled(not self.engine.evaluation_mode):
                return self.engine.choose(
                    self.personality_index, self.personality_name, features,
                    base_values, legal_families, temperature,
                )
        finally:
            self.engine.evaluation_mode = previous_mode
