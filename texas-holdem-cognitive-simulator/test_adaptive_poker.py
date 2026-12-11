import unittest

import torch

import cognitive_rl_policy as cognitive
import deep_rl_policy as deep
import pretrain_cognitive_policy as pretrain
import simulate_texas_holdem_four_players as holdem
from train_deep_rl_all_personalities import PLAYER_NAMES, run_one_session


class AdaptivePokerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.engine = cognitive.CognitiveSharedPersonalityPolicy(PLAYER_NAMES)

    def test_private_strength_and_bluff_do_not_update_opponent_beliefs(self):
        memory = holdem.initialize_player_memory(len(PLAYER_NAMES))
        for player in memory:
            player["subjective_regret_only"] = True
        observer = memory[1]
        before = observer["bluffish"][0], observer["honest"][0], observer["aggressive"][0]
        holdem.observe_action(memory, 0, "raise", True, 0.25)
        holdem.observe_action(memory, 0, "raise", False, 0.90)
        self.assertEqual((observer["bluffish"][0], observer["honest"][0]), before[:2])
        self.assertEqual(observer["aggressive"][0], before[2] + 2)

    def test_standard_still_trains(self):
        engine = deep.SharedPersonalityPolicy(PLAYER_NAMES)
        _, actions, *_ = run_one_session(engine, 1, 42, training=True)
        self.assertGreater(engine.training_updates, 0)
        self.assertNotIn("cognitive_planning_depth", actions.columns)

    def test_error_does_not_impose_a_budget(self):
        self.engine.evaluation_mode = True
        features = {"stage": "preflop", "strength": 0.5}
        values = {"fold": 0.0, "continue": 0.1}
        for index, bias in ((0, 0), (1, 5)):
            with torch.no_grad():
                self.engine.model.planner.bias.fill_(-10)
                self.engine.model.planner.bias[bias] = 10
            self.engine.states[index] = (*cognitive.INITIAL_STATE[:4], 0.95, 0.0)
            _, info = self.engine.controller(PLAYER_NAMES[index]).choose(
                features, values, list(values), 0.2
            )
            self.assertEqual(info["cognitive_planning_depth"], 0 if index == 0 else 3)
            self.assertEqual(info["cognitive_planning_repeats"], 0 if index == 0 else 2)

    def test_learning_and_frozen_evaluation(self):
        before = self.engine.model.planner.weight.detach().clone()
        financial, _, *_ = run_one_session(self.engine, 1, 42, training=True)
        self.assertGreater(self.engine.training_updates, 0)
        self.assertFalse(torch.equal(before, self.engine.model.planner.weight))
        self.assertTrue(financial["consequence_loss"].dropna().gt(0).any())
        self.assertGreater(len(set(self.engine.states)), 1)
        before = {key: value.clone() for key, value in self.engine.model.state_dict().items()}
        run_one_session(self.engine, 1, 43, training=False)
        self.assertTrue(all(torch.equal(before[k], v) for k, v in self.engine.model.state_dict().items()))
        self.assertTrue(any(self.engine.episodes))

    def test_diagnostic_replay_cannot_change_real_play(self):
        self.engine.replay_decisions = 0
        without, original, *_ = run_one_session(self.engine, 1, 42, training=False)
        self.engine.replay_decisions = 4
        with_replay, replay, *_ = run_one_session(self.engine, 1, 42, training=False)
        self.assertTrue(without.equals(with_replay))
        columns = ["player", "stage", "action", "paid", "hole_cards", "community"]
        self.assertTrue(original[columns].equals(replay[columns]))
        self.assertGreater(replay["offline_replay_branches"].sum(), 0)

    def test_pretraining_updates_long_term_representations(self):
        features = torch.rand(32, deep.OBSERVATION_SIZE)
        personalities = torch.arange(32) % len(PLAYER_NAMES)
        actions = torch.arange(32) % len(deep.ACTION_FAMILIES)
        pretrain.run_epoch(
            self.engine.model, self.engine.optimizer, features, actions, personalities,
            torch.zeros(32), list(range(32)), 16, training=True,
        )
        self.assertTrue(self.engine.model.long_term.weight.detach().abs().sum(dim=-1).gt(0).all())


if __name__ == "__main__":
    unittest.main()
