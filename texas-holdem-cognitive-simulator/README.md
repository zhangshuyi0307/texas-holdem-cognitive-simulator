# Texas Hold'em Cognitive Simulator

An exploratory Python simulation of decision-making in Texas Hold'em, combining rule-based player profiles with optional neural reinforcement-learning policies.

## Features

- Configurable player profiles and simulated poker decisions.
- Repeated games and continuous sessions with rebuy and financial summaries.
- Behavioral action logs and visualizations.
- PyTorch actor-critic experiments: one learning player, continuous sessions, and a shared encoder with separate policy heads for eight player profiles.
- Adaptive planning with finite attention, memory, prediction feedback and subjective regret. Same-deal retrospective replay is diagnostic only.

The cognitive rules and player profiles are modeling assumptions. This repository does not establish that they reproduce human behavior, and neural policies are not claimed to be optimal poker strategies.

## Setup

Use Python 3.11 or a compatible newer version.

```sh
python -m pip install -r requirements.txt
```

## Small example

```sh
python train_deep_rl_one_agent.py --train-hands 10 --eval-hands 5 --output-dir outputs_smoke
```

This checks the training and output pipeline; it is not enough training for a meaningful performance claim.

## Longer experiments

```sh
python train_deep_rl_one_agent.py --train-hands 5000 --eval-hands 500
python train_deep_rl_continuous.py --train-sessions 1 --eval-sessions 1 --games 3
python train_deep_rl_all_personalities.py --train-sessions 1 --eval-sessions 1 --games 3
```

Long continuous runs can take substantial time. Review script defaults before running them.

## Standard versus adaptive cognitive policy

From this directory, generate demonstration logs, pretrain the cognitive policy, and compare both policies:

```sh
python simulate_texas_holdem_300_repetitions.py
python pretrain_cognitive_policy.py --actions outputs_300_repetitions_standard_rules/texas_holdem_continuous_actions.csv --financials outputs_300_repetitions_standard_rules/texas_holdem_continuous_financials.csv --output outputs_adaptive_pretrain/pretrained_policy.pt
python -u run_deep_rl_model_comparison.py --train-sessions 100 --eval-sessions 100 --games 300 --pretrained outputs_adaptive_pretrain/pretrained_policy.pt --counterfactual-decisions 0 --output-root outputs_adaptive_comparison
```

Close the simulator's plot windows when it finishes. Disabling counterfactual diagnostics does not disable the agent's own planning. The comparison writes evaluation and paired net-income summaries with 95% confidence intervals. Matching session seeds does not guarantee identical card sequences after policies diverge. The standard policy does not load the cognitive pretraining checkpoint, so the comparison measures the combined setup, not the isolated effect of planning.

Run the focused tests with `python -m unittest -v test_adaptive_poker`. See the [experiment notes](DEEP_RL_README.md) and [rules audit](RULE_AUDIT.md) for details.

## Source files

| File | Purpose |
| --- | --- |
| simulate_texas_holdem_four_players.py | Core simulator; legacy filename retained |
| simulate_texas_holdem_300_repetitions.py | Repeated and continuous game simulation |
| simulate_texas_holdem_learning_session.py | Learning-session simulation |
| run_texas_holdem_multi_sessions.py | Multiple simulation sessions |
| deep_rl_policy.py | Neural policy implementation |
| train_deep_rl_one_agent.py | Single-player policy training |
| train_deep_rl_continuous.py | Continuous-session policy training |
| train_deep_rl_all_personalities.py | Multi-profile policy training |
| cognitive_rl_policy.py | Adaptive planning and cognitive state |
| pretrain_cognitive_policy.py | Cognitive policy initialization from simulated actions |
| run_deep_rl_model_comparison.py | Standard and cognitive comparison with confidence intervals |

Outputs include CSV logs, plots and, for neural training, model checkpoints. Generated outputs and checkpoints are excluded from version control. Random seeds are configurable in training scripts.
