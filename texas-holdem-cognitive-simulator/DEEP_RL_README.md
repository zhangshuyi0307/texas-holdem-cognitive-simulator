# 德州扑克深度强化学习第一阶段

这一版是混合模型：`allin_lover`（默认目标玩家）由一个 PyTorch actor-critic 神经网络学习对原人格规则的修正，另外七名玩家继续使用原来的认知规则。

## 运行

在 PowerShell 中执行：

```powershell
Set-Location "F:\sensorimotor_projects\04_texas_holdem_decision_task"
& "F:\miniforge3\envs\sensorimotor\python.exe" ".\train_deep_rl_one_agent.py" --train-hands 5000 --eval-hands 500
```

也可以改变学习对象：

```powershell
& "F:\miniforge3\envs\sensorimotor\python.exe" ".\train_deep_rl_one_agent.py" --target-player conservative_rational --train-hands 5000 --eval-hands 500
```

输出目录是 `outputs_deep_rl_one_agent`，包括：

- `deep_policy.pt`：神经网络和优化器状态；
- `training_metrics.csv`：训练过程每手牌的奖励；
- `evaluation_metrics.csv`：固定对手下的测试结果；
- `evaluation_actions.csv`：目标玩家测试阶段的动作；
- `deep_rl_summary.png`：训练奖励、测试奖励分布、动作比例和筹码曲线。

## 如何解释

这不是深度学习替代所有人格，而是“人格规则先验 + 神经网络修正”。第一阶段使用单手牌奖励，目标是验证神经网络接入和动作学习链路。之后再扩展到连续 300 局、买入和最终净收入奖励。

## 连续 300 阶段深度强化学习

连续版本使用现有的连续 300 阶段规则：前 290 个阶段剩 3 人，之后逐步收紧到最后一人；再买入、强制再买入和最终现金结算全部沿用原模拟器。

先做小规模验证：

```powershell
Set-Location "F:\sensorimotor_projects\04_texas_holdem_decision_task"
& "F:\miniforge3\envs\sensorimotor\python.exe" ".\train_deep_rl_continuous.py" --train-sessions 1 --eval-sessions 1 --games 3
```

正式第一轮：

```powershell
& "F:\miniforge3\envs\sensorimotor\python.exe" ".\train_deep_rl_continuous.py" --train-sessions 10 --eval-sessions 3 --games 300
```

连续版本输出到 `outputs_deep_rl_continuous`：

- `deep_policy_continuous.pt`：连续会话训练后的神经网络；
- `continuous_session_metrics.csv`：每个完整会话的最终筹码、总买入成本、净收入和再买入次数；
- `continuous_target_actions.csv`：目标人格的动作记录；
- `continuous_stack_traces.csv`：每个阶段的筹码和净收入轨迹；
- `continuous_rebuys.csv`：所有买入、拒绝买入和强制买入记录；
- `deep_rl_continuous_summary.png`：连续训练汇总图。

学习目标由两部分组成：最终净收入奖励，以及再买入次数惩罚。由于最终净收入本身已经扣除了买入成本，再买入惩罚采用较小权重，避免重复惩罚过度。

## 八个人格共同学习版本

八人格版本使用一个共享状态编码器和八个专属策略头：

```powershell
& "F:\miniforge3\envs\sensorimotor\python.exe" ".\train_deep_rl_all_personalities.py" --train-sessions 10 --eval-sessions 3 --games 300
```

每个人格仍然使用自己的规则先验和奖励权重，但先验是软偏置，会从 `0.70` 逐渐降到 `0.20`；神经网络修正强度从 `0.35` 逐渐增加到 `0.75`。普通版本和认知版本都在每手牌结束后用相同的真实手牌收益更新，八个人的损失先汇总，再统一更新共享骨干。

### 自适应预演版（v2）

- **长期表征**：预训练把每个人格的动作经验写入网络权重和人格嵌入；该表征保存在新 checkpoint 中。场内使用有界情节记忆（最多 32 条决策摘要，每次最多检索 3 条）和 GRU 工作记忆。新场次清空短期状态，不清空已学权重。预训练的准确率是模仿日志动作的准确率，不是胜率。
- **注意与状态起伏**：八人从相同的状态、注意预算（22 个特征最多保留 16 个）、记忆容量和基础工作记忆噪声（0.02）开始。注意有跨手惯性；疲劳随决策积累，情绪、唤醒与主观后悔根据经历平滑更新。极端且出乎意料的结果可触发较快的情绪变化。模型参数是实验设定，不是人类参数的实测值。
- **执行控制与预演**：规划头选择不预演或某个深度、次数组合。默认最大深度 3，每个候选动作抽样 1 或 2 条序列；每次模拟的状态转移成本为 0.01。真实结果监督后果预测，下一次同一手内的真实决策监督状态转移。预测误差更新信任权重，并作为规划输入；没有“误差一大就缩短预演”的阈值。灵感来自 [Jensen 等人的空间规划模型](https://www.nature.com/articles/s41593-024-01675-7)，并非原论文的扑克复现。
- **两种后悔**：玩家只比较事前想象的其他动作与真实收益，形成主观后悔；研究者另做同牌回放，固定分岔前的行动，改一个策略动作，之后由规则策略应对。回放是诊断，不是反事实真值，不把其收益或隐藏牌送回玩家。两个神经网络组均禁用旧的私有牌力、诈唬意图或赛后比较对对手信念的更新；玩家保留自己底牌和公开牌的粗略牌力判断，不枚举剩余牌或计算精确胜率。
- **奖励**：两组均逐手更新，使用同一套人格权重，把手牌筹码变化、买入代价和筹码变化的对数项纳入学习。最终净收入和补买次数单独统计，不把一个 300 局末尾的回报重复赋给每一步。

动作表中可按人格汇总 `cognitive_planning_depth`、`cognitive_planning_repeats`、`cognitive_prediction_error_ema`、`cognitive_rollout_trust`、`cognitive_regret` 和注意/情绪状态。 `offline_replay_branches` 和 `offline_replay_best_regret_chips` 是赛后诊断。设置 `--rollout-steps 0` 可以关闭认知组的预演以做消融；`--counterfactual-decisions 0` 只关闭诊断，不改变策略。默认每手最多诊断 4 个决策，每个最多 2 种替代动作。

当前版本另外加入三项防止人格趋同的机制：

1. **人格先验锚定损失**：策略头的输出会轻度靠近对应人格的先验分布。锚定权重从 `0.08` 逐渐降到 `0.02`，因此前期保留人格差异，后期仍允许经验改变策略。
2. **人格专属奖励权重**：每个人格分别使用 `net`、`rebuy` 和 `stack` 三个权重。最终净收入计算方式不因人格而异。
3. **策略多样性正则**：在相同内部状态下比较八个策略头的动作分布。只有当两个策略头过于相似时才产生惩罚，不强迫它们做出完全相反的动作。

相关参数可以在命令行调整：

```powershell
--prior-anchor-start 0.08
--prior-anchor-end 0.02
--diversity-weight 0.05
--diversity-margin 0.03
```

推荐的完整认知深度强化学习运行命令：

```powershell
& "F:\miniforge3\envs\sensorimotor\python.exe" ".\train_deep_rl_all_personalities.py" `
  --train-sessions 100 `
  --eval-sessions 100 `
  --games 300 `
  --cognitive `
  --rollout-steps 3 `
  --rollout-weight 0.20 `
  --prior-anchor-start 0.08 `
  --prior-anchor-end 0.02 `
  --diversity-weight 0.05 `
  --diversity-margin 0.03 `
  --output-dir ".\outputs_deep_rl_standard_rules_100x100"
```

结果表中的 `prior_anchor_loss`、`diversity_loss`、`transition_loss` 和 `consequence_loss` 可用于检查人格是否趋同，以及预测模块是否真的在学习。预测损失持续为零、异常大或各动作的 rollout 值几乎相同，都说明认知预测还没有发挥作用。

## 普通网络与认知版对照实验

如果需要同时运行两个版本，并自动计算统计量，使用对照脚本：

```powershell
Set-Location "F:\sensorimotor_projects\04_texas_holdem_decision_task"
$PY = "F:\miniforge3\envs\sensorimotor\python.exe"

& $PY ".\run_deep_rl_model_comparison.py" `
  --train-sessions 100 `
  --eval-sessions 100 `
  --games 300 `
  --seed 20261209 `
  --pretrained ".\outputs_deep_rl_adaptive_pretrain\pretrained_policy.pt" `
  --output-root ".\outputs_deep_rl_adaptive_comparison"
```

该脚本会使用相同的随机种子分别运行普通共享网络和认知版，结果分别保存在：

- `outputs_deep_rl_model_comparison\standard`
- `outputs_deep_rl_model_comparison\cognitive`

总目录还会生成：

- `evaluation_statistics_95ci.csv`：每个人格每个指标的均值、标准差、标准误、95% 置信区间、中位数、四分位数、最小值和最大值；
- `paired_net_income_statistics_95ci.csv`：认知版减普通版的配对净收入差异及 95% 置信区间；
- `combined_evaluation_financials.csv`：两个模型的测试会话合并数据；
- `model_comparison_95ci.png`：带 95% 置信区间误差线的比较图。

配对比较使用相同测试会话编号，优先回答“在相同随机种子下，认知版是否比普通版更好”。

配对相同种子不保证两组每手都发相同的牌，下注路径会改变后续随机数消耗。正式比较前请先生成 v2 预训练权重，使用独立目录保留旧权重：

```powershell
& $PY ".\pretrain_cognitive_policy.py" --actions ".\outputs_300_repetitions_standard_rules\texas_holdem_continuous_actions.csv" --financials ".\outputs_300_repetitions_standard_rules\texas_holdem_continuous_financials.csv" --output ".\outputs_deep_rl_adaptive_pretrain\pretrained_policy.pt"
```

旧认知 checkpoint 可加载兼容层做调试，但注意、规划和长期嵌入是新层。v2 预训练会学习长期嵌入，不会预先教会规划头何时预演，后者在强化学习阶段训练。普通组默认不加载认知 checkpoint，因此两组差异不能单独归因于预演；要隔离预演，比较相同 v2 初始化下的 `--rollout-steps 0` 与 `--rollout-steps 3`。

输出目录是 `outputs_deep_rl_all_personalities`：

- `shared_personality_policy.pt`：共享骨干和八个策略头；
- `personality_session_financials.csv`：每个人每个会话的最终筹码、净收入、买入和奖励；
- `all_personality_actions.csv`：八个人的动作记录；
- `all_personality_rebuys.csv`：八个人的再买入记录；
- `all_personalities_deep_rl_summary.png`：八人格比较图。
