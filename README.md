# How Language Shapes Exploration and Learning（NYU 1016 课程项目）

作者：Yijia Xu、Liz Tan、Xinyang Wang。代码与实验负责：Ming。

研究问题：语言（1）作为**探索奖励**、（2）作为**状态表征**，是否比一般的新颖性奖励更有用？物体是否容易被描述（可命名性）会不会调节这种好处？
方法参考 Mu et al. 2022（NeurIPS，L-NovelD / L-AMIGo）与 Radulescu, Vong & Gureckis 2022（CogSci）。

## 环境

MiniGrid 风格网格世界，钥匙是 KiloGram 七巧板图形（Ji et al. 2022；选取人类描述最一致的 6 个：dog、human、crab、camel、mountains、house）。
指令指定目标钥匙，拿错或超时得 0；4 个动作（左、右、前进、拾取）。

| 阶段 | 布局 | 结果目录 |
|---|---|---|
| DoorKey 初版 | 6×6 DoorKey + 干扰物 | `results/doorkey/` |
| 单房间七巧板 | 6×6，2–3 把钥匙 | `results/tangram_single_room/`（7 动作旧版在 `_act7`） |
| 走廊 | 3 个 5×5 房间 | `results/tangram_corridor/`、`results/windows_runs/runs_tangram_kc_main/` |
| 四房间 + LSTM | 2×2 房间 S5，干扰物 0/2/6 | `results/windows_runs/runs_tangram_rooms_lstm_main/`、`results/mac/` |
| **复杂环境（当前重点）** | 2×2 房间 S7，6 干扰物，240 步，500k | `results/windows_runs/runs_tangram_complex/` |

## 智能体（共用 Double DQN，5 步回报，可选 LSTM，`langexp/tangram.py --agent ...`）

| 代号 | 内在奖励（NovelD 输入） | 额外状态输入 |
|---|---|---|
| A | 无 | 无 |
| B | 事件句子的 CLIP 文本向量（`--center-events` 为去均值版） | 无 |
| C | 无 | 场景短语 CLIP 向量平均 |
| Cp（C′） | 无 | 每条描述一个随机固定向量 |
| D | 同 B | 同 C |
| E | 状态 one-hot（格子 × 朝向），即 Mu et al. 2022 的非语言 NovelD 对照 | 无 |
| E2 | 事件编号 one-hot（与 B 同一套事件，不经语言） | 无 |
| BE | B + E（两路 NovelD 都加，即完整 L-NovelD） | 无 |

内在奖励 β=0.2，按每回合平均归一化（`--int-norm episode`），只在训练时加。描述难度操纵：在指令 CLIP 向量上加按 KiloGram 人类描述协方差拟合的高斯噪声（`--alpha`、`--noise-frac`）。

## 正式运行版本（2026-12-04，`final`）

这是正式实验使用的代码版本，以 Windows 上正在运行的文件为准（SHA-256：`langexp/tangram.py` `1d4f46a1…9caa`，`langexp/intrinsic.py` `d0813cc8…e295`）。相对上一版的改动：

1. **状态新颖度改用 NovelD 官方做法**（`--state-novelty official`，用于 E、BE）：7×7 局部观测 → 固定随机卷积编码器 → RND，L2 新颖度，按整张地图做本局首次访问（参照 tianjunz/NovelD 官方代码）。旧的 (x, y, 朝向) one-hot 版本仍可用 `--state-novelty pos`。
2. **语言 NovelD 去掉“拾取钥匙”事件**（`--no-pickup-event`，用于 B、BE）：只保留“看到”和“进入房间”类事件，避免语言奖励直接奖励拾取动作。
3. **捡错钥匙扣 0.1 分但不结束回合**（`--wrong-penalty 0.1`）：钥匙放回原处，回合继续。
4. **每局评分用外在回报 `ext_return`**（评估 CSV 中的 `ext_return` 列，已包含扣分），不再只看成功率。
5. 内在奖励按最近 20 局的平均值归一化（`--int-norm-window 20`），训练 1M 步，**每个条件 2 个种子**。

分工：Windows 跑 B、BE × 种子 0、1；Mac 跑 A、E（E 加 `--state-novelty official`）× 种子 0、1，参数相同。Windows 启动命令见 `scripts/final_windows/*.bat`（种子换成 1 即为另一个种子；复杂环境：2×2 房间 S7，6 个干扰物，240 步上限，4 个动作，LSTM）。结果跑完后再补到 `results/`。

## 上一版结果：复杂环境（单种子，seed 0，500k 步，旧代码）

![complex](results/figures/runs_tangram_complex.png)

| 智能体 | 最终成功率 | 最后 5 次评估均值 | 平均成功率（AUC） |
|---|---|---|---|
| A 无奖励 | 0.30 | 0.27 | 0.23 |
| B 语言 NovelD（去均值） | **0.44** | **0.40** | **0.30** |
| E 状态 NovelD | 0.34 | 0.34 | 0.29 |
| BE（B+E） | 0.26 | 0.26 | 0.23 |

只有 1 个种子；之前的实验显示种子间差异可达 0.5，所以以上差别都不能当作结论。全部 run 的汇总见 `results/windows_runs_summary.csv`，各阶段曲线见 `results/figures/`。

## 代码结构

```
langexp/
  tangram.py            七巧板环境 + 全部智能体（当前主程序）
  tangram_ppo.py        PPO 版本（12 月 4 日的版本，启动脚本为 scripts/round2_ppo.py；后续实验的代码快照在 experiments/）
  tangram_queue.py      多进程排队运行
  tangram_summarize.py  把一个 runs 目录汇总成 summary_all.csv
  tangram_results.py    合并 Windows/Mac 汇总
  env.py, train.py, vocab.py, precompute.py, batch.py, configs.py, models.py, intrinsic.py, summarize.py
                        早期 DoorKey 版本（见 docs/README_doorkey_stage.md）
keyfeas/
  tangram_keys.py       选 KiloGram 钥匙、算 CLIP 图像向量、拟合人类描述噪声
  tangram_lang.py       事件 / 场景短语的 CLIP 文本向量表（含 --desc-var 可变描述）
  key_nameability.py, radulescu_check.py, xkcd_counts.py, tangram_timeouts.py
analysis/
  b_vs_e2.py            B 与 E2 新颖度差异诊断（CLIP 各向异性）
  policy_fail.py        统计 DQN 最终策略的失败类型
  pairing_check.py, center_check.py  检查随机投影和去均值后的文本与图像配对
  plot_curves.py        生成 results/figures/ 与 results/windows_runs_summary.csv
results/                汇总 CSV、eval 曲线、每个 run 的 config.json / summary.json
```

## 运行

```bash
pip install -r requirements.txt   # Windows 上再装 CUDA 版 torch，见 docs/README_doorkey_stage.md
# 1) 预先计算 CLIP 向量（需要 KiloGram 数据放在 third_party/kilogram）
python keyfeas/tangram_keys.py
python keyfeas/tangram_lang.py
# 2) 训练，例如复杂环境下的 B：
python -m langexp.tangram --agent B --lang keyfeas_out/tangram/tangram_rooms_lang.npz \
  --layout rooms --room-size 7 --rows 2 --cols 2 --distractors 6 --max-steps 240 \
  --total-steps 500000 --eval-every 25000 --n-actions 4 --recurrent --seed 0 \
  --out runs_tangram_complex --center-events
# 3) 汇总
python -m langexp.tangram_summarize --runs runs_tangram_complex --out runs_tangram_complex/summary_all.csv
```

## 原始运行文件和未上传的内容

Windows 上的模型权重、检查点、训练日志和完整 runs 目录在 [raw/windows](raw)（约 350 MB，克隆仓库时会一并下载）。运行所需的 CLIP 向量在 `keyfeas_out/tangram/`，用仓库里的向量训练时可以跳过上面的第 1 步。

第三方数据（KiloGram、XKCD、Zettersten & Lupyan 颜色数据）没有放进仓库。Mac 上训练的权重和日志也不在仓库里。

## 与 Mu et al. 2022 原始实现的差别

完整的逐项对比在项目文档《本实验 L-NovelD 与 Mu et al. 2022 原版的差别》里（Claude 私有文档，需要时可导出成 Markdown 放进 `docs/`）。简要来说：

- 奖励结构一致：BE = 状态 NovelD + 语言 NovelD，两路各自独立的 RND；本实验另乘总系数 β=0.2，并对每路做每回合归一化。
- RL 算法：原文用 IMPALA；本实验用 Double DQN + 5 步回报 + LSTM（单机算力限制）。
- 语言来源与编码：原文是环境给出的 BabyAI 语法描述，经可训练的 GRU 编码；本实验用手写的事件句子，经冻结的 CLIP 文本编码器，并做去均值（All-but-the-top）。
- 状态新颖度：原文 RND 输入为局部视野图像；本实验 E 用 (x, y, 朝向) one-hot。
- 环境：原文为 KeyCorridor、ObstructedMaze 与 MiniHack 任务；本实验为自建的七巧板钥匙四房间任务，4 个动作。
