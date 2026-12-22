# 门色 PPO 热启动训练代码

此目录保留 2026-12-05 热启动训练时使用的 Python 源码。结果和配置见 [36 组实验记录](../../results/tangram_ppo/2026-12-05-warm-start)。

## 运行所需的输入

- 从仓库根目录的 [requirements.txt](../../requirements.txt) 安装依赖，使用 Python 3.12。
- `keyfeas_out/tangram/` 下的钥匙特征和消息向量已随仓库提供，与 [输入文件 SHA-256](input_data_sha256.json) 一致。`ppo-final-20261204` 分支上的消息向量校验值不同，不要混用。
- 在 `initial_models/<组名>/` 放入第一阶段的 `model_final.pt` 和 `summary.json`。[初始权重清单](initial_weights_manifest.json) 列出每组文件的 SHA-256 和来源设备。Windows 训练的权重在 [raw/windows](../../raw)，Mac 训练的权重保存在 Mac 上。

## 热启动

在此目录执行：

```bash
python -B round5_warm_ppo.py runs_ppo_round5_warm --parallel 11
```

启动脚本会核对 36 份初始权重的 SHA-256，根据配置排队运行。每组追加 200 万步预算，每 5 万步写续跑检查点。热启动会加载模型权重，重新初始化优化器和新颖度模块，并在更新前按原有评估协议记录第 0 步。

`round4_ppo.py` 也保留了第一阶段的任务分配和参数。调用 `python -B round4_ppo.py mac runs_ppo_round4_doorcolor --parallel 11` 可以运行当时分给 Mac 的组，使用 `win` 则运行分给 Windows 的组。

## 种子 1、2、3 和 hard noise 的启动脚本

这些实验使用与本目录相同的 `langexp` 代码。每个脚本读取同目录的计划文件，只运行分给所选设备（`Mac` 或 `Windows`）的组。请在本目录执行：

| 实验 | 命令（Windows 部分） | 计划文件 |
|---|---|---|
| Seed 1，两阶段 | `python -B seed1_ppo_queue.py Windows . --parallel 8` | `ppo_seed1_run_plan.json` |
| Seed 2，第一阶段 | `python -B seed2_ppo_queue.py Windows . --parallel 8` | `ppo_seed2_run_plan.json` |
| Seed 2 hard noise，两阶段 | `python -B hard_noise_ppo_queue.py Windows runs_ppo_seed2_hard_noise_400w` | `hard_noise_ppo_plan.json` |
| Seed 3，两阶段 | `python -B seed3_ppo_queue.py Windows runs_ppo_seed3_full_400w` | `seed3_ppo_plan.json` |

`--parallel` 的值可按机器调整。Seed 3 中断后用 `seed3_ppo_resume.py` 加相同参数续跑。Seed 2 的热启动阶段在 Mac 上运行，对应脚本不在此目录。
