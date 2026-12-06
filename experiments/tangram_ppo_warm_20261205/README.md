# 门色 PPO 热启动训练代码

此目录保留 2026-12-05 热启动训练时使用的 Python 源码。结果和配置见 [36 组实验记录](../../results/tangram_ppo/2026-12-05-warm-start)。

## 运行所需的输入

- 从仓库根目录的 [requirements.txt](../../requirements.txt) 安装依赖，使用 Python 3.12。
- 在此目录下准备 `keyfeas_out/tangram/tangram_keys.npz` 和 `keyfeas_out/tangram/tangram_babyai_msgs.npz`。[输入文件 SHA-256](input_data_sha256.json) 可用于核对。消息向量也可从 [先前的 PPO 分支](https://github.com/Ming-QWQ/1016-language-exploration/tree/ppo-final-20261204/keyfeas_out/tangram) 获取。
- 在 `initial_models/<组名>/` 放入第一阶段的 `model_final.pt` 和 `summary.json`。[初始权重清单](initial_weights_manifest.json) 列出每组文件的 SHA-256 和来源设备。权重和特征数据保存在实验设备上。

## 热启动

在此目录执行：

```bash
python -B round5_warm_ppo.py runs_ppo_round5_warm --parallel 11
```

启动脚本会核对 36 份初始权重的 SHA-256，根据配置排队运行。每组追加 200 万步预算，每 5 万步写续跑检查点。热启动会加载模型权重，重新初始化优化器和新颖度模块，并在更新前按原有评估协议记录第 0 步。

`round4_ppo.py` 也保留了第一阶段的任务分配和参数。调用 `python -B round4_ppo.py mac runs_ppo_round4_doorcolor --parallel 11` 可以运行当时分给 Mac 的组，使用 `win` 则运行分给 Windows 的组。
