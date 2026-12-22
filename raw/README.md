# Windows 原始运行文件

`windows/` 按本地 `1016proj` 文件夹的原有路径保存，文件内容未改动，所以配置和日志里会出现本机的绝对路径。整理好的结果在 [results](../results)，可运行的代码在 [langexp](../langexp) 和 [experiments](../experiments)。

- `runs*/`：DQN 各阶段的完整运行目录，含权重、检查点、每回合日志
- `ppo_*/`：PPO 各轮在 Windows 上的完整运行目录，含 `model_final.pt`、`train_episodes.csv`、`updates.csv` 和日志
- `keyfeas_out/`：钥匙筛选和不同噪声尺度的特征文件、图片
- `langexp/`、`keyfeas/`、`backup_pre_update3/`：代码旧备份，仅作历史记录

在 Mac 上训练的权重和日志不在这里。
