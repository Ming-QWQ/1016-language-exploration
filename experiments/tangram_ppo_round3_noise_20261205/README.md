# PPO 指令噪声 0.3 实验代码（无门色输入）

2026-12-05 在 Windows 上运行 A、B × 3、6 个干扰物时使用的源码快照，seed 0，噪声参数为 `alpha=0`、`noise_frac=0.3`。策略输入不含门色，早于[门色实验](../tangram_ppo_warm_20261205)。所需特征文件已放在 `keyfeas_out/tangram/`。

```bash
python -B round3_ppo.py runs_ppo_round3_noise A:3 B:3 A:6 B:6
```

以上四组依次运行。[结果](../../results/tangram_ppo/2026-12-05-round3-noise)
