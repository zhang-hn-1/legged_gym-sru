# Rotunbot Depth Paper-SRU Maze Baseline

## 1.版本信息

- 日期：2026-08-01
- 分支：`feature/rotunbot-paper-sru-maze-train`
- 任务：`rotunbot_target_paper_sru_maze_sru_reward_baseline`
- 环境：Isaac Gym Preview 4
- Python：3.8.20
- PyTorch：1.10.0+cu113
- GPU：NVIDIA vGPU 32GB

## 2.模型结构

当前baseline的数据流为：

```text
Rotunbot球形机器人
→Isaac Gym GPU深度图
→预训练深度编码器
→循环Paper-SRU
→PPO策略
→2维关节动作
```

当前Critic观测仍为5710维，其中包含3136维全零高度特征占位。
该结构用于保持已有Checkpoint兼容性，本轮未修改Critic维度。

## 3.Maze环境

固定场景：

```text
maze_easy_v0
```

固定出生点：

```text
(10.1,4.6,0.45)
```

固定目标点：

```text
(2.1,4.4)
```

初始航向根据出生点到目标点的方向计算。

几何检查结果：

```text
机器人半径：0.40m
起点到最近墙面距离：1.10m
球壳到墙面的净空：0.70m
出生点状态：GEOMETRICALLY_SAFE
```

固定出生点没有与Maze墙体发生几何重叠。

## 4.SRU奖励baseline

本轮采用官方SRU任务中的核心奖励形式：

```text
sru_goal_soft：0.25
sru_goal_tight：1.5
sru_action_rate_l1：-0.1
termination：-50
```

同时关闭原Rotunbot目标点任务中的以下奖励：

```text
close_to_target
to_target
time
away_to_target
```

该配置用于建立官方SRU奖励形式下的Maze对照实验。

## 5.训练记录

初始化Checkpoint：

```text
logs/rotunbot_depth_paper_sru/
Jul31_15-52-31_formal_seed3_1p5m_steps/
model_1500.pt
```

训练设置：

```text
环境数量：64
每轮每环境步数：64
继续训练轮数：1000
随机种子：3
```

训练输出目录：

```text
logs/rotunbot_depth_paper_sru_maze/
Aug01_16-55-19_maze_easy_v0_sru_reward_from_flat1500_64env_1000iter/
```

最终Checkpoint：

```text
model_2500.pt
```

Checkpoint、训练日志和视频文件不提交到Git仓库。

## 6.深度相机说明

当前baseline保留原有前视深度相机配置，并以固定相对位姿刚性连接至`base_link`。

该配置用于验证：

```text
深度输入
→深度编码
→Paper-SRU记忆
→PPO控制
```

当前相机属于仿真中的理想化刚性前视传感器模型。
真实机器人中的最终安装位置、支撑结构和稳定方式尚未确定。

单侧相机、顶部相机及虚拟稳定相机方案均未纳入本次baseline提交。

## 7.录像问题

首次Maze录像中，第三人称RGB画面被墙体遮挡，看起来类似机器人位于墙内。

几何检查已经确认出生点安全。
该问题主要来自录像脚本中的第三人称观察相机位置，不影响：

```text
机器人物理出生点
机器人深度相机输入
Paper-SRU策略
model_2500.pt
```

后续应建立独立的Maze录像脚本，将第三人称观察相机置于墙体上方，并保持机器人深度输入不变。

## 8.未完成事项

1.修正Maze第三人称录像视角并重新生成RGB与深度并排MP4。
2.统计`depth_meters`的最小值、最大值、均值和标准差。
3.评估`model_2500.pt`的成功率、碰撞率、路径长度和到达时间。
4.单独设计正式主模型的真实可安装深度相机结构。
5.后续将Critic从5710维零占位结构改为正式观测结构，并重新训练。
