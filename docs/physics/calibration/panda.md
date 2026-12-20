# Panda 机械臂与夹爪

`Libero(suite, index, hardware_control=True)` 和 `emb.suite_tasks.make("Lift", hardware_control=True)` 在 reset 后接入 [同一层执行器控制](../../../emb/panda_control.py)。原版默认值、LIBERO 原有 reference 模式均保留。可以单独指定 `physics="reference"` 改变 LIBERO 场景物理。硬件模式与旧 reference 控制、contact_guard、light_grasp 互斥。RoboCasa 的 PandaOmron 共用这个模块，底盘独立。Wipe、TwoArmPegInHole 没有可驱动夹指，只处理臂。

## 依据与假设

* [Franka FCI 的 Panda / FER 参数表](https://frankarobotics.github.io/docs/robot_specifications.html)列出 J1–4 与 J5–7 的扭矩上限 87 和 12 N·m，速度上限 2.175 和 2.61 rad/s，扭矩变化率 1000 N·m/s。MuJoCo 每个积分步限制最终电机命令，第一步由当前偏置力矩起算。到达速度上限后去掉相对偏置力矩继续加速的分量，再限斜率。惯性、重力补偿误差和外力仍可能造成超速。保留原生高层控制器及动作单位，LIBERO 的 OSC 位姿增益为 150、阻尼比 1，robosuite Lift 保留原生速度 PID。实机 FCI 与仿真的重力补偿和控制周期存在差异。
* [FER 产品手册，第 164 页](https://download.franka.de/Product-Manual-Franka-Emika-Robot_EN_10_2021.pdf#page=164)给出开口 80 mm、单指 50 mm/s。左右目标各沿原滑轨走 40 mm，全程闭合至少需 0.8 s。速度限制作用在目标上，实际指速仍受碰撞影响。[Franka Hand 手册](https://franka.de/hubfs/Product%20Manual%20Franka%20Hand_R50010_1.2_EN.pdf#page=11)列出 30–70 N 可调范围，[libfranka grasp](https://frankarobotics.github.io/libfranka/0.15.0/classfranka_1_1Gripper.html)允许指定宽度、速度和力。这里跨版本借用 30 N 下限，假设按两指合计且均分，每个滑轨限幅 ±15 N。这一分配仍需测力验证。驱动力上限不能限制接触冲击峰值。
* 夹指位置伺服按 5 mm 跟踪误差达到 15 N 设计，Kp = 3000 N/m，Ki = 0。原模型单指约 0.1 kg，反射惯量 1 kg，被动阻尼 100 N·s/m。补充 Kd = 10 N·s/m，总阻尼比约 0.96。所有任务固定用这组值。上述伺服设计是模型估算，尚未用实机时间序列辨识，也不代表厂商内部增益。

## 配对实验

[658 条结果](panda.jsonl)均使用原始场景物理。每行顺序为原版 → 硬件，每个源任务取官方 episode 0 并执行全部动作。核对 qpos、qvel、body_pos、body_quat、动作哈希与积分步数。LIBERO 恢复录制 XML，Pro 和 Plus 复用对应基础任务动作，故各行不能作为独立样本累加。语言和背景变体恢复源状态，Pro 物体移动在源状态上施加运行时扰动，Plus 布局使用发布的目标初态 0。每个类别只抽首个匹配变体。扰动组考察开环动作迁移，不能据此评价闭环策略。

| 样本 | 末帧成功 | 曾成功 | 峰值合力 >500 N 的回合 | 穿透 >5 mm 的回合 |
|---|---:|---:|---:|---:|
| LIBERO 130 | 115 → 98 | 118 → 102 | 26 → 25 | 6 → 8 |
| Pro 语言 40 | 35 → 25 | 35 → 28 | 6 → 8 | 8 → 7 |
| Pro 运行时物体移动 40 | 2 → 2 | 3 → 2 | 6 → 8 | 14 → 16 |
| Plus 背景纹理 40 | 35 → 25 | 35 → 28 | 6 → 8 | 8 → 7 |
| Plus 物体布局 40 | 13 → 8 | 14 → 10 | 7 → 7 | 40 → 40 |
| robosuite Lift 闭环 5 | 3 → 5 | 3 → 5 | 0 → 0 | 0 → 0 |
| robosuite 19 环境各 50 步中性输入 | — | — | 1 → 1 | 9 → 9 |

LIBERO 每种控制执行 20,544 步，末帧从 88.5% 到 75.4%，24 条由成功转为失败，7 条反向。单独看 Goal、Object、Spatial 共 30 条，原版 28 条成功，硬件 19 条。只把单指目标速度从 50 调回 100 mm/s 后 27 条成功，救回 9 条并损失 1 条。说明原演示留给夹爪的时间是重要因素。此消融仅用于诊断，不能当成硬件达标结果。

LIBERO 全 130 条中，连续积分步的最大力矩命令变化率从 32130 降至 1000 N·m/s，单指最大驱动力从 20 降至 15 N，两组超速步数均为零。每回合全场刚体对峰值合力的中位数从 232.94 变为 228.04 N，最大值仍有 2666.75 N。统计包括环境、初始碰撞与物体间接触。Pro 运行时移动仍可穿透 59.17 mm，Plus 布局可达 37.72 mm。阈值用于排查，不能据此认定接触已真实。

Lift 使用同一雅可比阻尼最小二乘策略，随机种子 0–4，初态一致，反馈动作随状态变化。成功样本最后一秒均持续满足原判定。全场合力峰值中位数 23.57 → 18.83 N。策略在种子 0 上调过速度反馈，样本量小，结果不支持泛化结论。

## 复现

需先准备本地授权的 LIBERO 轨迹缓存，目录应包含 `traces/<suite>/<task>/0.npz`。各命令输出 JSONL，最后一条为夹爪速度消融。

```bash
for family in libero pro plus; do
  for group in short long; do
    ./run physics.panda_control "$family" --group "$group" --cache "$CACHE"
  done
done
for family in pro plus; do
  ./run physics.panda_control "$family" --group perturb --cache "$CACHE"
done
./run physics.panda_control robosuite
./run physics.panda_lift --count 5
./run physics.panda_control libero --cache "$CACHE" --fast-finger-probe
```

## 保持硬件限速，延长夹爪动作时间

在同一批短任务上使用原场景物理和硬件控制。全行程按单指 40 mm 计算，目标限速从 100 降到 50 mm/s 会多用 0.4 s。因此每次开合指令变号，在执行该条原动作后插入 8 个 20 Hz 控制步，机械臂六维增量为零，维持新的夹爪指令。首条动作不算变号。零增量期间仍有惯性和接触运动。没有逐任务调参。

| 30 条短任务 | 原版 | 硬件原时序 | 硬件加等待 |
|---|---:|---:|---:|
| Goal / Object / Spatial 末帧成功数 | 9 / 9 / 10 | 8 / 8 / 3 | 9 / 9 / 8 |
| 末帧成功 | 28 | 19 | 26 |
| 曾成功 | 28 | 21 | 27 |
| 总动作步数 | 4172 | 4172 | 4644 |
| 刚体对峰值合力中位数，N | 141.41 | 158.66 | 119.94 |
| 峰值合力 >500 N 的回合 | 5 | 6 | 4 |
| 穿透 >5 mm 的回合 | 2 | 3 | 2 |

[逐条结果](panda-timing.jsonl)与原回放的初态、源动作哈希均匹配。59 次切换共增加 472 步，时长增加 11.3%。限速不变时，加等待让 8 条由失败转为成功，1 条反向，末帧成功率从 63.3% 提至 86.7%。Spatial 的改善最明显，仍低于原版的 10/10。所有轨迹的目标速度、指驱动力和扭矩变化率分别不超过 50 mm/s、15 N 和 1000 N·m/s，未观察到关节超速。最坏穿透仍达 6.82 mm，合力仍达 1030.64 N。等待改变了动作时序与总时长，结果应与严格原动作回放分开报告。

运行 `./run physics.panda_timing --cache "$CACHE"` 复现此项实验。
