# 原生操作套件的控制与复现

默认保留上游动作和动力学。通过 `emb.native_tasks.make(suite, task, hardware_control=True)` 启用，调用 `reset(seed)` 后检查 `env.changes`。这里覆盖 Meta-World 50 项、Gymnasium-Robotics 73 项和 dm_control Manipulation 25 项。后者使用 Jaco，名称前缀是 `manipulation-`。dm_control Suite 中的 `manipulator-` 平面臂等 51 项和 MaMuJoCo 的 17 种分组没有可靠的实机对应，开启选项会报错。

以下参数约束**驱动器输出或目标变化**。碰撞、惯性、约束反力仍可能导致实测速率和接触峰值超标。没有实机阶跃响应或电机电流记录，不能据此声称复现了厂商内部 PID。未添加积分项，未按任务结果切换增益。

| 机器人 | 公开资料和上游模型 | 本次设置与限制 |
|---|---|---|
| Meta-World Sawyer | [Sawyer 数据表，第 2 页](https://www.amaasia.net/product%20PDF/Sawyer-Datasheet.pdf#page=2) 的典型工具速度为 1.5 m/s。[EMI 电爪](https://www.cobotteam.com/product-page/emi-electronic-gripper-for-sawyer) 标称 63 N，型号与模拟夹爪未证实相同 | 固定采用典型速度的 20%，目标沿各轴最多超前 25 mm，焊接约束时间常数 25 ms。30 N/指是参考配件量级作出的工程假设。保留原版手指位置电机和被动阻尼。手臂由 mocap 焊接约束驱动，无七轴电机接口 |
| Gym Fetch | [Fetch 硬件表](https://fetchrobotics.github.io/docs/robot_hardware.html) 给出每指行程 50 mm、速度 50 mm/s、最大作用力 60 N | 手指相对于实测位置每 40 ms 最多给 2 mm 位移，原位置增益 30000 N/m 对应 60 N，另设 60 N 输出限幅。锁爪任务只限制手臂。手臂 mocap 目标增量按 0.30 m/s 限制，属于工作速度假设 |
| Gym FrankaKitchen | 模型有七个 panda0 关节和两个 40 mm 平动指。[FER 规格](https://frankarobotics.github.io/docs/robot_specifications.html) 和 [Panda Hand 规格](https://pkj-robotics.dk/wp-content/uploads/2021/01/Franka-Emika-Panda-Hand_ENG.pdf) | 保留臂关节位置伺服与 87/12 N·m 上限。原动作已限于 2 rad/s，在观测含噪的情况下进一步限制连续目标变化为 2.175/2.61 rad/s。与其他 Panda 共享每指 50 mm/s、15 N、Kp 3000 N/m、Kd 10 N·s/m，叠加模型原有阻尼。15 N 是工作点，未移植其他套件的力矩变化率控制 |
| Gym Shadow、Adroit | [Shadow E 手册，第 7 页](https://www.shadowrobot.com/wp-content/uploads/2022/03/shadow_dexterous_hand_e_technical_specification.pdf#page=7) 标注自由空间全行程典型频率 1 Hz | 用三角波等效为归一化目标每秒最大改变 4，从当前执行器长度对应的位置开始限速，保留原电机增益。Adroit 仅作类比，其虚拟平移和转动平台保持原样 |
| dm_control Jaco | [上游臂模型](https://github.com/google-deepmind/dm_control/blob/main/dm_control/entities/manipulators/kinova/jaco_arm.py) 引用 Kinova 资料，说明速度增益 500 是粗估。[手部模型](https://github.com/google-deepmind/dm_control/blob/main/dm_control/entities/manipulators/kinova/jaco_hand.py) 使用三指驱动，原速度增益 10，原模型以约 25 N 握力和 1.2 s 合拢时间为目标 | 复核原速度和力矩上限。臂前三轴为 36°/s、30.5 N·m，后三轴为 48°/s、6.8 N·m，指关节采用模型的 5 rad/s、1 N·m。速度指令从零到满量程用 120 ms，属于平滑输入的假设 |

本轮对上述 148 个配置分别在同一环境实例里两次执行种子 3 的重置，每次依次输入正、负满量程指令。每项第一次动作后的关节位置均可复现。

## Meta-World 的完整脚本

[逐回合数据](native-mw.jsonl)包含 50 个任务 × 种子 0 到 17 × 三种条件。每次执行上游闭环脚本 500 步，逐积分步记录 2500 次。曾成功取上游任一步的成功信号，末步单独统计。接触指标为超过阈值的回合数，物体对合力在世界系汇总，包含基座和工装。

| 条件，每组 900 回合 | 曾成功 | 末步成功 | 物体对合力 >500 N | 单点法向力 >500 N | 穿透 >5 mm |
|---|---:|---:|---:|---:|---:|
| 原版 | 887 (98.6%) | 617 (68.6%) | 734 | 468 | 668 |
| 只改控制 | 680 (75.6%) | 531 (59.0%) | 24 | 43 | 217 |
| 固定控制加旧场景修复 | 709 (78.8%) | 634 (70.4%) | 38 | 2 | 1 |

只改控制后，按键、转盘、拉杆、货架放置和两项扫物的原脚本各 18 次全部失败。最大物体对合力仍有 26.0 kN（关门），最大穿透 30.43 mm（插手）。副实验加入旧工装、初态、接触和物体修复，并在执行第一步之前恢复统一控制参数，关闭旧的分任务超前量和卸力规则。最大合力降至 708.4 N（拉杆，种子 8），最大穿透降至 5.91 mm（抓放，种子 8），但超过 500 N 的回合数反而增加。副实验改变了多个物理条件，不能单独归因于控制。通用接口仍禁止把已有 Meta-World 配置叠加在新控制上。

## Fetch 旧脚本复测

沿用 [Fetch 本地反馈脚本](../../../examples/fetch.py)，种子 0–19，每次执行 50 步、检查 1000 个积分步。前五个种子曾参与旧脚本调试。[120 条回合结果](native-fetch.jsonl)保留每回合首次成功、末步成功、末步目标距离和接触峰值。

| 任务，每组 20 回合 | 曾成功，原版 → 参考 | 末步成功，原版 → 参考 | 穿透 >5 mm，原版 → 参考 |
|---|---:|---:|---:|
| Reach | 20 → 20 | 20 → 20 | 0 → 0 |
| Push | 18 → 1 | 17 → 0 | 0 → 0 |
| PickAndPlace | 20 → 0 | 20 → 0 | 0 → 19 |

脚本按固定步数换阶段，抓放在前 15 步张爪，之后直接闭合。目标行程受限后，两指滑块位移之和的回合最大值中位数从 103.14 降至 42.74 mm。方块宽 50 mm，原始质量 2 kg，物体抬升峰值中位数从 127.02 降至 2.32 mm。滑块行程不等于指垫净空，但旧时序下抓取明显失效。参考组最大穿透 20.19 mm。推物也按固定步数切换方向，尚未分离到达时序与接触的贡献。保留失败轨迹的统计，没有重新调参。

### Fetch 时序副实验

保持上述硬件参考限制、方块和接触参数不变。[独立脚本](../../../physics/native_fetch_timing.py)对比旧脚本和状态反馈策略，再分别执行原时限 50 步（2 s）与延时诊断 150 步（6 s）。延时组只替换 Gymnasium 的 TimeLimit，单独重置，前 50 步的关节位置轨迹哈希与每步最大穿透均和原时限组相同。旧脚本延时后沿用其最后阶段。所有结果用上游末步成功信号，每格 20 回合。**只有 50 步列符合原任务时限**。

| 布局和任务 | 旧脚本 50 步 | 反馈 50 步 | 旧脚本 150 步 | 反馈 150 步 | 反馈首次达标中位数 / 最迟 |
|---|---:|---:|---:|---:|---:|
| 0–19 推物 | 0 | 6 | 0 | 20 | 2.34 / 4.36 s |
| 0–19 抓放 | 0 | 4 | 0 | 20 | 2.38 / 3.28 s |
| 20–39 推物 | 0 | 7 | 0 | 20 | 2.28 / 4.60 s |
| 20–39 抓放 | 0 | 6 | 0 | 20 | 2.36 / 3.76 s |

[前 20 个种子](native-fetch-timing.jsonl)用于开发和复查旧结果。[另 20 个种子](native-fetch-timing-holdout.jsonl)在策略固定后执行。首次达标时间统计所有延时反馈回合。推物种子 10 第一步物块已在容差内，故首次达标不代表已完成有效推动。单独延长旧脚本不能恢复成功，反馈策略还改变了路径和阶段切换条件，无法将效果仅归于等待时间。

- 推物先检查直线路径是否越过物体，必要时抬手绕过。推偏后重新接近，到达目标附近就撤手。
- 抓放先等待两指各自打开超过 26.5 mm，并且手指中心与方块水平误差小于 4 mm。下降后闭爪，等待两指位移落在 20–26 mm 且连续两次变化小于 0.25 mm。确认方块已上升 12 mm 后才横移。目标可能在空中，末步仍保持夹持。此处未评估松爪后的稳定放置。
- 每个控制步检查 20 个积分步。`depth_mm_by_step` 是每个控制步内的最大带约束穿透。`first_s` 和 `sim_s` 采用仿真时间，`wall_s` 为 VPS 六进程并发时从动作循环开始到审计结束的单回合墙钟时间，排除模型加载与复位。
- 40 个抓放布局中，旧脚本有 34 个回合超过 5 mm 穿透，峰值 20.19 mm。反馈策略跑满 150 步后均未超过 5 mm，峰值 0.49 mm 以内。推物两种脚本的峰值均约 3.04 mm。

`finger_object_N` 为单个指体与方块的合力最大值，未发生接触时字段缺省。这个指标排除了世界与底盘之间约 47 kN 的载荷。150 步诊断的 40 个布局中，抓放指物峰值由 5441 降至 368 N，超过 500 N 的回合由 38 减至 0。抓放两组驱动器峰值均为 60 N，实际滑块峰值速度从 266 降至 42.2 mm/s。**推物的指物峰值反而由 593 增至 633 N**，超过 500 N 的回合从 2 增至 12。推物使用锁指，不能将碰撞峰值理解为夹爪电机力。恢复任务成功仍未解决所有冲击问题。

看到推物冲击后追加了[低速推物诊断](native-fetch-timing-soft.jsonl)。保持同一硬件参考与路径，仅把推物阶段的策略位移限制在 6 mm/步（0.15 m/s），其余阶段保持不变。复用前述 40 个布局，50 步末步成功由 13/40 降至 4/40，150 步末步成功由 40/40 降至 38/40，指物峰值由 633 降至 299 N，超过 500 N 的回合降至 0。该对比用于查看推进速度、碰撞和完成时间的关系，未据此修改通用接口或默认参数。

## 统一输入压力测试

Gym 和 Jaco 使用种子 0 的随机动作，在各自上游动作空间逐维均匀取样。两组比较初始位置、速度和完整关节位置轨迹的哈希。每次动作完成后采样一次接触，可能漏掉积分步之间的峰值。[98 组逐任务记录](native-probes.jsonl)中每组的初始状态哈希相同，关节位置轨迹哈希均发生变化。均匀随机输入用于验证控制变化，不能衡量策略成功率。Jaco 只提供上游奖励。

| 套件 | 每组任务数 | 每组动作数 | 穿透 >5 mm，原版 → 参考 | 物体对合力 >500 N，原版 → 参考 |
|---|---:|---:|---:|---:|
| Fetch | 8 | 400 | 0 → 0 | 8 → 8 |
| FrankaKitchen | 1 | 280 | 0 → 1 | 0 → 0 |
| Shadow | 56 | 5500 | 14 → 0 | 0 → 0 |
| Adroit | 8 | 1600 | 8 → 4 | 4 → 2 |
| Jaco | 25 | 6250 | 0 → 0 | 不统计 |

FetchPickAndPlace 首个动作就出现约 44 kN 的世界与底盘接触。dm_control 在求解后可调用 `mj_step1` 刷新几何，当前接触编号可能与上一轮求解力不匹配，所以 Jaco 仅报告几何穿透。Kitchen 的 panda0_link5 与场景刚体的峰值穿透从 4.96 增至 6.12 mm，峰值合力从 440 增至 464 N。原始初态也可能有手指位置超过 40 mm 行程，控制仅约束接受的目标。未改动初始姿态或排除这些回合。

## 复现

安装各套件依赖和 Meta-World 资源后运行以下命令。按 `task` 和 `seed` 配对。逐条 JSON 中若无正值接触记录，对应峰值字段缺省，计算阈值时按零处理。

```bash
./run physics.native_control native-mw.jsonl --workers 6 --seeds 18
./run physics.native_control native-repaired.jsonl --workers 6 --seeds 18 --repaired
./run physics.native_fetch > native-fetch.jsonl
./run physics.native_fetch_timing native-fetch-timing.jsonl --workers 6
./run physics.native_fetch_timing native-fetch-timing-holdout.jsonl --workers 6 --first 20
./run physics.native_fetch_timing native-fetch-timing-soft.jsonl --workers 6 --slow-push
LP_NUM_THREADS=1 ./run physics.native_probes native-probes.jsonl --workers 4
./run pytest -q tests/test_native_control.py tests/test_native_fetch_timing.py tests/test_native_robotics.py tests/test_metaworld.py tests/test_dmc.py
```
