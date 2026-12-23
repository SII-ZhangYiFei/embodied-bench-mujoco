# π₀ 和 π₀.₅ 的 LIBERO 与 Pro 闭环评测

[全部任务各 50 次的成绩与接触复核](all.md)已发布。本页只展示其中一个子集。

## 先看覆盖范围

每个模型、每种设置分配 LIBERO 130 × 50 和 Pro 480 × 50 个回合。两种模型乘两种设置共 **122,000 个计划回合**。评测以套件、任务索引和初态编号配对。Plus 不在清单里。任务索引从 0 开始。570 个任务使用发布的 50 个初态，Pro 的 40 个 `_env` 任务按编号 0–49 生成布局，没有对应的发布状态包。相同编号跨设置可能有不同的物体位置。初态哈希包含关节状态、速度、刚体位置与姿态，无法证明两个场景的可见图像不同。

[调度顺序](../../../physics/scale_panel.py)在读取结果之前确定。几个报告有交集，不能相加。

| 报告 | 取样规则 | 计划回合 |
|---|---|---:|
| `first` | 53 个套件各取第一个初态，Goal 选任务 2，其余选任务 0 | 212 |
| `launch` | first 加上 `libero_goal/2` 与 `pro_goal_lan/2` 的剩余 49 个初态 | 604 |
| `coverage` | 全部 610 项各取初态 0 | 2,440 |
| `all` | 全部任务的初态 0–49 | 122,000 |

**本页列出 [launch 逐回合记录](launch.jsonl) 和 [汇总](launch.json)，另见 [610 项的首态报告](coverage.md)。** 两个取满 50 个初态的任务在该子集中权重很高，不能用总达标率估算全量成绩。取样没有根据成功或失败筛选。已公开的任务也可能出现在模型训练数据中，不能用此实验衡量盲测泛化。

## 两个任务的 50 次配对

每格先列达标数，再列同时通过接触筛查的次数，分母均为 50。每格有 50 个不同姿态哈希。两组设置中同编号的姿态可能不同。

| 任务 | 模型 | 原版 | 参考组 |
|---|---|---:|---:|
| `libero_goal/2` | π₀ | 50 / 50 | 49 / 49 |
| `libero_goal/2` | π₀.₅ | 49 / 48 | 45 / 45 |
| `pro_goal_lan/2` | π₀ | 50 / 50 | 50 / 50 |
| `pro_goal_lan/2` | π₀.₅ | 50 / 50 | 45 / 45 |

## 整个 launch 子集

| 策略 | 设置 | 计划 | 达标 | 达标且过筛 | 额外要求原初态谓词 | 重叠 >5 mm | 刚体对合力 >500 N |
|---|---|---:|---:|---:|---:|---:|---:|
| π₀ | 原版 | 151 | 128 | 110 | 未复核 | 40 | 2 |
| π₀ | 参考组 | 151 | 116 | 116 | 114 | 2 | 6 |
| π₀.₅ | 原版 | 151 | 123 | 108 | 未复核 | 35 | 7 |
| π₀.₅ | 参考组 | 151 | 112 | 112 | 107 | 2 | 8 |

两种模型合计，原版 251/302 达标，参考组 228/302。加上接触筛查后分别为 218/302 和 228/302。参考组的重叠超限更少，过力回合却从 9 增至 14，极端案例见[中途移动](contact.md)。原版 43,482 个决策动作中 21,441 个至少一维裁剪，参考组为 22,560/48,312。该统计含夹爪维度，不能据此判断有多少步机械臂触及限幅。

### 动作重放

首批 604 条均从各自初态[重放通过](launch-replay.json)，共 97,834 个控制步、18,535 次模型查询。每个查询时重新构造图像、状态与语言输入，与当时记录的输入摘要对比。使用已保存的动作，不重复运行策略网络。重放核对了终止、步数、合力与重叠峰值。该验证不能证明在不同设备上重新推理会产生相同的动作。

### 补充核对单点法向力

对 604 条记录再做[独立动力学回放](points.jsonl)，不重新推理，不读取图像。逐条核对起点、动作摘要、步数、成败、重叠和刚体对合力。原版 14/302、参考组 12/302 有单个接触点的法向力超过 500 N。单点法向力可以很大，而同一刚体对上不同方向的接触力相互抵消。仅有 π₀.₅ 在 `pro_10_task/0` 的参考回合新增超限，该回合已超时，故加上单点筛查不会改变上述通过数。单点峰值及具体时刻见[力诊断](force.md)。

## 两组设置分别改变了什么

- `original` 沿用本项目 v1 基准环境、原控制、原碰撞参数和本项目硬件配色。保留 Pro 指定的扰动。在当前 MuJoCo 适配器上运行，未复刻上游旧版二进制环境。
- `reference` 在相同任务上启用 v3 初态复核、实机参考 Panda 控制、[末端接近降速和接触响应](contact.md)。沿用任务的质量、摩擦设置与目标判定。参考控制、布局与接触参数同时变化，不能把成绩差归因到单个控制参数。
- 相同模型在两种环境分别看图决策。先前的[分控制器实验](../revision/vision.md)保留了更小的四组交叉对照，步数和模型运行方式不同。

每回合新建环境，最多先执行 10 步中立动作。随后按 [OpenPI 的 LIBERO 样例](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/main.py)设置策略预算，Spatial 220、Object 280、Goal 300、10 长任务 520、90 任务 400 步。Pro 使用相应的父套件预算。两路 256×256 RGB、8 维末端与夹爪状态和指令输入模型。策略每 5 步重新推理，越界动作逐维裁到 [−1, 1]。记录发生裁剪的动作数。目标首次达成即停。

每回合的策略随机种子固定为 0，按查询序号生成噪声。50 次变化来自初态。每批固定 8 路，不足时复制末行并丢弃填充输出。实测在合成图像上交换行顺序和只保留一行补齐都通过 `atol=rtol=1e-5` 检查。与单条 JAX 调用相比，两个模型各自首块动作的最大绝对差约为 0.00489、0.00732。该测试不保证轨迹完全相同。不同批宽不可混算。

## 分数和失败

- `attempted` 统计落盘的唯一回合，包括 `rejected`、复位即达标 `passive_reset` 和中立动作期间达标 `passive_settle`。三者均不给分，不重抽。`rollouts` 只计真正开始决策的回合，等于 `success` 加 `timeout`。
- 主分母为该组计划数。`success` 指策略在预算内完成任务。`screened` 还要求入口和每个 2 ms 子步的接触重叠 ≤5 mm、刚体对合力 ≤500 N。这是诊断阈值，没有硬件安全含义。两类超线次数统计所有已积分回合，可能重叠。`depth_pair` 来自积分中最深接触，`peak_depth_mm` 同时包含入口。若 `entry_mm` 等于峰值，不能仅凭 `depth_pair` 判断入口对象。`pair_N` 是刚体对接触合力，未单独筛查每个接触点的法向力。在重置时被拒的布局另计。
- 参考组额外给出 `literal_failure_episodes`，表示已开始积分但原始初始条件逐字检查仍有失败的回合数。`screened_literal` 要求 `screened` 且无此类失败。原设置没有同样的逐字审计，不用 0 填补。报告中的拒绝原因、首次满足目标和碰撞超限彼此独立。
- 非有限动作、模拟器警告、进程异常、未完成和被拒绝是不同情况。运行时异常中止进程，已完整提交的记录保留，其余等待重跑。检查器拒绝缺项的正式导出。`--partial` 只用于进度检查。任务级汇总另给出每组非拒绝初态的不同姿态哈希数。
- Pro 的中途移动保留上游脚本行为。另行回放检查移动终点，见[异常案例](contact.md)。不得把阻止移动后重新规划的成绩算入这套协议。

## 复现

先按[安装说明](../../../README.md)准备仿真环境，再按[模型准备步骤](../revision/vision.md)设置 `P`、下载固定版本的 OpenPI、分词器及两份 Orbax 权重。只需准备资源，无需重跑旧版评测。模型进程使用单独的 Python 3.11 和 JAX 环境，仿真使用 CPU 和 OSMesa。实际评测每个模型使用一块 GPU。模型文件逐一比对[哈希清单](../revision/openpi-files.json)。

```bash
./run emb.prepare
./run emb.prepare_variants pro
./run emb libero_spatial 3 --benchmark --steps 10 --size 0
./run emb libero_spatial 3 --lp50-reference --steps 10 --size 0

export LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
out=artifacts/lp50
for model in pi0 pi05
do
    ./run physics.scale_runner "$model" "$out" \
        --python "$P/openpi/.venv/bin/python" --checkpoints "$P/checkpoints" \
        --width 8 --actors 12 --stage full
done
```

示例按模型顺序运行。也可将两个命令放到不同 GPU 同时运行，各写一个独立 SQLite 文件。每个文件只允许一个写进程。使用本地磁盘，确保 CPU 内存足以容纳所有并行模拟器。`--stage sample` 仅运行初态 0，`--limit 8` 最多派发八个未完成回合。恢复时使用相同代码、资产、模型、环境和参数重启同一命令。数据库检查协议名、模型名和批宽，无法发现所有依赖或资产变更。更换实验设置时必须换目录。

```bash
./run physics.scale_report "$out" --partial
./run physics.scale_report "$out" --cohort launch --verify --check-resets --by-task
./run physics.scale_replay "$out" --cohort launch --workers 3
./run physics.scale_points "$out" --cohort launch --workers 4
./run physics.scale_report "$out" --replay pi0 pro_goal_lan 2 0 reference
./run physics.scale_move "$out"
./run physics.scale_report docs/physics/scale/launch.jsonl --cohort launch
# 全部回合齐全后导出
./run physics.scale_report "$out" --verify --export complete.jsonl
```

`--check-resets` 对照独立初态扫描的拒绝标记、已积分参考回合的字面失败标记和每任务首态哈希。`--verify` 解压并核对已执行动作的长度、哈希、中立前缀与取值范围。`--replay` 使用这些动作重新运行仿真，对照初态、所有查询的输入摘要、任务结果、接触峰值和步数，无法反推动作裁剪前的模型输出。公开清单不带动作、图像、场景资产或权重。仅从 JSONL 可以核对覆盖与统计，不能重演模型决策。
