# RoboDojo 的在线判定、物理复核与可达证据

默认 `RoboDojo(..., benchmark=False)` 保留原有的在线判定和控制映射。`benchmark=True` 只给下表中的任务提供固定判分方式，其余配置显式报错。**支持判分不能证明每个任务都可完成。** 现有正例按任务、布局和控制条件列出，各类分数分开统计。

| 判分器 | 任务 | 主判据 |
|---|---|---|
| `supported-v1` | `stack_blocks`、`stack_blocks_random`、`stack_blocks_by_language` | 旧目标、回位、开爪均满足，三块静稳承重连续 25 个控制帧。有语言要求时保留底到顶的指定顺序 |
| `supported-v1` | `push_T`、`push_T_random` | 保留回位、位置、角度、禁止抬升要求，T 块稳定落在桌面，连续 25 帧 |
| `mapped-fold-v1` | `fold_clothes`、`fold_clothes_random` | 每个控制帧执行同一版本的上游触发、否决和累计得分逻辑。必须有本地哈希校验通过的上游代码与网格映射 |

## 如何读一个回合

每步读取 `info["success"]` 和 `info["score"]`。终止也可能来自折衣被否决，不能把 `done` 直接当作成功。达到预算或者终止就停止。`legacy_success` 保留同一状态的旧在线几何判断，`legacy_score` 为旧进度分。换成新协议也不会隐式延长演示。若明确增加 `--hold-last 25`，最后一条动作重复 25 次且仍计入时限，首次达标即可提前结束。不同动作预算和策略需独立报告。

### 叠块与推 T

[承重检查](../../../emb/dojo_judge.py)逐控制帧检查负载接触，速度上限选为 0.02 m/s 和 0.5 rad/s。按高度排序后仅允许桌面与最下层、相邻层之间的接触。把求解器接触力变换到世界坐标，沿竖直方向求和，每层界面要求至少承载上方累计重量的 50%。禁止手部、其他物体或地板提供支撑。未达标会清零连续计数。25 帧约一秒，稳定速度与支撑阈值是本项目明确选定的判据；积分步接触峰值单列，不替代这个 25 Hz 的判定。

人工注入的悬空三块在旧逻辑中得 100 分，新逻辑 0 分。另用接触支撑、打断保持、浮空、真实三种叠块模型等[回归测试](../../../tests/test_strict_dojo.py)检查判分。不将注入状态当作可达正例。

### X5 硬关节限位

旧版的基线场景切换到硬件参考控制时还会改变关节硬限位。现在严格模式把硬限位绑定到 `physics`，基线或发布物理保留编译模型值，参考物理统一采用 X5 限位。参考控制器仍可约束自己的执行器目标范围。每对回放核对关节限位、物体质量、几何摩擦、刚体位姿、初始关节状态组成的哈希，另核对动作哈希。旧模式原值仍可在[控制实验](../calibration/dojo.md)中复现。

## 可达性与复跑范围

### 标准布局

[正式布局零正例与中立检查](dojo-checks.json)使用同一条本地逆运动学规划轨迹，原始 461 帧，最多额外保持 25 帧，主判据首次成立即停。四组均在 550 步预算内完成。

| 场景物理 | 控制 | 旧几何首次达标 | 严格首次达标 | 刚体对合力峰值 | 峰值重叠 |
|---|---|---:|---:|---:|---:|
| 基线 | 基线 | 442 | 466 | 18.41 N | 1.73 mm |
| 基线 | 硬件 | 442 | 466 | 43.08 N | 0.85 mm |
| 参考 | 参考 | 443 | 467 | 17.15 N | 1.59 mm |
| 参考 | 硬件 | 442 | 466 | 43.00 N | 2.19 mm |

另对全部 54 项任务分别用旧入口的默认与硬件控制做 108 组短检，对前述 7 个有判分器的任务再做 14 组严格短检。各组在同一实例重置布局零两次，每次执行 20 步中立输入。122 组的关节位置序列、首次通过、分数和警告数一致，无被动成功或求解器警告。此处只对 `stack_blocks` 的标准布局零给出了完整严格正例。其余任务不能凭中立检查排名。

### 首帧视觉配准回放

[逐条配对记录](dojo-replay.jsonl)覆盖 65 条叠块、43 条推 T、两套物理和两套控制。原判和严格模式均执行原始 117,500 步。配准来自演示第一帧多视角几何，不能充当标准评测布局。未获得演示的逐条真实初态。对 432 个配对另作显式保持，仍在各自 550 或 600 步预算内。原始动作末尾满足全部稳定条件的最长连续区间只有 9 帧，未出现连续 25 帧，直接对原动作套用新协议会全部失败。

| 任务 | 物理 | 控制 | 原版末帧 | 严格原动作 | 严格加 25 帧保持 |
|---|---|---|---:|---:|---:|
| 叠块 | 基线 | 基线 | 64/65 | 0/65 | 64/65 |
| 叠块 | 基线 | 硬件 | 60/65 | 0/65 | 60/65 |
| 叠块 | 参考 | 参考 | 40/65 | 0/65 | 40/65 |
| 叠块 | 参考 | 硬件 | 64/65 | 0/65 | 64/65 |
| 推 T | 基线 | 基线 | 0/43 | 0/43 | 0/43 |
| 推 T | 基线 | 硬件 | 0/43 | 0/43 | 0/43 |
| 推 T | 参考 | 参考 | 2/43 | 0/43 | 2/43 |
| 推 T | 参考 | 硬件 | 3/43 | 0/43 | 3/43 |

`strict_first` 与 `first_with_hold` 分别记录原动作内及含保持动作的第一次成功。为检查稳定性，该批诊断在首次通过后仍执行剩余保持帧；`after_dwell` 是保持末帧结果。原版 `original_*` 采用历史映射；`pose_final` 是严格环境使用旧几何判定的结果。`pair_with_hold_N` 记录整个扩展回放中全场刚体对合力峰值。本次 5,132,000 个积分步中，按回合统计有 25/432 超过 500 N，87/432 超过 5 mm，后者还包括复位时刻的重叠。在保持后通过的 233 条中，21 条至少触发一项筛查，参考物理和硬件控制下的叠块为 17/64。门槛用于定位异常，未用来删改任务通过率。释放后的承重判定与整个回合的接触质量需分别报告。

### 成人折衣与解套

[36 条复核记录](dojo-fold.jsonl)沿用每指 4 N 限幅、220 g/m² 双层成人长袖和两套控制。以已有轨迹的姿态、速度、命令和时间驱动在线评分路径，独立调用离线评分，再核对历史的指令、几何、接触与解绑记录。首次复核使用历史轨迹。随后按下文命令独立重跑 36 次柔性动力学，11,124 个控制步的动力学摘要和 889,920 个积分样本的监测摘要全部匹配。重新判分的 36 行结果与历史复核逐字节相同。11,044 个计分帧的在线与离线成功、阶段分和终止状态全部一致。终止后的 80 帧仍供物理复核使用。

| 任务 | 旧参考控制 | 硬件参考控制 |
|---|---:|---:|
| 完整折叠，上游映射判据 | 3/6 | 0/6 |
| 完整折叠，同时通过额外物理复核 | 2/6 | 0/6 |
| 单独的提起、主动解套并整衣脱离 | 8/12 | 10/12 |

旧参考控制下，6 号在第 461 帧旧在线几何判断为假，上游映射的主判据通过且得 100 分。5 号主判据通过，只有 20 分且物理复核未通过。现在[在线与离线](../../../physics/fold_judge.py)共用同一奖励状态机，分别报告完成信号、累计分和附加物理复核。成人尺寸是独立实验变体。不能把解套成功当成完整折叠成功，也不能把映射到 MuJoCo 网格的上游判分称为原仿真器的官方成绩。

## 复现

先按[资产与原判据说明](../../validation.md#双臂折衣)准备本地资源。`examples.plan_stack` 使用本项目规划器生成布局零的动作文件，写入 `examples/stack_blocks.npy`。文件由用户本地生成，没有随源码发布。中立检查需要全部 54 个布局零资产，折衣需要固定版本的 RoboDojo 代码。完整复跑建议使用独立输出目录。

```bash
export PXR_WORK_THREAD_LIMIT=1
mkdir -p artifacts/protocol
./run examples.plan_stack
./run emb robodojo stack_blocks --physics reference --hardware-control --benchmark --size 0 --actions examples/stack_blocks.npy --hold-last 25
./run physics.strict_dojo_checks examples/stack_blocks.npy > artifacts/protocol/dojo-checks.json
./run pytest -q tests/test_strict_dojo.py tests/test_fold_judge.py
```

取得原演示授权后参考[视觉配准与服装计划生成](../calibration/dojo.md#复现)。先生成 `DEMO_ROOT`、`ESTIMATES` 和服装实验目录 `C`、`PLANS`，再执行以下命令。仅有公开统计文件时可检查逐项配对和统计，不能直接加载其他用户的轨迹。

```bash
./run physics.strict_dojo "$DEMO_ROOT" "$ESTIMATES" --workers 4 > artifacts/protocol/dojo-replay.jsonl
./run physics.strict_dojo_fold "$C/original/adult_ref" "$C/jersey" "$PLANS" > artifacts/protocol/dojo-fold.jsonl
```

### 如何验证完整柔性回放

[动力学与接触摘要](garment-dynamics.jsonl)按动作、实际控制、qpos、qvel、时刻及接触数组计算一个 SHA-256，另对 2 kHz 的十个监测通道计算 SHA-256。每项都包含字段名、形状、数据类型和原始数值，避免仅按末帧判断两次运行相同。要求相同计算平台和锁定依赖。若哈希变化，应逐步检查，不能直接沿用原分。

在已生成 `PLANS` 的条件下，以下 Bash 命令将两套控制的结果写入独立目录，保留历史结果。每次复算包含 12 条完整折叠和 24 条提起解套，长时间占用 CPU。

```bash
F=$(mktemp -d)
for seed in {1..12}
do
    for plan in fold lift
    do
        if [[ "$plan" == fold && "$seed" -gt 6 ]]
        then
            continue
        fi
        ./run physics.dojo_servo_jersey "$PLANS/$seed/$plan.csv" "$F/old/$seed/$plan" "$seed" --reference
        ./run physics.dojo_servo_jersey "$PLANS/$seed/$plan.csv" "$F/hw/$seed/$plan" "$seed"
    done
done
./run physics.strict_dojo_fold "$F/old" "$F/hw" "$PLANS" > "$F/fold.jsonl"
./run physics.garment_digest "$F/old" "$F/hw" > "$F/dynamics.jsonl"
cmp "$F/fold.jsonl" docs/physics/protocol/dojo-fold.jsonl
cmp "$F/dynamics.jsonl" docs/physics/protocol/garment-dynamics.jsonl
```
