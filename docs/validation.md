# 物理验证与复现

**报告测量条件、原始轨迹和失败样本。** 统计中的 5 mm 和 500 N 是用来筛查异常的阈值，不能当作机械臂额定值。低于筛查线也可能有过高的持续载荷、异常滑动和局部拉伸。

## 原参数与参考参数

LIBERO 和 RoboDojo 的 `--physics baseline`、`--control baseline` 保留移植基线。`--physics reference` 默认同时选择参考控制，显式传入 `--control baseline` 可单独比较物理参数。动态接触保护仍需单独启用。[物体参数](../emb/materials.py)和[机械臂控制](../emb/control.py)可直接检查。以下数值描述当前仿真模型。

| 机械臂 | 参考控制与依据 |
| --- | --- |
| Franka Panda | 保留操作空间控制。参照 [FER 规格](https://frankarobotics.github.io/docs/robot_specifications.html#limits-for-franka-emika-robot-fer)，七轴力矩上限依次为 87、87、87、87、12、12、12 N·m，偏置补偿以外的请求变化率限为 1,000 N·m/s |
| 双臂 X5A | 参考 [arx5-sdk](https://github.com/real-stanford/arx5-sdk/blob/36eabcb618c2668dfdff228b18b30507fde71784/include/app/config.h#L326-L339)，每臂六轴位置比例增益为 80、70、70、30、30、20，速度反馈增益为 2、2、2、1、1、0.7。仿真按关节 PD 解释，未辨识电机和传动系统 |

## 接触测量

`./run emb` 的 `deepest_sampled_contact` 只取重置后和控制步边界。对 LIBERO 系列、Meta-World 或 RoboDojo 加上 `--audit-contacts` 会在控制期间逐个 MuJoCo 积分步读取求解器的有效接触。插桩在单进程 CLI 内临时展开批量步进，重置和渲染不计入样本。

| `integration_contacts` 字段 | 含义 |
| --- | --- |
| `samples`、`dt_s` | 积分步数和步长。记录时长须与仿真时钟一致 |
| `peaks.depth_mm` | 接触几何沿法线的最大重叠，包含柔性物体的碰撞外壳 |
| `peaks.point_normal_N` | 单个接触点的最大法向力 |
| `peaks.pair_resultant_N` | 同一积分步、同一对刚体或柔性体的接触力合力模。将法向和切向分量转至世界坐标，统一方向后矢量相加。自接触只计单点，合力不含力矩 |
| `samples_above` | 至少一处超线的积分步数。乘以 `dt_s` 得累计时长，不能当作连续时长 |

无正值的峰值键可能省略。`pair` 使用类型、模型内编号和名称区分无名刚体。合力只描述指定物体对，多节机械臂与目标的总相互作用需要另行汇总。对向夹持也可能抵消，因此同时保留单点读数。

## Meta-World

同一任务和种子先跑默认模式，再试 `--repair-metaworld` 和 `--force-control`。后者包含前者的几何修正。上游脚本每一步根据当时的观测计算动作，物理分支变化后，实际动作流也会变化。对照相同的策略、采样种子和时限。几何修正可能调整重置位姿。

```bash
./run emb metaworld button-press-topdown-v3 --episode 7 --scripted --steps 500 --size 0 --audit-contacts
./run emb metaworld button-press-topdown-v3 --episode 7 --scripted --steps 500 --size 0 --audit-contacts --repair-metaworld
./run emb metaworld button-press-topdown-v3 --episode 7 --scripted --steps 500 --size 0 --audit-contacts --force-control
```

对 50 项任务逐项运行 0–17 号种子。每个配置 900 条轨迹，每条 500 个控制步、2,500 个积分步。表中前两列成功数与后三列异常数独立计算。

| 模式 | 曾达标 | 末步达标 | 单点 > 500 N | 合力 > 500 N | 穿透 > 5 mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| 上游 | 887 | 617 | 468 | 734 | 668 |
| 几何与接触修正 | 842 | 763 | 127 | 530 | 0 |
| 叠加受力控制 | 863 | 781 | 0 | 0 | 0 |

受力控制中最大单点法向力 377.89 N，最大物体对合力 487.82 N，最大接触压入 4.13 mm。上游首达次数仍较多。受力控制在部分任务限制虚拟目标超前量，按接触类型调整阻抗。对开门和转动旋钮还使用手部合力反馈卸载。所有模式使用上游成功条件。

上一版在 15–17 号种子上出现两条合力异常，修正后复测，因此这 900 条属于回归样本。另对开门、旋钮两个任务追加 18–47 号种子，共 60 条，合力超线从 9 条降到 0 条。两版均有 51 条曾达标、29 条末步达标。分任务看，旋钮末步成功由 27 增至 29，开门则由 2 降至 0。这个结果不能外推到其他任务或真实机器人。

```bash
mkdir -p artifacts
./run physics.integration_audit artifacts/base.jsonl --seeds 18
./run physics.integration_audit artifacts/repaired.jsonl --seeds 18 --repair
./run physics.integration_audit artifacts/controlled.jsonl --seeds 18 --force-control
```

上游模型中的虚拟手部目标和关节惯量仍影响结果。首达表示某一步曾满足任务条件，末步表示第 500 步仍满足条件。

## LIBERO 系列

```bash
./run emb.prepare
./run emb libero_spatial 0 --steps 10 --size 0 --audit-contacts
./run emb libero_spatial 0 --steps 10 --size 0 --strict-clearance --contact-guard --audit-contacts
```

用 `--actions path/to/actions.npy` 代替 `--steps` 可回放二维动作数组。`--strict-clearance` 会对照初态约束修正摆位。拒绝时保留任务与初态编号，退出码为 3。`--contact-guard` 开启动态接触保护，在 Pro 的运行中位移前检查目的地。不要自动更换拒绝的布局或从总样本数中扣除。

在预筛出的 2,359 个异常组合中，1,877 个通过初态检查，482 个被拒绝。1,810 个通过了全部目标的预接近测试，67 个仍缺完整接近证据。预接近不能证明整段任务可完成。跨布局迁移示教的成功率也不能代表在目标布局重新规划的成功率。

另取 668 组已知在动作迁移中出现过深穿透的样例。两组使用 `--repair-clearance`，按任务、动作哈希、初态摘要逐一配对，仅第二组开启 `--contact-guard`。使用逐渐增加的接触阻抗，并在接近物体、持续受压和靠近关节限位时调整机械臂力矩请求。力和穿透均直接从求解器读取。

| 同一批 668 组输入 | 曾达标 | 末步达标 | 单点 > 500 N | 合力 > 500 N | 穿透 > 5 mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| 普通净空 | 105 | 95 | 133 | 196 | 668 |
| 普通净空与接触保护 | 85 | 80 | 0 | 0 | 0 |
| 加保护，低载荷时放宽指尖接近速度 | 88 | 83 | 0 | 0 | 0 |
| 进一步要求当前夹爪指令为闭合 | 95 | 89 | 0 | 0 | 0 |

保护组最高单点力 396.31 N，物体对合力 468.11 N，压入 3.99 mm。按末步结果，有 39 条由成功变失败、24 条由失败变成功。LIBERO 为 4→3（10 条），Pro 为 10→11（71 条），Plus 为 81→66（587 条）。降低碰撞负载会改变抓取、推动和释放轨迹，不能将全部失败归因于碰撞。

保护组的 581 条完整执行后未达标，另有 7 条 Pro 在执行中拒绝了会导致重叠的位移。7 条均计入总分母。基线共记录 2,696,650 个积分步，保护组记录 2,679,125 个实际执行步。单独启用严格初态检查会拒绝其中 81 条，与运行中拒绝重叠 2 条。两组对照都没有预先移除这 81 条。保护组的 80 条末步成功中，70 条具有严格初态通过标签。这一标签没有验证重新摆位后能否再次完成任务。

批量历史复测程序 `physics.libero_force`、`physics.libero_firm`、`physics.pro_destination` 需要另外准备的 `reachability.jsonl.gz` 和 `traces`。它们按原始示教哈希核对动作。源码仓库只包含可独立运行的部分测试，运行上面的短例无需历史实验日志。

### 39 次末步成功是怎样丢失的

这 39 条中，基础版、Pro 和 Plus 各占 2、3 和 34 条，均未遭遇运行中拒绝。按上游谓词与目标运动分类，18 条放置未达标，9 条抬升量降至基线一半以下，5 条水平搬移未达标（其中两条移动得更远），4 条未满足抽屉条件，3 条短暂成功后失效。终态症状不能单独证明成因。

保持动作与初态不变，对每条分别切换接触参数和力矩保护。下表只含按结果挑选出的这 39 条，不能外推到整个任务集。每行的超线回合指任一接触深度超过 5 mm、单点法向力或物体对合力超过 500 N。

| 39 条配对回放 | 末步达标 | 出现超线 | 达标且未超线 |
| --- | ---: | ---: | ---: |
| 普通净空基线 | 39 | 39 | 0 |
| 只改接触模型 | 25 | 5 | 20 |
| 只加力矩保护 | 5 | 17 | 5 |
| 两项同时启用 | 0 | 0 | 0 |
| 两项启用后只去掉接近限速 | 19 | 1 | 19 |
| 两项启用后只去掉负载反馈 | 9 | 2 | 8 |
| 两项启用后只去掉关节限位制动 | 0 | 0 | 0 |

39 条的首个干预控制步都有接近制动，其中 2 条同一步也发生卸力。保护前后手掌位置最大偏差的中位数为 53.23 mm，38 条有目标位移记录的回放中，目标末态偏差的中位数为 76.46 mm。单独去掉两种保护的获胜集合重叠 6 条，不能相加。移除接近限速后出现 761 N 的物体对合力，移除负载反馈后最高达到 1,640 N。上述消融仅用于诊断。`physics.libero_loss` 与 `physics.libero_loss_report` 复核该批历史实验，依赖专用动作与审计档案。

`./run emb libero_spatial 0 --steps 10 --size 0 --repair-clearance --light-grasp --audit-contacts` 演示可选的轻载策略，包含 `--contact-guard`。当前夹爪指令须为闭合，接触候选为手指与可移动物体，法线偏离水平面小于 30°，负载低于 3 N，预测负载低于 15 N。它只调整接近制动分支，保留负载与关节保护。控制器按七个臂关节的速度估计闭合方向分量，忽略夹指关节速度与物体自身运动，每步选择超限最多的候选方向施加力矩修正。该设置无法保证实际相对速度低于阈值。`emb --actions` 在任务终止时退出，批量实验则用 `physics.libero_force.replay` 继续到原动作的末步，除非运行中拒绝位移。参数曾在这批案例上调整，结果仅适用于回归验证。

闭合限定在 101 条里触发。基础版、Pro、Plus 的末步成功分别为 3、13、73 条。对比普通保护，新增 10 条，丢失 1 条（Plus Goal 627 初态 40）。新增 10 条中有 5 条属于最初丢失的 39 条。两版拒绝的 7 条完全相同。2,679,125 个实际积分步的峰值为单点 396.31 N、物体对合力 468.11 N、穿透 3.99 mm。与普通净空相比有 29 条新成功、35 条丢失，净少 6 条。

## 双臂折衣

详见[局部伸长、随机布局和解套扰动](folding-replay.md)。

先核对[资产许可](asset-scope.md)。以下命令在新工作目录中运行。`emb.assets` 取得本地仿真输入，RoboDojo 固定版本的代码用于原版判分。

```bash
./run emb.assets --count 1
git clone https://github.com/RoboDojo-Benchmark/RoboDojo.git .cache/dojo
git -C .cache/dojo checkout --detach d419d611ff7c5541be986c43e63420fa70e792c8
for cloth in sewn_guard sewn_recovery; do
  for plan in plan counter; do
    ./run examples.dual_fold --cloth "$cloth" --plan "docs/physics/fabric/sewn/$plan.csv" --out "artifacts/$cloth/$plan" --verify
  done
done
./run examples.recovery_plot artifacts/sewn_guard/counter artifacts/sewn_recovery/counter artifacts/recovery.svg
```

两版均使用双层缝合上衣、袖筒、领口和下摆开口。两组动作各含 446 帧，控制频率 25 Hz，积分频率 2 kHz。`judge.json` 使用映射到 MuJoCo 布面的上游关键点条件和原版判分代码，`verification.json` 另查撤手、双臂接触、支撑和网格状态。分数可与独立检查的结果不同。`metrics.npz` 记录每步的手指、腕部和桌面载荷。图中各指法向力的标量和用 10 ms 时间窗取均值，控制逻辑使用未平滑的载荷。

| 第 0 号布局 | 原版判分 | 臂间接触 | 末 400 ms 手指与手腕载荷峰值 | 额外检查 |
| --- | ---: | ---: | ---: | --- |
| 主动作，自动解套未触发 | 100 | 0 ms | 0 N | 通过 |
| 挂衣，旧版暂停保护 | 20 | 0 ms | 0.921 N | 失败 |
| 挂衣，早期仅底座转动 0.25 rad/s | 100 | 72.5 ms | 0 N | 失败 |
| 挂衣，底座 0.15、手腕 0.20 rad/s | 100 | 0 ms | 0 N | 通过 |

挂衣动作在 15.239 s 触发双手退让，15.730 s 记录卸载，15.941 s 结束主动撤手。第 429 步达标后继续仿真 0.68 s，衣服质心漂移 0.208 mm。另两组底座与手腕速率（0.14、0.20 和 0.16、0.25 rad/s）也完成撤手。它们都是同一初态的控制扰动，不能推算随机布局成功率。

可用 `./run physics.sewn_guard_audit artifacts/sewn_recovery/counter/trace.npz --out artifacts/integration.json` 逐积分步复验。主动作和挂衣样例各检查 35,681 个网格状态，未检出严格边面相交。此法不能排除共面重叠和采样间穿越。挂衣样例在触发前仍有最大 52.78% 的局部网格边伸长和 3.89 mm 的接触压入。自动解套只处理特定双臂挂衣姿态，其他姿态保留暂停保护。

原始引擎与映射参数有差异。第 0 号布局给出衣服总质量 50 g，另有每粒子质量设置。[隔离装载测量](physics/dojo-cloth-mass.json)记录了上游衣物实际质量。双层参考版按裁片面积 0.1911 m² 和面密度 180 g/m² 计算，约 34.4 g。它使用本地网格和估算材质，尚未做实物布样的拉伸、弯曲和摩擦标定。双臂控制从仿真接触获取载荷，未在实机上验证。
