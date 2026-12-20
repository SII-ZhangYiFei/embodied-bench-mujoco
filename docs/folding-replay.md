# 从一段下摆到随机布局

[220 g/m²、每指 4 N 成人长袖的随机折叠、主动解套和局部伸长复测](physics/fabric/jersey/README.md)

[成人长袖、夹爪台架和下摆解套复测](physics/fabric/adult/README.md)

以下实验都从[双臂折衣](validation.md#双臂折衣)的上游资产和判分环境开始。使用 MuJoCo 4.2.0、25 Hz 双臂关节目标和 2 kHz 物理积分。两个固定动作各有 446 步，均为本项目的实验输入。计分调用 RoboDojo 代码，输入是重建衣物上的对应关键点。控制器和局部网格所测载荷均需实物验证。

## 先定位最大拉伸

`sewn_recovery` 的挂衣测试在 13.456 s 出现 52.78% 的局部伸长，此时右手仍捏着下摆，距开始主动解套还有约 1.78 s。原有双层网格的弹性允许夹持点附近的载荷集中。`sewn_strain` 在下摆、领口和两只袖口各自向内一格的范围增加 188 条仅受拉的无质量约束。它保留质量、接触、手臂控制和初始裁片。26% 为额外阻力启动点，依据原主动作的边长变化选取。[布条加载和回弹试验](physics/fabric/sewn/strip/README.md)展示局部超调。

| 相同的挂衣动作 | `sewn_recovery` | `sewn_strain` |
| --- | ---: | ---: |
| 13.456 s 下摆边 9–10，原长 21.386 mm | 32.674 mm | 26.989 mm |
| 同一时刻右手两指接触法向力之和 | 2.678 N | 3.377 N |
| 全程 1,222 条边中的最大伸长 | 52.78% | 34.58% |
| 布面与刚体的最大压入 | 3.893 mm | 1.779 mm |
| 桌面处最大压入 | 0.760 mm | 0.807 mm |
| 上游得分和首次达标步 | 100，第 429 步 | 100，第 429 步 |

固定主动作的逐步顶点和关节位置与旧版一致，最大伸长同为 32.50%。两套加固后动作各检验 35,681 个状态，均未检出严格边面相交。挂衣测试中超过 40% 的状态从 3,853 个降到 0 个，超过 20% 的状态从 5,842 个增至 5,914 个。加固后最大伸长转移到 14.7555 s 的普通边 24–25。撤手在 15.240 s 触发，15.731 s 卸载，15.942 s 完成。达标后继续运行 0.68 s，末段手指和腕部均无支撑载荷。加固后指尖局部载荷会上升，不能把伸长率下降当作所有物理量都改善。

```bash
for cloth in sewn_recovery sewn_strain; do
    folder="artifacts/$cloth/counter"
    ./run examples.dual_fold --cloth "$cloth" --plan docs/physics/fabric/sewn/counter.csv --out "$folder" --verify --measure-strain
    ./run physics.sewn_guard_audit "$folder/trace.npz" --strain --probe 13.456 9 10 --out "$folder/integration.json"
done
./run physics.hem_strip artifacts/strip.json
```

## 上游随机布局

选择 `fold_clothes_random` 的 0–9 号，覆盖三款衣版。同一个布局上的多套控制输入共享初态。第 2、5、7 号使用的 00007 号上衣把相距 385 mm 的两个顶点都标成左肩。适配器分别投影、变形后再按上游取均值，单点初始投影误差最大 13.87 mm。转换时用原平面坐标与偏航角，重设高度，忽略初始倾斜，桌上杂物简化为固定碰撞盒。固定主动作和挂衣测试动作都来自 `fold_clothes` 的第 0 号布局。另用袖口、肩部和下摆元数据生成一组逆运动学关节目标，开环执行，不读取评分和运行中的布面。重定向依赖已知初态，不具备视觉定位或抓空重试能力。双臂分别求解而没有联合避碰。`requested_arm_overlap_steps` 列出有跨臂碰撞的目标姿势，10 份中 9 份存在此类姿势，最坏目标位置误差 19.82 mm。这些指令只用于仿真诊断。

```bash
./run emb.assets --count 10
./run physics.random_fold --cloth sewn_recovery --names plan counter
./run physics.random_fold --cloth sewn_strain --names plan
for episode in {0..9}; do
    ./run examples.retarget_fold --episode "$episode" --out "artifacts/retarget/plans/$episode/plan.csv"
done
./run physics.random_fold --cloth sewn_recovery --names plan --plans artifacts/retarget/plans --out artifacts/retarget
```

`random.json` 分别报告上游得分、上游成功和附加检查。后者要求达标后继续稳定至少 0.40 s，并检查机械臂接触、衣物与桌面支撑及 25 Hz 网格相交。小于采样间隔的穿越或共面重叠可能漏检。夹爪在撤手时触发保护后，可能仅暂停、可能主动向内送布再抬起，也可能中止。只有实际进入主动动作的回合进入主动解套分母。成功还要求完成撤离，末 0.40 s 内指腕合计载荷不超过 0.01 N，按 40 ms 平均的桌面支撑误差不超过衣重的 15%，采样时机械臂与衣物包围盒分离，且通过网格和碰撞检查。未触发时成功率留空。保护和撤手检查覆盖完整 446 步，`guards_after_stop` 记录上游停止后才发生的事件。这些事件不会改变已结束的上游判分。手指接触计数包含手指外壳，不能据此断定夹持的是预期部位。

| 每行相同的 10 个初态 | 上游成功 | 额外复核通过 | 保护触发 | 主动解套启动 | 检出穿插的回合 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原双层，固定主动作 | 0 | 0 | 0 | 0 | 1 |
| 原双层，固定挂衣动作 | 0 | 0 | 0 | 0 | 1 |
| 加固，固定主动作 | 0 | 0 | 1 | 0 | 1 |
| 原双层，按布局调整抓点 | 2 | 0 | 3 | 0 | 4 |

三组固定输入各有 9 个布局至少一侧在搬运袖子的 31 帧间没有同手双指同时接触衣物。主动作以相同的 25 Hz 采样，最坏局部伸长从 38.88% 降至 28.27%，5 条下降，5 条完全相同。加固前后第 6 号仍有 17 帧严格穿插，挂衣动作第 7 号另有 14 帧。调整抓点后 10 条都有臂间接触，第 0 与 9 号通过上游判定，但两条还都出现布面穿插。40 条回放中只有 4 条触发保护，均在评分终止前，均未启动主动解套，因此不能从这批布局估计主动解套成功率。四组均早于新增的事件与载荷摘要绑定，已复算轨迹和分数，核对原始载荷及摘要，无法逐条独立证明保护事件。

## 固定姿态附近的小扰动

另用 0–7 八个随机种子，每个种子为左右臂各抽取两个在 ±0.75° 内均匀分布的偏移量。仅在第 371–397 步平滑改变两臂的底座与第 5 关节目标。夹爪、保护条件和评分不变。这个实验专门检验已知易挂衣动作对控制偏差的敏感度，统计独立于上游随机布局。

```bash
for seed in {0..7}; do
    plan="artifacts/offsets/$seed.csv"
    ./run examples.release_offsets --seed "$seed" --out "$plan"
    for cloth in sewn_recovery sewn_strain; do
        ./run examples.dual_fold --cloth "$cloth" --plan "$plan" --out "artifacts/offsets/$cloth/$seed" --verify
    done
done
```

两版每版 8 个种子均触发保护，6 次完成解套、通过任务和额外复核。其余 2 次在触发时两臂第 4 连杆间距约 36–38 mm，小于 40 mm 保护门槛，保持暂停，仍有负载。因此对全部挂衣试验的处理成功率为 6/8，对实际启动主动解套的试验为 6/6。没有放宽门槛。两版使用相同的种子，不应视为 16 个独立初态。

## 额外测试衣身伸长

按已有结果选择 4 个重定向案例，条件为达到上游满分或 25 Hz 采样伸长峰值超过 50%。第 0、3、8、9 号符合条件。沿用完全相同的指令重跑。这里重复了原有布局，不能用来推算独立成功率。

`sewn_strain` 只处理开口附近的边。第 3、9 号的峰值出现在衣身边 22–261，因此另设 `sewn_panel`。188 条收边仍在伸长 26% 时开始抵抗拉伸，其余 1,034 条衣身边的额外阻力在伸长 35% 时开始介入。35% 取自固定挂衣回放的 34.58% 向上取整，目的是保留该动作的响应。它不是实物材料常数，也不限制输出读数。新旧方案的质量、惯量、碰撞体和执行器一致。第 9 号收边版还检出顶点低于桌面。统计时保留所有失败样本。

先按上面的命令生成重定向输入，再运行以下测试。

```bash
for cloth in sewn_strain sewn_panel; do
    ./run physics.random_fold --cloth "$cloth" --episodes 0 3 8 9 --plans artifacts/retarget/plans --out artifacts/retarget --names plan --workers 4
done
for plan in plan counter; do
    ./run examples.dual_fold --cloth sewn_panel --plan "docs/physics/fabric/sewn/$plan.csv" --out "artifacts/panel/$plan" --verify --measure-strain
done
```

| 布局 | 只加固收边的峰值 | 加固衣身后的峰值 | 两版上游分数 | 衣身版穿插帧 | 衣身版臂间接触 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 28.88% | 28.88% | 100 → 100 | 83 | 2,344 ms |
| 3 | 53.07% | 35.56% | 20 → 20 | 16 | 168 ms |
| 8 | 29.85% | 29.85% | 20 → 20 | 0 | 2,525.5 ms |
| 9 | 57.00% | 35.48% | 20 → 100 | 56 | 2,179 ms |

峰值按 2 kHz 计算，布面穿插按 25 Hz 复核。两版的 4 个布局均未通过额外物理检查。第 9 号的衣身版除穿插、臂间接触外，最低顶点中心还低于桌面约 0.042 mm。新模型减轻了两次大变形，不能把它当作双臂避碰方案。固定布局原主动作与挂衣反例均继续在第 429 步获得 100 分，两版间的关节位置、速度、命令、手指接触计数和积分步载荷逐值相同。
