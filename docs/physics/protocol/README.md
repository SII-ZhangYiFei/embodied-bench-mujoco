# 评测协议 v1

这是可公开复跑的**研究回归测试**。比较对象是同一批起点上的不同策略、控制或场景设置。当前可按固定清单汇总 Meta-World 50 任务和 LIBERO 6 个公开短任务。RoboDojo、BEHAVIOR 与其他适配器单列诊断结果。原引擎一致性、全部布局可达性、盲测泛化和实机安全均未获验证。

**任务达标与物理筛查要一起看。** 例如 Meta-World 原脚本在 200 个回合内达标 198 次，末步仍达标 140 次，同时通过接触筛查的达标回合只有 20 个。筛查阈值只用来定位异常。任何一组超限都保留在分母内。

## 这轮解决了什么

| 风险 | 处理和证据 |
|---|---|
| P0 — 相同 episode 因重置顺序或策略随机数改变布局 | [LIBERO、Pro、Plus](libero.md)逐次恢复夹具，隔离随机数。抽查 206 个任务，重复重置不一致从 127 降到 0。原 XML、公开初态、选出的可达正例分开报告 |
| P0 — 悬空也得分、在线与离线折衣判定不同 | [RoboDojo](dojo.md)要求释放、承重及稳定保持，折衣共用映射评分器。36 条轨迹的 11,044 个判定帧一致。保留旧分和物理复核结果 |
| P0 — 物体已入桶却被包围盒误判 | [三罐投放](house.jsonl)改用桶坐标系内的真实圆柱投影，要求脱离机械臂并持续 1 秒。25 次回放全程关节与物体位置哈希和历史记录一致 |
| P0 — 控制帧之间的深穿透漏报 | [接触审计](contacts.md)覆盖积分步和分步积分接口。阈值检查包含入口接触。回归样例控制帧 4.993 mm，积分峰值 5.141 mm，设 5 mm 会返回退出码 2 |
| P1 — 同源任务泄漏、策略读取环境内部量 | [10,640 个索引](libero-split.json)按源任务分组。独立策略进程只获取所选观测与固定策略种子。公开示教与训练集仍可能重叠 |
| P1 — 分母不完整、末步与首达混用、缺少闭环对照 | 固定任务清单和步数，校验初态哈希、重复记录、轨道、策略、控制与完整性。包含上游脚本、中立、随机和[真实 SmolVLA 推理](policy.md)。未找到正例的任务仍明确标记 |

## Meta-World · mw-v1

每组 50 个任务 × 4 个新种子，每回合 500 步，2,500 个积分样本。主分按任务等权统计无警告且曾达标的比例，另列末步达标。与[上游回合内成功口径](https://metaworld.farama.org/evaluation/evaluation/)分开标明本地环境版本、种子和额外接触指标。筛查要求入口与全程穿透 ≤5 mm，且单点法向力与刚体对合力均 ≤500 N。

| 状态策略和设置 | 曾达标 | 末步 | 曾达标且通过筛查 | 超 5 mm | 超 500 N |
|---|---:|---:|---:|---:|---:|
| [上游脚本，原设置](mw-test.jsonl) | 198 | 140 | 20 | 146 | 166 |
| [上游脚本，实机参考控制](mw-hardware.jsonl) | 157 | 117 | 115 | 50 | 10 |
| [再加场景和接触修复](mw-repaired.jsonl) | 158 | 140 | 150 | 0 | 8 |
| [中立输入，原设置](mw-neutral.jsonl) | 0 | 0 | 0 | 22 | 8 |
| [均匀随机，原设置](mw-random.jsonl) | 4 | 4 | 3 | 31 | 32 |

[汇总和任务 bootstrap 区间](mw-results.json)使用公开开发分区。[训练](mw-train.jsonl)种子 0–17、[验证](mw-validation.jsonl)种子 1301–1306、测试种子 270001–270004，三组初态哈希没有交集。200 个测试回合有 196 个不同初态哈希，reach 和 pick-place 在相同种子下可能共享物理状态。`original` 和 `hardware` 共用几何起点。`repaired` 对碰撞形状、接触、部分物体高度等做了修改，同时记录修复前后的状态哈希，不能将它的差异归因于控制器。另见[5,400 回合接触对照](contacts.md)，训练和验证样本与该批对照有重合。

[配对差值](paired.json)按源任务整组重采样，保留组内所有初态，固定随机种子 0，重复一万次。相对原设置，同时达标并通过筛查的回合在修复后增加 133 个、失去 3 个，净增 65 个百分点，任务重采样 95% 区间为 53.0 至 76.5 个百分点。若只看任务达标，增加 1 个、失去 41 个。修复的 200 个回合里有 17 个观测与状态的联合哈希改变。可在本地运行 `./run physics.paired_protocol` 复算。

[8 个超限回合](mw-residuals.jsonl)均已再跑 500 步并核对原记录。1 个来自首个控制帧的夹爪与门锁接触，4 个涉及手掌，3 个是窗体接触。4 个峰值出现在首次达标之后。最大合力约 646 N，出现在 stick-pull 的第 284 个控制步。保留全部异常，无针对测试种子的单独调参。运行 `./run physics.mw_residuals` 可复现逐对接触归因。

在仓库根目录按 [README](../../../README.md) 安装依赖，再运行下列命令。每次运行在 `artifacts/mw-panel/` 下独立保存逐条记录和统计。`--track state` 可读包含目标的特权状态，外部工作进程可用 `--policy 自定义名称 --track rgb -- 工作进程命令`，详见[策略协议](policy.md)。

```bash
./run emb.metaworld_setup
./run emb.mw_panel --policy upstream --split test
./run emb.mw_panel --profile hardware
./run emb.mw_panel --profile repaired
./run emb.mw_panel --policy neutral
./run emb.mw_panel --policy random
./run pytest -q tests/test_protocol.py
```

## 其他回放应该如何比较

- **LIBERO**　[原始演示](libero.md)用录制 XML 时，基础任务末步为 115/130 和 98/130。改用公开重置、10 步中立和总计 280 步预算时，首达为 52/130 和 46/130。[SmolVLA 闭环](policy.md)在同一组 6 个短任务的 18 个初态上为 16/18 和 12/18。两列均依次为原控制、实机参考控制，演示与闭环的分母不同。
- **RoboDojo**　[432 次配对回放](dojo.md)中原演示末尾最多稳定 9 帧，要求连续 25 帧时直接结束为 0/432。显式增加最多 25 帧末动作保持后为 233/432，其中 21 条触发接触筛查。这是延长动作的独立条件。完整成人折衣旧参考 3/6、实机参考 0/6，只有 2/6 和 0/6 同时通过额外物理检查。不能将解套成绩计入完整折衣。
- **BEHAVIOR 三罐投放**　[原脚本和负载](../calibration/r1.md)在一个独立重建的房间里各执行 3,308 步，五种负载 × 五种设置。新旧判据读取同一状态。旧包围盒末步为 10/25，圆柱与桶底、桶口及四壁的容差 0.1 mm，连续 20 个无机械臂接触的控制间隔后为 23/25。两次失败均为原闭合命令抓 353 g 罐。此脚本的上限为 8,000 步，不能和 3,000 步的 BDDL 任务混报。按上文原脚本准备好 `root` 后运行 `./run physics.protocol_house "$root"`。
- **其他适配器**　[接触和限速对照](contacts.md)报告重置、全程积分覆盖、峰值和正例范围。通过适配测试只说明接口可用，缺少公开可达证据的任务不计入跨套件排名。

## 保留对照和复测方式

普通 `./run emb` 保留旧控制、物理和原有判分入口。`--hardware-control` 独立切换到依据实机资料估算的参数。`--benchmark` 启用支持范围内的 v1 判定和积分审计，原生适配器仍用其任务判据。通用 CLI 允许自选预算、输入和修复选项，完整面板成绩需通过专用运行器校验。

```bash
./run emb libero_goal 2 --episode 0 --steps 10 --size 0
./run emb libero_goal 2 --episode 0 --steps 10 --size 0 --benchmark
./run emb bddl picking_up_trash --benchmark --steps 2 --size 0
```

兼容性变化适用于两种模式。`--actions` 默认读到文件末尾或环境终止。显式 `--steps` 现在限制文件回放总步数，`--hold-last N` 计入预算。动作文件记录 SHA-256，重复运行另建目录。`--max-penetration-mm` 自动检查全部积分步。`ever_success`、`first_success_step` 和 `final_success` 分别表示曾达标、首次达标步和最后执行步的达标状态。遇到终止、预算耗尽或不可计分任务，要同时查看 `stop_reason` 和 `info`。所有计数均对应 MuJoCo 实验，未将结果换算成官方引擎分数。

### 复查完整房屋路线

[家具净空测试](../../../tests/test_trash_house.py)按控制帧检查运动碰撞体与房间几何的最小距离。复用三罐实验的 `root`，在两套轨迹上各检查五种载荷。原轨迹最近 37.70 mm，更新后的轨迹最近 37.35 mm，均出现在约 21.9 秒的 `zed_link` 与 `room_0_0` 之间。这项检查没有覆盖连续时间下的最小距离。

```bash
HOUSE_TRACES="$root/old" ./run pytest -q -s tests/test_trash_house.py::test_route_furniture_clearance
HOUSE_TRACES="$root/r1" ./run pytest -q -s tests/test_trash_house.py::test_route_furniture_clearance
```
