# 积分步接触审计和可达性证据

## 测量与拒测

`--benchmark`、`--audit-contacts` 或 `--max-penetration-mm` 各自都会启用[积分步审计](../../../emb/contact_audit.py)。没有这些选项时，沿用原来的控制帧抽样。测量不改奖励和控制，门槛失败时先保存结果，再返回退出码 2。可以用以下命令检查该行为。

```bash
./run emb metaworld push-back-v3 --episode 2 --scripted --hardware-control \
    --steps 500 --size 0 --max-penetration-mm 5
```

控制帧峰值为 4.993 mm。第 2,462 个积分步的桌面和物体之间达到 5.141 mm，`depth_limit_exceeded` 为真。`max_observed_depth_mm` 取已有入口接触、控制帧和积分步三者的最大值。原来的 `deepest_sampled_contact` 单列保留。

- 按 `mj_step` 每个积分步及 `mj_step2` 完成时读取活跃接触，早于 dm_control 随后的 `mj_step1` 更新。法向力是单点峰值。按接触坐标系将三维力转到世界系，统一方向后按刚体对求矢量合力。柔性体用独立编号，同体自接触只计单点力和重叠。
- 入口 `entry_contact` 只读取现有接触几何。Meta-World 修复模式中已替换的碰撞形状会在重置时刷新接触。`integration_contacts.phase_peaks` 区分第一积分步与之后的积分步，第一步可能已施加控制。`roles` 仅按名称粗分，`other` 含未识别机器人部件及场景。归因时请核对具体身体名称、帧和场景。
- 审计按模型和数据对象筛选，校验积分样本数乘步长与经过的仿真时间；出现求解器警告、非有限测量或积分覆盖不足时抛错。只适用于时步固定的单线程仿真入口。并行使用独立进程。测量不覆盖内部 Runge–Kutta 子阶段、未生成的接触或离散检测之间的穿越。
- 500 N、5 mm 为诊断阈值。基座与地面、门锁与门板也可超限。全场合力不能直接解释成单指作用力或安全额定值。

## Meta-World

[可达性清单与汇总](contacts-mw.json)按任务及设置列出三个种子列表。`ever` 为回合内达标，`final` 为末步达标，`clean_final` 还要求入口重叠和每个积分步的重叠不超过 5 mm，单点法向和刚体对合力均不超过 500 N。该列用于筛选示例，未新增末帧稳定时间要求。没有示例的任务仍须保留在固定分母中；它们可能需要更好的策略或模型修正，未证明不可达。

上游策略每组 50 任务 × 24 种子 × 500 步，每步 5 个积分样本。种子 0–17 为历史回归集，1301–1306 是已公开额外审计集。中立和随机组只用 0–17，各 900 回合。原配置和硬件参考只改变控制，第三组额外改变了夹具、接触与物理。2,700 条旧回合按任务、配置和种子核验历史 JSON 字段完全相同，原场景下各策略的初始观测、位置、速度及刚体位姿也按哈希配对。

| 设置 | 曾达标 | 末步 | 末步且通过筛查 | 有该正例的任务数 | 入口超过 5 mm | 首积分步超限 | 后续超限 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原配置 | 1181/1200 | 826 | 62 | 5 | 113 | 137 | 1089 |
| 硬件参考 | 912/1200 | 717 | 543 | 33 | 113 | 137 | 296 |
| 另加场景修复 | 954/1200 | 854 | 806 | 43 | 0 | 0 | 53 |
| 中立输入 | 0/900 | 0 | 0 | — | 84 | 102 | 101 |
| 均匀随机输入 | 10/900 | 9 | 2 | — | 84 | 102 | 181 |

## 其他适配器

[98 对完整随机输入轨迹](contacts-probes.jsonl)保留 `native_probes` 旧版各动作末采样的顶层字段，逐积分步结果放在每条的 `integration_contacts`。按任务配对，196 条历史轨迹的位置哈希与所有旧字段一致。Gym 73 个环境和 Jaco 25 个配置的积分样本合计 524,400 个。Jaco 原控制帧只计几何，新增的积分步测力避免了刷新接触编号后的错误索引。

| 条件 | 旧采样 | 积分步 |
|---|---:|---:|
| Adroit 硬件参考，刚体对 >500 N | 2/8 | 4/8 |
| Shadow 原配置，穿透 >5 mm | 14/56 | 16/56 |
| FrankaKitchen 原配置，最大穿透 | 4.96 mm | 5.39 mm |
| FrankaKitchen 硬件参考，最大刚体对合力 | 464 N | 503 N |
| Jaco 原配置 / 硬件参考，刚体对 >500 N | 未测 | 18/25、4/25 |

另做 [94 个配置的时钟短检](contacts-adapters.jsonl)，逐项执行三个中立动作并核对积分时间，共 3,009 个样本。覆盖 dm_control Suite 51 项、MaMuJoCo 17 项、robosuite 19 项，以及 RoboCasa 两版、RoboDojo、BDDL、LIBERO、Pro 和 Plus 各一项。不能从短检推断任务成功率。

## Fetch 连续目标速度

[独立限速实验](../../../emb/fetch_slew.py)保留原硬件参考。老版本限制的是相对实测位置的增量。每次动作都从新的实测位置累加目标，因此两次连续命令之差可能更大。新对照在 Gym 设置目标后、积分前，根据上一条命令将末端目标速率限制到 0.30 m/s，每指目标限制到 0.05 m/s。首条命令以焊接约束对应的腕部位置为起点，忽略复位后的空 mocap 坐标。控制周期 40 ms。限幅适用于命令，碰撞仍可能引起高速运动或冲击。

```python
from emb.native_tasks import make
from emb.fetch_slew import install

with make("fetch", "FetchPickAndPlace-v4", hardware_control=True) as env:
    obs = env.reset(0)
    with install(env) as stats:
        obs, reward, done, truncated, info = env.step(env.neutral)
```

[340 条逐回合记录](contacts-fetch.jsonl)。旧脚本种子 0–19，50 步内 Reach、Push、PickAndPlace 原配置末步分别为 20、17、20 次通过。原硬件参考与新增连续限速均为 20、0、0。抓放中最大目标速度从末端 0.448、单指 0.229 降至 0.300、0.050 m/s，仍有约 20 mm 的最大穿透。

另用 20–39 号种子运行[前次反馈策略](../calibration/native.md)。原硬件参考与连续限速的 50 步末步成功均为推物 7/20、抓放 6/20。150 步诊断均达到 20/20，推物指物合力峰值反而从 633 升至 662 N。延长时间的结果只用于诊断。新增版本继续独立提供，不覆盖旧硬件组。

## 复现

先按[仓库说明](../../../README.md)准备依赖和各套件资产。每个适配器短检在独立解释器中运行。公版附汇总索引及部分逐回合记录，完整 Meta-World 原始审计由下列命令生成。

```bash
mkdir -p artifacts/contact-check
D=artifacts/contact-check
./run physics.contact_protocol "$D/mw.jsonl" --workers 6
./run physics.contact_manifest "$D/mw.jsonl" > "$D/contacts-mw.json"
./run physics.native_probes "$D/probes.jsonl" --workers 4
./run physics.contact_fetch "$D/fetch.jsonl" --workers 2
for s in dmc mamujoco robosuite robocasa robocasa365 robodojo bddl libero_goal pro_goal_02 plus_goal; do
    ./run physics.contact_adapters "$s" > "$D/$s.log"
done
./run pytest -q tests/test_contact_audit.py
```
