# DeepMind Control Suite 与 Manipulation

[适配器](../emb/dmc.py)通过 [dm_control](https://github.com/google-deepmind/dm_control) 的原生物理、动作接口和奖励函数运行。当前锁定 dm-control 1.0.54 和 MuJoCo 4.2.0。上游模型与资源随依赖安装，仓库没有复制这些文件。

| 注册表 | 配置数 | 说明 |
|---|---:|---|
| [Control Suite](https://github.com/google-deepmind/dm_control/blob/main/dm_control/suite/__init__.py) | 51 | 19 个域，包括 28 个 benchmarking 和 23 个 extra。机械臂有取球、插销和堆叠等任务 |
| [Manipulation](https://github.com/google-deepmind/dm_control/blob/main/dm_control/manipulation/__init__.py) | 25 | Jaco 机械臂的接近、抓起、放置、堆叠与重新组装。含 13 个特征观测和 12 个视觉观测配置 |

共 76 个可执行配置。多项操作共享同一套目标，仅观测方式不同。上游返回连续奖励和折扣，未统一提供布尔成功标记。命令行将成功字段保留为空，报告实际回报。

## 运行

在带 OSMesa 的 Linux 上使用仓库的启动脚本。视觉任务本身会在重置和步进时渲染传感器图像，即使设置 --size 0 也会保留此行为。

~~~bash
uv sync --frozen --extra dmc
./run emb list dmc
./run emb dmc manipulator-bring_ball --steps 10 --camera fixed --camera hand
./run emb dmc manipulation-lift_brick_vision --episode 7 --steps 10
./run emb dmc manipulator-insert_ball --steps 3 --renderer blender --samples 2 --size 128
~~~

任务名使用域名和原始任务名，用半角连字符连接。Manipulation 的域名统一为 manipulation。agentview 指向模型中第一台相机，可以通过环境的 views 查询原始相机名。命令行保存的画面独立于上游给策略的视觉观测。

~~~python
from emb import native_tasks

with native_tasks.make("dmc", "manipulation-place_brick_features") as env:
    obs = env.reset(episode=7)
    print(env.action_spec.minimum, env.action_spec.maximum)
    obs, reward, terminated, truncated, info = env.step(env.neutral)
    print(reward, info["discount"], info["step_type"])
~~~

每次重置按 episode 提供的非负 32 位整数种子重新创建上游环境，避免在重编译时沿用旧的模型与渲染上下文。动作保持上游单位和每个通道的上下限。零向量为默认测试动作。收到 LAST 后，折扣为 0 记作终止，非零记作截断。下一步之前需要显式 reset，防止上游自动重置吞掉一个动作。LQR 的两个配置没有固定时间上限。

## 验证

~~~bash
./run physics.native_sweep dmc artifacts/dmc/seed0.jsonl --steps 10 --workers 5
./run physics.dmc_verify artifacts/dmc/upstream.json --seed 7 --limit 1000 --workers 6
./run pytest tests/test_dmc.py -q
~~~

[种子 0 逐任务记录](physics/dmc/seed0.jsonl)中，76 个配置均能重置、步进 10 次并通过 OSMesa 渲染 192 × 192 RGB。首步使用零动作，后续用 ±0.03 的随机扰动。在第二个独立实例中，所有配置的初态及位姿、速度、控制量、奖励和结束标志序列摘要一致。另抽查了 manipulator-insert_ball 的 Blender CPU 单帧。

[种子 7 上游逐步对照](physics/dmc/upstream.json)使用[独立加载的上游环境](../physics/dmc_verify.py)，两侧执行相同的 ±0.03 均匀随机动作。每步检查观测键顺序、类型与数值，包括视觉像素，并比对关节状态、执行器状态与控制、传感器、仿真时间、奖励、折扣和终止信号。每项运行到 LAST 或 1,000 步。76 项的 57,250 个控制步逐项一致。49 个 Control Suite 任务运行 1,000 步，25 个 Manipulation 配置运行 250 步，均按时限结束。两个 LQR 环境运行至测试上限 1,000 步，末步仍为 MID。

## 物理异常

接触深度按重置后与每个控制步末的活动碰撞点统计，不包含控制步之间的求解子步。种子 7 有 18 个配置的最大重叠超过 10 mm。以下保留上游参数与原始初始速度，便于排查。

| 配置 | 控制步 | 接触 | 重叠深度 |
|---|---:|---|---:|
| quadruped-fetch | 12 | 飞行球与 wall_ny | 103.07 mm |
| dog-fetch | 68 | 球与地面 | 58.89 mm |
| walker-walk | 64 | 左脚与地面 | 35.45 mm |
| manipulator-insert_peg | 19 | 插销与固定场景 | 3.89 mm |

25 个 Jaco 操作配置中最大重叠约 0.400 mm。数值对照检验的是适配前后是否相同，不能证明接触符合实测。dm_control 可能在求解后刷新几何位置，接触编号与上一轮约束力的对应关系不确定，所以这里只报告几何重叠。默认动作及小幅随机扰动也不能代表策略的任务成功率。
