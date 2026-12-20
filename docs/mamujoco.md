# MaMuJoCo 多智能体控制

[Farama 的 MaMuJoCo](https://robotics.farama.org/envs/MaMuJoCo/) 在同一个物理场景里把关节交给多个智能体。这里用 Gymnasium-Robotics 1.4.2 的并行接口，覆盖 **12 个场景、17 个分组配置**。每组都走原有动力学、奖励、终止和时限。默认观测包含本组与一跳邻居。Pusher 是一条机械臂的肩、肘、腕分工，Reacher 是两关节分工。两项都没有增加额外的手臂。

## 运行

在已配置 OSMesa 的 Linux 工作站，使用 [Gymnasium-Robotics](https://github.com/Farama-Foundation/Gymnasium-Robotics/tree/v1.4.2/gymnasium_robotics/envs/multiagent_mujoco) 依赖组即可。若同一环境还要使用其他基准，可用 `uv sync --all-extras --frozen`。

```bash
uv sync --extra robotics --frozen
./run emb list mamujoco
./run emb mamujoco Pusher-3p --episode 7 --steps 32
./run emb mamujoco Ant-2x4d --episode 7 --steps 32 --size 0
```

`--actions` 接受二维 NumPy 数组，每行按全局执行器顺序记录一个控制步。不同智能体可能控制不连续的执行器。用 `split` 和 `join` 转换，直接拼接不同智能体的动作可能改变控制对象。

```python
import numpy as np
from emb.mamujoco import make

with make("Ant-2x4d") as env:
    obs = env.reset(7)
    rng = np.random.default_rng(7)
    commands = []
    for _ in range(32):
        actions = env.split(rng.uniform(-0.1, 0.1, env.neutral.size))
        commands.append(env.join(actions))
        obs, shared_reward, done, truncated, info = env.step(actions)
        print(info["agent_rewards"])
        if done or truncated:
            break
    np.save("ant.npy", np.stack(commands))
```

运行 `./run emb mamujoco Ant-2x4d --episode 7 --actions ant.npy` 回放相同动作。`obs`、`info["agent_rewards"]`、`info["agent_terminated"]`、`info["agent_truncated"]` 和 `info["agent_info"]` 各按 `agent_0` 等名称索引。每步的共享标量奖励只取一份。上游只返回连续奖励，命令行中的成功标志留空。原生 [PettingZoo 并行接口](https://pettingzoo.farama.org/api/parallel/) 可通过 `env.env` 独立使用。在同一条轨迹上切换两套步进接口会导致外层步数失准。

## 配置及兼容处理

| 场景 | 分组后缀 |
|---|---|
| Pusher、Reacher | 分别为 `3p`、`2x1` |
| Ant | `2x4`、`2x4d`、`4x2` |
| HalfCheetah | `2x3`、`6x1` |
| Hopper、Swimmer、Walker2d | 分别为 `3x1`、`2x1`、`2x3` |
| Humanoid、HumanoidStandup | `9+8`，映射到上游的 9&#124;8 |
| CoupledHalfCheetah | `1p1` |
| ManySegmentAnt | `2x1`、`4x2` |
| ManySegmentSwimmer | `2x3`、`10x2` |

- 多段动物支持可变段数，表中选了四个固定样例。每次在独立临时目录中运行上游 XML 生成器，防止并发构建时覆盖同名文件。没有向仓库复制第三方模型。
- [上游关节图](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/v1.4.2/gymnasium_robotics/envs/multiagent_mujoco/obsk.py)给 Pusher 的肩部两个节点取了相同标签。按标签对集合排序时，两项的顺序可能随对象分配而改变。适配器在同名节点之间按执行器 0、1 固定顺序，保留其他观测项和动作映射。已有策略需要核对训练时的肩部特征顺序。
- [CoupledHalfCheetah](https://robotics.farama.org/envs/MaMuJoCo/ma_coupled_half_cheetah/) 的肌腱雅可比矩阵在本次运行的 MuJoCo 4.2.0 中使用稀疏存储，上游旧索引会报错。适配器从行地址、列索引与非零值重建矩阵，读取原有四个导数。用肌腱长度的中心差分独立检查。上游两个局部观测都引用第二只动物的六个关节，默认保留。`make("CoupledHalfCheetah-1p1", align_coupled=True)` 可按各自控制的关节读取。切换观测不会改变同一条动作轨迹的物理状态或共享奖励。
- 其余关节索引沿用上游定义。对照策略时请记录任务和分组。逐个执行器编号与观测长度见[逐次记录](physics/mamujoco/results.json)。

## 重放与接触检查

```bash
./run pytest -q tests/test_mamujoco.py
./run physics.mamujoco --out artifacts/mamujoco/results.json
./run physics.mamujoco_reset --out artifacts/mamujoco/reset.json
```

[检查脚本](../physics/mamujoco.py)使用种子 0 和 7，在原有各维动作上下限的 20% 范围内均匀采样。每个配置每个种子最多执行 32 次控制，遇到终止或截断即停。两次独立创建环境，分别输入全局动作和按智能体拆分的字典。34 对轨迹全部一致，每种输入共 1,076 步。比较内容包括每步位置、速度、局部观测、共享奖励和结束标志。17 个配置都完成了 192×192 的 llvmpipe CPU 渲染。另用 `./run emb mamujoco Pusher-3p --steps 7 --renderer blender --samples 2 --size 128` 验证了 Blender Cycles CPU 渲染。回放一致性仅说明接口转换可复现，未评估策略能力。

按复位和控制步末端的活动接触采样，`HumanoidStandup-9+8` 的种子 0 在复位时已经出现右前臂对地面约 52.05 mm 的重叠。`ManySegmentAnt-4x2` 的种子 7 在第 8 步出现 29.63 mm 的对地重叠。两项在基线中均保留。这些是接触几何的数值测量，尚未覆盖全部积分子步。

### 站起任务的复位高度对照

用 `make("HumanoidStandup-9+8", lift_reset=True)` 在复位时按最大对地重叠量加 1 微米间隙竖直抬升自由根节点。仅此一次调整，保持其他关节、姿态和速度。该对照改变初始状态和站起奖励的起点，不能直接与标准任务比较回报。

[32 个种子逐次复测](physics/mamujoco/reset.json)均使用零动作。抬升后的复位地面重叠消失，人体各部件之间仍有重叠。比较下表中的跨种子最大值时，还需注意两个条件的峰值时刻可能不同。

| 采样项 | 上游复位 | 可选抬升 |
|---|---:|---:|
| 复位时对地重叠 | 52.98 mm | 0 mm |
| 复位时任意接触对重叠 | 52.98 mm | 17.18 mm |
| 接下来 32 步内的对地重叠 | 42.55 mm | 10.97 mm |
