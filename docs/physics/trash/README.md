# R1 Pro 从地上捡起三个易拉罐

[新版本从厨房出发，按挑战实例重建两室并对照五组载荷](comparison.md)。下文保留早期空场地版本。

MuJoCo 4.2.0 · BEHAVIOR-1K `picking_up_trash` · `problem0` · 布局 0

R1 Pro 先用左手捡红罐和蓝罐，再用右手捡黄罐。第 106.20 秒，三个 `inside` 同时成立。回到站姿后继续观察到 111.05 秒，三罐仍在回收桶中。最后一秒各罐中心漂移均小于 0.002 mm。

[动作规划](../../../examples/trash.py) · [独立回放程序](../../../physics/trash_verify.py) · [逐罐记录和接触峰值](verification.json) · [视频记录](video.json)

## 运动与判据

使用[公开 BDDL3 定义](https://github.com/StanfordVL/BEHAVIOR-1K/tree/26f2c7ef7b9cf96bd0414f81e1e751e493762779/bddl3)和 [R1 Pro 机器人模型](https://huggingface.co/datasets/behavior-1k/omnigibson-robot-assets)，由本项目独立生成场景。参考组将每只空罐近似成直径 66 mm、高 122 mm、质量 13 g 的圆柱，夹爪将连杆和指垫分别做凸包碰撞。回收桶使用五块板。场景、底盘控制和容器内部判定都在 MuJoCo 本地实现，成绩无法直接与 OmniGibson 排行榜比较。

[脚本](../../../examples/trash.py)读取已知初态，采用预先求解的垂直夹持姿态和底盘位置反馈。每 50 ms 发送 25 维指令。返程从罐列外绕行，避免底盘推走目标。执行仅调用环境动作接口，未传送物体、施加辅助抓取力或绑定罐子。机器人重力补偿，平面底盘有三个自由度，轮子不模拟滚动，机器人自碰关闭。此例验证一个已知布局下的物理执行，不测视觉导航或随机布局泛化。

| 罐 | 抓手 | 罐中心最高 | 高于 50 cm 时双指接触累计 | 单指载荷峰值 | 首次入桶 |
|---|---|---:|---:|---:|---:|
| 红 | 左 | 70.30 cm | 16.906 s | 2.54 N | 25.60 s |
| 蓝 | 左 | 70.30 cm | 12.106 s | 2.54 N | 61.90 s |
| 黄 | 右 | 70.28 cm | 16.004 s | 2.55 N | 106.20 s |

新建环境从初态依次重新执行 2,221 个动作，逐帧核对位置、速度、控制目标、各罐入桶状态和总奖励。共 2,222 帧，含重置帧。每个控制步按 25 个积分步复查载荷。双指接触要求两侧同时超过 0.01 N。全程 55,525 个积分步无求解器警告，最后一秒无指垫持罐。首次成功后继续执行剩余动作以检查稳定性。

## 落桶冲击与步长敏感性

[复测程序](../../../physics/trash_sensitivity.py)使用同一动作数组，保持控制周期不变。下表的入桶数取自末帧本地判据，峰值取自全程接触求解。计数阈值 5 mm 是诊断设置。

| 指爪碰撞几何 | 积分步长 | 末帧入桶 | 最大重叠 | 超过 5 mm 的积分步 |
|---|---:|---:|---:|---:|
| [指垫与连杆分开，视频配置](split-2ms.json) | 2 ms | 3/3 | 5.70 mm | 2 |
| [指垫与连杆分开](split-1ms.json) | 1 ms | 2/3 | 6.34 mm | 20 |
| [指垫与连杆分开](split-0.5ms.json) | 0.5 ms | 3/3 | 7.50 mm | 59 |
| [单凸包对照](hull-2ms.json) | 2 ms | 0/3 | 5.84 mm | 333 |

视频配置在 25.702 秒、红罐落桶时出现最大重叠。1 ms 下蓝罐侧倒，旋转包围盒超出判定范围。按实际圆柱轴线和半径复算，蓝罐仍距内侧壁约 4.36 mm，桶底约有 0.02 mm 数值重叠。这里保留原本的失败记录。缩小步长后冲击与结果变化，尚未证明数值收敛。单凸包对照中最大重叠发生在红罐与左指之间。脚本针对分体指垫设计，不能据此推断不同夹爪各自的最佳成功率。

## 复现

配置 Linux 与 OSMesa，运行 `uv sync --frozen --all-extras`。将公开 BDDL3 与机器人资产放在 `bddl3/bddl`、`datasets/omnigibson-robot-assets/models/r1pro`，下列第一行指向共同上级目录。

~~~bash
./run emb.bddl_scene ~/nvme1/BEHAVIOR-1K
./run examples.trash
./run physics.trash_verify
./run physics.trash_sensitivity --fingers hull --step-ms 2
for dt in 2 1 0.5; do
  ./run physics.trash_sensitivity --step-ms "$dt"
done
./run examples.trash_video
~~~

普通 CLI 回放用 `./run emb bddl picking_up_trash --physics reference --r1-fingers split --actions artifacts/trash/actions.npy --audit-contacts`，首次成功即停止。要保留后续站立和停留动作，请使用上面的完整回放程序。

[Blender Cycles 渲染](../../../examples/trash_video.py)需要 Blender、FFmpeg、Noto Sans CJK SC。此次使用 Blender 4.5、`--optix --devices 1,0 --workers 4`，默认可以使用 CPU。每个实际状态单独渲染，加入多机位切换、进度和时间，成片 1920 × 1080、20 fps。木地板、柜子、植物、罐身颜色与拉环、回收标识均为美术装饰，不参与物理或得分。
