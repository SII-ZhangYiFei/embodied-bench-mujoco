# X5 夹爪的限力、闭合目标与滑移

成人衣服的参考设置为**每指 4 N 执行器限幅**。同一件 200 g 刚性试片，设为 4 N 时，单指闭合目标从 1.2 mm 调到 0.4 mm，4.8 mm 试片上的稳定法向力从 1.84 N 升至 3.68 N（摩擦系数 1.0）。把 4 N 限幅加到 8 N 对这两次夹持的稳态力几乎没有影响。选择闭合位置会直接影响夹持。

这里的测量全部来自 MuJoCo 4.2.0。没有实机测力数据。以下结果只验证指垫夹持与负载滑移，双臂折叠和自动解套要单独评价。

## 实机资料支持哪些参数

- [ARX 厂商 SDK v2 的机型对照](https://github.com/ARXroboticsX/ARX_X5/blob/af89ed29de721ccbbc65be2024b02ec0eb6e3aec/readme.md#L13-L18)区分 2023 款单导轨和 2025 款双导轨。[控制接口](https://github.com/ARXroboticsX/ARX_X5/blob/af89ed29de721ccbbc65be2024b02ec0eb6e3aec/readme.md#L111-L118)给出不同的位置命令范围。未找到对应 RoboDojo X5A 指垫、按开度标定的牛顿值。
- [Stanford arx5-sdk 的 X5 配置](https://github.com/real-stanford/arx5-sdk/blob/36eabcb618c2668dfdff228b18b30507fde71784/include/app/config.h#L100-L120)给出全开行程 88 mm、总开度目标变化率上限 0.30 m/s、全开电机读数 5.03 rad。仿真沿用[两个 44 mm 滑块](../../../../emb/x5.py)及[每指 0.15 m/s 的目标限速](../../../../emb/control.py)。[SDK 校准说明](https://github.com/real-stanford/arx5-sdk/blob/36eabcb618c2668dfdff228b18b30507fde71784/README.md#L21)指出开度和读数方向随硬件变化。
- [控制器](https://github.com/real-stanford/arx5-sdk/blob/36eabcb618c2668dfdff228b18b30507fde71784/src/app/controller_base.cpp#L587-L646)限制电机侧转矩命令幅值为 1.5 N·m。转矩读数超过一半且仍往受阻方向运动时，控制器收回位置指令的超前量。[默认增益](https://github.com/real-stanford/arx5-sdk/blob/36eabcb618c2668dfdff228b18b30507fde71784/include/app/config.h#L326-L339) 5 和 0.2 [发送给电机](https://github.com/real-stanford/arx5-sdk/blob/36eabcb618c2668dfdff228b18b30507fde71784/src/app/controller_base.cpp#L692-L704)。现有仿真保留等效直线位置伺服增益 2300 N/m、100 N·s/m，未模拟电流环与过流回退。

若两指对称运动，总开度为 w，理想无损机构的虚功关系为 `2 F d(w/2) = τ dθ`。需要指端与电机的局部传动比、传动损耗及电流至输出转矩的标定才能估计实际夹力。仅凭全开读数和电机保护阈值无法确定该力。仿真用两个独立的单位传动比滑块，每个滑块的执行器力直接以 N 为单位。

## 如何选取 4 N

用单手两个指垫竖直夹住全部重量，假设两侧法向力相等、静止且无外加力矩。留出系数 S 时，每指目标法向力为 `S m g / (2 μ)`。以 200 g 试片、μ = 0.5、S = 2 计算得到 3.924 N，取整到 4 N。μ = 0.5 用来考察较滑的接触，棉布任务的[指垫参数](../../../../emb/cotton.py)为 1.0，两者均为仿真假设。

[成人衣服模型](../../../../emb/adult.py)在 180 g/m² 时约重 185 g。若改为 220、260、320 g/m²，质量约为 227、268、330 g。沿用同一静力假设，对应的每指需求为 3.64、4.45、5.25、6.47 N。克重对照组保留 4 N 限幅，较重衣服的余量随之减小。运动中的加速度、衣料折叠、桌面支撑和双臂分担都会改变实际负载。

[夹爪配置](../../../../emb/x5_grasp.py)在 `cotton.configure` 之后只修改四个滑块的 `actuator_forcerange`。`sewn_panel` 原有的每指 8 N 保持不变。`adult_fine_2n`、`adult_fine`、`adult_fine_8n` 分别取 2、4、8 N。这里的执行器限幅不能约束碰撞瞬间的接触法向力。

## 仿真夹持台架

[台架脚本](../../../../physics/x5_grasp.py)从锁定版本的 [RoboDojo X5A URDF](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/7289160159f99f9a65d3dc56921b053e14676326/Assets/Robots/x5/X5A.urdf) 经仓库的 X5 导入器提取四指，保留惯量、滑块、驱动及指垫碰撞盒。竖直升降台代替六轴手臂。左夹爪夹持自由刚体，右夹爪空载测量。试片宽 30 mm、高 60 mm，厚度分别为 4.8 mm 和 10 mm。前者取两层数值接触直径之和，仅用于检验窄间隙，不表示真实衣服厚度。

每次仿真 2 s，步长 0.5 ms，目标以 2 ms 为周期更新。从全开开始，在 0.05 s 开始闭合，0.55 至 1.05 s 将升降台目标提高 80 mm，1.55 s 开始松开。保持窗口为 [1.15, 1.55) s，共 800 步。每步要求试片抬高至少 78 mm、底面支撑力低于 0.01 N、两侧指垫各自法向力均高于 0.01 N。法向力由 `mj_contactForce` 对同一指垫和试片的所有接触点求和。试片运动全程由动力学积分得到。

| 单指闭合目标 | 空载指垫间隙 | 4.8 mm 片，μ = 0.5 | 10 mm 片，μ = 0.5 | 两种厚度，μ = 1.0 |
| ---: | ---: | --- | --- | --- |
| 0.4 mm | 1.596 mm | 4、8 N 通过 | 4、8 N 通过 | 三档全通过 |
| 1.0 mm | 2.796 mm | 4、8 N 通过 | 4、8 N 通过 | 三档全通过 |
| 1.2 mm | 3.196 mm | 三档均滑移 | 4、8 N 通过 | 三档全通过 |

[36 组记录](grasp.json)中，μ = 0.5 时通过 10/18，μ = 1.0 时通过 18/18。各组均在结束时回到台面且脱离两指。这是确定性参数扫描，不能用作随机任务的成功率。

- 空载指垫表面间距比两个滑块读数之和大 0.796 mm，这是模型中指垫碰撞盒的位置偏置。测得总开度速度峰值约 0.301 m/s，限速施加在目标上。
- 单指目标 1.0 mm、4.8 mm 试片居中时，每指压缩量约 `(4.8 − 2.796) / 2 = 1.002 mm`。按刚度算得 2.305 N。限幅 4 N 和 8 N 时均测得约 2.304 N。10 mm 试片则分别达到 4 N 和 8 N。
- 单指目标 1.0 mm、μ = 0.5、2 N 限幅时，4.8 mm 试片在保持窗口内最低仅抬高 66.86 mm，10 mm 试片已掉回台面。2 N 每指仅能提供约 2 N 总静摩擦上限，几乎没有加速余量。
- 扫描中的最大单指接触法向力为 16.83 N，发生在 0.873 s（10 mm、μ = 0.5、单指目标 1.2 mm、2 N 限幅，试片未保持住）。即使成功保持，仍出现过 13.32 N 瞬时峰值。该值取决于碰撞参数和积分步长，不能据此推断实机峰值。

## 复现

在仓库根目录运行。若缺少模型，第一条命令只下载上述固定版本的 URDF，台架不加载外观网格。

```bash
.venv/bin/python -c 'from emb.assets import ROBOT, fetch; fetch(ROBOT / "X5A.urdf")'
./run physics.x5_grasp --out artifacts/x5-grasp/fixture.json
./run pytest -q tests/test_x5_grasp.py
```
