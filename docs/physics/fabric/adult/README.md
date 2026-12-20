# 成人 S 码长袖能叠好吗？

[220 g/m²、每指 4 N 成人长袖的随机折叠、主动解套和局部伸长复测](../jersey/README.md)

**同一组关节指令，六组成人参数中有两组叠好。** 180 g/m²、每指 8 N 和 220 g/m²、每指 4 N 均在第 461 步达到 100 分。分别继续观察 0.8 秒，质心最大漂移为 0.36、0.68 mm，末段机械臂对衣物的法向载荷为零。两者的单次成功不能外推到随机摆放或实机。本轮旧控制器未能完成成人下摆的主动解套。

[23 条记录](results.json) · [夹爪台架的 36 个工况](grasp.md) · [原尺寸折衣与随机布局](../../../folding-replay.md) · [模型代码](../../../../emb/adult.py)

## 保留了哪些对照

`sewn_panel` 是此前叠衣演示用的双层小号，布局 0 重 34.394 g，保留原有 8 N 滑块限幅、工作台、机械臂位置、控制器和关节目标。`small_4n` 只改四个手指滑块的驱动力范围。RoboDojo 上游资产的 50 g 字段、`published` 参数映射和原生 Isaac 接口仍单独保留，见[上游与本地模型的区别](../../../validation.md#双臂折衣)。

成人款按 [Stanley/Stella STTU199 尺码表第 3 页](https://res.cloudinary.com/www-stanleystella-com/image/upload/v1633603833/Product%20Content/Product%20Sheets/en_GB/STTU199.pdf#page=3)取 S 码平铺胸宽 49.5 cm、衣长 69 cm、袖长 63 cm。[厂商产品页](https://stanleystella.com/en-eu/creator-2-0-long-sleeve-sttu199)列出 180 g/m²。袖子斜放时横向总跨度 1.30 m。桌面扩大至 1.80 × 1.30 m，两台 X5A 的基座移至 x = ±40.5 cm、y = −21 cm。固定在 `fold_clothes` 布局 0，以新逆运动学轨迹运行。比较衣服大小时，工作空间和轨迹也发生了变化。

- 前后裁片约 0.9605 m²。肩缝、侧缝和袖缝共用顶点，领口、两个袖口、下摆可张开。缝合处两侧各加 6 mm 缝份，开口边按 15 mm 折边计入节点质量，等效增加约 0.0693 m²，未增加独立碰撞层。180 g/m² 成衣估重 185.36 g，含约 12.48 g 缝边。尚未称量实物。
- 每层起始厚度取 0.60 mm。更重的布按固定体密度估计厚度，抗弯刚度从 5.5 × 10⁻⁶ N·m 按厚度三次方增加。220、260、320 g/m² 同时改变质量、厚度与弯曲响应，无法单独说明质量的影响。两层静态间距 2.6 mm，主碰撞半径 1.2 mm，边缘辅助碰撞半径 0.3 mm 固定。它们是数值接触设置。布对布、桌面、指垫、外壳的滑动摩擦参数依次为 0.70、0.45、1.00、0.35，均沿用小号模型。
- `adult` 均匀网格在抓取区跨度约 5–6 cm，指尖压住了布却无法捏起褶皱。`adult_fine` 保持 420 个顶点、800 个三角形和四个开口，把最后四段袖子和下摆三行的间距缩至约 1.5–1.9 cm，代价是衣身中部与上臂段网格更稀。尚未完成网格收敛验证。
- [X5 SDK 参考](grasp.md)支持用 88 mm 总行程、0.30 m/s 目标开合速度。4 N 是按 200 g 载荷、有效摩擦系数 0.5、双倍静力余量估出的单滑块限幅。无 X5A 实机指尖测力标定。接触法向力包含碰撞冲量，可能超过限幅。表中 N 均指单滑块限幅。视频曲线按每手两指法向力之和作 40 ms 平均。

## 同一条成人折叠轨迹

| 模式 | g/m² | 成衣 g | N | 原判据分数 | 最大边伸长 | 复核与失败位置 |
|---|---:|---:|---:|---:|---:|---|
| `adult_fine_2n` | 180 | 185.36 | 2 | 0 | 35.17% | 左袖和两侧下摆失位，右手挂衣 |
| `adult_fine` | 180 | 185.36 | 4 | 0 | 35.25% | 左袖横向和两侧下摆纵向失位 |
| `adult_fine_8n` | 180 | 185.36 | 8 | 100 | 35.50% | 通过 |
| `adult_fine_220` | 220 | 226.55 | 4 | 100 | 33.52% | 通过 |
| `adult_fine_260` | 260 | 267.74 | 4 | 20 | 33.67% | 左下摆纵向失位 |
| `adult_fine_320` | 320 | 329.53 | 4 | 20 | 33.29% | 两侧下摆纵向失位 |

180 g/m²、4 N 时，左、右袖口标记最高到达桌面上方 21.2、20.2 cm，两侧下摆最高 29.4、30.4 cm。搬运下摆的 62 帧里有 59 帧双手四指同时接触。260 和 320 g/m² 都只有 2 帧。接触帧只要求有接触，不保证无相对滑移。右臂提前接近时，左臂仍在收袖，分析窗口补回两个动作重叠的 9 帧，两侧各统计 67 帧。

小号保持原关节目标。180 g/m² 时，8 N 和 4 N 都通过折叠及挂衣复测。2 N 虽得 100 分，却有 100 帧检测到布面相交。固定 8 N，220、260、320 g/m² 分别得 0、100、0 分，各有 125、96、21 帧相交，全部未通过复核。

## 单独验证挂衣

| 条件 | 发生了什么 | 结论 |
|---|---|---|
| 小号 `counter`，8 N 与 4 N | 15.240 s 触发，15.731 s 卸载，15.942 s 清空 | 两组都完成主动解套和折叠 |
| 均匀成人网格 `plan` | 1.64 s 压到左袖触发保护，尚未开始提袖 | 早期轨迹失败。后续 `fold` 将接近开度从每指 40 降至 28 mm，闭合目标从 1.2 降至 0.4 mm |
| 成人 `stress`，先折两袖再在中间打开 | 16.216 s 右手超过整件重力，左手已无载荷 | 只触发暂停，双手解套条件不成立 |
| 成人 `lift`，只抓平铺下摆 | 7.576 s 撤离时触发暂停，末 0.4 s 手指和腕部合计峰值 4.93 N | 仍挂衣 |
| `adult_release`，相同 `lift` | 5.888 s 提前识别，6.839 s 因超时中止。末 0.4 s 仍有 0.145 N 峰值 | 触发主动解套，未清空 |

`adult_release` 与 `adult_fine` 的几何、质量和驱动相同。两只手均张开、指尖距桌面超过 15 mm 且两手各自承载超过衣重 1/4 持续 20 ms 时，允许使用这个分担载荷的候选触发值。它只近似两手分担半件衣重，指垫法向力与垂直承重方向并不相同。原有姿态、手间距、离桌高度限制仍生效，运动只改电机位置目标。成人主动卸载的过载中止值取两倍重力、4 N、每指限幅三者的最小值。未触发或只暂停均不计主动成功。`lift` 本身没有折袖步骤，不能用它的折衣得分评价解套。

## 验证边界

MuJoCo 4.2.0 以 2 kHz 积分，每秒执行 25 个关节目标。成人标记映射到新裁片，沿用固定版本 RoboDojo 的判据及绝对容差。成人分数只作扩展实验诊断。每组在同一初态运行一次，23 条记录包括试抓、挂衣和控制消融，不构成独立随机成功率。

复核检查回位、松手后至少 0.4 s 的几何保持、接触载荷、桌面支撑、质心稳定、臂间碰撞、布面相交和顶点低于台面。布面相交按 25 Hz 检查严格边面穿越，无法排除帧间或共面穿透。伸长、桌面与夹爪载荷按积分步采样。成人 180 g/m² 的初次落桌有约 63 N 瞬时法向峰，受初始化时衣服中面离桌 13 mm、整件平落影响。两组通过的成人折叠在起始 100 ms 后桌面峰值约 13.3、13.9 N，最大软接触重叠约 0.45、0.47 mm。局部伸长仍可超过 35%。通过复核不代表这些材料常数或瞬态载荷已由实机验证。

## 复现

先按[资产与判分准备](../../../validation.md#双臂折衣)配置本地依赖。以下命令从仓库根目录运行。每个 `size.json` 记录初始设置、末态摘要、触发载荷和独立复核结果。

```bash
./run examples.adult_fold --out artifacts/adult-ik
replay_shirt() {
    mode=$1
    motion=$2
    out=artifacts/adult/$mode/$motion
    plan=artifacts/adult-ik/$motion.csv
    case "$mode" in
        sewn_panel|small_*) plan=docs/physics/fabric/sewn/$motion.csv ;;
    esac
    if [ "$mode" = sewn_panel ]; then out=artifacts/panel/$motion; fi
    ./run examples.dual_fold --cloth "$mode" --plan "$plan" --out "$out" --verify --measure-strain
    ./run physics.adult_report "$out" "$plan"
}
for cloth in sewn_panel small_4n; do
    replay_shirt "$cloth" plan
    replay_shirt "$cloth" counter
done
for cloth in small_2n small_220 small_260 small_320; do replay_shirt "$cloth" plan; done
for motion in plan counter probe fold; do replay_shirt adult "$motion"; done
for cloth in adult_fine adult_release; do
    for motion in fold stress lift; do replay_shirt "$cloth" "$motion"; done
done
for cloth in adult_fine_2n adult_fine_8n adult_fine_220 adult_fine_260 adult_fine_320; do
    replay_shirt "$cloth" fold
done
```

本地安装 Blender、FFmpeg 和 Noto Sans CJK 后，可用以下命令重建三个 Cycles 视频。`--optix` 可选，默认 CPU。源包不分发上游模型、回放状态或视频。

```bash
./run examples.size_video --render small
./run examples.size_video --render adult
./run examples.size_video
for mode in adult_fine_8n adult_fine_220; do
    ./run examples.grasp_video --trace "artifacts/adult/$mode/fold/trace.npz" --out "artifacts/adult-video/$mode-win" --camera 0 -.025 .85 1.695 90 -74 --samples 20 --width 1152 --height 768 --frames $(seq 0 480)
done
for mode in adult_fine adult_release; do
    ./run examples.grasp_video --trace "artifacts/adult/$mode/lift/trace.npz" --out "artifacts/adult-video/$mode-hem" --camera 0 -.064 .87 1.135 288 -32 --samples 24 --width 1248 --height 832 --frames $(seq 0 222)
done
./run examples.adult_video --test fold
./run examples.adult_video --test lift
```
