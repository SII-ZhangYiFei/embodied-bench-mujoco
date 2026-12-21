# 在两种 LIBERO 环境里跑视觉策略

## 比较范围

使用[公开的 6 个短任务](../protocol/policy.md)，每个任务取相同编号的 3 个初态，原控制与实机参考控制各跑 18 次。`libero-v1` 保留第一版公开布局和控制设置。`libero-support-v2` 增加严格接触支撑、接触参数和部分场景下的末端目标下限。两套环境分别运行闭环推理，策略根据实时观测更新动作。跨版本只按源任务和初态编号配对，物体位置和画面可能改变。[独立生成的清单](support-starts.jsonl)固定两套初态哈希，同一版本的两种控制必须有相同的起点。

三套模型都用过 LIBERO 数据。它们是本地回归基线，测试任务已公开，不能据此声称盲测泛化能力。上游的任务集合、图像、动作预算和环境版本可能不同。每回合 280 步含 10 步中立，首次成功即停。在线接触审计遇到求解器警告即中止。计分器对带有警告的历史记录和被动成功均不给分。同时通过筛查还要求入口与运动中穿透不超过 5 mm、刚体对合力不超过 500 N。组内拒绝初态或推理进程异常会中断完整面板，不能丢弃失败并重算分母。

## 结果

每行 **18** 个回合。各版本使用同一组任务与编号，两个控制器分别推理。达标指在预算内首次达标，通过指同时满足接触筛查。后两列统计 v2 的全部回合，包括未达标者。

| 策略 | 控制 | v1 达标 | v1 通过 | v2 达标 | v2 通过 | v2 超 5 mm | v2 超 500 N |
|---|---|---:|---:|---:|---:|---:|---:|
| π₀ | 原控制 | 16 | 11 | 17 | 17 | 0 | 0 |
| π₀ | 实机参考 | 17 | 10 | 16 | 14 | 1 | 2 |
| π₀.₅ | 原控制 | 17 | 12 | 16 | 16 | 0 | 0 |
| π₀.₅ | 实机参考 | 18 | 12 | 16 | 16 | 0 | 0 |
| SmolVLA | 原控制 | 16 | 10 | 14 | 14 | 1 | 0 |
| SmolVLA | 实机参考 | 12 | 8 | 11 | 11 | 1 | 0 |

- 在 Object 的两项任务上，原布局的酱料瓶嵌入地板 37.42–37.72 mm。即使策略完成了任务，入口也已超过筛查线。两种控制合计 12 次，π₀ 和 π₀.₅ 在 v1 都达标 11 次，均无一次通过物理筛查。在 v2 分别达标 10 次和 8 次，所有回合接触均未超线。
- π₀.₅ 在 v2 的 36 个回合都通过接触筛查，有 4 次未完成任务。π₀ 的 3 次异常都在实机参考组，分别是 Goal 9 初态 1（1,025.18 N，任务失败）、Spatial 4 初态 0（549.76 N，达标）、Spatial 3 初态 2（5.041 mm，达标）。SmolVLA 的两次超线均未达标，见[手指斜压碗边的逐步分析](libero.md)。
- 六个任务对置信区间的约束很弱。[汇总](vision.json)按任务重采样 10,000 次给出按源任务和初态编号配对的变化区间。例如 π₀ 实机参考组中 6 条新通过、2 条不再通过，净增 4/18，任务均值差的 95% 区间为 −11.1 到 +61.1 个百分点。不要根据几条轨迹差异给模型排序。
- 原始记录按模型分开保存。π₀ 的 [v1](pi0-v1.jsonl) 和 [v2](pi0-support.jsonl)，π₀.₅ 的 [v1](pi05-v1.jsonl) 和 [v2](pi05-support.jsonl)，SmolVLA 的 [v1 测试子集](../protocol/smolvla.jsonl) 和 [v2](smolvla-support.jsonl)。本轮复用了 SmolVLA 的 v1 动作，另 180 条均重新闭环推理。

## OpenPI 的运行环境

- [OpenPI 代码](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479)固定 commit `215abfb217dbac7d5f1273282331b9b1866c0479`。在独立 Python 3.11 环境使用上游锁定的 JAX 0.5.3、Flax 0.10.2、Orbax 0.11.13 和原始 JAX 权重。MuJoCo 在主项目单独的 Python 3.12 进程中运行，模型的依赖不改变仿真器。
- [上游的两种训练配置](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/config.py)各自读取检查点中的归一化参数。π₀ 的动作块长度为 50，使用额外的增量动作变换。π₀.₅ 长度为 10，使用分位数归一化。两者都按[上游 LIBERO 客户端](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/main.py)每 5 步重新预测，只施加前 5 个动作。SmolVLA 则保留上一轮每 10 步预测一次的设置。
- [策略进程](../../../examples/openpi_worker.py)只接收 `rgb_proprio`。两路 256 × 256 正立 RGB 在水平方向翻转后用上游图像工具按比例缩放至 224，配合任务指令和 8 维末端状态。每回合重设 JAX 随机种子为 0。动作裁剪到 [-1,1]，日志中的 `clipped_steps` 计至少有一维被裁剪的模型动作。
- 项目仅分发[文件哈希](openpi-files.json)。权重、分词器、依赖和仿真资产由运行者按各自条款单独获取。仅运行 MuJoCo 和读取结果不需要 GPU。本次模型推理使用 RTX 5090。检查点或分词器哈希改变时示例会报错。

## 复现

在本项目根目录按[安装说明](../../../README.md)同步主环境并执行 `./run emb.prepare`。以下 Bash 示例需要 Git、uv 和可访问公开 GCS 的 Google Cloud CLI。工作目录可换成容量充足的磁盘。首次推理会加载分词器并编译模型。策略进程单次请求限时 180 秒，本机首次启动至写出首条完整回合约 140 秒。较慢机器可在离线运行示例前先执行下文的可选预热，使用同样的解释器、模型目录、JAX 缓存和设备。预热不涉及环境，记分时策略从新进程和固定随机种子开始。

```bash
P=$(mktemp -d)
git clone https://github.com/Physical-Intelligence/openpi.git "$P/openpi"
(
    cd "$P/openpi"
    git checkout --detach 215abfb217dbac7d5f1273282331b9b1866c0479
    GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --no-dev --python 3.11
)
export JAX_COMPILATION_CACHE_DIR="$P/jaxcache"
export OPENPI_DATA_HOME="$P/data"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p "$P/checkpoints" "$P/data/big_vision"
gcloud storage cp gs://big_vision/paligemma_tokenizer.model "$P/data/big_vision/"
for m in pi0_libero pi05_libero
do
    gcloud storage cp --recursive "gs://openpi-assets/checkpoints/$m" "$P/checkpoints/"
    # 可选预热，在较慢的机器上先取消下一行的注释
    # "$P/openpi/.venv/bin/python" examples/openpi_worker.py "$m" "$P/checkpoints/$m" --warmup
    for profile in v1 support
    do
        opts=()
        if [[ "$profile" == support ]]
        then
            opts=(--support-v2)
        fi
        dest=$(mktemp -d)
        for suite in libero_goal libero_object libero_spatial
        do
            ./run emb.policy_runner "${opts[@]}" --suite "$suite" --partition test --episodes 0 1 2 \
                --track rgb_proprio --policy "$m-215abfb" --out "$dest" -- \
                "$P/openpi/.venv/bin/python" examples/openpi_worker.py "$m" "$P/checkpoints/$m"
        done
        ./run emb.scorecard "${opts[@]}" "$dest"/*/results.jsonl
        ./run physics.smolvla_verify "${opts[@]}" --chunk 5 "$dest"/*
    done
done
```

SmolVLA 的安装和旧版推理见[原流程](../protocol/policy.md)。复跑新设置时，在 `emb.policy_runner`、`emb.scorecard` 和 `physics.smolvla_verify` 后均加 `--support-v2`，复核的动作块长度使用默认 10。对已经合并为单目录的回合，复核时传该目录本身。重放按实际施加的动作重建模型每次请求收到的输入，不重新推理，不能验证模型身份或裁剪前动作。

```bash
./run physics.support_starts > starts.jsonl
cmp starts.jsonl docs/physics/revision/support-starts.jsonl
./run physics.vision_revision > vision.json
cmp vision.json docs/physics/revision/vision.json
```

## 用同一组 OpenPI 命令检查碰撞

每条闭环结果保存实际施加的动作，包括中立步。用原动作在 v2 和[全场渐进阻抗](libero.md)下各重放一次，共 [144 条记录](openpi-impedance.jsonl)。第二组仅改变接触参数，每条轨迹最多执行记录中的动作数，若提前成功即停止，模型不会重新看图。这里沿用双指同时接触、抬高至少 20 mm 且持续 50 ms 的诊断。每行 36 个回合，两种控制各半。

| 命令 | 接触设置 | 双指抬起 | 达标 | 通过筛查且达标 | 任一接触超线 |
|---|---|---:|---:|---:|---:|
| π₀ | v2 | 36 | 33 | 31 | 3 |
| π₀ | 全场渐进阻抗 | 36 | 25 | 24 | 1 |
| π₀.₅ | v2 | 36 | 32 | 32 | 0 |
| π₀.₅ | 全场渐进阻抗 | 34 | 23 | 23 | 1 |

π₀ 在 Goal 9 的 1,025.18 N 峰值来自手掌折回撞到前臂第 5 连杆。第 267 步三个接触点的法向力分别为 211、241 和 298 N，计入切向分量后按世界坐标矢量求和，刚体对合力越线 10 个积分步。这组动作切换全场阻抗后仍测到 818.69 N，任务虽然达标，依旧不通过筛查。[手腕避碰实验](panda.md)另测控制侧的处理方式。Spatial 4 的 549.76 N 是右指与柜体上部碰撞，仅 1 个积分步越线。Spatial 3 是手掌压到黑碗，14 个积分步超过 5 mm。

全场阻抗消除了两次 Spatial 越线，却使 π₀.₅ 在 Goal 9 的初态 0 出现新的右指撞酒架峰值 503.52 N，同时两个模型的回放成功数都下降。因此保留为单独实验。原闭环结果保留所有超线回合。

如已按上面的示例分别保留两份 v2 推理结果，把每个模型三个套件的 `.npy` 文件汇集到 `actions/pi0-support` 和 `actions/pi05-support`。这个复核使用本仓库公开记录里的动作哈希，若重新推理生成的动作不同会拒绝匹配。

```bash
./run physics.openpi_impedance actions --workers 4 > openpi-impedance.jsonl
cmp openpi-impedance.jsonl docs/physics/revision/openpi-impedance.jsonl
```
