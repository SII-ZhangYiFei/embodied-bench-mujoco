# 在 LIBERO 上运行闭环策略

`libero-v1` 评估固定的公开初态。模型使用[已在 LIBERO 上训练的 SmolVLA](https://huggingface.co/lerobot/smolvla_libero/tree/1611e7bf8e0769ca05e39c7604fdee32a96dd82d)，结论仅适用于这批可见任务。按[源任务划分](libero.md)能避免本仓库把同源变体分到两边，无法排除预训练或微调时见过测试任务。正例不能推广至所有 Pro、Plus 或长任务。

| 比较范围 | 原控制 | 实机参考控制 | 原控制通过筛查 | 实机参考通过筛查 |
|---|---:|---:|---:|---:|
| 6 个 test 任务 × 初态 0、1、2 | 16/18 | 12/18 | 10/18 | 8/18 |
| 全部 30 个短任务 × 初态 0 | 27/30 | 20/30 | 13/30 | 10/30 |

两行共享 12 次运行，合计 **84** 次。每个 test 任务两套控制均至少有一次成功。按任务等权，主分为 88.9% 和 66.7%。按任务重采样一万次的 95% 区间分别为 66.7%–100% 和 50.0%–83.3%，只有 6 个任务，不宜给控制器下普遍优劣结论。[逐回合原始指标](smolvla.jsonl)与[按任务汇总](smolvla-summary.json)可用 `./run pytest -q tests/test_protocol.py` 复算。

## 观测与动作

- [运行器](../../../emb/policy_runner.py)以独立进程调用[本地策略](../../../examples/smolvla_worker.py)。用 `benchmark=True` 隔离夹具和全局随机数。策略种子恒为 0，进程只收到指令、首请求标志、策略种子和本轨道的观测。每次请求限时 180 秒，可信本地进程可以访问文件系统，本接口不防恶意策略。
- [观测](../../../emb/observations.py)分别支持 `rgb`、`rgbd`（附米制深度）、`state`（特权数值状态）和 LIBERO 的 `rgb_proprio`。最后一种只给两张 256 × 256 RGB、末端位置和轴角、两指位置。模型侧将 MuJoCo 已正立的两路图像水平翻转，匹配对原始 OpenGL 图像旋转 180 度的约定。视觉轨道不发送布局编号、物体真值或评分器。特权状态可能包含目标与物体位置，必须单独报告。
- stdin 为十进制字节数、换行、同长度的 NPZ 数据。stdout 每行一组 JSON 二维数组，调试信息写 stderr。LIBERO 一次接受 1–10 条 7 维有限动作，依次裁剪到 [-1,1]，不可超出剩余预算。Meta-World 每次只接受一条 4 维动作。每个新回合首个包的 `reset` 为真。
- 280 步含 10 步中立动作，首次成功即停。预备阶段被动成功无分。主分要求无求解器警告，筛查还要求全程最大重叠 ≤5 mm、刚体对合力 ≤500 N。保留失败、被动成功和超限回合的分母。超时或中止的任务组不能出完整成绩。`clipped_steps` 统计至少一维超界的动作数，test 原控制 1,552/2,559、实机参考 2,072/3,210（分母仅计模型动作，已扣除每回合 10 个中立步）。不能由此单独断定关节饱和。
- [计分器](../../../emb/scorecard.py)按索引、初态哈希、预算、策略和观测轨道核对完整配对。它不鉴别模型身份。各初态的两组闭环指令由各自观测产生，不假设动作相同。

## 复现模型推理

仿真使用项目锁定的 CPU 环境。推理独立安装，本次使用 RTX 5090、Python 3.13、Torch 2.10.0、torchvision 0.25.0、Transformers 5.3.0、tokenizers 0.22.2、accelerate 1.16.0。权重文件由示例核对 SHA-256。只需额外获取[视觉语言模型的配置和分词器](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/tree/4cde9d208e19519c36917aa170fffc7e381aa0ad)。依赖、模型和数据均由用户另行准备，参见[资产范围](../../asset-scope.md)。

```bash
./run emb.prepare
uv venv --python 3.13 .cache/venv-policy
uv pip install --python .cache/venv-policy/bin/python \
  'lerobot[smolvla] @ git+https://github.com/huggingface/lerobot.git@d656da8ccca5989ff0a2207e81fbfa2c2d5bafb1' \
  torch==2.10.0 torchvision==0.25.0 transformers==5.3.0 tokenizers==0.22.2 accelerate==1.16.0
W=.cache/smolvla/weights
T=.cache/smolvla/tokenizer
.cache/venv-policy/bin/hf download lerobot/smolvla_libero \
  --revision 1611e7bf8e0769ca05e39c7604fdee32a96dd82d --local-dir "$W" --include '*.json' '*.safetensors'
.cache/venv-policy/bin/hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
  --revision 4cde9d208e19519c36917aa170fffc7e381aa0ad --local-dir "$T" --include '*.json' '*.txt' '*.model' '*.jinja'
D=$(mktemp -d)
for s in libero_goal libero_object libero_spatial
do
  ./run emb.policy_runner --suite "$s" --partition test --episodes 0 1 2 \
    --track rgb_proprio --policy smolvla_libero-1611e7b --out "$D" -- \
    .cache/venv-policy/bin/python examples/smolvla_worker.py "$W" "$T"
done
./run emb.scorecard --panel test "$D"/*/results.jsonl
./run physics.smolvla_verify --panel test "$D"/*
```

无 GPU 可在工作进程命令末尾加 `--device cpu`。未验证 CPU 推理用时或跨设备随机结果相同。以 `--episodes 0` 替换 `--partition test --episodes 0 1 2` 并使用新输出目录和 `--panel diagnostic` 即可检查第二行。公开源码不含原始动作数组。若已另行获得本地 84 条合并动作包，解压后可用 `./run physics.smolvla_verify --panel both applied` 重放，目录含 `results.jsonl` 和每个回合实际施加的 `.npy`。

独立进程复查了 14,106 个控制步、352,650 个积分样本及 1,357 次请求。施加动作、初态、输入哈希、成功时间和接触峰值全部吻合。独立重放使用已裁剪动作，无法验证网络来源或裁剪前动作。此处 0 号初态的初版日志按核查结果补齐了 `policy_seed=0` 与 `passive=false`，1、2 号已用固定策略种子重跑。

## 对照组

[中立](libero-neutral.jsonl)和[固定随机输入](libero-random.jsonl)也通过同一个工作进程接口跑完整 280 步，接收相同轨道的图像、本体和指令。各组 18 个起点、两套控制，分别为 0/36 和 0/36。每条轨迹都经过 10 步中立。随机对照每回合用种子 0 重建同一串 270 个均匀随机动作，确保动作与布局无关。这是固定序列负例，不能估计随机策略的总体成功概率。以下命令不需要 LeRobot 或模型。

```bash
for policy in neutral random
do
  D=$(mktemp -d)
  for s in libero_goal libero_object libero_spatial
  do
    ./run emb.policy_runner --suite "$s" --partition test --episodes 0 1 2 \
      --track rgb_proprio --policy "$policy" --out "$D" -- \
      .venv/bin/python examples/libero_controls.py "$policy"
  done
  ./run emb.scorecard "$D"/*/results.jsonl
done
```

## 穿透发生在重置还是抓取时

[逐条净空对照](libero-clearance.jsonl)将上面 test 面板实际施加的动作原样回放。先验证未改布局的哈希、接触峰值、成功时间和帧数与闭环一致，再用 `repair_clearance=True, strict_clearance=True` 处理相同编号。第二次运行使用旧命令序列，画面变化后策略不会重新规划，不能将结果记为新一轮闭环推理。

| 18 个初态 × 两套控制 | 被拒绝的起点 | 接受后入口超 5 mm | 全程曾超 5 mm | 达标 | 达标且通过筛查 |
|---|---:|---:|---:|---:|---:|
| 原控制，原布局 | 0 | 6 | 6 | 16 | 10 |
| 原控制，严格净空 | 6 | 0 | 0 | 11 | 11 |
| 实机参考，原布局 | 0 | 6 | 7 | 12 | 8 |
| 实机参考，严格净空 | 6 | 0 | 3 | 7 | 5 |

全部 6 个 Object 初态在动作前即发生番茄酱瓶或沙拉酱瓶与 `floor` 碰撞体的深重叠，峰值 37.42 或 37.72 mm。修正后两种控制的入口均通过。实机参考组的 `libero_object/6` 在第 2.54 到 2.73 秒仍有黄油块与 `floor` 重叠 14.71–16.86 mm。两组各 6 个 Spatial 初态的碗与柜面或饼干盒支撑关系未通过严格初始谓词检查，均保留在分母。两种控制分别与各自原布局对照，拒测也没有补抽。

在本地持有上述合并动作目录时运行 `./run physics.protocol_clearance applied`。只核查单个初态可用 `./run emb libero_object 6 --benchmark --strict-clearance --steps 10 --size 0`。修正选项独立于默认的 v1 闭环计分。
