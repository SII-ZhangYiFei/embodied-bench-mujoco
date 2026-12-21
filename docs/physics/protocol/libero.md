# LIBERO、Pro 与 Plus 的评测复核

在 Python 中显式开启 `Libero(suite, index, benchmark=True)`。冻结随机源和夹具与 `hardware_control=True` 相互独立。原版重置和原控制仍是默认值。模拟器内部可以访问物体位姿，视觉策略应只接收协议授权的图像、指令和本体观测。

## 相同输入能否重现

[实现](../../../emb/libero.py)用构造完成时的随机数状态和固定物体位姿作为每次重置的起点。公开 episode 继续给出不同的 qpos 和 qvel。没有状态向量的 Pro 场景沿用按 seed 和 episode 采样的规则。每次构造、重置、步进和渲染前后隔离 Python 和 NumPy 的全局随机数状态。上游采样器仍会短暂使用进程级随机数，建议每个并发环境一个进程，勿在同一进程并发调用策略随机数和模拟器。切换系列需使用新进程。

| 复测范围 | 原版重复重置不一致 | 评测模式不一致 | 原版最大位移 |
|---|---:|---:|---:|
| LIBERO 全部任务 | 88/130 | 0/130 | 19.56 mm |
| Pro 每个套件每类首项 | 22/48 | 0/48 | 16.69 mm |
| Plus 每个套件每类首项 | 17/28 | 0/28 | 19.42 mm |

[412 条重置结果](libero-reset.jsonl)使用默认 seed 0。每次重置后执行一步中立动作，检查 qpos、qvel、body_pos、body_quat 的联合哈希、物体状态、动作后的联合哈希、接触数和成功标记。两种模式的首次 episode 0 初态全部相同。新模式在连续两次 0、穿插另一 episode 后回到 0、与新实例直接执行另一 episode 三种检查中均一致。在可用时另一 episode 为 1，否则为 0。

[策略随机数试验](libero-camera.jsonl)在 libero_spatial 第 3 项上，episode 0 重置后额外消耗 Python 和 NumPy 随机数各 512 次。旧模式下 episode 1 的夹具移动了 18.86 mm，256 × 256 主视图有 14.18% 像素变化。新模式对应数值均为零。两次独立进程使用不同 PYTHONHASHSEED 的试验输出一致。该试验没有证明不同渲染驱动跨机器逐像素相同。

## 源任务划分

[libero-source-v1](libero-split.json)覆盖 10,640 条索引。按源任务分配，所有示教和变体继承父任务的分区。10 与 90 中共用房间场景编号的任务再合并。短任务按三个套件分层，长任务按场景是否出现在 10 中分层。各层按带版本号的组名 SHA-256 排序，前两组分到 test，下一组为 validation，其余为 train。未知索引返回 `unverified`。短任务可能共享背景和机器人，不能据此声称未见房间泛化。

| 家族 | train | validation | test |
|---|---:|---:|---:|
| LIBERO | 95 | 14 | 21 |
| Pro | 336 | 48 | 96 |
| Plus | 6,785 | 1,035 | 2,210 |

本次对历史 6,500 条基础任务示教的动作、状态和模型哈希分别检查，未发现相同哈希跨区出现。公开示教和测试任务此前均已用于诊断，预训练语料也未审计。**该划分仅适用于公开诊断**。变体映射依赖固定版本的任务清单。升级资源后须重新检查。外部策略如见过相应演示，应披露训练交集。

## 三种不同的复测

1. [原始动作复跑](libero-replay.jsonl)沿用[此前实验](../calibration/panda.md)的 290 条输入。基础任务恢复原 XML，变体按此前规则迁移源状态或使用目标布局。每条完整执行旧控制、硬件参考及等长旧控制中立输入，成功后继续到演示末步。`first_success_step` 记录首次成功时刻，`final` 记录完整回放末步。三种条件按初态哈希和帧数对齐，两种演示回放还要求动作哈希一致。变体来自相同的基础示教，不能用开环迁移评价语言理解。
2. [额外正例](libero-witness.jsonl)针对任一控制未在 episode 0 末步成功的 39 个基础任务。对每个任务从历史 XML 试验中选出非零编号、未在初态成功、旧控制末步成功的第一条演示，两套控制完整复跑。旧控制有末步成功证据的任务数从 115 增至 130，硬件参考从 98 增至 122。若还要求每条完整轨迹全场重叠不超过 5 mm、刚体对合力不超过 500 N，则分别为 97 和 92。这里有明确的正例选择偏差，不能据此估计独立任务成功率。
3. [公开初态](libero-online.jsonl)使用 `reset(episode)`，不安装录制 XML，不覆写物体位姿。10 步中立动作后输入同编号示教。`at_most_280` 截止首次成功、含中立动作的第 280 步或演示结束三者中的最早时刻。成功要求初态与中立阶段未被动达标。报告还记录整个演示的末帧和接触量。固定预算外的成功仅作诊断。不同起点可让相同开环动作失效，不能从失败推断任务一定不可达。

| 固定 episode 0 的回放 | 旧控制 | 硬件参考 |
|---|---:|---:|
| 基础任务，录制 XML 曾达标 / 末帧 | 118 / 115，共 130 | 102 / 98，共 130 |
| Pro 语言和运行中移动，曾达标 / 末帧 | 38 / 37，共 80 | 30 / 27，共 80 |
| Plus 背景和布局，曾达标 / 末帧 | 49 / 48，共 80 | 38 / 33，共 80 |
| 基础任务，公开初态完整回放曾达标 / 末帧 | 53 / 48，共 130 | 47 / 43，共 130 |
| 公开初态 280 步内成功 | 52/130 | 46/130 |
| 同预算内成功且通过接触与警告筛查 | 28/130 | 24/130 |

580 次非中立回放的初态和动作哈希、全部已核对指标均与此前记录相同，290 次中立输入无被动成功。公开初态包含 130 × 2 条固定 episode 0 和 39 × 2 条选取的额外动作，预备阶段无被动成功。加入后者，280 步内有成功证据的任务为 62/130 与 57/130，通过筛查的分别为 38 和 34。短任务硬件组单独增加等待，预算内成功从 9/30 变为 12/30，通过筛查的从 2/30 变为 5/30。全长回放和公开初态的差异同时涉及初态、模型与中立阶段，不能单独归因于控制器或重置修复。

[正例清单](libero-eligible.json)列出各任务和控制模式的可达证据。`online_280_screened` 另要求截至计分时刻无求解器警告、全场最大重叠不超过 5 mm、刚体对合力不超过 500 N。阈值用于异常排查，不能作为实机安全或动作真实的证明。不可按策略的成功记录筛减正式评测分母。

[等待副实验](libero-timed.jsonl)固定 30 个短任务、公开初态 0 和硬件参考，每次手指命令变号后插入 8 步零手臂增量并保持手指命令。新增步数计入预算。libero_spatial 第 3 和第 4 项原动作为失败，加入等待后分别在第 108 和 139 步首次达标，且均未触发上述筛查阈值。

## 复现

准备各系列运行时和有权使用的本地演示缓存，`CACHE` 为包含 `traces` 目录的路径。已选额外正例可由发布的编号复跑；重新选取需另提供历史全量 `episodes.jsonl.gz` 给 `physics.libero_witness --history`。下列命令不修改公开统计文件。

```bash
./run emb.libero_split --check
for family in libero pro plus; do
  ./run physics.fair_libero "$family" --workers 4 > "$family-reset.jsonl"
  ./run physics.fair_libero "$family" --workers 4 --replay-cache "$CACHE" > "$family-replay.jsonl"
done
PYTHONHASHSEED=0 ./run physics.libero_pixels > pixels-a.jsonl
PYTHONHASHSEED=71893 ./run physics.libero_pixels > pixels-b.jsonl
cmp pixels-a.jsonl pixels-b.jsonl
./run physics.libero_witness "$CACHE" > extra.jsonl
./run physics.libero_online "$CACHE" --extra extra.jsonl > online.jsonl
./run physics.libero_online "$CACHE" --timed-short > timed.jsonl
./run physics.libero_evidence > positive.json
cmp positive.json docs/physics/protocol/libero-eligible.json
./run pytest -q tests/test_fair_libero.py
```

最后两个核对命令使用仓库内已发布的结果。复核新结果时请另建工作副本，将三组重置和演示结果各按上述顺序拼接，并将其余 JSONL 按对应文件名放入该副本的文档目录。
