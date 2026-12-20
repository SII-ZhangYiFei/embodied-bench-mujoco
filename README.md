# Embodied Bench MuJoCo

**在 Linux CPU 上跑机械臂任务，回放同一组动作，检查接触和任务结果。** 使用 MuJoCo 4.2.0 和 OSMesa，可选 Blender Cycles。默认仿真与渲染不要求 NVIDIA GPU。原始引擎的运行要求仍由上游决定。

[接触、穿透与折衣复测](docs/validation.md) · [收边、随机布局与解套](docs/folding-replay.md) · [模型和数据许可](docs/asset-scope.md) · [MIT 自有代码](LICENSE)

## 先试一次接触检查

准备 Linux、Git、curl、uv、Python 3.12 和 libOSMesa。在仓库根目录运行以下命令。`emb.metaworld_setup` 会下载并校验固定版本的 Meta-World。

```bash
uv sync --frozen --python 3.12 --all-extras
./run emb.glcheck
./run emb fetch FetchReach-v4 --steps 10
./run emb.metaworld_setup
./run emb metaworld plate-slide-side-v3 --scripted --steps 500 --size 0 --audit-contacts
./run emb metaworld plate-slide-side-v3 --scripted --steps 500 --size 0 --audit-contacts --force-control
./run pytest -q
```

结果保存在 `artifacts/` 下不同的目录。比较 `result.json` 的 `ever_success`、`final_success` 和 `integration_contacts`。物体可能先滑入目标区，随后又被推走。单点法向力也可能很低，而同一对物体间多个接触点的合力很大。

## 改变接触之后，任务还做得成吗？

[成人 S 码双臂折叠实验](docs/physics/fabric/adult/README.md)保留 34.39 g 小号对照。185 g、每指限力 8 N 和 227 g、每指限力 4 N 的成人款都通过固定布局复核，成人下摆挂衣后的主动解套仍未通过。

| 复测 | 物体对合力超过 500 N | 穿透超过 5 mm | 末步成功 |
| --- | ---: | ---: | ---: |
| Meta-World，900 条原策略轨迹 | 734 → 0 | 668 → 0 | 617 → 781 |
| LIBERO 系列，668 条已知穿透异常的示教迁移 | 196 → 0 | 668 → 0 | 95 → 80，限定闭合轻载后 89 |

表中是出现过相应事件的轨迹数。两组控制修正均需显式启用。LIBERO 对照保留了 7 条运行中拒绝的布局变更，机械臂在保护下也可能错过抓取。筛查阈值不代表硬件安全范围。[查看对照条件、首达与失败样例](docs/validation.md)。

## 一次松爪为什么不够

[收边试验](docs/folding-replay.md)将固定挂衣轨迹的全衣最大局部伸长从 52.78% 降到 34.58%。10 个随机布局中，按衣服位置调整抓点后有 2 次达到原判据，两次都出现双臂互碰与布面穿插，额外复核通过 0 次。

双层长袖上衣有时会挂在已经张开的夹爪上。对照两版使用完全相同的双臂输入，保护版暂停撤手，自动解套版在满足位姿和载荷条件时先向内退让，再上抬。控制器只改变执行器目标，原版判分逻辑照常运行。

![同一条折衣反例的双手法向接触载荷](docs/recovery.svg)

[正例动作](docs/physics/fabric/sewn/plan.csv)和[挂衣反例](docs/physics/fabric/sewn/counter.csv)均为本地设计的指令。挂衣反例从 20 分升至 100 分，主动作保持 100 分。两条轨迹都通过了额外的撤手与接触检查。[复现实验并查看物理限制](docs/validation.md#双臂折衣)。

## 支持范围

| 入口 | 范围 | 做了什么 |
| --- | --- | --- |
| [LIBERO 系列](emb/libero.py) | 130 个基础任务，Pro 480 条，Plus 10,030 条 | 加载上游任务和判据，可选初态净空和动态接触修正 |
| [RoboDojo](emb/dojo.py) | 42 个基础任务和 12 个随机变体 | 从布局重建双臂场景，提供上游参数映射、参考参数和柔性衣物 |
| [BEHAVIOR-1K](emb/bddl_scene.py) | 1,016 个独立构造场景，其中 1,010 个默认可判分 | 依据 BDDL 构建局部场景，六项仍缺判据 |
| [RoboCasa](emb/casa.py) / [RoboCasa365](emb/casa365.py) | 111 / 365 个厨房任务类 | 隔离两版运行环境，保留上游厨房采样与任务判定 |
| [Gymnasium-Robotics](emb/gym_tasks.py) | 73 个配置 | Fetch、Shadow Hand、Adroit 和 Franka Kitchen |
| [Meta-World](emb/metaworld.py) | 50 个任务 | 复跑上游策略，区分首达与末步，逐积分步测接触 |
| [robosuite](emb/native_tasks.py) | 19 个配置 | 直接运行单臂和双臂任务 |

数量按各套件的任务、变体或配置分别统计。能构建场景不保证目标可达。物理修正和重建场景的分数不能当作官方排行榜成绩。`reference` 是有来源或估算依据的一组参数，仍需实机标定。

## 自己渲染一帧

```bash
./run emb.prepare
./run emb libero_spatial 0 --camera agentview --size 512
./run emb libero_spatial 0 --renderer blender --camera agentview --size 768 --save-blend
```

最后一条需要安装 Blender，可用 `BLENDER_BIN` 指定可执行文件。Cycles 读取仿真末态并保存图像和可编辑场景。机器人外观默认采用硬件配色，`--appearance legacy` 可恢复早期配色。外观改变可能影响视觉策略的输入。

## 其余运行入口

- LIBERO-Pro 与 Plus 分别运行 `./run emb.prepare_variants pro` 和 `./run emb.prepare_variants plus`。先运行上面的 `emb.prepare`。
- RoboDojo 的原生入口为 `python3 -m emb.original native doctor`，需要另装上游 Isaac 环境。`./run emb.original mapped fold_clothes --episode 0` 在 MuJoCo 中映射已知参数并报告差异。资产和判分代码的准备步骤见[折衣复测](docs/validation.md#双臂折衣)。
- BEHAVIOR 使用 `./run physics.bddl_minimal /path/fresh --from-source /path/BEHAVIOR-1K` 从本地有权使用的 BDDL 与机器人文件构建输入目录，再运行 `./run emb.bddl_scene /path/fresh`。请勿导入受限场景包。
- 厨房环境见 `./run emb.prepare_casa --help` 与 `./run emb.casa365_setup --help`。

仓库只分发源码、许可声明和少量本地实验输入及图表。模型、上游任务和示教、渲染输出、完整的历史实验日志均未打包。部分批量分析脚本需要另外准备日志和动作数据，详见[复测说明](docs/validation.md)。`sha256sum -c SHA256SUMS` 可以核对本次导出的文件。
