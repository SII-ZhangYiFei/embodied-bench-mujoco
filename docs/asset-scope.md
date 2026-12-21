# 代码、模型和演示的来源

本项目的自有代码采用 [MIT 许可证](../LICENSE)，版权归 SII-ZhangYiFei。上游代码、模型、任务定义和演示按各自条款使用。下表列出已核对的版本和本次分发边界。

## 源码仓库

只包含适配器、选定的本地实验脚本、依赖锁、第三方声明和复跑所需的少数本地数值文件。上游模型、场景、录制动作、评测语料、截图、视频和 Git 历史均不随包分发。下载前应按上游对实际所用文件的条款核对用途。包内的声明只适用于对应上游部分。

| 来源 | 核对依据 | 使用范围 |
| --- | --- | --- |
| MuJoCo 4.2.0 | [Apache 2.0](LICENSE-MuJoCo) | 安装依赖，未打包引擎或模型库 |
| LIBERO 和 PRO | [LIBERO 8f1084e](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/LICENSE) 与 [PRO eafdb80](https://github.com/Zxy-MLlab/LIBERO-PRO/blob/eafdb809426b13153aa1e4c42d6601844217dfec/LICENSE) 的 [MIT 声明](LICENSE-LIBERO)相同 | 两套运行时均在本机准备。[原始演示库](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets)标记 Apache 2.0，[PRO 数据](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro)标记 CC BY 4.0 |
| LIBERO-Plus | [4976dc3](https://github.com/sylvestf/LIBERO-plus/tree/4976dc30028e805ff8094b55501d532c48fec182) 的检出目录未找到顶层许可文件。[资产库](https://huggingface.co/datasets/Sylvest/LIBERO-plus)标记 MIT | 数据卡不能确认整套代码和每个外部资产的权利。源码包不含该仓库的代码副本、布局、扰动清单和图片 |
| RoboDojo | [代码 d419d61](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/LICENSE) 为 [MIT](LICENSE-RoboDojo)。[数据卡](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo)标记 Apache 2.0 | USD、材质、演示文件、模型与官方评分代码在本机准备。源码包只保留本地生成的折衣指令和单件衣物的测量摘要 |
| BEHAVIOR | [BDDL3](https://github.com/StanfordVL/BEHAVIOR-1K/blob/26f2c7ef7b9cf96bd0414f81e1e751e493762779/bddl3/LICENSE) 的 [MIT 声明](LICENSE-BDDL)与 [R1 机器人包](https://huggingface.co/datasets/behavior-1k/omnigibson-robot-assets)的数据卡分别核对 | 运行 `bddl` 使用独立构造场景。原始场景包和历史挑战模板不在分发范围内 |
| robosuite 与 RoboCasa | [robosuite 1.4.1](LICENSE-robosuite) 和 [RoboCasa 1.0](LICENSE-RoboCasa365) 使用 MIT 并另提及 MuJoCo。[旧版厨房](https://github.com/robocasa/robocasa/tree/0eae0634a61ad2be33962c9de7000a2dd1ee573f)由使用者单独准备 | [RoboCasa 资产](https://huggingface.co/datasets/robocasa/robocasa-assets)及 [NVIDIA 厨房资产](https://huggingface.co/datasets/nvidia/PhysicalAI-Kitchen-Assets)标记 CC BY 4.0。使用者如再分发须核对作者、来源、修改说明和各物件单独声明 |
| Meta-World 3.1.2 | [发行包](https://pypi.org/project/metaworld/3.1.2/) 的 [MIT 声明](LICENSE-MetaWorld) | 本地隔离安装。使用上游策略、模型与奖励，分发本项目的参数修正实现 |
| Gymnasium-Robotics 1.4.2 | [代码 MIT](LICENSE-GymnasiumRobotics)，[模型另有说明](LICENSE-GymnasiumAssets)，包含 Fetch、Shadow 和 Vikash Kumar 的来源与许可 | 上游模型与纹理在依赖中加载，不把包级 MIT 推定为全部机器人模型的许可 |

[闭环评测](physics/protocol/policy.md)只分发本项目的通信与推理示例、测量结果和哈希。SmolVLA、分词器、LeRobot 运行环境、训练数据和示教动作不随包分发。模型和数据的使用分别遵循其来源条款。

## BEHAVIOR 的边界

[固定版本的数据协议](https://github.com/StanfordVL/BEHAVIOR-1K/blob/26f2c7ef7b9cf96bd0414f81e1e751e493762779/OmniGibson/omnigibson/utils/asset_utils.py#L478-L489)对 BEHAVIOR Data Bundle 限定了非商业学术研究、OmniGibson 内使用及再分发。未将该授权延伸到 MuJoCo。挑战赛任务实例目录单独检查，工作站副本 README 中未找到明确的再分发授权，不能因此推定它与 Data Bundle 适用同一协议。两类数据、旧元数据实验和派生展示一并排除。

`physics.bddl_minimal` 仅复制公开问题定义、类别及规则、R1 Pro 机器人模型至独立目录，并在复跑后核验清单。旧版 `behavior` 的接口要求单独取得可用于相应场景的模板和几何元数据。不要把受限数据包作为输入。独立重建结果只说明本地任务的可执行程度。

## 视觉策略

[闭环对照](physics/revision/vision.md)包含自有适配代码、检查点文件摘要和运行统计。OpenPI、SmolVLA 的实现、模型权重、分词器、训练数据和相机图像均未打包。实验所用的第三方软件、模型与仿真资源须单独取得，分别遵守其使用条款。仓库的 MIT 许可只覆盖本项目有权许可的内容。

## 核对方式

源码版在根目录运行 `sha256sum -c SHA256SUMS` 可检查已列出的文件是否与导出清单一致。开发仓库另行扫描历史文件与压缩日志。哈希清单不含上游模型或本地缓存，也不能判定第三方授权。安装和下载前请核对实际使用的版本、文件来源及相应条款。
