# FateCOT4

FateCOT4 用克隆条形码约束 D2 到 D6 的细胞配对，学习速度场，再用分支 SDE 模拟每个起点的后代。本仓库提供 LARRY 的三种子实验、五个基线和两个 ODE 对照。

[实验报告](reports/report.md) · [离线网页](reports/report.html) · [九页图集](reports/LARRY_5x256.pdf) · [画图指南](FIGURES.md) · [数学原理](docs/methods.md) · [完整复现步骤](docs/reproduction.md)

## 读代码

| 文件 | 从哪里开始读 |
|---|---|
| [model.py](model.py) | `FateCOT4` 定义速度场，`SpatialTeacher` 计算条件路径和速度，`Branching` 模拟分裂与消亡 |
| [train.py](train.py) | `Batches` 抽样配对，`Learner.step` 计算损失，`train` 依次训练主网络和零质量残差 |
| [predict.py](predict.py) | `run` 加载权重，生成 D4 和 D6 后代并保存结果 |
| [utils.py](utils.py) | `Endpoints` 读取表达、条形码、配对和增长倍率。此处也管理配置、随机实验参数与文件校验 |
| [metrics.py](metrics.py) | 计算表达距离、命运概率、克隆丰度和家系命中率 |
| [benchmark.py](benchmark.py) | 核验模型与数据，按实测细胞数加权，汇总三个种子的结果 |

随库已有静态配对。重求配对看 [coupling/](coupling/README.md)，重跑对照看 [baselines.py](baselines.py) 和[基线说明](docs/baselines.md)。[plot.py](plot.py) 和 [reports/](reports/report.md) 负责论文图表。

## 画图

使用 Python 3.11，在仓库根目录执行。画图只需 CPU，直接读取 [plots/data](plots/data) 和 [reports/tables](reports/tables) 中的发布数据。

```bash
python -m pip install -r requirements-figures.txt
python plot.py --lang en --out build/paper
```

共输出 13 套 PDF 和 PNG。中文图用 `--lang zh`。改图或提取单个克隆见[字段与示例](plots/README.md)。

## 复核论文数字

```bash
python -m pip install -r requirements.txt
python benchmark.py --mmd 4 --all
python -m reports.reproduce
python -m pytest -q
```

前两条复算命令读取已发布的三种子记录，分别核验两组 SDE 和整份报告。固定记录在 `assets/`，按需自动解压到 `build/cache/`。新生成的报告表格在 `build/tables/`。重新计算全体细胞的坐标级指标需要运行推断。

## 训练自己的模型

```bash
python train.py --mmd 4 --out runs/weights
python predict.py --mmd 4 --all --checkpoints runs/weights --out runs/predictions
python benchmark.py --mmd 4 --all --checkpoints runs/weights --results runs/predictions --out runs/scores
```

默认用 CUDA，训练与推断支持 `--device cpu`。主速度网络为 5×256，静态 β 固定为 1。训练同时得到两种速度场。[config.json](config.json) 设置 MMD 倍数和默认是否使用去向条件 z。默认 ×4、有 z。预测时可选 `--z`、`--no-z` 或 `--all`。改成 ×8 或 ×16 需要[重新求配对](coupling/README.md)并训练。

**评价口径**　主表 D4 用有 z 做中间插值，D6 用无 z 检查端点重建。两条轨迹分别从 D2 出发。D6 参与训练，D4 参与过模型选择。种子为 17、18、19。

[数据与许可](docs/DATA.md) · [基线与重放范围](docs/baselines.md) · [未分化偏差](reports/undifferentiated/report.md)
