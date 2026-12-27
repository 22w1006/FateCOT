# LARRY 5×256 画图指南

在含有 `plots/` 和 `reports/` 的根目录运行。绘图只读随包发布的 CSV，支持 CPU 离线重画，无需加载神经网络或训练数据。默认在 `build/figures/` 写 PNG 和 PDF，保留报告原图。改图时建议另选输出目录。

```bash
python -m pip install -r requirements-figures.txt
python plot.py --lang en --out build/paper
```

运行全部任务会生成 13 套 PNG 和 PDF。使用中文标签可指定 `--lang zh`。未指定时自动检查字体。支持 Noto Sans CJK SC、Droid Sans Fallback、苹方、黑体、微软雅黑。缺少中文字体时默认使用英文。PDF 采用 TrueType 字体，散点背景、热图和密度图层采用栅格图像。

| 任务 | 单独运行 | 图件 |
|---|---|---|
| 网络容量 | `python plot.py overview` | 3×64 与 5×256 结果对比 |
| 克隆组成 | `python plot.py heatmaps` | 静态配对、D4 / D6 条件路径、两天的生成轨迹与有无 z 消融 |
| 轨迹 | `python plot.py paths` | 六克隆 SDE 密度、六克隆 ODE、两个双命运克隆的 ODE 表达投影 |
| 家系 | `python plot.py families` | 六组配对模拟家系、25 个克隆的 D6 双命运命中率 |

每个任务均可追加语言和输出目录。[plot.py](../plot.py) 包含命令入口、网络容量图和热图。[trajectories.py](trajectories.py) 绘制轨迹、密度和单树家系。配色、字体、方法名和图片保存设置见 [style.py](style.py)。

## 画图数据

[D4 与 D6 按种子的实测和模型指标](../reports/tables/trajectory.csv)及[逐克隆得分](../reports/tables/trajectory_clones.csv.gz)与图中标注配套。以下文件均为带表头的 gzip 压缩 CSV，可直接用 pandas 或 R 读取。

| 文件 | 每行的含义 |
|---|---|
| [fates.csv.gz](data/fates.csv.gz) | 一个日期、阶段、方法、种子、克隆的类型比例。包含实测、FateCOT4 ×4 静态配对与条件路径、所有 5×256 轨迹结果 |
| [static_baselines.csv.gz](data/static_baselines.csv.gz) | 其余五种方法的静态配对与条件路径类型比例 |
| [observed.csv.gz](data/observed.csv.gz) | 一个实测细胞。含原始数据行号、日期、条形码、类型、SPRING 坐标及单核至中性粒表达轴 |
| [ode.csv.gz](data/ode.csv.gz) | 种子 17 的一条 ODE 路径在某一步的坐标。按方法、克隆及 path 分组，prob 为路径概率，code 为去向簇编号，无去向提示时为 −1 |
| [sde.csv.gz](data/sde.csv.gz) | 种子 17 的一次模拟在某一步的一名存活后代。每个起点 128 棵树，每隔 4 步保存一次分裂后的 SPRING 坐标，共 50 个时刻 |
| [trees.csv.gz](data/trees.csv.gz) | 每个示例克隆的一棵代表树。node 与 parent 在每组 method、clone、tree 内编号。根节点 parent 为 −1，children 是该步产生的后代数 |

**方法键**　ot、lineage、moslin、cospar、mmd 对应 OT-CFM、LineageOT-CFM、Moslin + CFM、CoSpar + CFM、COT-MMD。轨迹中 fc4、x4_no_z 是有 z、无 z 的分支 SDE，fc4_ode、fc4_ode_no_z 是独立训练的无噪声 ODE。静态表的 fc4 代表这四种版本共用的 ×4 配对。

**预测类型**　stage 为 coupling 时直接使用 D6 实测类型。CP 和 trajectory 使用同日 50 维表达空间的 15 个实测近邻估计。类型列以 p_ 开头。实测计数 n_obs 为当日该克隆的捕获量。克隆组成热图只显示当日有实测的共享克隆，D4 有 290 个，D6 有 422 个。丰度分析另用含全部 422 个克隆的逐克隆得分表。

## 示例一　取出 D4 热图矩阵，按报告顺序保存

```python
import numpy as np
from plot import load_panels

observed, predictions, scores = load_panels()
truth = observed.loc[4].filter(regex="^p_")
order = np.lexsort((truth.index, truth.values.argmax(axis=1)))
clone_ids = truth.index[order]
prediction = predictions.loc[("trajectory", 4, "fc4")].loc[clone_ids]
prediction.to_csv("D4_fc4_heatmap.csv")
```

[plot.py](../plot.py) 按日期和条形码对齐，对每个种子复算实测数量加权的命运 JS，核对[静态得分](../reports/tables/static.csv)及轨迹表。颜色显示各次运行的平均概率。图上 JS 和 W₂ 为各次运行先评分再取均值。先把概率取平均再算 JS 会得到另一个数值。

## 示例二　提取克隆 1438 的模拟后代

```python
import pandas as pd

cells = pd.read_csv("plots/data/sde.csv.gz")
clone = cells.query("clone == 1438 and method == 'fc4'")
print(clone.groupby(["step", "tree"]).size().unstack().mean(axis=1))
```

[trajectories.py](trajectories.py) 让每个采样时刻等权，该时刻内所有存活后代平分权重。同一行的有无 z 密度图用共同峰值归一和对数色阶。每行显示一个克隆，横轴和纵轴对应 SPRING，时间由 step 记录，0、100、200 步分别对应 D2、D4、D6。密度图中的后代无跨步个体 ID，不能直接连线。画亲子连线请用同一文件里的 `family_examples` 函数和 [trees.csv.gz](data/trees.csv.gz)。

表达轴 axis_mono_neu 将 50 维表达投影到 D6 单核均值（0）至中性粒均值（1）的连线，取值可超出这一区间。ODE 仅显示概率至少 1% 的路径，原始表和 W₂ 评分保留全部正概率路径。每条路径的 W₂ 使用原始 50 维坐标，投影仅供显示。

**家系解读**　对每个克隆，选取 D4 与 D6 家系数量到两天样本中位数绝对偏差之和最小的模拟，并列时取最小树号。两种 SDE 为该起点使用相同的分裂时刻。另用[全部 25 个实测多命运克隆](../reports/tables/tree_clones.csv)汇总三个种子的合格树及命中数。合格树在 D6 至少有两个存活后代，命中要求覆盖同克隆至少两种实测成熟命运。先在克隆内合并计数再按 D6 捕获数加权。

D4 为已知两端的中间插值。D6 参与训练，关闭 z 也只能检验端点重建。实测条形码关联同克隆细胞，图上的亲子关系来自模拟。全套绘图使用发布时的固定记录，训练新模型不会自动替换画图数据。
