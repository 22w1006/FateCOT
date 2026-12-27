# FateCOT4 · 合作者画图入口

**当前可用的是 LARRY 上的 5×256 三种子结果。** 打开[离线网页](reports/report.html)、[原报告](reports/report.md)或[九页 PDF](reports/LARRY_5x256.pdf)查看原始版式。每张图都另有 PDF 和 PNG。建议保留参考文件，在新的输出目录改图。

## 从源表重画

在包含 plots 和 reports 的目录中，使用 Python 3.11。只需 CPU，不需要下载原始测序数据、模型或安装 PyTorch。

~~~bash
python -m pip install -r requirements-figures.txt
python plot.py --lang en --out build/paper
~~~

完整输出为 13 张图的 PNG 和 PDF 各一份。中文图用 `--lang zh`，需安装中文字体。只做一类图，可用 `python plot.py heatmaps`、`python plot.py paths`、`python plot.py families` 或 `python plot.py overview`。详见[画图脚本与字段说明](plots/README.md)。

| 要画的内容 | 先看哪张图 | 直接读取的文件 |
|---|---|---|
| 网络规模、总体与克隆指标 | [容量对照](reports/figures/capacity.pdf) | [逐种子评分](reports/tables/trajectory.csv)、[均值和标准差](reports/tables/trajectory_summary.csv)、[宽度差值](reports/tables/capacity_change.csv) |
| 配对与条件路径 | [Coupling](reports/figures/coupling_six_methods.pdf)、[CP D4](reports/supplement/cp_d4.pdf)、[CP D6](reports/supplement/cp_d6.pdf) | [静态分数](reports/tables/static.csv)、[模型和实测比例](plots/data/fates.csv.gz)、[基线静态比例](plots/data/static_baselines.csv.gz) |
| D4 / D6 命运组成 | [D4](reports/figures/prediction_main_d4.pdf)、[D6](reports/figures/prediction_main_d6.pdf) | [实测与预测类型比例](plots/data/fates.csv.gz)、[逐克隆数值](reports/tables/trajectory_clones.csv.gz) |
| 有无 z、ODE 与 SDE | [D4 消融](reports/figures/fatecot4_ablation_d4.pdf)、[D6 消融](reports/figures/fatecot4_ablation_d6.pdf) | [配对差及 95% 区间](reports/tables/paired.csv)、[起点和克隆一致性](reports/tables/alignment.csv) |
| 六克隆轨迹 | [SDE 密度](reports/figures/sde_density_128.pdf)、[ODE](reports/figures/ode_clones_2717_z_comparison.pdf)、[双命运](reports/figures/ode_dual_z_comparison.pdf) | [SDE](plots/data/sde.csv.gz)、[ODE](plots/data/ode.csv.gz)、[实测坐标](plots/data/observed.csv.gz) |
| 分裂与双命运 | [示例树](reports/supplement/family_examples.pdf)、[共现率](reports/supplement/family_hits.pdf) | [亲子记录](plots/data/trees.csv.gz)、[25 个克隆逐种子结果](reports/tables/tree_clones.csv) |
| 未分化偏差 | [诊断报告](reports/undifferentiated/report.md) | [分组统计](reports/undifferentiated/groups.csv)、[逐克隆记录](reports/undifferentiated/clone_seed.csv) |

## 数据读法

~~~python
import pandas as pd

scores = pd.read_csv("reports/tables/trajectory.csv")
print(scores.groupby(["method", "day"])[["sw2", "w2", "js", "tv"]].mean())
fates = pd.read_csv("plots/data/fates.csv.gz")
print(fates.query("clone == 1438 and stage == 'trajectory' and method == 'fc4'"))
~~~

R 可直接使用 `read.csv(gzfile("plots/data/fates.csv.gz"))`。字段 `p_*` 为克隆内概率，`n_obs` 为该日实测数。不要用行号代替 clone。每个日期和静态阶段必须分别筛选。密度图的散点没有跨时刻个体编号，画母女关系只用亲子记录。

| 键 | 含义 |
|---|---|
| ot、lineage、moslin、cospar、mmd | OT-CFM、LineageOT-CFM、Moslin + CFM、CoSpar + CFM、COT-MMD |
| fc4、x4_no_z | 轨迹表中为分支 SDE 有 z、无 z。静态表中的 fc4 是四种变体共用的配对 |
| fc4_ode、fc4_ode_no_z | 单独训练的 ODE 有 z、无 z |
| fixed | 只计算一次的静态配对，不复制成三个种子 |

**图注口径**　主比较 D4 选有 z，D6 选无 z，两条轨迹分别由 D2 积分。若要声称同一条轨迹跨时点，请选同一方法键。D4 用于开发验证，D6 参与训练。不能把重建写成未见克隆的前瞻预测。

D4 共享组内有 290 个检出克隆、634 个细胞，D6 有 422 个、1,991 个。克隆内 JS 和 W₂ 按评价日实测数量加权，逐种子计分后取平均。丰度 TV 在全部 422 个共享克隆上计算。三种子反映训练波动。六克隆轨迹示例来自种子 17，SDE 每起点 128 棵模拟树，亲子关系没有单细胞真值。跨方法热图中的类型组成已取种子均值，不能直接用热图均值替代逐种子评分。

目前没有在本包发布 CLADES、cHSPCTrack、CellTag、留出新克隆、驱动基因或扰动的新模型结果。
