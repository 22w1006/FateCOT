# 复现实验的数据与来源

## LARRY

数据来自 Weinreb 等的 [Lineage tracing on transcriptional landscapes links state to fate during differentiation](https://doi.org/10.1126/science.aaw3381)，使用体外实验的 LSK 起始群，D2 和之后的 Well 1。原始输入包括[归一化表达](https://kleintools.hms.harvard.edu/paper_websites/state_fate2020/stateFate_inVitro_normed_counts.mtx.gz)、[条形码矩阵](https://kleintools.hms.harvard.edu/paper_websites/state_fate2020/stateFate_inVitro_clone_matrix.mtx.gz)和[元数据](https://kleintools.hms.harvard.edu/paper_websites/state_fate2020/stateFate_inVitro_metadata.txt.gz)。归一化和 PCA 针对表达特征。克隆捕获数量保留细胞单位。

| 文件 | 含义 |
|---|---|
| [data/processed.npz](../data/processed.npz) | 45,066 个细胞的 50 维 PC 坐标、日期、条形码、类型及原始行号。D2、D4、D6 分别为 20,456、14,325、10,285 个细胞。 |
| [data/directions.npz](../data/directions.npz) | SW₂ 使用的固定投影方向 |
| [data/larry_centers.npz](../data/larry_centers.npz) | 由 D6 表达得到的 32 个去向簇及中心 |
| data/seed17 等 | 静态解和来源倍率，细节见[静态配对](../coupling/README.md) |
| checkpoints、assets/results.zip | 正式 5×256 网络和六组分支 SDE 输出，包括命运概率、计数、事件及逐克隆指标 |
| assets/baselines-*.zip | 基线的固定配对或抽样序列、权重与验证用轨迹。范围见[复现说明](baselines.md) |
| reports/inputs | 基线及 ODE 的逐种子、逐克隆记录，静态参考，旧容量参照，以及 579 个共享起点的 D6 票数和流预测 |
| plots/data | [图件源数据](../plots/README.md)。SPRING 用于展示，分数在原始表达 PC 空间计算 |

静态输入重新准备可使用 [预处理入口](../coupling/__main__.py)，额外环境为 anndata 0.12.10、scanpy 1.11.5。已有输入直接可用。该发布包没有逐基因表达矩阵或未观测细胞的真实单细胞结局。

## 结果解释

D6 的直接配对按真实终点类别汇总。条件路径和预测位置使用同日实测细胞的 15 近邻软判型。两种方式即使在终点也会有差异。D6 一致性按 579 个共享来源中预测和配对均有定义的共同子集统计。计算 [一致性复算程序](../reports/reproduce.py) 所用的 d6_plan_votes.npz 保留了基线完整配对矩阵乘以终点软类型矩阵后的共享行。此量足以核对一致性。

三种子为训练重复。实测数量受取样影响，零倍率不直接等于生物学死亡。完整比较参见[报告](../reports/report.md)。

## 署名与再分发

数据沿用来源研究的署名及适用条款。静态求解包含 [LEMON 的版权与许可文件](../coupling/native/vendor/lemon/COPYRIGHT)。本次整理未替作者指定项目开源许可证，也未做公开再分发授权核查。向公众发布前请由作者确认项目许可、处理后数据和外部结果的分发范围。
