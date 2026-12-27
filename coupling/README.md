# FateCOT4 的静态配对与条件路径

**两阶段共用按 D6 克隆数量加权的 MMD 系数，默认 ×4。** 正式模型可调整 MMD 倍数 $k$ 和去向条件 $z$。静态求解只受前者影响，使用 D2 和 D6 的表达坐标与克隆编号，D4 仅用于评分。相同倍数和种子下，开启或关闭 $z$ 共用同一组配对、起点倍率和条件路径。

优化直接使用参考倍率 $H=h$，质量路径从每个起点的一个细胞开始连续变化。按早期记号，二者分别等价于 $\beta_{\rm static}=1$ 和 $\beta_{\rm path}=0$。两项已固定，无需传入 $\beta$。

## 快速复算

从代码库根目录执行。随库附带三个种子的静态解。第一条命令校验阶段参数、形变的可逆性、簇中心和质量约束。第二条另外重算 D6 聚类、几何项和 MMD，对照[定稿的各项数值](released.csv)。第三条在 CPU 上重算全部九条[静态成绩](../data/static_scores.csv)，每个种子输出 D6 配对、D6 条件路径（CP）和 D4 条件路径各一行。

~~~bash
python -m coupling --check-only
python -m coupling --verify
python -m coupling.score --out outputs/static_scores.csv
~~~

[计分程序](score.py)的 `--data` 可指定另一套静态解。上述命令将复算结果单独存放，追加 `--clones outputs/static_clones.csv` 可同时导出逐克隆成绩。验证原生求解器和断点恢复时，可运行 `python -m coupling --smoke`。这条命令另外在包含 62 个起点、43 个终点的合成数据上完整执行一轮小规模拟合。

### 如何在自己的程序里调用

从仓库根目录运行以下代码，加载第一个种子的变换。形变作用在标准化后的表达坐标上。

~~~python
from pathlib import Path
import torch
from coupling import StaticSettings, check_inputs, load_static, read_endpoints

data = Path("data")
check_inputs(data, [17], StaticSettings(4))
frame, norm = load_static(data / "seed17")
_, (x, y, left, right, _) = read_endpoints(data)
with torch.no_grad():
    mapped = frame(torch.from_numpy(x))
~~~

| 代码 | 从哪里开始读 |
|---|---|
| [对外接口与拟合流程](__init__.py) | `build` 按种子组织训练，`StaticSettings.weights` 和 `build_growth_prior` 分别给出监督权重与增长先验 |
| [OT 和形变工具](utils_ot.py) | `COTFrame` 定义形变与逆变换，`load_static` 加载已训练的形变 |
| [非平衡传输](transport.py) | `fit_joint` 交替求解形变与传输，`refine` 固定各起点质量后继续优化去向 |
| [辅助平衡配对](utils_mmd.py) | `fit_coupling` 在全部起点上求解平衡 COT-MMD，给零质量起点提供运动监督 |
| [命令行与校验](__main__.py) | `prepare` 处理原始计数，`verify` 重算目标值，`smoke` 运行小规模测试 |
| [评分](score.py) | `score` 返回三个种子的配对和条件路径结果 |

## 1　从端点计数估计增长先验

记 $N,M$ 为 D2、D6 细胞总数，$A_c,B_c$ 为两个时刻中共享克隆 $c$ 的细胞数。每个起点的初始质量为 1。表达坐标使用两个训练时刻合并后的均值和公共均方根尺度进行标准化。

若起点 $i$ 属于共享克隆 $c$，先给它参考倍率 $h_i=B_c/A_c$。对缺少两端条码监督的起点，依赖 D2 表达邻近性来估计参考倍率。[图先验](__init__.py)使用 15 近邻图，边权为高斯相似度，带宽取各点第 15 邻距离的中位数。取两个方向权重的较大值，得到对称邻接矩阵 $W$。记 $D$ 为度矩阵，令

$$
L=\frac{D-W}{\sum_i D_{ii}/2}.
$$

这样 $h^\top Lh$ 就是每条无向边两端倍率差的平方按边权求出的加权平均。固定所有已知参考倍率，再对其余起点求解

$$
\min_{h\ge0,\ \sum_i h_i=M}
h^\top Lh+\frac{1}{N}\left\|h-\frac MN\mathbf 1\right\|^2 .
$$

第一项使相近的起点有相似的参考倍率。第二项在缺少局部约束时把倍率拉向全体平均值。后续优化用 $h$ 构造软惩罚，最终倍率 $G_i$ 仍由配对决定。克隆内各起点可以有不同的 $G_i$，只要求合计值等于 $B_c$。

## 2　两个阶段使用相同的 MMD 权重

[权重函数](__init__.py)在求解前根据两个端点计算一次完整向量。设 $\mathcal C$ 为共享克隆的集合，横线表示在 $\mathcal C$ 上取算术平均。

$$
r_c=\frac{B_c/M}{A_c/N},\qquad
\lambda_c=k\bar r\frac{B_c}{\bar B},\qquad k\in\{4,8,16\}.
$$

这里 $r_c$ 只用于确定平均监督强度。每个克隆内部的实测和预测命运分布先各自归一化，$\lambda_c$ 再让克隆对损失的贡献随 D6 细胞数增加。LARRY 有 422 个共享克隆，$\bar r=7.96548$，$\bar B=4.71801$，在默认 $k=4$ 时，两个阶段的平均 $\lambda_c$ 均为 31.86193。计算时保留全部 D2 起点，固定倍率阶段剔除零质量行后依然沿用原向量。

设传输矩阵为 $P$，行和 $G=P\mathbf1$，列和 $P^\top\mathbf1=\mathbf1$，要求 $P\ge0$ 且 $\sum_{i\in c}G_i=B_c$。形变为 $S$。在给定 $S$ 的一次联合求解中，[求解器](transport.py)最小化

$$
\frac{\langle C_S,P\rangle}{M}
+\frac{1}{|\mathcal C|}\sum_{c\in\mathcal C}\lambda_c\,e_c^\top K e_c
+\frac1N\|G-h\|^2+0.1\,G^\top LG,
$$

其中

$$
C_{S,ij}=\|S(x_i)-y_j\|^2
+\frac{1-\alpha}{\alpha}\|S(x_i)-x_i\|^2,\qquad
e_{cj}=\frac{\sum_{i\in c}P_{ij}-\mathbf1[j\in c]}{B_c}.
$$

取 $\alpha=0.95$。$e_c$ 是在 D6 细胞支撑集上，克隆预测与实测概率的差。$K$ 为三个高斯核的均值。用种子 2027 无放回抽取 1,024 个 D6 细胞，分别将非零两两距离的中位数乘以 0.5、1 和 2，得到三个带宽。

1. [联合求解](transport.py)使用克隆内平衡 OT 质心预训练形变 300 步。接着做七轮传输求解，在相邻两轮之间各更新形变 200 步。每轮传输最多进行 30 次完全校正 Frank–Wolfe 更新。清除最后行和小于 $10^{-12}$ 的数值残余，保留正质量行内的微小边。
2. [固定倍率求解](transport.py)冻结 $S,G$，从第一阶段的正质量行开始补充最多 30 次更新。两个涉及 $G$ 的惩罚此时均为常数。每轮有迭代上限，因此即便两阶段采用同一组 $\lambda_c$，第二阶段仍可继续改善配对。
3. [辅助平衡配对](utils_mmd.py)为 $G_i=0$ 的来源提供完全消亡前的运动监督。这一步沿用平衡 COT-MMD 的克隆等权损失，强度固定为 1。它只决定这些起点向哪里运动，D6 质量仍为零。另由 D6 表达坐标生成 32 个去向簇，使用 K-means++、10 次初始化、种子 1701 和容差 $10^{-5}$。有 $z$ 的速度网络才使用去向条件。

[默认 ×4 的求解记录](released.csv)显示，三个种子的最后一次联合求解与固定倍率求解都用完了 30 次更新。固定倍率阶段的相对间隙介于 $1.72\times10^{-4}$ 和 $1.74\times10^{-4}$ 之间，尚未达到 $10^{-5}$ 的停止阈值。行列质量的最大误差低于 $10^{-13}$，说明边缘约束得到满足。目标最优性还需单独判断。

## 3　配对和条件路径怎样计分

D6 配对用终点细胞的实测类型直接汇总各克隆去向。D6 条件路径停在相同坐标，用当日 15 近邻的类别比例判型。两者的空间分布相同，因此全体 SW₂ 和克隆 W₂ 相同，命运 JS 可以不同。

D4 条件路径使用全部配对边。对每条边 $(i,j)$，在标准化坐标中求解 $u+S(u)=S(x_i)+y_j$，再还原到实测的 50 维坐标。对正质量起点，用 $P_{ij}/G_i$ 给条件去向赋概率，并乘以当时质量 $\sqrt{G_i}$。零质量起点的条件去向来自辅助平衡配对的行归一化，D4 质量为 $1/2$。这两项分别来自正倍率起点的 $G_i^t$ 和零倍率起点的 $1-t$，在 $t=1/2$ 处取值。

全体 SW₂ 使用全部细胞和 128 个固定投影。克隆 W₂ RMS、命运 JS 和计数 MAE 按该日实测细胞数加权。丰度 TV 在 422 个共享克隆中比较归一化后的数量份额，D4 未检出的克隆也计入。这些分数衡量配对和完整条件路径，后续生成轨迹需要单独评价。

## 4　从头拟合静态解

默认 ×4 可在独立目录从头复算。

~~~bash
python -m coupling --mmd 4 --data data --out outputs/static --seeds 17 18 19
python -m coupling.score --data outputs/static --out outputs/static_scores.csv
~~~

切换到 ×8 时，联合求解和固定倍率求解必须同时使用新权重。随库仅提供 ×4 的静态解。×8 和 ×16 需要重算配对并重新训练速度网络。以下示例在独立目录重算 ×8，避免覆盖已有结果。逐项对照 `released.csv` 的命令仅适用于默认 ×4。

~~~bash
python -m coupling --mmd 8 --out runs/refit8/data
python -m coupling.score --mmd 8 --data runs/refit8/data --out runs/refit8/static_scores.csv
~~~

在新目录运行可保留随库解。按同一组参数重跑会复用已完成的阶段。每个种子的重训输出保留对应诊断，`.work` 目录用于恢复。输入摘要和静态设置不匹配时会拒绝复用。若只重训单个种子，使用 `--seeds 17`。全部三个种子就绪后再执行上面的评分命令。

| 文件 | 内容 |
|---|---|
| `processed.npz` | 三个日期的表达坐标、条码和类型信息 |
| `directions.npz` | 评价全体 SW₂ 的固定投影 |
| `larry_centers.npz` | D6 去向簇中心与簇编号 |
| `seed17/static.json`、`seed17/refine.json` | 两个阶段的参数与求解诊断 |
| `seed17/frame.pt` | 可逆形变和表达坐标变换 |
| `seed17/growth.npz` | 每个 D2 起点的 D6 质量倍率 |
| `seed17/joint.npz`、`seed17/coupling.npz` | 联合阶段和固定倍率阶段的配对 |
| `seed17/balanced.npz` | 辅助平衡配对，行和为 $1/N$，列和为 $1/M$ |

完整静态训练按种子顺序使用 CPU，需 Linux、Python 3.11 或更新版本及支持 C++17 的 g++。代码随附 [LEMON 头文件及版权说明](native/vendor/lemon/COPYRIGHT)。全体 D2 × D6 代价矩阵约 1.57 GiB，D6 × D6 核矩阵约 0.79 GiB，此外需要临时矩阵和候选计划缓存。

### 从原始表达矩阵准备 50 维坐标

已有[处理好的数据](../data/processed.npz)时可跳过。另行准备原始数据需安装 anndata、pandas 和 scanpy。将 `stateFate_inVitro_normed_counts.mtx.gz`、`stateFate_inVitro_clone_matrix.mtx.gz`、`stateFate_inVitro_metadata.txt.gz` 放在 raw 目录。要对照本报告复算全体 SW₂，还需复制[固定投影方向](../data/directions.npz)。

~~~bash
python -m coupling --prepare raw prepared/processed.npz
cp data/directions.npz prepared/directions.npz
python -m coupling --data prepared --out outputs/from_raw
~~~

[预处理程序](__main__.py)选取 Lin-Kit+Sca1+、Well 0 和 1、D2、D4 和 D6 的细胞。按细胞将表达总量缩放到一万后做 log1p。只用 D2 和 D6 筛选至少 20 个细胞中表达的基因，按 Seurat 离散度选取 2,000 个高变基因。用种子 2027 拟合中心化的 50 维 PCA，再投影全部日期。每个起点始终按一个细胞计数。
