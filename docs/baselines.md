# LARRY 五个基线与两种无噪声 ODE 对照

在仓库根目录运行 [baselines.py](../baselines.py)。首次使用发布的基线权重或训练样本时，脚本会将资源解压到 `build/cache/`。默认 CPU、双精度、单线程、种子 17、18、19。代码只读取本仓库中的数据和模型。用已有源表修改论文图片无需训练。

## 先核对轨迹，或导出六个克隆

~~~bash
python baselines.py verify --training
python baselines.py predict --examples-only --seeds 17
~~~

第一条命令用已发布权重重算 7 个模型的六个示例。对每个起点核对 D2、D4、D6 的 50 维坐标，有条件 ODE 核对该起点概率最大的去向簇。加上 `--training` 会额外重放五个基线各三个种子的前三次参数更新，对照原始日志的损失、梯度范数和学习率。

第二条命令输出 `build/baselines/examples/<method>/seed17/paths.npz`。以下代码读取指定克隆的前两个主成分。图中六个克隆为 2717、2437、1438、4868、4178、3400。

~~~python
import numpy as np

with np.load("build/baselines/examples/fc4_ode/seed17/paths.npz") as z:
    sel = z["clone"] == 1438
    xy = z["x"][sel, :, :2]  # 路径 × 201 个时间点 × 前两个主成分
    prob = z["prob"][sel]
~~~

`x` 保存原始 PC 单位下的 50 维坐标，时间索引 0、100、200 对应 D2、D4、D6。图集使用另行投影的可视化坐标。`row` 是 D2 数组的零起始行号。`code` 是去向簇编号，−1 表示无条件，32 表示零质量起点使用的零向量。`prob` 为给定起点下的路径权重，`g` 为起点终末倍率。给定去向的 ODE 按所有正概率簇展开，一条路径可以代表部分质量。

## 从发布权重推断全体细胞

~~~bash
python baselines.py predict --methods ot mmd fc4_ode --seeds 17
python baselines.py predict --device cuda
~~~

任选一条即可。默认运行七种方法的三个种子。全体推断需要 200 步 RK4，对 20,456 个 D2 起点运行，CPU 耗时较长。全量结果写到 `build/baselines/predictions/<method>/seed<seed>/`，不改动发布表格。

| 文件 | 用途 |
|---|---|
| `paths.npz` | 六个示例克隆的完整路径 |
| `positions_4.npz`、`positions_6.npz` | 全体预测点 x、来源行号 row、正权重 weight |
| `fates_4.npz`、`fates_6.npz` | 当日实测可见克隆的类型及预测组成 |
| `scores.csv`、`clones.csv` | 汇总与逐克隆评分，可对照[发布结果](../reports/tables/trajectory.csv) |

## 从固定配对重新训练

~~~bash
python baselines.py train --methods ot lineage moslin cospar mmd ode
python baselines.py predict --weights build/baselines/weights
~~~

训练和推断可同时用 `--seeds 17` 限定一个训练种子。重新训练时指定空的 `--out` 目录，后续用 `--weights` 选择相同目录。发布权重在基线资源包的 weights 下，重新训练写入 `build/baselines/weights`。已有训练文件受到保护。五个平衡模型以 CPU 训练，ODE 对照可以加 `--ode-device cuda`。原 ODE 对照的训练与全体推断使用 CUDA，设备切换可能带来微小数值差异。

| 训练参数 | 预测参数 | 训练数据与条件路径 |
|---|---|---|
| ot | ot | OT-CFM 使用精确 OT 配对和直线 |
| lineage | lineage | LineageOT-CFM 使用跨克隆惩罚的熵正则配对和直线 |
| moslin | moslin | Moslin 的配对和直线 CFM |
| cospar | cospar | CoSpar 的配对和直线 CFM |
| mmd | mmd | COT-MMD 使用逐种子平衡配对与形变拉回，对雅可比残差求平方均值 |
| ode | fc4_ode、fc4_ode_no_z | FateCOT4 ×4 配对，分别训练有 z 和无 z 的确定性 ODE，不加噪声及 SDE 漂移修正 |

每个主速度网络均为 5×256 SiLU。五个平衡模型每个种子训练 12,000 步，批量 256，Adam 初始学习率 0.001，余弦衰减至初始值的 1%，梯度范数上限 10。FateCOT4 ODE 沿用主模型的分阶段训练。单独训练的 ODE 与已训 SDE 关掉噪声后的轨迹可能不同。

## 可复现范围

- OT 和 LineageOT 的固定配对位于基线资源包的 inputs 下。COT-MMD 使用根目录 `data/seed*/balanced.npz` 及 `inputs/mmd_seed*/frame.pt`。该形变与 FateCOT4 非平衡形变分开保存。
- Moslin、CoSpar 两个完整采样文件合计约 2.8 GiB。随库提供训练所需的全部抽样结果，每种方法每个种子 3,072,000 对。导出时对有序分位索引做差分压缩，随后与原始配对的逐次抽样逐项比对。训练时恢复原抽样顺序及相同的时间。这些索引只能重放给定训练协议，不能用于其他种子、重求完整静态配对或重新计算任意配对统计。
- [baselines.py](../baselines.py) 的 `pack` 子命令可从 Moslin 累积分布或 CoSpar 稀疏矩阵重新生成压缩索引。原始矩阵、基线原始求解器以及从原始测序文件构建配对的流程不在本目录交付范围内。


如果手头有原始大矩阵，可以用以下命令重新导出抽样索引。输出目录中每个种子有一份压缩的抽样记录。导出后自动逐项比对全部抽样结果。

~~~bash
python baselines.py pack moslin path/to/cdf.npy --out build/repacked
python baselines.py pack cospar path/to/plan.npz --out build/repacked
~~~
