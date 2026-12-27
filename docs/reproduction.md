# FateCOT4 复现步骤

请在仓库根目录执行以下命令。图件的原始数值和绘图命令见[画图指南](../FIGURES.md)。

## 复核发布成绩

推荐 Linux、Python 3.11。已在 PyTorch 2.11.0 双精度环境测试。使用与本机兼容的 PyTorch 构建，依赖版本见 [requirements.txt](../requirements.txt)。使用常规 Python 模式，保留断言检查。

~~~bash
python -m pip install -r requirements.txt
python -m reports.reproduce
python benchmark.py --mmd 4 --all
python -m pytest -q
~~~

首次访问时，程序把 assets 内的结果记录或基线资源解压至 build/cache。删除缓存后再次运行即可恢复。第一条复算命令从逐种子记录、逐克隆评分、家系及起点类型分布生成 10 张 CSV，与存档核对后重新渲染核验 14 张 Markdown 数值表。网络参数说明表单列。输出在 build/tables 和 build/tables.md。第二条校验六组 SDE 的输入、权重、抽样事件与命运指标，写到 outputs/x4/benchmark。以上步骤无需重新训练。

| 5×256 分支 SDE | 全体 SW₂ | 克隆 W₂ | 命运 JS |
|---|---:|---:|---:|
| D4，主比较有 z | 0.30010 | 10.6917 | 0.07412 |
| D6，主比较无 z | 0.04745 | 10.8756 | 0.11649 |

[配置](../config.json)中单次预测默认开启 z。已知 D2、D6 时，D4 作为插值，D6 作为端点重建。主表 D4 用有 z、D6 用无 z。两个网络独立从 D2 运行至 D6。D6 已参与配对与训练，关闭 z 仍然使用起点倍率。D4 此前参与了模型选择。

## 重跑分支模型

默认的 5 层、每层 256 个单元指**主速度网络**。零质量残差和辅助增长率网络为 3×64。两阶段 MMD 倍数统一，静态 β 固定 1。正倍率按对数增长，零倍率线性消亡。200 步随机 Heun，每个起点模拟 128 棵树，二分裂后新增后代在有 z 时重抽去向。

已有权重默认在 checkpoints。若只想重新预测，第一条命令即可。第三和第四条读取各自新目录。训练默认使用 CUDA，使用 `--device cpu` 可切换设备，耗时和随机数流会变化。训练、推断按种子串行执行。

~~~bash
python predict.py --z --seeds 17 --out runs/replay
python train.py --mmd 4 --out runs/weights
python predict.py --mmd 4 --all --checkpoints runs/weights --out runs/predictions
python benchmark.py --mmd 4 --all --checkpoints runs/weights --results runs/predictions --out runs/scores
~~~

选择 `--z`、`--no-z` 或 `--all`。每次训练同时产生两套速度网络。已有完整预测会被验证和跳过，如需重新计算请选空的输出目录。需保存完整 D4、D6 后代坐标时加 `--save-snapshots`，每种子每配置约 1.2 GiB。文件 tips_4.npz 和 tips_6.npz 含 50 维坐标 x、D2 零基行号 row 和树号 rep。

## 从脚本查询速度

下例演示如何加载有 z 的速度场。输入是标准化后的 50 维表达和一个指定的 D6 簇中心。这里选择第一个簇用于展示接口。正式模拟由模型按配对抽取去向，并根据来源倍率生成后代。

~~~python
import torch
from model import FateCOT4
from utils import Endpoints, ROOT

data = Endpoints(ROOT / "data", seed=17, mmd=4)
path = ROOT / "checkpoints" / "seed17" / "latent.pt"
velocity = FateCOT4.from_checkpoint(path, seed=17, device="cpu", arm="latent")
x = torch.from_numpy(data.x[:1])
z = torch.from_numpy(data.centers[:1])
print(velocity(x, 0.0, code=z).shape)
~~~

无 z 使用同目录的 E.pt，指定 arm="strong"，调用 velocity(x, 0.0)。残差只用于零质量来源，批量查询时把这些来源排到最后并传入相应的 nzero。

## 重求配对及重训对照

配对验证与固定输入的基线核验可独立运行。静态求解完整重跑需要 C++17 编译器及足够主存，资源说明见[求解器文档](../coupling/README.md)。

~~~bash
python -m coupling --smoke
python baselines.py verify --training
python baselines.py predict --examples-only --seeds 17
~~~

重求 ×4 时运行以下命令。后续训练、预测和评分均指定 `--data runs/static`，评分再指定 `--static-scores runs/static_scores.csv`。更换 MMD 倍数为 8 或 16 时也要重求配对并重新训练，包内的 5×256 权重只有 ×4。

~~~bash
python -m coupling --mmd 4 --out runs/static
python -m coupling.score --mmd 4 --data runs/static --out runs/static_scores.csv
~~~

[五个基线与两个 ODE 对照](baselines.md)具有独立的训练和预测入口。Moslin、CoSpar 保留原三种子全部训练抽样序列，未捆绑完整大配对或这两个外部算法的原始求解器。可重放已发布的训练过程，不能用这些索引生成任意新种子的配对。

## 复现边界

- [报告原表](../reports/tables)与[精简输入](../reports/inputs)独立于训练工作目录。复算使用全量运行导出的 SW₂、逐克隆 W₂、JS 与谱系评分，重新聚合克隆指标、重抽样区间、命运一致性及家系命中率。重新计算全体坐标级别的指标需重新推断。
- [数据来源与文件说明](DATA.md)描述 LARRY 输入、原始数据准备、第三方代码和范围。首发包只覆盖 LARRY，其他生物系统和下游分析属于后续工作。
- Git 提交代码和发布数据时使用本目录，排除 build、outputs、runs 等生成物。仓库内的 assets 是固定输入，须一并提交。仓库外的两个分发压缩包无需提交。
