# AdaptiveGenRec

**基于增量价值预测的生成式商品召回与自适应融合**

[English](README.md) · **简体中文**

[研究方法](#研究方法) · [实验结果](#实验结果) · [快速开始](#快速开始) · [实验复现](#实验复现) · [研究局限](#研究局限)

## 项目概述

生成式召回可能补回遗漏的商品，也可能重复召回基础列表中的目标，甚至挤掉原本会命中的商品。当生成调用次数和推荐列表长度均受限时，如何识别最有可能从生成式召回中获益的请求，是决定系统整体效果的关键。

AdaptiveGenRec 基于 [MiniOneRec](https://github.com/AkaliKong/MiniOneRec/tree/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1) 提供的语义 ID（Semantic ID，SID）和数据切分，研究下一商品推荐中的生成预算分配问题。请求级路由器估计将候选来源从热门商品切换为生成模型后，最终列表命中概率的变化。商品级排序器进一步决定保留和替换哪些商品。

**主要结果**　在 Amazon Industrial and Scientific 的 4,405 条测试请求中，系统为 2,202 条请求分配 Qwen 生成候选，离线 **HR@20 达到 18.46%**，较相同调用预算下随机分配的期望值提高 **0.261 个百分点**。

## 主要工作

- **请求级路由**　仅使用生成前可见的特征，分别预测新增命中和损失命中的概率，按预期净收益分配生成预算。
- **候选动态替换**　保护排名靠前的商品、长尾商品和多路共同召回的商品，逐请求确定其余位置的替换数量。
- **配对评估**　在相同请求上回放两种候选补充策略，区分保留原有命中和补回遗漏商品对最终结果的贡献。

## 研究方法

![用户历史经 SID 与 ItemCF 形成基础列表，路由器选择 Qwen 或热门候选，重排后输出 Top 20。](docs/figures/framework-zh.svg)

**图 1　召回与自适应融合流程**　路由器根据生成前可见的特征分配调用预算。商品级排序器独立确定每条请求的替换数量。

### 基础召回与生成式召回

[基础召回模块](src/adaptivegenrec/recall.py)分别根据 SID 前缀和商品共现关系检索候选，通过倒数排名融合（RRF）构建基础列表。[生成模块](src/adaptivegenrec/generation.py)对 Qwen2.5-0.5B 进行 LoRA 微调，联合训练下一商品 SID 预测和商品标题到 SID 的映射。推理时使用前缀树约束 Beam Search（束宽 32），将合法 SID 映射为商品并过滤已交互商品。

### 增量价值估计与调用预算分配

令 $Y_g$ 和 $Y_p$ 分别表示使用生成候选和热门候选补充基础列表后，目标商品是否进入重排后的 Top 20。给定生成前可见的请求特征 $x$，预期命中率增量为

$$
\Delta(x) = \mathbb{E}[Y_g-Y_p \mid X=x]
= P(Y_g=1,Y_p=0 \mid x) - P(Y_g=0,Y_p=1 \mid x).
$$

[路由器](src/adaptivegenrec/routing.py)采用两个逻辑回归模型分别估计上式中的新增命中概率与损失命中概率。模型使用 15 维特征，包括近期兴趣集中度、商品热度、ItemCF 得分和基础召回两路候选的重合度等。训练时按用户分组进行五折交叉拟合。

设第 $f$ 折包含 $N_f$ 条请求，生成调用名额为 $B_f$，$z_i=1$ 表示为请求 $i$ 分配一次 Qwen 调用。若单次调用成本相同，选择预期净收益最高的 $B_f$ 条请求，即可得到下式的最优解。

$$
\max_z \sum_i z_i\widehat{\Delta}(x_i)\quad \text{s.t.} \quad \sum_i z_i=B_f, \quad z_i\in\{0,1\}.
$$

### 商品级动态替换

生成分支与热门分支分别训练[商品级排序器](src/adaptivegenrec/ranker.py)。系统固定基础列表前 10 位，同时保留长尾商品以及两份列表共同召回的商品。排序器将得分最高的新候选与得分最低的可替换商品依次配对，选择累计得分增量最大的替换数量，允许保留原列表。

## 实验结果

### 固定调用预算下的请求路由

排除目标商品已出现在可见历史中的请求后，Industrial 测试集包含 1,983 名用户的 4,405 条请求。每条请求对应一个目标商品，HR@20 表示目标进入最终 20 件商品的请求比例。目标不在训练期商品目录中的 146 条请求按未命中计入评估。

| 策略 | 模拟 Qwen 调用次数 | 命中次数 | HR@20 |
|---|---:|---:|---:|
| SID + ItemCF 基础列表 | 0 | 748 | 16.98% |
| 全部使用热门补充 | 0 | 799 | 18.14% |
| 全部使用生成补充 | 4,405 | 804 | 18.25% |
| 随机分配（50%，期望值） | 2,202 | 801.50 | 18.20% |
| **AdaptiveGenRec（50%）** | **2,202** | **813** | **18.46%** |

相较 SID + ItemCF 基础列表，完整系统净增 65 次命中，HR@20 **相对提高 8.69%**。这一差值包含候选补充与重排的共同贡献。为单独评估调用分配策略，主实验固定每折调用次数，计算随机分配的精确期望。

自适应路由相较同预算随机分配提高 **0.261 个百分点**。分别以用户和目标商品为单位进行 10,000 次配对 Bootstrap，得到的 95% 置信区间依次为 [0.024, 0.484] 和 [−0.078, 0.649] 个百分点。按目标商品分组时，置信区间包含零。

### 生成预算敏感性分析

![七档预算下的 HR@20 曲线。50% 预算下，自适应路由为 18.46%，随机分配期望为 18.20%。](docs/figures/budget-zh.svg)

**图 2　生成预算与 HR@20**　阴影标记预先指定的 50% 预算。虚线表示逐折匹配调用次数的随机分配期望，连线仅用于引导阅读。

| 生成预算 | 调用次数 | 命中次数 | HR@20 | 相对随机分配的差值（百分点） |
|---:|---:|---:|---:|---:|
| 0% | 0 | 799 | 18.14% | 0.000 |
| 10% | 441 | 813 | 18.46% | +0.306 |
| 25% | 1,101 | 817 | 18.55% | +0.380 |
| 50% | 2,202 | 813 | 18.46% | +0.261 |
| 75% | 3,304 | 809 | 18.37% | +0.142 |
| 90% | 3,965 | 806 | 18.30% | +0.057 |
| 100% | 4,405 | 804 | 18.25% | 0.000 |

主实验预先指定 50% 的生成预算。在后续分析中，25% 和 75% 预算在验证集上均命中 711 次，因此选择调用次数较少的 25% 方案。由于测试切分已用于早期实验，25% 预算下的结果仍需在新数据上验证。

### 命中变化归因

![基础列表已命中的请求净增 11 次，未命中的请求净增 3 次，合计净增 14 次。](docs/figures/attribution-zh.svg)

**图 3　按基础列表命中状态分解净收益**　固定 50% 生成预算，以全部使用热门补充为对照。蓝色表示仅自适应路由命中，红色表示仅热门补充命中。两种策略结果相同的 4,349 条请求计入样本总数。

相较全部使用热门补充，系统净增 14 次命中。其中，基础列表已命中的请求净增 11 次，基础列表未命中的请求净增 3 次。该分解无法单独确定商品保护规则的贡献。

### 基础召回对照

每种方法最多使用 40 个个性化召回名额，其余位置按商品热度补齐至 50 件。各数据集分别在验证集上选择融合参数。下表报告引入生成式候选前的 Recall@50。

| 评估集 | 请求数 | 原始 SID | ItemCF | SID + ItemCF |
|---|---:|---:|---:|---:|
| Industrial | 4,405 | 20.32% | 19.75% | **22.63%** |
| Office Products | 4,747 | 18.62% | 21.38% | **22.65%** |
| Industrial 训练序列留后切分 | 5,904 | 18.77% | 20.07% | **22.24%** |

在 Industrial 上将个性化召回名额固定为 25 个时，加入 ItemCF 后，命中次数由 884 增至 985，Recall@50 由 20.07% 提高至 22.36%。

[路由实验汇总](reports/routing.json) · [基础召回实验汇总](reports/retrieval.json) · [评估方法与结果分析](docs/evidence.md)

## 快速开始

在仓库根目录使用 Python 3.10 或 3.11 执行以下命令。示例使用四条模拟请求，无需下载数据集或模型权重，输出语言为中文。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m adaptivegenrec.demo
python -m unittest discover -s tests
```

## 实验复现

**基础召回**　下载[指定版本的 Amazon 数据](https://github.com/AkaliKong/MiniOneRec/tree/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1/data/Amazon)，将下方路径替换为本地目录。目标目录须尚未创建，数据准备脚本将根据[校验清单](scripts/inputs.json)核对输入文件。

```bash
AMAZON="/path/to/MiniOneRec/data/Amazon"
python scripts/prepare_data.py "$AMAZON" data
python -m adaptivegenrec.run_improvement --data-dir data --output outputs/industrial.json
```

**生成与路由**　完成 Industrial 数据准备后，使用 Python 3.10、本地 [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) 基座模型和支持 BF16 的设备运行。参考实验使用 Apple MPS。请为适配器与解码缓存使用新的输出目录。

```bash
python -m pip install -e '.[generation]'
BASE="/path/to/Qwen2.5-0.5B"
python -m adaptivegenrec.generation train --checkpoint "$BASE" --device mps
python -m adaptivegenrec.generation decode --checkpoint "$BASE" --device mps
python -m adaptivegenrec.replay
```

[回放脚本](src/adaptivegenrec/replay.py)使用验证集预测拟合商品级排序器与路由器，冻结参数后在测试集上评估。缓存格式与其他数据切分的复现步骤见[复现指南](docs/reproduction.md)。

在仓库根目录运行 `python scripts/plot_figures.py` 即可根据[预算曲线](reports/routing.json)和[归因统计](reports/attribution.json)重新生成全部中英文 SVG 图。绘图脚本仅需 Python 标准库。

## 仓库结构

| 路径 | 内容 |
|---|---|
| [src/adaptivegenrec/](src/adaptivegenrec/) | 检索、生成、路由、重排与评估 |
| [scripts/](scripts/) | 输入校验、数据切分与实验结果复核 |
| [reports/](reports/) | 汇总指标与置信区间 |
| [tests/](tests/) | 核心算法单元测试 |
| [docs/](docs/) | [单条请求处理流程](docs/walkthrough.md)、复现指南与实验分析 |

## 研究局限

- 两种补充策略均通过离线回放评估。调用次数表示分配预算，尚未测量线上时延、吞吐量和用户行为变化。
- 路由实验使用已缓存的生成结果。重新训练和解码可能改变候选路径的排名。Office Products 与额外的留后切分仅用于验证基础召回。
- 仓库不分发原始数据、模型权重和逐请求预测。RQ-VAE、GRPO 与困难负样本等探索见实验记录，主实现未纳入这些训练分支。

## 致谢与来源

[MiniOneRec](https://github.com/AkaliKong/MiniOneRec/tree/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1) 提供 SID 索引与 Amazon 数据切分。[Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) 提供语言模型基座。本项目聚焦召回与路由，仅覆盖 MiniOneRec 原始训练流程的一部分。数据来源与分发范围见 [NOTICE.md](NOTICE.md)。
