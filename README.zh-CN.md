# Gather-Selector（GS V2）｜单步反应异常修复

[English](README.md) · [数据集构建与校验](data/README.md) · [实验结果表](results/reference_counts.csv)

给定一条已知恰有一侧异常的反应 `R>>P`，算法自己判断应该修改反应物还是产物，保留另一侧，尝试找回扰动前的整条记录。推理时只看输入反应。GS V2 复用 ReactionT5v2 和 RDKit，无需训练新模型。

## 三组评测数据从哪里来

| 数据集标识 | 异常输入 | 不同母反应 | 候选中包含原式 | GS V2 完整恢复 |
|---|---:|---:|---:|---:|
| `anomachem249` | 249 | 246 | 130（52.2%） | 114（45.8%） |
| `frea1000` | 1,000 | 1,000 | 500（50.0%） | 425（42.5%） |
| `frea_paired1000` | 1,000 | 200 | 649（64.9%） | 551（55.1%） |

**AnomaChem 的 249 条。** 原集合含 FREA 和 URSA。本实验使用 FREA 专家数据中的生成反应（GR）。289 条 GR 中，专家判定 256 条不可行，251 条能唯一匹配一个正例，排除 2 条需要分步处理的记录，得到 249 条。专家判定的是异常输入的可行性，修复参考式由配对得到。这组样本参与过方法选择，用作历史开发对照。

**从 FREA-corpus 抽取的 2,000 条。** 两组沿用测试分区已有的扰动，母反应互不重合，也与上述历史组分开。把扰动未修改的一侧与同分区正例库比对，要求唯一匹配，据此确定参考式。扩展组参考式未经专家逐条确认。

- **总体抽样 1,000 条**衡量平均恢复能力。从符合筛选条件的 75,855 个母反应中，按固定哈希顺序抽 1,000 个，每个只取一条异常，类别不强制均衡。
- **五类同源 1,000 条**用来比较同一个母反应遭遇不同扰动时的恢复难度。另取 200 个五类齐全的母反应，每个分别取 RA、RR、NC、FT、ET 各一条。每个输入独立推理，统计比较时按母反应整组配对。
- RA、RR、NC 分别为反应中心加原子、替换反应物集合、改变断键位置，修改反应物侧。FT、ET 分别用正向模板和基元模板修改产物。总体组另有 2 条 FT 和 ET 双标签记录。

两组样本的筛选条件不同，分别报告结果。**55.1% 和 42.5% 是同一版本在两个群体上的成绩。** 参考式出现在候选池里计为覆盖，最终首选和原式完全一致才算恢复。计分保留组分重复次数、立体化学、电荷与同位素，忽略组分顺序和原子映射。弃答和无效结果计失败。

## 如何复现

建议使用 Python 3.12，在仓库根目录执行。单条演示用于检查接口。

```bash
python -m pip install -e ".[inference]"
python -m gsv2 repair "CCO.O>>CC=O"
```

首次推理从 Hugging Face 获取固定版本的两个模型并检查权重摘要。如本机已有权重，添加 `--model-dir /path/to/models`，其下应有 `forward/` 和 `retro/` 两个原始模型目录。

下载固定版本的 [FREA-corpus test.csv](https://huggingface.co/datasets/FREA-benchmark/FREA-corpus/resolve/e20326e8804ab6d5c7d42184e2da84051cd6a89e/test.csv)。AnomaChem 这 249 条也能在该文件逐字定位，因此只需要这一份原始语料。仓库提供固定行号索引、摘要校验和重建脚本。索引包含答案位置，只用于准备数据。

```bash
python scripts/prepare_data.py --test-csv /path/to/test.csv
python -m gsv2 predict --input data/processed/frea1000.inputs.csv --method all --out outputs/frea1000.predictions.csv
python -m gsv2 score --predictions outputs/frea1000.predictions.csv --answers data/processed/frea1000.answers.csv
```

将后两行的 `frea1000` 分别替换为 `anomachem249` 和 `frea_paired1000` 可评测其余两组。预测只允许 `case_id,input` 两列，结果落盘后再单独读取答案评分。省略 `--method all` 只运行 V2。

## GS 如何工作

**G 扩展候选。** 正推构造 R → P′，逆推构造 R′ → P。两向束宽均为 5，各取原始首项。在逆向候选中，若满足组分匹配条件，再加入保留部分原反应物的变体。校验去重后最多 3 条候选。

**S 选择候选。** 用正逆两个方向的平均目标 token 对数似然计算 `exp((lf + lr) / 2)`。最高分候选决定修改侧，再在同侧候选中选择与原输入对应侧最相似的结构。相似度采用 RDKit Morgan 指纹的 Tanimoto 系数，半径 2，2,048 位，计入手性。决定修改侧的候选和最终输出可以不同。

## 如何解读基线

[完整结果表](README.md#baselines-and-reference-results)列出正向首项、逆向首项、全池 RDKit 排序、回推一致性、单向与双向似然直接排序、单向似然选侧等 9 种共享模型的对照。独立的 [SynRBL 配平适配器](scripts/synrbl_baseline.py)在单独环境运行，只读取异常输入，不使用 GS 候选。

同一批候选上，V2 相比 V1.0 全池 RDKit 排序在两组 FREA 评测中分别净增 157 条和 218 条。正向似然选侧在总体组恢复 431 条，双向似然直接排序在同源组恢复 566 条，均有超过 V2 的情况。这里评估精确恢复，不能将结果直接与 FREA 可行性检测的指标比较。
