# 复现实验

[首页](../README.md) · [方法导读](walkthrough.md) · [复核范围](evidence.md)

命令均从仓库根目录执行。参考环境为 Python 3.10.18、NumPy 1.26.4。先用首页命令安装。已有 Python 和 NumPy 时也可以直接设置 `export PYTHONPATH="$PWD/src"`。检索脚本只需要标准库。

## 路线 A · 已有本项目的研究快照

```bash
python scripts/check_snapshot.py "/path/to/research-snapshot"
```

脚本在临时目录验证两类数据，重建留后切分，重跑检索和打乱对照。接着合并原有的三份验证 Beam 缓存和一份测试缓存，从验证段重新拟合排序器与路由器，检查两个汇总文件。成功时打印 `retrieval: matches reference` 与 `routing: matches reference`。不会写入快照。只有上游 MiniOneRec 数据时请走路线 B。

## 路线 B · 从上游输入复现检索

按[来源清单](../NOTICE.md)取得指定提交的 `data/Amazon` 目录，保留 index、train、valid、test 四个子目录。也可以提供已有的扁平切分目录，每个品类包含 index.json、train.csv、valid.csv、test.csv。脚本先逐文件核对 SHA-256，再复制到新的目录，拒绝覆盖。仅做 Industrial 实验时可以跳过 Office 和留后命令。

```bash
python scripts/prepare_data.py "/path/to/data/Amazon" data
python scripts/prepare_data.py "/path/to/data/Amazon" data_office --office
python scripts/leave_last.py
python -m adaptivegenrec.run_experiment --data-dir data --output outputs/shuffle.json
python -m adaptivegenrec.run_improvement --data-dir data --output outputs/industrial.json
python -m adaptivegenrec.run_improvement --data-dir data_office --output outputs/office.json
python -m adaptivegenrec.run_improvement --data-dir data_time --output outputs/leave_last.json
python scripts/summarize.py outputs > outputs/retrieval.json
diff -u reports/retrieval.json outputs/retrieval.json
```

训练序列留后假定每位用户的窗口按顺序排列。至少三行时，倒数第二行用作验证，末行用作测试，其余训练。未使用全局时间戳。生成模型见过原始训练集，不能在此切分上直接报告生成泛化结果。

## 路线 C · 本地生成与重新拟合

使用 Python 3.10、兼容 BF16 的设备和已下载的原始 Qwen2.5-0.5B 基座目录。推理需要模型配置、tokenizer 和 safetensors。请选用新的输出目录。原实验在 MPS 上训练，CPU 可用于小样本检查，速度可能很慢。CUDA 分支未验证。

```bash
python -m pip install -e '.[generation]'
BASE="/path/to/Qwen2.5-0.5B"
python -m adaptivegenrec.generation train --checkpoint "$BASE" --device mps
python -m adaptivegenrec.generation decode --checkpoint "$BASE" --device mps
python -m adaptivegenrec.replay
```

只检查接口时可以给训练加 `--steps 2 --adapter outputs/smoke_adapter`，解码加 `--adapter outputs/smoke_adapter --limit 1 --cache outputs/smoke_beams`。小样本不能用于完整回放。解码器依赖指定 Transformers 版本的 Beam Search 内部接口，不建议随意切换版本。

已有相同切分的完整预测时，可跳过训练和解码。把 `valid.json` 和 `test.json` 放在本地缓存目录。二者均为列表，按原始行号升序排列，每个未见目标请求一行。每行包含从 0 开始的 `index`、32 个代表商品 ID 的 `items` 和相同顺序的累计对数分数 `logp`。代码从代表 ID 还原路径，再进行同码分摊。

```bash
python -m adaptivegenrec.replay --data-dir data --cache outputs/beams --output outputs/routing.json
```

**复核等级**　检索从原始切分重算。路由参考值从历史缓存重算，包含重新拟合排序器、路由器和 10,000 次聚类重采样。历史验证预测曾分批产生，重新训练、批内 padding、不同设备及浮点并列可能改变 Beam 边界。全新训练尚未验证逐条一致。参考汇总只保存聚合数值，无法反推出历史缓存。
