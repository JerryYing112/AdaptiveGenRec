# 来源、依赖与发布范围

- [MiniOneRec 的固定提交](https://github.com/AkaliKong/MiniOneRec/tree/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1) 提供 [Amazon 数据切分与 SID 索引](https://github.com/AkaliKong/MiniOneRec/tree/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1/data/Amazon)。本地输入对应的校验值见 [inputs.json](scripts/inputs.json)。
- 生成提示格式和解码协议参考上游 [evaluate.py](https://github.com/AkaliKong/MiniOneRec/blob/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1/evaluate.py) 与 [LogitProcessor.py](https://github.com/AkaliKong/MiniOneRec/blob/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1/LogitProcessor.py)。本地实现加入训练、前缀约束、候选映射及离线实验入口。这里没有复现完整的上游训练流程。
- 生成基座为 [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B)。历史基座 model.safetensors 的 SHA-256 为 `88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342`。官方 Industrial 权重只用于历史对照。
- 仓库不分发数据集、模型、适配器和逐请求预测。使用外部材料前请查阅其各自授权条款。当前版本用于本地整理，尚未为本项目新增代码指定公开许可证。
