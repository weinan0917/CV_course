# 现成 Viola–Jones 参数来源

`viola_jones_pretrained.json` 从用户原先提供的 notebook 已保存输出恢复，不是本次训练生成：

- 原 notebook 的代码单元 180、196、203 保存完整的 2、10、25 个 `WeakClassifier`，包括 threshold、polarity、alpha、特征类型和矩形坐标。
- 单元 119 保存匹配这组模型的归一化均值 `0.6983212232589722` 和标准差 `0.19045677781105042`。
- 原文件备份为 `../viola-jones.original.ipynb`，其 SHA256 已记录在 JSON 中。

恢复脚本使用 AST 解析和数值常量读取，不执行文本表达式，不优化参数。运行 notebook 时直接构造这 37 个分类器并推理，原训练入口已禁用。
