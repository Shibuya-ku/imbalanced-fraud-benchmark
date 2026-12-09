# 不平衡分类实验

本仓库用于tyut机器学习课程作业，比较决策树、SVM和神经网络在信用卡欺诈数据上的表现，并考察集成学习和代价敏感方法的效果。

数据来自 Kaggle 的 [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)。完整实验在 Slurm 集群运行。

- [课程论文](docs/课程论文.md) · [Word 版](docs/课程论文.docx)
- [最终实验结果](docs/最终实验结果.md) · [指标与统计区间](results/tables)

## 运行

Kaggle导入 `notebooks/01_kaggle_baseline.ipynb`，添加上述数据集。先运行 `STAGE="audit"` 检查数据，再改为 `"baseline"` 运行基线。

本地运行：

```bash
python -m pip install -r requirements.txt
python src/benchmark.py --data /path/to/creditcard.csv --stage audit --output results/runs/audit_001
python src/benchmark.py --data /path/to/creditcard.csv --stage baseline --output results/runs/baseline_001
```

每次使用新的输出目录。完整实验的命令见 [复现说明](docs/复现说明.md)。
