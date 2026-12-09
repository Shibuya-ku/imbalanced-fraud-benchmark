# 不平衡分类实验

本仓库用于tyut机器学习课程作业，比较决策树、SVM和神经网络在信用卡欺诈数据上的表现，并考察集成学习和代价敏感方法的效果。

数据来自 Kaggle 的 [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)。

## 运行

```bash
python -m pip install -r requirements.txt
python src/benchmark.py --data /path/to/creditcard.csv --stage audit --output results/runs/audit_001
python src/benchmark.py --data /path/to/creditcard.csv --stage baseline --output results/runs/baseline_001
```

每次使用新的输出目录。
