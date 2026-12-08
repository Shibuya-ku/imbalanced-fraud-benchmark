"""Build a portable Kaggle notebook from versioned source, without hand-copy drift."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
source = (ROOT / 'src/benchmark.py').read_text(encoding='utf-8')
config = (ROOT / 'configs/baseline.json').read_text(encoding='utf-8')


def markdown(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.splitlines(True)}


def code(text):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None,
        'outputs': [], 'source': text.splitlines(True)}


cells = [
    markdown('# 不平衡分类课程作业\n'
        '使用信用卡欺诈数据，比较决策树、SVM、MLP及集成模型的基线表现。\n\n'
        '添加 `mlg-ulb/creditcardfraud` 数据集后运行。'
        '`audit` 检查数据，`baseline` 计算训练集的3折OOF指标，测试集留待最终评估。\n'),
    code('from pathlib import Path\nimport sys, json, importlib.metadata\n'
        'print(sys.version)\n'
        'print({p: importlib.metadata.version(p) for p in '
        '["numpy", "pandas", "scikit-learn", "matplotlib"]})\n'),
    code('STAGE = "audit"  # 下一步可改为baseline；本Notebook不提供final入口\n'
        'DATASET_VERSION = ""  # 按Kaggle数据页面填写，未知时保留为空\n'
        'NOTEBOOK_VERSION = ""  # 运行后在归档清单补记\n'
        'assert STAGE in {"audit", "baseline"}\n'
        'candidates = list(Path("/kaggle/input").rglob("creditcard.csv"))\n'
        'assert len(candidates) == 1, f"应只有一个原始creditcard.csv，实际：{candidates}"\n'
        'DATA = candidates[0]\nprint(DATA)\n'),
    code('ROOT = Path("/kaggle/working/benchmark-code")\n'
        '(ROOT / "src").mkdir(parents=True, exist_ok=True)\n'
        '(ROOT / "configs").mkdir(exist_ok=True)\n'
        f'(ROOT / "src/benchmark.py").write_text({source!r}, encoding="utf-8")\n'
        f'(ROOT / "configs/baseline.json").write_text({config!r}, encoding="utf-8")\n'),
    code('import subprocess\nfrom datetime import datetime, timezone\n'
        'run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + STAGE\n'
        'OUTPUT = Path("/kaggle/working/results") / run_id\n'
        'cmd = [sys.executable, str(ROOT / "src/benchmark.py"), "--stage", STAGE,\n'
        '       "--data", str(DATA), "--config", str(ROOT / "configs/baseline.json"),\n'
        '       "--output", str(OUTPUT)]\n'
        'if DATASET_VERSION: cmd += ["--dataset-version", DATASET_VERSION]\n'
        'if NOTEBOOK_VERSION: cmd += ["--notebook-version", NOTEBOOK_VERSION]\n'
        'subprocess.run(cmd, check=True)\n'
        'print(json.loads((OUTPUT / "audit.json").read_text()))\n'
        'print("Outputs:", OUTPUT)\n'),
    markdown('## 结果\n'
        '输出保存在 `/kaggle/working/results`。检查运行状态、样本计数及训练警告；'
        '基线结果见 `metrics.csv`、`costs.csv` 和 `pr_curve.png`。'
        '当前尚未调参，也未加入加权训练或重采样。\n')
]
notebook = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': {
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python'},
    'benchmark_source_sha256': hashlib.sha256(source.encode()).hexdigest()}, 'cells': cells}
for i, cell in enumerate(cells):
    cell['id'] = f'cell-{i:02d}'
target = ROOT / 'notebooks/01_kaggle_baseline.ipynb'
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding='utf-8')
print(target)
