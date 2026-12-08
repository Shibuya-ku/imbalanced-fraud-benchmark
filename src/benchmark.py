"""Leakage-safe stage-A/B benchmark. No remote services are contacted."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score,
    balanced_accuracy_score, confusion_matrix, f1_score, matthews_corrcoef,
    precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
        allow_nan=False), encoding='utf-8')


def metrics(y, score, threshold):
    pred = (np.asarray(score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(ap=float(average_precision_score(y, score)),
        roc_auc=float(roc_auc_score(y, score)),
        accuracy=float(accuracy_score(y, pred)),
        balanced_accuracy=float(balanced_accuracy_score(y, pred)),
        precision=float(precision_score(y, pred, zero_division=0)),
        recall=float(recall_score(y, pred, zero_division=0)),
        f1=float(f1_score(y, pred, zero_division=0)),
        mcc=float(matthews_corrcoef(y, pred)),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def choose_threshold(y, score, fp_cost, fn_cost):
    """Exact minimum over all attainable cutoffs; ties prefer fewer alerts."""
    score = np.asarray(score, dtype=float)
    y = np.asarray(y, dtype=int)
    order = np.argsort(-score, kind='stable')
    s, labels = score[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    tp = np.cumsum(labels)[ends]
    fp = ends + 1 - tp
    costs = np.r_[fn_cost * y.sum(), fp_cost * fp + fn_cost * (y.sum() - tp)]
    cutoffs = np.r_[np.nextafter(s[0], np.inf), s[ends]]
    return float(cutoffs[int(np.argmin(costs))])


def model_bank(seed):
    return {
        'dummy': DummyClassifier(strategy='prior'),
        'decision_tree': DecisionTreeClassifier(max_depth=6, min_samples_leaf=5,
            random_state=seed),
        'linear_svm': make_pipeline(StandardScaler(), LinearSVC(C=1.0,
            dual=False, max_iter=20000, random_state=seed)),
        'mlp': make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32),
            alpha=1e-4, max_iter=100, early_stopping=True, n_iter_no_change=10,
            random_state=seed)),
        'random_forest': RandomForestClassifier(n_estimators=100,
            min_samples_leaf=2, n_jobs=1, random_state=seed),
        'adaboost': AdaBoostClassifier(n_estimators=100, learning_rate=0.1,
            random_state=seed),
    }


def get_scores(model, x):
    if hasattr(model, 'decision_function'):
        return model.decision_function(x), 0.0
    return model.predict_proba(x)[:, 1], 0.5


def load_data(args):
    if args.smoke:
        x, y = make_classification(n_samples=1200, n_features=10,
            n_informative=5, weights=[0.94, 0.06], flip_y=0, random_state=7)
        data = pd.DataFrame(x, columns=[f'x{i}' for i in range(x.shape[1])])
        data['Class'] = y
        return data, {'kind': 'synthetic_smoke_only', 'generator_seed': 7}
    path = Path(args.data).resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Dataset not found: {path}')
    data = pd.read_csv(path)
    expected = {'Time', 'Amount', 'Class'} | {f'V{i}' for i in range(1, 29)}
    if set(data.columns) != expected:
        raise ValueError('Expected original ULB creditcard.csv schema (31 columns).')
    return data, {'kind': 'kaggle_ulb_creditcardfraud', 'filename': path.name,
        'sha256': sha256(path), 'dataset': 'mlg-ulb/creditcardfraud',
        'dataset_version': args.dataset_version or 'not_provided'}


def run(args):
    config_path = Path(args.config)
    config = json.loads(config_path.read_text(encoding='utf-8'))
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / 'config.json', config)
    manifest = {'run_id': out.name, 'stage': args.stage, 'smoke': args.smoke,
        'started_utc': datetime.now(timezone.utc).isoformat(), 'status': 'running',
        'python': sys.version, 'platform': platform.platform(),
        'kaggle_notebook_version': args.notebook_version or 'not_provided',
        'config_sha256': sha256(config_path), 'source_sha256': sha256(__file__),
        'packages': {p: importlib.metadata.version(p) for p in
            ['numpy', 'pandas', 'scikit-learn', 'matplotlib']}}
    try:
        root = Path(__file__).resolve().parents[1]
        manifest['git_commit'] = subprocess.check_output(['git', '-C', str(root),
            'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL, text=True).strip()
        manifest['git_dirty'] = bool(subprocess.check_output(['git', '-C', str(root),
            'status', '--porcelain'], stderr=subprocess.DEVNULL, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        manifest['git_commit'] = None
    started = time.perf_counter()
    save_json(out / 'manifest.json', manifest)
    try:
        raw, provenance = load_data(args)
        manifest['data'] = provenance
        if 'Class' not in raw or set(raw.Class.unique()) != {0, 1}:
            raise ValueError('Class must contain both binary labels 0 and 1.')
        if raw.isna().any().any():
            raise ValueError('Missing values found: add an explicit fold-local imputation policy.')
        if not np.isfinite(raw.to_numpy(dtype=float)).all():
            raise ValueError('Nonfinite or nonnumeric values found.')
        # Exact duplicates cannot be allowed to straddle train/test boundaries.
        # Keep the first identical record; the original row ID remains traceable.
        duplicate_count = int(raw.duplicated().sum())
        data = raw.drop_duplicates().copy()
        features = data.drop(columns='Class')
        conflicting = int(data.groupby(list(features.columns), dropna=False,
            sort=False).Class.nunique().gt(1).sum())
        if conflicting:
            raise ValueError('Identical feature vectors with conflicting labels require manual review.')
        audit = {'raw_rows': len(raw),
            'raw_class_counts': {str(k): int(v) for k, v in raw.Class.value_counts().items()},
            'retained_rows': len(data),
            'exact_duplicates_removed': duplicate_count,
            'duplicate_policy': 'keep_first_before_split',
            'features': list(features.columns), 'missing_values': 0,
            'class_counts': {str(k): int(v) for k, v in data.Class.value_counts().items()},
            'positive_rate': float(data.Class.mean()),
            'split_interpretation': 'stratified retrospective benchmark; not a prospective deployment claim'}
        save_json(out / 'audit.json', audit)
        x = features.to_numpy(dtype=float)
        y = data.Class.to_numpy(dtype=int)
        indices = np.arange(len(y))
        development, test = train_test_split(indices, test_size=0.2,
            stratify=y, random_state=config['split_seed'])
        train, threshold = train_test_split(development, test_size=0.2,
            stratify=y[development], random_state=config['split_seed'] + 1)
        partition = np.full(len(y), 'train', dtype=object)
        partition[threshold], partition[test] = 'threshold', 'test'
        pd.DataFrame({'source_row': data.index, 'partition': partition}).to_csv(
            out / 'splits.csv', index=False)
        manifest['split_sha256'] = sha256(out / 'splits.csv')
        audit['partitions'] = {name: {'rows': len(idx), 'positives': int(y[idx].sum())}
            for name, idx in [('train', train), ('threshold', threshold), ('test', test)]}
        save_json(out / 'audit.json', audit)
        if args.stage == 'audit':
            return out
        if args.stage == 'final' and not args.confirm_frozen:
            raise ValueError('Final test requires --confirm-frozen after protocol/config review.')
        rows, costs = [], []
        figure, ax = plt.subplots()
        for seed in config['model_seeds']:
            for name in config['models']:
                model = model_bank(seed)[name]
                print(f'{args.stage}: seed={seed} model={name}', flush=True)
                begin = time.perf_counter()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    if args.stage == 'baseline':
                        cv = StratifiedKFold(n_splits=config['cv_folds'], shuffle=True,
                            random_state=config['cv_seed'])
                        method = 'decision_function' if hasattr(model, 'decision_function') else 'predict_proba'
                        score = cross_val_predict(model, x[train], y[train], cv=cv,
                            method=method, n_jobs=1)
                        if method == 'predict_proba':
                            score = score[:, 1]
                        cutoff = 0.0 if method == 'decision_function' else 0.5
                        evaluated_y, evaluated_indices = y[train], train
                        split_name = 'train_oof'
                        thresholds = [(None, cutoff)]
                    else:
                        model.fit(x[train], y[train])
                        threshold_scores, cutoff = get_scores(model, x[threshold])
                        thresholds = [(None, cutoff)] + [(ratio,
                            choose_threshold(y[threshold], threshold_scores, 1, ratio))
                            for ratio in config['fn_costs']]
                        score, _ = get_scores(model, x[test])
                        evaluated_y, evaluated_indices = y[test], test
                        split_name = 'test'
                elapsed = time.perf_counter() - begin
                save_json(out / f'{name}_{seed}_warnings.json',
                    [str(w.message) for w in caught])
                pd.DataFrame({'source_row': data.index.to_numpy()[evaluated_indices],
                    'label': evaluated_y, 'score': score}).to_csv(
                    out / f'{name}_{seed}_predictions.csv', index=False)
                for ratio, value in thresholds:
                    result = metrics(evaluated_y, score, value)
                    row = dict(model=name, seed=seed, split=split_name,
                        threshold_policy='default' if ratio is None else f'cost_1_{ratio}',
                        threshold=value, elapsed_seconds=elapsed, **result)
                    rows.append(row)
                    for fn_cost in config['fn_costs']:
                        costs.append(dict(model=name, seed=seed, split=split_name,
                            threshold_policy=row['threshold_policy'], fp_cost=1, fn_cost=fn_cost,
                            total_cost=result['fp'] + fn_cost * result['fn'],
                            mean_cost=(result['fp'] + fn_cost * result['fn']) / len(evaluated_y)))
                if seed == config['model_seeds'][0]:
                    precision, recall, _ = precision_recall_curve(evaluated_y, score)
                    ax.plot(recall, precision, label=name)
                pd.DataFrame(rows).to_csv(out / 'metrics.csv', index=False)
                pd.DataFrame(costs).to_csv(out / 'costs.csv', index=False)
        ax.axhline(float(evaluated_y.mean()), linestyle='--', label='prevalence')
        ax.set(xlabel='Recall', ylabel='Precision', title=f'{args.stage}: precision-recall')
        ax.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(out / 'pr_curve.png', dpi=160)
        plt.close(figure)
        save_json(out / 'constant_cost_baselines.json', {
            str(r): {'all_negative': int(evaluated_y.sum()) * r,
                'all_positive': int((evaluated_y == 0).sum())} for r in config['fn_costs']})
        return out
    except Exception as exc:
        manifest['status'] = 'failed'
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        if manifest['status'] == 'running':
            manifest['status'] = 'complete'
        manifest['elapsed_seconds'] = time.perf_counter() - started
        manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
        manifest['artifacts'] = {str(p.relative_to(out)): sha256(p)
            for p in out.rglob('*') if p.is_file() and p.name != 'manifest.json'}
        save_json(out / 'manifest.json', manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='creditcard.csv')
    parser.add_argument('--config', default='configs/baseline.json')
    parser.add_argument('--output', required=True)
    parser.add_argument('--stage', choices=['audit', 'baseline', 'final'], default='audit')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--confirm-frozen', action='store_true')
    parser.add_argument('--dataset-version')
    parser.add_argument('--notebook-version')
    args = parser.parse_args()
    print(run(args))


if __name__ == '__main__':
    main()
