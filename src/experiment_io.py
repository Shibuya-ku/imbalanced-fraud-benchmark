"""Shared inputs and records for independent training experiments."""
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import benchmark


def training_data(args, config):
    if args.smoke:
        raw, provenance = benchmark.load_data(args)
        data = raw.drop_duplicates()
        # Synthetic checks use separate partitions, never the real row manifest.
        from sklearn.model_selection import train_test_split
        idx = train_test_split(np.arange(len(data)), test_size=.36,
            stratify=data.Class, random_state=config['split_seed'])[0]
        train = data.iloc[idx]
        return train.drop(columns='Class').to_numpy(dtype=np.float32), train.Class.to_numpy(dtype=int), train.index.to_numpy(), provenance
    audit = Path(args.audit)
    m = json.loads((audit/'manifest.json').read_text())
    assert m['status'] == 'complete' and m['stage'] == 'audit' and not m['smoke']
    for filename, expected in m['artifacts'].items():
        if benchmark.sha256(audit/filename) != expected:
            raise ValueError(f'Invalid audit artifact: {filename}')
    if benchmark.sha256(args.data) != m['data']['sha256']:
        raise ValueError('Dataset differs from audited input')
    splits = pd.read_csv(audit/'splits.csv')
    if not splits.source_row.is_unique:
        raise ValueError('Repeated source row in split file')
    # Subset by the saved split; holdout values never enter fit or scoring.
    saved_train_ids = splits.loc[splits.partition == 'train', 'source_row'].to_numpy()
    raw = pd.read_csv(args.data)
    # Preserve the baseline's randomized training row order, not just its set.
    # StratifiedKFold assigns folds by row position, so reordering would silently
    # change which samples form each validation fold.
    from sklearn.model_selection import train_test_split
    retained_ids=splits.source_row.to_numpy()
    all_y=raw.loc[retained_ids,'Class'].to_numpy(dtype=int)
    development,_=train_test_split(np.arange(len(retained_ids)),test_size=.2,
        stratify=all_y,random_state=config['split_seed'])
    train_positions,_=train_test_split(development,test_size=.2,
        stratify=all_y[development],random_state=config['split_seed']+1)
    train_ids=retained_ids[train_positions]
    if not np.array_equal(np.sort(train_ids),np.sort(saved_train_ids)):
        raise ValueError('Recreated split differs from audited training rows')
    train = raw.loc[train_ids]
    if len(train) != 181584 or int(train.Class.sum()) != 302:
        raise ValueError('Unexpected training counts')
    provenance = {'kind': 'audited_real_training_only', 'data_sha256': m['data']['sha256'],
        'split_sha256': m['split_sha256'], 'rows': len(train), 'positives': int(train.Class.sum())}
    return train.drop(columns='Class').to_numpy(dtype=np.float64), train.Class.to_numpy(dtype=int), train_ids, provenance


def start_run(args, config, source_files):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    identity = {'config_sha256': benchmark.sha256(args.config), 'smoke': args.smoke,
        'data_sha256': None if args.smoke else benchmark.sha256(args.data),
        'split_sha256': None if args.smoke else benchmark.sha256(Path(args.audit)/'splits.csv'),
        'sources': {Path(p).name: benchmark.sha256(p) for p in source_files}}
    manifest = out/'manifest.json'
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous['identity'] != identity:
            raise ValueError('Cannot resume with different inputs or source')
        if previous['status'] == 'complete':
            for name, digest in previous['artifacts'].items():
                if benchmark.sha256(out/name) != digest:
                    raise ValueError(f'Completed artifact modified: {name}')
            return out, previous, True
        metadata = previous
    else:
        metadata = {'identity': identity, 'started_utc': datetime.now(timezone.utc).isoformat(),
            'python': sys.version, 'platform': platform.platform()}
    metadata['status'] = 'running'
    metadata.pop('error', None)
    benchmark.save_json(manifest, metadata)
    benchmark.save_json(out/'config.json', config)
    return out, metadata, False


def finish_run(out, metadata, error=None):
    metadata['status'] = 'failed' if error is not None else 'complete'
    if error is not None:
        metadata['error'] = f'{type(error).__name__}: {error}'
    metadata['finished_utc'] = datetime.now(timezone.utc).isoformat()
    metadata['artifacts'] = {str(p.relative_to(out)): benchmark.sha256(p)
        for p in out.rglob('*') if p.is_file() and p.name != 'manifest.json'}
    benchmark.save_json(out/'manifest.json', metadata)


def common_parser(description):
    import argparse
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--data', required=True)
    p.add_argument('--audit', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--dataset-version', default='not_recorded_local_archive')
    return p
