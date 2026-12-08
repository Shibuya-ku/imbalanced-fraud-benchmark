"""Class-weight comparison on training OOF predictions; holdout untouched."""
import argparse
import json
from pathlib import Path

from sklearn.base import clone
import benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    original_bank = benchmark.model_bank

    def weighted_bank(seed):
        bank = original_bank(seed)
        for name in ['decision_tree', 'linear_svm', 'random_forest']:
            for suffix, weights in config['class_weight_variants'].items():
                weights = {int(k): v for k, v in weights.items()} if isinstance(weights, dict) else weights
                model = clone(bank[name])
                key = 'linearsvc__class_weight' if name == 'linear_svm' else 'class_weight'
                model.set_params(**{key: weights})
                bank[f'{name}_{suffix}'] = model
        return bank

    benchmark.model_bank = weighted_bank
    # The benchmark records its own source and the full configuration; also
    # include this runner's digest in every completed or failed run.
    args.stage = 'baseline'
    args.confirm_frozen = False
    args.dataset_version = 'not_recorded_local_archive'
    args.notebook_version = None
    try:
        benchmark.run(args)
    finally:
        manifest = Path(args.output) / 'manifest.json'
        if manifest.exists():
            m = json.loads(manifest.read_text(encoding='utf-8'))
            m['driver_sha256'] = benchmark.sha256(__file__)
            m['experiment'] = 'class_weight_oof'
            benchmark.save_json(manifest, m)


if __name__ == '__main__':
    main()
