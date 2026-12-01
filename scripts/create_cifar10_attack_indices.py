"""Create a reproducible, balanced CIFAR-10 test-subset index file (no pickle)."""
import argparse
import json
import random
from pathlib import Path


def balanced_indices(path: Path, per_class: int = 100, seed: int = 42):
    raw = path.read_bytes()
    if len(raw) != 10000 * 3073:
        raise ValueError('Expected official CIFAR-10 binary test_batch.bin (10000 records).')
    classes = {i: [] for i in range(10)}
    for idx in range(10000):
        label = raw[idx * 3073]
        if label not in classes:
            raise ValueError('Invalid CIFAR-10 class label')
        classes[label].append(idx)
    if not 1 <= per_class <= min(map(len, classes.values())):
        raise ValueError('per-class sample count is out of range')
    rng = random.Random(seed)
    return sorted(i for label in range(10) for i in rng.sample(classes[label], per_class))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('cifar10_test_batch', type=Path)
    p.add_argument('output_json', type=Path)
    p.add_argument('--per-class', type=int, default=100)
    p.add_argument('--seed', type=int, default=42)
    a=p.parse_args()
    indices=balanced_indices(a.cifar10_test_batch, a.per_class, a.seed)
    a.output_json.write_text(json.dumps(indices,indent=2)+'\n',encoding='utf-8')
    print(f'Wrote {len(indices)} indices to {a.output_json}; seed={a.seed}')

if __name__=='__main__':
    main()
