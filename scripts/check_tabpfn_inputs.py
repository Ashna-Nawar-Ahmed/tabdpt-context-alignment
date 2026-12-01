"""Verify cross-model data/context/mask identities, not equal predictions.

TabDPT's native transformations and TabPFN's native transformations differ;
this checker establishes matched input interventions, not architecture isolation.
"""
import argparse
import json
from pathlib import Path

from check_tabpfn_controls import DATA_KEYS
from run_tabpfn import verified_completion, write_json
from tabdpt_ext.tabpfn_adapter import METHODS, file_sha256


def check(tabpfn, tabdpt):
    """Compare a completed TabPFN grid with the matching TabDPT batch, condition by condition."""
    pfn, dpt = Path(tabpfn), Path(tabdpt)
    completed = verified_completion(pfn / "COMPLETE.json")
    if completed['stage'] not in ('validation', 'test') or completed['n_conditions'] != 18 or completed['n_records'] != 108:
        raise ValueError('Require a complete 18-condition six-method TabPFN grid')
    batch = json.loads((dpt / 'BATCH_COMPLETE.json').read_text())
    pfn_dirs = {p.parent.name: p.parent for p in pfn.glob('*/DONE.json')}
    if len(pfn_dirs) != 18 or set(pfn_dirs) != set(batch['results_sha256']):
        raise ValueError('TabDPT and TabPFN condition sets differ')
    for cid, p in sorted(pfn_dirs.items()):
        d = dpt / cid
        if file_sha256(d / 'results.jsonl') != batch['results_sha256'][cid]:
            raise ValueError('TabDPT recorded results changed')
        p_inputs = json.loads((p / 'input_artifacts.json').read_text())
        d_inputs = json.loads((d / 'run.json').read_text())['input_artifacts']
        # Compare the actual training and query tables, including both repairs.
        # NPZ mask byte serialization can differ; masks are checked semantically
        # through their recorded identities and per-query intervention arrays.
        for name in ('train_X', 'train_y', 'query_masked', 'query_median_mode', 'query_knn'):
            if p_inputs[name]['sha256'] != d_inputs[name]['sha256']:
                raise ValueError(f'{cid}: cross-model input artifact {name} differs')
        pr = [json.loads(x) for x in (p / 'results.jsonl').read_text().splitlines()]
        dr = [json.loads(x) for x in (d / 'results.jsonl').read_text().splitlines()]
        pm = {r['method']: r for r in pr}
        shared = [r for r in dr if r['method'] in METHODS]
        dm = {r['method']: r for r in shared}
        if len(pr) != 6 or len(shared) != 6 or set(pm) != set(METHODS) or set(dm) != set(METHODS):
            raise ValueError('Missing or duplicate shared method')
        for method in METHODS:
            if pm[method]['status'] != 'ok' or dm[method]['status'] != 'ok':
                raise ValueError(f'Failed shared method: {cid}/{method}')
            for key in DATA_KEYS:
                if pm[method][key] != dm[method][key]:
                    raise ValueError(f'{cid}/{method}: cross-model {key} differs')
            pp = json.loads((p / f'{method}.json').read_text())
            dp = json.loads((d / 'predictions' / f'{method}.json').read_text())
            for key in ('query_ids', 'probability_classes', 'context_column_mask'):
                if pp[key] != dp[key]:
                    raise ValueError(f'{cid}/{method}: cross-model {key} differs')
    return {'status': 'passed', 'stage': completed['stage'], 'conditions': 18,
            'shared_methods': list(METHODS),
            'tabpfn_complete_sha256': file_sha256(pfn / 'COMPLETE.json'),
            'tabdpt_batch_complete_sha256': file_sha256(dpt / 'BATCH_COMPLETE.json'),
            'scope': 'Matched recorded data identities and original-feature context masks; native preprocessing differs'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tabpfn', type=Path, required=True)
    parser.add_argument('--tabdpt', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = check(args.tabpfn, args.tabdpt)
    write_json(args.output, result)
    print(json.dumps(result, indent=2))
