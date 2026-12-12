"""Retrospective paired LoRA comparison on identical first-purchase tasks."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import fkn_lora as experiment
from fkn_ablation import candidate_digest
from data import ndcg10

WINDOWS = [('2021-06-01', '2021-07-31'), ('2021-08-01', '2021-09-01')]
RESAMPLES = 20000
SEED = 42


def paired_results(standalone, hybrid):
    # Each row holds all four outcomes for one investor. Resample rows jointly.
    changes = np.column_stack([standalone, hybrid, hybrid - standalone])
    rng = np.random.default_rng(SEED)
    draws = np.empty((RESAMPLES, changes.shape[1]))
    for batch in np.array_split(draws, 100):
        idx = rng.integers(len(changes), size=(len(batch), len(changes)))
        batch[:] = changes[idx].mean(axis=1)
    tail = .05 / (2 * len(WINDOWS) * changes.shape[1])
    limits = np.quantile(draws, [tail, 1 - tail], axis=0)
    return {name: {'change': changes[:, i].mean(), 'adjusted_ci': limits[:, i].tolist()}
            for i, name in enumerate(['standalone', 'hybrid', 'hybrid_minus_standalone'])}


def score(frame, scores, targets):
    top = experiment.f.rank(frame, scores).groupby('user').item.agg(list)
    return np.array([ndcg10(top.get(user, []), items) for user, items in targets.items()])


def compare_window(data, date, end, reserved, text_index, vectors, archive):
    split, frame, roster, signals, ids = experiment.snapshot(data, date, end, reserved, text_index)
    targets = {}
    for user in roster:
        if user in split.truth:
            seen = signals.B[signals.uix[user]]
            new = {item for item in split.truth[user] if not seen[item]}
            if new:
                targets[user] = new
    unseen = frame.loc[frame.n_buy.eq(0) & frame.user.isin(targets)].copy()
    if unseen.duplicated(['user', 'item']).any():
        raise ValueError('Duplicate candidate in discovery task')
    fingerprint = candidate_digest(unseen)
    scores = {}
    for name, embeddings in vectors.items():
        experiment.f.r.add_asset_sim(unseen, signals, embeddings[ids], 'a_llm')
        if candidate_digest(unseen) != fingerprint:
            raise ValueError('Candidate order changed')
        standalone = score(unseen, unseen.a_llm_prof, targets)
        hybrid = score(unseen, experiment.f.incumbent_rank(unseen), targets)
        prior = archive['rank8_steps0' if name == 'frozen' else 'rank8_steps24']
        if len(targets) != prior['discovery_buyers']:
            raise ValueError('Discovery cohort differs from archived experiment')
        np.testing.assert_allclose(standalone.mean(), prior['encoder_only_new_ndcg'], rtol=0, atol=1e-10)
        scores[name] = np.stack([standalone, hybrid])
    changes = scores['adapted'] - scores['frozen']
    return {'end_exclusive': end, 'investors': len(targets), 'targets': sum(map(len, targets.values())),
            'candidate_rows': len(unseen), 'ordered_candidate_sha256': fingerprint,
            'ndcg_at_10': {k: {'standalone': v[0].mean(), 'hybrid': v[1].mean()} for k, v in scores.items()},
            'paired': paired_results(*changes)}


def main(args):
    torch.set_num_threads(4)
    frozen = experiment.f
    frozen.LOCAL = args.frame_cache
    with np.load(args.activations, allow_pickle=False) as data:
        cache = dict(data)
    if str(cache['revision']) != experiment.REVISION or float(cache['min_cosine']) < .999:
        raise ValueError('Unexpected Qwen activation cache')
    text_index = {text: i for i, text in enumerate(cache['texts'])}
    a, b, steps, digest = experiment.load_adapter(frozen.OUT / 'adapters/adapter_24.npz')
    if experiment.PUBLISHED_STEPS.get(digest) != 24 or steps != 24:
        raise ValueError('Expected the published rank-8, 24-step adapter')
    with torch.no_grad():
        model = experiment.FinalProjectionLoRA(cache)
        vectors = {'frozen': model().numpy()}
        model.A.copy_(a)
        model.B.copy_(b)
        vectors['adapted'] = model().numpy()
    history = frozen.as_of(frozen.r.load_raw(args.data_dir), '2021-09-01', 'starter')
    reserved = set(pd.read_csv(frozen.OUT / 'predictions.csv', usecols=['user_id'], dtype=str).user_id)
    if len(reserved) != 500:
        raise ValueError('Unexpected historical exclusion roster')
    archive = json.loads((HERE / 'adapter_sensitivity.json').read_bytes())['windows']
    result = {'analysis': 'exploratory, fixed LambdaRank, first purchases only',
              'adapter_sha256': digest, 'steps': steps, 'rank': experiment.RANK,
              'paired_resamples': RESAMPLES, 'seed': SEED, 'familywise_alpha': .05,
              'bonferroni_contrasts': 6, 'windows': {}}
    for date, end in WINDOWS:
        row = compare_window(history, date, end, reserved, text_index, vectors, archive[date])
        result['windows'][date] = row
        print(date, row, flush=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data-dir', 'frame-cache', 'activations'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--out', type=Path, default=HERE / 'transfer.json')
    main(parser.parse_args())
