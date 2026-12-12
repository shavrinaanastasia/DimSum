"""Rebuild independent historical feature frames, with two matching text arms."""
from pathlib import Path
import argparse
import json
import sys
import time
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import fkn_run as base
from fit import check_asset_features
from history import approved_profiles, as_of
from predict_433 import PROTOCOL_SHA, digest, RELEASE
from fkn_ablation import candidate_digest
r = base.r
DEV = [('2021-06-01', '2021-07-31'), ('2021-08-01', '2021-09-01')]
TRAIN = r.windows('2021-06-01', 12)
MF = dict(mf_alpha=1., mf_iters=10)

def arguments():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', type=Path, default=base.DATA)
    ap.add_argument('--release', type=Path, default=RELEASE)
    ap.add_argument('--out', type=Path, default=base.ROOT/'final_project/local/corrected')
    return ap.parse_args()

def validate_inputs(args):
    p = args.release/'protocol.json'
    if digest(p) != PROTOCOL_SHA:
        raise ValueError('Expected v2 protocol')
    protocol = json.loads(p.read_bytes())
    for name, sha in protocol['source_sha256'].items():
        if digest(args.data_dir / name) != sha:
            raise ValueError('Source mismatch for '+name)
    if digest(args.release/protocol['users_file']) != protocol['users_sha256']:
        raise ValueError('Unexpected roster')
    if digest(base.OUT/'checkpoints/asset_emb.pkl') != 'a9228a503afad42108bc2ea3396d8f53c305b5a91373bb91f6a5bdac57dcc86d':
        raise ValueError('Qwen cache mismatch')
    return protocol

def build(d, date, end, keep):
    if end > base.FINAL or date > end:
        raise ValueError('Label window outside the allowed period')
    profiles = approved_profiles(d['customers'],date)
    if not (profiles.ts.lt(date).all() and profiles.lastQuestionnaireDate.lt(date).all()):
        raise ValueError('Profile chronology')
    sp, sg, frame = r.build_frame(dict(d,customers=profiles), date,end,keep,**MF)
    check_asset_features(frame)
    if frame.duplicated(['user','item']).any() or not sp.past.ts.lt(date).all():
        raise ValueError('Candidate duplication or later transaction')
    return sp, frame.sort_values('user',kind='stable').reset_index(drop=True)

def main(args):
    validate_inputs(args)
    start = time.perf_counter()
    d = as_of(r.load_raw(args.data_dir), base.FINAL, 'starter')
    reserved = set(pd.read_csv(base.OUT/'predictions.csv',dtype=str).user_id)
    assert len(reserved) == 500
    args.out.mkdir(parents=True,exist_ok=True)
    records = {}
    for date,end in TRAIN + DEV:
        development = (date,end) in DEV
        if development:
            catalog = r.make_split(d,date,end)
            buys = catalog.past.query("transactionType=='Buy'")
            known = d['customers'].loc[d['customers'].ts < date, 'customerID']
            roster = sorted((set(buys.customerID) & set(known))-reserved)
            allowed = set(roster)
            keep = lambda sp,sg: sorted(set(sp.warm) & allowed)
        else:
            assert end <= '2021-06-01'
            keep = lambda sp,sg: sp.warm
        sp, frame = build(d,date,end,keep)
        features = r.feats_for(r.CONFIGS['rebuy_assetllm'],frame.columns)
        assert len(features)==65 and features[-3:] == r.ASSET_LLM
        frame = frame[['user','item','label']+features+r.ASSET_TFIDF].copy()
        frame['asset_id'] = np.asarray(sp.items)[frame.item]
        if development:
            info = {'roster':roster, 'targets':{u:sorted(sp.truth[u]) for u in roster if u in sp.truth}}
            assert set(frame.user) == set(info['targets'])
            (args.out/(date+'.json')).write_text(json.dumps(info))
        file = args.out/(date+'.pkl')
        frame.to_pickle(file)
        rec = {'end_exclusive':end,'buyer_count':frame.user.nunique(),'rows':len(frame),
               'ordered_candidates':candidate_digest(frame), 'file_sha256':digest(file),
               'approved_profiles':len(approved_profiles(d['customers'],date))}
        records[date] = rec
        print(date, rec, 'seconds', round(time.perf_counter()-start,1), flush=True)
        args.out.joinpath('frames.json').write_text(json.dumps({'mf':MF,'features':features,'frames':records,
            'elapsed_seconds':time.perf_counter()-start},indent=2))
        del frame,sp

if __name__ == '__main__':
    main(arguments())

