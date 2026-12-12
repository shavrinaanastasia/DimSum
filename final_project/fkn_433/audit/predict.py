"""Only the locked Qwen system is eligible for the corrected submission."""
import json
import time
import numpy as np
import lightgbm as lgb
from frames import HERE, base, arguments, build, validate_inputs, as_of, digest, PROTOCOL_SHA
from predict_433 import write_ranking

def main(args):
    p=validate_inputs(args)
    users=(args.release/p['users_file']).read_text().splitlines()
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    models=out if (out/'training.json').is_file() else HERE
    summary=json.loads((models/'training.json').read_bytes())
    checks=summary['fits']['qwen']['model_sha256']
    assert len(checks)==3
    for name,value in checks.items():
        if digest(models/name)!=value:
            raise ValueError('Checkpoint mismatch')
    start=time.perf_counter()
    d=as_of(base.r.load_raw(args.data_dir),base.FINAL,'starter')
    sp,frame=build(d,base.FINAL,base.FINAL,lambda sp,sg: users)
    if len(sp.items)!=p['eligible_assets'] or sp.truth or set(frame.user)!=set(users):
        raise ValueError('Unexpected catalogue, roster or future targets')
    scores=np.zeros(len(frame))
    for name in sorted(checks):
        model=lgb.Booster(model_file=str(models/name))
        cols=model.feature_name()
        assert cols[-3:]==base.r.ASSET_LLM and model.num_trees()==summary['rounds']
        scores+=model.predict(frame[cols],num_threads=4)
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite predictions')
    ranking=base.rank(frame,scores)
    file=out/'predictions.csv'
    write_ranking(ranking,sp.items,users,'DimSum',file)
    seconds=time.perf_counter()-start
    control=out/'candidate_order.csv'
    write_ranking(frame.groupby('user',sort=False).head(10),sp.items,users,'candidate_order',control)
    record=dict(protocol_sha256=PROTOCOL_SHA,users_sha256=p['users_sha256'],predictions_sha256=digest(file),
        control_sha256=digest(control),users=len(users),rows=len(ranking),candidate_rows=len(frame),
        minimum_candidates=int(frame.groupby('user').size().min()),generation_seconds=seconds,
        checkpoint_training_seconds_this_run=0,invalid_outputs=0,fallbacks=0,
        rows_with_missing_inputs=int(frame[cols].isna().any(axis=1).sum()),
        checkpoints={**checks,'asset_emb.pkl':digest(base.OUT/'checkpoints/asset_emb.pkl')})
    (out/'run.json').write_text(json.dumps(record,indent=2)+'\n')
    print(record)

if __name__=='__main__':
    main(arguments())

