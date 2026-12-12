"""Require the submitted bytes, then check using the instructor and independent implementations."""
import json
from frames import HERE,arguments,digest
from verify_433 import verify

if __name__=='__main__':
    args=arguments()
    expected=json.loads((HERE.parent/'run.json').read_bytes())
    for name,key in [('predictions','predictions_sha256'),('candidate_order','control_sha256')]:
        if digest(args.out/(name+'.csv'))!=expected[key]:
            raise ValueError(f'{name} differs from the published checksum')
    if digest(HERE.parent/'predictions.csv')!=expected['predictions_sha256']:
        raise ValueError('Archived CSV mismatch')
    args.output_dir=args.out
    verify(args)
    paper=json.loads((HERE.parent/'results.json').read_bytes())
    replay=json.loads((args.out/'results.json').read_bytes())
    if replay!=paper:
        raise ValueError('Replayed metrics differ from published results')
    print('Exact replay of published predictions, control, scores and paired comparisons.')

