"""Verify the frozen 433-investor file and the supplemental aggregates without the raw data."""
from pathlib import Path
import csv,hashlib,json,math
from collections import defaultdict

here=Path(__file__).resolve().parent
team=here.parent
def load(file):
    return json.loads(file.read_bytes())
def match(a,b):
    if not math.isclose(a,b,abs_tol=1e-12,rel_tol=0):
        raise ValueError(f'Values differ: {a} versus {b}')
def check(test,msg):
    if not test:raise ValueError(msg)
path=team/'predictions.csv'
run=load(team/'run.json')
summary=load(team/'results.json')
preds=defaultdict(list)
check(hashlib.sha256(path.read_bytes()).hexdigest()==run['predictions_sha256'],'Prediction checksum changed')
with path.open('r',encoding='utf8',newline='') as f:
    reader=csv.DictReader(f)
    check(reader.fieldnames==['method','user_id','rank','ISIN'],'Unexpected columns')
    for row in reader:
        check(row['method']=='DimSum','Unexpected method')
        preds[row['user_id']].append((int(row['rank']),row['ISIN']))
check(len(preds)==433 and run['rows']==4330,'Roster size changed')
for items in preds.values():
    check([k for k,_ in items]==list(range(1,11)) and len({i for _,i in items})==10,'Invalid list')
score=summary['evaluator']['DimSum']['metrics']['ndcg_at_10']
match(score,0.5492708710366201)
match(score-summary['references']['latest_buy']['ndcg_at_10'],summary['paired_team_minus']['latest_buy']['difference'])
check(run['invalid_outputs']==run['fallbacks']==0,'Inspect invalid predictions')
print('Prediction file and benchmark record match. Official nDCG@10',score)
training=load(team/'audit'/'training.json')
control=load(here/'ablation.json')
overlap=load(here/'overlap.json')
retrieval=load(here/'retrieval.json')
diag=load(team/'audit'/'diagnostics.json')
check(training['rounds']==control['rounds']==304,'Different tree budget')
check(control['columns']==load(team/'audit'/'frames.json')['features'][:62],'Different control features')
check(control['rows']==training['training_rows']==1622651,'Different training inputs')
check(retrieval['training']['end']=='2021-05-01','Different retrieval training cutoff')
for date,x in training['windows'].items():
    refit=control['windows'][date]
    pairs=overlap[date]
    extra=retrieval['windows'][date]
    check(x['users']==refit['n']==pairs['roster']==extra['n'],'Different roster')
    match(x['qwen']-x['tfidf'],x['delta'])
    match(sum(pairs['delta_component']),x['delta'])
    match(pairs['gains']-pairs['losses'],pairs['avg_abs_gap_buyers'])
    match(pairs['average_signed_buyers']*pairs['buyers']/pairs['roster'],x['delta'])
    check(sum(pairs['shared_count'])==x['buyers'],'Overlap count mismatch')
    for key,v in refit['arms'].items():
        match(v['mean'],x[key])
        match(v['mean']-refit['base'],v['change'])
    hitcounts=diag['windows'][date]['counts_target_retrieved_hit']['first']
    methods=extra['methods']
    check(extra['targets']==hitcounts[0] and methods['base']['found']==hitcounts[1],'First purchase count mismatch')
    for m in methods.values():
        match(m['ndcg'],x['qwen'])
        check(m['entrants']==m['changed_lists']==m['changed_scores']==0,'Unexpected ranking change')
    for k,v in extra['contrasts'].items():
        a,b=k.split('-')
        match((methods[a]['found']-methods[b]['found'])/extra['targets'],v['recall'])
    print(date, 'Qwen minus lexical',round(x['delta'],8),'additional first-time targets',methods['fusion']['found']-methods['base']['found'])
print('Aggregate checks passed. To rescore against the original data use audit/verify.py as documented in the project README.')
