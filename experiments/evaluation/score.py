"""Score the shared blind pool and fixed-anchor removal runs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--bundle', type=Path, required=True, help='Extracted report evaluation archive')
parser.add_argument('--run-dir', type=Path, default=ROOT/'runs/evaluation')
args = parser.parse_args()
bundle = args.bundle.resolve()
run_dir = args.run_dir.resolve()

def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verified_local_source(source_id, expected_hash):
    if source_id != 'src_3be198263c1d1a183cf2c128':
        raise ValueError(f'Unexpected full-source reference {source_id}')
    local_file = bundle/'sources/autoware/perception/autoware_lidar_centerpoint/src/node.cpp'
    data = local_file.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError('Pinned Autoware source hash mismatch')
    return data.decode().splitlines()

queries = ROOT/'data/processed/evaluation_queries.json'
scenarios = {item['id']: item for item in json.loads(queries.read_text())}
judgments = rows(bundle/'experiments/rq-independent-20261206/judgments.jsonl')
labels={(r['query_id'],r['component_id']):r['status'] for r in judgments}
blind=rows(run_dir/'blind_candidates.jsonl')
assert len(labels)==len(judgments)==len(blind)
assert {(r['query_id'],r['component_id']) for r in blind} == labels.keys()
manifest = json.loads((run_dir/'run_manifest.json').read_text())
if hashlib.sha256(queries.read_bytes()).hexdigest() != manifest['query_sha256']:
    raise ValueError('Run used a different query set')
pool = json.loads((bundle/manifest['snapshot']/'source_pool.json').read_text())
for r in judgments:
    assert r['status'] in ('pass','fail','unknown')
    assert r['status']=='unknown' or r['citations']
    for cite in r['citations']:
        assert cite['source_id'] in r['source_ids']
        src=pool[cite['source_id']]
        if cite['segment_index'] is None:
            actual=verified_local_source(cite['source_id'],src['sha256'])[cite['line']-1]
        else:
            part=next(x for x in src['segments'] if x['segment_index']==cite['segment_index'])
            actual=part['content'].splitlines()[cite['line']-part['lines'][0]]
        assert actual.strip()==cite['quote'] and src.get('sha256')==cite['sha256']

def evaluate(run,k):
    ids=[x['component_id'] for x in run['results'][:k]]
    assert len(ids)==len(set(ids))
    flags=[labels[run['query_id'],cid] for cid in ids]
    tally=Counter(flags)
    confirmed=[idx for idx,flag in enumerate(flags,1) if flag=='pass']
    return {'query_id':run['query_id'],'method':run['method'],'k':k,
            'confirmed':tally['pass'],'failed':tally['fail'],'unknown':tally['unknown'],
            'unfilled_slots':k-len(flags),'first_confirmed_rank':next(iter(confirmed),None),
            'precision_bounds':[tally['pass']/k,(tally['pass']+tally['unknown'])/k],
            'hit_bounds':[int(bool(confirmed)),int(bool(confirmed or tally['unknown']))],
            'positions':[{'component_id':cid,'status':flag} for cid,flag in zip(ids,flags)]}

rq1_runs=rows(run_dir/'rq1_rankings.jsonl')
rq2_runs=rows(run_dir/'rq2_rankings.jsonl')
methods=sorted({r['method'] for r in rq1_runs})
anchors={q:s['anchor'] for q,s in scenarios.items() if 'anchor' in s}
assert len(rq1_runs)==len(methods)*len(scenarios)==48
assert len({(r['query_id'],r['method']) for r in rq1_runs})==48
assert len(rq2_runs)==len({(r['query_id'],r['method']) for r in rq2_runs})==len(methods)*len(anchors)==20
for run in rq2_runs:
    assert anchors[run['query_id']]==run['anchor']
    original=next(x for x in rq1_runs if (x['query_id'],x['method'])==(run['query_id'],run['method']))
    assert [x['component_id'] for x in run['results']]==[
        x['component_id'] for x in original['results'] if x['component_id']!=run['anchor']][:5]
eligibility={q:{'component_id':c,'status':labels[q,c]} for q,c in anchors.items()}
rq1=[evaluate(r,k) for r in rq1_runs for k in (1,5,10)]
rq2=[{**evaluate(r,5),'anchor':r['anchor'],'anchor_status':eligibility[r['query_id']]['status']}
     for r in rq2_runs]
rq1_summary={}
rq2_summary={}
paired={}
for m in methods:
    rq1_summary[m]={}
    for k in (1,5,10):
        s=[r for r in rq1 if r['method']==m and r['k']==k]
        rq1_summary[m][k]={**{field:sum(r[field] for r in s) for field in ('confirmed','failed','unknown','unfilled_slots')},
                          'queries':len(s),'confirmed_hit_queries':sum(r['hit_bounds'][0] for r in s),
                          'precision_bounds':[mean(r['precision_bounds'][i] for r in s) for i in range(2)],
                          'hit_rate_bounds':[mean(r['hit_bounds'][i] for r in s) for i in range(2)]}
    items=[r for r in rq2 if r['method']==m and r['anchor_status']=='pass']
    scores=[r['first_confirmed_rank'] for r in items if r['first_confirmed_rank'] is not None]
    low=sum(r['hit_bounds'][0] for r in items)
    high=sum(r['hit_bounds'][1] for r in items)
    rq2_summary[m]={'eligible_cases':len(items),'confirmed_cases':low,'ruled_out_cases':len(items)-high,
        'unresolved_cases':high-low,'success_bounds':[low/len(items),high/len(items)] if items else None,
        'mean_first_confirmed_rank':mean(scores) if scores else None,
        'first_confirmed_rank_by_case':{r['query_id']:r['first_confirmed_rank'] for r in items}}
    if m=='constraint_rerank':
        continue
    deltas=[]
    for q in scenarios:
        a,b=[next(r for r in rq1 if r['query_id']==q and r['method']==name and r['k']==10)
             for name in ('constraint_rerank',m)]
        weights=Counter(p['component_id'] for p in a['positions'])
        weights.subtract(p['component_id'] for p in b['positions'])
        exact=sum(w for cid,w in weights.items() if labels[q,cid]=='pass')
        unknown=[w for cid,w in weights.items() if labels[q,cid]=='unknown']
        deltas.append([(exact+sum(pos(0,w) for w in unknown))/10 for pos in (min,max)])
    paired[m]=[mean(x[i] for x in deltas) for i in range(2)]

summary={'annotation_counts':dict(Counter(labels.values())),
         'review_methods':dict(Counter(r['review_method'] for r in judgments)),
         'rq1_summary':rq1_summary,'rq1_by_query':rq1,
         'rq1_paired_precision_at_10_delta_bounds':paired,
         'rq2_anchor_eligibility':eligibility,'rq2_summary':rq2_summary,'rq2_by_query':rq2}
(run_dir/'metrics.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
for method in methods:
    print(method,rq1_summary[method][10],rq2_summary[method])
print('anchors:',eligibility)
print('pair deltas:',paired)
print('Judgments and source quotations verified, including common anchor removals.')
