import argparse
import json
import sys
from pathlib import Path
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root/'experiments/rq1'))
import constraint_reranker as ranker

parser = argparse.ArgumentParser(description='Generate RQ1 rankings and RQ2 fixed-anchor replacements.')
parser.add_argument('--bundle', type=Path, required=True, help='Extracted report evaluation archive')
parser.add_argument('--output-dir', type=Path, default=root/'runs/evaluation')
args = parser.parse_args()
bundle = args.bundle.resolve()
output_dir = args.output_dir.resolve()
query_path = root/'data/processed/evaluation_queries.json'
snapshot = bundle/'releases/experiment-20261205-9e5a36c11474'
r = ranker.pilot.Retriever(snapshot)
pool = ranker.read(snapshot/'source_pool.json')
signals = {row['component_id']:ranker.source_signals(row,pool) for row in r.records}
docs = list(ranker.pilot.raw_documents(r.records))
records = {c['component_id']:c for c in r.records}
scenarios = ranker.read(query_path)
rq1, rq2, blind = [], [], []
for s in scenarios:
    q = {k:s[k] for k in ('text','must')}
    qid = s['id']
    anchor = s.get('anchor')
    ranks = {'constraint_rerank':ranker.ranked(r,q,signals,docs)[:11]}
    scores = ranker.pilot.bm25(docs,q['text']+' '+json.dumps(q['must']))
    ranks['bm25'] = [{'component_id':cid,'score':score} for cid,score in sorted(
        ((cid,v) for cid,v in zip(records,scores) if ranker.pilot.assess(records[cid],r.audits.get(cid),q)['status']!='fail'),
        key=lambda item:(-item[1],item[0]))[:11]]
    for method in ('taxonomy','vector'):
        outcome = r.search(q,method,k=11)
        ranks[method] = sorted(
            [{k:x[k] for k in ('component_id','score')} for x in outcome['matches']+outcome['needs_review']],
            key=lambda x:(-x['score'], x['component_id']))[:11]
    selected = set()
    for method,items in sorted(ranks.items()):
        rq1.append(dict(query_id=qid,method=method,results=items[:10]))
        selected.update(x['component_id'] for x in items[:10])
        if anchor:
            replacements = [x for x in items if x['component_id']!=anchor][:5]
            rq2.append(dict(query_id=qid,method=method,anchor=anchor,results=replacements))
            selected.add(anchor)
            selected.update(x['component_id'] for x in replacements)
    for cid in sorted(selected):
        record = records[cid]
        blind.append(dict(query_id=qid,component_id=cid,scenario=s['text'],contract=s['contract'],
                          mandatory_constraints=s['must'],component_name=record['name'],family=record['family'],
                          selected_entrypoint=ranker.value(record,'selected_entrypoint'),weights=ranker.value(record,'weights'),
                          source_ids=record['evidence_source_ids']))
ranker.write_rows(output_dir/'rq1_rankings.jsonl',rq1)
ranker.write_rows(output_dir/'rq2_rankings.jsonl',rq2)
ranker.write_rows(output_dir/'blind_candidates.jsonl',blind)
ranker.write(output_dir/'run_manifest.json',{'snapshot':str(snapshot.relative_to(bundle)),'fingerprint':ranker.read(snapshot/'fingerprint.json'),
          'ranker_sha256':ranker.pilot.sha(Path(ranker.__file__).read_bytes()),
          'retriever_sha256':ranker.pilot.sha((root/'experiments/shared/retrieval.py').read_bytes()),
          'pilot_sha256':ranker.pilot.sha(ranker.ENGINE.read_bytes()),'query_sha256':ranker.pilot.sha(query_path.read_bytes()),
          'audit_pointer_sha256':r.audit_pointer_sha256,'components':len(records),'queries':len(scenarios),
          'rq1_runs':len(rq1),'rq2_planned_runs':len(rq2),'blind_candidate_pairs':len(blind)})
print(len(rq1),len(rq2),len(blind))
