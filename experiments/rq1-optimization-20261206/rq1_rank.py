"""Offline constraint-aware ranker and frozen RQ1 comparison."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT/'experiments/rq-focused-20261206'
ENGINE = ROOT/'pipelines/rq_pilot/experiment.py'
spec = importlib.util.spec_from_file_location('rq_pilot', ENGINE)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)
from retrieval import dot, validate_query
read, rows, write, write_rows = pilot.read, pilot.jsonl, pilot.write, pilot.write_rows

SENSORS = {
    'camera_only': {'camera'}, 'lidar_only': {'lidar'}, 'radar_only': {'radar'},
    'camera_and_lidar': {'camera','lidar'}, 'camera_and_radar': {'camera','radar'},
    'lidar_and_radar': {'lidar','radar'},
}
BINDINGS = {'middleware_message','component_managed_capture','component_managed_archive',
            'prepared_dataset','direct_media','direct_sample_data','self_contained'}
FORMAT = re.compile(r'\.(onnx|pth|pt|pdparams|engine|plan|tflite|safetensors|keras)(?=$|[?#"\s])',re.I)
EVAL = re.compile(r'(?:^|/)tools/(?:dist_)?(?:test|eval\w*)(?:_[a-z0-9_]+)?\.(?:py|sh)(?:\s|$)|--mode[= ]eval|(?:^|/)demo_mot_vis\.py',re.I)
OUTPUT = re.compile(
    r'\breturn\s+(?:jsonify\b|\{[^\n]*(?:detection|box|mask|prediction)|'
    r'(?:[\w]+,\s*)?(?:detections|predictions|masks|boxes|tracks)\b)|'
    r'(?:\.publish\(|->publish\()[^\n]*(?:object|result|detect)|'
    r'(?:self\.)?session\.run\(',re.I)
RENDER = re.compile(r'\breturn\s+(?:\w+\.plot\(|\w+_rgb,\s*summary|annotated(?:_image)?,\s*(?:stats|status))',re.I)


def value(record,key):
    x=record.get(key) or {}
    return x.get('value') if isinstance(x,dict) else x


def source_signals(record,pool):
    entry=value(record,'selected_entrypoint') or ''
    # Restrict code signals to source excerpts attached to the chosen entrypoint.
    files=set(re.findall(r'[\w./-]+\.(?:py|cpp|ipynb|sh)\b',entry))
    entry_code=[]
    for sid in record['evidence_source_ids']:
        source=pool[sid]
        url=(source.get('url') or '').split('#')[0]
        if any(url.endswith('/'+f) or url==f for f in files):
            entry_code.extend(seg['content'] for seg in source.get('segments',[]))
    text='\n'.join(entry_code)
    attributes=record['technical_attributes']
    deployment=attributes.get('deployment_profiles',{}).get('value') or []
    inference_signal=bool(OUTPUT.search(text))
    deployment_signal=any(d.get('verification')=='source_review' for d in deployment if isinstance(d,dict))
    rendering_signal=bool(RENDER.search(text)) and not inference_signal
    weights=value(record,'weights') or []
    if isinstance(weights,str):weights=[weights]
    formats={m.group(1).lower() for s in weights if isinstance(s,str) for m in FORMAT.finditer(s)}
    return {'entrypoint_code':bool(text),'structured_output_signal':inference_signal,
            'deployment_source_review':deployment_signal,'rendering_signal':rendering_signal,
            'benchmark_entrypoint_signal':bool(EVAL.search(entry)),
            'formats':formats}


def support_score(record,signals,query):
    proposal=record['classifier_proposal']
    route=proposal['proposed_path']
    keys=[n.rsplit('/',1)[-1] for n in route[1:]]
    must=query['must']
    parts={}
    if 'task' in must and keys:
        parts['primary_task']=2 if keys[0]==must['task'] else -2
    if 'sensors' in must:
        found=next((SENSORS[key] for key in keys if key in SENSORS),None)
        declared={str(x).lower() for x in record.get('declared_sensors',[])}
        want=set(must['sensors'])
        if found is not None:
            parts['sensors']=1.5 if found==want else -1.5
        elif declared:
            parts['sensors']=.5 if declared==want else -.5
    if 'dimension' in must:
        dimensions={k[-2:] for k in keys if re.fullmatch(r'(?:localization|tracking)_[123]d',k)}
        if 'has_3d_boxes' in keys:dimensions.add('3d')
        if not dimensions:
            guess=re.search(r'\b([123]d)_',record.get('admission_task') or '')
            if guess:
                parts['dimension']=.5 if guess[1]==must['dimension'] else -.5
        else:
            parts['dimension']=1 if must['dimension'] in dimensions else -1
    if 'input_binding' in must:
        binding=next((k for k in reversed(keys) if k in BINDINGS),None)
        if binding is not None:
            parts['input_binding']=1.5 if binding==must['input_binding'] else -1.5
    if 'model_format' in must and signals['formats']:
        parts['model_format']=1.5 if must['model_format'] in signals['formats'] else -1.5
    if signals['structured_output_signal']:
        parts['selected_code_output']=1.5
    if signals['deployment_source_review']:
        parts['deployment_documentation']=1.5
    if signals['benchmark_entrypoint_signal']:
        parts['benchmark_entrypoint']=-1.5
    if signals['rendering_signal']:
        parts['rendering_only_hint']=-1
    if proposal['decision']=='evaluation_only':
        parts['evaluation_evidence_grade']=-1
    return parts


def ranked(r, query, signals, docs):
    validate_query(query)
    text=query['text']+' '+json.dumps(query['must'])
    lexical=pilot.bm25(docs,text)
    vec=dot(r.vec['components'],r.embed(text))
    # Normalize rank signals to comparable scales. Structural signals are soft.
    lex_order=sorted(range(len(lexical)),key=lambda i:(-lexical[i],r.records[i]['component_id']))
    vec_order=sorted(range(len(vec)),key=lambda i:(-float(vec[i]),r.records[i]['component_id']))
    lex_positions={i:rank for rank,i in enumerate(lex_order,1)}
    vec_positions={i:rank for rank,i in enumerate(vec_order,1)}
    result=[]
    for i,record in enumerate(r.records):
        cid=record['component_id']
        if pilot.assess(record,r.audits.get(cid),query)['status']=='fail':
            continue
        contributions=support_score(record,signals[cid],query)
        lexical_vector=30/(30+lex_positions[i])+30/(30+vec_positions[i])
        total=sum(contributions.values())+lexical_vector
        result.append({'component_id':cid,'score':round(total,8),'reasons':contributions,
                       'lexical_rank':lex_positions[i],'vector_rank':vec_positions[i]})
    return sorted(result,key=lambda row:(-row['score'],row['component_id']))


def label(row):
    values=set(row['judgments'].values())
    return 'fail' if 'fail' in values else 'pass' if values=={'pass'} else 'unknown'


def evaluation(runs, labels, k=10):
    output={}
    for method in sorted({x['method'] for x in runs}):
        detail={}
        for run in (x for x in runs if x['method']==method):
            qid=run['query_id']; ranked=run['results'][:k]
            assert len(ranked)==k and len({row['component_id'] for row in ranked})==k
            c=Counter(labels.get((qid,x['component_id']),'unjudged') for x in ranked)
            hits=[i for i,x in enumerate(ranked,1) if labels.get((qid,x['component_id']))=='pass']
            detail[qid]={'counts':dict(c),'confirmed_ranks':hits,
                         'precision_bounds':[c['pass']/k,(k-c['fail'])/k]}
        total=Counter()
        for v in detail.values():total.update(v['counts'])
        denom=k*len(detail)
        output[method]={'positions':denom,'confirmed':total['pass'],'fail':total['fail'],
                        'evidence_unknown':total['unknown'],'never_annotated':total['unjudged'],
                        'queries_with_confirmed_hit':sum(bool(v['confirmed_ranks']) for v in detail.values()),
                        'precision_bounds':[total['pass']/denom,(denom-total['fail'])/denom],
                        'per_query':detail}
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'experiments/rq1-optimization-20261206')
    parser.add_argument('--query',type=Path)
    args=parser.parse_args()
    snapshot=Path(read(ROOT/'experiments/rq-pilot-20261205/summary.json')['snapshot'])
    r=pilot.Retriever(snapshot)
    pool=read(snapshot/'source_pool.json')
    signals={row['component_id']:source_signals(row,pool) for row in r.records}
    docs=list(pilot.raw_documents(r.records))
    if args.query:
        query=read(args.query)
        print(json.dumps(ranked(r,query,signals,docs)[:10],ensure_ascii=False,indent=2))
        return
    scores=read(ENGINE.parent/'queries.json')
    runs=[]
    for scenario in scores:
        query={'text':scenario['scenario'],'must':scenario['must'],'prefer':{}}
        runs.append({'query_id':scenario['id'],'method':'constraint_rerank','results':ranked(r,query,signals,docs)[:10]})
    original=rows(PRIOR/'rq1_rankings.jsonl')
    annotations=rows(PRIOR/'judgments.jsonl')
    labels={(row['query_id'],row['component_id']):label(row) for row in annotations}
    summary=evaluation(original+runs,labels)
    catalog={row['component_id']:row for row in r.records}
    queue=[]
    for run in runs:
        scenario=next(item for item in scores if item['id']==run['query_id'])
        for item in run['results']:
            cid=item['component_id']
            if (run['query_id'],cid) in labels:continue
            comp=catalog[cid]
            queue.append({'query_id':run['query_id'],'component_id':cid,'scenario':scenario['scenario'],
                          'mandatory_constraints':scenario['must'],'component_name':comp['name'],
                          'selected_entrypoint':comp['selected_entrypoint'],'weights':comp['weights'],
                          'config':comp['config'],'source_refs':[{'source_id':sid,**r.source_meta[sid]} for sid in comp['evidence_source_ids']],
                          'judgments':dict.fromkeys(['inference_boundary',*scenario['must']])})
    args.output.mkdir(parents=True,exist_ok=True)
    write_rows(args.output/'reranked_top10.jsonl',runs)
    write_rows(args.output/'new_candidate_annotation_queue.jsonl',sorted(queue,key=lambda x:(x['query_id'],x['component_id'])))
    write(args.output/'comparison.json',{'methods':summary,'new_candidates_to_annotate':len(queue),
                                         'queries_reused_for_development_diagnostic':True,
                                         'ranker_uses_relevance_labels':False,'source_signals_are_heuristic':True})
    print(json.dumps({m:{k:v for k,v in x.items() if k!='per_query'} for m,x in summary.items()},indent=2))

if __name__=='__main__':main()
