"""Node-wise MCPacific role runner with an isolated holdout and resumable call logs."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
from threading import BoundedSemaphore
import time

import numpy as np

from build import Encoder
from freeze import dump, jsonl, read, sha
import prompts

ROLES={'designer':prompts.DESIGNER,'classifier':prompts.CLASSIFIER,'refiner':prompts.REFINER,
       'mece_validator':prompts.MECE,'leaf_validator':prompts.LEAF}
CONFIDENCE=.55
MAX_REFINEMENTS=3
MAX_CHILDREN=12
ROLE_WORKDIR=Path(tempfile.gettempdir())/'ad-mcpacific-agents'
ROLE_WORKDIR.mkdir(exist_ok=True)
DATASETS=('design','development','holdout','mapping_pool','same_family_reserve','unknown_family_pool')
RULE_CONTRACT='Sensor modality, primary result, input protocol, deployment conditions, output geometry and known constraints.'
MODEL='gpt-6.1-sol'

def compact(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'))
def hash_text(text):
    return hashlib.sha256(text.encode()).hexdigest()
def chunks(rows,limit):
    return [rows[i:i+limit] for i in range(0,len(rows),limit)]
def value(row,*fields):
    for field in fields:
        obj=row.get(field)
        if isinstance(obj,dict) and obj.get('status')=='documented':
            return obj.get('value')
    return None
def profile(row):
    return [{k:v for k,v in p.items() if k in ('backend','hardware','platform','precision','model_format') and v}
            for p in row.get('deployment_profiles',[])][:3]
def normalize(row):
    modality=row.get('sensor_modalities')
    if isinstance(modality,dict):
        modality=modality.get('value') if modality.get('status')=='documented' else None
    inp=value(row,'inputs','input_contract')
    out=value(row,'outputs','output_contract')
    if isinstance(inp,dict):
        inp={k:v for k,v in inp.items() if k!='detail' and v is not None}
    if isinstance(out,dict):
        out={k:v for k,v in out.items() if k!='detail' and v is not None}
        for k in ('class_names','labels'):
            if k in out and len(out[k])>16:
                out[k]=out[k][:16]
                out['labels_truncated']=True
    return {'id':row['component_id'],'name':row['name'][:110],'task':row['task'],'sensors':sorted(modality) if modality else None,
            'input':inp,'output':out,'inference':row['entrypoint']['value'][:115],
            'profiles':profile(row) or None,'secondary_tasks':row.get('secondary_tasks'),
            'dataset':value(row,'dataset'),'latency':value(row,'target_latency')}
def semantic(r):
    return {k:v for k,v in r.items() if k!='id' and v is not None}

def sampled(rows,cap,salt):
    by=defaultdict(list)
    for r in rows:
        by[(r['task'],tuple(r['sensors'] or []),type(r['output']).__name__,bool(r['profiles']))].append(r)
    for members in by.values(): members.sort(key=lambda r:hash_text(salt+r['id']))
    strata=sorted(by,key=lambda k:(len(by[k]),k))
    result=[]
    for index in range(max(map(len,by.values()),default=0)):
        for key in strata:
            if index<len(by[key]):
                result.append(by[key][index])
                if len(result)==cap: return result
    return result

class Agent:
    def __init__(self,work,model,workers):
        self.work=work
        self.model=model
        self.pool=ThreadPoolExecutor(max_workers=workers)
        self.call_limit=BoundedSemaphore(workers)

    def call(self,role,node,phase,data,validate=lambda r:None):
        with self.call_limit:
            return self._call(role,node,phase,data,validate)

    def _call(self,role,node,phase,data,validate):
        payload=prompts.COMMON+'\n\n'+ROLES[role]+'\n\n'+compact(data)
        key=hash_text(self.model+'\n'+payload)[:14]
        folder=self.work/'calls'/node.replace('/','__')
        folder.mkdir(parents=True,exist_ok=True)
        file=folder/f'{phase}-{role}-{key}.json'
        if file.exists():
            saved=json.loads(file.read_text())
            validate(saved['response'])
            return saved['response']
        command=['codex','exec','--ephemeral','--skip-git-repo-check','--sandbox','read-only','-C',str(ROLE_WORKDIR),'-m',self.model]
        for attempt in range(3):
            failure=None
            with tempfile.TemporaryDirectory(dir=ROLE_WORKDIR,prefix='reply-') as td:
                output=Path(td)/'output.json'
                try:
                    process=subprocess.run(command+['-o',str(output),'-'],input=payload,text=True,
                           capture_output=True,timeout=160)
                    if process.returncode:
                        if 'usage limit' in process.stderr.lower():
                            notice=next((x.strip() for x in reversed(process.stderr.splitlines()) if 'usage limit' in x.lower()),'Model quota exhausted')
                            raise RuntimeError(notice)
                        raise ValueError('process exit '+str(process.returncode)+' '+process.stderr[-2300:])
                    raw=output.read_text().strip()
                    if raw.startswith('```'): raw=re.sub(r'^\x60{3}(?:json)?\s*|\s*\x60{3}$','',raw).strip()
                    result=json.loads(raw)
                    if not isinstance(result,dict): raise ValueError('expected object')
                    validate(result)
                    usage=re.search(r'tokens used\s+([\d,]+)',process.stderr)
                    data_file={'role':role,'node':node,'phase':phase,'model':self.model,'input':data,
                               'response':result,'attempt':attempt+1,
                               'reported_tokens':int(usage[1].replace(',','')) if usage else None}
                    temporary=file.with_suffix('.partial')
                    dump(temporary,data_file); temporary.replace(file)
                    return result
                except (ValueError,OSError,subprocess.SubprocessError) as exc:
                    failure=str(exc)
            (folder/f'{phase}-{role}-{key}-error-{attempt+1}.txt').write_text(failure)
            time.sleep(1+attempt)
        raise RuntimeError(f'{node} {phase} {role}: {failure}')

def check_design(obj,allow_terminal=True):
    if type(obj.get('terminal')) is not bool: raise ValueError('missing terminal boolean')
    cats=obj.get('categories')
    if obj['terminal'] and allow_terminal and cats==[] and isinstance(obj.get('rationale'),str) and obj['rationale'].strip():
        obj.setdefault('dimension_name',''); obj.setdefault('dimension_definition','')
        return
    for k in ('dimension_name','dimension_definition','rationale'):
        if not isinstance(obj.get(k),str) or not obj[k].strip(): raise ValueError('missing '+k)
    if obj['terminal'] or not isinstance(cats,list) or not 2<=len(cats)<=MAX_CHILDREN:
        raise ValueError('invalid number of categories')
    for cat in cats:
        for k in ('key','name','definition','inclusion_criteria','exclusion_criteria'):
            if not isinstance(cat.get(k),str) or not cat[k].strip(): raise ValueError('missing category '+k)
        if not re.fullmatch('[a-z][a-z0-9_]{0,44}',cat['key']): raise ValueError('invalid category key')
    if len({c['key'] for c in cats})!=len(cats): raise ValueError('duplicate categories')
def leaf_shape(response):
    if type(response.get('interchangeable')) is not bool or response.get('status') not in (
       'compatible_on_documented_contract','incompatible','insufficient_evidence','singleton'):
        raise ValueError('invalid leaf verdict')
    if not response.get('rationale') or not isinstance(response.get('missing_evidence'),list):
        raise ValueError('missing leaf reasons')
    compatible=response['status'] in ('compatible_on_documented_contract','singleton')
    if compatible!=response['interchangeable']: raise ValueError('inconsistent verdict')
def mece_shape(r):
    names=('valid','mutually_exclusive','collectively_exhaustive_given_sufficient_evidence','single_dimension')
    if any(type(r.get(k)) is not bool for k in names) or not isinstance(r.get('issues'),list):
        raise ValueError('invalid MECE verdict')
    if r['valid'] and not all(r[k] for k in names): raise ValueError('contradictory MECE verdict')
    if r.get('repair') is not None:
        # A repair is advice to the independent Refiner, never an adopted split.
        if not isinstance(r['repair'],dict): raise ValueError('invalid suggested repair')

def role_leaf(agent,node,phase,path,rows):
    examples=sampled(rows,16,node+phase)
    payload={'path':path,'node_population':len(rows),'components':examples,'contract':RULE_CONTRACT}
    return agent.call('leaf_validator',node,phase,payload,leaf_shape)

def classify_batch(agent,node,phase,design,rows):
    id_map={f'c{i:02}':r['id'] for i,r in enumerate(rows)}
    items=[semantic(r)|{'id':opaque} for opaque,r in zip(id_map,rows)]
    keys={c['key'] for c in design['categories']}
    def check(data):
        vals=data.get('assignments')
        if not isinstance(vals,list) or len(vals)!=len(id_map) or {x.get('id') for x in vals}!=id_map.keys():
            raise ValueError('output does not cover the input IDs once')
        for a in vals:
            if a.get('category_key') not in keys|{None} or not isinstance(a.get('confidence'),(int,float)) or not 0<=a['confidence']<=1:
                raise ValueError('malformed assignment')
            if not isinstance(a.get('reason'),str): raise ValueError('missing assignment reason')
    output=agent.call('classifier',node,phase,{'dimension':design['dimension_name'],
         'definition':design['dimension_definition'],'categories':design['categories'],'components':items},check)
    return {id_map[a['id']]:{'category':a.get('category_key') if a['confidence']>=CONFIDENCE else None,
          'proposed_category':a.get('category_key'),'confidence':a['confidence'],'reason':a['reason'],'method':'classifier'}
          for a in output['assignments']}

def classify(agent,node,phase,design,rows,batch=22):
    tasks=[(f'{phase}-{i:03}',part) for i,part in enumerate(chunks(rows,batch))]
    futures=[agent.pool.submit(classify_batch,agent,node,tag,design,part) for tag,part in tasks]
    return {k:v for f in futures for k,v in f.result().items()}

def dev_evidence(rows,labels):
    by_id={r['id']:r for r in rows}
    failures=[by_id[k]|{'classifier':a} for k,a in labels.items() if a['category'] is None]
    per_cat=defaultdict(list)
    for cid,x in labels.items():
        if x['category']: per_cat[x['category']].append(by_id[cid]|{'classifier':x})
    return failures,dict(per_cat)
def pilot_report(rows,labels,population):
    failures=sum(labels[r['id']]['category'] is None for r in rows)
    n=len(rows)
    rate=failures/n if n else None
    return {'samples':n,'failures':failures,'failure_rate':rate,
            'projected_failures':None if rate is None else round(population*rate,2),
            'threshold_pass':bool(n and rate<=.05 and population*rate<=50),
            'category_counts':dict(Counter(x['category'] or 'unresolved' for x in labels.values()))}

def design_node(agent,node,path,rows,development,max_depth):
    if not rows:
        return {'status':'unvalidated','reason':'no_design_family_at_node','refinements':[]}
    if len(rows)<18 or len(path)>=max_depth or not development:
        leaf=role_leaf(agent,node,'initial-leaf',path,rows)
        if leaf['interchangeable'] and development and len(rows)>1:
            independently=role_leaf(agent,node,'development-leaf',path,development)
            if independently['interchangeable']:
                return {'status':'leaf','leaf_validation':leaf,'development_leaf_validation':independently,'refinements':[]}
            leaf=independently
        if len(rows)==1 or len(path)>=max_depth or not development:
            return {'status':'unvalidated','reason':'restricted_leaf_evidence_or_depth',
                    'leaf_validation':leaf,'refinements':[]}
    else:
        leaf=None
    design_rows=sampled(rows,40 if not path else 24,node)
    dev_rows=sampled(development,54 if not path else 26,node+'dev')
    design_payload={'path':path,'population':len(rows)+len(development),'maximum_categories':MAX_CHILDREN,
                 'design_components':design_rows,'leaf_feedback':leaf}
    proposal=agent.call('designer',node,'initial',design_payload,check_design)
    if proposal['terminal']:
        check=role_leaf(agent,node,'designer-terminal',path,rows)
        if check['interchangeable'] and development:
            independent=role_leaf(agent,node,'development-terminal',path,development)
            if independent['interchangeable']:
                return {'status':'leaf','initial_design':proposal,'leaf_validation':check,'development_leaf_validation':independent,'refinements':[]}
            check=independent
        proposal=agent.call('designer',node,'after-rejected-leaf',design_payload|{'leaf_feedback':check},check_design)
        if proposal['terminal']:
            return {'status':'unvalidated','reason':'no_defensible_split','leaf_validation':check,'initial_design':proposal,'refinements':[]}
    original=proposal
    rounds=[]
    accepted=None
    for ix in range(MAX_REFINEMENTS+1):
        tag=f'r{ix}'
        trial=classify(agent,node,tag+'-pilot',proposal,dev_rows)
        failures,categories=dev_evidence(dev_rows,trial)
        metrics=pilot_report(dev_rows,trial,len(rows)+len(development))
        validator=agent.call('mece_validator',node,tag,{'path':path,'design':proposal,
            'pilot_by_category':{k:v[:3] for k,v in categories.items()},
            'diagnostic_failures':failures[:12],
            'design_examples':design_rows[:8],'maximum_categories':MAX_CHILDREN},mece_shape)
        dimension_text=re.sub('[^a-z]+',' ',proposal['dimension_name'].lower()).strip()
        repeated=dimension_text in {re.sub('[^a-z]+',' ',p['dimension'].lower()).strip() for p in path}
        rounds.append({'revision':ix,'design':proposal,'pilot':metrics,'pilot_assignments':trial,
                       'mece':validator,'repeats_ancestor_dimension':repeated})
        if validator['valid'] and metrics['threshold_pass'] and not repeated:
            accepted=rounds[-1]
            break
        if ix==MAX_REFINEMENTS: break
        revised=agent.call('refiner',node,tag,{'path':path,'current_design':proposal,
            'diagnostic_failures':failures[:16],'pilot_metrics':metrics,'mece_validator_feedback':validator,
            'maximum_categories':MAX_CHILDREN},partial(check_design,allow_terminal=False))
        rounds[-1]['refiner_proposal']=revised
        proposal=revised
    if accepted is None:
        eligible=[r for r in rounds if r['mece']['valid'] and not r['repeats_ancestor_dimension']]
        accepted=min(eligible,key=lambda r:(r['pilot']['failures'],r['revision'])) if eligible else None
    if accepted is None:
        terminal=role_leaf(agent,node,'failed-split',path,rows)
        return {'status':'unvalidated','reason':'no_mece_approved_split','initial_design':original,
                'leaf_validation':terminal,'refinements':rounds}
    return {'status':'split','initial_design':original,'design':accepted['design'],
            'selected_revision':accepted['revision'],'pilot_threshold_met':accepted['pilot']['threshold_pass'],
            'mece':accepted['mece'],'refinements':rounds}

def map_batch(agent,node,path,design,rows,encoder,calibration,phase):
    descriptions=[compact(semantic(r)) for r in rows]
    cats=design['categories']
    ct=[design['dimension_name']+' '+c['name']+' '+c['definition']+' '+c['inclusion_criteria'] for c in cats]
    results={}
    if not rows: return results
    scores=encoder.encode(descriptions)@encoder.encode(ct).T
    rank=np.argsort(-scores,axis=1,kind='stable')
    def candidate(i):
        first,second=rank[i,:2]
        return cats[first]['key'],float(scores[i,first]),float(scores[i,first]-scores[i,second])
    reference=[(i,calibration[r['id']]) for i,r in enumerate(rows) if r['id'] in calibration]
    policy=None
    if len(reference)>=10:
        for minimum in (.47,.52,.57,.62,.67,.72):
            for margin in (.035,.06,.09,.12):
                supported=[(candidate(i)[0],l['category']) for i,l in reference if candidate(i)[1]>=minimum and candidate(i)[2]>=margin]
                if len(supported)>=10 and all(a==b for a,b in supported):
                    current=(len(supported),minimum,margin)
                    if policy is None or current[0]>policy[0]: policy=current
    pending=[]
    for i,r in enumerate(rows):
        category,score,margin=candidate(i)
        if r['id'] in calibration:
            results[r['id']]=calibration[r['id']]
        elif policy and score>=policy[1] and margin>=policy[2]:
            rules=design['dimension_name'].lower()
            # Guard the most deployment-sensitive axes with a field-presence test.
            required=next((f for words,f in ((('sensor','modality'),'sensors'),(('backend','hardware','platform'),'profiles'),
                (('latency',),'latency'),(('input','interface'),'input'),(('output','frame','geometry','label'),'output'))
                if any(w in rules for w in words)),None)
            if required and r.get(required) is None:
                pending.append(r)
            else:
                results[r['id']]={'category':category,'confidence':None,'reason':'calibrated_embedding',
                                  'method':'embedding','similarity':round(score,5),'margin':round(margin,5)}
        else:
            pending.append(r)
    # Exact equality of normalized public descriptions permits reuse of a single judgment.
    equivalent=defaultdict(list)
    for r in pending: equivalent[compact(semantic(r))].append(r)
    unique=[group[0] for group in equivalent.values()]
    judged=classify(agent,node,phase,design,unique,28)
    for group in equivalent.values():
        judgment=judged[group[0]['id']]
        for row in group:
            results[row['id']]=judgment
    return results

def load_inputs(project):
    corpus=project/'data/collected/perception-v1'
    pilot=project/'pilot/perception-v1'
    freeze=corpus/'freeze_manifest.json'
    manifest=json.loads(freeze.read_text())
    for path,digest in manifest['files'].items():
        if sha(corpus/path)!=digest: raise ValueError('Frozen hash mismatch '+path)
    pilot_manifest=pilot/'pilot_manifest.json'
    pm=json.loads(pilot_manifest.read_text())
    if pm['freeze_manifest_sha256']!=sha(freeze): raise ValueError('Pilot linked to different corpus')
    full={r['component_id']:r for r in read(corpus/'components.jsonl')}
    members={}
    source_families={}
    for cohort in DATASETS:
        path=pilot/(cohort+'.jsonl')
        if sha(path)!=pm['cohorts'][cohort]['sha256']: raise ValueError('Pilot hash mismatch '+cohort)
        raw=read(path)
        for row in raw:
            cid=row['component_id']
            if cid in members: raise ValueError('Duplicate cohort entry '+cid)
            if {k:v for k,v in row.items() if k!='pilot_family_group'}!=full[cid]: raise ValueError('Input drift '+cid)
            members[cid]=cohort
        source_families[cohort]=set(pm['cohorts'][cohort]['families'])
    if set(members)!=set(full) or len(members)!=3059: raise ValueError('Pilot/corpus cardinality mismatch')
    cohorts=DATASETS[:3]
    if any(source_families[a]&source_families[b] for i,a in enumerate(cohorts) for b in cohorts[i+1:]):
        raise ValueError('Family overlap')
    return {cid:normalize(row) for cid,row in full.items()},members,{'freeze_sha256':sha(freeze),
                'corpus_sha256':sha(corpus/'components.jsonl'),'pilot_manifest_sha256':sha(pilot_manifest)}

def build_node(agent,work,max_depth):
    nid,path,design,dev=work
    print(f'construction {nid} design={len(design)} development={len(dev)}',flush=True)
    outpath=agent.work/'nodes'/(nid.replace('/','__')+'.json')
    outpath.parent.mkdir(exist_ok=True)
    expected={'design':sorted(r['id'] for r in design),'development':sorted(r['id'] for r in dev)}
    if outpath.exists():
        node=json.loads(outpath.read_text())
        if node['cohorts']!=expected: raise ValueError('construction input drift '+nid)
    else:
        node=design_node(agent,nid,path,design,dev,max_depth)|{'id':nid,'path':path,'cohorts':expected}
        if node['status']=='split':
            node['design_labels']=classify(agent,nid,'construction-design',node['design'],design)
            cached=node['refinements'][node['selected_revision']]['pilot_assignments']
            remainder=[r for r in dev if r['id'] not in cached]
            node['development_labels']=cached|classify(agent,nid,'construction-development',node['design'],remainder)
        dump(outpath,node)
    children=[]
    if node['status']=='split':
        for cat in node['design']['categories']:
            k=cat['key']
            child=nid+'/'+k
            selected=[[r for r in subset if node[field][r['id']]['category']==k] for field,subset in
                     [('design_labels',design),('development_labels',dev)]]
            children.append((child,[*path,{'dimension':node['design']['dimension_name'],'category':k,
                     'definition':cat['definition']}],*selected))
    return node,children

def construct(agent,rows,cohorts,max_depth):
    nodes={}
    layer=[('root',[],[r for cid,r in rows.items() if cohorts[cid]=='design'],
                   [r for cid,r in rows.items() if cohorts[cid]=='development'])]
    with ThreadPoolExecutor(max_workers=12) as pool:
        while layer:
            next_layer=[]
            jobs=[pool.submit(build_node,agent,work,max_depth) for work in layer]
            for job in jobs:
                node,children=job.result()
                nodes[node['id']]=node
                next_layer.extend(children)
            layer=next_layer
    return nodes

def route(agent,nodes,rows,cohorts,encoder,phase):
    initial=[r for cid,r in rows.items() if (cohorts[cid]=='holdout')==(phase=='holdout')]
    positions={r['id']:{'component_id':r['id'],'cohort':cohorts[r['id']],'node_id':'root','steps':[]} for r in initial}
    queue=[('root',initial)]
    while queue:
        nid,group=queue.pop(0)
        if not group: continue
        node=nodes[nid]
        print(f'{phase} {nid} items={len(group)} {node["status"]}',flush=True)
        if node['status']!='split':
            for r in group: positions[r['id']]['state']=node['status']
            continue
        calibration=node['development_labels']
        if phase=='holdout':
            labels=classify(agent,nid,phase,node['design'],group)
        else:
            ref_ids={r['id'] for r in group}
            reference=[rows[cid] for cid in calibration if cid not in ref_ids]
            labels=map_batch(agent,nid,node['path'],node['design'],[*group,*reference],encoder,calibration,phase)
            labels.update(node['design_labels'])
        branches=defaultdict(list)
        for record in group:
            cid=record['id']
            label=labels[cid]
            positions[cid]['steps'].append({'node':nid,**label})
            cat=label['category']
            if cat:
                child=nid+'/'+cat
                positions[cid]['node_id']=child
                branches[child].append(record)
            else:
                positions[cid]['state']='unresolved'
        queue.extend(sorted(branches.items()))
    return sorted(positions.values(),key=lambda a:a['component_id'])

def final_leaf_reviews(agent,nodes,rows,assignments):
    populations=defaultdict(list)
    for item in assignments:
        if item['state']!='unresolved':
            populations[item['node_id']].append(rows[item['component_id']])
    pending={nid:agent.pool.submit(role_leaf,agent,nid,'mapped-leaf',nodes[nid]['path'],group)
             for nid,group in sorted(populations.items())
             if len(group)>=2 or nodes[nid]['status']=='leaf'}
    return {nid:job.result() for nid,job in pending.items()}
def validate_outputs(nodes,rows,assignments):
    ids=[a['component_id'] for a in assignments]
    if len(ids)!=len(set(ids)) or set(ids)!=set(rows): raise ValueError('Assignment invariants failed')
    for a in assignments:
        node_id='root'
        for step in a['steps']:
            if step['node']!=node_id or nodes[node_id]['status']!='split': raise ValueError('Unexpected assignment step')
            cat=step['category']
            if cat:
                node_id+='/'+cat
        if node_id!=a['node_id'] or node_id not in nodes: raise ValueError('Unknown final node')
def summarize(nodes,assignments,reviews):
    by=defaultdict(list)
    counts=Counter()
    for a in assignments:
        by[a['cohort']].append(a)
        counts.update(s['method'] for s in a['steps'])
    def outcomes(group):
        return {'total':len(group),'states':dict(Counter(a['state'] for a in group)),
                'depth':dict(Counter(a['node_id'].count('/') for a in group))}
    call_counts=Counter()
    for p in (AGENT.work/'calls').glob('*/*.json'):
        call_counts[json.loads(p.read_text())['role']]+=1
    splits=[n for n in nodes.values() if n['status']=='split']
    return {'components':len(assignments),'nodes':len(nodes),'node_states':dict(Counter(n['status'] for n in nodes.values())),
        'selected_splits_mece_approved':sum(n['mece']['valid'] for n in splits),
        'selected_splits_pilot_threshold_met':sum(n['pilot_threshold_met'] for n in splits),
        'revised_splits':sum(n['selected_revision']>0 for n in splits),
        'refinement_calls':call_counts['refiner'],'calls':dict(call_counts),
        'final_leaf_review_status':dict(Counter(r['status'] for r in reviews.values())),
        'full_tree_semantic_coverage_validated':all(a['state']=='leaf' for a in assignments) and bool(reviews) and all(r['interchangeable'] for r in reviews.values()),
        'mapping_methods_including_pilot':dict(counts),'cohorts':{k:outcomes(g) for k,g in sorted(by.items())},
        'all':outcomes(assignments),'holdout':outcomes(by['holdout'])}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('project',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--depth',type=int,default=4)
    p.add_argument('--model',default=MODEL)
    p.add_argument('--stop-after-root',action='store_true')
    p.add_argument('--model-dir',type=Path,default=Path(__file__).parent.parent/'embeddings')
    a=p.parse_args()
    global AGENT
    AGENT=Agent(a.out,a.model,a.workers)
    a.out.mkdir(parents=True,exist_ok=True)
    rows,cohorts,inputs=load_inputs(a.project)
    dump(a.out/'inputs.json',inputs|{'model':a.model,'max_depth':a.depth,'role_prompts_sha256':sha(Path(prompts.__file__)),
          'confidence_floor':CONFIDENCE,'pilot_failure_rate_ceiling':.05,'pilot_projected_failure_ceiling':50,
          'proposal_adaptation':'Frozen family-disjoint cohorts. Evidence-gated deployment equivalence. Codex CLI role prompts.',
          'roles':list(ROLES)})
    if a.stop_after_root:
        out=design_node(AGENT,'root',[],[r for cid,r in rows.items() if cohorts[cid]=='design'],
                 [r for cid,r in rows.items() if cohorts[cid]=='development'],a.depth)
        dump(a.out/'root_experiment.json',out)
        return
    nodes=construct(AGENT,rows,cohorts,a.depth)
    dump(a.out/'taxonomy.json',{'version':'perception-mcpacific-v2','nodes':nodes})
    enc=Encoder(a.model_dir)
    holdout_path=a.out/'holdout_assignments.jsonl'
    if holdout_path.exists():
        holdout=read(holdout_path)
    else:
        holdout=route(AGENT,nodes,rows,cohorts,enc,'holdout')
        jsonl(holdout_path,holdout)
    mapped=route(AGENT,nodes,rows,cohorts,enc,'mapping')
    assignments=sorted(holdout+mapped,key=lambda t:t['component_id'])
    validate_outputs(nodes,rows,assignments)
    jsonl(a.out/'assignments.jsonl',assignments)
    leaves=final_leaf_reviews(AGENT,nodes,rows,assignments)
    dump(a.out/'leaf_reviews.json',leaves)
    jsonl(a.out/'review_queue.jsonl',[r for r in assignments if r['state']!='leaf' or r['node_id'] in leaves and not leaves[r['node_id']]['interchangeable']])
    summary=summarize(nodes,assignments,leaves)
    dump(a.out/'validation.json',summary)
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__': main()
