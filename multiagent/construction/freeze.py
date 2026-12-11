"""Freeze an admitted perception corpus and its provenance as an immutable release."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from jsonschema import Draft202012Validator, FormatChecker

TARGET=3000
TASKS=('2d_object_detection','3d_object_detection','2d_tracking','3d_tracking','object_tracking','lane_detection',
       'semantic_segmentation','instance_segmentation','panoptic_segmentation','moving_object_segmentation',
       'image_segmentation','multitask_road_perception','vectorized_map_perception')
OUTSIDE={
    'modelscope-f879dc9d5f11a3ae':'optical flow checkpoint',
    'modelscope-56d13a98c204e27c':'optical flow checkpoint',
    'modelscope-4dfa53fa35c9a284':'optical flow checkpoint',
    'modelscope-6597930c74ad779d':'optical flow checkpoint',
}
def read(path):
    return [json.loads(line) for line in path.open() if line.strip()]
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(path,value):
    path.write_text(json.dumps(value,sort_keys=True,indent=2,ensure_ascii=False)+'\n')
def jsonl(path,rows):
    path.write_text(''.join(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n' for r in rows))
def documented(row,name):
    item=row.get(name)
    return isinstance(item,dict) and item.get('status')=='documented' and bool(item.get('sources')) and item.get('value') is not None

def model_family(name):
    normalized=re.sub(r'[^a-z0-9]+','',name.lower())
    if normalized in ('unknown','ultralyticsyolo','yolo','unspecified'): return None
    match=re.fullmatch(r'yolov?(\d+)(?:[nslmx])?',normalized)
    if match: return 'yolo'+match[1]
    aliases={'yolox':'yolox','pointpillars':'pointpillars','pointpillarnet':'pointpillars',
             'secondiou':'second','secondnet':'second','pvrcnnplusplus':'pvrcnn','pvrcnnpp':'pvrcnn',
             'deeplabv3plus':'deeplabv3','deeplabv3p':'deeplabv3','deeplab':'deeplabv3',
             'ultrafastlanedetection':'ufld','ultrafast':'ufld','ultrafastv2':'ufld','ufldv2':'ufld',
             'maskformer2':'mask2former','mask2formerv2':'mask2former','segformermixture':'segformer'}
    return aliases.get(normalized,normalized) or None

def canonical(row,fp):
    row=row.copy()
    for field in ('weights','entrypoint','config','input_contract','output_contract','dataset','target_latency'):
        if isinstance(row.get(field),dict) and 'sources' in row[field]:
            row[field]=row[field]|{'sources':list(dict.fromkeys(row[field]['sources']))}
    row['checkpoint_runtime_tested']=bool(row.get('checkpoint_runtime_tested') or row.get('upstream_checkpoint_executed'))
    row['weight_check_method']='public_response_and_source_evidence'
    row['normalized_family_id']=model_family(row['family_id'])
    if row.get('static_checkpoint_metadata'):
        if row['normalized_family_id'] is None:
            row['normalized_family_id']=model_family(row['static_checkpoint_metadata']['class'].replace('DetectionModel','')) if row['static_checkpoint_metadata']['class']=='RTDETRDetectionModel' else None
        row['weight_check_method']='checkpoint_structure_and_documented_runtime'
    if fp:
        row['tensor_fingerprint']=fp
    for field in ('config','input_contract','output_contract','dataset','target_latency'):
        if field not in row:
            row[field]={'status':'unknown','value':None,'sources':[]}
    return row

def source_links_schema():
    return {'type':'array','items':{'type':'string','format':'uri','pattern':'^https://'},'minItems':1,'uniqueItems':True}

def schema():
    field=lambda spec:{'type':'object','required':['status','value','sources'],
          'properties':{'status':{'const':'documented'},'value':spec,'sources':source_links_schema()}}
    text={'type':'string','minLength':1,'pattern':'\\S'}
    evidence={'oneOf':[field({'type':['string','number','object','array','boolean']}),
                       {'type':'object','required':['status','value','sources'],
                        'properties':{'status':{'enum':['unknown','inferred','not_applicable']},'value':{},'sources':{'type':'array'}}}]}
    return {'$schema':'https://json-schema.org/draft/2020-12/schema',
            'title':'Autonomous-driving perception component with public weights',
            'type':'object','required':['component_id','name','family_id','normalized_family_id','task','repository','source_revision','weights','entrypoint',
                   'binary_access_probe','weight_check_method','checkpoint_runtime_tested','config','input_contract','output_contract','dataset','target_latency'],
            'anyOf':[{'required':['public_access_checks']},{'required':['weight_access']},{'required':['weight_access_evidence']}],
            'properties':{'component_id':text,'name':text,'family_id':text,
                 'normalized_family_id':{'type':['string','null']},'task':{'enum':list(TASKS)},
                 'repository':{'type':'string','format':'uri','pattern':'^https://'},'source_revision':text,
                 'weights':field(source_links_schema()),'entrypoint':field(text),'binary_access_probe':{'const':'passed'},
                 'checkpoint_runtime_tested':{'type':'boolean'},'weight_check_method':text,
                 'weight_access':{'type':'object','required':['status'],'properties':{'status':{'const':'binary_response'}}},
                 'public_access_checks':{'type':'array','minItems':1,'items':{'type':'object','required':['url','passed','size','prefix_sha256'],
                    'properties':{'url':{'type':'string','format':'uri'},'passed':{'const':True},'size':{'type':'integer','minimum':128},
                    'prefix_sha256':{'type':'string','pattern':'^[0-9a-f]{64}$'}}}},
                 'weight_access_evidence':{'type':'array','minItems':1},'weight_bytes':{'type':'integer','minimum':1},
                 **{k:evidence for k in ('config','input_contract','output_contract','dataset','target_latency')}}}

def ranking(row):
    return (not bool(row.get('weight_sha256')),row['component_id'].startswith('checkpoint-io-'),
            not documented(row,'config'),row['component_id'])
def package_key(row):
    url=row['weights']['value'][0]
    match=re.match(r'https://www\.kaggle\.com/api/v1/models/(.+?/\d+)/download(?:/([^?#]+))?$',url,re.I)
    if match:
        member=match[2] or row.get('weight_member')
        if member:
            return match[1].lower(),member
        if row['component_id']=='kaggle-143688-1':
            return match[1].lower(),'best.pt'
    return None

def release(rows,tensors):
    by_tensor=defaultdict(list)
    selected=[]
    aliases=[]
    seen_package={}
    for row in sorted(rows,key=ranking):
        cid=row['component_id']
        if cid in OUTSIDE:
            aliases.append({'component_id':cid,'reason':OUTSIDE[cid]})
            continue
        package=package_key(row)
        if package in seen_package:
            aliases.append({'component_id':cid,'retained_component_id':seen_package[package],
                            'reason':'same named member of the same versioned Kaggle package'})
            continue
        if package:
            seen_package[package]=cid
        fp=tensors.get(cid)
        obj=canonical(row,fp)
        if fp: by_tensor[fp].append(obj)
        else: selected.append(obj)
    for fp,group in by_tensor.items():
        keep,*others=sorted(group,key=ranking)
        selected.append(keep)
        for r in others:
            aliases.append({'component_id':r['component_id'],'retained_component_id':keep['component_id'],
                            'reason':'matching PyTorch storage size and CRC inventory','fingerprint':fp})
    return sorted(selected,key=lambda r:r['component_id']),aliases

def manifest(rows):
    sources=defaultdict(lambda:{'components':[],'tasks':set(),'weight_evidence_urls':set(),'inference_evidence_urls':set()})
    for r in rows:
        source=sources[r['repository'],r['source_revision']]
        source['components'].append(r['component_id'])
        source['tasks'].add(r['task'])
        source['weight_evidence_urls'].update(r['weights']['sources'])
        source['inference_evidence_urls'].update(r['entrypoint']['sources'])
    return [{'repository':repo,'revision':rev,'count':len(group['components']),
            **{k:sorted(v) for k,v in group.items()}} for (repo,rev),group in sorted(sources.items())]

def coverage(rows,sources):
    counts=Counter(r['task'] for r in rows)
    per_task={}
    fields=('weights','entrypoint','config','input_contract','output_contract','dataset','target_latency')
    for task in sorted(counts):
        task_rows=[r for r in rows if r['task']==task]
        per_task[task]={'components':len(task_rows),'evidence':{k:sum(documented(r,k) for r in task_rows) for k in fields}}
    details={k:sum(documented(r,k) for r in rows) for k in fields}
    extras={k:sum(bool(r.get(k)) for r in rows) for k in ('sensor_modalities','weight_bytes','weight_sha256','tensor_fingerprint',
               'evidence_sha256','deployment_profiles','normalized_family_id','checkpoint_runtime_tested')}
    extra_stats={'input_interface_evidence':sum(documented(r,'input_contract') or documented(r,'inputs') for r in rows),
           'output_interface_evidence':sum(documented(r,'output_contract') or documented(r,'outputs') for r in rows),
           'fusion_flag_true':sum(r.get('fusion') is True for r in rows),
           'multiple_sensors_documented':sum(len(v)>1 for r in rows
               if (v:=r.get('sensor_modalities')) and isinstance(v,list))}
    return {'components':len(rows),'repository_revisions':len(sources),'tasks':per_task,
            'documented_evidence':details,'populated_metadata':extras|extra_stats,
            'coverage_fraction':{k:round(n/len(rows),6) for k,n in (details|extras|extra_stats).items()}}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('candidate',type=Path)
    p.add_argument('tensor_audit',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--check-only',action='store_true')
    a=p.parse_args()
    raw=read(a.candidate)
    tensors={r['component_id']:r['tensor_crc_size_fingerprint'] for r in read(a.tensor_audit) if r['status']=='fingerprinted'}
    rows,aliases=release(raw,tensors)
    spec=schema()
    Draft202012Validator.check_schema(spec)
    validator=Draft202012Validator(spec,format_checker=FormatChecker())
    errors=[]
    ids=set()
    for r in rows:
        cid=r['component_id']
        for err in validator.iter_errors(r): errors.append({'component_id':cid,'path':list(err.path),'error':err.message})
        if cid in ids: errors.append({'component_id':cid,'error':'duplicate component ID'})
        ids.add(cid)
        if any(urlsplit(u).hostname is None for u in r['weights']['value']): errors.append({'component_id':cid,'error':'weight URL lacks a host'})
    passed=len(rows)>=TARGET and not errors
    print(json.dumps({'components':len(rows),'deduplication_and_scope_holds':len(aliases),'validation_errors':len(errors),'examples':errors[:8],'eligible_to_freeze':passed},ensure_ascii=False))
    if a.check_only: return
    if not passed: raise SystemExit('Corpus did not pass the freeze gate')
    a.output.mkdir(parents=True,exist_ok=False)
    sources=manifest(rows)
    dump(a.output/'component_schema.json',spec)
    jsonl(a.output/'components.jsonl',rows)
    dump(a.output/'source_manifest.json',sources)
    dump(a.output/'evidence_coverage.json',coverage(rows,sources))
    jsonl(a.output/'tensor_aliases_and_scope_holds.jsonl',aliases)
    dump(a.output/'validation.json',{'components_checked':len(rows),'schema_errors':errors,'unique_component_ids':len(ids),
         'minimum_components':TARGET,'passed':True,'validation_scope':'Schema and retained source evidence. No per-component runtime execution required.'})
    files={f.name:sha(f) for f in a.output.iterdir() if f.is_file()}
    dump(a.output/'freeze_manifest.json',{'release':a.output.name,'minimum_components':TARGET,'components':len(rows),
        'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'files':files,
        'inputs':{a.candidate.name:sha(a.candidate),a.tensor_audit.name:sha(a.tensor_audit)},
        'identity_checks':['pinned URL and available full file digest','multi-range byte comparison','matching PyTorch tensor archive CRC and size inventory']})
if __name__=='__main__':
    main()
