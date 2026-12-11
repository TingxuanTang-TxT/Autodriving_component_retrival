"""Collect revision-pinned evidence for target-task pilot and evaluation records."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import quote
from urllib.request import urlopen

from freeze import dump, read
from sample import group_id

TASKS={'lane_detection','2d_object_detection','3d_object_detection'}
COHORTS=('design','development','holdout','mapping_pool')
SEED='autodriving-v3-holdout-2026-11-15'
LIMIT={'lane_detection':1,'2d_object_detection':2,'3d_object_detection':2}

def tie(row):
    return hashlib.sha256((SEED+row['component_id']).encode()).hexdigest()

def selects(project):
    pilot=project/'pilot/perception-v1'
    manifest=json.loads((pilot/'pilot_manifest.json').read_text())
    cohorts={}
    for cohort in COHORTS:
        f=pilot/(cohort+'.jsonl')
        if hashlib.sha256(f.read_bytes()).hexdigest()!=manifest['cohorts'][cohort]['sha256']:
            raise ValueError('pilot checksum mismatch: '+cohort)
        cohorts[cohort]=read(f)
    used={group_id(r) for c in COHORTS[:3] for r in cohorts[c]}
    # Exclude exact records already presented during v2 mapped-leaf review.
    prev=project/'taxonomy/perception-mcpacific-v2/run/calls'
    seen={r['id'] for f in prev.glob('*/mapped-leaf-*.json')
          for r in json.loads(f.read_text())['input']['components']}
    groups={}
    for row in sorted(cohorts['mapping_pool'],key=tie):
        fam=group_id(row)
        task=row['task']
        if fam is None or fam in used or row['component_id'] in seen or task not in TASKS: continue
        bucket=groups.setdefault((task,fam),[])
        if len(bucket)<LIMIT[task]: bucket.append(row)
    new=[r for key in sorted(groups) for r in groups[key]]
    if len(new)==0 or {group_id(r) for r in new}&used: raise ValueError('failed independent selection')
    return cohorts,new,seen

def urls(row):
    repo=row['repository']; rev=row['source_revision']
    actual=[]
    for field in ('entrypoint','config','inputs','outputs','input_contract','output_contract','weights'):
        for url in row.get(field,{}).get('sources',[]):
            if f'/blob/{rev}/' in url and not re.search(r'\.(pt|pth|onnx|tflite|ckpt|pdparams|safetensors)(\?|$)',url,re.I):
                actual.append(url)
    if 'github.com/' in repo and re.fullmatch('[a-f0-9]{40}',rev):
        base=f'{repo}/blob/{rev}/'
        actual.append(base+'README.md')
        if '/open_model_zoo' in repo:
            name=row['name'].split()[0]
            actual.extend(base+f'{category}/{name}/README.md' for category in ('models/intel','models/public'))
    if repo.startswith('https://huggingface.co/') and re.fullmatch('[a-f0-9]{40}',rev):
        actual.extend(f'{repo}/blob/{rev}/{s}' for s in ('README.md','config.json'))
    return sorted(set(actual))

def fetch(url,folder):
    name=hashlib.sha256(url.encode()).hexdigest()[:20]+'.txt'
    file=folder/name
    try:
        raw=url.replace('https://github.com/','https://raw.githubusercontent.com/',1).replace('/blob/','/',1) if url.startswith('https://github.com/') else url.replace('/blob/','/raw/',1)
        if file.exists():
            payload=file.read_bytes()
        else:
            with urlopen(raw,timeout=10) as response:
                payload=response.read(700000)
            if payload.lstrip().startswith((b'<!DOCTYPE html',b'<html')):
                raise ValueError('HTML response')
            payload.decode('utf8')
            file.write_bytes(payload)
        return {'url':url,'file':name,'sha256':hashlib.sha256(payload).hexdigest(),'bytes':len(payload)}
    except (OSError,UnicodeError,ValueError) as err:
        return {'url':url,'error':str(err)}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('project',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    cs,new,seen=selects(a.project)
    target=[r for c in ('design','development') for r in cs[c] if r['task'] in TASKS]+new
    a.output.mkdir(parents=True,exist_ok=True)
    pinmap={r['component_id']:urls(r) for r in target}
    all_urls=sorted({u for group in pinmap.values() for u in group})
    with concurrent.futures.ThreadPoolExecutor(max_workers=22) as pool:
        entries=list(pool.map(lambda url:fetch(url,a.output),all_urls))
    dump(a.output/'manifest.json',{'source_files':entries,'component_source_candidates':pinmap})
    dump(a.output.parent/'sample_manifest.json',{'seed':SEED,'sampling_frame':'existing mapping_pool, excluding prior pilot families and exact records previously shown to mapped Leaf Validator',
       'holdout':new,'prior_mapped_leaf_exclusions':sorted(seen),'known_family_count':len({group_id(r) for r in new})})
    print('holdout',len(new),'sources',sum('file' in r for r in entries),'of',len(entries),flush=True)
