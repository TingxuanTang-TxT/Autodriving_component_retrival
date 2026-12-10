"""Select family-disjoint design, development and holdout pilot cohorts."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path

from freeze import read,dump,jsonl,sha

QUOTAS={'design':36,'development':24,'holdout':24}
MINIMUMS={'design':90,'development':65,'holdout':65}
MAX_PER_FAMILY=8

def modalities(row):
    modes=row.get('sensor_modalities')
    if isinstance(modes,dict): modes=modes.get('value') if modes.get('status')=='documented' else None
    return '+'.join(sorted(modes)) if modes else None

def strata(row):
    fields={('task',row['task'])}
    sensor=modalities(row)
    if sensor: fields.add(('sensor',sensor))
    if row.get('fusion') is True or sensor and '+' in sensor: fields.add(('fusion','multi_sensor'))
    outputs=row.get('outputs') or row.get('output_contract')
    inputs=row.get('inputs') or row.get('input_contract')
    if isinstance(outputs,dict) and outputs.get('status')=='documented': fields.add(('output_evidence','present'))
    if isinstance(inputs,dict) and inputs.get('status')=='documented': fields.add(('input_evidence','present'))
    return fields

def group_id(row):
    family=row.get('normalized_family_id')
    if not family: return None
    # Group generations, implementations and close derivatives as one lineage.
    for stem in ('yolo','bevfusion','pytorchautodrivebaseline','lapt','condlane','openseg',
                 'deeplab','bisenet','stdc','maskrcnn','pvrcnn','rtdetr','clr','fastfcn'):
        if family.startswith(stem) or family=='cascade'+stem:
            return stem
    if family in ('ocr','ocrnet','mscaleocrnet'): return 'ocrnet'
    if family in ('personvehiclebikedetection','personvehiclebikedetectioncrossroadyolov3'): return 'intel_person_vehicle_bike'
    return family

def main():
    p=argparse.ArgumentParser()
    p.add_argument('corpus',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--seed',default='mcpacific-autodriving-perception-v1')
    a=p.parse_args()
    frozen=a.corpus/'freeze_manifest.json'
    provenance=json.loads(frozen.read_text())
    for name,digest in provenance['files'].items():
        if sha(a.corpus/name)!=digest: raise SystemExit(f'Corrupt frozen file {name}')
    rows=read(a.corpus/'components.jsonl')
    if len(rows)!=provenance['components'] or len(rows)<provenance['minimum_components']: raise SystemExit('Frozen count inconsistent')
    groups=defaultdict(list)
    for row in rows: groups[group_id(row)].append(row)
    unknown=groups.pop(None,[])
    sign={family:set().union(*(strata(r) for r in records)) for family,records in groups.items()}
    freq=Counter(v for values in sign.values() for v in values)
    weight=lambda v: {'task':4,'sensor':2,'fusion':3}.get(v[0],1)/freq[v]
    tie=lambda k:hashlib.sha256((a.seed+':'+k).encode()).hexdigest()
    if len(groups)<sum(QUOTAS.values()): raise SystemExit('Insufficient identified families')
    allocated={cohort:[] for cohort in QUOTAS}
    observed={cohort:set() for cohort in QUOTAS}
    remaining=set(groups)
    def pick(cohort,eligible):
        family=min(eligible,key=lambda f:(-sum(weight(v) for v in sorted(sign[f]-observed[cohort])),
                         -min(MAX_PER_FAMILY,len(groups[f])),tie(cohort+':'+f)))
        allocated[cohort].append(family)
        remaining.remove(family)
        observed[cohort]|=sign[family]
    order=list(QUOTAS)
    for key in sorted((v for v in freq if v[0] in ('task','sensor','fusion')),key=lambda v:(freq[v],v)):
        desired=order if freq[key]>=3 else (['design','holdout'] if freq[key]==2 else ['design'])
        for cohort in desired:
            eligible={f for f in remaining if key in sign[f]}
            if key not in observed[cohort] and eligible and len(allocated[cohort])<QUOTAS[cohort]:
                pick(cohort,eligible)
    while any(len(allocated[c])<quota for c,quota in QUOTAS.items()):
        for c,quota in QUOTAS.items():
            if len(allocated[c])<quota: pick(c,remaining)
    samples={c:[] for c in QUOTAS}
    reserve=[]
    for cohort,families in allocated.items():
        observed_rows=set()
        for family in families:
            options=list(groups[family])
            for _ in range(min(MAX_PER_FAMILY,len(options))):
                row=min(options,key=lambda r:(-sum(weight(v) for v in sorted(strata(r)-observed_rows)),tie(r['component_id'])))
                options.remove(row)
                observed_rows|=strata(row)
                samples[cohort].append(row|{'pilot_family_group':family})
            reserve.extend(options)
    for cohort, minimum in MINIMUMS.items():
        if len(samples[cohort])<minimum:
            raise SystemExit(f'Sample size gate failed for {cohort}')
    samples['mapping_pool']=[r for f in sorted(remaining) for r in groups[f]]
    samples['same_family_reserve']=reserve
    samples['unknown_family_pool']=unknown
    all_ids=[r['component_id'] for rr in samples.values() for r in rr]
    if len(all_ids)!=len(rows) or len(set(all_ids))!=len(rows): raise SystemExit('Pilot partitions did not account for corpus')
    disjoint=[set(group_id(r) for r in samples[c]) for c in [*QUOTAS,'mapping_pool']]
    if any(f & g for i,f in enumerate(disjoint) for g in disjoint[i+1:]): raise SystemExit('Family overlap')
    a.output.mkdir(parents=True,exist_ok=False)
    for name,records in samples.items(): jsonl(a.output/(name+'.jsonl'),records)
    dump(a.output/'pilot_manifest.json',{'method':'Seeded family-disjoint stratification by task, available sensor combination, fusion and interface evidence.',
        'seed':a.seed,'corpus_sha256':provenance['files']['components.jsonl'],'freeze_manifest_sha256':sha(frozen),
        'selection_unit':'Architecture lineage. Known generations, implementation variants and close derivatives share one lineage group. Unresolved families are excluded from pilot assignment.',
        'max_sampled_per_family':MAX_PER_FAMILY,'family_overlap_count':0,
        'cohorts':{c:{'components':len(rr),'families':sorted({group_id(r) for r in rr if group_id(r)}),
           'tasks':dict(sorted(Counter(r['task'] for r in rr).items())),
           'sensor_combinations':dict(sorted(Counter(modalities(r) or 'unknown' for r in rr).items())),
           'sha256':sha(a.output/(c+'.jsonl'))} for c,rr in samples.items()}})
    print({c:len(rr) for c,rr in samples.items()})
if __name__=='__main__': main()
