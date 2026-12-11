"""Freeze and verify a purposively selected external holdout."""
import json,re,sys
from pathlib import Path
from freeze import dump, read, sha

def load(path):
    return json.loads(path.read_text())

DATA={
 'atss':('ATSS R50 FPN COCO','mmdet','camera_2d_inputs',
    'Published MMDetection inference_detector(model, imgs) with the ATSS R50-FPN release checkpoint.',
    'Same function supports caller file paths and in-memory image arrays as independently sufficient alternatives. The selected checkpoint works through the same configured test pipeline; the API swaps the first loader for arrays.',
    'Image-plane object boxes and scores for COCO classes, including road users; prediction results use the MMDetection data sample.',
    [('atss.yml',19,40),('mmdet-infer.py',119,189)]),
 'gfl':('Generalized Focal Loss R50 FPN COCO','mmdet','camera_2d_inputs',
    'Published MMDetection tools/test.py with the release GFL R50-FPN 1x config and checkpoint.',
    'This benchmark CLI consumes the configured test dataset adapter and checkpoint. It uses the prepared COCO split and annotation layout. The generic Python API is outside this stated CLI boundary.',
    'Image-plane 2D COCO detections returned through MMDetection benchmark evaluation.',
    [('gfl.yml',19,40),('gfl-conf.py',1,12),('mmdet-test.py',103,149)]),
 'cubercnn':('Cube R-CNN DLA34 FPN Omni3D','cube','camera_3d_inputs',
    'Published Cube R-CNN demo/demo.py --input-folder with the Omni3D DLA34-FPN weight.',
    'The caller supplies an ordinary folder of images. The script enumerates files, reads each image, and accepts focal length or principal point as control metadata. No caller array or live-source option.',
    'Monocular 3D cuboids, dimensions and camera-relative center, produced alongside 2D boxes and rendered by the demo.',
    [('cube-readme.md',75,91),('cube-demo.py',25,60),('cube-demo.py',80,102),('cube-demo.py',158,171),('cube-util.py',11,22)]),
 'wilddet3d':('WildDet3D paper checkpoint, monocular Python API','wild','camera_3d_inputs',
    'Published Python build_model/checkpoint and preprocess(image, intrinsics) with the official monocular weights.',
    'At the specified local monocular Python boundary the caller supplies an in-memory image array. The example reads a file outside this boundary and passes the array. Intrinsics and prompts are control metadata. Optional supplied-depth mode is outside this record.',
    'Open-vocabulary monocular 3D detections and bounding boxes. This is the public local Python entry, independent of the hosted iPhone service.',
    [('wild-readme.md',176,190),('wild-readme.md',235,271),('wild-readme.md',275,307)]),
}
ALIASES={'atss':r'(?<![a-z])atss(?![a-z])','gfl':r'(?<![a-z])gfl(?![a-z])|generalized focal loss',
    'cubercnn':r'cube[ _-]?r[ _-]?cnn','wilddet3d':r'wild[ _-]?det[ _-]?3d'}

def prepare(project,work):
    source=work/'sources'
    run=work/'run'
    tax=project/'taxonomy'
    v5=load(tax/'perception-mcpacific-v6/run/sample_manifest.json')
    prior=set(v5['prior_families'])|{x['family'] for x in v5['records']}|{'casa'}
    corpus=project/'data/collected/perception-v1'
    component_path=corpus/'components.jsonl'
    checksum=sha(component_path)
    assert checksum==load(corpus/'freeze_manifest.json')['files']['components.jsonl']
    indexed={r['component_id']:r for r in read(component_path)}
    prior_ids=set()
    pilot=project/'pilot/perception-v1'
    for cohort in ('design','development','holdout'):
        prior_ids.update(x['component_id'] for x in read(pilot/(cohort+'.jsonl')))
    prior_ids.update(x['component_id'] for x in load(tax/'perception-mcpacific-v3/sample_manifest.json')['holdout'])
    for f in (tax/'perception-mcpacific-v2/run/calls').glob('*/mapped-leaf-*.json'):
        prior_ids.update(r['id'] for r in load(f)['input']['components'])
    repos={}
    pins={}
    probes={}
    for p in sorted(source.glob('repos*.json')):
        repos.update({k:v for k,v in load(p).items() if 'rev' in v})
    for p in sorted(source.glob('file_sources*.json')):
        pins.update({k:v['source'] for k,v in load(p).items() if 'source' in v})
    for p in sorted(source.glob('weight*.json')):
        probes.update(load(p))
    for k,v in repos.items():
        pins[k+'-readme.md']=f"https://github.com/{v['repo']}/blob/{v['rev']}/{v['readme']}"
    records=[]
    for family,(name,key,node,endpoint,inputs,outputs,references) in DATA.items():
        probe=probes[family]
        assert probe['verified'] and family not in prior
        hits=[]
        for rid in prior_ids & indexed.keys():
            r=indexed[rid]
            words=' '.join(str(r.get(k,'')) for k in ('name','normalized_family_id','repository','weight_url'))
            if re.search(ALIASES[family],words,re.I) or probe['url'] in json.dumps(r):
                hits.append(rid)
        assert not hits,(family,hits)
        cites=[]
        for fname,start,end in references:
            file=source/fname
            assert 1<=start<=end<=len(file.read_text().splitlines()),(fname,start,end)
            cites.append({'source':fname,'url':pins[fname]+f'#L{start}-L{end}','lines':[start,end],'sha256':sha(file)})
        records.append({'id':'v7-'+family,'name':name,'family':family,'node':node,
            'task':'2d_object_detection' if node=='camera_2d_inputs' else '3d_object_detection',
            'sensors':['lidar' if node=='lidar_3d_output' else 'camera'],
            'input':inputs,'output':outputs,'inference':endpoint,'sources':[e['url'] for e in cites],
            'evidence':cites,'weight':probe,'repository':repos[key]['repo'],'source_revision':repos[key]['rev']})
    dump(run/'sample_manifest.json',{'scope':'External purposive holdout for interface evaluation.',
        'prior_families':sorted(prior),'checked_prior_component_ids':len(prior_ids),'alias_checks':ALIASES,
        'records':records,'sha256_frozen_components':checksum,
        'rejected_candidates':{'MonoFlex':'Published MMDetection3D checkpoint returned HTTP 404.',
            'WildDet3D hosted iPhone service':'No model byte equivalence asserted; the holdout is the documented local API instead.',
            'Target evidence limitation':'No qualifying new samples establish middleware byte ingestion or component-managed archive retrieval at their published boundary. Both are validated as constructed probes.'}})

    return records

if __name__=='__main__':
    prepare(Path(sys.argv[1]),Path(sys.argv[2]))
