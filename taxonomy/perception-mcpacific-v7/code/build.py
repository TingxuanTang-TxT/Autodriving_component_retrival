"""Build a perception taxonomy and map the frozen corpus with evidence and embeddings."""
import argparse
from collections import Counter, defaultdict
import json
import hashlib
from pathlib import Path
import re

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from dimensions import capability, detail, keys, sensor, value, BRANCH
from freeze import read, dump, jsonl, sha
from sample import group_id

COHORTS=('design','development','holdout','mapping_pool','same_family_reserve','unknown_family_pool')
BASE_AXES=('perception_output','required_sensor_combination')
AXIS={
 'perception_output':{
    'image_object_detection':'Find objects with bounding boxes in the image plane.',
    'spatial_object_detection':'Find objects with 3D bounding boxes in a metric frame.',
    'tracking':'Estimate temporally associated tracks with object identifiers.',
    'semantic_segmentation':'Assign one semantic class to each pixel, point or grid cell.',
    'instance_segmentation':'Output separate object instance masks.',
    'panoptic_segmentation':'Assign semantic class and instance identities to a scene.',
    'moving_object_segmentation':'Label sensor measurements as moving or static.',
    'segmentation_unspecified':'Output segmentation masks with unspecified semantic or instance structure.',
    'lane_perception':'Estimate lanes, boundaries, lane markings or lane geometry.',
    'vector_map_perception':'Predict vectorized elements of a local road map.',
    'joint_perception':'Output multiple perception results in a bundled prediction.'},
 'required_sensor_combination':{
    'camera':'Camera images only. A single sensing modality.',
    'lidar':'LiDAR point clouds only. A single sensing modality.',
    'radar':'Radar returns only. A single sensing modality.',
    'camera+lidar':'Jointly required camera images and LiDAR points.',
    'camera+radar':'Jointly required camera images and radar returns.',
    'lidar+radar':'Jointly required LiDAR points and radar returns.',
    'camera+lidar+radar':'Jointly required camera, LiDAR and radar observations.'},
 'target_entities':{
    'road_surface_defects':'Potholes, pavement cracks, rutting and other road-surface defects.',
    'traffic_control_assets':'Traffic signs, speed limits, traffic lights and road signals.',
    'road_users_or_vehicles':'Cars, trucks, buses, pedestrians, cyclists and other road users.',
    'multiple_target_families':'A documented label set spans multiple target groups.',
    'other_documented_road_targets':'A documented road target set outside the named groups.'},
 'input_interface':{
    'middleware_message':'An incoming middleware message, such as a ROS2 sensor topic.',
    'prepared_dataset':'A prepared benchmark dataset and its metadata loaded by an evaluation entrypoint.',
    'direct_point_file':'A standalone point-cloud file such as BIN or NPY.',
    'direct_image':'A directly supplied image, video or image tensor.',
    'sensor_tensor':'A directly supplied sensor tensor representing points or radar observations.',
    'calibrated_image':'An image with camera calibration supplied as a separate input.'},
 'track_coordinate_space':{'image_plane':'2D image-space tracks with object identities.',
                            'metric_3d':'Metric three-dimensional tracks with object identities.'},
 'segmentation_space':{'image_pixels':'Masks or labels aligned to image pixels.',
                        'points':'One output label per point or LiDAR return.',
                        'metric_bev_grid':'Mask or label grid in bird’s-eye-view coordinates.'},
 'lane_representation':{'metric_lane_geometry':'3D lanes in metric coordinates.',
                         'image_lane_geometry':'2D lane curves or coordinates in image space.',
                         'image_lane_mask':'Dense lane pixels in image space.',
                         'lane_related_boxes':'Image-space bounding boxes for lane-related entities.'},
 'box_geometry':{'axis_aligned':'Axis-aligned 2D bounding boxes.',
                 'oriented':'2D oriented bounding boxes with orientation.'},
 'box_coordinate_frame':{'camera':'3D boxes expressed in a camera frame.',
                         'lidar':'3D boxes expressed in the LiDAR frame.',
                         'input_message_frame':'3D boxes expressed in the incoming sensor message frame.'},
 'runtime_backend':{'ultralytics':'The documented Ultralytics Python inference API or CLI.',
                    'transformers':'The documented Hugging Face Transformers inference API.',
                    'rfdetr':'The documented RF-DETR Python inference API.',
                    'pytorch_cuda':'PyTorch inference with a documented CUDA deployment profile.',
                    'tensorrt':'A documented NVIDIA TensorRT backend.',
                    'multiple_documented':'The component lists more than one backend.'},
}
EXTRA={'image_object_detection':'box_geometry','spatial_object_detection':'box_coordinate_frame'}
QUESTIONS={
 'perception_output':'What primary result does the component produce?',
 'required_sensor_combination':'Which modalities does the inference entrypoint require jointly?',
 'target_entities':'Which road entities are covered by the documented label vocabulary?',
 'input_interface':'How does the documented entrypoint receive observations?',
 'track_coordinate_space':'In what coordinate space are object tracks reported?',
 'segmentation_space':'What spatial domain is indexed by the segmentation result?',
 'lane_representation':'What output representation describes lanes?',
 'box_geometry':'Does the 2D box encode orientation?',
 'box_coordinate_frame':'In what coordinate frame are 3D boxes reported?',
 'runtime_backend':'Which software backend is documented for inference?',
}
MODEL='sentence-transformers/all-MiniLM-L6-v2'
REV='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
EMBEDDING_FILES={'model_qint8_arm64.onnx':'4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474',
                 'tokenizer.json':'be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037'}

class Encoder:
    def __init__(self,path):
        for name,checksum in EMBEDDING_FILES.items():
            if sha(path/name)!=checksum: raise ValueError(f'Embedding asset digest mismatch: {name}')
        self.tokenizer=Tokenizer.from_file(str(path/'tokenizer.json'))
        self.tokenizer.enable_padding()
        self.tokenizer.enable_truncation(max_length=192)
        settings=ort.SessionOptions()
        settings.intra_op_num_threads=4
        self.session=ort.InferenceSession(str(path/'model_qint8_arm64.onnx'),settings,providers=['CPUExecutionProvider'])
        self.input_names={item.name for item in self.session.get_inputs()}

    def encode(self,texts):
        batches=[]
        for start in range(0,len(texts),48):
            batch=self.tokenizer.encode_batch(texts[start:start+48])
            ids=np.array([x.ids for x in batch],dtype=np.int64)
            attention=np.array([x.attention_mask for x in batch],dtype=np.int64)
            inputs={'input_ids':ids,'attention_mask':attention,'token_type_ids':np.zeros_like(ids)}
            values=self.session.run(None,{k:v for k,v in inputs.items() if k in self.input_names})[0]
            mask=attention[...,None]
            pooled=(values*mask).sum(axis=1)/mask.sum(axis=1)
            batches.append((pooled/np.maximum(np.linalg.norm(pooled,axis=1,keepdims=True),1e-12)).astype(np.float32))
        return np.concatenate(batches)

def doc_override(row,axis,evidence,revision):
    for item in evidence:
        if item['axis']!=axis or item['introduced_in']>revision:
            continue
        selector=item['selector']
        if item.get('entrypoint_value',row['entrypoint']['value'])!=row['entrypoint']['value']:
            continue
        if all(row.get(k)==v for k,v in selector.items()):
            return item['category'],item['sources'],item['basis'],item['id']
    return None

def resolve(row,axis,revision,evidence):
    if override:=doc_override(row,axis,evidence,revision):
        return override
    if axis=='perception_output':
        category,sources,basis=capability(row,min(revision,1))
        return category,sources,basis,None
    if axis=='required_sensor_combination':
        category,sources=sensor(row)
        return category,sources,'recorded sensor metadata',None
    if axis=='box_geometry':
        output,sources=value(row,'outputs','output_contract')
        text=keys(output)
        if 'oriented' in text: return 'oriented',sources,'documented box geometry',None
        if '2d bounding boxes' in text or text=='image_space_boxes_with_scores_and_labels':
            return 'axis_aligned',sources,'documented box geometry',None
        return None,[],'box geometry absent',None
    if axis=='box_coordinate_frame':
        output,sources=value(row,'outputs','output_contract')
        frame=output.get('coordinate_frame') if isinstance(output,dict) else None
        return (frame if frame in AXIS[axis] else None),sources,'documented output coordinate frame',None
    if axis=='runtime_backend':
        profiles=row.get('deployment_profiles',[])
        supported={p.get('backend') for p in profiles}&AXIS[axis].keys()
        if supported:
            return (next(iter(supported)) if len(supported)==1 else 'multiple_documented',
                    sorted({u for p in profiles for u in p.get('sources',[])}),'documented deployment profile',None)
        entry=row['entrypoint']['value'].lower()
        for token,backend in (('ultralytics','ultralytics'),('transformers.pipeline','transformers'),('rfdetr.','rfdetr')):
            if token in entry:
                return backend,row['entrypoint']['sources'],'documented inference API',None
        return None,[],'runtime backend absent',None
    if axis=='input_interface':
        inputs,sources=value(row,'inputs','input_contract')
        interface=inputs.get('interface') if isinstance(inputs,dict) else None
        if revision and interface=='image_and_camera_info':
            return 'calibrated_image',sources,'documented calibration input',None
    category,sources=detail(row,axis,min(revision,1))
    return category,sources,'documented input or output contract',None

def node_id(path):
    return '/'.join(path) if path else 'root'

def component_description(row):
    input_contract,_=value(row,'inputs','input_contract')
    output_contract,_=value(row,'outputs','output_contract')
    raw_task=row['task'].replace('_',' ')
    sensor_name,_=sensor(row)
    labels=''
    if isinstance(output_contract,dict):
        labels=', '.join((output_contract.get('labels') or output_contract.get('class_names') or [])[:24])
    entry=row['entrypoint']['value']
    return (f"Task: {raw_task}. Name: {row['name'][:180]}. Sensors: {sensor_name or 'unspecified'}. "
            f"Input: {keys(input_contract)[:270]}. Output: {keys(output_contract)[:270]}. Labels: {labels}. "
            f"Inference entrypoint: {entry[:180]}.")

def rank_categories(rows,encoder):
    texts=[QUESTIONS[axis]+' '+description for axis,cats in AXIS.items() for description in cats.values()]
    categories=encoder.encode(texts)
    vectors=encoder.encode([component_description(row) for row in rows])
    scores=vectors@categories.T
    offsets={}
    start=0
    for axis,cats in AXIS.items():
        offsets[axis]=(start,start+len(cats))
        start+=len(cats)
    def rank(ix,axis):
        start,end=offsets[axis]
        local=scores[ix,start:end]
        names=list(AXIS[axis])
        chosen=sorted(range(len(names)),key=lambda i:(-local[i],names[i]))[:3]
        return [{'category':names[i],'cosine':round(float(local[i]),5)} for i in chosen]
    return rank

def classify(row,ix,revision,evidence,rank):
    path=[]
    steps=[]
    axes=list(BASE_AXES)
    for axis in axes:
        candidates=rank(ix,axis)
        category,sources,basis,review=resolve(row,axis,revision,evidence)
        sources=list(dict.fromkeys(sources))
        if category is not None and category not in AXIS[axis]:
            raise ValueError(f'{row["component_id"]}: unknown {axis} value {category}')
        if not sources: category=None
        steps.append({'dimension':axis,'value':category,'sources':sources,'basis':basis,
                      'embedding_candidates':candidates,'adjudication_id':review,
                      'selection':('embedding_ranked_and_source_checked' if any(c['category']==category for c in candidates)
                                   else 'source_overrides_shortlist' if category else 'unresolved')})
        if category is None:
            return {'path':path,'steps':steps,'stop_reason':f'missing_{axis}_evidence',
                    'core_path_complete':len(path)>=3}
        path.append(category)
        if axis=='perception_output':
            axes.extend([BRANCH[category],*([EXTRA[category]] if category in EXTRA else []),'runtime_backend'])
    return {'path':path,'steps':steps,'stop_reason':None,'core_path_complete':True}

def stats(records):
    return {
        'records':len(records),'core_path_complete':sum(r['core_path_complete'] for r in records),
        'all_active_dimensions_resolved':sum(r['stop_reason'] is None for r in records),
        'depth_counts':dict(sorted(Counter(len(r['path']) for r in records).items())),
        'stop_reasons':dict(sorted(Counter(r['stop_reason'] for r in records if r['stop_reason']).items())),
        'embedding_top1_agreement_with_documented_resolution':embedding_agreement(records),
    }

def embedding_agreement(records):
    hits=Counter()
    total=Counter()
    for row in records:
        for step in row['steps']:
            if step['value'] is not None:
                axis=step['dimension']
                total[axis]+=1
                hits[axis]+=step['embedding_candidates'][0]['category']==step['value']
    return {k:{'agreement':hits[k],'documented':n} for k,n in sorted(total.items())}

def tree(records):
    paths=defaultdict(list)
    direct=Counter()
    dimensions={}
    for row in records:
        path=tuple(row['path'])
        direct[path]+=1
        for depth in range(len(path)+1):
            paths[path[:depth]].append(row)
            if depth<len(row['steps']):
                axis=row['steps'][depth]['dimension']
                if dimensions.setdefault(path[:depth],axis)!=axis: raise ValueError('Conflicting dimension at node')
    nodes=[]
    children=defaultdict(list)
    for path in paths:
        if path: children[path[:-1]].append(path)
    for path,items in sorted(paths.items()):
        dim=dimensions.get(path)
        parent_dim=dimensions.get(path[:-1]) if path else None
        nodes.append({'id':node_id(path),'parent':node_id(path[:-1]) if path else None,'path':path,
                      'label':path[-1] if path else 'autonomous_driving_perception',
                      'category_definition':AXIS[parent_dim][path[-1]] if path else 'Public-weight perception components.',
                      'split_dimension':dim,'split_question':QUESTIONS.get(dim),
                      'category_catalog':AXIS.get(dim,{}),
                      'children':[node_id(p) for p in sorted(children[path])],
                      'subtree_components':len(items),'assigned_here':direct[path],
                      'cohort_support':dict(sorted(Counter(r['cohort'] for r in items).items())),
                      'status':'split' if children[path] else ('evidence_pending' if dim else 'candidate_group')})
    return nodes

def normalized_requirements(row):
    inputs,_=value(row,'inputs','input_contract')
    outputs,_=value(row,'outputs','output_contract')
    latency,_=value(row,'target_latency')
    return {'input_contract':inputs,'output_contract':outputs,'target_latency':latency,
            'deployment_profiles':row.get('deployment_profiles',[])}

def compatibility_groups(records):
    # Same coarse leaf is insufficient if the labels or interface differ.
    groups=defaultdict(list)
    for row in records:
        if row['stop_reason']:
            continue
        evidence=row['compatibility_evidence']
        inputs=evidence['input_contract']
        outputs=evidence['output_contract']
        if not isinstance(outputs,dict) or inputs is None:
            continue
        labels=outputs.get('class_names') or outputs.get('labels')
        if not labels:
            continue
        if row['path'][0]=='spatial_object_detection':
            fields=('interface','calibration','camera_views','lidar_sweeps')
            if not isinstance(inputs,dict) or any(inputs.get(k) is None for k in fields):
                continue
            signature={k:inputs.get(k) for k in (*fields,'point_features')}
        else:
            signature=inputs if isinstance(inputs,dict) else re.sub(r'[^a-z0-9]+',' ',inputs.lower()).strip()
        output_keys=('interface','geometry','coordinate_frame','velocity','keys')
        # Keep class order because several runtimes return numeric class IDs.
        output={k:outputs[k] for k in output_keys if k in outputs}
        output['ordered_class_names']=[v.strip().casefold() for v in labels]
        key=json.dumps({'node_id':row['node_id'],'input':signature,'output':output},sort_keys=True)
        groups[key].append(row['component_id'])
    result=[]
    for key,ids in sorted(groups.items()):
        if len(ids)<2:
            continue
        result.append({'group_id':hashlib.sha256(key.encode()).hexdigest()[:16],**json.loads(key),
                       'components':sorted(ids),'status':'documented_interface_candidates'})
    return result

def release(args):
    target=args.output
    if target.exists(): raise FileExistsError(target)
    out=target.parent/(target.name+'.build')
    out.mkdir(exist_ok=False)
    freeze=args.corpus/'freeze_manifest.json'
    manifest=json.loads(freeze.read_text())
    for filename,digest in manifest['files'].items():
        if sha(args.corpus/filename)!=digest: raise ValueError(f'Frozen file changed: {filename}')
    frozen=read(args.corpus/'components.jsonl')
    pilot_path=args.pilot/'pilot_manifest.json'
    pilot=json.loads(pilot_path.read_text())
    if pilot['freeze_manifest_sha256']!=sha(freeze): raise ValueError('Pilot freeze hash mismatch')
    cohort_by_id={}
    for cohort in COHORTS:
        source=args.pilot/(cohort+'.jsonl')
        if sha(source)!=pilot['cohorts'][cohort]['sha256']: raise ValueError(f'Pilot cohort changed: {cohort}')
        for row in read(source):
            cid=row['component_id']
            if cid in cohort_by_id: raise ValueError(f'Duplicate cohort membership: {cid}')
            cohort_by_id[cid]=cohort
    if set(cohort_by_id)!={row['component_id'] for row in frozen}: raise ValueError('Pilot does not partition corpus')
    evidence=read(args.review)
    for item in evidence:
        if not any(all(row.get(k)==v for k,v in item['selector'].items()) for row in frozen):
            raise ValueError(f"Adjudication matches no records: {item['id']}")
    rank=rank_categories(frozen,Encoder(args.model))
    by_cohort=defaultdict(list)
    assigned=[]
    development_r0=[]
    design_r0=[]
    holdout_r1=[]
    for ix,row in enumerate(frozen):
        cid=row['component_id']
        cohort=cohort_by_id[cid]
        base={'component_id':cid,'cohort':cohort,'family':group_id(row),'task':row['task']}
        if cohort=='development':
            development_r0.append(base|classify(row,ix,0,evidence,rank))
        if cohort=='design':
            design_r0.append(base|classify(row,ix,0,evidence,rank))
        if cohort=='holdout':
            holdout_r1.append(base|classify(row,ix,1,evidence,rank))
        phase=1 if cohort in ('design','development') else 2
        result=base|classify(row,ix,phase,evidence,rank)
        result['node_id']=node_id(result['path'])
        result['compatibility_evidence']=normalized_requirements(row)
        assigned.append(result)
        by_cohort[cohort].append(result)
    nodes=tree(assigned)
    groups=compatibility_groups(assigned)
    jsonl(out/'compatibility_groups.jsonl',groups)
    jsonl(out/'assignments.jsonl',assigned)
    dump(out/'taxonomy.json',{'version':'perception-v1','root':'root','nodes':nodes,
        'substitution_status':'Candidate groups. Verify class, input, coordinate, hardware and latency requirements for each replacement.'})
    jsonl(out/'review_queue.jsonl',(
        {k:r[k] for k in ('component_id','cohort','family','node_id','path','stop_reason','core_path_complete')}|
        {'next_dimension':r['steps'][-1]['dimension'],'embedding_candidates':r['steps'][-1]['embedding_candidates']}
        for r in assigned if r['stop_reason']))
    jsonl(out/'design_r0_assignments.jsonl',design_r0)
    jsonl(out/'development_r0_assignments.jsonl',development_r0)
    jsonl(out/'holdout_r1_assignments.jsonl',holdout_r1)
    dump(out/'validation.json',{'design_r0':stats(design_r0),'development_r0':stats(development_r0),
        'development_r1':stats(by_cohort['development']),'holdout_r1':stats(holdout_r1),
        'cohorts':{k:stats(by_cohort[k]) for k in COHORTS},'all':stats(assigned),
        'nodes':len(nodes),'populated_candidate_groups':sum(n['status']=='candidate_group' for n in nodes),
        'measurement':'Assignment coverage and embedding agreement with source-backed rules.',
        'holdout_output_categories':sorted({r['path'][0] for r in holdout_r1 if r['path']}),
        'design_output_categories':sorted({r['path'][0] for r in design_r0 if r['path']}),
        'runtime_substitution_tests':0,
        'documented_interface_groups':len(groups),
        'components_in_documented_interface_groups':sum(len(g['components']) for g in groups)})
    dump(out/'run_manifest.json',{'corpus_sha256':sha(args.corpus/'components.jsonl'),'freeze_manifest_sha256':sha(freeze),
        'pilot_manifest_sha256':sha(pilot_path),'adjudication_sha256':sha(args.review),'embedding_model':MODEL,
        'embedding_revision':REV,'embedding_files':EMBEDDING_FILES,
        'builder_sha256':sha(Path(__file__)),
        'rules_sha256':sha(Path(__file__).with_name('dimensions.py')),
        'evidence_snapshots':{p.name:sha(p) for p in sorted(args.review.parent.iterdir()) if p.is_file()},
        'routing_policy':'Use embeddings to rank the node categories. Select a candidate only when a documented field or source review establishes the category. Stop at the deepest supported node.',
        'files':{p.name:sha(p) for p in sorted(out.iterdir())}})
    out.rename(target)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--corpus',type=Path,required=True)
    p.add_argument('--pilot',type=Path,required=True)
    p.add_argument('--review',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    release(p.parse_args())
if __name__=='__main__':
    main()
