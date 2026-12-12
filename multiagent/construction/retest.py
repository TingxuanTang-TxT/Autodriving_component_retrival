"""Revalidate affected taxonomy nodes on a fresh set of disjoint model lineages."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from freeze import dump, jsonl, read, sha
from run_taxonomy_agents import Agent, classify, leaf_shape, mece_shape
from sample import group_id
from sources import selects

def spec(axis,question,choices):
    return {'dimension_name':axis,'dimension_definition':question+' Leave insufficient or conflicting evidence unresolved. An other category requires a positively documented value outside the named categories.',
            'rationale':'Each category describes one interface property and uses mutually exclusive affirmative evidence.',
            'terminal':False,'categories':[{'key':k,'name':k.replace('_',' '),'definition':definition,
            'inclusion_criteria':definition,'exclusion_criteria':exclusion} for k,definition,exclusion in choices]}
LANE=spec('lane_output_geometry','Classify the geometry of the primary lane output. The result can be reported or derived by official decoding; visualization alone is not a distinct output.',[
 ('image_lane_coordinates','Primary result is 2D lane curves or lane coordinates in the image plane.','Exclude dense masks, 3D coordinates, and explicit co-primary geometries.'),
 ('image_lane_mask','Primary result is a dense lane mask in the image plane.','Exclude coordinate lists, 3D coordinates, and explicit co-primary geometries.'),
 ('metric_3d_lane','Primary result is a 3D lane point, curve or keypoint representation.','Exclude image-plane geometry and explicit co-primary geometries.'),
 ('other_documented_lane_geometry','Primary geometry is documented and is a different type, including lane-related boxes.','Exclude named geometries and explicit co-primary geometries.'),
 ('multiple_primary_geometries','Two or more different documented lane geometries are independent co-primary results with no designated primary.','Exclude intermediate or visualization-only representations.')])
SENSORS=spec('required_sensor_set','Classify the exact sensor set required by the cited inference variant; experimental ground truth and training supervision do not count.',[
 (k,definition,'Exclude any different exact set; adaptive variants without a fixed required set go to other_documented_set.')
 for k,definition in [('camera_only','Exactly camera.'),('lidar_only','Exactly LiDAR.'),('radar_only','Exactly radar.'),('camera_and_lidar','Exactly camera and LiDAR.'),('camera_and_radar','Exactly camera and radar.'),('lidar_and_radar','Exactly LiDAR and radar.'),('camera_lidar_and_radar','Exactly camera, LiDAR and radar.')]
]+[('other_documented_set','A positively documented different fixed set, or a documented adaptive sensor contract with no fixed set.','Exclude the seven specified sets and missing evidence.')])
INPUT=spec('evaluation_input_protocol','Classify the input protocol of the cited entrypoint for the specific artifact. Prefer the documented entrypoint contract over internal tensor representation.',[
 ('prepared_dataset','The entrypoint consumes a prepared dataset, split or dataset adapter through configuration.','Exclude direct media, point files, tensor and middleware interfaces.'),
 ('direct_image_media','The entrypoint consumes images, image files or video directly without required separate calibration.','Exclude tensor-only, required calibration, prepared datasets and middleware.'),
 ('calibrated_image_media','The entrypoint consumes images directly with a required separate calibration or camera-info input.','Exclude prepared datasets and image media without required calibration.'),
 ('direct_point_file','The entrypoint consumes point cloud files directly.','Exclude datasets, tensors and middleware.'),
 ('direct_tensor','The interface directly consumes caller-provided tensors.','Exclude API wrappers that consume image files, datasets and middleware.'),
 ('middleware_message','The entrypoint consumes messages delivered through middleware.','Exclude files, direct tensors and configured datasets.'),
 ('other_documented_protocol','A known different protocol or a genuinely documented multimode endpoint without one designated protocol.','Exclude six named protocols and cases with missing evidence.')])
LIDAR=spec('configured_box_coordinate_representation','Classify the documented 3D box frame or configured box-coordinate type for a LiDAR detector. Record the serialized output contract separately.',[
 ('lidar_frame','The reported boxes are in the LiDAR frame or the exact evaluation config declares LiDAR box type.','Exclude camera, ego/world, incoming message frame not explicitly equal to the LiDAR frame, and unknown.'),
 ('camera_frame','The reported boxes are in the camera frame or the config declares camera box type.','Exclude LiDAR and other frame/box types.'),
 ('incoming_message_frame','Output coordinates follow the incoming message frame.','Exclude explicit fixed-frame output and unknown.'),
 ('other_documented_frame','A documented different coordinate frame, or documented selectable output frames with no fixed frame.','Exclude the three named cases and unknown.')])
ROOTS={
 'lanes':('root/lane_detection',LANE),
 'detection_sensors':('root/object_detection',SENSORS),
 'camera_2d_inputs':('root/object_detection/camera_only/localization_2d',INPUT),
 'camera_3d_inputs':('root/object_detection/camera_only/localization_3d',INPUT),
 'lidar_3d_output':('root/object_detection/lidar_only',LIDAR),
}

def record(row,overlay,phase):
    k=row['component_id']; item=overlay[k]; v=item[phase]
    def fp(name):
        ev=item['added_evidence'].get(name) if phase=='after' else None
        return [ev['source']+'#L'+str(ev['lines'][0])] if ev else []
    d={'id':k,'name':row['name'][:120],'task':row['task'],'sensors':v.get('sensors'),
       'input':v.get('detection_input'),'output':v.get('detection_output'),
       'lane_geometry':v.get('lane_geometry'),'inference':row['entrypoint']['value'][:170],
       'dataset':(row.get('dataset') or {}).get('value'),
       'profiles':[{k:p[k] for k in ('backend','platform','hardware','precision') if p.get(k)} for p in row.get('deployment_profiles',[])],
       'sources':{k:fp(k) for k in item['added_evidence'] if fp(k)}}
    return d

def applies(node,row,overlay):
    task=row['task']
    modalities=overlay[row['component_id']]['after'].get('sensors')
    if node=='lanes':return task=='lane_detection'
    if node=='detection_sensors':return task in ('2d_object_detection','3d_object_detection')
    if node=='camera_2d_inputs':return task=='2d_object_detection' and modalities==['camera']
    if node=='camera_3d_inputs':return task=='3d_object_detection' and modalities==['camera']
    return task=='3d_object_detection' and modalities==['lidar']

def summarize(labels):
    n=len(labels)
    found=sum(x['category'] is not None for x in labels.values())
    return {'tested':n,'assigned':found,'unresolved':n-found,
            'category_counts':dict(Counter(x['category'] or 'unresolved' for x in labels.values()))}

def model_validator(agent,key,phase,design,records,labels):
    shaped=defaultdict(list)
    for row in records:
        lab=labels[row['id']]
        k=lab['category'] or 'unresolved'
        if len(shaped[k])<3: shaped[k].append(row|{'classifier':lab})
    data={'path':key,'design':design,'holdout_sample_size':len(records),'paired_counts':summarize(labels),
          'classification_examples':dict(shaped),'claim_scope':'Category definitions. Multiple implementation differences can remain within a valid MECE split.',
          'maximum_categories':12}
    return agent.call('mece_validator',key,phase,data,mece_shape)

def leaf(agent,key,phase,design,records,challenge):
    p={'path':key,'partition':design['dimension_name'] if design else 'undivided v2 node',
       'components':records,'counterexample_to_check':challenge,
       'contract':'Require same inference inputs and executable interface, exact output geometry and ordered class mapping when relevant, compatible frame, deployment backend, documented latency. Separate missing fields from known incompatibilities. If only a functional grouping is supported report the narrower conclusion.'}
    return agent.call('leaf_validator',key,phase,p,leaf_shape)

def one(agent,key,old,new,rows,overlay):
    tests={}; records={}
    for phase in ('before','after'):
        d=old if phase=='before' else new
        data=[record(r,overlay,phase) for r in rows]
        records[phase]=data
        if d:
            labels=classify(agent,key,phase+'-new-holdout',d,data,batch=16)
            tests[phase]={'metrics':summarize(labels),'assignments':labels,
                          'mece':model_validator(agent,key,phase+'-new-holdout',d,data,labels)}
        else:
            tests[phase]={'metrics':None,'mece':None,'note':'V2 had no supported child split at this node.'}
    same_pair=records['after'][:8]
    ids={r['id'] for r in same_pair}
    leaves={'paired_parent_before':leaf(agent,key,'before-parent-leaf',old,[r for r in records['before'] if r['id'] in ids],
                               'Check whether pooling the selected records as one replacement group is defensible.'),
            'paired_parent_after':leaf(agent,key,'after-parent-leaf',new,same_pair,
                               'Use the identical IDs. Identify which differences become visible with the updated source evidence.')}
    groups=defaultdict(list)
    for r in records['after']:
        k=tests['after']['assignments'][r['id']]['category']
        if k: groups[k].append(r)
    for k,rr in sorted(groups.items()):
        if len(rr)>=2:
            sample=rr[:8]
            leaves[k]=leaf(agent,key,'after-child-'+k,new,sample,
                           'Assess this cohort within the proposed child; a shared category is only one of the requirements.')
    return {'holdout_ids':[r['component_id'] for r in rows],'lineages':sorted({group_id(r) for r in rows}),
            'before_design':old,'after_design':new,'retest':tests,'leaf':leaves}

def main():
    p=argparse.ArgumentParser();p.add_argument('project',type=Path);p.add_argument('work',type=Path)
    a=p.parse_args()
    oldpath=a.project/'taxonomy/perception-mcpacific-v2/run/taxonomy.json'
    oldnodes=json.loads(oldpath.read_text())['nodes']
    cohorts,selected,seen=selects(a.project)
    oldfam={group_id(r) for c in ('design','development','holdout') for r in cohorts[c]}
    assert not ({group_id(r) for r in selected}&oldfam)
    overlay={x['id']:x for x in read(a.work/'run/evidence_overlay.jsonl')}
    run=a.work/'run'
    designs=run/'locked_designs.json'
    draft={'v2_taxonomy_sha256':sha(oldpath),'holdout_selection_manifest_sha256':sha(a.work/'sample_manifest.json'),
           'design_basis':'V2 diagnostic and development reports, and version-pinned field definitions. New holdout labels were not generated before locking.',
           'changes':{key:{'v2_node':node,'before':oldnodes[node].get('design'),'after':new} for key,(node,new) in ROOTS.items()}}
    if designs.exists() and json.loads(designs.read_text())!=draft: raise RuntimeError('Locked designs disagree')
    if not designs.exists(): dump(designs,draft)
    agent=Agent(run,'gpt-6.1-sol',8)
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs={key:pool.submit(one,agent,key,data['before'],data['after'],
                 [r for r in selected if applies(key,r,overlay)],overlay) for key,data in draft['changes'].items()}
        results={}
        for key,f in jobs.items():
            results[key]=f.result()
            dump(run/(key+'.json'),results[key])
            print(key,len(results[key]['holdout_ids']),flush=True)
    dump(run/'retest_results.json',results)
if __name__=='__main__': main()
