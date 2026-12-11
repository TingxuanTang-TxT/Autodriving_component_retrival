"""Evaluate the pilot splitting dimensions on immutable, family-disjoint cohorts."""
import argparse
from collections import Counter
import json
import re
from pathlib import Path

from freeze import dump,jsonl,read,sha
from sample import modalities

TASK={
    '2d_object_detection':'image_object_detection',
    '3d_object_detection':'spatial_object_detection',
    '2d_tracking':'tracking','3d_tracking':'tracking','object_tracking':'tracking',
    'semantic_segmentation':'semantic_segmentation','instance_segmentation':'instance_segmentation',
    'panoptic_segmentation':'panoptic_segmentation','image_segmentation':'segmentation_unspecified',
    'moving_object_segmentation':'moving_object_segmentation','lane_detection':'lane_perception',
    'vectorized_map_perception':'vector_map_perception','multitask_road_perception':'joint_perception',
}
SENSOR={'camera','lidar','radar','camera+lidar','camera+radar','lidar+radar','camera+lidar+radar'}
BRANCH={'image_object_detection':'target_entities','spatial_object_detection':'input_interface',
        'tracking':'track_coordinate_space','semantic_segmentation':'segmentation_space',
        'instance_segmentation':'segmentation_space','panoptic_segmentation':'segmentation_space',
        'moving_object_segmentation':'segmentation_space','segmentation_unspecified':'segmentation_space',
        'lane_perception':'lane_representation','vector_map_perception':'input_interface',
        'joint_perception':'input_interface'}
ROAD_SURFACE=re.compile(r'(?i)potholes?|(?:pavement|road)[_ -]?(?:damage|defect|crack|hole)|rutting|\basphalt\b|\balligator\b|crack|manhole|^d[0-4][0-9]$')
SIGNALS=re.compile(r'(?i)traffic[ _-]?(?:sign|light|signal|cone)|road[ _-]?sign|speed[ _-]?limit|stop[ _-]?sign|no[ _-]?entry|red[ _-]?light|green[ _-]?light|^warn_|^prio_|^forb_|^mand_')
TRAFFIC=re.compile(r'(?i)\b(?:car|truck|bus|van|vehicle|bicycle|motorcycle|motorbike|pedestrian|person|rider|cyclist|motor|bike|lorry|scooter|train)s?\b')
LANE=r'(?i)\blanes?\b|lane[ _-]?(?:line|marking|boundary|centerline)'
def value(row,*keys):
    for key in keys:
        data=row.get(key)
        if isinstance(data,dict) and data.get('status')=='documented' and data.get('value') is not None:
            return data['value'],data['sources']
    return None,[]
def name_tokens(r):
    return r['name'].lower()
def keys(v):
    if isinstance(v,dict): return ' '.join(str(v.get(k,'')) for k in ('interface','geometry','coordinate_frame','detail')).lower()
    return str(v or '').lower()
def capability(r,revision):
    cat=TASK.get(r['task'])
    if revision==1 and cat=='segmentation_unspecified':
        if r['component_id']=='hf-e446cec1f2985692':
            return 'semantic_segmentation',[r['repository']+'/blob/'+r['source_revision']+'/README.md'],'pinned model card declares per-pixel semantic classes'
        name=name_tokens(r)
        for word,label in (('panoptic','panoptic_segmentation'),('instance','instance_segmentation'),('semantic','semantic_segmentation')):
            if re.search(r'(?<![a-z])'+word+r'(?![a-z])',name):
                return label,r['entrypoint']['sources'],'versioned model-card identifier'
    return cat,r['entrypoint']['sources'],'frozen task evidence'
def sensor(r):
    mode=modalities(r)
    raw=r.get('sensor_modalities')
    refs=raw.get('sources',[]) if isinstance(raw,dict) else (r['weights']['sources'] if mode else [])
    return (mode if mode in SENSOR else None),refs
def detail(r,axis,revision):
    i,ie=value(r,'inputs','input_contract')
    o,oe=value(r,'outputs','output_contract')
    t=keys(o)
    if axis=='target_entities':
        labels=(o.get('labels') or o.get('class_names')) if isinstance(o,dict) else None
        if not labels: return None,oe
        matched=[k for k,pattern in (('road_surface_defects',ROAD_SURFACE),('traffic_control_assets',SIGNALS),
                                 ('road_users_or_vehicles',TRAFFIC)) if any(pattern.search(label) for label in labels)]
        if len(matched)>1: return 'multiple_target_families',oe
        if matched: return matched[0],oe
        return 'other_documented_road_targets',oe
    if axis=='input_interface':
        q=keys(i)
        for label,pattern in (('middleware_message','ros2|pointcloud2|sensor_msgs|topic'),
             ('prepared_dataset','prepared.dataset|dataset.loader|dataset format'),
             ('direct_point_file','pointcloud.bin|pointcloud.npy|standalone.point'),
             ('direct_image','rgb.image|image file|camera.frame|image tensor'),
             ('sensor_tensor','point tensor|lidar tensor|radar tensor|camera tensor')):
            if re.search(pattern,q): return label,ie
        return None,ie
    if axis=='track_coordinate_space':
        if r['task']=='2d_tracking': return 'image_plane',r['entrypoint']['sources']
        if r['task']=='3d_tracking': return 'metric_3d',r['entrypoint']['sources']
        if re.search('metric|lidar|world|3d',t): return 'metric_3d',oe
        if re.search('image|2d|pixel',t): return 'image_plane',oe
        return None,oe
    if axis=='segmentation_space':
        if re.search(r'(?i)\bbev\b|bird.s.eye|metric grid',t): return 'metric_bev_grid',oe
        if re.search('point.wise|point cloud|lidar points|point labels',t): return 'points',oe
        if re.search('rgb|pixel|image.mask|image space|image_mask|sem_seg',t): return 'image_pixels',oe
        return None,oe
    if axis=='lane_representation':
        if re.search('3d curve|metric polyline|world coordinates|3d lane',t): return 'metric_lane_geometry',oe
        if re.search('2d curve|image polyline|pixel coordinates|2d lane'+('|image.space lane coordinates' if revision else ''),t): return 'image_lane_geometry',oe
        if re.search('mask|pixel labels',t): return 'image_lane_mask',oe
        if re.search('bounding box',t): return 'lane_related_boxes',oe
        return None,oe
    raise ValueError(axis)
def route(r,revision):
    category,refs,source=capability(r,revision)
    steps=[{'dimension':'perception_output','category':category,'sources':refs,'basis':source}]
    mode,refs=sensor(r)
    steps.append({'dimension':'required_sensor_combination','category':mode,'sources':refs})
    axis=BRANCH[category]
    result,refs=detail(r,axis,revision)
    steps.append({'dimension':axis,'category':result,'sources':refs})
    prefix=[]
    for step in steps:
        if step['category'] is None: break
        prefix.append(step['category'])
    return {'component_id':r['component_id'],'family':r['pilot_family_group'],'task':r['task'],
            'path':prefix,'steps':steps,'review_required':len(prefix)<len(steps)}
def results(rows,assignments):
    counts={}
    for ix,level in enumerate(('perception_output','required_sensor_combination','branch_specific_dimension')):
        vals=Counter(x['steps'][ix]['category'] for x in assignments)
        resolved=sum(n for value,n in vals.items() if value)
        counts[level]={'resolved':resolved,'unknown':len(rows)-resolved,'coverage':round(resolved/len(rows),4),
                       'categories':{k:v for k,v in sorted(vals.items(),key=lambda p:p[0] or '') if k}}
    return {'components':len(rows),'families':len({x['family'] for x in assignments}),
            'paths_reaching_third_level':sum(len(x['path'])==3 for x in assignments),
            'paths_requiring_review':sum(x['review_required'] for x in assignments),
            'dimension_evidence':counts}
def main():
    p=argparse.ArgumentParser()
    p.add_argument('pilot',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    pilot_manifest=args.pilot/'pilot_manifest.json'
    m=json.loads(pilot_manifest.read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    audit={}
    for cohort,revs in (('design',[0]),('development',[0,1]),('holdout',[1])):
        source=args.pilot/(cohort+'.jsonl')
        if sha(source)!=m['cohorts'][cohort]['sha256']: raise SystemExit(f'Pilot digest mismatch for {cohort}')
        rows=read(source)
        audit[cohort]={}
        for revision in revs:
            assignments=[route(row,revision) for row in rows]
            jsonl(args.output/(f'{cohort}_r{revision}_assignments.jsonl'),assignments)
            audit[cohort][f'r{revision}']=results(rows,assignments)
    dump(args.output/'dimension_validation.json',{'pilot_manifest_sha256':sha(pilot_manifest),'validation':audit,
        'metric_definition':'Coverage measures evidence-backed assignment under deterministic rules.',
        'unsupported_dimensions':['exact label compatibility','calibration compatibility','hardware support','latency budget'],
        'holdout_unrepresented_root_strata':sorted(set(audit['design']['r0']['dimension_evidence']['perception_output']['categories'])-
              set(audit['holdout']['r1']['dimension_evidence']['perception_output']['categories']))})
    print({c:{r:(x['paths_reaching_third_level'],x['paths_requiring_review']) for r,x in revisions.items()} for c,revisions in audit.items()})
if __name__=='__main__': main()
