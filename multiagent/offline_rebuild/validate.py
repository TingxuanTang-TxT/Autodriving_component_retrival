import json,hashlib,copy
from pathlib import Path
from capability_pipeline import normalize,route_affected,retrieve
P=Path(__file__).parent
old=json.loads((P/'taxonomy_before.json').read_text());new=json.loads((P/'taxonomy.json').read_text())
def dump(n,x):(P/n).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def structure(d):
 nodes=d['nodes'];seen=set();edges=[]
 def walk(k):
  assert k not in seen;seen.add(k);n=nodes[k];assert n['id']==k
  if n['children']:
   assert [k+'/'+c['key'] for c in n['design']['categories']]==n['children']
  for c in n['children']:edges.append((k,c));walk(c)
 walk(d['root']);assert len(seen)==len(nodes)
 return {'nodes':len(nodes),'internal':sum(bool(n['children']) for n in nodes.values()),'leaves':sum(not n['children'] for n in nodes.values()),'edges':len(edges),'valid':True}
checks=[];fixtures=[];rows=[]
def check(name,got,want):checks.append({'name':name,'observed':got,'expected':want,'passed':got==want})
def manifest(modes):return {'component_id':'synthetic-component','release_revision':'synthetic-revision','variant_id':'synthetic-variant','modes':[{'entrypoint':entry,'boundary_kind':'inference','regime_id':reg,'output_contract_id':reg+'-output','facts':facts,'evidence':[{'revision':'synthetic-revision','locator':'constructed://'+reg,'supports':'explicit full synthetic contract'}]} for entry,reg,facts in modes]}
def add(name,facts,expected):
 m=manifest([('infer',name,facts)]);r=normalize(m)[0];fixtures.append({'name':name,'synthetic':True,'manifest':m,'expected_terminal':expected});rows.append(r)
 got=route_affected(r,new);check(name,got['path'][-1].split('/')[-1] if got['status']=='assigned_leaf' else got['status'],expected)
 return r
cam={'task':'object_detection','sensor_sets':[['camera']],'primary_dimensions':[3],'binding_profiles':[['direct_sample_data']]}
lid={'task':'object_detection','sensor_sets':[['LiDAR']]}
add('known_nonbox_centers',{**lid,'has_primary_3d_boxes':False},'no_3d_boxes')
add('unknown_geometry',lid,'insufficient_evidence')
add('known_boxes_unknown_frame',{**lid,'has_primary_3d_boxes':True},'insufficient_evidence')
for frame in ['mixed_frame_availability','concurrent_output_frames','selectable_output_frame','lidar_frame','camera_frame','shared_lidar_camera_frame','other_fixed_frame','incoming_message_frame','other_documented_frame_rule','frame_not_provided']:
 add('frame_'+frame,{**lid,'has_primary_3d_boxes':True,'frame_category':frame},frame)
for profiles,want in [([['direct_media']],'direct_media'),([['direct_sample_data']],'direct_sample_data'),([['direct_media'],['direct_sample_data']],'multimode_protocol'),([['direct_media','component_managed_capture']],'combined_protocols'),([[]],'self_contained'),([['middleware_message']],'middleware_message'),([['component_managed_archive']],'component_managed_archive')]:
 add('protocol_'+want,{**cam,'binding_profiles':profiles},want)
# Critical adversarial mode join: never combine files+2D with tensor+3D.
m=manifest([('detect','image2d',{**cam,'primary_dimensions':[2],'binding_profiles':[['direct_media']]}),('detect','metric3d',cam)])
r=normalize(m);fixtures.append({'name':'C03_mode_coupling','synthetic':True,'manifest':m})
check('C03_records_split',len(r),2);check('C03_no_file_3d',len(retrieve(r,'object_detection',3,'direct_media')),0);check('C03_tensor_3d',len(retrieve(r,'object_detection',3,'direct_sample_data')),1);check('C03_file_2d',len(retrieve(r,'object_detection',2,'direct_media')),1)
for row in r:check('C03_scoped_route_'+row['regime_id'],route_affected(row,new)['status'],'assigned_leaf')
# Separate semantic CLI and instance API.
s={'task':'segmentation','sensor_sets':[['camera']]}
m=manifest([('seg-cli','semantic',{**s,'objectives':['semantic'],'surface':'command_line'}),('instance-api','instance',{**s,'objectives':['instance'],'surface':'language_api'})])
r=normalize(m);fixtures.append({'name':'C02_entrypoint_split','synthetic':True,'manifest':m})
check('C02_semantic_cli',route_affected(r[0],new)['path'][-1].split('/')[-1],'command_line');check('C02_instance',route_affected(r[1],new)['path'][-1].split('/')[-1],'instance_segmentation')
add('superpixel_objective',{**s,'objectives':['superpixel']},'other_documented_objective_set')
for reason,edit in [('missing_scope',lambda x:x['modes'][0].pop('regime_id')),('evaluation_boundary',lambda x:x['modes'][0].update(boundary_kind='evaluation')),('missing_evidence',lambda x:x['modes'][0].update(evidence=[]))]:
 m=manifest([('infer',reason,cam)]);edit(m)
 try:normalize(m);reject=False
 except ValueError:reject=True
 check('reject_'+reason,reject,True)
# Before/after on the exact same explicit non-box and unknown facts. No old NLP classifier claim.
paired=[]
for row in rows:
 paired.append({'capability_id':row['capability_id'],'before':route_affected(row,old),'after':route_affected(row,new)})
dump('regression_cases.json',fixtures);dump('regression_results.json',{'test_kind':'deterministic normalized-fact reference router and contract guard tests; synthetic only; not measured NLP accuracy','checks':checks,'passed':sum(x['passed'] for x in checks),'total':len(checks),'same_fact_before_after':paired})
dump('structural_validation.json',{'before':structure(old),'after':structure(new)})
assert all(x['passed'] for x in checks)
print('checks',len(checks),'passed',sum(x['passed'] for x in checks));print(structure(new))
