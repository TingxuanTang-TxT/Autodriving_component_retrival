import json,copy,hashlib
from pathlib import Path
BASE=Path(__file__).resolve().parent.parent/'perception-mcpacific-v7-integrated'/'taxonomy.json'
OUT=Path(__file__).parent
D=json.loads(BASE.read_text()); old=copy.deepcopy(D)
def save(n,x): (OUT/n).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
save('taxonomy_before.json',D)
contract={
 'unit':'capability_record',
 'identity_fields':['component_id','release_revision','variant_id','entrypoint','boundary_kind','regime_id','output_contract_id'],
 'rule':'One selected release variant, public entrypoint, inference boundary and operating regime throughout every path. No node may expand the record back to the component or borrow facts from another entrypoint/regime/output contract.',
 'normalization':'Split separate variants and entrypoints. Split selectable modes whenever their primary objectives, output geometry, sensor-condition relation or output contract differ. Keep alternative observation bindings together only when each is independently sufficient for this same selected output contract and regime. Keep simultaneous outputs as one bundle with a joint_delivery identifier. Do not split genuinely runtime-adaptive sensing into a claim of unconditional fixed sensing; retain condition-to-minimal-sensor-set relations within its selected adaptive regime.',
 'evidence':'Every fact must reference source revision and locator and the same scope. Unknown selectors must remain scope_unresolved. Missing evidence must not create variants or Cartesian combinations.',
 'query_semantics':'Query supported capabilities through evidence-backed capability index across ALL branches, then deduplicate component IDs. Root primary paths are navigation, not exhaustive feature indexes. Never infer file-to-3D support by joining unrelated modes.',
 'replacement':'Same-leaf membership is neither sufficient nor necessary for directional substitutability. Validate exact input, sensor instances, calibration, output semantics/frames/units, timing/state and deployment; classify direct/adapter_verified/incompatible/unknown separately from runtime execution.'}
D['version']='capability-scope-repair-2026-11-26';D['record_scope_contract']=contract
D['baseline_sha256']=hashlib.sha256(BASE.read_bytes()).hexdigest()
D['corpus_routing_status']='not_remapped_to_capability_records';D['integrated_end_to_end_validation']='not_run'
PREFIX='MANDATORY SCOPE: Classify only the capability_record identified by the global record_scope_contract, keeping exactly the same selected variant, entrypoint, inference boundary, regime and output contract throughout the path. References below to component, record, interface or supported modes refer ONLY to that scope. Separate entrypoints and modes with different objectives or outputs are separate records. '
for k,n in D['nodes'].items():
 if not n.get('children'): continue
 n['historical_validation']={'status':n.get('status'),'source_version':n.get('definition_source_version'),'rationale':n['design'].get('rationale')}
 n['status']='revised_pending_independent_validation';n['design']['rationale']='Scope-normalized repair. Historical rationale and empirical claims are retained only in historical_validation, not evidence for this revision.'
 n['design']['dimension_definition']=PREFIX+n['design']['dimension_definition']
 n['scope_contract_ref']='record_scope_contract'
# replace wording that explicitly re-expands scope
n=D['nodes']['root/object_tracking']['design']
n['dimension_definition']=PREFIX+'Classify distinct required sensor modality sets within this selected regime. Preserve the condition-to-minimal-sufficient-set relation. Deduplicate equal sets; include required provenance and exclude optional/training inputs. A fixed set requires evidence it applies throughout the scope; two distinct proven sets suffice for variable_required_modality_sets even if enumeration is incomplete. Do not borrow other configurations. Unknown or contradictory facts remain unresolved.'
n=D['nodes']['root/segmentation']['design']
n['dimension_definition']=PREFIX+'Classify exact minimal required sensor sets within this selected regime. A singleton collection is camera_only, lidar_only, camera_and_lidar or other_single_required_set (including positively empty). Two distinct proven sets suffice for multiple_required_sets. Fixed membership needs proof that the collection is singleton; unknown further configurations within the regime prevent fixed membership, but not a proven multiple category. Never aggregate other entrypoints or modes with different objectives.'
n=D['nodes']['root/segmentation/camera_only']['design']
n['dimension_definition']=PREFIX+'Classify PRIMARY segmentation objectives jointly delivered in this selected output bundle: exactly {semantic}, exactly {instance}, exactly {semantic,instance}, or other_documented_objective_set. Semantic means category membership, instance means individual object membership. Alternate exclusive objectives are separate capability records. Unknown objectives remain unresolved; residual requires a positively known complete objective set outside the three named sets.'
for c in n['categories']:
 for f in ['definition','inclusion_criteria','exclusion_criteria']:
  c[f]=c[f].replace('offered as a selectable primary mode','jointly delivered').replace('same inference entry point','selected output bundle')
extra={'key':'other_documented_objective_set','name':'Other documented segmentation objective set','definition':'A fully known primary objective set outside exactly semantic, instance, or both.','inclusion_criteria':'Positive evidence of the complete alternative objective set, including explicitly nonsemantic, non-object superpixel partitioning.','exclusion_criteria':'Exclude the three named exact sets, insufficient evidence and objectives outside this capability scope.'}
n['categories'].append(extra)
id='root/segmentation/camera_only/other_documented_objective_set';D['nodes']['root/segmentation/camera_only']['children'].append(id);D['nodes'][id]={'id':id,'design':None,'children':[],'status':'new_category_unvalidated'}
n=D['nodes']['root/segmentation/camera_only/semantic_segmentation']['design']
n['dimension_definition']=PREFIX+'Classify invocation surfaces that implement THIS selected semantic output contract. A named CLI endpoint is command_line; a named language callable is language_api; a named other surface is other_documented_interface. Multiple equivalent surfaces are only counted if explicitly part of this entrypoint contract and proven to expose the same semantic output. Do not count instance-only APIs elsewhere in the component. Missing surfaces remain unresolved.'
# selected entrypoint surfaces retain existing keys
n['dimension_definition']+= ' Use existing category keys and their exact singleton-versus-multiple rules.'
# remove contrary clauses globally in semantic category text
for c in n['categories']:
 for f in ['definition','inclusion_criteria','exclusion_criteria']:
  c[f]=c[f].replace('component','selected capability record')
D['nodes']['root/lane_detection']['design']['dimension_definition']+=' Count only forms jointly delivered in this selected output bundle; exclusive mask-versus-curve regimes must be split before routing. Preserve simultaneous delivery and coordinate units in the capability facts.'
D['nodes']['root/object_tracking/camera_only']['design']['dimension_definition']+=' Count only jointly delivered outputs in this regime; mutually exclusive 2D and 3D regimes must be separate records.'
D['nodes']['root/object_detection/camera_only']['design']['dimension_definition']+=' Take maximum only among jointly delivered primary results in the selected output bundle. Never take maximum over exclusive regimes. Retain every lower-dimensional supported result in capability_index for retrieval.'
# protocol priorities, scoped bindings
priority=['middleware_message','component_managed_capture','component_managed_archive','prepared_dataset','direct_media','direct_sample_data','other_documented_protocol']
for dim in ['2d','3d']:
 n=D['nodes'][f'root/object_detection/camera_only/localization_{dim}']['design']
 n['dimension_name']='inference_observation_binding';n['binding_role_priority']=priority
 n['dimension_definition']+=' Enumerate ONLY profiles proven to produce this selected output bundle in this regime. Evaluation-only metrics endpoints are not inference records. Do not include bindings for another localization mode. File/array alternatives remain multimode only when both produce this same bundle.'
 for c in n['categories']:
  if c['key']=='other_documented_protocol':
   c.update(name='Other documented observation binding',definition='Affirmatively documented binding outside ALL named observation families, explicitly excluding middleware, managed live capture, managed archive, prepared dataset, direct media and direct sample data.',inclusion_criteria='One complete singleton profile of this residual family, with positive evidence excluding every named family.',exclusion_criteria='Exclude all named families, joint or alternative profiles, silence and unresolved binding evidence.')
# insert lidar applicability layer, preserve old frame design in nested child
lid='root/object_detection/lidar_only';prev=copy.deepcopy(D['nodes'][lid]);box=lid+'/has_3d_boxes'
oldchildren=prev['children'];mapping={x:box+'/'+x.rsplit('/',1)[1] for x in oldchildren}
for a,b in mapping.items():
 leaf=D['nodes'].pop(a);leaf['id']=b;D['nodes'][b]=leaf
prev['id']=box;prev['children']=[mapping[x] for x in oldchildren];prev.pop('split_applicability',None)
prev['design']['dimension_definition']+=' All 3D box products in the selected bundle must be evaluated together; ignore non-box products for this frame dimension and retain them in the capability index. No frame rule may be borrowed across regimes.'
D['nodes'][box]=prev
cats=[{'key':'has_3d_boxes','name':'Contains primary 3D bounding boxes','definition':'The selected primary output bundle contains at least one 3D object bounding-box product, with or without other products.','inclusion_criteria':'Affirmative evidence of primary 3D boxes in this bundle.','exclusion_criteria':'Exclude fully proven absence of primary 3D boxes and unknown output geometry.'},{'key':'no_3d_boxes','name':'Other detection localization outputs','definition':'The complete primary detection output bundle is known and contains no 3D bounding boxes.','inclusion_criteria':'Positive complete output evidence, e.g. only BEV centers, 3D centroids or 2D boxes.','exclusion_criteria':'Exclude any primary 3D boxes, unknown geometry and unsupported claims of absence.'}]
D['nodes'][lid]={'id':lid,'design':{'categories':cats,'dimension_name':'primary_3d_box_presence','dimension_definition':PREFIX+'Partition by whether the selected primary output bundle contains 3D object boxes. With positively known presence choose has_3d_boxes. With a complete known bundle and proven absence choose no_3d_boxes. Unknown or contradictory geometry stays unresolved at this node, never in no_3d_boxes.','rationale':'Adds explicit non-box detection coverage before the coordinate-contract split.','terminal':False},'children':[box,lid+'/no_3d_boxes'],'scope_contract_ref':'record_scope_contract','status':'new_split_pending_validation'}
D['nodes'][lid+'/no_3d_boxes']={'id':lid+'/no_3d_boxes','design':None,'children':[],'status':'new_category_unvalidated'}
D['routing_outcomes']={'assigned':'unique evidenced child','insufficient_evidence':'a missing fact could change child','conflicting_evidence':'same-scope sources conflict','scope_unresolved':'variant/entrypoint/regime/output bundle cannot be selected','not_applicable':'known outside a split domain; never equate with missing evidence','out_of_scope':'known outside the research admission domain'}
D['migration']={'do_not_relabel_old_assignments':True,'old_to_new_node_paths':mapping,'capability_count':'not_measured','component_count_frozen':3059,'rule':'Capability records are subordinate evidence-backed units, never count them as additional components. Frozen corpus unchanged.'}
save('taxonomy.json',D);save('scope_contract.json',contract);save('node_migration.json',D['migration'])
print('written',len(D['nodes']))
