"""Evidence-preserving capability normalization. No extraction from prose, no invented evidence.
Input is a source-backed component manifest with explicit modes; other tree nodes still require classifier.
"""
import hashlib,json
FIELDS=['component_id','release_revision','variant_id','entrypoint','boundary_kind','regime_id','output_contract_id']
def normalize(manifest):
 rows=[]
 for m in manifest['modes']:
  scope={k:manifest.get(k) for k in ['component_id','release_revision','variant_id']}
  scope.update({k:m.get(k) for k in FIELDS[3:]})
  if any(not scope[k] for k in FIELDS): raise ValueError('scope_unresolved: missing identity')
  if scope['boundary_kind']!='inference': raise ValueError('out_of_scope: evaluation-only endpoint')
  if not m.get('evidence'): raise ValueError('insufficient_evidence: mode has no evidence')
  for e in m['evidence']:
   if not all(e.get(k) for k in ['revision','locator','supports']): raise ValueError('invalid evidence locator')
  # Never form product between the facts of separate modes.
  row={**scope,'facts':m['facts'],'evidence':m['evidence']}
  row['capability_id']=hashlib.sha256(json.dumps(scope,sort_keys=True).encode()).hexdigest()[:24]
  rows.append(row)
 if len({r['capability_id'] for r in rows})!=len(rows):raise ValueError('duplicate scope: merge only after evidence reconciliation')
 return rows

def protocol(profiles):
 if profiles is None or not profiles: return None
 sets={frozenset(x) for x in profiles}
 allowed={'middleware_message','component_managed_capture','component_managed_archive','prepared_dataset','direct_media','direct_sample_data','other_documented_protocol'}
 if any(not s<=allowed for s in sets): raise ValueError('unknown normalized binding family')
 if len(sets)>1:return 'multimode_protocol'
 s=next(iter(sets))
 return 'self_contained' if not s else next(iter(s)) if len(s)==1 else 'combined_protocols'

def route_affected(row,tax):
 """Deterministic router only for normalized affected facts; never a full-corpus NLP classifier."""
 f=row['facts'];task=f.get('task');path=['root']
 def result(status,reason=None):return {'path':path[:],'status':status,'reason':reason}
 if task not in ['object_detection','segmentation']:return result('unsupported_by_reference_router')
 path.append('root/'+task)
 if f.get('sensor_sets')!=[['camera']] and not(task=='object_detection' and f.get('sensor_sets')==[['LiDAR']]):return result('unsupported_by_reference_router')
 sensor='camera_only' if f['sensor_sets']==[['camera']] else 'lidar_only';path.append(path[-1]+'/'+sensor)
 if sensor=='lidar_only':
  presence=f.get('has_primary_3d_boxes')
  if presence is None:return result('insufficient_evidence','primary_3d_box_presence')
  if 'record_scope_contract' not in tax:
   if presence is False:return result('not_applicable','old split covers only 3D boxes')
  else:
   path.append(path[-1]+('/has_3d_boxes' if presence else '/no_3d_boxes'))
   if presence is False:return result('assigned_leaf')
  frame=f.get('frame_category')
  if frame is None:return result('insufficient_evidence','output_box_frame_contract')
  child=path[-1]+'/'+frame
  if child not in tax['nodes']:raise ValueError('invalid frame')
  path.append(child);return result('assigned_leaf')
 if task=='object_detection':
  ds=f.get('primary_dimensions')
  if not ds:return result('insufficient_evidence','dimensions')
  dim=max(ds)
  if dim not in [1,2,3]:return result('unsupported_by_reference_router')
  path.append(path[-1]+'/localization_'+str(dim)+'d')
  if dim==1:return result('assigned_leaf')
  p=protocol(f.get('binding_profiles'))
  if p is None:return result('insufficient_evidence','observation_bindings')
  path.append(path[-1]+'/'+p);return result('assigned_leaf')
 objectives=f.get('objectives')
 if objectives is None:return result('insufficient_evidence','objectives')
 key={('semantic',):'semantic_segmentation',('instance',):'instance_segmentation',('instance','semantic'):'semantic_and_instance_objectives'}.get(tuple(sorted(objectives)),'other_documented_objective_set')
 child=path[-1]+'/'+key
 if child not in tax['nodes']:return result('not_applicable','objective outside old split')
 path.append(child)
 if key=='semantic_segmentation':
  s=f.get('surface');keys={c['key'] for c in tax['nodes'][child]['design']['categories']}
  if s not in keys:return result('insufficient_evidence','surface')
  path.append(child+'/'+s)
 return result('assigned_leaf')

def retrieve(rows,task,dimension=None,binding=None):
 return [r['capability_id'] for r in rows if r['facts'].get('task')==task and (dimension is None or dimension in r['facts'].get('primary_dimensions',[])) and (binding is None or any(binding in p for p in r['facts'].get('binding_profiles',[])))]

if __name__=='__main__':
 import argparse
 from pathlib import Path
 a=argparse.ArgumentParser();a.add_argument('manifest');a.add_argument('output');args=a.parse_args()
 rows=normalize(json.loads(Path(args.manifest).read_text()))
 Path(args.output).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
