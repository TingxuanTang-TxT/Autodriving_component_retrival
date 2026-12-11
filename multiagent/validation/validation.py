#!/usr/bin/env python3
"""Audit the NEW evidence snapshot using gpt-6-luna/high and the direct OpenAI API."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'experiments/shared'))
from common import *
import copy,importlib.util,fcntl,collections,contextlib,io
FORMAT='snapshot_contract_audit'
FIELDS=['task','sensors','dimension','input_binding','framework','hardware','platform','model_format','classes']

def api_engine():
 file=PROJECT/'multiagent/validation/independent_validator.py'
 spec=importlib.util.spec_from_file_location('_snapshot_api_engine',file);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def setup(snapshot):
 file=PROJECT/'multiagent/validation/resume_validator.py'
 spec=importlib.util.spec_from_file_location('_snapshot_resume_engine',file);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);v=m.v
 old_body=m.body;old_check=m.check;old_summary=m.OLD_SUMMARIZE
 technical_prompt='''\nSNAPSHOT TECHNICAL ATTRIBUTES:
The input record contains audit_scope_key. Copy it verbatim. The chosen entrypoint must remain the record.entrypoint.value; do not silently switch to a research/reference API or internal forward method. Return technical_facts for every listed field, using supported/unknown/conflicting and exact quotes. Supported values are canonical lowercase tokens: task uses root taxonomy keys; dimension uses 2d/3d; sensors are exact REQUIRED inference modality set, never optional/training sensors; input_binding lists independently sufficient observation types ONLY for this same output contract/regime. Do not join file-to-2D with array-to-3D. For unresolved scope do not claim supported deployment attributes. Framework/hardware/platform/model_format/classes need source evidence in this selected scope, not generic framework marketing. Values=[] and evidence=[] for unknown.
Latency measurements may be [] and must never be invented. Include only measurements documented for this exact selected checkpoint and contract, with hardware, input_shape, batch_size, precision, backend and verbatim evidence; value_ms is milliseconds. Generic model-family speed tables are not this checkpoint's measured runtime.
Boundary evidence must establish caller-facing numeric/machine-consumable per-sample products for technical retrieval. Drawing-only demos require unknown unless the selected contract explicitly promises only rendered images; do not turn internal numeric tensors into a caller-facing serialization claim. Unknown evidence is a valid result, not an API format error.'''
 def new_schema(ids,nodes):
  s=m.new_schema(ids,nodes);r=s['properties']['records']['items'];quote=copy.deepcopy(r['properties']['scope_evidence']);string={'type':'string'}
  fact=v.obj({'status':{'type':'string','enum':['supported','unknown','conflicting']},'values':v.arr(string),'evidence':copy.deepcopy(quote),'reason':string})
  r['properties']['technical_facts']=v.obj({key:copy.deepcopy(fact) for key in FIELDS})
  measurement=v.obj({'value_ms':{'type':'number'},'hardware':string,'input_shape':string,'batch_size':{'type':'integer'},'precision':string,'backend':string,'evidence':copy.deepcopy(quote)})
  r['properties']['latency_measurements']=v.arr(measurement);r['properties']['audit_scope_key']=string;r['required']=list(r['properties']);return s
 def body(ids,tasks,taxonomy,budget,errors):
  result=old_body(ids,tasks,taxonomy,budget,errors);result['instructions']+=technical_prompt;result['text']['format']['name']=FORMAT;result['text']['format']['schema']=new_schema(ids,list(taxonomy['nodes']));return result
 def quotes(items,task):
  for q in items:
   source=task['sources'].get(q['source_id']);i=q['segment_index']
   if source is None or i<0 or i>=len(source.get('segments',[])):raise ValueError('Unknown technical source segment')
   if not q['quote'].strip() or q['quote'] not in source['segments'][i]['content']:raise ValueError('Technical quote not verbatim')
 def check(row,task,taxonomy):
  # Legacy schema helper understands string/integer only; validate number locally too.
  v.validate_shape(row,new_schema([task['component_id']],list(taxonomy['nodes']))['properties']['records']['items'])
  if row['audit_scope_key']!=task['record']['audit_scope_key']:raise ValueError('Technical facts refer to another capability scope')
  fixed=copy.deepcopy(row)
  for key in ['technical_facts','latency_measurements','audit_scope_key']:fixed.pop(key)
  result=old_check(fixed,task,taxonomy,True)
  if row['boundary_assessment']['selected_entrypoint']!=(task['record'].get('entrypoint') or {}).get('value','') and row['boundary_assessment']['kind']=='documented_inference':raise ValueError('Selected public boundary changed')
  for key,item in row['technical_facts'].items():
   quotes(item['evidence'],task)
   if item['status']=='supported':
    if not item['values'] or not item['evidence']:raise ValueError('Supported technical field lacks values/evidence')
    if not result['usable_inference_interface_confirmed']:raise ValueError('Supported contract field needs established inference scope')
    if key=='task' and any(value not in [n.rsplit('/',1)[-1] for n in taxonomy['nodes']['root']['children']] for value in item['values']):raise ValueError('Unknown technical task token')
    if key=='dimension' and any(value not in ['1d','2d','3d'] for value in item['values']):raise ValueError('Unknown output dimensionality')
   elif item['status']=='unknown' and (item['values'] or item['evidence']):raise ValueError('Unknown field must not carry asserted values/evidence')
  supported_path=['root']
  for edge in row['edge_checks']:
   if edge['parent']!=supported_path[-1] or edge['status']!='supported':break
   supported_path.append(edge['child'])
  tf=row['technical_facts']
  if tf['task']['status']=='supported' and (len(supported_path)<2 or tf['task']['values']!=[supported_path[1].split('/')[-1]]):raise ValueError('Technical task contradicts supported taxonomy path')
  for node in supported_path:
   key=node.rsplit('/',1)[-1];sensor={'camera_only':['camera'],'lidar_only':['lidar'],'radar_only':['radar'],'camera_and_lidar':['camera','lidar']}.get(key)
   if sensor and tf['sensors']['status']=='supported' and set(tf['sensors']['values'])!=set(sensor):raise ValueError('Sensor contract contradicts taxonomy path')
   if key=='localization_2d' and tf['dimension']['status']=='supported' and '3d' in tf['dimension']['values']:raise ValueError('Cross-dimensional mode join')
   if key in ['direct_media','direct_sample_data','middleware_message','component_managed_capture','component_managed_archive','prepared_dataset'] and tf['input_binding']['status']=='supported' and tf['input_binding']['values']!=[key]:raise ValueError('Input protocol contradicts single-mode leaf')
  for measurement in row['latency_measurements']:
   if isinstance(measurement['value_ms'],bool) or not isinstance(measurement['value_ms'],(int,float)) or measurement['value_ms']<=0:raise ValueError('Invalid measured milliseconds')
   if measurement['batch_size']<1 or not all(measurement[k].strip() for k in ['hardware','input_shape','precision','backend']) or not measurement['evidence']:raise ValueError('Incomplete latency context')
   if not result['usable_inference_interface_confirmed']:raise ValueError('Latency must refer to an established inference scope')
   quotes(measurement['evidence'],task)
  result['audit']=row;result['audit_protocol']=FORMAT;result['snapshot_id']=snapshot.name;return result
 def recover(folder,ids,tasks,taxonomy):
  known={};prov={};errors=[]
  for f in sorted(folder.glob('receipt-*.json'),key=lambda p:int(p.stem.split('-')[-1])):
   req=v.read(f.with_name(f.name.replace('receipt-','request-')));receipt=v.read(f)
   if req['body_sha256']!=v.sha(v.packed(req['body'])):raise ValueError('Request digest changed')
   served=req['ids']
   if not served or len(set(served))!=len(served) or not set(served)<=set(ids):raise ValueError('Foreign request IDs')
   if req['body']!=body(served,tasks,taxonomy,req['body']['max_output_tokens'],req['errors']):raise ValueError('Audit request policy/input changed')
   if receipt['http_status']!=200:continue
   try:rows,capped=v.parse(receipt)
   except ValueError as e:errors.append(str(e));continue
   counts=collections.Counter(r.get('component_id') for r in rows if isinstance(r,dict) and isinstance(r.get('component_id'),str))
   for row in rows:
    cid=row.get('component_id') if isinstance(row,dict) else None
    if cid not in served or counts[cid]!=1:continue
    try:value=check(row,tasks[cid],taxonomy)
    except (ValueError,KeyError,TypeError) as e:errors.append(str(cid)+': '+str(e));continue
    if cid not in known:known[cid]=value;prov[cid]={'receipt':f.name,'request_sha256':req['body_sha256'],'response_id':receipt['body'].get('id'),'returned_model':receipt['body'].get('model'),'recovered_closed_object_from_truncation':capped,'snapshot_id':snapshot.name}
  return known,prov,errors
 def prepare(project,mapping,batch_size):
  fingerprints=read(snapshot/'checksums.json')
  for name in ['tasks.json','taxonomy.json','source_pool.json','MODEL_CONFIG.used.json']:
   if sha((snapshot/name).read_bytes())!=fingerprints[name]:raise ValueError('Frozen snapshot changed: '+name)
  settings=read(snapshot/'MODEL_CONFIG.used.json')
  if settings['default_model']!='gpt-6-luna' or settings['reasoning_effort']!='high':raise ValueError('Wrong model settings')
  raw=read(snapshot/'tasks.json');pool=read(snapshot/'source_pool.json');taxonomy=read(snapshot/'taxonomy.json');tasks={}
  for cid,row in raw.items():
   record=copy.deepcopy(row['record']);scope={'component_id':cid,'revision':record.get('source_revision'),'entrypoint':record.get('entrypoint'),'config':record.get('config'),'weights':record.get('weights')};record['audit_scope_key']=sha(packed(scope))
   tasks[cid]={'component_id':cid,'record':record,'classification':row['classification'],'sources':{key:pool[key] for key in row['evidence_source_ids']}}
  if len(tasks)!=3059:raise ValueError('Full frozen corpus required')
  work=snapshot/'validation';work.mkdir(exist_ok=True);lock=(work/'.pipeline.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  policy={'snapshot_fingerprint':read(snapshot/'fingerprint.json'),'script_sha256':sha(Path(__file__).read_bytes()),'resume_engine_sha256':sha(file.read_bytes()),'legacy_engine_sha256':sha((PROJECT/'multiagent/validation/independent_validator.py').read_bytes()),'batch_size_limit':batch_size,'max_batch_chars':300000,'schema_sha256':sha(packed(new_schema(['ID'],list(taxonomy['nodes'])))),'model':'gpt-6-luna','effort':'high'}
  if (work/'manifest.json').exists() and read(work/'manifest.json')!=policy:lock.close();raise ValueError('Validation policy changed; cannot mix receipts')
  if not (work/'manifest.json').exists():
   write(work/'manifest.json',policy);groups=[];current=[];size=len(json.dumps(taxonomy))
   for cid in sorted(tasks):
    chars=len(json.dumps(tasks[cid],ensure_ascii=False))
    if current and (len(current)>=batch_size or size+chars>300000):groups.append(current);current=[];size=len(json.dumps(taxonomy))
    current.append(cid);size+=chars
   if current:groups.append(current)
   write(work/'run_plan.json',{'batch_ids':groups,'all_components':3059,'old_evidence_unknown_answers_reused':False})
  return work,tasks,taxonomy,lock
 def summarize(work,tasks,taxonomy,export=False):
  with contextlib.redirect_stdout(io.StringIO()):summary=old_summary(work,tasks,taxonomy,export)
  summary['snapshot_tasks_sha256']=sha((snapshot/'tasks.json').read_bytes());summary['evidence_packet_augmented']=True;summary['old_validator_answers_reused']=False;summary['protocol']=FORMAT
  if export:
   ptr=read(work/'latest_results.json');ptr['summary']=summary;ptr['snapshot_tasks_sha256']=summary['snapshot_tasks_sha256'];write(Path(ptr['output_directory'])/'summary.json',summary);write(work/'latest_results.json',ptr)
  print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True);return summary
 v.make_body=body;v.recover=recover;v.prepare=prepare;v.summarize=summarize
 return v,check,new_schema

def main():
 snapshot=None
 if '--snapshot' in sys.argv:
  pos=sys.argv.index('--snapshot');snapshot=sys.argv[pos+1];del sys.argv[pos:pos+2]
 v,_,_=setup(snapshot_path(snapshot));return v.main()
if __name__=='__main__':
 try:sys.exit(main())
 except KeyboardInterrupt:print('Interrupted; receipts preserved. Repeat the same command.',file=sys.stderr);sys.exit(130)
 except Exception as e:
  print('ERROR: '+api_engine().clean(str(e)),file=sys.stderr);sys.exit(1)
