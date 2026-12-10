#!/usr/bin/env python3
"""Resume the frozen Validator with source-shape recovery and explicit boundary checks."""
from pathlib import Path
import copy, importlib.util, collections, json, contextlib, io, sys
ENGINE=Path(__file__).with_name('legacy_validator_engine.py')
spec=importlib.util.spec_from_file_location('_frozen_validator_engine',ENGINE)
v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
OLD_BODY=v.make_body;OLD_PREPARE=v.prepare;OLD_CHECK=v.check;OLD_SUMMARIZE=v.summarize
POLICY='source-and-interface-audit-1'
FORMAT='capability_interface_audit'
EXTRA='''\nMANDATORY INTERFACE AUDIT:
The selected entrypoint and boundary MUST remain identical to the record, throughout this audit. Never replace a CLI evaluation boundary with internal model.forward. Classify boundary_assessment.kind as documented_inference only when source evidence shows the SELECTED public boundary emits caller-facing per-sample perception products, not only aggregate metrics. evaluation_only requires evidence of the evaluation boundary; unknown when absent. Explicitly quote the entrypoint-to-output bridge. No claim of deployment or runtime execution is needed to establish a documented inference interface. Generic framework code plus metadata/name does not establish a checkpoint-to-interface binding. Assess binding_assessment independently, cite release/config/checkpoint-to-entrypoint primary-source links, retain unknown if missing.
For complete_file sources content is the entire file: segment_index is exactly 0. For excerpt sources use the supplied zero-based indexed segments. Only cite source IDs listed for THIS component's evidence_source_ids. Source IDs, paths and indices must be copied exactly.
assessed_path is your supported/unknown candidate path. edge_checks MUST contain exactly len(assessed_path)-1 entries in path order, no others. For root-only use []. You may keep a coarse candidate path with unknown edge checks when scope is unresolved; distinguish missing interface binding from evidence about the model task itself. Never invent or collapse taxonomy path nodes.
Evaluation-only scope can have task attributes, but must never be counted as a usable inference component. New records MUST include both boundary_assessment and binding_assessment. A prior evaluation_only classification may be corrected only with explicit evidence of the same selected caller-facing inference boundary. No silent scope change. Output compact JSON only.'''

def normalized(task):
    task=copy.deepcopy(task)
    for src in task['sources'].values():
        if src.get('complete_file') is True and isinstance(src.get('content'),str) and not src.get('segments'):
            src['segments']=[{'content':src['content']}]
    return task

def new_schema(ids,nodes):
    s=v.schema(ids,nodes);r=s['properties']['records']['items'];string={'type':'string'}
    evidence=copy.deepcopy(r['properties']['scope_evidence'])
    r['properties']['boundary_assessment']=v.obj({'kind':{'type':'string','enum':['documented_inference','evaluation_only','unknown']},'selected_entrypoint':string,'caller_facing_output':string,'evidence':copy.deepcopy(evidence),'reason':string})
    r['properties']['binding_assessment']=v.obj({'status':{'type':'string','enum':['established','unresolved','conflicting']},'evidence':copy.deepcopy(evidence),'reason':string})
    r['required']=list(r['properties']);return s

def body(ids,tasks,taxonomy,budget,errors):
    result=OLD_BODY(ids,tasks,taxonomy,budget,errors)
    data=json.loads(result['input'])
    for src in data['shared_source_evidence'].values():
        if src.get('complete_file') is True and isinstance(src.get('content'),str) and not src.get('segments'):
            src['segment_index_for_complete_content']=0
        for i,segment in enumerate(src.get('segments',[])):segment['segment_index']=i
    result['input']=json.dumps(data,ensure_ascii=False,separators=(',',':'))
    result['instructions']+=EXTRA
    result['text']['format']['name']=FORMAT
    result['text']['format']['schema']=new_schema(ids,list(taxonomy['nodes']))
    return result

def check(row,task,taxonomy,modern):
    original=copy.deepcopy(row);fixed=copy.deepcopy(row);notes=[];task2=normalized(task)
    for key,src in task['sources'].items():
        if not src.get('segments') and src.get('complete_file') is True and isinstance(src.get('content'),str):notes.append(key)
    if modern:
        v.validate_shape(row,new_schema([task['component_id']],list(taxonomy['nodes']))['properties']['records']['items'])
        boundary=fixed.pop('boundary_assessment');binding=fixed.pop('binding_assessment')
    else:
        v.validate_shape(row,v.schema([task['component_id']],list(taxonomy['nodes']))['properties']['records']['items'])
        path=row['assessed_path'];prior=task['classification']['proposed_path'];actual=[(x['parent'],x['child']) for x in row['edge_checks']]
        if path==prior[:len(path)] and actual==list(zip(prior,prior[1:])):fixed['edge_checks']=fixed['edge_checks'][:max(0,len(path)-1)]
    value=OLD_CHECK(fixed,task2,taxonomy)
    candidate=value['outcome']
    value['source_shape_normalizations']=notes;value['local_audit_policy']=POLICY
    if modern:
        def verify_quotes(items):
            for q in items:
                src=task2['sources'].get(q['source_id']);index=q['segment_index']
                if src is None or index<0 or index>=len(src.get('segments',[])):raise ValueError('Unknown boundary/binding source or segment')
                if not q['quote'].strip() or q['quote'] not in src['segments'][index]['content']:raise ValueError('Boundary/binding quote not verbatim')
        verify_quotes(boundary['evidence']);verify_quotes(binding['evidence'])
        if boundary['kind']!='unknown' and not boundary['evidence']:raise ValueError('Boundary determination needs source evidence')
        if binding['status']=='established' and not binding['evidence']:raise ValueError('Binding determination needs source evidence')
        if boundary['kind']=='documented_inference' and (not boundary['selected_entrypoint'].strip() or not boundary['caller_facing_output'].strip()):raise ValueError('Inference boundary needs entrypoint and caller-facing output')
        value['audit']=original;value['attribute_path_outcome']=candidate
        if boundary['kind']=='evaluation_only':value['outcome']='evaluation_only'
        elif boundary['kind']=='unknown':value['outcome']='boundary_unresolved'
        elif binding['status']!='established':value['outcome']='scope_unresolved'
        value['usable_inference_interface_confirmed']=boundary['kind']=='documented_inference' and binding['status']=='established' and row['scope_status']=='established'
        value['audit_protocol']='explicit_interface'
    else:
        value['raw_audit']=original;value['audit_protocol']='legacy_recovered'
        value['usable_inference_interface_confirmed']=False
        if candidate in ('confirmed_leaf','confirmed_partial','revision_candidate'):
            value['outcome']='boundary_review_required';value['attribute_path_outcome']=candidate
    return value

def recover(folder,ids,tasks,taxonomy):
    known={};provenance={};issues=[]
    for file in sorted(folder.glob('receipt-*.json'),key=lambda p:int(p.stem.split('-')[-1])):
        request=v.read(file.with_name(file.name.replace('receipt-','request-')));receipt=v.read(file)
        if request['body_sha256']!=v.sha(v.packed(request['body'])):raise ValueError('Request digest changed')
        served=request['ids']
        if not served or len(served)!=len(set(served)) or not set(served)<=set(ids):raise ValueError('Request IDs outside frozen parent batch')
        modern=request['body']['text']['format']['name']==FORMAT
        expected=(body if modern else OLD_BODY)(served,tasks,taxonomy,request['body']['max_output_tokens'],request['errors'])
        if request['body']!=expected:raise ValueError('API request changed or foreign cache')
        if receipt['http_status']!=200:continue
        try:rows,capped=v.parse(receipt)
        except ValueError as exc:issues.append(str(exc));continue
        counts=collections.Counter(row.get('component_id') for row in rows if isinstance(row,dict) and isinstance(row.get('component_id'),str))
        for row in rows:
            cid=row.get('component_id') if isinstance(row,dict) else None
            if cid not in served or counts[cid]!=1:continue
            try:value=check(row,tasks[cid],taxonomy,modern)
            except (ValueError,KeyError,TypeError) as exc:issues.append(str(cid)+': '+str(exc));continue
            # Legacy positive decisions lack an explicit interface audit. Preserve
            # their raw receipts but request that audit again; all other valid old
            # decisions remain reusable. Modern results always supersede old rows.
            if not modern and value['outcome']=='boundary_review_required':continue
            if cid in known and (not modern or known[cid]['audit_protocol']=='explicit_interface'):continue
            known[cid]=value;provenance[cid]={'receipt':file.name,'request_sha256':request['body_sha256'],'response_id':receipt['body'].get('id'),'returned_model':receipt['body'].get('model'),'recovered_closed_object_from_truncation':capped,'audit_protocol':value['audit_protocol'],'local_audit_policy':POLICY}
    return known,provenance,issues

def prepare(project,mapping,batch_size):
    work,tasks,taxonomy,lock=OLD_PREPARE(project,mapping,batch_size)
    try:
        manifest=v.read(work/'manifest.json')
        if manifest['code_sha256']!=v.sha(ENGINE.read_bytes()):raise ValueError('Frozen legacy engine digest mismatch')
        policy={'policy':POLICY,'base_manifest_sha256':v.sha((work/'manifest.json').read_bytes()),'resume_script_sha256':v.sha(Path(__file__).read_bytes()),'new_prompt_sha256':v.sha((v.PROMPT+EXTRA).encode()),'new_schema_sha256':v.sha(v.packed(new_schema(['ID'],list(taxonomy['nodes'])))),'legacy_positive_decisions_require_explicit_interface_recheck':True,'legacy_other_valid_decisions_reused':True,'model':v.MODEL,'effort':'high'}
        path=work/'resume_policy.json'
        if path.exists() and v.read(path)!=policy:raise ValueError('Resume audit policy changed; do not mix receipt protocols')
        if not path.exists():v.atomic(path,policy)
        return work,tasks,taxonomy,lock
    except Exception:lock.close();raise

def summarize(work,tasks,taxonomy,export=False):
    with contextlib.redirect_stdout(io.StringIO()):summary=OLD_SUMMARIZE(work,tasks,taxonomy,export)
    summary['audit_policy']=POLICY
    summary['legacy_recovered_records_without_interface_claims_reused']=True
    summary['legacy_positive_records_not_counted_until_explicit_interface_reaudit']=True
    summary['limitations'].append('Legacy negative/unknown results remain separate from explicit interface audits; protocol is recorded per record. A completed audit may legitimately be unresolved.')
    if export:
        latest=v.read(work/'latest_results.json');latest['summary']=summary;out=Path(latest['output_directory']);v.atomic(out/'summary.json',summary);v.atomic(out/'resume_policy.json',v.read(work/'resume_policy.json'));v.atomic(work/'latest_results.json',latest)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True);return summary

v.make_body=body;v.recover=recover;v.prepare=prepare;v.summarize=summarize
if __name__=='__main__':
    try:sys.exit(v.main())
    except KeyboardInterrupt:print('Interrupted; receipts preserved. Resume SAME command.',file=sys.stderr);sys.exit(130)
    except Exception as exc:print('ERROR: '+v.clean(str(exc)),file=sys.stderr);sys.exit(1)
