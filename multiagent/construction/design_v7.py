from copy import deepcopy
from pathlib import Path
import sys
from freeze import dump,sha
from holdout_v7 import load
from run_taxonomy_agents import check_design

project,work=map(Path,sys.argv[1:3])
prev=project/'taxonomy/perception-mcpacific-v6/run'
old=load(prev/'candidate_node_patch.json')
keys=('camera_2d_inputs','camera_3d_inputs')
before=old[keys[0]]['after']
assert before==old[keys[1]]['after'] and all(not old[k]['mece_passed'] for k in keys)
after=deepcopy(before)
after['dimension_definition']=(
    'At the specified public inference or evaluation boundary, enumerate supported sufficient observation-binding profiles. '
    'Assign every required observation role to the first applicable family in this order. '
    '1. Public middleware messages: the endpoint receives the observations or an observation-bearing adapter through its declared public middleware topic, service or message. This wins even if the payload contains image bytes, a stream or an adapter. '
    '2. Component-managed live capture: the component opens and reads a live sensor, and the caller passes no frames. '
    '3. Component-managed archive: the component fetches externally stored prerecorded observations using an archive configured or selected by the component. A trigger, key or lookup date can be control metadata; a caller-supplied media path, media URL, stream or dataset binding is instead a caller observation binding. '
    '4. Prepared dataset: the public contract requires a named dataset, split, dataset organization or adapter, including one backed by image files or tensors. '
    '5. Direct media: the caller supplies media as files, URLs or an ongoing frame stream, including streams backed by memory. '
    '6. Direct in-memory sample data: the caller directly supplies finite per-sample arrays, tensors, bytes or image objects outside a stream. '
    '7. Other positively documented observation binding outside these named families, regardless of who obtains the observations. '
    'Bundled or internally generated observations add no external binding. Ignore hidden transports, internal conversions, device locators, triggers, calibration and other controls. '
    'Represent each supported sufficient mode by its set of required observation-binding families, collapsing duplicate sets. '
    'Two or more distinct sets always mean multimode, including file or array alternatives with no live or self-contained mode. '
    'A single fully documented set is self-contained if empty, the named or residual family if size one, or joint if size two or more. Leave unresolved only when missing or conflicting evidence could change the assignment.'
)
after['rationale']='Apply ordered precedence at the public observation boundary; group modes by their required binding families. Preserve exact input, decoding, calibration and deployment contracts for Leaf checks.'
cats={c['key']:c for c in after['categories']}
edits={
'middleware_message':'The specified public endpoint receives observations or an observation-bearing adapter through a declared middleware topic, service or message, regardless of payload format.',
'prepared_dataset':'The published non-middleware boundary requires a named dataset, split, dataset organization or adapter.',
'direct_media':'At the non-middleware boundary the caller supplies files, media URLs, or ongoing streams of observations, including streams backed by memory, without a required dataset binding.',
'direct_sample_data':'At the non-middleware boundary the caller supplies finite in-memory per-sample observation payloads, outside any required dataset or ongoing stream.',
'other_documented_protocol':'The role has an affirmatively documented observation binding outside all earlier families, including component-managed bindings.',
}
for k,d in edits.items():
    cats[k]['definition']=d
    cats[k]['inclusion_criteria']='The sole profile contains only this family. '+d
cats['self_contained']['exclusion_criteria']='Exclude any external observation binding, including managed archive retrieval and live capture, and unresolved contracts.'
cats['multimode_protocol']['inclusion_criteria']='At least two supported sufficient modes normalize to different sets of observation-binding families. Files versus arrays qualify without any additional mode.'
cats['combined_protocols']['inclusion_criteria']='All supported sufficient modes normalize to the same set of at least two required observation-binding families, including any combination of managed and caller bindings.'
after['categories'].append({'key':'component_managed_archive','name':'Component-managed external archive','definition':'The component obtains prerecorded observations from an external archive it is responsible for accessing.',
'inclusion_criteria':'The sole profile contains only managed retrieval from an external prerecorded archive, with no caller observation payload, media locator or dataset binding.',
'exclusion_criteria':'Exclude live sensors, bundled observations, public middleware observation input, caller-supplied media locators, and joint or alternative profiles.'})
check_design(after,False)
probes=[
('middleware_bytes','The sole public ROS service receives encoded image bytes as its observation payload.','middleware_message'),
('middleware_adapter','The sole public middleware service accepts a dataset adapter as its observation-bearing request.','middleware_message'),
('configured_archive','The caller only triggers inference. The component reads prerecorded camera observations from its configured remote archive.','component_managed_archive'),
('archive_lookup','A query date selects records in a component-configured external archive. The caller supplies no samples or archive URLs.','component_managed_archive'),
('caller_url','The sole endpoint takes the direct URL of the caller-selected prerecorded video.','direct_media'),
('file_or_array','The same entrypoint accepts either a file or an in-memory image array. The two are sufficient alternatives and there are no other modes.','multimode_protocol'),
('ongoing_encoded_stream','The only endpoint receives an ongoing caller-supplied encoded camera stream backed by memory; no middleware interface is involved.','direct_media'),
('organized_directory','The only endpoint takes a directory required to follow the benchmark dataset split and annotation layout.','prepared_dataset'),
('archive_and_live','Each call requires prerecorded external observations from the configured archive plus observations from a camera the component opens itself.','combined_protocols'),
('unknown_middle','The docs say it receives image bytes, but do not establish whether the exposed boundary uses middleware or a direct array argument.',None),
]
designs={k:{'before':before,'after':after} for k in keys}
dump(work/'run/locked_designs.json',{'baseline_sha256':sha(prev/'candidate_node_patch.json'),
    'validation_sha256':sha(prev/'retest_results.json'),'designs':designs,
    'synthetic_expectations':{k:[(i,('Outputs 2D boxes. ' if k==keys[0] else 'Outputs 3D boxes. ')+s,c) for i,s,c in probes] for k in keys}})
