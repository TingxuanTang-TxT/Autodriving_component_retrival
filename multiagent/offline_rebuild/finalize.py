import json
from pathlib import Path
P=Path(__file__).parent;d=json.loads((P/'taxonomy.json').read_text());nodes=d['nodes']
d['record_scope_contract']['parameterization_rule']='An explicit parameterized output schema remains one output contract if its task, product types, sensor-condition relation and observation-to-output sufficiency relation are unchanged: e.g. target_frame selects coordinates under the same schema, even when one value explicitly declares no recoverable frame. Preserve parameter-to-frame guarantees in that contract. Switching box versus no-box products, task/objective or geometry/dimensionality requires separate regimes. Multiple invocation surface types are legal only for one explicitly declared public composite endpoint contract, not a collection of separately callable entrypoints. If equivalence or the parameter relation is unproven, do not merge.'
c=next(c for c in nodes['root/segmentation']['design']['categories'] if c['key']=='multiple_required_sets')
c['inclusion_criteria']='At least two distinct exact required sensor sets are positively established within this selected regime. Further unknown sets do not change this category; record enumeration completeness separately.'
c['exclusion_criteria']='Exclude scopes with no proof of two distinct sets, contradictory evidence and sets borrowed from other regimes or entrypoints.'
c=next(c for c in nodes['root/segmentation/camera_only']['design']['categories'] if c['key']=='semantic_and_instance_objectives')
c['inclusion_criteria']='Both semantic category membership and object instance membership are co-primary and jointly delivered in this selected output bundle, e.g. a documented panoptic result.'
c['exclusion_criteria']='Exclude exclusive selectable objectives, objectives in different regimes or entrypoints, auxiliary-only objectives and unresolved primary status. Class labels on instances alone do not establish semantic segmentation.'
c=next(c for c in nodes['root/object_tracking/camera_only']['design']['categories'] if c['key']=='tracking_2d_and_3d')
c['inclusion_criteria']='Both 2D and 3D tracks are jointly delivered as primary outputs in this selected regime and are the only primary tracking geometries.'
c['exclusion_criteria']='Exclude exclusive dimensionality modes, missing either geometry, any additional primary geometry, or unknown complete output set.'
n=nodes['root/segmentation/camera_only/semantic_segmentation']['design']
n['dimension_definition']=n['dimension_definition'].replace('other_documented_interface','other_documented_surface')
n['dimension_definition']+=' Multiple surfaces are a reserved case only for an explicitly declared composite public endpoint with a shared semantic-output contract; never aggregate independent entrypoints.'
for c in n['categories']:
 if c['key']=='multiple_surface_types':
  c['inclusion_criteria']='At least two caller surface types are explicitly guaranteed by one composite public endpoint contract for the same selected semantic bundle. Independent entrypoints must remain separate capability records.'
  c['exclusion_criteria']='Exclude independent CLI/API entrypoints even within one component, surfaces for other objectives, ambiguous evidence, internal calls and repeated surfaces of the same type.'
for k in ['root/object_tracking/camera_only']:
 n=nodes[k]['design'];n['dimension_definition']=n['dimension_definition'].replace('and the primary outputs of each supported inference mode established by the supplied evidence','within this selected regime only')
(P/'taxonomy.json').write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n');(P/'scope_contract.json').write_text(json.dumps(d['record_scope_contract'],indent=2,ensure_ascii=False)+'\n')
