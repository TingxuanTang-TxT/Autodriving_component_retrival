"""Run the paired Classifier, MECE Validator, and Leaf Validator calls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

from freeze import dump, sha
from holdout_v7 import load, prepare
from retest import ROOTS, summarize
from run_taxonomy_agents import Agent, classify, leaf_shape, mece_shape

def model_record(row):
    return {k:v for k,v in row.items() if k not in {'evidence','weight','repository','source_revision','node'}}

def controls(cases,key):
    node_task={'camera_2d_inputs':'2d_object_detection',
        'camera_3d_inputs':'3d_object_detection','lidar_3d_output':'3d_object_detection'}
    return [{'id':'synthetic-'+cid,'name':'Constructed boundary case','task':node_task[key],
             'scenario':description} for cid,description,_ in cases]

def pairs(rows):
    return list(combinations(rows,2))

def classify_scope(key,phase,agent,design,rows,probes):
    return (classify(agent,key,phase+'-real',design,rows,batch=16),
            classify(agent,key,phase+'-synthetic',design,probes,batch=16))

def validator(agent,key,phase,design,rows,probes,real,edge):
    return agent.call('mece_validator',key,phase+'-paired-audit',{
        'path':ROOTS[key][0],'design':design,'maximum_categories':12,
        'scope':'Audit the branch definitions for mutual exclusivity and collective exhaustion with sufficient evidence. Unknown evidence is distinct from a fully documented coverage counterexample. Check ordered middleware-vs-payload precedence, managed archive coverage and sufficient alternative profiles, including file/array alternatives. Examples are evidence at the named boundary. Constructed probes are hypothetical. Review classifier assignments independently.',
        'real':[r|{'classifier':real[r['id']]} for r in rows],
        'constructed_probes':[r|{'classifier':edge[r['id']]} for r in probes],
    },mece_shape)

def leaf(agent,key,phase,design,pair,labels):
    a,b=pair
    pair_key=a['family']+'--'+b['family']
    cats=[labels[r['id']]['category'] for r in pair]
    result=agent.call('leaf_validator',key,phase+'-pair-'+pair_key,{
        'path':ROOTS[key][0],'partition_axis':design['dimension_name'],'assigned_categories':cats,
        'components':list(pair),
        'contract':'Evaluate this fixed pair at the cited callable and serialized boundary. Require executable input and output schema, ordered class/label map, sensor availability/conditions, calibration and coordinate frame compatibility where applicable, supported deployment/backend and comparable latency. Ordinary format adaptation is compatible only where documented. State evidence gaps separately from known conflicts. Same bucket alone cannot establish replacement. Do not infer actual model execution or benchmark timings.'},leaf_shape)
    return pair_key,{'ids':[a['id'],b['id']],'categories':cats,'same_category':cats[0] is not None and cats[0]==cats[1],
                     'verdict':result}

def test_phase(agent,key,phase,design,rows,cases):
    probes=controls(cases,key)
    expected={'synthetic-'+cid:answer for cid,_,answer in cases}
    real,edge=classify_scope(key,phase,agent,design,rows,probes)
    paired=pairs(rows)
    with ThreadPoolExecutor(max_workers=4) as pool:
        mece=pool.submit(validator,agent,key,phase,design,rows,probes,real,edge)
        leaves=[pool.submit(leaf,agent,key,phase,design,pair,real) for pair in paired]
        outcomes={k:v for f in leaves for k,v in [f.result()]}
        result=mece.result()
    return {'metrics':summarize(real),'assignments':real,'mece':result,'leaves':outcomes,
        'synthetic':[dict(r, assignment=edge[r['id']],expected=expected[r['id']]) for r in probes]}

def main(project,work):
    run=work/'run'
    lock=load(run/'locked_designs.json')
    prev=project/'taxonomy/perception-mcpacific-v6/run'
    assert sha(prev/'candidate_node_patch.json')==lock['baseline_sha256']
    assert sha(prev/'retest_results.json')==lock['validation_sha256']
    holdout=prepare(project,work)
    agent=Agent(run,'gpt-6.1-sol',8)
    print('locked',len(lock['designs']),'holdout',len(holdout),flush=True)
    cases=lock['synthetic_expectations']
    sub={k:[model_record(r) for r in holdout if r['node']==k] for k in lock['designs']}
    assert all(len(rr)>=2 for rr in sub.values())
    jobs={}
    results={}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for key,versions in lock['designs'].items():
            jobs[key]={phase:pool.submit(test_phase,agent,key,phase,design,sub[key],cases[key])
                for phase,design in versions.items()}
        for key,versions in jobs.items():
            results[key]={phase:f.result() for phase,f in versions.items()}
            dump(run/(key+'.json'),results[key])
            print(key,[(phase,result['mece']['valid']) for phase,result in results[key].items()],flush=True)
    dump(run/'retest_results.json',results)
    dump(run/'candidate_node_patch.json',{key:{'node':ROOTS[key][0],**lock['designs'][key],
        'mece_passed':r['after']['mece']['valid']} for key,r in results.items()})

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('project',type=Path)
    parser.add_argument('work',type=Path)
    args=parser.parse_args()
    main(args.project,args.work)
