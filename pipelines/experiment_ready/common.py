from pathlib import Path
import hashlib,json,re
PROJECT=Path(__file__).resolve().parents[2]
def read(p):return json.loads(Path(p).read_text())
def jsonl(p):return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
def sha(data):return hashlib.sha256(data).hexdigest()
def packed(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.writing');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def write_rows(p,rows):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w') as f:
  for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
def source_revision(url):
 match=re.search(r'/(?:blob|resolve|raw)/([0-9a-f]{40})(?:/|$)',url)
 if not match:match=re.search(r'raw.githubusercontent.com/[^/]+/[^/]+/([0-9a-f]{40})/',url)
 return match.group(1) if match else None

def walk_citations(x,field='record'):
 if isinstance(x,dict):
  if isinstance(x.get('path'),str) and isinstance(x.get('sha256'),str):yield field,x
  for k,v in x.items():yield from walk_citations(v,field+'.'+k)
 elif isinstance(x,list):
  for i,v in enumerate(x):yield from walk_citations(v,field+'['+str(i)+']')
def structural_check(tax):
 nodes=tax['nodes'];seen=set();parents={};edges=[]
 def walk(k):
  if k in seen:raise ValueError('Cycle or multiple parents: '+k)
  seen.add(k);node=nodes[k]
  if node.get('id',k)!=k:raise ValueError('Node ID mismatch')
  if node['children']:
   design=node.get('design',{})
   if not design.get('dimension_name') or not design.get('dimension_definition'):raise ValueError('Missing single dimension')
   if [k+'/'+c['key'] for c in design['categories']]!=node['children']:raise ValueError('Category/child mismatch')
   for c in design['categories']:
    if not all(c.get(f) for f in ['definition','inclusion_criteria','exclusion_criteria']):raise ValueError('Category rules missing')
  for c in node['children']:
   if c not in nodes:raise ValueError('Missing child')
   parents[c]=k;edges.append((k,c));walk(c)
 walk('root')
 if seen!=set(nodes):raise ValueError('Unreachable nodes')
 return {'nodes':len(nodes),'internal_nodes':sum(bool(n['children']) for n in nodes.values()),'leaves':sum(not n['children'] for n in nodes.values()),'edges':len(edges),'single_dimension_per_internal_node_declared':True,'structure_pass':True,'semantic_mece_pass':None,'full_corpus_leaf_equivalence_pass':None}

def snapshot_path(value=None):
 if value:return Path(value).resolve()
 pointer=PROJECT/'releases/CURRENT_EXPERIMENT.json'
 if not pointer.exists():raise ValueError('Run build_snapshot.py first')
 return Path(read(pointer)['snapshot'])
