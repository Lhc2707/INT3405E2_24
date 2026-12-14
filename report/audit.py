"""Read-only checks. Run with NumPy from repo root. Optional argument is attachment directory."""
import ast, base64, csv, hashlib, io, json, math, re, subprocess, sys, zlib
from pathlib import Path
from statistics import mean
import numpy as np

H = Path(__file__).resolve().parent
D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / 'Downloads'
P = Path('starter-kit/smart_buildings/results')
def git(name):
    return subprocess.check_output(['git', 'show', 'fe2f8c35:starter-kit/' + name])
def sha(b):
    return hashlib.sha256(b).hexdigest()
def cells(b):
    return [''.join(c['source']) for c in json.loads(b)['cells'] if c['cell_type']=='code']
def readcsv(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))
def close(x, y):
    assert math.isclose(x, float(y), abs_tol=1e-10, rel_tol=1e-11), (x,y)

inventory = readcsv(H/'evidence_inventory.csv')
bad = []
for r in inventory:
    path = r['locator']
    b = (git(path.split('/',1)[1]) if r['scope'].startswith('cuong') else
         (D/path if r['scope']=='attachment' else Path(path)).read_bytes())
    if sha(b)!=r['sha256']:
        bad.append(path)
print('Inventory',len(inventory),'mismatches',len(bad),bad[:5])
assert not bad
nb = (D/'new-version-9.ipynb').read_bytes()
code = cells(nb)
assert len(code)==4 and code==cells(git('kaggle_submission_v8_cloud.ipynb'))
print('Selected notebook / code',sha(nb),*[sha(s.encode()) for s in code])
print('Gateway output',str(json.loads(nb)['cells'][-1]['outputs'])[-370:])
local = cells(git('kaggle_submission_v8.ipynb'))
assert [i for i,(x,y) in enumerate(zip(code,local)) if x!=y]==[2]
for src, file in [(code[2],'best_v8_params_kaggle.npz'),(local[2],'best_v8_params.npz')]:
    tree = ast.parse(src)
    spec, payload = [next(ast.literal_eval(t.value) for t in tree.body if isinstance(t,ast.AnnAssign)
                          and t.target.id==key) for key in ['V8_PARAM_SPECS','V8_EMBEDDED_PARAMS_B64']]
    raw = zlib.decompress(base64.b64decode(payload))
    z = np.load(io.BytesIO(raw),allow_pickle=False)['z']
    checkpoint = git(file)
    f = np.load(io.BytesIO(checkpoint),allow_pickle=False)
    assert len(z)==len(spec)==20 and np.array_equal(f['z'],z)
    decoded = [a+math.tanh(x)*(b-a if x>=0 else a-l) for x,(_,_,a,l,b,_) in zip(z,spec)]
    np.testing.assert_allclose(f['param_values'], decoded, atol=1e-13,rtol=0)
    print(file,sha(checkpoint),'payload npz',sha(raw),'meta', {k:float(f[k][0]) for k in f.files if k.startswith('meta')})
    print(' '.join(f'{s[0]}={v:.5f}' for s,v in zip(spec,decoded)))
for ver,exp,key in [(8,'v8_vs_v6_combined','v8_notebook_sha256'),(6,'v6_parameter_screen','notebook_sha256')]:
    b=(D/f'new-version-{ver}.ipynb').read_bytes()
    assert sha(b)==json.loads((P/exp/'comparison.json').read_bytes())[key]
    print('Notebook',ver,sha(b),re.findall('class SubmissionPolicy.*',cells(b)[-1]))

rollouts = readcsv(H/'rollout_metrics.csv')
for r in rollouts:
    p=Path(r['summary_locator'])
    rows=readcsv(p.with_name('reward_components.csv'))
    total=math.fsum(float(x['agent_reward']) for x in rows)
    assert len(rows)==int(r['steps']) and rows[0]['timestamp']==r['first_timestamp'] and rows[-1]['timestamp']==r['last_timestamp']
    close(total,r['episodic_reward'])
    close(abs(total/len(rows)),r['abs_mean_reward'])
    close(total,json.loads(p.read_bytes())['total_reward'])
print('Matched rollout totals, timestamps at endpoints and lengths',len(rollouts))

def compare(name,mapping):
    print(name)
    bypolicy=[]
    for scenario,(ref,alt) in sorted(mapping.items()):
        a,b=[readcsv(P/f'{folder}/{scenario}/{label}/reward_components.csv') for folder,label in (ref,alt)]
        assert len(a)==len(b)==8640
        assert all((x['timestamp'],x['total_occupancy'])==(y['timestamp'],y['total_occupancy']) for x,y in zip(a,b))
        def metrics(data):
            def total(k):
                return math.fsum(float(x[k]) for x in data)
            out=[abs(total('agent_reward')/len(data)),total('electricity_energy_cost'),
                 total('natural_gas_energy_cost'),-0.6*total('normalized_productivity_regret'),
                 0.2*total('normalized_energy_cost'),0.2*total('normalized_carbon_emission'),total('carbon_emitted')]
            assert abs(sum(out[3:6])/len(data)-out[0]) < 1e-8  # evaluator's per-step tolerance
            return np.array(out)
        x,y=metrics(a),metrics(b)
        bypolicy.append((x,y))
        diff=[float(v['agent_reward'])-float(u['agent_reward']) for u,v in zip(a,b)]
        gains=[math.fsum(diff[i:i+288]) for i in range(0,len(diff),288)]
        print(scenario, a[0]['timestamp'],x[0],y[0],100*(y[0]/x[0]-1),'reward differences',sum(d!=0 for d in diff))
        if name=='screen' and 'phoenix' in scenario:
            print('peak day, gain, share',gains.index(max(gains))+1,max(gains),max(gains)/sum(gains))
    u,v=np.sum(bypolicy,axis=0)
    print('J',u[0]/len(mapping),v[0]/len(mapping),'change %',100*(v[0]/u[0]-1),'totals delta',v-u)
    for i,k in enumerate(sorted(mapping)):
        t=np.delete(np.array(bypolicy)[:,:,0],i,axis=0).sum(axis=0)
        print('omit',k,100*(t[1]/t[0]-1))

s=json.loads((P/'v6_parameter_screen/comparison.json').read_bytes())
for panel in ['screen','holdout']:
    for row in s[panel].values():
        assert len({v['alignment_sha256'] for v in row.values()})==1
print(s['selected'],{k:round(v['mean_delta_pct'],5) for k,v in s['directions'].items()})
root='v6_parameter_screen/holdout'
compare('screen',{w['scenario']:((root,'gain_only'),(root,'combined')) for w in s['holdout_windows'].values()})
compare('MLP',{f'building_train_{i}/fairbanks_{i}':(ref,('v6_mlp_fairbanks','v6_mlp')) for i,ref in
               [(1,('v6_recovery_ab','v6')),(8,('notebook_v6_vs_v3','notebook_v6'))]})
compare('GraphExact',{key:(('v6_combined_climate_ab','combined'),('v8_vs_v6_combined','v8'))
                      for key in json.loads((P/'v8_vs_v6_combined/comparison.json').read_bytes())['scenarios']})
for trial,ref in [('full8640_8640','V8_CLOUD'),('ablation_2880','V8_ENS')]:
    report=json.loads(git('v8_5_'+trial+'.json'))
    by={}
    for r in report['rows']:
        assert r['steps']==report['steps']
        by.setdefault(r['config'],{})[r['scenario']]=r['kaggle_per_step']
    a=by[ref]
    for label,b in sorted(by.items()):
        assert a.keys()==b.keys() and len(a)==8
        print(trial,label,mean(b.values()),100*(mean(b.values())/mean(a.values())-1),mean(100*(b[k]/a[k]-1) for k in a))
    if trial.startswith('full'):
        for k in sorted(a):
            b=by['V85_CORE']
            print(k,a[k],b[k],100*(b[k]/a[k]-1),by['V85_CONVEX'][k]-b[k])
        den=[k for k in a if 'denver' not in k]
        print('omit Denver',100*(sum(b[k] for k in den)/sum(a[k] for k in den)-1))

mlp=P/'v6_mlp_fairbanks'
data=np.load(mlp/'building_train_4_denver_2.npz',allow_pickle=False)
w=np.load(mlp/'weights.npz',allow_pickle=False)
x,y=data['X'],data['y']
assert x.shape==(2430,14) and y.shape==(2430,)
h=np.clip((x-w['x_mean'])/w['x_std'],-5,5)
for i in ['1','2']:
    h=np.tanh(h@w['W'+i]+w['b'+i])
pred=(h@w['W3']+w['b3']).ravel()*w['y_std']+w['y_mean']
training=json.loads((mlp/'training.json').read_bytes())
for key,residual in [('v6',y),('mlp',y-pred),('with_inference_limits',y-np.clip(.7*pred,-.35,.35))]:
    error=float(np.sqrt(np.mean(residual**2)))
    print(key,error)
    assert abs(error-training['validation_rmse_'+key+'_K'])<1e-7

