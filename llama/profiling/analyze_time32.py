"""Sum observed GPU events from all eight distinct encrypted stages, never extrapolate."""
from collections import Counter,defaultdict
import csv,json,re,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
import trace
source=Path(sys.argv[1]); out=Path(sys.argv[2]) if len(sys.argv)>2 else HERE/'evidence';out.mkdir(exist_ok=True,parents=True)
validate_prefix='--validate-prefix' in sys.argv[3:]
expected=['rmsnorm_att_1gpu','attention_matmul_qkv_1gpu','matmul_ct128x128_ct128x128_transpose','softmax_128x128_vec','matmul_ct128x128_ct128x128','attention_matmul_o_1gpu','rmsnorm_ffn_1gpu','ffn_matmul_vw_1gpu','silu','ffn_matmul_o_1gpu']
calls=dict(zip(expected,[4,4,32,32,16,4,4,4,112,4]))
refresh={'rmsnorm_att_1gpu':56,'rmsnorm_ffn_1gpu':56,'softmax_128x128_vec':512,'silu':112}
dispatch_types={}
for routine in (source/'compiled').iterdir():
 if (routine/'functions0').exists():
  dispatch_types[routine.name]={int(idx):kind for idx,kind in re.findall(r'\.id:\s*(\d+)\s*\.type:\s*(\w+)',(routine/'functions0').read_text())}
per_stage=[];operator_rows=[];kernels=defaultdict(lambda:[0,0.0]);families=defaultdict(lambda:[0,0.0]);by_op_family=defaultdict(lambda:[0,0.0]);unions=[]
for first in range(0,32,4):
 f=source/f'blocks-{first:02d}-{first+3:02d}'/'cuda-trace.json.gz'
 if validate_prefix and not f.exists():break
 assert f.exists(),f
 own=Counter();n=Counter();bs=defaultdict(Counter);bc=defaultdict(Counter);sigs=defaultdict(set);spans=[]
 for e in trace.events(f):
  cat=e.get('cat')
  if e.get('ph')!='X' or cat not in ('kernel','gpu_memcpy','gpu_memset'):continue
  duration=e['dur']/1e6;name=e['name'];corr=e.get('args',{}).get('correlation')
  match=re.search(r'Cerium::([^:]+)::',name);ns=match[1] if match else 'OTHER'
  spans.append((e['ts'],e['ts']+e['dur']));sigs[corr].add(ns)
  kernels[name][0]+=1;kernels[name][1]+=duration
  fm=re.search(r'::_kernel_([a-z]+)(?:[_<(]|$)',name);numbered=re.search(r'::_kernel_(\d+)\(',name)
  if fm:family=fm[1]
  elif numbered:
   family=dispatch_types[ns][int(numbered[1])]
   assert family in ('generic','pmu'),(ns,numbered[1],family)
  else:family=cat
  families[family][0]+=1;families[family][1]+=duration
  by_op_family[ns,family][0]+=1;by_op_family[ns,family][1]+=duration
  if ns.startswith('bootstrap_'):bs[corr][ns]+=duration;bc[corr][ns]+=1
  else:own[ns]+=duration;n[ns]+=1
 boot=Counter();boot_events=Counter();launches=Counter()
 for corr,vals in bs.items():
  variants=set(vals)
  if variants=={'bootstrap_32K_33lvl_t1_vec'} and sigs[corr]==variants:caller='silu'
  else:
   candidates=sigs[corr]&refresh.keys()
   assert variants=={'bootstrap_32K_35lvl_t1_vec'} and len(candidates)==1,(first,corr,variants,candidates)
   caller=next(iter(candidates))
  boot[caller]+=sum(vals.values());boot_events[caller]+=sum(bc[corr].values());launches[caller]+=1
 assert dict(launches)=={'rmsnorm_att_1gpu':4,'rmsnorm_ffn_1gpu':4,'softmax_128x128_vec':32,'silu':112},(first,launches)
 total=sum(own.values())+sum(boot.values());union=trace.union(spans);unions.append(union)
 for ns in sorted(set(own)|set(boot)):
  operator_rows.append({'first_block':first,'last_block':first+3,'namespace':ns,'scheduled_calls':calls.get(ns,1 if ns.startswith('llama_') else 0),'self_event_count':n[ns],'self_gpu_seconds':own[ns],'bootstrap_calls':refresh.get(ns,0),'bootstrap_event_count':boot_events[ns],'bootstrap_gpu_seconds':boot[ns],'inclusive_gpu_seconds':own[ns]+boot[ns]})
 per_stage.append({'first_block':first,'last_block':first+3,'device_events':len(spans),'event_seconds':total,'active_union_seconds':union,'bootstrap_gpu_seconds':sum(boot.values()),'bootstrap_calls':sum(refresh.values()),'trace_path':str(f)})
 print(json.dumps(per_stage[-1]),flush=True)
if validate_prefix:
 print(f'Validated {len(per_stage)} available stages only; no whole-model outputs written.',flush=True)
 sys.exit(0)
assert len(per_stage)==8
aggregate=[]
for ns in expected+sorted(set(r['namespace'] for r in operator_rows)-set(expected)):
 selected=[r for r in operator_rows if r['namespace']==ns]
 aggregate.append({'namespace':ns,**{key:sum(r[key] for r in selected) for key in ['scheduled_calls','self_event_count','self_gpu_seconds','bootstrap_calls','bootstrap_event_count','bootstrap_gpu_seconds','inclusive_gpu_seconds']}})
def write(name,rows):
 with (out/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
write('operator-by-stage.csv',operator_rows);write('operator-all32.csv',aggregate);write('stages-all32.csv',per_stage)
write('kernel-symbols-all32.csv',[{'name':name,'device_events':v[0],'gpu_seconds':v[1],'mean_event_us':v[1]*1e6/v[0]} for name,v in sorted(kernels.items(),key=lambda kv:-kv[1][1])])
write('kernel-families-all32.csv',[{'family':name,'device_events':v[0],'gpu_seconds':v[1]} for name,v in sorted(families.items(),key=lambda kv:-kv[1][1])])
write('kernel-family-by-operator-all32.csv',[{'namespace':ns,'family':fm,'device_events':v[0],'gpu_seconds':v[1]} for (ns,fm),v in sorted(by_op_family.items(),key=lambda kv:-kv[1][1])])
summary={'blocks':32,'observed_stage_count':8,'event_seconds':sum(r['event_seconds'] for r in per_stage),'active_union_seconds':sum(unions),'bootstrap_gpu_seconds':sum(r['bootstrap_gpu_seconds'] for r in per_stage),'bootstrap_calls':sum(r['bootstrap_calls'] for r in per_stage),'device_events':sum(r['device_events'] for r in per_stage),'scope':'All eight measured stages. Event sums are not wall time; no timing extrapolation.'}
assert abs(sum(r['inclusive_gpu_seconds'] for r in aggregate)-summary['event_seconds'])<1e-6
(out/'time32-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary),flush=True)
