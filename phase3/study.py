"""Offline, fixed historical routes. Never imports a live controller or opens model files."""
import os
import csv, hashlib, json, math, os, struct, sys
from pathlib import Path
from collections import Counter, OrderedDict
here=Path(__file__).resolve().parent
root=here.parents[0]
sys.path.insert(0,str(root/'tracecore'))
DATA = Path(os.environ.get("INFERENCE_FEASIBILITY_DATA", root / 'data'))
from pin_transfer import inventory
from trace_admit import parse, plan, replay
G=2**30
d=json.loads((here/'headers.json').read_text())
# Entries per fixed-size GGML block and bytes, including scales
fmt=dict(F32=(1,4),BF16=(1,2),Q8_0=(32,34),IQ4_NL=(32,18),MXFP4=(32,17))
fmt.update({k:(256,v) for k,v in dict(Q2_K=84,Q3_K=110,Q4_K=144,Q5_K=176,IQ1_S=50,IQ1_M=56,IQ2_XXS=66,IQ2_XS=74,IQ2_S=82).items()})
def count(t):
    n,s,q,offset,span=t
    block,b=fmt[q]
    assert s[0]%block==0
    size=math.prod(s)//block*b
    assert size<=span<size+32 and offset%32==0,(n,size,span)
    return size
def receipt(tag):
    inp=DATA/'phase2'/'logs'/(tag+'.log')
    info=next(x for x in csv.DictReader(open(DATA/'phase2'/'results'/'runs.csv')) if x['tag']==tag)
    assert hashlib.sha256(inp.read_bytes()).hexdigest()==info['log_sha256']
    n,s,outputs,cache,sc,cfg=parse(inp)
    archive=plan(n,s)
    exact=replay(archive,n,base,*cfg,set(bank))
    assert outputs[-1]['id']=='1' and len(outputs)==len(exact)
    for i,row in enumerate(exact):
        assert all(int(sc[i][key])==row[key] for key in ('hits','writes','misses','evictions'))
        assert int(cache[i]['local_expert_hit_bytes'])==row['local_expert_hit_bytes']
    gaps=int(info['gaps'])
    assert gaps==len(archive)-2
    return archive[:-1],info
def check():
    m=next(f['meta'] for f in d['unique'].values() if f['meta'].get('general.architecture')=='deepseek41')
    data=json.load(open(DATA/'experiments'/'meta'/'engram.json'))
    tm=json.load(open(DATA/'experiments'/'meta'/'dsv41_token_map.json'))
    assert hashlib.sha256(struct.pack('<129280i',*tm)).hexdigest()==m['deepseek41.engram.token_map']['digest']
    for k,label in [('primes','head_vocab_sizes'),('multipliers','layer_multipliers'),('layers','layers')]:
        assert m['deepseek41.ple.'+label]==(data[k] if k=='layers' else sum(data[k],[]))
    off=data['offsets'][0]+[sum(data['primes'][0])+v for v in data['offsets'][1]]
    assert m['deepseek41.ple.head_offsets']==off
    assert sum(map(sum,data['primes']))==768022850
    for x in d['unique'].values():
        ts=x['tensors']
        assert x['start']+sum(t[4] for t in ts)==x['size']
        for t in ts:count(t)
    print('PASS all sampled tensor directories, token map, primes, rebased offsets, multipliers')
def layout(key):
    variant=key.split('GSQ-RCO-')[1].split('-00001')[0]
    parts=[d['unique'][d['files'][key.replace('-00001-of',f'-{i:05d}-of')]] for i in range(2,8)]
    assert [p['meta']['split.no'] for p in parts]==list(range(1,7))
    whole=d['metadata_shards'][key]['size']+sum(p['size'] for p in parts)
    exp=Counter();types=Counter();dense=Counter()
    ts=[t for p in parts for t in p['tensors']]
    assert len(set(t[0] for t in ts))==len(ts)==1043
    for t in ts:
        n,s,q,o,b=t; size=count(t)
        if '_exps.' in n:
            assert s[-1]==384 and size%384==0
            exp[int(n.split('.')[1])]+=size//384
            types[q]+=1
        elif n=='token_embd.weight':emb=size;erow=size//s[-1]
        elif n=='per_layer_token_embd.weight':table=size;rows=size//s[-1]*48
        elif '_vl.bias' in n:continue
        elif n.startswith('output'):dense['output']+=size
        elif 'attn_q_b' in n and 'indexer' not in n or 'attn_output_b' in n:dense['peer']+=size
        elif 'shexp' in n:dense['shared']+=size
        elif 'engram' in n:dense['engram']+=size
        elif 'ffn_gate_inp' in n or 'exp_probs_b' in n:dense['router']+=size
        elif 'indexer' in n or 'compressor' in n:
            half=int(n.split('.')[1])<20 and n.endswith(('attn_compressor_norm.weight','indexer.k_norm.weight','indexer.attn_k.weight'))
            dense['sparse']+=size//(2 if half else 1)
        else:dense['other']+=size
    assert len(exp)==40 and sum(types.values())==120
    routed=sum(exp.values())*384;active=sum(dense.values())+rows+erow+routed//64
    local=max(0,sum(dense.values())-dense['peer']-455065600-2560*2**20)
    data=dict(variant=variant,file_B=whole,routed_B=routed,table_B=table,rest_B=whole-table-routed,routed_step_B=routed//64,
              active_step_B=active,embedding_row_B=erow,engram_rows_B=rows,min_expert_B=min(exp.values()),max_expert_B=max(exp.values()),
              local_unpinned_dense_B=local,**dense,mix=str(dict(types)))
    return exp,data
def prefix(keys,cost,cap):
    used=0;selected=set()
    for k in keys:
        if used+cost[k[0]]>cap:break
        selected.add(k);used+=cost[k[0]]
    return selected,used
def model(tag,events,obs,sz,fields,case):
    # Original names fixed for an attribution control. Practical layout uses the
    # existing ranked peer profile and a variable-size first-touch scratch tier.
    a=set(base) if case=='same_ids' else set()
    peer=set(bank) if case=='same_ids' else prefix(bank,sz,10*G)[0]
    lru=OrderedDict();used=0;cnt=Counter();seen=set()
    cap=32*G if case=='same_ids' else 40*G
    cycles=fast_cycles=0
    for i,groups in enumerate(events):
        if i==1:
            prompt_cold=cnt['cold'];cnt=Counter()
        for group in groups:
            pending=[]
            hot=other=miss=0
            for key,_ in group:
                b=sz[key[0]]
                if key in a:cnt['local']+=b;hot+=b
                elif key in peer:cnt['peer']+=b;other+=b
                elif key in lru:cnt['scratch']+=b;lru.move_to_end(key);hot+=b
                else:
                    miss+=b
                    cnt['cold']+=b
                    if key not in seen:cnt['first']+=b
                    pending.append(key)
                seen.add(key)
            if i:
                # Exact current-layer routing, ideal concurrent drives, no
                # cross-layer speculative reads. Omit dense reads and writes.
                assert hot+miss+other==6*sz[group[0][0][0]]
                cycles+=max(miss/359115000,hot/3.404e9,other/3.411e9)
                fast_cycles+=max(miss/986000000,hot/3.404e9,other/3.411e9)
            for key in pending:
                b=sz[key[0]]
                while used+b>cap:used-=lru.popitem(last=False)[1]
                lru[key]=b;used+=b
    gaps=len(events)-1
    assert sum(cnt[k] for k in ('cold','scratch','local','peer'))==gaps*fields['routed_step_B']
    cold=cnt['cold']/gaps+fields['engram_rows_B']+fields['embedding_row_B']
    local=(cnt['scratch']+cnt['local'])/gaps+fields['local_unpinned_dense_B']
    remote=cnt['peer']/gaps
    # Calibrate to each observed gap. Scale exposed cold waiting and remaining IO
    # separately. Peer storage partly overlapped, so include its burden in ratio.
    val=lambda k:float(obs['gap_'+k])
    io=val('io_s');wait=val('cold_wait_s');mat=val('gemv_s')
    fixed=1/val('tps')-io-mat
    cold_ratio=cold/val('source_B')
    hot_ratio=(local+remote+cnt['cold']/gaps)/(sum(val(k+'_B') for k in ('local_experts','scratch','peer_experts','dense_local_file','scratch_write')))
    def rate(f,u,m,miss_penalty=1):
        return 1/(fixed*f+(io-wait)*hot_ratio*u+wait*cold_ratio*u*miss_penalty+mat*m)
    bound=max(cycles/gaps,cold/359115000,local/3.404e9,remote/3.411e9)
    fast_bound=max(fast_cycles/gaps,cold/986000000,local/3.404e9,remote/3.411e9)
    return dict(variant=fields['variant'],prompt=tag,scenario=case,gaps=gaps,peer_ids=len(peer),local_ids=len(a),
          prompt_expert_source_GB=prompt_cold/1e9,end_scratch_ids=len(lru),peer_capacity_B=sum(sz[k[0]] for k in peer),checkpoint_MB=cold/1e6,
          compulsory_expert_MB=cnt['first']/gaps/1e6,local_internal_read_MB=local/1e6,peer_internal_read_MB=remote/1e6,
          scratch_write_MB=cnt['cold']/gaps/1e6,slow_tps=rate(1.15,1.30,1.65),central_tps=rate(1,1,1.10),
          optimistic_tps=rate(.8,.85,.8),storage_only_tps=1/bound,faster_drive_only_tps=1/fast_bound,
          stressed_tps=rate(1.15,1.3,1.65,1.5),external_free_tps=rate(1,1,1.1,0))
def emit(name,rows):
    with (here/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(rows)
if __name__=='__main__':
    check()
    base=inventory()
    bank=[divmod(int(k),384) for k in (DATA/'phase2'/'offline'/'bank56.txt').read_text().splitlines()]
    assert len(set(bank))==len(bank)==3196 and not set(bank)&set(base)
    cases={k:receipt('ready-'+k) for k in ('seed','lunar','geo')}
    sizes=[];rows=[]
    for key in sorted(d['metadata_shards']):
        sz,v=layout(key);sizes.append(v)
        for case in ('same_ids','available'):
            for tag,(events,obs) in cases.items():rows.append(model(tag,events,obs,sz,v,case))
    emit('traffic.csv',rows);emit('sizes.csv',sizes)
    pooled=[]
    for variant in (v['variant'] for v in sizes):
        group=[r for r in rows if r['variant']==variant and r['scenario']=='available']
        g=sum(r['gaps'] for r in group)
        assert g==202
        rates={k:g/sum(r['gaps']/r[k] for r in group) for k in group[0] if k.endswith('_tps')}
        pooled.append(dict(variant=variant,intervals=g,**rates))
    emit('scenarios.csv',pooled)
    print('PASS three archived native ledgers, six layouts, 36 conditional replays')
