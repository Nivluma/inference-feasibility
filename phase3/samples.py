"""Optional HTTPS proof of range, identity and payload. No execution or retained weights."""
import json,hashlib,struct,math,subprocess,tempfile
from inventory import out,repo,rev,parse,fetch
def main():
    d=json.loads((out/'headers.json').read_text())
    merge=json.loads(fetch(f'https://huggingface.co/{repo}/raw/{rev}/cards/merge.json',30000))
    stock=merge['base'];parent=merge['revision']
    assert stock=='AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF' and parent=='b2a70d8f89091a067b597504f0c937904c83813a'
    md=json.loads(fetch(f'https://huggingface.co/api/models/{stock}/revision/{parent}?blobs=true',500000))
    files={x['rfilename']:x for x in md['siblings']}
    result=dict(parent=parent,revision=rev,shards=[],samples=[],changed_sites=sum(i['base']!=i['merged'] for i in merge['tensor_sha256'].values()))
    def get(url,p,b):
        assert 0<=p and 0<b<=8192
        with tempfile.TemporaryDirectory() as tmp:
            path=tmp+'/row'
            h=subprocess.check_output(['curl','-fsSL','--max-time','25','--max-filesize',str(b),'-r',f'{p}-{p+b-1}','-o',path,'-w','%{http_code} %{header_json}',url],text=True)
            assert h.startswith('206 ') and json.loads(h[4:])['content-range'][0].startswith(f'bytes {p}-{p+b-1}/')
            with open(path,'rb') as f:return f.read()
    selected={'blk.0.ffn_gate_exps.weight':(84,256),'blk.8.ffn_down_exps.weight':(110,256),
              'blk.23.ffn_down_exps.weight':(144,256),'blk.0.attn_output_b.weight':(176,256),
              'blk.14.engram_kv.weight':(176,256),'blk.39.ffn_down_shexp.weight':(176,256),
              'per_layer_token_embd.weight':(18,32)}
    for file,sha in d['files'].items():
        if '-Fast-' not in file:continue
        target='Q2_K-Fast/'+file
        row=files[target];f=d['unique'][sha]
        assert row['size']==f['size']
        data=dict(name=file,same_sha256=sha==row['lfs']['sha256'],base_sha256=row['lfs']['sha256'])
        result['shards'].append(data)
        source=f'https://huggingface.co/{stock}/resolve/{parent}/{target}'
        if not data['same_sha256']:
            meta,ts,start=parse(fetch(source,32768,True))
            assert start==f['start'] and [t[:4] for t in f['tensors']]==ts
        for n,s,q,o,size in f['tensors']:
            if n not in selected:continue
            block,k=selected[n];b=s[0]//k*block
            rows=[s[1]//2]
            if n.endswith('engram_kv.weight'):rows.append(23040)
            for row_id in rows:
                p=f['start']+o+row_id*b
                a=get(source,p,b)
                c=get(f'https://huggingface.co/{repo}/resolve/{rev}/{file}',p,b)
                assert len(a)==len(c)==b
                # Check one scale per block. K2/K3 place the global scale at the tail.
                pos={'Q2_K':80,'Q3_K':108}.get(q,0)
                assert all(math.isfinite(struct.unpack_from('<e',c,x+pos)[0]) for x in range(0,b,block))
                result['samples'].append(dict(tensor=n,row=row_id,format=q,offset=p,bytes=b,base=hashlib.sha256(a).hexdigest(),
                    edited=hashlib.sha256(c).hexdigest(),different_bytes=sum(x!=y for x,y in zip(a,c))))
                print(n,q,b,result['samples'][-1]['different_bytes'],flush=True)
    assert len(result['samples'])==len(selected)+1
    (out/'samples.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
