"""Bounded GGUF directory reader. Only the 5.8 MB metadata shard is read in full."""
import collections, hashlib, json, pathlib, struct, subprocess, tempfile
repo="AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF"
rev="e16033bb865f15aa492b7ab4a8d97c23ed5d88a3"
out=pathlib.Path(__file__).resolve().parent
names={0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',29:'IQ1_M',30:'BF16',39:'MXFP4'}
def parse(buf):
    p=4
    def take(k):
        nonlocal p
        v=struct.unpack_from('<'+k,buf,p)[0];p+=struct.calcsize('<'+k);return v
    def string():
        nonlocal p
        n=take('Q');p+=n
        if p>len(buf): raise ValueError(('short',p))
        return buf[p-n:p].decode()
    def value(k):
        nonlocal p
        if k==8:return string()
        if k!=9:return take('BbHhIif?xxQqd'[k])
        typ,n=take('I'),take('Q')
        if n<=256:return [value(typ) for _ in range(n)]
        start=p
        if typ==8:
            for _ in range(n):
                a=take('Q'); p+=a
        else:p+=n*struct.calcsize('<'+'BbHhIif?xxQqd'[typ])
        if p>len(buf):raise ValueError(('short',p))
        return dict(length=n,digest=hashlib.sha256(buf[start:p]).hexdigest())
    assert buf[:4]==b'GGUF' and take('I')==3
    nt,nk=take('Q'),take('Q')
    meta={}
    for _ in range(nk):
        k=string(); v=value(take('I'))
        if not isinstance(v,str) or len(v)<300:meta[k]=v
    tensors=[]
    for _ in range(nt):
        key=string();shape=[take('Q') for _ in range(take('I'))]; typ=take('I')
        tensors.append([key,shape,names.get(typ,str(typ)),take('Q')])
    return meta,tensors,(p+31)//32*32
def fetch(url,limit,byte_range=False):
    with tempfile.TemporaryDirectory() as d:
        file=pathlib.Path(d)/'response'
        cmd=['curl','-fsSL','--max-time','35','--max-filesize',str(limit),'-o',str(file),'-w','%{http_code} %{header_json}']
        if byte_range:cmd+=['-r',f'0-{limit-1}']
        ans=subprocess.check_output(cmd+[url],text=True)
        if byte_range: assert ans[:3]=='206' and json.loads(ans[4:])['content-range'][0].startswith(f'bytes 0-{limit-1}/')
        return file.read_bytes()
def main():
    api=json.loads(fetch(f'https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true',500000))
    assert api['sha']==rev
    existing={x['rfilename']:x for x in api['siblings']}
    data={};seen={};total=0;firsts={}
    for key,x in existing.items():
        if '/' in key or not key.endswith('.gguf') or 'mmproj' in key:continue
        size=x['size'];sha=x['lfs']['sha256']
        if '00001-of' in key:
            firsts[key]=dict(size=size,sha256=sha)
            if 'Fast' not in key:continue
        if 'Fast' in key:assert sha==existing['Q2_K-Fast/'+key]['lfs']['sha256']
        if sha not in seen:
            first='00001-of' in key
            limit=size if first else (6200000 if 'DSpark' in key else 32768)
            assert limit<=6200000 and total+limit<=14000000
            print(key,limit,flush=True)
            buf=fetch(f'https://huggingface.co/{repo}/resolve/{rev}/{key}',limit,True)
            total+=len(buf)
            if first:assert hashlib.sha256(buf).hexdigest()==sha
            meta,ts,start=parse(buf)
            for i,t in enumerate(ts):
                stop=ts[i+1][3] if i+1<len(ts) else size-start
                t.append(stop-t[3])
            seen[sha]=dict(size=size,meta=meta,tensors=ts,start=start,read=len(buf),prefix_sha256=hashlib.sha256(buf).hexdigest())
        data[key]=sha
    (out/'headers.json').write_text(json.dumps(dict(repo=repo,revision=rev,bytes_read=total,metadata_shards=firsts,files=data,unique=seen),indent=1)+'\n')
    print('Total',total)
if __name__=='__main__':main()
