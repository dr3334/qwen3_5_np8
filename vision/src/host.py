"""在 Linux 上用 SDK 3.4.2 解释器执行融合图及 C++ 运行时，不模拟真机性能。"""
import ctypes as c, functools, traceback, os, json, sys, hashlib, time, argparse
from pathlib import Path
from mtk_llm_sdk.q35_fusion import read, dims
from mtk_llm_sdk import __version__
from mtk_converter.python.py_interpreter import PyInterpreter
import numpy as np
a=argparse.ArgumentParser()
a.add_argument('--mode',choices=['smoke','extended','off','request','teacher'],default='smoke')
a.add_argument('--profile',choices=['1','4','14'],default='1')
a.add_argument('--ids',type=Path)
a.add_argument('--rgb',type=Path)
a.add_argument('--steps',type=int,default=8)
a.add_argument('--prefill-calls',type=int,choices=[1,19],default=19)
a.add_argument('--decode-calls',type=int,choices=[19,18,6,3,2,1],default=19)
a.add_argument('--force-ids',type=Path,help='相同历史回放，不用于测速')
a.add_argument('--save-logits',action='store_true')
a.add_argument('--out',type=Path)
a.add_argument('--lengths',type=int,nargs='+',default=[151,1016,129,196,197,897])
args=a.parse_args()
assert __version__=='3.4.2'
root=Path.cwd()
b=Path(os.environ['B'])
base=b/'fusion192/tuned19'
out=root/'logs'
dest=args.out.resolve() if args.out else out/f'host_{args.mode}_{args.profile}.json'
if args.ids:args.ids=args.ids.resolve()
if args.rgb:args.rgb=args.rgb.resolve()
if args.force_ids:args.force_ids=args.force_ids.resolve()
os.chdir('stage')
lib=c.CDLL(str(root/'build/host.so'))
cb=c.CFUNCTYPE(c.c_int,c.c_char_p,c.POINTER(c.c_void_p),c.POINTER(c.c_void_p))
@functools.lru_cache(None)
def load(tag):
    f=(root if tag.startswith('v') or 'r' in tag or tag=='l0p18_128' else base)/f'fixed/{tag}.tflite'
    g,n=read(f)
    def shapes(keys):return [(dims(g,k),g.tensor_map[k].type) for k in keys]
    return PyInterpreter(n),shapes(g.inputs),shapes(g.outputs)
def buf(p,shape):
    return np.ctypeslib.as_array((c.c_int16*int(np.prod(shape))).from_address(p)).reshape(shape)
count=0
vision_count=0
@cb
def callback(name,a,z):
    global count,vision_count
    try:
        tag=name.decode()
        count+=1
        if tag.startswith('v'):vision_count+=1
        f,shapes,outputs=load(tag)
        inputs=[buf(a[i],s) if ty==6 else buf(a[i],s).view('float16').astype('float32') for i,(s,ty) in enumerate(shapes)]
        if tag=='l0p18_128':
            # 主机解释器接收逻辑形状，跳过板端 DMA 每行三个对齐值。
            inputs[53]=buf(a[53],[1,128,4]).view('float16')[:,:,:1].astype('float32')
        ans=f.run(inputs)
        assert len(ans)==len(outputs)
        for i,x in enumerate(ans):
            s,ty=outputs[i]
            assert list(x.shape)==s
            if ty==6:
                assert x.dtype==np.int16
                buf(z[i],s)[:]=x
            else:
                assert ty==2 and np.isfinite(x).all() and abs(x).max()<65504, (tag,i,ty,x.shape,np.nanmin(x),np.nanmax(x),int((~np.isfinite(x)).sum()))
                buf(z[i],s).view('float16')[:]=x
        return 0
    except BaseException:
        traceback.print_exc()
        return 1
def step(tok,t,last=True):
    x=np.ascontiguousarray(tok,dtype=np.int32)
    y=np.zeros(248320,'int16')
    lib.step(c.c_void_p(x.ctypes.data),len(x),t,int(last),c.c_void_p(y.ctypes.data))
    return y
def cosine(x,y):
    x=x.flatten().astype(np.float64);y=y.flatten().astype(np.float64)
    return float((x@y)/(np.linalg.norm(x)*np.linalg.norm(y)))
def setup(on):
    os.environ['Q35_VISION']='on' if on else 'off'
    for key in ['Q35_IMAGE','Q35_IMAGE_LIST','Q35_DUMP_VIS','Q35_DUMP_LOGITS']:
        os.environ.pop(key,None)
    if on:os.environ['Q35_IMAGE']='deferred.rgb'
    os.environ['Q35_VISION_MANIFEST']='vision'+('' if args.profile=='1' else args.profile)+'.graphs'
    lib.setup(callback)
rows=[]
def run(case,ids,rgb,steps,source=None,force=None):
    print('START',case,len(ids),steps,flush=True)
    start=count
    v=vision_count
    assert len(ids)+steps<=1024 and min(ids)>=0 and max(ids)<248070
    if rgb:
        os.environ['Q35_IMAGE']=str(rgb)
        os.environ['Q35_DUMP_VIS']=str(out/(case+'.vis'))
    lib.restart(len(ids))
    p=0
    chunks=[]
    while p<len(ids):
        n=(len(ids)-p)%128 or 128
        y=step(ids[p:p+n],128,p+n>=len(ids))
        p+=n;chunks.append(n)
        assert lib.current_length()==p
    image_tokens=64 if rgb else 0
    assert lib.logical_position()==len(ids)-(56 if rgb else 0) and lib.image_count()==image_tokens
    gen=[int(y[:248070].argmax())]
    logits=[y]
    for j in range(steps):
        if force is None and gen[-1] in (248044,248046):break
        y=step([int(force[j]) if force is not None else gen[-1]],1)
        gen.append(int(y[:248070].argmax()))
        if args.save_logits: print('Step', j+1, gen[-1],flush=True)
        logits.append(y)
    dec=len(logits)-1
    assert lib.current_length()==len(ids)+dec and lib.logical_position()==len(ids)+dec-(56 if rgb else 0)
    assert vision_count-v==(int(args.profile) if rgb else 0)
    assert count-start-(vision_count-v)==args.prefill_calls*len(chunks)+args.decode_calls*dec
    if args.save_logits: np.save(out/(case+'.logits.npy'),np.stack(logits))
    row=dict(case=case,backend='host SDK PyInterpreter + C++',prompt=len(ids),text=len(ids)-image_tokens,image=image_tokens,generated=gen,chunks=chunks,decode=dec,vision_calls=vision_count-v,prefill_calls=args.prefill_calls*len(chunks),decode_calls=args.decode_calls*dec,cache=lib.current_length(),logical=lib.logical_position(),sha256=hashlib.sha256(np.stack(logits).tobytes()).hexdigest())
    if source:
        vis=np.fromfile(out/(case+'.vis'),np.float32)
        row['embedding_cosine']=cosine(vis,np.fromfile(b/f'ref_{source}.vis',np.float32))
        row['embedding_sha256']=hashlib.sha256(vis.tobytes()).hexdigest()
    if force is not None:
        row['reference_ids']=list(map(int,force))
        if not args.force_ids:
            row['logit_cosine']=[cosine(x[:248070],np.fromfile(b/f'ref_{case}.{i}',np.float32)[:248070]) for i,x in enumerate(logits)]
        row['top1_match']=sum(int(s==k) for s,k in zip(force,gen))
    print('OK',json.dumps(row),flush=True)
    rows.append(row);dest.write_text(json.dumps(rows,indent=2))
    return row
def read_ids(path):
    return [int(v) for v in path.read_text().strip().split()]
def sample(name,steps=8,teacher=False):
    rgb=b/f'stage/{name}.rgb'
    forced=read_ids(b/f'stage/{name}.force') if teacher else None
    return run(name,read_ids(b/f'stage/{name}.ids'),rgb if rgb.exists() else None,len(forced)-1 if teacher else steps,name if rgb.exists() else None,forced)
if args.mode=='request':
    setup(bool(args.rgb))
    forced=read_ids(args.force_ids) if args.force_ids else None
    assert forced is None or len(forced)==args.steps+1
    run('request',read_ids(args.ids),args.rgb,args.steps,force=forced)
elif args.mode=='off':
    setup(False)
    x=run('text128',read_ids(Path('test.ids')),None,8)
    baseline=json.loads((base/'logs/host.json').read_text())['trials'][0]
    assert x['sha256']==baseline['sha256']
    print('OFF baseline all logits byte-identical',flush=True)
elif args.mode=='teacher':
    setup(True)
    for case in ['class_dog','class_portrait','dog','portrait','image128']:sample(case,teacher=True)
elif args.mode=='extended':
    setup(True)
    ids=read_ids(b/'stage/image128.ids')
    for n in args.lengths:
        assert 128<=n<=1023
        tok=ids[:70]+[5020]*(n-128)+ids[70:]
        run('boundary'+str(n),tok,b/'stage/image128.rgb',8 if n==1016 else 1,'dog')
else:
    setup(True)
    first=sample('class_dog',4)
    second=sample('class_portrait',4)
    again=sample('class_dog',4)
    assert first==again and first['sha256']!=second['sha256']
    print('RESET and two-image differentiation passed',flush=True)
    sample('image128',8)
lib.close_session()
print('COMPLETE',args.mode,flush=True)
