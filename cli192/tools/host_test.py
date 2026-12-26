"""C++ runtime + SDK PyInterpreter，使用真实 W4 图和 FP16 KV 接口。"""
import ctypes as c, functools, traceback, sys,time
from mtk_llm_sdk.q35_fusion import *
from mtk_converter.python.py_interpreter import PyInterpreter
root=Path.cwd()
os.chdir('stage')
src=Path(os.environ['O']).parent/'CLI192'
prior=json.loads((src/'prior.json').read_text())['ids']
tokens=np.loadtxt(src/'test.ids',dtype=np.int32)
lib=c.CDLL(str(root/'build/host.so'))
cb=c.CFUNCTYPE(c.c_int,c.c_char_p,c.POINTER(c.c_void_p),c.POINTER(c.c_void_p))
@functools.lru_cache(None)
def load(tag):
    f=root/f'fixed/{tag}.tflite'
    if not f.is_file():f=base/f'fixed/{tag}.tflite'
    g,n=read(f)
    interp=PyInterpreter(n)
    return interp,[(dims(g,k),g.tensor_map[k].type) for k in g.inputs]
def buf(p,shape):
    return np.ctypeslib.as_array((c.c_int16*int(np.prod(shape))).from_address(p)).reshape(shape)
count=0
@cb
def callback(name,a,z):
    global count
    try:
        tag=name.decode()
        count+=1
        if count%25==1:print('call',count,tag,flush=True)
        f,shapes=load(tag)
        args=[buf(a[i],s) if ty==6 else buf(a[i],s).view('float16').astype('float32') for i,(s,ty) in enumerate(shapes)]
        for i,x in enumerate(f.run(args)):
            if x.dtype!=np.int16:
                assert np.isfinite(x).all() and abs(x).max()<65504
                buf(z[i],x.shape).view('float16')[:]=x
            else:
                assert x.dtype==np.int16
                buf(z[i],x.shape)[:]=x
        return 0
    except BaseException:
        traceback.print_exc()
        return 1
lib.setup(callback)
def step(tok,t,last=True):
    x=np.ascontiguousarray(tok,dtype=np.int32)
    y=np.zeros(248320,'int16')
    lib.step(c.c_void_p(x.ctypes.data),len(x),t,int(last),c.c_void_p(y.ctypes.data))
    return y
def run(ids,steps):
    t0=count
    lib.restart(len(ids))
    p=0
    while p<len(ids):
        n=(len(ids)-p)%128 or 128
        y=step(ids[p:p+n],128,p+n>=len(ids))
        p+=n
    gen=[int(y[:248070].argmax())]
    logits=[y]
    for _ in range(steps):
        y=step([gen[-1]],1)
        gen.append(int(y[:248070].argmax()))
        logits.append(y)
    print('tokens',len(ids),'generated',gen,'calls',count-t0,flush=True)
    return dict(length=len(ids),generated=gen,calls=count-t0,sha256=hashlib.sha256(np.stack(logits).tobytes()).hexdigest())
a=run(tokens,8)
b=run(tokens,8)
assert a==b
rows=[a,b,run(np.resize(tokens,131),2)]
if '--boundary' in sys.argv:rows.append(run(np.resize(tokens,1016),8))
lib.restart(0)
(root/'logs/host.json').write_text(json.dumps(dict(trials=rows,prior_ids=prior,match=sum(x==y for x,y in zip(a['generated'],prior))),indent=2))
