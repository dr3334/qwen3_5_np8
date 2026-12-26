"""分段 PTQ 与 NP8 静态形状导出。保留同一量化图的权重、尺度和零点。"""
import os, sys, json, argparse, subprocess, time, shutil, concurrent.futures
from pathlib import Path
import torch, numpy as np, mtk_converter
from . import __version__
from .utils.precision_config import PTQPrecisionConfig
from .utils import quantized_model_utils as qu
from .models.llm.modeling_qwen35 import REGISTRY

def specialize(graph,src,target):
    # 先完整核对拓扑和时间轴，再修改。8.13 多个投影可共用同一个 Reshape 常量。
    ops = graph.operators
    fc = [op for op in ops if op.type == 'FullyConnected']
    shapes = {op.inputs[1] for op in ops if op.type == 'Reshape' and len(op.inputs) == 2}
    dynamic = [t.shape.dims for t in graph.tensor_map.values() if not t.data.content]
    if not fc or not dynamic or src <= 0 or target <= 0:
        raise ValueError('缺少有效的投影、动态张量或目标长度')
    if any(len(d) not in (2, 3) or d[-2].dim_value != src for d in dynamic):
        raise ValueError('投影时间轴与原始长度不一致')
    if shapes:
        if len(shapes) != 1 or any(op.type == 'Reshape' and len(op.inputs) != 2 for op in ops):
            raise ValueError('预期一个共享的投影形状常量')
        key = next(iter(shapes))
        if key not in graph.tensor_map:
            raise ValueError('缺少投影形状常量')
        t = graph.tensor_map[key]
        if t.type != 3 or list(np.frombuffer(t.data.content, dtype=np.int32)) != [1, src, -1]:
            raise ValueError('投影 Reshape 形状与原始长度不一致')
        t.data.content = np.array([1, target, -1], dtype=np.int32).tobytes()
    else:
        # Converter 8.16.0 直接保留 [1,T,C]，没有额外的 Reshape。
        if (mtk_converter.__version__ != '8.16.0'
                or any(op.type == 'Reshape' for op in ops)
                or any('keep_dims' not in op.attr_map or not op.attr_map['keep_dims'].bool_val
                       or 'input_axis' not in op.attr_map or op.attr_map['input_axis'].int_val != -1
                       for op in fc)
                or any(len(d) != 3 or d[0].dim_value != 1 or d[2].dim_value <= 0 for d in dynamic)):
            raise ValueError('不支持的无 Reshape 投影，请核对版本、keep_dims 和输入轴')
    for dims in dynamic:
        dims[-2].dim_value = target

def run_ncc(tag):
    start=time.monotonic()
    ncc=Path(os.environ['NP8'])/'host/bin/ncc-tflite'
    env=dict(os.environ,LD_LIBRARY_PATH=str(ncc.parent.parent/'lib')+':'+os.getenv('LD_LIBRARY_PATH',''))
    options='--arch=mdla5.0 --opt=3 --opt-footprint --opt-aggressive --stable-linearize --gno=LTS --gno-exp --gno-non-4d-tiling --fc-to-conv --split-16a4w-conv-oc --mdla-int16-lut --l1-size-kb=3072 --num-mdla=2 --suppress-input --suppress-output --show-memory-summary --show-exec-plan --disallow-bridge'
    dst=Path('stage/'+tag+'.dla')
    with open('logs/'+tag+'.compile','w') as f:
        subprocess.run([ncc,*options.split(),'-d',str(dst)+'.tmp','fixed/'+tag+'.tflite'],env=env,stdout=f,stderr=f,check=True)
    Path(str(dst)+'.tmp').replace(dst)
    return dict(tag=tag,seconds=time.monotonic()-start,bytes=dst.stat().st_size)

def convert(model,name,keys,t,precision):
    start=time.monotonic()
    fc=model.module(name,keys)
    cal=np.load('cal/'+('head' if name.startswith('h') else name)+'.npy')
    if name.startswith('h'):
        cal=cal[::max(1,len(cal)//64)]
    cal=np.pad(cal,((0,(-len(cal))%t),(0,0))).reshape(-1,1,t,fc.in_features)
    x=torch.from_numpy(cal[0])
    torch.jit.trace(fc,x,check_trace=False).save('fc.pt')
    c=mtk_converter.PyTorchConverter.from_script_module_file('fc.pt',input_shapes=[list(x.shape)],
                                                             experimental_debug_tensor_names=True)
    c.quantize=True
    c.precision_proportion={PTQPrecisionConfig._resolve_to_converter_precision(precision):1.}
    c.prepend_input_quantize_ops=c.append_output_dequantize_ops=False
    c.use_per_output_channel_quantization=True
    c.calibration_data_gen=lambda:([v] for v in cal)
    c.convert_to_tflite(output_file='fc.tflite')
    g,n=qu.get_subgraph_from_quantized_model('fc.tflite',return_nrpmodel=True)
    # 分片独立校准会低估冷门词的峰值。统一留出 ±64 的 logits 动态范围。
    if name.startswith('h'):
        for tensor in g.tensor_map.values():
            if tensor.type==6 and not tensor.data.content and tensor!=g.tensor_map[g.inputs[0]]:
                qp=tensor.quant_param.linear
                scale=max(qp.scale_vals[0],64.0/32767)
                qp.scale_vals[0]=scale
                qp.min_vals[0]=-32768*scale
                qp.max_vals[0]=32767*scale
    def scale(key):
        a=g.tensor_map[key]
        assert a.type==6 and list(a.quant_param.linear.zero_point_vals)==[0]
        return a.quant_param.linear.scale_vals[0]
    info=[]
    for size in ([128,1] if t==128 else [t]):
        if size!=t:
            specialize(g,t,size)
        tag=f'{name}_{size}'
        qu.export_quantized_model(n,'fixed/'+tag+'.tflite',np_compat=8)
        info.append([tag,size,fc.in_features,fc.out_features,scale(g.inputs[0]),scale(g.outputs[0])])
    return dict(info=info,converter=mtk_converter.__version__,seconds=time.monotonic()-start,batches=len(cal),precision=precision)

def main():
    assert __version__=='3.4.2'
    ap=argparse.ArgumentParser()
    ap.add_argument('--vision',choices=['on','off'],required=True)
    ap.add_argument('--precision',default='asym4W_sym16A',choices=['sym8W_sym16A','asym4W_sym16A'])
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--refresh-head',action='store_true')
    ap.add_argument('--batch',type=int,help='分批处理，批次从 0 开始，每批 24 组投影')
    args=ap.parse_args()
    root=Path(os.environ['M'])
    from .utils.utils import get_normalized_config,resolve_llm_class,resolve_tail_class
    cfg=get_normalized_config(json.loads((root/'config.json').read_bytes()),'llm',verbose=False)
    print('SDK',type(cfg),resolve_llm_class(cfg),resolve_tail_class(None,cfg)[1])
    model=REGISTRY[cfg.model_type](root,args.vision=='on')
    assert model.c['layer_types']==cfg.layer_types
    out=Path('stage')
    Path('fixed').mkdir(exist_ok=True)
    torch.set_num_threads(3)
    if args.batch in (None,0):
        model.assets(out)
    plans=list(model.projections())
    tasks=[]
    rows=[]
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for i,(name,keys,t) in enumerate(plans):
            if args.batch is not None and i//24!=args.batch:
                continue
            redo=args.refresh_head and name.startswith('h')
            meta=Path(f'fixed/{name}.json')
            reuse=args.resume and not redo and meta.is_file()
            if reuse:
                r=json.loads(meta.read_bytes())
                if r['precision']!=args.precision or r.get('converter')!=mtk_converter.__version__:
                    raise ValueError(f'{meta} 版本或精度不同，请在独立目录重建')
            else:
                r=convert(model,name,keys,t,args.precision)
                meta.write_text(json.dumps(r))
            print('PTQ',name,r,flush=True)
            for row in r['info']:
                rows.append(row)
                # 不复用缺少版本记录、早于本次定形或尚未写完的 DLA。
                fixed=Path('fixed')/(row[0]+'.tflite')
                dla=out/(row[0]+'.dla')
                if not fixed.is_file() or not fixed.stat().st_size:
                    raise ValueError(f'{fixed} 不完整，请在独立目录重建')
                if (not reuse or not dla.is_file() or not dla.stat().st_size
                        or dla.stat().st_mtime_ns < max(fixed.stat().st_mtime_ns,meta.stat().st_mtime_ns)):
                    tasks.append(pool.submit(run_ncc,row[0]))
            if tasks and tasks[0].done():
                tasks[0].result()
    result=[task.result() for task in tasks]
    print('compiled',len(result))
    path=Path('logs/compile_times.json')
    times={}
    if path.exists() and (args.resume or args.batch is not None):
        times={r['tag']:r for r in json.loads(path.read_bytes())}
    times.update({r['tag']:r for r in result})
    path.write_text(json.dumps(list(times.values()),indent=2))
    if args.batch is not None:
        Path(f'logs/keys_{args.batch}.json').write_text(json.dumps(sorted(model.loaded)))
        if args.batch<(len(plans)-1)//24:return
        rows=[]
        for name,_,_ in plans:
            meta=json.loads(Path(f'fixed/{name}.json').read_bytes())
            if meta['precision']!=args.precision or meta.get('converter')!=mtk_converter.__version__:
                raise ValueError(f'{name} 的投影批次与当前转换器或精度不符')
            rows.extend(meta['info'])
        for i in range(args.batch+1):
            model.loaded.update(json.loads(Path(f'logs/keys_{i}.json').read_bytes()))
    assert all((out/(row[0]+'.dla')).stat().st_size>0 for row in rows)
    (out/'graphs').write_text(''.join(' '.join(map(str,row))+'\n' for row in rows))
    Path('logs/load_'+args.vision+'.json').write_text(json.dumps(sorted(model.loaded),indent=2))
    print('success',len(rows),len(result))
