"""离线验证模板、图像预处理及 CLI 日志解析。测试夹具不得写入性能报告。"""
from pathlib import Path
import tempfile
from unittest.mock import patch
from bench_delta import arguments
import json
import run
from run import ROOT, E, CASES, QUESTION, TEXT, prepare, encode, Tokenizer, digest, parse, save

# 不依赖当前终端中遗留的增量包变量。新测默认使用原版 main，旧图组合须可显式选择。
with patch.dict('os.environ', {}, clear=True):
    a=arguments([])
    assert (a.prefill,a.calls,a.io,a.settings)==(1,1,'swap',[(0,0,0)])
    a=arguments(['--prefill','19','--calls','1','--io','swap','--settings','30000,25000,0'])
    assert (a.prefill,a.calls,a.io,a.settings)==(19,1,'swap',[(30000,25000,0)])
    a=arguments(['--calls','19'])
    assert (a.prefill,a.calls,a.io)==(19,19,'copy')
    try:
        arguments(['--prefill','1','--calls','19'])
    except ValueError:
        pass
    else:
        raise AssertionError('应拒绝单图 Prefill 与历史 CPU 递归的组合')
print('PASS 8.16 CLI defaults and legacy graph options')

tok=Tokenizer.from_file(str(ROOT/'models/Qwen3.5-0.8B/tokenizer.json'))
with tempfile.TemporaryDirectory(dir=E/'runs') as td:
    d=Path(td)
    for name in ('dog','portrait'):
        prep=prepare(tok,QUESTION,E/'images'/f'{name}.jpg',4,d)
        assert prep['prompt_tokens']==98 and prep['image_tokens']==64
        assert (d/'prompt.ids').read_bytes()==(CASES/f'class_{name}.ids').read_bytes()
        assert digest(d/'image.rgb')==digest(CASES/f'{name}.rgb')
    assert encode(tok,TEXT,True)==list(map(int,(CASES/'image128.ids').read_text().split()))
    assert len(encode(tok,TEXT,False))==62
    for prompt,steps in [('<|image_pad|>',1),(' ',1),('abc',1024)]:
        try:
            prepare(tok,prompt,None,steps,d)
        except ValueError:
            continue
        raise AssertionError('应拒绝非法输入')
    # 若仅重建 cal4，纯文本要能找到其语言清单，且不得读取视觉包。
    # 用本地小文件模拟 38 张图，main 沿用实际发行版的哈希。
    fake=d/'only_cal4'
    td=fake/'device/text'
    td.mkdir(parents=True)
    (fake/'results').mkdir()
    paths=[td/f'test{i}.dla' for i in range(38)]
    for i,path in enumerate(paths):
        path.write_bytes(bytes([i]))
    (td/'main').symlink_to(E/'device/text/main')
    paths.append(td/'main')
    manifest=td/'SHA256SUMS.txt'
    manifest.write_text(''.join(f'{digest(path)}  {path.name}\n' for path in paths))
    index={'text':{'files':len(paths),'sha256':digest(manifest)}}
    (fake/'results/package-cal4.json').write_text(json.dumps(index))
    try:
        run.E=fake
        files,_=run.verify_package('off',1,'w4',fake)
        assert set(files)=={path.name for path in paths}
    finally:
        run.E=E
    # 保留旧日志中的 CLI 行格式，补入仅供单测的字段，禁止输出测试夹具为本次实测。
    src=ROOT/'artifacts/qwen3.5-dense/Fusion/bench/ctx128-0_tuned19.log'
    raw=src.read_text()
    try:
        parse(raw,'old','off',1,0)
    except ValueError:
        pass
    else:
        raise AssertionError('原始旧日志不能作为新版日志')
    head,body=raw.split('=========== Processing the 0-th input.')
    body,tail=body.split('[Average Performance')
    for mode in ('off','on'):
        on=mode=='on'
        init=head.replace('vision=off',f'vision={mode}').replace('context=1024',f'context=1024 vision_graphs={int(on)} vision_init_ms=0.0')
        line=f'Q35_VISION text_tokens={64 if on else 128} image_tokens={64 if on else 0} vision_calls={int(on)} vision_ms={int(on)*4} vision_usdk_ms={int(on)*2} rgb_read_ms={int(on)} patch_ms={int(on)} vision_preprocess_ms={int(on)*2} vision_inference_ms={int(on)*2} input_pixels={65536 if on else 0} request_first_ms=0 logical={80 if on else 136} cache=136\n'
        chunk='=========== Processing the 0-th input.'+body.replace('Hot swapping to 128t',line+'Hot swapping to 128t')
        data=init+chunk*4+'[Average Performance'+tail
        rows=parse(data,'fixture',mode,1,1)
        assert len(rows)==4 and [r['warmup'] for r in rows]==[True,False,False,False]
        assert rows[0]['pre_calls']==19 and rows[0]['dec_calls']==152
        assert rows[0]['vision_inference_ms']==rows[0]['vision_preprocess_ms']==int(on)*2
        save(rows,d/'fixture')
        assert json.loads((d/'fixture.json').read_text())['samples']==3
        for bad in (data.replace(f'input_pixels={65536 if on else 0}','input_pixels=1'),
                    data.replace('vision_usdk_ms=2','vision_usdk_ms=0').replace('vision_inference_ms=2','vision_inference_ms=0') if on else data.replace('vision_ms=0','vision_ms=1'),
                    data.replace('PowerHAL Free',''),data.replace('cache=136','cache=0'),
                    data.replace('pre_calls=19','pre_calls=18'),data.replace('vision_calls=1','vision_calls=2') if on else data.replace('image_tokens=0','image_tokens=1')):
            try:
                parse(bad,'fixture',mode,1,1)
            except ValueError:
                continue
            raise AssertionError('应拒绝异常记录')
print('PASS 2 RGB and ID pairs, same prompt 128/62, invalid inputs, cal4-only text manifest, OFF/ON parser fixtures, warmup and rejection checks')
