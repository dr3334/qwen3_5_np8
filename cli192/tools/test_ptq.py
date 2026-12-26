"""2048c 验收和板测恢复的反例。只读已有清单，破坏性样本在内存或独立临时目录生成。"""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import csv
import os
import shutil
import sys
import unittest

import verify_ptq as verify
import recover_board as recovery
import ptq_teacher
import recalibrate
import score_ptq
from experiment import locations
from ptq_registry import validate, registry, MODEL, groups
from shared_np8 import digest
from stream_job import read
from runs import metadata


PAIR='hessian128-2048'


class Registry(unittest.TestCase):
    def setUp(self):
        self.e,self.index=registry()
        self.s=groups(self.e)['hessian2048']

    def test_paired_batch(self):
        from ptq_registry import dataset, parse_count, TAGS
        e,index,items=dataset(PAIR)
        self.assertEqual(list(items),['control-32',PAIR])
        self.assertEqual(len(e['runs']),26)
        self.assertEqual(len(TAGS),5)
        self.assertEqual(index['labels'],511)
        self.assertNotIn('fixed',index)
        self.assertNotIn('forced',items[PAIR])
        self.assertEqual(self.s['device'],items['control-32']['device'])
        self.assertNotEqual(self.s['board'],items['control-32']['board'])
        self.assertNotEqual(self.s['device'],items[PAIR]['device'])
        for item in ('2107/2626','2427/2426','1',''):
            with self.assertRaises(ValueError):
                parse_count(item,2426)

    def test_reject_wrong_index(self):
        from ptq_registry import BASE, PAIRS, evidence_file, pair_data
        doc=read(BASE/evidence_file(PAIR))
        index=read(BASE/PAIRS/(PAIR+'.json'))
        for key,value in [('kind','lfm-context'),('manifest_sha256','0'*64)]:
            bad=deepcopy(index)
            bad['runs'][doc['实验']['board128']][key]=value
            with self.assertRaisesRegex(ValueError,'board128'):
                pair_data(PAIR,index=bad)
        with self.assertRaisesRegex(ValueError,'证据指纹'):
            pair_data(PAIR,index=dict(index,evidence_sha256='f'*64))
        bad=deepcopy(index)
        bad['controls']['files']['story128.ids']='f'*64
        with self.assertRaisesRegex(ValueError,'输入指纹'):
            pair_data(PAIR,index=bad)

    def test_fp32_rounds(self):
        import bench_fp32
        import json
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            (p/'story128.ids').write_text('1 '*128)
            (p/'env.json').write_text(json.dumps(dict(dtype='float32',threads=5,load_ms=25)))
            h=digest(p/'story128.ids')
            build=dict(run='demo',registered_weights={},artifacts={'device/story128.ids':h})
            meta=dict(kind='lfm-fp32-timing',backend='WSL CPU',precision='FP32',input_sha256=h,
                      registered_weights={},build_run='demo',rounds=1)
            rows=[dict(run=name,prompt_tokens=128,decode_steps=1,prefill_ms=t,prefill_tps=128000/t,
                       first_id_ms=t+1,first_step_ms=1,decode_ms=5,decode_tps=200) for name,t in
                  [('warm',400),('timed-01',50)]]
            outputs=[dict(run=r['run'],ids=[1,7]) for r in rows]
            def save():
                (p/'tokens.jsonl').write_text('\n'.join(map(json.dumps,outputs)))
                with (p/'samples.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=rows[0])
                    w.writeheader()
                    w.writerows(rows)
            save()
            (p/'summary.json').write_text(json.dumps(bench_fp32.summarize(rows)))
            self.assertEqual(bench_fp32.replay(p,meta,build)[0]['timing']['prefill_ms'],50)
            for change in [dict(rounds=2),dict(build_run='wrong'),dict(input_sha256='e'*64)]:
                with self.assertRaises(ValueError):
                    bench_fp32.replay(p,dict(meta,**change),build)
            for key,val in [('decode_steps',2),('decode_ms','nan'),('decode_tps',201),('run','warm')]:
                prev=rows[-1][key]
                rows[-1][key]=val
                save()
                with self.assertRaises(ValueError):
                    bench_fp32.replay(p,meta,build)
                rows[-1][key]=prev
            outputs[1]['ids']=[1,2]
            save()
            with self.assertRaisesRegex(ValueError,'序列'):
                bench_fp32.replay(p,meta,build)

    def test_host_prefix_branch(self):
        from ptq_host import HostGraphs
        # 读入时历史为空。第一个输出一致，第二个输出分叉，之后各自写回自己的缓存。
        class Tiny(HostGraphs):
            capacity=2048
            shapes=[(1,)]

            def step(self,cache,seen,ids,t):
                if t==128:
                    return 12
                cache[0][0]+=ids[0]
                return int(cache[0][0])

        pred=Tiny.__new__(Tiny).predict([1,2],[12,10,22,7],4)
        self.assertEqual(pred['forced'],[12,12,22,44])
        self.assertEqual(pred['ids'],[12,12,24,48])

    def test_host_padding_and_states(self):
        import numpy as np
        from ptq_host import HostGraphs
        x=HostGraphs.__new__(HostGraphs)
        x.capacity=8
        x.rope=np.zeros((8,2,64),np.int16)
        x.emb=np.zeros((4,1024),np.int16)
        def infer(inputs):
            self.assertEqual(inputs[2].ravel().tolist(),[-32768]*6+[0]*2)
            self.assertEqual(inputs[3].reshape(-1)[128*64+2],32767)
            self.assertTrue(np.all(inputs[1][:,:,3:]==-32768))
            out=np.zeros((1,27),np.int32)
            out[0,0],out[0,2]=1,10
            return [out]+[np.arange(128,dtype=np.int16).reshape(1,1,-1,1)]*28
        x.models={128:SimpleNamespace(run=infer)}
        state=[np.full((1,1,n,1),-1,np.int16) for n in [2,8]*14]
        self.assertEqual(x.step(state,2,[1,2,3],128),2487)
        self.assertEqual(state[0].ravel().tolist(),[1,2])
        self.assertEqual(state[1].ravel().tolist(),[-1]*5+[0,1,2])

    def test_hash_mismatch(self):
        self.e['runs'][self.e['comparison']]['manifest_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'指纹'):
            validate(self.e,self.index)

    def test_denominator(self):
        self.e['results']['mix32_hessian']['解码总数']=2626
        with self.assertRaisesRegex(ValueError,'2426'):
            validate(self.e,self.index)

    def test_wrong_score(self):
        self.e['results']['mix32_hessian']['答对']=106
        with self.assertRaisesRegex(ValueError,'统计范围'):
            validate(self.e,self.index)

    def test_wrong_role_or_empty(self):
        for val in (self.s['teacher'],'',None,self.s['board']):
            e=deepcopy(self.e)
            e['source_runs']['mix32_hessian']['forced']=val
            with self.assertRaises(ValueError):
                validate(e,self.index)

    def test_no_mixed_builds(self):
        m=dict(build_run='a',package_sha256='123',board='t',serial='s',cpu='f0',
               powerhal_ms=[30000,25000],versions={},cache=2048)
        for key in ('build_run','package_sha256','serial','cache','powerhal_ms'):
            with self.assertRaises(ValueError):
                score_ptq.same_device(dict(m,**{key:None}),m)

    def test_no_implicit_device(self):
        with patch.object(verify.bench_context,'run') as board:
            with self.assertRaises(ValueError):
                verify.live('ptq2048','TITAN1_REFERENCE')
            board.assert_not_called()

    def test_calibration_copy(self):
        with TemporaryDirectory() as tmp:
            source=Path(tmp)/'calib'
            source.mkdir()
            batch=source/'batch.npz'
            batch.write_bytes(b'calibration')
            expected=recalibrate.calibration_hashes(source)
            dest=Path(tmp)/'copy'
            with patch.object(recalibrate,'snapshot',return_value=dict(drive_free_bytes=1,wsl_free_bytes=4096)):
                with self.assertRaisesRegex(ValueError,'空间不足'):
                    recalibrate.copy_calibration(source,dest,expected)
            self.assertFalse(dest.exists())
            recalibrate.copy_calibration(source,dest,expected)
            self.assertFalse(batch.samefile(dest/batch.name))
            with self.assertRaisesRegex(ValueError,'独立'):
                recalibrate.copy_calibration(source,dest,expected)
            batch.write_bytes(b'changed')
            other=Path(tmp)/'other'
            with self.assertRaisesRegex(ValueError,'指纹'):
                recalibrate.copy_calibration(source,other,expected)
            batch.unlink()
            batch.symlink_to(dest/batch.name)
            with self.assertRaisesRegex(ValueError,'非常规'):
                recalibrate.copy_calibration(source,other,expected)
            self.assertFalse(other.exists())

    def test_replay_tables(self):
        # 输入取已登记的原始报告，仅验证表格输出和时间口径。
        h=self.e['results']['mix32_hessian']
        timing={k:1 for k in ('init_ms','prefill_ms','first_id_ms','first_output_ms','switch_ms','decode_ms')}
        timing.update(rounds=10,tokens=1280,steps=1280,prefill_tps=h['读入每秒'],decode_tps=h['生成每秒'])
        item=dict(quality=h,timing=timing,sources=self.s,teacher={'decode':dict(top1=h['解码相同'])})
        report=dict(mode='offline',reference=self.e['results']['fp32'],groups={'hessian2048':item},
                    natural_reference='original',verified_manifests={},artifacts=0,comparison=self.e['comparison'])
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'result.json'
            verify.tables(path,report)
            with path.with_suffix('.csv').open(encoding='utf-8-sig',newline='') as f:
                fp32,row=csv.DictReader(f)
            self.assertEqual(fp32['生成片段/秒'],'')
            self.assertEqual(row['原文编号'],self.s['natural'])
            self.assertEqual(int(row['解码相同/2426']),2107)
            self.assertIn('离线复算',path.with_suffix('.md').read_text())
            with self.assertRaises(FileExistsError):
                verify.tables(path,report)

    def test_capture_gate(self):
        root=Path('/not-used')
        m=dict(kind='lfm-teacher',state='failed',remote='sample',device_exit_codes={'teacher.log':0})
        with self.assertRaisesRegex(ValueError,'阶段未完成'):
            recovery.eligible(root,m)
        m['stages']=dict(captured=dict(logs=['teacher.log']),cleaned=dict(remote='sample'))
        recovery.eligible(root,m)
        for mode in ('passed','running','queued'):
            with self.assertRaises(ValueError):
                recovery.eligible(root,dict(m,state=mode))

    def test_scores_from_steps(self):
        counts={'prefill':{'n':200,'top1':143},'decode':{'n':2426,'top1':2107},'all':{'n':2626,'top1':2250}}
        row=self.e['results']['mix32_hessian']
        verify.check_counts(counts,row)
        for field in ('prefill','decode','all'):
            bad=deepcopy(counts)
            bad[field]['n']-=1
            with self.assertRaises(ValueError):
                verify.check_counts(bad,row)


class ArchivedCapture(unittest.TestCase):
    """仅显式集成回归才读取真机日志，不依赖 ADB。"""
    @classmethod
    def setUpClass(cls):
        cls.fixture=read(recovery.FIXTURE)
        cls.folder,cls.m=metadata(MODEL,cls.fixture['run'],'lfm-teacher',states=('failed',),
                                  pin=cls.fixture['manifest_sha256'])
        cls.repeat,_=metadata(MODEL,cls.fixture['repeat'],'lfm-teacher')
        cls.build=read(locations(MODEL,cls.m['build_run'])[0]/'build.json')
        cls.ref,_=metadata(MODEL,cls.m['reference'],'lfm-reference')
        cls.free,cls.b=metadata(MODEL,cls.m['board_run'],'lfm-board-context')

    def analyze(self,path):
        return ptq_teacher.analyze(path,self.m,verified_inputs=(self.ref,self.free,self.b))

    def test_recovered_positions(self):
        recovery.eligible(self.folder,self.m)
        recovery.device_proof(self.folder,self.m,self.build)
        with TemporaryDirectory() as tmp:
            rows,s=self.analyze(self.folder)
            csv=Path(tmp)/'positions.csv'
            recovery.write_rows(csv,rows)
            self.assertEqual(len(rows),2626)
            self.assertEqual(s,read(self.repeat/'summary.json'))
            self.assertEqual(digest(csv),digest(self.repeat/csv.name))

    def test_truncated_capture(self):
        with TemporaryDirectory() as tmp:
            copy=Path(tmp)
            for name in ('history.ids','evaluation.ids','teacher.log'):
                shutil.copyfile(self.folder/name,copy/name)
            path=copy/'teacher.log'
            prefix,mark,_=path.read_bytes().rpartition(b'Processing the ')
            self.assertTrue(mark)
            path.write_bytes(prefix)
            with self.assertRaisesRegex(ValueError,'请求数不符'):
                self.analyze(copy)

    def test_preflight_precedes_creation(self):
        e,_=registry()
        sources=groups(e)
        first,second=sources['mix32-2048'],sources['hessian2048']
        args=SimpleNamespace(reference=e['high_precision'],boards=[first['board']],teacher=None,
                             forced=None,long_boards=None,long_reference=None)
        with patch.object(score_ptq,'Experiment') as job:
            for key,value in [('boards',['']),('teacher',[second['teacher']]),('forced',[first['retrieval']]),
                              ('long_boards',[second['long_board']])]:
                bad=deepcopy(args)
                setattr(bad,key,value)
                with self.assertRaises(ValueError):
                    score_ptq.score(bad)
            job.assert_not_called()

    def test_missing_cleanup_wrong_package_or_bad_exit(self):
        for change in (dict(device_cleaned=False),dict(package_sha256='0'*64),
                       dict(device_exit_codes={'teacher.log':127})):
            with self.assertRaises(ValueError):
                recovery.device_proof(self.folder,dict(self.m,**change),self.build)

    def test_paired_manifest_and_pin(self):
        from ptq_registry import BASE, PAIRS, make_pair, resolve, pair_data
        self.assertEqual(make_pair(PAIR),read(BASE/PAIRS/(PAIR+'.json')))
        e,index,selected=pair_data(PAIR)
        rid=e['pair_evidence']['实验']['board128']
        e['runs'][rid]['manifest_sha256']='e'*64
        with patch('ptq_registry.dataset',return_value=(e,index,selected)), self.assertRaisesRegex(ValueError,'指纹'):
            resolve(PAIR)

    def test_pair_device_routes_only_target(self):
        from ptq_registry import dataset
        src=dataset(PAIR)[2][PAIR]
        with patch.object(verify,'verify_build'), patch.object(verify.bench_context,'run',
                side_effect=RuntimeError('拦截设备调用')) as launch, self.assertRaisesRegex(RuntimeError,'拦截'):
            verify.live(PAIR,self.m['serial'])
        self.assertEqual(launch.call_args.args[0].build,src['build'])

    def test_live_routing_without_adb(self):
        # 仅核对参数、历史同包对齐和回执。该夹具不报告实测性能。
        serial=self.m['serial']
        e,_=registry()
        src=groups(e)['hessian2048']
        with TemporaryDirectory() as tmp, patch.dict(os.environ,NP8_BOARD_OUT=tmp), \
                patch.object(verify.bench_context.Board,'adb',side_effect=AssertionError('离线禁止 ADB')), \
                patch.object(verify.bench_context,'run',return_value=src['board']) as board, \
                patch('builtins.print'):
            verify.live('hessian2048',serial)
            args=board.call_args.args[0]
            self.assertEqual((args.build,args.serial,args.steps,args.rounds,args.full),
                             (src['build'],serial,15,10,True))
            receipt=read(Path(tmp)/'device2048.json')
            self.assertEqual(receipt['manifest_sha256'],src['device'])
            self.assertTrue(receipt['cleaned'])


if __name__=='__main__':
    suite=unittest.TestLoader().loadTestsFromTestCase(Registry)
    if sys.argv[1:]==['--integration']:
        suite.addTests(unittest.TestLoader().loadTestsFromTestCase(ArchivedCapture))
    elif sys.argv[1:]:
        sys.exit('用法：test_ptq.py [--integration]')
    sys.exit(0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1)
