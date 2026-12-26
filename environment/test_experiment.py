"""离线回收保护。所有夹具置于独立系统临时目录。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import errno
import signal
import subprocess
import unittest
from unittest.mock import patch

import experiment as jobs
import host_resources
import runs
from release816 import variants
from ptq_registry import TAGS, suites

MODEL='lfm2.5'
RUN='20260101_000000_000000'


class Guides(unittest.TestCase):
    def test_record_order_past_99(self):
        from study import record_order
        files=[Path(name) for name in ('100-next.json','98-ptq128.json','99-check.json','9-baseline.json')]
        self.assertEqual([p.name for p in sorted(files,key=record_order)],
                         ['9-baseline.json','98-ptq128.json','99-check.json','100-next.json'])

    def test_recent_is_separate_from_current(self):
        import sync_guides as sync
        from study import navigation
        def example(key,stage,decision):
            return dict(id=key,title='样例',stage=stage,decision=decision,reason='依据',risk='风险',
                        next='待做',metrics=[] if stage=='proposed' else [1],lesson='experiments/lessons/'+key+'.md')
        rows=[example('X-1','model','use'),example('X-2','model','baseline'),
              example('X-3','replay','reject'),example('X-4','proposed','candidate')]
        course=dict(model=MODEL,current=['X-1'],pending=[])
        sections=navigation(course,rows)
        self.assertEqual([r['id'] for r in sections['recent']],['X-3','X-2','X-1'])
        self.assertEqual(sections['current'],rows[:1])
        self.assertEqual(sections['pending'],rows[-1:])
        with self.assertRaisesRegex(ValueError,'待实验'):
            navigation(dict(course,current=['X-4']),rows)
        index=dict(schema=1,model=MODEL,entries=rows)
        body=sync.handoff(MODEL,'a'*40,course,index,portable=True).decode()
        self.assertIn('X-2',body.split('## 当前实测方案')[0])
        self.assertNotIn('X-2',body.split('## 当前实测方案')[1])
        self.assertNotIn('X-4',body.split('## 仍需验证')[0])
        self.assertNotIn('branches/',body)

    def test_skill_protection_and_idempotence(self):
        import sync_guides as sync
        def history(repo,*args):
            if args[0]=='log':
                return b'previous\n'
            return b'old' if args[1].startswith('previous:') else b'name: mtk-llm-sdk342\nnew'
        with TemporaryDirectory() as tmp,patch.object(sync,'git',side_effect=history), \
                patch.object(sync,'head',return_value='a'*40),patch('builtins.print'):
            dest=Path(tmp)/'SKILL.md'
            dest.write_bytes(b'old')
            with self.assertRaisesRegex(ValueError,'不同步'):
                sync.sync_skill(dest,check=True)
            self.assertEqual(dest.read_bytes(),b'old')
            sync.sync_skill(dest)
            ts=dest.stat().st_mtime_ns
            sync.sync_skill(dest,check=True)
            sync.sync_skill(dest)
            self.assertEqual(dest.stat().st_mtime_ns,ts)
            self.assertEqual(list(Path(tmp).iterdir()),[dest])
            dest.write_text('本机编辑')
            with self.assertRaisesRegex(ValueError,'保留'):
                sync.sync_skill(dest)
            self.assertEqual(dest.read_text(),'本机编辑')

    def test_snapshot_never_overwritten(self):
        import sync_guides as sync
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'snapshot.md'
            self.assertEqual(sync.publish(p,b'original'),'已更新')
            self.assertEqual(sync.publish(p,b'original',True),'一致')
            with self.assertRaisesRegex(ValueError,'保留'):
                sync.publish(p,b'next')
            self.assertEqual(p.read_bytes(),b'original')
            link=p.with_name('latest.md')
            link.symlink_to(p)
            with self.assertRaisesRegex(ValueError,'重定向'):
                sync.publish(link,b'next',allowed=lambda _:True)


class Reports(unittest.TestCase):
    def test_read_reports(self):
        import accept
        denied=PermissionError(errno.EACCES,'temporarily busy','pair.csv')
        with TemporaryDirectory() as tmp,patch.object(accept.time,'sleep') as wait:
            root=Path(tmp)
            jobs.write(root/'pair.json',dict(groups={'x':{}}))
            (root/'pair.md').write_text('report')
            (root/'pair.csv').write_text('name\nFP32\nx\n')
            with patch.object(accept,'check_tables',side_effect=[denied,['pair.csv']]) as probe:
                self.assertEqual(accept.read_reports(root,'pair')[1],['pair.csv'])
                self.assertEqual(probe.call_count,2)
            self.assertEqual(wait.call_count,1)
            with patch.object(accept,'check_tables',side_effect=denied) as probe, self.assertRaises(PermissionError):
                accept.read_reports(root,'pair')
            self.assertEqual(probe.call_count,3)
            self.assertEqual(len(accept.read_reports(root,'pair')[1]),3)
            (root/'pair.csv').write_text('name\nFP32\n')
            with self.assertRaisesRegex(ValueError,'行数'):
                accept.read_reports(root,'pair')
            self.assertEqual(wait.call_count,3)


class Guard(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base=Path(tmp.name)
        paths=patch.multiple(jobs,WORK=base/'work',ARCHIVE=base/'out')
        paths.start()
        self.addCleanup(paths.stop)
        self.out,self.work=jobs.locations(MODEL,RUN)
        self.work.mkdir(parents=True)
        self.out.mkdir(parents=True)
        self.keep=base/'original'
        self.keep.write_text('protected')
        (self.work/'reference').symlink_to(self.keep)
        self.owner=self.work/jobs.MARKER
        self.owner.write_text('a'*32)
        artifact=self.out/'log'
        artifact.write_text('ok')
        self.meta=dict(run=RUN,model=MODEL,state='passed',owner=self.owner.read_text(),
                       artifacts={'log':jobs.sha(artifact)})
        jobs.write(self.out/'manifest.json',self.meta)

    def test_preview_and_clean(self):
        self.assertEqual(jobs.sweep(MODEL)['items'][0]['state'],'preview')
        self.assertTrue(self.work.is_dir())
        jobs.sweep(MODEL,execute=True)
        self.assertFalse(self.work.exists())
        self.assertEqual(self.keep.read_text(),'protected')
        self.assertTrue((self.out/'log').is_file())
        self.assertEqual(jobs.cleanup(MODEL,RUN,True)['state'],'absent')

    def test_missing_proof(self):
        (self.out/'log').write_text('changed')
        with self.assertRaises(ValueError):
            jobs.cleanup(MODEL,RUN,True)
        self.assertTrue(self.work.exists())

    def test_owner_and_alias(self):
        self.owner.write_text('b'*32)
        with self.assertRaises(ValueError):
            jobs.cleanup(MODEL,RUN,True)
        other=self.work.with_name('non-job')
        self.work.rename(other)
        self.work.symlink_to(other)
        with self.assertRaises(ValueError):
            jobs.cleanup(MODEL,RUN,True)
        self.assertTrue(other.exists())

    def test_failure(self):
        self.meta['state']='failed'
        jobs.write(self.out/'manifest.json',self.meta)
        self.assertFalse(jobs.sweep(MODEL,execute=True)['items'])
        with self.assertRaises(ValueError):
            jobs.sweep(MODEL,execute=True,failed=True)
        self.assertTrue(self.work.exists())
        jobs.sweep(MODEL,RUN,True,True)
        self.assertFalse(self.work.exists())

    def test_keep_and_lock(self):
        self.meta['keep']=True
        jobs.write(self.out/'manifest.json',self.meta)
        self.assertFalse(jobs.sweep(MODEL,execute=True)['items'])
        with jobs.work_lock(self.work), self.assertRaises(ValueError):
            jobs.cleanup(MODEL,RUN,True)
        self.assertTrue(self.work.exists())
        jobs.sweep(MODEL,RUN,True)
        self.assertFalse(self.work.exists())

    def test_running(self):
        self.meta['state']='running'
        jobs.write(self.out/'manifest.json',self.meta)
        for failed in (True,False):
            with self.assertRaises(ValueError):
                jobs.cleanup(MODEL,RUN,True,failed)
        self.assertTrue(self.work.exists())

    def test_child_workdir_archives_sdk_logs(self):
        (self.out/'logs').mkdir()
        job=jobs.Experiment.__new__(jobs.Experiment)
        job.run,job.out,job.work,job.board_fd,job.keep=RUN,self.out,self.work,None,False
        job.data=dict(self.meta,commands=[])
        job.command('shape',[sys.executable,'-c',
                    "from pathlib import Path; Path('logs').mkdir(); Path('logs/sdk.log').write_text('sdk')"],
                    in_work=True)
        job.__exit__(None,None,None)
        self.assertFalse(self.work.exists())
        self.assertEqual((self.out/'logs/work-logs-sdk.log').read_text(),'sdk')
        manifest=jobs.read(self.out/'manifest.json')
        self.assertEqual(manifest['commands'][0]['cwd'],str(self.work))
        jobs.verify_archive(self.out,manifest)

    def test_selection(self):
        self.assertEqual(variants(MODEL,'auto',True),['fast'])
        self.assertEqual(variants(MODEL,'auto'),['base','shared','fast','stream','short',*TAGS,*suites()])
        self.assertEqual(variants(MODEL,'ptq2048'),list(TAGS))
        self.assertEqual(variants(MODEL,'hessian2048',True),['hessian2048'])
        with self.assertRaises(ValueError):
            variants(MODEL,'ptq2048',True)
        self.assertEqual(variants('qwen3.5-dense','auto'),['base'])
        with self.assertRaises(ValueError):
            variants('qwen3.5-dense','fast')
        for model,name in [(MODEL,'../tmp'),('../other',RUN),(MODEL,'anything')]:
            with self.assertRaises(ValueError):
                jobs.locations(model,name)

    def test_dependencies(self):
        self.meta.update(kind='test')
        jobs.write(self.out/'manifest.json',self.meta)
        self.assertEqual(runs.verified(MODEL,RUN,'test')[0],self.out)
        with self.assertRaises(ValueError):
            runs.metadata(MODEL,RUN,'other')
        for items in ([],[self.meta,self.meta]):
            with self.assertRaises(ValueError):
                runs.choose(items)
        self.assertEqual(runs.choose([self.meta]),RUN)
        self.meta['reference']='20260101_000001_000000'
        jobs.write(self.out/'manifest.json',self.meta)
        with self.assertRaisesRegex(ValueError,'缺少原始清单'):
            runs.trace(MODEL,[RUN])
        self.meta.update(model='qwen3.5-dense')
        jobs.write(self.out/'manifest.json',self.meta)
        with self.assertRaisesRegex(ValueError,'模型或编号'):
            runs.metadata(MODEL,RUN)

    def test_calibration_source(self):
        self.meta.update(kind='lfm-ptq',arm='hessian',calibration=dict(examples=32))
        jobs.write(self.out/'manifest.json',self.meta)
        build=dict(model=MODEL,kind='lfm-context',source_run=RUN)
        self.assertEqual(runs.calibration_info(build),(32,'hessian'))
        self.assertEqual(runs.calibration_info(dict(build,source_run='original')),(5,'wiki5'))
        self.assertEqual(runs.calibration_info(dict(build,kind='offline')),(None,None))

    def new_job(self,heavy=False):
        env=dict(source=dict(branch=MODEL),management=dict(branch='main'))
        revisions=patch.object(jobs,'revision',side_effect=[env['management'],env['source']])
        with revisions:
            return jobs.Experiment(MODEL,'test',[],keep=True,heavy=heavy)

    def test_queue_and_board_independent(self):
        # 子进程占用主机锁。它观察到主进程已进入等待队列才释放，避免用机器速度决定测试成败。
        path=self.work.parent.parent/'.host.lock'
        with self.new_job() as light:
            light.acquire_board()
            light.release_board()
            self.assertIsNone(light.board_fd)
            heavy=self.new_job(True)
            code="""import fcntl,sys,json,time
from pathlib import Path
fd=open(sys.argv[1],'w')
fcntl.flock(fd,fcntl.LOCK_EX)
print('locked',flush=True)
for _ in range(500):
    p=Path(sys.argv[2])
    if p.exists() and json.loads(p.read_text())['state']=='queued':
        time.sleep(0.12)
        break
    time.sleep(0.01)
else:
    sys.exit(2)
"""
            with subprocess.Popen([sys.executable,'-c',code,path,heavy.out/'manifest.json'],
                                  stdout=subprocess.PIPE,text=True) as blocker:
                self.assertEqual(blocker.stdout.readline().strip(),'locked')
                light.acquire_board()
                light.checkpoint('analysis')
                with heavy:
                    self.assertGreaterEqual(heavy.data['resources']['queue_seconds'],0.1)
                    heavy.command('compute',[sys.executable,'-c','print("ok")'])
                self.assertEqual(blocker.wait(timeout=3),0)
                self.assertIsNone(heavy.host_fd)
                self.assertGreater(heavy.data['resources']['peak_child_rss_bytes'],0)
                self.assertEqual(heavy.data['commands'][0]['state'],'passed')

    def test_cancelled_is_not_failed(self):
        with self.assertRaises(jobs.Cancelled):
            with self.new_job(True) as job:
                job.command('abort',[sys.executable,'-c','import os,signal; os.kill(os.getpid(),signal.SIGTERM)'])
        m=jobs.read(job.out/'manifest.json')
        self.assertEqual((m['state'],m['commands'][0]['state']),('cancelled','cancelled'))
        self.assertIsNone(job.host_fd)
        with self.assertRaises(ValueError):
            jobs.sweep(MODEL,execute=True,cancelled=True)
        with self.assertRaises(ValueError):
            jobs.cleanup(MODEL,job.run,True,failed=True)
        jobs.sweep(MODEL,job.run,True,cancelled=True)
        self.assertFalse(job.work.exists())
        with self.assertRaises(ValueError):
            with self.new_job() as fail:
                fail.command('bad',[sys.executable,'-c','raise SystemExit(1)'])
        self.assertEqual(jobs.read(fail.out/'manifest.json')['state'],'failed')

    def test_budget(self):
        m=dict(kind='lfm-ptq',state='passed',precision='W4A16',run=RUN,
               versions=dict(converter='8.16.0',sdk='3.4.2'),calibration=dict(examples=32,bytes=100),
               started='2026-01-01T00:00:00+00:00',finished='2026-01-01T00:03:00+00:00')
        history=[(self.out,m),(self.out,dict(m,state='cancelled'))]
        estimate=host_resources.estimate_ptq(history,32,'',4)
        self.assertEqual(estimate['history'],[RUN])
        self.assertIsNone(host_resources.estimate_ptq(history,32,'hessian')['estimated_seconds'])
        point=dict(drive_free_bytes=500,wsl_free_bytes=500)
        host_resources.check_budget(estimate,point)
        with self.assertRaises(ValueError):
            host_resources.check_budget(estimate,point,61)
        with self.assertRaises(ValueError):
            host_resources.check_budget(estimate,dict(point,wsl_free_bytes=50))
        with self.assertRaisesRegex(ValueError,'缺少同配置'):
            host_resources.check_budget(host_resources.estimate_ptq(history,256,'hessian',20),point)

    def test_parent_cancelled(self):
        previous=signal.getsignal(signal.SIGTERM)
        with self.assertRaisesRegex(jobs.Cancelled,'主机任务'):
            with self.new_job(True) as job:
                self.assertIs(signal.getsignal(signal.SIGTERM),jobs.cancel_host)
                signal.raise_signal(signal.SIGTERM)
        self.assertIs(signal.getsignal(signal.SIGTERM),previous)
        self.assertIsNone(job.host_fd)
        self.assertEqual(jobs.read(job.out/'manifest.json')['state'],'cancelled')

    def test_monitor_does_not_replace_failure(self):
        with self.assertRaisesRegex(ValueError,'compute 返回 7'):
            with self.new_job(True) as job:
                with patch.object(host_resources.subprocess,'check_output',side_effect=OSError('du unavailable')):
                    host_resources.sample(job)
                with patch.object(host_resources,'snapshot',side_effect=OSError('meminfo unavailable')):
                    job.command('compute',[sys.executable,'-c','raise SystemExit(7)'])
        m=jobs.read(job.out/'manifest.json')
        self.assertEqual((m['state'],m['commands'][0]['code'],m['resources']['monitor_errors']),('failed',7,2))
        self.assertIn('meminfo unavailable',m['resources']['last_monitor_error'])
        jobs.verify_archive(job.out,m)

    def test_incomplete_archive_blocks_cleanup(self):
        with self.assertRaisesRegex(ValueError,'original'):
            job=self.new_job()
            with patch.object(job,'collect_artifacts',side_effect=OSError('unreadable')), job:
                raise ValueError('original')
        m=jobs.read(job.out/'manifest.json')
        self.assertEqual((m['state'],m['error'],m['archive_error']),('failed','original','unreadable'))
        with self.assertRaisesRegex(ValueError,'归档'):
            jobs.cleanup(MODEL,job.run,True,failed=True)
        self.assertTrue(job.work.is_dir())

    def test_pinned_recovery_trace(self):
        self.meta.update(kind='test',state='failed')
        jobs.write(self.out/'manifest.json',self.meta)
        with self.new_job() as job:
            job.data.update(recovered_from=RUN,source_manifest_sha256=jobs.sha(self.out/'manifest.json'))
            (job.out/'summary.json').write_text('{}')
        self.assertEqual(runs.trace(MODEL,[job.run])[RUN]['state'],'failed')
        with self.assertRaises(ValueError):
            runs.trace(MODEL,[RUN,job.run])
        jobs.write(self.out/'manifest.json',dict(self.meta,error='modified'))
        with self.assertRaisesRegex(ValueError,'指纹'):
            runs.trace(MODEL,[job.run])

    def test_memory_retry(self):
        file=self.out/'log'
        with file.open('rb') as f, patch.object(Path,'open',side_effect=[OSError(errno.ENOMEM,'low'),f]), \
                patch('archive.time.sleep'):
            self.assertEqual(jobs.sha(file),self.meta['artifacts']['log'])
        with patch.object(Path,'open',side_effect=OSError(errno.ENOMEM,'low')) as op, \
                patch('archive.time.sleep'),self.assertRaises(OSError):
            jobs.sha(file)
        self.assertEqual(op.call_count,3)
        with patch.object(Path,'open',side_effect=PermissionError(errno.EACCES,'denied')) as op, \
                self.assertRaises(PermissionError):
            jobs.sha(file)
        self.assertEqual(op.call_count,1)


if __name__=='__main__':
    unittest.main()
