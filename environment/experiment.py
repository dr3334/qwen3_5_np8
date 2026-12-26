"""WSL 任务独立目录和证据清单。回收仅从任务编号推导路径，不接受任意路径。"""
from datetime import datetime, timezone
import os
import fcntl
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
from contextlib import contextmanager

from archive import sha
import host_resources
from study import ROOT, MODELS, encode, read, require

ARCHIVE = ROOT/'outputs/experiments'
WORK = Path('/qwen3_5_np8/work/jobs')
ID = re.compile(r'\d{8}_\d{6}_\d{6}')
MARKER = '.np8-owner'


def write(path, data):
    tmp = path.with_suffix('.tmp-' + uuid.uuid4().hex)
    with tmp.open('x') as f:
        f.write(encode(data))
    tmp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def revision(repo):
    # worktree 的 .git 记录为 Windows 绝对路径，统一使用宿主 Git。
    git = shutil.which('git.exe') or '/mnt/c/Program Files/Git/cmd/git.exe'
    win = subprocess.check_output(['wslpath','-w',repo],text=True).strip()
    def run(*args):
        return subprocess.check_output([git,'-c','core.quotepath=false','-C',win,*args],
                                       stdin=subprocess.DEVNULL,text=True).rstrip()
    changed=run('diff','HEAD','--name-only','-z').split('\0')
    added=run('ls-files','--others','--exclude-standard','-z').split('\0')
    paths=sorted({p for p in changed+added if p})
    return dict(branch=run('branch','--show-current'),commit=run('rev-parse','HEAD'),
                changes=run('status','--porcelain','--untracked-files=all').splitlines(),
                changed_sha256={p:sha(repo/p) if (repo/p).is_file() else None for p in paths})


def locations(model, run):
    require(model in MODELS and isinstance(run, str) and ID.fullmatch(run), f'模型或任务编号错误 {run!r}')
    out, work = ARCHIVE/model/run, WORK/model/run
    for path in (out, work):
        require(path.resolve()==path and not path.is_symlink(), '任务目录包含重定向 '+str(path))
    return out, work


def verify_archive(out, info):
    require(info.get('artifacts') and not info.get('archive_error'), '没有完整可验证的归档')
    for name, digest in info['artifacts'].items():
        f = out/name
        require(f.resolve()==f and f.is_relative_to(out) and f.is_file() and sha(f)==digest,
                '归档缺失或摘要不符 '+name)


@contextmanager
def work_lock(work, exclusive=False):
    fd=os.open(work,os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, (fcntl.LOCK_EX | fcntl.LOCK_NB) if exclusive else fcntl.LOCK_SH)
        except BlockingIOError as exc:
            raise ValueError('工作目录仍被当前实验使用 '+str(work)) from exc
        require(os.path.samestat(os.stat(work,follow_symlinks=False),os.fstat(fd)), '工作目录被替换')
        yield
    finally:
        os.close(fd)


def has_mounts(work):
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        mount=Path(re.sub(r'\\([0-7]{3})',lambda m:chr(int(m[1],8)),line.split()[4]))
        if mount.is_relative_to(work):
            return True
    return False


def cleanup(model, run, execute=False, failed=False, cancelled=False):
    out, work = locations(model,run)
    info = read(out/'manifest.json')
    require((info['model'],info['run'])==(model,run), '任务标识不符')
    require(not (failed and cancelled), '不能同时清理失败和取消任务')
    require(info['state']==('cancelled' if cancelled else 'failed' if failed else 'passed'),
            '只能处理对应状态的已结束任务')
    if not work.exists():
        return dict(run=run,state='absent',bytes=0)
    marker = work/MARKER
    require(marker.is_file() and not marker.is_symlink() and marker.read_text()==info['owner']
            and re.fullmatch('[0-9a-f]{32}',info['owner']), '独立目录归属不符')
    require(not work.is_mount() and shutil.rmtree.avoids_symlink_attacks, '任务根不是可安全回收的子目录')
    size = int(subprocess.check_output(['du','-sx','-B1','--',work],text=True).split()[0])
    result = dict(run=run,work=str(work),bytes=size,state='preview')
    if execute:
        with work_lock(work,exclusive=True):
            verify_archive(out,info)
            require(not has_mounts(work),'工作目录内有挂载点')
            before = shutil.disk_usage(WORK).free
            shutil.rmtree(work)
            require(not work.exists(), '回收后目录仍存在')
            result.update(state='removed',free_delta=shutil.disk_usage(WORK).free-before,finished=now())
            write(out/'cleanup.json',result)
    return result


def sweep(model, run=None, execute=False, failed=False, cancelled=False):
    require(not (failed or cancelled) or run, '清理失败或取消任务需要明确编号')
    path = ARCHIVE/model
    items = [run] if run else sorted(d.name for d in path.glob('*') if ID.fullmatch(d.name))
    rows = []
    for name in items:
        out, work = locations(model,name)
        if not run:
            if not work.exists() or not (out/'manifest.json').is_file():
                continue
            meta=read(out/'manifest.json')
            if meta['state']!='passed' or (execute and meta.get('keep')):
                continue
        rows.append(cleanup(model,name,execute,failed,cancelled))
    return dict(model=model,execute=execute,items=rows,bytes=sum(r['bytes'] for r in rows))


class Cancelled(Exception):
    """子进程已收到中断或终止信号。"""


def cancel_host(signum, frame):
    raise Cancelled(f'主机任务收到信号 {signum}')


class Experiment:
    def __init__(self, model, kind, variants, keep=False, *, heavy=False, plan=None):
        self.run = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.out, self.work = locations(model,self.run)
        self.keep = keep
        self.board_fd = None
        self.host_fd = None
        self.previous_term = None
        repo = ROOT/'branches'/model
        ev = read(repo/'experiments/evidence/converter816.json')
        weights = 'models/'+MODELS[model].split()[0]+'/'
        pins = {n:h for h,n in (v.split(maxsplit=1) for v in
                (ROOT/'environment/models-wheels.sha256').read_text().splitlines())
                if n.startswith(weights) and n.endswith(('config.json','.safetensors'))}
        self.data = dict(schema=1,model=model,run=self.run,kind=kind,variants=variants,state='running',
                         owner=uuid.uuid4().hex,started=now(),management=revision(ROOT),source=revision(repo),
                         keep=keep,
                         versions={k:ev[k] for k in ('sdk','converter','cli','np8','ncc')},
                         registered_weights=pins,precision='W4A16',work=str(self.work),commands=[])
        require(self.data['source']['branch']==model and self.data['management']['branch']=='main',
                '管理工作树或模型分支错误')
        if heavy:
            self.data['resources'] = dict(plan=plan or {})

    def save(self):
        write(self.out/'manifest.json',self.data)

    def __enter__(self):
        self.out.mkdir(parents=True)
        (self.out/'logs').mkdir()
        self.save()
        self.work.mkdir(parents=True)
        (self.work/MARKER).write_text(self.data['owner'])
        print('[RUN]',self.out,flush=True)
        if 'resources' in self.data:
            try:
                if threading.current_thread() is threading.main_thread():
                    self.previous_term = signal.signal(signal.SIGTERM, cancel_host)
                self.host_fd = host_resources.acquire(self)
            except BaseException as exc:
                self.__exit__(type(exc), exc, exc.__traceback__)
                raise
        return self

    def checkpoint(self, stage, **details):
        """阶段通过后立即落盘。失败任务仍保留原始退出原因。"""
        self.data.setdefault('stages', {})[stage] = dict(at=now(), **details)
        self.save()

    def release_board(self):
        if self.board_fd is not None:
            os.close(self.board_fd)
            self.board_fd = None
            self.data['board_released_at'] = now()
            self.save()

    def acquire_board(self):
        # 同一宿主只接一块 Titan 1。编译可以并行，性能对照不允许交叉运行。
        require(self.board_fd is None,'重复申请设备')
        self.board_fd = os.open(WORK,os.O_RDONLY | os.O_DIRECTORY)
        fcntl.flock(self.board_fd,fcntl.LOCK_EX)
        self.data['board_acquired_at'] = now()
        self.save()

    def command(self, label, argv, env=None, *, in_work=False):
        require(re.fullmatch(r'[A-Za-z0-9_.-]+',label), '日志名错误')
        log=self.out/'logs'/(label+'.log')
        cwd=self.work if in_work else ROOT
        entry=dict(label=label,argv=list(map(str,argv)),log=str(log.relative_to(self.out)),
                   cwd=str(cwd),started=now())
        entry['state']='running'
        self.data['commands'].append(entry)
        self.save()
        start=time.monotonic()
        child=dict(os.environ,NP8_JOB_WORK=str(self.work),NP8_BOARD_OUT=str(self.out),
                   PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
        child.update(env or {})
        try:
            with log.open('xb') as f:
                with subprocess.Popen(argv,env=child,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,
                                      stdin=subprocess.DEVNULL) as proc:
                    try:
                        while True:
                            try:
                                code=proc.wait(timeout=2 if 'resources' in self.data else None)
                                break
                            except subprocess.TimeoutExpired:
                                host_resources.sample(self,disk=False)
                    except BaseException:
                        if proc.poll() is None:
                            proc.terminate()
                            try:
                                proc.wait(timeout=5)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                        raise
            entry.update(code=code,state='failed' if code else 'passed')
            if code in (-2,-15):
                raise Cancelled(f'{label} 收到信号 {-code}')
        except (Cancelled,KeyboardInterrupt):
            entry['state']='cancelled'
            raise
        except BaseException:
            entry['state']='failed'
            raise
        finally:
            entry['seconds']=time.monotonic()-start
            if 'resources' in self.data:
                entry['host_after']=host_resources.sample(self)
            self.save()
        with log.open('rb') as f:
            start_at=max(0,log.stat().st_size-(4096 if code or label=='ptq2048' else 1600))
            f.seek(start_at)
            if start_at:
                f.readline(1024)
            print(f.read().decode(errors='replace').rstrip(),flush=True)
        require(code==0,f'{label} 返回 {code}，见 {log}')

    def __exit__(self, typ, error, tb):
        try:
            self.release_board()
            self.finish(typ, error, tb)
        finally:
            if getattr(self,'host_fd',None) is not None:
                os.close(self.host_fd)
                self.host_fd = None
            if getattr(self,'previous_term',None) is not None:
                signal.signal(signal.SIGTERM, self.previous_term)
                self.previous_term = None

    def finish(self, typ, error, tb):
        cancelled = isinstance(error,(Cancelled,KeyboardInterrupt))
        if 'resources' in self.data and self.host_fd is not None:
            host_resources.sample(self)
        if error is not None:
            self.data['error']=str(error) or type(error).__name__
        try:
            if error is not None:
                (self.out/'logs/failure.log').write_text(''.join(traceback.format_exception(typ,error,tb)))
            files = self.collect_artifacts()
        except OSError as exc:
            # 留下可诊断的终态。任何未完成文件校验的任务都不允许自动清理。
            self.data.update(finished=now(),state='cancelled' if cancelled else 'failed',
                             archive_error=str(exc),artifacts={})
            print('[ARCHIVE ERROR]', self.run, exc, file=sys.stderr)
            self.save()
            if error is None:
                raise
            return
        self.data.update(finished=now(),state='cancelled' if cancelled else 'failed' if typ else 'passed',
                         artifacts=files)
        self.save()
        if not typ and not self.keep:
            record=cleanup(self.data['model'],self.run,True)
            print('[CLEAN]',record['bytes'],'bytes',self.run)
        else:
            print('[KEEP]',self.work)

    def collect_artifacts(self):
        for pattern in ('logs/*.log','*/logs/*.log'):
            for log in self.work.glob(pattern):
                if log.is_file() and not log.is_symlink() and log.resolve()==log:
                    prefix='work-logs-' if pattern=='logs/*.log' else 'work-'+log.parent.parent.name+'-'
                    shutil.copyfile(log,self.out/'logs'/(prefix+log.name))
        return {str(f.relative_to(self.out)):sha(f) for f in sorted(self.out.rglob('*'))
                if f.is_file() and f not in (self.out/'manifest.json',self.out/'cleanup.json')}
