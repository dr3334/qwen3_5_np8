"""WSL 重任务共用一个槽位。板卡锁由 Experiment 独立管理。"""
from datetime import datetime
import fcntl
import math
import os
from pathlib import Path
import resource
import shutil
import statistics
import subprocess
import time

from study import ROOT, read, require


def snapshot(work):
    fields = {}
    for row in Path('/proc/meminfo').read_text().splitlines():
        key, value = row.split(':', 1)
        if key in ('MemAvailable', 'SwapFree', 'SwapTotal'):
            fields[key] = int(value.split()[0]) * 1024
    return dict(available_bytes=fields['MemAvailable'], swap_free_bytes=fields['SwapFree'],
                swap_used_bytes=fields['SwapTotal']-fields['SwapFree'],
                wsl_free_bytes=shutil.disk_usage(work).free, drive_free_bytes=shutil.disk_usage(ROOT).free)


def sample(job, disk=True, *, required=False):
    """命令运行期间每两秒采样，磁盘用量在命令边界测量。RSS 为单进程最高驻留内存。"""
    record = job.data['resources']
    def warn(exc):
        # 监测自身故障不能让正在执行的量化任务中止，也不能遮住它的退出码。
        record['monitor_errors'] = record.get('monitor_errors', 0) + 1
        record['last_monitor_error'] = f'{type(exc).__name__}: {exc}'
    try:
        point = snapshot(job.work)
    except (OSError, KeyError, ValueError) as exc:
        warn(exc)
        if required:
            raise
        return None
    record['last'] = point
    record.setdefault('start', point)
    for key in ('available_bytes', 'swap_free_bytes', 'wsl_free_bytes', 'drive_free_bytes'):
        name = 'min_' + key
        record[name] = min(record.get(name, point[key]), point[key])
    record['peak_self_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    record['peak_child_rss_bytes'] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024
    record['samples'] = record.get('samples', 0) + 1
    if disk:
        try:
            size = int(subprocess.check_output(['du', '-sx', '-B1', '--', job.work],
                                               stdin=subprocess.DEVNULL, text=True, timeout=30).split()[0])
            record['max_sampled_work_bytes'] = max(record.get('max_sampled_work_bytes', 0), size)
        except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
            warn(exc)
    return point


def acquire(job):
    # 放在 WSL 本地文件系统。所有模型共用此锁，进程退出时自动释放。
    start = time.monotonic()
    record = job.data['resources']
    job.data['state'] = 'queued'
    job.save()
    print('[QUEUE] 等待主机重任务槽位', job.run, flush=True)
    fd = os.open(job.work.parent.parent / '.host.lock',
                 os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        plan = record.get('plan', {})
        if plan.get('budget_seconds') is None:
            fcntl.flock(fd, fcntl.LOCK_EX)
        else:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    check_budget(plan, snapshot(job.work), time.monotonic()-start)
                    time.sleep(0.5)
        record['queue_seconds'] = round(time.monotonic()-start, 3)
        point = sample(job, required=True)
        check_budget(record.get('plan', {}), point, record['queue_seconds'])
        job.data['state'] = 'running'
        job.save()
        print('[HOST] 已取得槽位，排队', record['queue_seconds'], '秒', flush=True)
        return fd
    except BaseException:
        os.close(fd)
        raise


def check_budget(plan, point, waited=0):
    estimate = plan.get('estimated_seconds')
    seconds = plan.get('budget_seconds')
    if seconds is not None:
        require(0 < seconds and math.isfinite(seconds), '时间预算必须为正数')
        require(estimate is not None, '缺少同配置成功历史，无法承诺时间预算。可先用 --plan 查看')
        require(waited + estimate <= seconds,
                f'排队 {waited:.1f} 秒，加历史预计 {estimate:.0f} 秒，超过指定预算 {seconds:g} 秒')
    # WSL 虚拟盘和 D 盘使用同一物理存储，不能相加。
    needed = plan.get('estimated_work_bytes')
    if needed:
        require(min(point['drive_free_bytes'], point['wsl_free_bytes']) > needed,
                f'可用空间低于同配置历史工作区用量 {needed/2**30:.2f} GiB')


def estimate_ptq(history, size, arm, budget_minutes=None):
    """只用相同语料条数、校准窗口和优化方式的成功记录，不把取消时间算作完成耗时。"""
    measured, disk, samples = [], [], []
    for folder, m in history:
        cal = m.get('calibration', {})
        if (m['kind'] != 'lfm-ptq' or m['state'] != 'passed' or m.get('recovered_from')
                or cal.get('examples') != size
                or (m.get('arm') or '') != arm or m.get('precision') != 'W4A16'
                or m.get('calibration_window',1024) != (2048 if 'long' in arm else 1024)
                or m.get('versions', {}).get('converter') != '8.16.0'
                or m.get('versions', {}).get('sdk') != '3.4.2'):
            continue
        queue = m.get('resources', {}).get('queue_seconds', 0)
        duration = (datetime.fromisoformat(m['finished'])-datetime.fromisoformat(m['started'])).total_seconds()-queue
        if duration <= 0:
            continue
        measured.append(duration)
        samples.append(m['run'])
        cleanup = folder/'cleanup.json'
        disk.append(max(read(cleanup)['bytes'] if cleanup.is_file() else 0, cal.get('bytes', 0),
                        m.get('resources', {}).get('max_sampled_work_bytes', 0)))
    return dict(examples=size, arm=arm or 'plain', history=samples,
                estimated_seconds=round(statistics.median(measured), 1) if measured else None,
                estimated_work_bytes=max(disk, default=None),
                budget_seconds=None if budget_minutes is None else budget_minutes*60)
