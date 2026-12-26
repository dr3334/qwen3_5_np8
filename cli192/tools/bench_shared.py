"""Titan 1 / CLI 1.9.2 原版 main，128 输入、128 步，10 对交替进程。"""
import argparse
from board_np8 import new_run
import re
import subprocess
import time

from shared_np8 import ROOT, EVIDENCE, PACKAGE, TARGET, SUMS, STORY, digest, check, dump, verify

ADB = ROOT / 'tools/platform-tools/adb.exe'
PKG = {'A': PACKAGE, 'B': TARGET / 'device'}


def tokens(log):
    return [list(map(int, s.split(','))) for s in re.findall(r'Generated Tokens: \{([^}]+)\}', log)]


def win(path):
    return subprocess.check_output(['wslpath', '-w', str(path)], text=True).strip()


def live(serial, cpu, sustained=False, window=None):
    base, shared = verify()
    folder = new_run(EVIDENCE)
    print(folder, flush=True)

    def adb(*args, name=None):
        p = subprocess.run([str(ADB), '-s', serial, *args], stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
        text = p.stdout.decode(errors='replace').replace('\r', '')
        with (folder / 'adb.log').open('a') as f:
            f.write(' '.join(args) + '\n' + text + '\n')
        if name:
            (folder / name).write_bytes(p.stdout)
        check(p.returncode == 0, 'ADB 失败 ' + text[-500:])
        return text.strip()

    def shell(cmd, **kwargs):
        return adb('shell', cmd, **kwargs)

    board = shell('getprop ro.product.model; getprop ro.board.platform; getprop ro.soc.model')
    check(board.splitlines() == ['Titan 1', 'mt6897', 'MT8792'], '设备不符')
    check(not shell('getprop debug.llm.loglevel'), '性能测试需默认日志级别')
    free = int(shell('df -k /data/local/tmp').splitlines()[-1].split()[3]) * 1024
    arms = [('B', shared)] if sustained else [('A', base), ('B', shared)]
    size = sum((PKG[tag] / k).stat().st_size for tag, names in arms for k in names)
    check(free > size + (64 << 20), '临时空间不足')
    remote = shell('mktemp -d /data/local/tmp/lfm816_ab.XXXXXX')
    check(re.fullmatch(r'/data/local/tmp/lfm816_ab\.[a-zA-Z0-9]{6}', remote), '临时目录异常')
    wall = {}
    # 只限制本次 CLI 及其子线程。系统 cpuset、频率和 PowerHAL 参数保持不变。
    prefix = '' if cpu == 'auto' else 'taskset ' + cpu + ' '
    meta = dict(run=folder.name, sustained=sustained, window=window, cpu=cpu, remote=remote, serial=serial, board=board, sdk='3.4.2',
                converter='8.16.0', cli='1.9.2', precision='W4A16', input_sha256=digest(STORY),
                main=base['main'], runtime=base['libmtk_llm.so'], powerhal_request_ms=30000,
                manifests={tag: digest(p / SUMS) for tag, p in PKG.items()}, complete=False)

    command = './main' if window is None else './main_window'
    if window is not None:
        prefix = f'LFM_RENEW={window} ' + prefix

    def infer(tag, title, options):
        cmd = (f'cd {remote}/{tag} && export LD_LIBRARY_PATH=$PWD:$LD_LIBRARY_PATH && '
               f'{prefix}{command} config.yaml {options} 2>&1')
        start = time.perf_counter()
        log = shell(cmd, name=title + '.log')
        wall[title] = 1000 * (time.perf_counter() - start)
        dump(folder / 'wall.json', wall)
        check('PowerHAL Enable' in log and 'PowerHAL Free' in log and 'NeuroPilot API error' not in log
              and 'ERROR ' not in log and 'FATAL ' not in log and tokens(log), 'CLI 异常 ' + title)
        return log

    try:
        dump(folder / 'meta.json', meta)
        status = shell(f'{prefix}cat /proc/self/status | grep Cpus_allowed_list', name='cpus.log')
        if cpu != 'auto':
            check(status.split()[-1] == {'f0': '4-7', '80': '7', '70': '4-6', '0f': '0-3'}[cpu],
                  '设备未接受测试进程 CPU 掩码')
        shell('for c in /sys/devices/system/cpu/cpu[0-9]; do echo "$c $(cat $c/cpu_capacity) '
              '$(cat $c/cpufreq/cpuinfo_max_freq)"; done', name='topology.log')
        shell(f'cd {remote} && mkdir A B')
        adb('push', win(STORY), remote + '/story.txt')
        check(shell(f'cd {remote} && sha256sum story.txt').split()[0] == digest(STORY), '输入损坏')
        for tag, names in arms:
            path = win(PKG[tag])
            adb('push', *[path + chr(92) + n for n in [*names, SUMS]], f'{remote}/{tag}/')
            proof = shell(f'cd {remote}/{tag} && sha256sum {SUMS} && sha256sum -c {SUMS} && chmod u+x main',
                          name=tag + '.verify')
            check(proof.split()[0] == meta['manifests'][tag] and proof.count(': OK') == len(names),
                  '设备包校验失败 ' + tag)
            shell(f'cd {remote}/{tag} && cat version.txt && echo && cat config.yaml && sha256sum main *.so *.dla *.bin',
                  name=tag + '.txt')
            print('verified', tag, len(names), flush=True)
        if sustained:
            if window is not None:
                from build_window import BIN
                meta['window_sha256'] = digest(BIN)
                adb('push', win(BIN), remote + '/B/main_window')
                check(shell(f'cd {remote}/B && chmod u+x main_window && sha256sum main_window').split()[0]
                      == meta['window_sha256'], '窗口入口不匹配')
            # 同一进程依次处理相同的 48 个请求，计时和 ID 从 CLI 的逐请求日志提取。
            shell(f'cd {remote} && i=0; while [ $i -lt 48 ]; do cat story.txt; i=$((i+1)); done > series.txt')
            check(shell(f'wc -w < {remote}/series.txt') == str(48*128), '输入重复错误')
            infer('B', 'warm', f'-i {remote}/story.txt --read-tokens -m 128')
            log = infer('B', 'series', f'-i {remote}/series.txt --one-prompt-per-line --read-tokens -m 128')
            seq = tokens(log)
            check(len(seq) == 48 and all(len(x) == 129 and x == seq[0] for x in seq), '持续运行 ID 异常')
            meta.update(complete=True)
            print('48 x 128 steps', wall['series'], 'ms', flush=True)
            return folder
        ref = None
        for i in range(11):
            for tag in ('AB' if i == 0 or i % 2 else 'BA'):
                name = ('warm' if i == 0 else 'single') + f'128-{max(i, 1):02}-{tag}'
                log = infer(tag, name, f'-i {remote}/story.txt --read-tokens -m 128')
                ids = tokens(log)
                check(len(ids) == 1 and 'Num prompt tokens: 128' in log and 1 < len(ids[0]) <= 129, name)
                if ref is None:
                    ref = ids
                print(name, 'steps', len(ids[0]) - 1, 'ids_equal', ref == ids,
                      re.search(r'Generative Mode:\s+([0-9.]+)', log)[1], 'tok/s', flush=True)
                time.sleep(.65)
        cases = [tokens(infer(tag, 'cases-' + tag, '-i cases.txt --one-prompt-per-line --read-tokens -m 31'))
                 for tag in 'AB']
        check(len(cases[0]) == len(cases[1]) == 5, '五题不完整')
        meta.update(complete=True, cases_equal=cases[0] == cases[1])
    finally:
        dump(folder / 'meta.json', meta)
        # 清理只限本进程 mktemp 返回并已校验的目录，不改原有部署。
        shell(f'rm -r {remote} && test ! -e {remote} && df -k /data/local/tmp', name='cleanup.log')
    return folder


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serial', default='YOUR_ADB_SERIAL')
    parser.add_argument('--cpu', choices=['auto', 'f0', '70', '80', '0f'], default='auto')
    parser.add_argument('--sustained', action='store_true', help='只运行共享版的 48 个连续请求')
    parser.add_argument('--window', type=int, choices=[0, 1], help='独立入口，0 单次申请，1 每 25 秒续期')
    args = parser.parse_args()
    if args.window is not None and not args.sustained:
        parser.error('--window 仅用于 --sustained')
    folder = live(args.serial, args.cpu, args.sustained, args.window)
    from report_shared import report, series
    (series if args.sustained else report)(folder)
