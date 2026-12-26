"""旧命令入口。始终从发行 wheel 和当前分支组装，不再假定 venv 已包含 LFM。"""
from pathlib import Path
import subprocess
import sys


def assemble():
    branch = Path(__file__).resolve().parents[2]
    root = branch.parents[1]
    work = Path.cwd()
    if not work.is_relative_to(Path('/qwen3_5_np8/work')):
        raise ValueError('请在 /qwen3_5_np8/work 下的独立 LFM 工作目录运行')
    subprocess.run([sys.executable, root / 'environment/overlay.py', root, work, branch], check=True)
    print(work / 'release-overlay')


if __name__ == '__main__':
    assemble()
