"""从 Windows Git 的固定提交更新本机 Skill 与模型交接。永不读取未提交的课程或技能文件。"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from study import DECISIONS, MODELS, ROOT, SECTIONS, STAGES, STAMP, lesson_links, navigation, require

SKILL='skill/mtk-llm-sdk342/SKILL.md'
SESSION=ROOT/'outputs/session'
MARK='<!-- environment/sync_guides.py 生成，来源为已提交课程 -->'


def git(repo,*args):
    # 工作树由 Windows Git 管理。避免将提交钩子的 Git 目录用到其他分支。
    exe=shutil.which('git.exe') or '/mnt/c/Program Files/Git/cmd/git.exe'
    folder=subprocess.check_output(['wslpath','-w',repo],text=True).strip()
    env={k:v for k,v in os.environ.items() if not k.startswith('GIT_')}
    return subprocess.check_output([exe,'-C',folder,*args],env=env,stdin=subprocess.DEVNULL)


def head(repo,name):
    require(git(repo,'branch','--show-current').decode().strip()==name,'工作树分支错误 '+name)
    tip=git(repo,'rev-parse','HEAD').decode().strip()
    require(re.fullmatch('[a-f0-9]{40}',tip),'提交编号异常')
    return tip


def publish(path,body,check=False,*,allowed=None):
    """相同内容不改写。更新前再次比较文件，避免同步期间覆盖本地编辑。"""
    require(not path.is_symlink() and path.resolve()==path,'同步目标被重定向 '+str(path))
    previous=path.read_bytes() if path.exists() else None
    if previous==body:
        return '一致'
    require(not check,'缺失或不同步 '+str(path))
    if previous is not None:
        require(allowed and allowed(previous),'保留已有文件，请先核对本地修改 '+str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        f.write(body)
    try:
        if previous is None:
            # 已有目标时拒绝覆盖，避免并发任务破坏历史快照。
            os.link(tmp,path)
        else:
            require(path.read_bytes()==previous,'同步期间文件发生变化 '+str(path))
            tmp.replace(path)
        require(path.read_bytes()==body,'写后校验失败 '+str(path))
    finally:
        tmp.unlink(missing_ok=True)
    return '已更新'


def sync_skill(dest,check=False):
    tip=head(ROOT,'main')
    body=git(ROOT,'show',tip+':'+SKILL)
    require(b'name: mtk-llm-sdk342' in body,'缺少 Skill 名称')
    def managed(previous):
        # 只接受在主分支历史里出现过的完整版本，保留本机自行修改的 Skill。
        changes=git(ROOT,'log','--format=%H','--diff-filter=AM',tip,'--',SKILL).decode().splitlines()
        return any(git(ROOT,'show',rev+':'+SKILL)==previous for rev in changes)
    print('[SKILL]',publish(dest,body,check,allowed=managed),tip[:12],dest)


def handoff(model,tip,course,index,portable=False):
    require(index['schema']==1 and index['model']==course['model']==model,'课程版本或分支错误')
    rows=index['entries']
    sections=navigation(course,rows)
    output=[MARK,f'# {MODELS[model]} 交接记录','',f"分支 {model} · 提交 {tip} · {len(rows)} 课",'',
            '以下为已归档的记录。每项的验证阶段和决定单独标注，最近完成的对照不会自动转为默认方案。','']
    if not portable:
        output.extend([f'[教学目录](../../../branches/{model}/experiments/README.md) · '
                       f'[决策记录](../../../branches/{model}/experiments/decisions.md)',''])
    for field,items in sections.items():
        output.extend(['## '+SECTIONS[field],''])
        for r in items:
            title=f"{r['id']}　{r['title']}"
            if not portable:
                title=f"[{title}](../../../branches/{model}/{r['lesson']})"
            output.extend([f"### {title}","",f"**{STAGES[r['stage']]} · {DECISIONS[r['decision']]}**　"
                           +r['reason'],''])
            if field in ('recent','pending'):
                output.extend([r['risk'],'',f"下一步　{r['next']}",''])
    return ('\n'.join(output).rstrip()+'\n').encode()


def sync_model(model,check=False,portable=False):
    repo=ROOT/'branches'/model
    tip=head(repo,model)
    def blob(name):
        return git(repo,'show',tip+':experiments/'+name)
    course,index=json.loads(blob('course.json')),json.loads(blob('index.json'))
    intro=blob('README.md').decode()
    require(intro.startswith(STAMP),'课程目录缺少生成标记')
    for field,items in navigation(course,index['entries']).items():
        require('## '+SECTIONS[field]+'\n' in intro and lesson_links(items,field) in intro,
                model+' 已提交的目录与课程索引不一致，请先生成教材并提交')
    body=handoff(model,tip,course,index,portable)
    if portable:
        sys.stdout.buffer.write(body)
        return
    folder=SESSION/model
    snapshot=folder/(tip+'.md')
    publish(snapshot,body,check)
    require(head(repo,model)==tip,'提交已变化，请再次同步 '+model)
    latest=folder/'latest.md'
    state=publish(latest,body,check,allowed=lambda old:old.startswith(MARK.encode()))
    print('[GUIDE]',model,state,tip[:12],latest)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',choices=['main','all',*MODELS])
    p.add_argument('--skill',type=Path)
    p.add_argument('--check',action='store_true',help='只读核对')
    p.add_argument('--report',action='store_true',help='导出可独立阅读的交接 Markdown')
    args=p.parse_args()
    if args.report:
        require(args.model in MODELS,'独立交接需要一个模型')
        return sync_model(args.model,portable=True)
    failures=[]
    for name in (['main',*MODELS] if args.model=='all' else [args.model]):
        try:
            if name=='main':
                require(args.skill and args.skill.is_absolute() and args.skill.parts[-2:]==('mtk-llm-sdk342','SKILL.md'),
                        '需指定本机 mtk-llm-sdk342/SKILL.md')
                sync_skill(args.skill,args.check)
            else:
                sync_model(name,args.check)
        except (ValueError,KeyError,OSError,subprocess.CalledProcessError) as err:
            failures.append(f'{name} {err}')
    if failures:
        sys.exit('\n'.join(failures))


if __name__=='__main__':
    main()
