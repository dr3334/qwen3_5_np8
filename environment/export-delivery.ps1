# 只复制指定类别的文件，输出采用唯一目录，保留开发文件与既有交付。
[CmdletBinding()]
param(
    [ValidateSet('lessons','skill-only','reports')][string]$Type='lessons',
    [ValidateSet('all','qwen3.5-dense','lfm2.5')][string]$Model='all'
)
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot -Parent
$wsl=Join-Path $PSScriptRoot 'invoke-wsl.ps1'
$models=if($Model -eq 'all'){@('qwen3.5-dense','lfm2.5')}else{@($Model)}
$version=(Get-Date -Format 'yyyyMMdd-HHmmss')+'-'+[guid]::NewGuid().ToString('N').Substring(0,6)
$dest=Join-Path $root "delivery/$Type/$version"
New-Item -Path $dest -ItemType Directory | Out-Null
function Copy-Verified([string]$Source,[string]$Target){
    $file=Join-Path $dest $Target
    [IO.Directory]::CreateDirectory((Split-Path $file -Parent))|Out-Null
    [IO.File]::Copy($Source,$file,$false)
    if((Get-FileHash -LiteralPath $Source).Hash -ne (Get-FileHash -LiteralPath $file).Hash){throw "复制校验失败 $Target"}
}
# 通用 Skill 独立于模型工作树，兼容原来的 -Model 参数。
if($Type -eq 'skill-only'){
    Copy-Verified "$root/skill/mtk-llm-sdk342/SKILL.md" 'SKILL.md'
    $models=@()
}
$menu=@('# NP8 模型优化教材','','先选模型，从目录中的建议顺序开始。每课按现象、改动文件、验证、风险和自测展开。编号对应一次优化或对照，同方案的多次重复测试合在一课。','')
foreach($name in $models){
    $branch=Join-Path $root "branches/$name"
    $tip=& git -C $branch rev-parse HEAD
    if($LASTEXITCODE -ne 0){throw "无法定位提交 $name"}
    switch($Type){
        'lessons'{
            & $wsl -Command @('python3','environment/study.py','check','--model',$name)
            $ex=Join-Path $branch experiments
            $items=(Get-Content -Raw -LiteralPath "$ex/index.json" | ConvertFrom-Json -Depth 80).entries
            foreach($p in @('README.md','decisions.md','CHANGES.md')){Copy-Verified "$ex/$p" "$name/$p"}
            foreach($row in $items){
                $file="lessons/$($row.id).md"
                Copy-Verified "$ex/$file" "$name/$file"
            }
            $menu+="- [$name](./$name/README.md)　$($items.Count) 课　工作树基线 ``$($tip.Substring(0,8))``"
        }
        'reports'{
            & $wsl -Command @('python3','environment/doctor.py','deployments',$name,'--json') -LogFile "$dest/$name-deployments.json" | Out-Null
            & $wsl -Command @('python3','environment/sync_guides.py',$name,'--report') -LogFile "$dest/$name.md" | Out-Null
        }
    }
}
if($Type -eq 'lessons'){
    $menu+=@('','## 阅读方法','','每块 Prefill 和每步 Decode 独立计数。19+1 表示处理一块提示词提交 19 次，每步生成提交 1 次。1+1 将两阶段分别合成单图。图文另计一次视觉编码。','',
        '先看本次改动能否维持缓存和输出，再比较同组时延。主机、编译、首层、整模各有证据范围。每篇末尾的文件路径用于在原工程核对数据，阅读这份教材无需安装环境。')
    $menu|Set-Content -LiteralPath "$dest/README.md" -Encoding utf8NoBOM
}
$files=@(Get-ChildItem -LiteralPath $dest -Recurse -File)
if($Type -eq 'skill-only' -and ($files.Count -ne 1 -or $files[0].Name -ne 'SKILL.md')){throw 'Skill 交付内容异常'}
if($Type -eq 'lessons'){
    foreach($f in $files){
        if($f.Extension -ne '.md'){throw "教材内发现额外文件 $f"}
        foreach($match in [regex]::Matches([IO.File]::ReadAllText($f.FullName),'\]\(([^)]+\.md)\)')){
            $target=Join-Path $f.DirectoryName $match.Groups[1].Value
            if(!(Test-Path -LiteralPath $target -PathType Leaf)){throw "教材缺少 $target"}
        }
    }
}
Write-Output "[PASS] $Type $($files.Count) 个文件 $dest"
