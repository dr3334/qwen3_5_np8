# 从任意目录执行。L0 只检查源文件和文档。较慢的 L1/L2/L3 按需选择。
[CmdletBinding()]
param(
    [ValidateSet('main','qwen3.5-dense','lfm2.5','all')][string]$Model='qwen3.5-dense',
    [ValidateSet('L0','L1','L2','L3','all')][string]$Level='L0',
    # 完整列表由模型分支的实验登记表提供，Python 在创建任务前检查。
    [ValidatePattern('^[a-z0-9][a-z0-9.-]*$')][string]$Variant='auto',
    [switch]$KeepWork,
    [switch]$Staged,
    [switch]$SyncLessons,
    [switch]$Device,
    [ValidatePattern('^[A-Za-z0-9._-]+$')][string]$Serial='YOUR_ADB_SERIAL',
    [ValidateSet('off','on')][string]$Vision='off',
    [ValidatePattern('^\d{8}_\d{6}_\d{6}$')][string]$BaseRun
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$wsl = Join-Path $PSScriptRoot 'invoke-wsl.ps1'
function Invoke-CheckedGit([string]$Work,[string[]]$Options) {
    $result = & git -c core.quotepath=false -C $Work @Options
    if ($LASTEXITCODE -ne 0) { throw "Git 检查失败 $Options $result" }
    return $result
}
function Sync-StagedLessons([string]$Work,[string]$Snapshot,[string]$Plan) {
    # 只允许渲染器给出的固定路径。先检查整批文件，再更新工作树和本次提交。
    $items = @(Get-Content -Raw -LiteralPath $Plan | ConvertFrom-Json)
    if (!$items.Count) { return }
    foreach ($name in $items) {
        if ($name -cnotmatch '^experiments/(README\.md|decisions\.md|index\.json|lessons/[A-Z][A-Z0-9]{1,11}-[0-9]{3,5}\.md)$') {
            throw "非法教材路径 $name"
        }
    }
    $staged = @(Invoke-CheckedGit $Work (@('diff','--cached','--name-only','--') + $items))
    if ($staged.Count) { throw "生成页已暂存且与记录不符，保留原内容。请核对并重新 render $staged" }
    $unstaged = @(Invoke-CheckedGit $Work (@('diff','--name-only','--') + $items))
    $tracked = @(Invoke-CheckedGit $Work (@('ls-files','--cached','--') + $items))
    $copies = @()
    foreach ($name in $items) {
        $target = Join-Path $Work $name
        $source = Join-Path $Snapshot $name
        foreach ($part in @($target,(Split-Path $target -Parent),(Join-Path $Work 'experiments'))) {
            if ((Test-Path -LiteralPath $part) -and ((Get-Item -LiteralPath $part -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                throw "教材路径包含链接 $part"
            }
        }
        if ($name -in $unstaged -or ($name -notin $tracked -and (Test-Path -LiteralPath $target))) {
            if (!(Test-Path -LiteralPath $target -PathType Leaf) -or
                (Get-FileHash -LiteralPath $target).Hash -ne (Get-FileHash -LiteralPath $source).Hash) {
                throw "保留教材的本地修改，请先核对 $name"
            }
        } else { $copies += $name }
    }
    foreach ($name in $copies) {
        $target = Join-Path $Work $name
        [IO.Directory]::CreateDirectory((Split-Path $target -Parent)) | Out-Null
        [IO.File]::Copy((Join-Path $Snapshot $name),$target,($name -in $tracked))
    }
    Invoke-CheckedGit $Work (@('add','--') + $items)
    Invoke-CheckedGit $Work (@('diff','--cached','--check','--') + $items)
    Write-Output "[SYNC] 根据暂存记录同步 $($items.Count) 个教材文件"
}
function Invoke-SourceCheck([string]$Name) {
    $work = if ($Name -eq 'main') { $root } else { Join-Path $root "branches/$Name" }
    if ((Invoke-CheckedGit $work @('branch','--show-current')) -ne $Name) { throw "工作树与分支不符 $work" }
    $tmpRoot = Join-Path $root 'scratch'
    $folder = Join-Path $tmpRoot ('check-' + [guid]::NewGuid().ToString('N'))
    $fileList = Join-Path $folder 'files.json'
    New-Item -Path $folder -ItemType Directory -ErrorAction Stop | Out-Null
    $dir = $work
    try {
        $extra = if ($Staged) { @('--cached') } else { @('HEAD') }
        Invoke-CheckedGit $work (@('diff','--check') + $extra)
        $changed = @(Invoke-CheckedGit $work (@('diff','--name-only','--diff-filter=ACMRT') + $extra))
        if ($Staged) {
            $dir = Join-Path $folder 'index'
            $paths = @(Invoke-CheckedGit $work @('ls-files','--cached'))
            $prefix = $dir.Replace('\','/') + '/'
            Invoke-CheckedGit $work @('checkout-index','--all',"--prefix=$prefix")
        } else {
            $paths = @(Invoke-CheckedGit $work @('ls-files','--cached','--others','--exclude-standard') |
                       Where-Object {Test-Path -LiteralPath (Join-Path $dir $_) -PathType Leaf})
        }
        $psfiles = @($paths | Where-Object { $_.EndsWith('.ps1') })
        foreach ($file in $psfiles) {
            $issues = $null
            $tokens = $null
            [Management.Automation.Language.Parser]::ParseFile((Join-Path $dir $file),[ref]$tokens,[ref]$issues) | Out-Null
            if ($issues.Count) { throw "$file $issues" }
        }
        @{paths=$paths; changed=$changed} | ConvertTo-Json | Set-Content -LiteralPath $fileList -Encoding utf8NoBOM
        $argsList = @('python3','environment/lint.py',$Name,$dir,$fileList,'--variant',$Variant)
        if ($Staged) { $argsList += '--staged' }
        $auto = $SyncLessons -and $Name -ne 'main'
        $plan = Join-Path $folder 'lessons.json'
        if ($auto) { $argsList += @('--sync-lessons',$plan) }
        & $wsl -Command $argsList
        if ($auto) { Sync-StagedLessons $work $dir $plan }
    } finally {
        # 仅销毁本次 Git 生成的唯一快照，不读取或清理其他临时工作。
        $resolved = (Resolve-Path -LiteralPath $folder).Path
        if ((Split-Path $resolved -Parent) -eq $tmpRoot -and (Split-Path $resolved -Leaf) -match '^check-[a-f0-9]{32}$') {
            Remove-Item -LiteralPath $resolved -Recurse -Force
        }
    }
}
if ($SyncLessons -and !$Staged) { throw '只允许从暂存快照同步教材' }
if ($Staged -and ($Level -ne 'L0' -or $Model -eq 'all')) { throw '提交校验需指定一个工作树和 L0' }
if ($Device -and ($Level -ne 'L3' -or $Model -in @('all','main'))) { throw '板测需明确指定一个模型和 L3' }
if ($Device -and $Variant -eq 'ptq2048') { throw '真机请选择单个 2048c 设备包，例如 hessian2048' }
if ($Model -eq 'main' -and $Level -ne 'L0') { throw 'main 仅执行 L0' }
if ($Variant -ne 'auto' -and $Model -ne 'lfm2.5') { throw '仅 LFM 有多版本选择' }
if ($Model -eq 'lfm2.5' -and ($Vision -ne 'off' -or $BaseRun)) { throw 'LFM 仅支持独立文本包' }
$names = if ($Model -eq 'all') { @('main','qwen3.5-dense','lfm2.5') } else { @($Model) }
foreach ($name in $names) {
    if ($Level -in @('all','L0')) { Invoke-SourceCheck $name }
    if ($name -eq 'main' -or $Level -eq 'L0') { continue }
    $argsList = @('python3','environment/accept.py',$name,'--level',$Level,'--variant',$Variant)
    if ($KeepWork) { $argsList += '--keep' }
    if ($Device) {
        $argsList += @('--device','--serial',$Serial,'--vision',$Vision)
        if ($BaseRun) { $argsList += @('--base-run',$BaseRun) }
    }
    & $wsl -Command $argsList
}
