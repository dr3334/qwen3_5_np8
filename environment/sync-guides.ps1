# 仅从已提交版本生成交接及安装单文件 Skill。-Check 不写入文件。
[CmdletBinding()]
param(
    [ValidateSet('main','qwen3.5-dense','lfm2.5','all')][string]$Model='all',
    [switch]$Check
)
$ErrorActionPreference='Stop'
$arguments=@('python3','environment/sync_guides.py',$Model)
if ($Model -in @('main','all')) {
    $file=Join-Path $env:USERPROFILE '.codex/skills/mtk-llm-sdk342/SKILL.md'
    $arguments+=@('--skill',$file)
}
if ($Check) { $arguments+='--check' }
& (Join-Path $PSScriptRoot 'invoke-wsl.ps1') -Command $arguments
