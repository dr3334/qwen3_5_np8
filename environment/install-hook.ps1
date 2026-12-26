# 仅配置此共享仓库。不覆盖已有自定义 hooks 或全局设置。
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$root = Split-Path $PSScriptRoot -Parent
$destination = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot 'hooks')).Path.Replace('\','/')
$current = & git -C $root config --get core.hooksPath
if ($LASTEXITCODE -gt 1) { throw '读取 hooksPath 失败' }
if ($current -eq $destination) { Write-Output "已启用 $current"; return }
if ($current) { throw "已有自定义 hooksPath，保留 $current" }
$old = @(Get-ChildItem -LiteralPath (Join-Path $root '.git/hooks') -File -Force | Where-Object Name -NotLike '*.sample')
if ($old.Count) { throw "存在自定义 Git 钩子，保留 $($old.Name)" }
& git -C $root config --local core.hooksPath $destination
if ($LASTEXITCODE -ne 0) { throw '写入本仓库配置失败' }
Write-Output "已启用本地 Git 钩子 $destination"
