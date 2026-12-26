# PowerShell 7。使用参数数组、独立工作目录和关闭的标准输入，避免 CRLF 和 ADB 抢读。
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string[]]$Command,
    [string]$WorkingDirectory = (Split-Path $PSScriptRoot -Parent),
    [string]$LogFile
)
$ErrorActionPreference = 'Stop'
function ConvertTo-LinuxPath([string]$Value) {
    if ($Value -match '^([a-zA-Z]):[\\/](.*)$') {
        return "/mnt/$($Matches[1].ToLowerInvariant())/$($Matches[2].Replace('\','/'))"
    }
    return $Value
}
$start = [Diagnostics.ProcessStartInfo]::new()
$start.FileName = 'wsl.exe'
$start.UseShellExecute = $false
$start.CreateNoWindow = $true
$start.RedirectStandardInput = $true
$start.RedirectStandardOutput = $true
$start.RedirectStandardError = $true
$start.StandardOutputEncoding = [Text.UTF8Encoding]::new($false)
$start.StandardErrorEncoding = $start.StandardOutputEncoding
foreach ($arg in @('--distribution','Ubuntu-22.04-D','--cd',(ConvertTo-LinuxPath $WorkingDirectory),
    '--exec','env','PYTHONUTF8=1','PYTHONDONTWRITEBYTECODE=1','OPENBLAS_NUM_THREADS=1','OMP_NUM_THREADS=3') + $Command) {
    $start.ArgumentList.Add((ConvertTo-LinuxPath $arg))
}
if ($LogFile -and (Test-Path -LiteralPath $LogFile)) { throw "日志已存在 $LogFile" }
$process = [Diagnostics.Process]::Start($start)
try {
    $process.StandardInput.Close()
    $stdout = $process.StandardOutput.ReadToEndAsync()
    $stderr = $process.StandardError.ReadToEndAsync()
    $process.WaitForExit()
    $out = $stdout.GetAwaiter().GetResult()
    $err = $stderr.GetAwaiter().GetResult()
    if ($LogFile) {
        $fd = [IO.File]::Open([IO.Path]::GetFullPath($LogFile), [IO.FileMode]::CreateNew)
        try {
            $bytes = [Text.Encoding]::UTF8.GetBytes(($out + $err).Replace("`r`n","`n"))
            $fd.Write($bytes,0,$bytes.Length)
        } finally { $fd.Dispose() }
    }
    if ($out) { Write-Output $out.TrimEnd() }
    if ($err) { [Console]::Error.Write($err) }
    if ($process.ExitCode -ne 0) { throw "Ubuntu-22.04-D 返回 $($process.ExitCode)，命令 $($Command[0])" }
} finally { $process.Dispose() }
