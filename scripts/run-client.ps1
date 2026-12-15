# 本地启动客户端（开发用）
# 用法：
#   powershell -File scripts\run-client.ps1
#   powershell -File scripts\run-client.ps1 --source video --video fixtures\test-videos\thumb-up-label.avi
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ClientArgs
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

& "$PSScriptRoot\project-python.ps1" main.py @ClientArgs
exit $LASTEXITCODE
