# Use the local interpreter when pinned. Other checkouts keep their active Python.
$ErrorActionPreference = 'Stop'
$pin = Join-Path (Split-Path -Parent $PSScriptRoot) '.python-path.local'
$python = 'python'
if (Test-Path -LiteralPath $pin -PathType Leaf) {
    $python = (Get-Content -LiteralPath $pin -Encoding UTF8 -Raw).Trim()
    if (-not $python -or -not (Test-Path -LiteralPath $python -PathType Leaf)) {
        throw "Invalid Python interpreter in $pin"
    }
}
# Native programs use stderr for progress too. Propagate their actual exit status.
$ErrorActionPreference = 'Continue'
if ($MyInvocation.ExpectingInput) {
    $input | & $python @args
} else {
    & $python @args
}
exit $LASTEXITCODE
