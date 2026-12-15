# Build both standalone feedback windows using the Windows .NET Framework compiler.
$ErrorActionPreference = 'Stop'
$source = Join-Path (Split-Path -Parent $PSScriptRoot) 'demo-programs'
$compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework\v4.0.30319\csc.exe'
if (-not (Test-Path -LiteralPath $compiler)) { throw '.NET Framework 4 compiler not found.' }
foreach ($name in 'ThumbUp', 'BookOpen') {
    $target = Join-Path $source "$name.exe"
    $symbol = if ($name -eq 'BookOpen') { 'BOOK' } else { 'THUMB' }
    & $compiler /nologo /target:winexe /optimize+ /codepage:65001 "/define:$symbol" "/out:$target" (Join-Path $source 'Feedback.cs')
    if ($LASTEXITCODE -ne 0) { throw "Could not build $name.exe" }
}
