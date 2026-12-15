# 用 PyInstaller 目录模式构建 Windows 客户端发布目录（README §8）
# 用法：powershell -ExecutionPolicy Bypass -File scripts\build-client.ps1
# 产物：dist\TeachableReality\TeachableReality.exe，双击即可运行
# 注意：TensorFlow 体积大，构建需要几分钟；首次运行需放行未签名 DLL（Smart App Control）。
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$python = Join-Path $PSScriptRoot 'project-python.ps1'
& $python -c "import PyInstaller" 2>$null
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller is missing. Run .\scripts\project-python.ps1 -m pip install pyinstaller"
}

& "$PSScriptRoot\build-demos.ps1"
$name = "TeachableReality"
$dist = Join-Path $root "dist\$name"
foreach ($folder in 'data', 'results') {
    $userFiles = Join-Path $dist $folder
    if ((Test-Path -LiteralPath $userFiles) -and (Get-ChildItem -Force -LiteralPath $userFiles)) {
        throw "Back up and move $userFiles before rebuilding. PyInstaller replaces the output directory."
    }
}
$sep = ";"
$data = @(
    "backend/sample_project.json${sep}backend",
    "models${sep}models",
    "demo-programs${sep}demo-programs"
)

$arguments = @(
    "--noconfirm", "--clean", "--onedir", "--windowed",
    "--name", $name,
    "--paths", ".",
    "--hidden-import", "PySide6.QtCore",
    "--hidden-import", "PySide6.QtGui",
    "--hidden-import", "PySide6.QtWidgets",
    "--collect-submodules", "backend",
    "--collect-submodules", "frontend",
    "--collect-submodules", "camera",
    "--hidden-import", "keras",
    "--copy-metadata", "keras",
    "--collect-data", "keras",
    "--collect-data", "tensorflow"
)
foreach ($item in $data) { $arguments += @("--add-data", $item) }

# An absolute Conda interpreter alone does not put its native DLLs on PyInstaller's search path.
$prefix = & $python -c "import sys; print(sys.prefix)"
$bin = Join-Path $prefix 'Library\bin'
$originalPath = $env:PATH
try {
    if (Test-Path -LiteralPath $bin -PathType Container) {
        $env:PATH = "$bin;$originalPath"
    }
    & $python -m PyInstaller @arguments main.py
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed" }
} finally {
    $env:PATH = $originalPath
}

# 示例程序和模型放在主程序旁边，方便用户直接绑定、也便于替换
Copy-Item -Recurse -Force (Join-Path $root "demo-programs") $dist
New-Item -ItemType Directory -Force -Path (Join-Path $dist "models\mobilenetv3-small") | Out-Null
if (Test-Path (Join-Path $root "models\mobilenetv3-small\saved_model.pb")) {
    Copy-Item -Recurse -Force (Join-Path $root "models\mobilenetv3-small\*") (Join-Path $dist "models\mobilenetv3-small")
} else {
    Write-Host "提示：models\mobilenetv3-small 还没有 SavedModel，发布目录仅含占位说明。"
}
New-Item -ItemType Directory -Force -Path (Join-Path $dist "data") | Out-Null

Write-Host "构建完成：$dist"
Write-Host "断网验收请参考 README 第 6 节；项目数据会写入 $dist\data。"
