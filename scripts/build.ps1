#Requires -Version 5.1
<#
.SYNOPSIS
    构建与运行入口：正确性测试、基准程序。

.DESCRIPTION
    test  编译并运行 tests/ 下的全部测试
    bench 编译并运行 bench/bench.cu
    all   test + bench
    clean 删除 build/

.EXAMPLE
    .\scripts\build.ps1 test
    .\scripts\build.ps1 test -Sanitize
    .\scripts\build.ps1 bench -Suite reduction
    .\scripts\build.ps1 all
    .\scripts\build.ps1 clean
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [string]$Target = "all",

    [string]$Suite = "all",

    [switch]$Sanitize,

    [string]$Arch = "native"
)

$ErrorActionPreference = "Stop"

# 中文 Windows 控制台默认 GBK，程序按 UTF-8 输出会乱码。
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false
[Console]::InputEncoding  = New-Object System.Text.UTF8Encoding $false

$RepoRoot = Split-Path -Parent $PSScriptRoot
$BuildDir = Join-Path $RepoRoot "build"
$BinDir   = Join-Path $BuildDir "bin"
$TestsDir = Join-Path $RepoRoot "tests"
$ResultsDir = Join-Path $RepoRoot "results"

# ---------------------------------------------------------------- MSVC 环境

function Initialize-MsvcEnv {
    if ($env:__CUDA_KERNEL_OPT_MSVC_READY -eq "1") { return }

    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) {
        throw "找不到 vswhere.exe —— 请先安装 Visual Studio 生成工具（含 C++ 桌面开发）。"
    }

    $vsPath = & $vswhere -latest -products * `
        -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
        -property installationPath 2>$null
    if (-not $vsPath) {
        throw "VS 已安装但缺少 C++ 工具链，请勾选「使用 C++ 的桌面开发」。"
    }
    $script:VsPath = $vsPath

    $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
    if (-not (Test-Path $vcvars)) { throw "找不到 vcvars64.bat：$vcvars" }

    Write-Host "初始化 MSVC 环境..." -ForegroundColor DarkGray
    $envLines = cmd /c "`"$vcvars`" >nul 2>&1 && set"
    foreach ($line in $envLines) {
        if ($line -match '^([^=]+)=(.*)$') {
            Set-Item -Path ("env:" + $matches[1]) -Value $matches[2] -ErrorAction SilentlyContinue
        }
    }
    $env:__CUDA_KERNEL_OPT_MSVC_READY = "1"
}

# ---------------------------------------------------------------- CUDA 环境

function Find-CudaRoot {
    $candidates = @()

    if ($env:CUDA_PATH) { $candidates += $env:CUDA_PATH }

    $installRoots = @()
    if ($env:ProgramFiles) {
        $installRoots += (Join-Path $env:ProgramFiles "NVIDIA GPU Computing Toolkit\CUDA")
    }
    if (${env:ProgramFiles(x86)}) {
        $installRoots += (Join-Path ${env:ProgramFiles(x86)} "NVIDIA GPU Computing Toolkit\CUDA")
    }
    foreach ($root in $installRoots) {
        if (-not (Test-Path $root)) { continue }
        $candidates += $root
        Get-ChildItem $root -Directory -ErrorAction SilentlyContinue |
            ForEach-Object { $candidates += $_.FullName }
    }

    $nvccOnPath = Get-Command nvcc -ErrorAction SilentlyContinue
    if ($nvccOnPath) {
        $candidates += (Split-Path -Parent (Split-Path -Parent $nvccOnPath.Source))
    }

    foreach ($candidate in ($candidates | Select-Object -Unique)) {
        if ($candidate -and (Test-Path (Join-Path $candidate "bin\nvcc.exe"))) {
            return $candidate
        }
    }
    return $null
}

function Initialize-Cuda {
    $root = Find-CudaRoot
    if (-not $root) {
        throw "找不到 nvcc —— 请安装 CUDA Toolkit 或设置 CUDA_PATH。"
    }

    $script:Nvcc = Join-Path $root "bin\nvcc.exe"
    $script:CudaRoot = $root

    $sanCandidates = @(
        (Join-Path $root "compute-sanitizer\compute-sanitizer.exe"),
        (Join-Path $root "bin\compute-sanitizer.exe")
    )
    $script:ComputeSanitizer = $sanCandidates |
        Where-Object { Test-Path $_ } |
        Select-Object -First 1

    # nvcc 的 EDG 前端在中文 Windows 上默认按 GBK 解码源码，UTF-8 中文会被截断。
    $env:EDG_DEFAULT_SYSTEM_LOCALE = ".UTF8"

    $versionLine = (& $script:Nvcc --version 2>&1 | Select-String 'release').Line
    Write-Host "CUDA: $root  ($versionLine)" -ForegroundColor DarkGray
}

# ---------------------------------------------------------------- CMake

function Find-CMake {
    $cmakeOnPath = Get-Command cmake -ErrorAction SilentlyContinue
    if ($cmakeOnPath) { return $cmakeOnPath.Source }

    if ($script:VsPath) {
        $bundled = Join-Path $script:VsPath "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
        if (Test-Path $bundled) { return $bundled }
    }

    throw "找不到 cmake —— 请安装 CMake 并加入 PATH（Visual Studio 安装器中勾选「用于 Windows 的 C++ CMake 工具」亦可）。"
}

function Find-Ninja {
    $ninjaOnPath = Get-Command ninja -ErrorAction SilentlyContinue
    if ($ninjaOnPath) { return $ninjaOnPath.Source }

    if ($script:VsPath) {
        $bundled = Join-Path $script:VsPath "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
        if (Test-Path $bundled) { return $bundled }
    }
    return $null
}

function Resolve-CudaArchitecture {
    param([string]$Value)

    if ($Value -eq "native") { return "native" }
    # nvcc 写法 sm_86 -> CMake 的 CMAKE_CUDA_ARCHITECTURES 写法 86
    return ($Value -replace '^sm_', '')
}

function Initialize-CMakeProject {
    $script:CMake = Find-CMake
    $cudaArch = Resolve-CudaArchitecture $Arch

    Write-Host "配置 CMake（CUDA 架构：$cudaArch）..." -ForegroundColor DarkGray
    $cmakeArgs = @(
        "-S", $RepoRoot,
        "-B", $BuildDir,
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_CUDA_COMPILER=$script:Nvcc",
        "-DCMAKE_CUDA_ARCHITECTURES=$cudaArch"
    )
    # Windows 的 Visual Studio 生成器要求安装 NVIDIA 的 VS 集成组件；
    # Ninja 只需要 vcvars 提供的 cl.exe，且不绑定编译器（Linux 同样可用）。
    $ninja = Find-Ninja
    if ($ninja) {
        $cmakeArgs += @("-G", "Ninja", "-DCMAKE_MAKE_PROGRAM=$ninja")
    }
    $code = Invoke-NativeCommand { & $script:CMake @cmakeArgs }
    if ($code -ne 0) { throw "CMake 配置失败" }
}

function Invoke-CMakeBuild {
    param([string[]]$Targets = @())

    $cmakeArgs = @("--build", $BuildDir, "--config", "Release", "--parallel")
    if ($Targets.Count -gt 0) {
        $cmakeArgs += "--target"
        $cmakeArgs += $Targets
    }
    $code = Invoke-NativeCommand { & $script:CMake @cmakeArgs }
    if ($code -ne 0) { throw "编译失败：$($Targets -join ', ')" }
}

# ---------------------------------------------------------------- 进程

function Invoke-NativeCommand {
    param([scriptblock]$Block)

    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $Block | Out-Host
        return $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prev
    }
}

# 处理 PowerShell 5.1 把原生命令 stderr 包成 ErrorRecord 的问题。
function Invoke-Program {
    param(
        [string]$Path,
        [string[]]$Arguments = @()
    )

    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $Path @Arguments 2>&1 | ForEach-Object {
            if ($_ -is [System.Management.Automation.ErrorRecord]) { $_.Exception.Message }
            else { "$_" }
        } | Out-Host
        return $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prev
    }
}

# ---------------------------------------------------------------- 测试

function Invoke-Tests {
    $testFiles = @(Get-ChildItem $TestsDir -Recurse -Filter *_test.cu -File -ErrorAction SilentlyContinue |
                   Sort-Object FullName)
    if ($testFiles.Count -eq 0) {
        Write-Host "没有找到测试文件（tests/<family>/*_test.cu）。" -ForegroundColor Yellow
        return
    }

    $names = @()
    foreach ($testFile in $testFiles) {
        $name = [System.IO.Path]::GetFileNameWithoutExtension($testFile.Name)
        $family = Split-Path -Leaf $testFile.DirectoryName
        if (-not (Test-Path (Join-Path $RepoRoot "src\$family"))) {
            throw "测试文件必须放在 tests/<family>/ 下，且 src/<family>/ 存在：$($testFile.FullName)"
        }
        $names += $name
    }

    Write-Host ""
    Write-Host "=== 编译测试 ===" -ForegroundColor Cyan
    Invoke-CMakeBuild -Targets $names

    foreach ($name in $names) {
        Write-Host ""
        Write-Host "=== 运行 $name ===" -ForegroundColor Cyan
        $exe = Join-Path $BinDir "$name.exe"
        if (-not (Test-Path $exe)) { throw "找不到可执行文件：$exe" }
        if ($Sanitize) {
            if (-not $script:ComputeSanitizer) {
                throw "找不到 compute-sanitizer，无法使用 -Sanitize。"
            }
            $code = Invoke-Program -Path $script:ComputeSanitizer `
                -Arguments @("--tool", "memcheck", "--error-exitcode", "1", $exe)
            if ($code -ne 0) { throw "测试失败（sanitizer）：$name" }
        }
        else {
            $code = Invoke-Program -Path $exe
            if ($code -ne 0) { throw "测试失败：$name" }
        }
    }
}

# ---------------------------------------------------------------- 基准

function Invoke-Bench {
    if (-not (Test-Path (Join-Path $RepoRoot "bench\bench.cu"))) {
        Write-Host "没有找到 bench/bench.cu，跳过。" -ForegroundColor Yellow
        return
    }

    Write-Host ""
    Write-Host "=== 编译 bench ===" -ForegroundColor Cyan
    Invoke-CMakeBuild -Targets @("bench")

    $exe = Join-Path $BinDir "bench.exe"
    if (-not (Test-Path $exe)) { throw "找不到可执行文件：$exe" }
    Write-Host "=== 运行 bench ($Suite) ===" -ForegroundColor Cyan
    $code = Invoke-Program -Path $exe -Arguments @($Suite, "--out-dir", $ResultsDir)
    if ($code -ne 0) { throw "bench 运行失败" }
}

# ---------------------------------------------------------------- 入口

switch ($Target) {
    "clean" {
        if (Test-Path $BuildDir) {
            Remove-Item -Recurse -Force $BuildDir
            Write-Host "已删除 build/。" -ForegroundColor Green
        }
        else {
            Write-Host "build/ 不存在。" -ForegroundColor DarkGray
        }
    }
    "test" {
        Initialize-MsvcEnv
        Initialize-Cuda
        Initialize-CMakeProject
        Invoke-Tests
    }
    "bench" {
        Initialize-MsvcEnv
        Initialize-Cuda
        Initialize-CMakeProject
        Invoke-Bench
    }
    "all" {
        Initialize-MsvcEnv
        Initialize-Cuda
        Initialize-CMakeProject
        Invoke-Tests
        Invoke-Bench
    }
    default {
        throw "未知目标：$Target（可选 test / bench / all / clean）"
    }
}
