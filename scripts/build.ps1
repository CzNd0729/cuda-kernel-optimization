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
$SrcDir   = Join-Path $RepoRoot "src"
$TestsDir = Join-Path $RepoRoot "tests"
$BenchDir = Join-Path $RepoRoot "bench"
$ResultsDir = Join-Path $RepoRoot "results"

$NvccFlags = @(
    "-std=c++20",
    "-arch=$Arch",
    "-lineinfo",
    "-Xcompiler=/utf-8",
    "-Xcompiler=/EHsc",
    "-Xcompiler=/W4",
    # CUDA 13 的 CCCL / CUB 头文件要求标准一致性预处理器。
    "-Xcompiler=/Zc:preprocessor",
    "-Xcompiler=/MD",
    "-Xcompiler=/Zi",
    # 多个 .cu 并行编译时共享同一个 PDB，/FS 允许串行写入。
    "-Xcompiler=/FS"
)

# 测试文件放在 tests/<family>/ 下，链接 src/<family>/ 的全部源码。
# kernel 家族由 src/ 下的子目录决定（common 只放公共头文件）。
function Get-KernelFamilies {
    if (-not (Test-Path $SrcDir)) { return @() }
    return @(Get-ChildItem $SrcDir -Directory |
             Where-Object { $_.Name -ne "common" } |
             Sort-Object Name | ForEach-Object { $_.Name })
}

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

# ---------------------------------------------------------------- 编译

function Invoke-NvccBuild {
    param(
        [string[]]$Sources,
        [string[]]$IncludeDirs,
        [string]$OutputName
    )

    New-Item -ItemType Directory -Force $BinDir | Out-Null
    $exe = Join-Path $BinDir "$OutputName.exe"

    $nvccArgs = @($NvccFlags)
    foreach ($dir in $IncludeDirs) { $nvccArgs += "-I$dir" }
    $nvccArgs += $Sources
    $nvccArgs += @("-lcublas", "-o", $exe)

    $code = Invoke-NativeCommand { & $script:Nvcc @nvccArgs }
    if ($code -ne 0) { throw "编译失败：$OutputName" }
    return $exe
}

function Get-SourceFiles {
    param([string]$Dir)

    if (-not (Test-Path $Dir)) { return @() }
    return @(Get-ChildItem $Dir -Recurse -Filter *.cu -File |
             Sort-Object FullName | ForEach-Object { $_.FullName })
}

# ---------------------------------------------------------------- 测试

function Invoke-Tests {
    $testFiles = @(Get-ChildItem $TestsDir -Recurse -Filter *_test.cu -File -ErrorAction SilentlyContinue |
                   Sort-Object FullName)
    if ($testFiles.Count -eq 0) {
        Write-Host "没有找到测试文件（tests/<family>/*_test.cu）。" -ForegroundColor Yellow
        return
    }

    foreach ($testFile in $testFiles) {
        $name = [System.IO.Path]::GetFileNameWithoutExtension($testFile.Name)
        $family = Split-Path -Leaf $testFile.DirectoryName
        $families = Get-KernelFamilies
        if ($families -notcontains $family) {
            throw "测试文件必须放在 tests/<family>/ 下（family 可选：$($families -join ', ')）：$($testFile.FullName)"
        }
        $sources = @($testFile.FullName) + (Get-SourceFiles (Join-Path $SrcDir $family))
        $includes = @($SrcDir, $TestsDir, $BenchDir)

        Write-Host ""
        Write-Host "=== 编译 $name ===" -ForegroundColor Cyan
        $exe = Invoke-NvccBuild -Sources $sources -IncludeDirs $includes -OutputName $name

        Write-Host "=== 运行 $name ===" -ForegroundColor Cyan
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
    $benchSource = Join-Path $BenchDir "bench.cu"
    if (-not (Test-Path $benchSource)) {
        Write-Host "没有找到 bench/bench.cu，跳过。" -ForegroundColor Yellow
        return
    }

    $sources = @($benchSource) + (Get-SourceFiles $SrcDir)
    $includes = @($SrcDir, $BenchDir)

    Write-Host ""
    Write-Host "=== 编译 bench ===" -ForegroundColor Cyan
    $exe = Invoke-NvccBuild -Sources $sources -IncludeDirs $includes -OutputName "bench"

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
        Invoke-Tests
    }
    "bench" {
        Initialize-MsvcEnv
        Initialize-Cuda
        Invoke-Bench
    }
    "all" {
        Initialize-MsvcEnv
        Initialize-Cuda
        Invoke-Tests
        Invoke-Bench
    }
    default {
        throw "未知目标：$Target（可选 test / bench / all / clean）"
    }
}
