$ErrorActionPreference = 'Stop'
Set-Location -Path $PSScriptRoot

$venvPy = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$venvPip = Join-Path $PSScriptRoot '.venv\Scripts\pip.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:NUMEXPR_NUM_THREADS = '1'
$env:TOKENIZERS_PARALLELISM = 'false'

function Find-SystemPython {
    foreach ($cand in @(@('python'), @('py', '-3'))) {
        try {
            $exe = $cand[0]
            $extra = if ($cand.Count -gt 1) { $cand[1..($cand.Count - 1)] } else { @() }
            & $exe @extra -c "import sys; assert sys.version_info >= (3, 10)" 2>$null | Out-Null
            if ($LASTEXITCODE -eq 0) { return $cand }
        } catch {}
    }
    return $null
}

$needSetup = $false
$needDeps = $false

if (-not (Test-Path $venvPy)) {
    $needSetup = $true
} else {
    & $venvPy --version 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Write-Host '[WARN] Folder .venv berasal dari laptop lain atau tidak cocok dengan Python di laptop ini.' -ForegroundColor Yellow
        Write-Host '[INFO] Menghapus .venv lama dan membuat ulang otomatis...' -ForegroundColor Cyan
        Remove-Item -Recurse -Force (Join-Path $PSScriptRoot '.venv') -ErrorAction SilentlyContinue
        $needSetup = $true
    } else {
        & $venvPy -c "import importlib.util as u; assert all(u.find_spec(m) for m in ('fastapi','uvicorn','sklearn','transformers','torch'))" 2>$null | Out-Null
        if ($LASTEXITCODE -ne 0) { $needDeps = $true }
    }
}

if ($needSetup) {
    $sysPy = Find-SystemPython
    if (-not $sysPy) {
        Write-Host '[ERROR] Python 3.10+ belum ditemukan di laptop ini.' -ForegroundColor Red
        Write-Host '        Unduh di https://www.python.org/downloads/ dan centang "Add python.exe to PATH".' -ForegroundColor Yellow
        exit 1
    }
    $exe = $sysPy[0]
    $extra = if ($sysPy.Count -gt 1) { $sysPy[1..($sysPy.Count - 1)] } else { @() }
    Write-Host "[INFO] Membuat .venv menggunakan $($sysPy -join ' ')..." -ForegroundColor Cyan
    & $exe @extra -m venv .venv
    $needDeps = $true
}

if ($needDeps) {
    Write-Host '[INFO] Menginstal dependensi MotoRec dari requirements.txt...' -ForegroundColor Cyan
    & $venvPip install -r requirements.txt

    Write-Host '[INFO] Menginstal PyTorch CPU...' -ForegroundColor Cyan
    & $venvPip install torch --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) {
        Write-Host '[WARN] Mencoba instalasi torch standar...' -ForegroundColor Yellow
        & $venvPip install torch
    }
}

Write-Host '[INFO] Menjalankan MotoRec...' -ForegroundColor Green
& $venvPy run.py @args
