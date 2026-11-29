# ===========================================================================
# Text2SQL Assistant -- Windows environment bootstrap
#
# Creates two isolated virtual environments at the repository root:
#   .venv-train  training / evaluation / merge  (PyTorch CUDA 12.1)
#   .venv-app    Streamlit deployment           (llama-cpp-python CPU)
#
# Usage (from the text2sql folder):
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
#   .\setup_env.ps1                 # both environments
#   .\setup_env.ps1 -Only train     # training only
#   .\setup_env.ps1 -Only app       # app only
#
# The script is idempotent: re-running it upgrades packages in place and does
# not delete an existing valid environment.
# ===========================================================================
#Requires -Version 5.1

[CmdletBinding()]
param(
    [ValidateSet('all', 'train', 'app')]
    [string]$Only = 'all'
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $Root

function Get-PythonLauncher {
    foreach ($version in @('3.11', '3.10')) {
        $exe = & py "-$version" -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $exe) {
            return [pscustomobject]@{
                Version  = $version
                Launcher = "-$version"
                Exe      = ($exe | Select-Object -First 1).Trim()
            }
        }
    }
    throw @"
Python 3.10 or 3.11 was not found via the 'py' launcher.
Install Python 3.11 from https://www.python.org/downloads/ and tick
"Add python.exe to PATH" / the py launcher. Do NOT use Python 3.12+:
bitsandbytes and llama-cpp-python wheels are unreliable there.
"@
}

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [Parameter(Mandatory = $true)][string[]]$Arguments
    )
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE`: $FilePath $($Arguments -join ' ')"
    }
}

function Ensure-Venv {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][string]$Launcher
    )
    $venvPath = Join-Path $Root $Name
    $python = Join-Path $venvPath 'Scripts\python.exe'

    if (Test-Path $python) {
        $version = (& $python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')").Trim()
        if ($version -notin @('3.10', '3.11')) {
            Write-Warning "$Name uses Python $version; recreating it with Python $Launcher."
            Remove-Item -Recurse -Force $venvPath
        }
        else {
            Write-Host "[ok] Re-using $Name (Python $version)"
            return $python
        }
    }

    Write-Host "[..] Creating $Name with Python $Launcher"
    Invoke-Checked 'py' @($Launcher, '-m', 'venv', $venvPath) | Out-Host
    return $python
}

function Update-Pip {
    param([Parameter(Mandatory = $true)][string]$Python)
    Write-Host "[..] Upgrading pip / wheel / setuptools"
    Invoke-Checked $Python @('-m', 'pip', 'install', '--upgrade', 'pip', 'wheel', 'setuptools') | Out-Host
}

function Install-TrainEnvironment {
    Write-Host "`n=== .venv-train (training + evaluation) ==="
    $trainPython = Ensure-Venv -Name '.venv-train' -Launcher $py.Launcher
    Update-Pip -Python $trainPython

    # Torch MUST be installed before requirements-train.txt; the file
    # deliberately does not list torch (see the comment at its top).
    Write-Host "[..] Installing PyTorch 2.5.1 + CUDA 12.1 (separate index)"
    Invoke-Checked $trainPython @(
        '-m', 'pip', 'install', 'torch==2.5.1',
        '--index-url', 'https://download.pytorch.org/whl/cu121',
        '--retries', '10', '--timeout', '120', '--resume-retries', '20'
    ) | Out-Host

    Write-Host "[..] Installing requirements-train.txt"
    Invoke-Checked $trainPython @('-m', 'pip', 'install', '-r', 'requirements-train.txt') | Out-Host

    Write-Host "[..] Verifying PyTorch / CUDA"
    & $trainPython -c @"
import torch
print('torch:', torch.__version__)
print('cuda_available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('gpu:', torch.cuda.get_device_name(0))
    print('capability:', torch.cuda.get_device_capability(0))
else:
    print('gpu: N/A (CPU-only torch or driver problem)')
"@
    if ($LASTEXITCODE -ne 0) {
        throw "PyTorch verification failed."
    }
    Write-Host "[ok] .venv-train ready"
}

function Install-AppEnvironment {
    Write-Host "`n=== .venv-app (Streamlit deployment) ==="
    $appPython = Ensure-Venv -Name '.venv-app' -Launcher $py.Launcher
    Update-Pip -Python $appPython

    Write-Host "[..] Installing the prebuilt llama-cpp-python CPU wheel"
    $wheelInstalled = $true
    try {
        Invoke-Checked $appPython @(
            '-m', 'pip', 'install', 'llama-cpp-python==0.3.2',
            '--extra-index-url', 'https://abetlen.github.io/llama-cpp-python/whl/cpu',
            '--only-binary=llama-cpp-python'
        ) | Out-Host
    }
    catch {
        $wheelInstalled = $false
        Write-Warning "Prebuilt CPU wheel not available: $($_.Exception.Message)"
        Write-Warning "Trying a source build. Install CMake and Visual Studio Build Tools (C++ workload) if this fails."
        $env:CMAKE_ARGS = '-DGGML_NATIVE=OFF'
        Invoke-Checked $appPython @('-m', 'pip', 'install', 'llama-cpp-python==0.3.2') | Out-Host
    }

    Write-Host "[..] Installing requirements.txt"
    Invoke-Checked $appPython @('-m', 'pip', 'install', '-r', 'requirements.txt') | Out-Host

    Write-Host "[..] Verifying app imports"
    & $appPython -c "import streamlit, llama_cpp, sqlglot; print('streamlit:', streamlit.__version__); print('llama_cpp:', llama_cpp.__version__); print('sqlglot:', sqlglot.__version__)"
    if ($LASTEXITCODE -ne 0) {
        throw "App verification failed."
    }
    if (-not $wheelInstalled) {
        Write-Warning "llama-cpp-python was built from source; expect a slow first import."
    }
    Write-Host "[ok] .venv-app ready"
}

try {
    $py = Get-PythonLauncher
    Write-Host "Using Python $($py.Version): $($py.Exe)"

    if ($Only -in @('all', 'train')) {
        Install-TrainEnvironment
    }
    if ($Only -in @('all', 'app')) {
        Install-AppEnvironment
    }

    Write-Host "`n============================================================"
    Write-Host "Setup complete."
    Write-Host ""
    Write-Host "Activate the training environment:"
    Write-Host "  .\.venv-train\Scripts\Activate.ps1"
    Write-Host "  # training, evaluation, merging, pytest"
    Write-Host ""
    Write-Host "Activate the app environment:"
    Write-Host "  .\.venv-app\Scripts\Activate.ps1"
    Write-Host "  # streamlit run app/streamlit_app.py"
    Write-Host ""
    Write-Host "Quick checks:"
    Write-Host "  .\.venv-train\Scripts\python.exe -m pytest -q"
    Write-Host "  .\.venv-train\Scripts\python.exe data\prepare_data.py --config config\train.yaml"
    Write-Host "============================================================"
}
finally {
    Pop-Location
}
