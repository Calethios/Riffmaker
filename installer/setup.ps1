# Riffmaker setup: run by the installer after it copied Riffmaker's files (or by hand to repair).
# Installs Python 3.10 + Riffmaker's packages (with uv), then downloads the chosen parts.
# Every step can be run again: finished downloads are kept, interrupted ones continue.
param(
    [string]$Parts = "forge,dreamshaper,face_finder,person_finder",   # parts to download (components.json keys)
    [string]$ForgeDir = "",       # an existing Forge folder (instead of downloading Forge)
    [string]$OllamaExe = "",      # an existing ollama.exe
    [string]$FramePackDir = "",   # an existing FramePack folder
    [switch]$NoPause              # don't wait for Enter at the end (silent installs)
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"     # makes Invoke-WebRequest much faster
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Host.UI.RawUI.WindowTitle = "Riffmaker setup"

function Say($t) { Write-Host ""; Write-Host "=== $t" -ForegroundColor Cyan }
function Fail($t) {
    Write-Host ""; Write-Host "SETUP STOPPED: $t" -ForegroundColor Red
    Write-Host "Fix the problem (often: internet connection or disk space) and run 'Repair Riffmaker' from the"
    Write-Host "Start menu or installer\repair.bat. Everything already downloaded is kept."
    if (-not $NoPause) { Read-Host "Press Enter to close" }
    exit 1
}

New-Item -ItemType Directory -Force -Path "$Root\logs" | Out-Null
Start-Transcript -Path "$Root\logs\setup.log" -Append | Out-Null
try {
    New-Item -ItemType Directory -Force -Path "$Root\tools\uv", "$Root\logs" | Out-Null
    $uv = "$Root\tools\uv\uv.exe"
    if (-not (Test-Path $uv)) {
        Say "Downloading uv (the Python installer, 16 MB)"
        $zip = "$Root\tools\uv\uv.zip"
        Invoke-WebRequest "https://github.com/astral-sh/uv/releases/download/0.13.13/uv-x86_64-pc-windows-msvc.zip" -OutFile $zip -UseBasicParsing
        Expand-Archive $zip -DestinationPath "$Root\tools\uv" -Force
        Remove-Item $zip
    }
    $env:UV_PYTHON_INSTALL_DIR = "$Root\python"
    $env:UV_CACHE_DIR = "$Root\downloads\uv-cache"
    $env:UV_LINK_MODE = "copy"
    if (-not (Test-Path "$Root\venv\Scripts\python.exe")) {
        Say "Installing Python 3.10"
        # (newer Windows may refuse the folder shortcut uv makes at the end: then use the real folder)
        & $uv python install 3.10 --system-certs --no-bin --no-registry
        $base = Get-ChildItem "$Root\python" -Directory -Filter "cpython-3.10.*" |
            Where-Object { -not ($_.Attributes -band [IO.FileAttributes]::ReparsePoint) } |
            Sort-Object Name -Descending | Select-Object -First 1
        if (-not $base -or -not (Test-Path "$($base.FullName)\python.exe")) { throw "Python install failed" }
        # Python's own venv module, so the environment points at the real folder (uv venv would point at
        # the shortcut, which Windows 11 refuses with "untrusted mount point", os error 448)
        & "$($base.FullName)\python.exe" -m venv --without-pip "$Root\venv"
        if ($LASTEXITCODE) { throw "Making the Python environment failed" }
    }
    Say "Installing Riffmaker's Python packages (about 5 GB, can take 10-30 minutes)"
    & $uv pip install --system-certs --python "$Root\venv\Scripts\python.exe" --index-strategy unsafe-best-match -r "$Root\requirements.txt"
    if ($LASTEXITCODE) { throw "Installing the Python packages failed" }
    Remove-Item -Recurse -Force "$Root\downloads\uv-cache" -ErrorAction SilentlyContinue

    $py = "$Root\venv\Scripts\python.exe"
    if ($ForgeDir) { & $py -m riffmaker.components use forge "$ForgeDir" }
    if ($OllamaExe) { & $py -m riffmaker.components use ollama "$OllamaExe" }
    if ($FramePackDir) { & $py -m riffmaker.components use framepack "$FramePackDir" }

    $list = @($Parts -split "," | Where-Object { $_ })
    if ($ForgeDir) {
        # an existing Forge: only add Riffmaker's fix and the models it is missing
        Say "Checking your Forge"
        & $py -m riffmaker.components patch-forge
        if ($LASTEXITCODE) { throw "Couldn't prepare your Forge" }
        $list = @($list | Where-Object { $_ -ne "forge" })
        & $py -c "from riffmaker import components as c; m = c.manifest()['forge']; [c.download(f['url'], c._expand(f['dest']), f['sha256'], f['bytes'], label=f['dest'].split('/')[-1]) for f in m['files']]"
        if ($LASTEXITCODE) { throw "Downloading Forge's add-ons failed" }
    }
    if ($OllamaExe) { $list = @($list | Where-Object { $_ -ne "ollama" }) + @("ollama") }   # pulls the story AI only
    if ($FramePackDir) { $list = @($list | Where-Object { $_ -ne "framepack" }) + @("framepack") }  # its models only
    if ($list.Count) {
        Say "Downloading the parts you chose: $($list -join ', ')"
        & $py -m riffmaker.components install @list
        if ($LASTEXITCODE) { throw "A part failed to install (see the message above)" }
    }
    Say "Done"
    & $py -m riffmaker.components status
    Write-Host ""
    Write-Host "Riffmaker is ready. Start it with the 'Riffmaker' shortcut on your desktop." -ForegroundColor Green
    if (-not $NoPause) { Read-Host "Press Enter to close" }
} catch {
    Fail $_.Exception.Message
}
