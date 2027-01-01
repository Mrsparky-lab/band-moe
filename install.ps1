# Tested on Windows Server 2025 without a graphics card. Not yet with one. See WINDOWS.md.
# Installs everything into .\.venv and runs the self-test. Needs 64-bit Windows 10 or 11, an NVIDIA driver (580 or newer)
# and Python 3.12 to 3.14 from python.org. No compiler and no administrator rights. Nothing outside this folder is changed,
# except that pip keeps its usual download cache.
#   powershell -ExecutionPolicy Bypass -File install.ps1
#   ... -File install.ps1 -Python C:\path\to\python.exe     uses that Python
#   ... -File install.ps1 -NoCard                           for a computer without an NVIDIA card: everything but the card's own checks
param([string]$Python = "", [switch]$NoCard)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

function Stop-Install($message) { Write-Host "STOPPED: $message" -ForegroundColor Red; exit 1 }
function Invoke-Step($name, $program, [string[]]$arguments) {
    Write-Host "== $name"
    & $program @arguments
    if ($LASTEXITCODE -ne 0) { Stop-Install "$name did not work (exit code $LASTEXITCODE)" }
}

if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -eq "ARM64") { Stop-Install "needs 64-bit Windows on an Intel or AMD processor" }
if (-not $NoCard) {
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { Stop-Install "nvidia-smi was not found: install the NVIDIA driver from https://www.nvidia.com/drivers" }
    $card = @(& nvidia-smi --query-gpu=driver_version,compute_cap --format=csv,noheader)[0] -split ","
    if ($LASTEXITCODE -ne 0 -or $card.Count -ne 2) { Stop-Install "nvidia-smi does not work: reinstall the NVIDIA driver" }
    if ([int]($card[0].Trim() -split "\.")[0] -lt 580) { Stop-Install "the NVIDIA driver is version $($card[0].Trim()), this needs 580 or newer" }
    if ([int]($card[1].Trim() -split "\.")[0] -lt 8) { Stop-Install "needs an RTX 30 card or newer" }
}
foreach ($dll in "msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll") {
    if (-not (Test-Path -LiteralPath (Join-Path $env:SystemRoot "System32\$dll"))) {
        Stop-Install "Microsoft's Visual C++ runtime is missing: install https://aka.ms/vs/17/release/vc_redist.x64.exe and start again"
    }
}

# the first Python that fits. The one from the Microsoft Store is skipped: its packaging gets in the way
$check = "import struct, sys; sys.exit(not ((3, 12) <= sys.version_info[:2] <= (3, 14) and struct.calcsize('P') == 8 and 'WindowsApps' not in sys.base_prefix and 'free-threading' not in sys.version))"
$found = $null
if ($Python) { $candidates = @(, @($Python)) } else { $candidates = @(@("py", "-3.12"), @("py", "-3.13"), @("py", "-3.14"), @("python")) }
foreach ($c in $candidates) {
    if (-not (Get-Command $c[0] -ErrorAction SilentlyContinue)) { continue }
    $extra = @($c | Select-Object -Skip 1)
    try { & $c[0] @extra -c $check 2>$null } catch { continue }
    if ($LASTEXITCODE -eq 0) { $found = $c; break }
}
if (-not $found) { Stop-Install "needs Python 3.12 to 3.14, 64-bit, from https://www.python.org/downloads/windows/ (not the Microsoft Store one)" }

$extra = @($found | Select-Object -Skip 1)
Invoke-Step "making .venv" $found[0] ($extra + @("-m", "venv", ".venv"))
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$tag = & $py -c "import sys; print('cp%d%d' % sys.version_info[:2])"
$sha = @{     # as published with the release
    cp312 = "0cd6b69e53703005614526c8e770dfc2b2a89c190e1b42ca36cb99e8a8cddc84"
    cp313 = "c4570e94ed08c592769024f8861407115a7df35f9c2757fa6aeedf46d666913b"
    cp314 = "0f3fe4011fec98f0fe4faaa35ba810a82c26b1133cca6db38307f968f6b7311b"
}[$tag]
$engine = "https://github.com/turboderp-org/exllamav3/releases/download/v1.7.6/exllamav3-1.7.6%2Bcu132.torch2.13.0-$tag-$tag-win_amd64.whl#sha256=$sha"
Invoke-Step "updating pip" $py @("-m", "pip", "install", "--upgrade", "pip")
Invoke-Step "installing PyTorch (1.9 GB)" $py @("-m", "pip", "install", "torch==2.13.0", "--index-url", "https://download.pytorch.org/whl/cu132")
Invoke-Step "installing the other packages" $py @("-m", "pip", "install", "-r", "requirements-windows.txt")
Invoke-Step "installing ExLlamaV3 1.7.6 (150 MB)" $py @("-m", "pip", "install", $engine)
Invoke-Step "loading ExLlamaV3 and our plug-in" $py @("-c", "import exllamav3, band_moe; band_moe.install()")
if ($NoCard) {
    Invoke-Step "compiling our kernels for RTX 30, 40 and 50" $py @("-m", "band_moe.runtime", "8.6", "8.9", "12.0")
    Invoke-Step "self-test without the card" $py @("tests\selftest.py", "--cpu")
} else {
    Invoke-Step "self-test" $py @("tests\selftest.py")
}
Write-Host "INSTALLED. WINDOWS.md has the next step: the model download." -ForegroundColor Green
