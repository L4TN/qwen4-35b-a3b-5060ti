# Start Qwen4-35B-A3B (qwen4.service -> Docker inside WSL2) from Windows and keep WSL2 alive.
# API: http://127.0.0.1:18080/v1   (web chat UI: http://127.0.0.1:18080/)
#   .\start-qwen4.ps1 [-Distro Ubuntu-24.04] [-Repo ~/llm-qwen4/qwen4-35b-a3b-5060ti]
param(
    [string]$Distro = 'Ubuntu-24.04',
    [string]$Repo = '~/llm-qwen4/qwen4-35b-a3b-5060ti'
)
$ErrorActionPreference = 'Stop'

# WSL2 stops its VM when no Windows process is attached to it: hold one, headless (no window).
# Any existing keepalive (this repo's or muse-glimmer-5060ti's) is reused.
$alive = Get-CimInstance Win32_Process -Filter "Name='wsl.exe'" | Where-Object { $_.CommandLine -match '(llm|muse)-keepalive' }
if (-not $alive) {
    Start-Process conhost.exe -ArgumentList "--headless wsl.exe -d $Distro -- bash -c 'exec -a llm-keepalive sleep infinity'" -WindowStyle Hidden
}

wsl.exe -d $Distro -- bash -lc "$Repo/scripts/start-qwen4.sh"
if ($LASTEXITCODE -ne 0) { throw "start-qwen4.sh failed (exit $LASTEXITCODE). Log: wsl -d $Distro -- tail -50 ~/llm-qwen4/bel-server.log" }
Write-Host 'Qwen4-35B-A3B pronto em http://127.0.0.1:18080/v1'
