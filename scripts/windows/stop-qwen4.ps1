# Stop Qwen4-35B-A3B. -ReleaseWsl also ends the keepalive so WSL2 can shut down and free its RAM.
param(
    [string]$Distro = 'Ubuntu-24.04',
    [string]$Repo = '~/llm-qwen4/qwen4-35b-a3b-5060ti',
    [switch]$ReleaseWsl
)
wsl.exe -d $Distro -- bash -lc "$Repo/scripts/stop-qwen4.sh"
if ($ReleaseWsl) {
    Get-CimInstance Win32_Process -Filter "Name='wsl.exe'" | Where-Object { $_.CommandLine -match '(llm|muse)-keepalive' } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -ErrorAction SilentlyContinue }
}
