# Create a Windows logon task that boots WSL2 and keeps it alive, so an enabled qwen4.service starts
# with Windows. Run in a normal (non-admin) PowerShell. Remove with -Remove.
# If muse-glimmer-5060ti's task 'Muse Glimmer (WSL2)' already exists you do not need this one:
# either task keeps WSL2 up, and systemd starts whichever service is enabled.
param(
    [string]$Distro = 'Ubuntu-24.04',
    [string]$TaskName = 'LLM keepalive (WSL2)',
    [switch]$Remove
)
if ($Remove) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Host "Removed task '$TaskName'"; return
}
$action = New-ScheduledTaskAction -Execute 'conhost.exe' `
    -Argument "--headless wsl.exe -d $Distro -- bash -c 'exec -a llm-keepalive sleep infinity'"
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
    -Description 'Boots WSL2 at logon and keeps it running; systemd then starts the enabled LLM service on 127.0.0.1:18080.' -Force | Out-Null
Write-Host "Task '$TaskName' registered (runs at logon)."
