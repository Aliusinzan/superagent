# Module 3.1: outbound firewall block for the experiment sandbox interpreter.
# Run once per machine, in an elevated PowerShell, from the repo root:
#   powershell -ExecutionPolicy Bypass -File scripts\sandbox_firewall.ps1
# It makes the sandbox copy of the interpreter (<repo>\.venv\sandbox\sa_sandbox_python.exe, if missing) and adds
# (or replaces) the rule "superagent_sandbox_block": all outbound traffic from that program is blocked.
# The agent's own interpreter (.venv\Scripts\python.exe and the base python.exe) is not affected.
# Remove: Remove-NetFirewallRule -Name superagent_sandbox_block
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Write-Error "Run this script in an elevated (administrator) PowerShell."
}
$py = Join-Path $repo ".venv\Scripts\python.exe"
$exe = & $py -c "from superagent.sandbox import sandbox_python; print(sandbox_python())"
if (-not $exe -or -not (Test-Path $exe)) { Write-Error "could not make the sandbox interpreter (got '$exe')" }
$name = "superagent_sandbox_block"
Get-NetFirewallRule -Name $name -ErrorAction SilentlyContinue | Remove-NetFirewallRule
New-NetFirewallRule -Name $name -DisplayName $name -Description "superagent 3.1: experiments have no network" `
    -Direction Outbound -Action Block -Program $exe -Profile Any -Enabled True | Out-Null
Write-Output "rule $name blocks outbound traffic for $exe"
& $py -c "from superagent.sandbox import firewall_rule_active, sandbox_python; print('detected:', firewall_rule_active(str(sandbox_python())))"
