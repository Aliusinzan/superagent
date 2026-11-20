# Clean-clone check (Gate 1). Windows PowerShell 5.1 compatible.
#
#   powershell -File scripts\clean_clone_check.ps1 -Repo <git url or path> -Data <tasks dir> -Work <scratch dir> -Out <summary dir> [-Strategy S] [-BudgetMin B]
#
# Clones the repo into <Work>\clone (deleted first), builds the environment from uv.lock, runs the unit tests,
# then `superagent run` + `superagent verify` on every task folder under <Data>. Writes <Out>\summary.json
# (small: one line per step). Logs of each step go to <Out>\<step>.log. Exit 0 only if every step passed.

param(
    [Parameter(Mandatory = $true)][string]$Repo,
    [Parameter(Mandatory = $true)][string]$Data,
    [Parameter(Mandatory = $true)][string]$Work,
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$Strategy = "",
    [string]$BudgetMin = ""
)
$ErrorActionPreference = "Continue"
# LLM-free by construction (s57): no API key, no base URL, key file pointed at a path that never exists.
# (In PowerShell 5.1 an empty $env: value deletes the variable, so the key file is redirected instead of blanked.)
foreach ($v in @("SA_LLM_API_KEY", "SA_LLM_BASE_URL")) { Remove-Item -Path "Env:$v" -ErrorAction SilentlyContinue }
$env:SA_LLM_API_KEY_FILE = Join-Path $env:TEMP "sa_no_api_key_$PID\none.txt"
$RunExtra = @()
if ($Strategy) { $RunExtra += @("--strategy", $Strategy) }
if ($BudgetMin) { $RunExtra += @("--budget-min", $BudgetMin) }
$Utf8 = New-Object System.Text.UTF8Encoding $false
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Clone = Join-Path $Work "clone"
$Runs = Join-Path $Work "runs"
if (Test-Path $Work) { Remove-Item -Recurse -Force $Work }
New-Item -ItemType Directory -Force -Path $Work | Out-Null

$steps = New-Object System.Collections.ArrayList
$allOk = $true

function Save-Summary {
    $s = [ordered]@{ host = $env:COMPUTERNAME; ok = $allOk; updated = (Get-Date).ToString("yyyy-MM-ddTHH:mm:ssK"); steps = @($steps) }
    [System.IO.File]::WriteAllText((Join-Path $Out "summary.json"), ($s | ConvertTo-Json -Depth 5), $Utf8)
}

function Step($Name, $Exe, $ArgList, $Cwd) {
    $log = Join-Path $Out "$Name.log"; $err = Join-Path $Out "$Name.err.log"
    $t0 = Get-Date
    $p = Start-Process -FilePath $Exe -ArgumentList $ArgList -WorkingDirectory $Cwd -NoNewWindow -PassThru `
        -RedirectStandardOutput $log -RedirectStandardError $err
    $null = $p.Handle
    $p.WaitForExit()
    $code = $p.ExitCode
    $tail = ""
    if (Test-Path $log) { $tail = ((Get-Content $log -Tail 1) -join "") }
    if ($code -ne 0 -and (Test-Path $err)) { $tail = ((Get-Content $err -Tail 1) -join "") }
    [void]$script:steps.Add([ordered]@{ step = $Name; exit = $code; minutes = [math]::Round(((Get-Date) - $t0).TotalMinutes, 2); last_line = $tail })
    if ($code -ne 0) { $script:allOk = $false }
    Save-Summary
    return ($code -eq 0)
}

if (-not (Step "clone" "git" @("clone", "-q", "`"$Repo`"", "`"$Clone`"") $Work)) { exit 1 }
$commit = (& git -C $Clone rev-parse --short HEAD)
[void]$steps.Add([ordered]@{ step = "commit"; exit = 0; minutes = 0; last_line = "$commit" }); Save-Summary
if (-not (Step "uv_sync" "uv" @("sync", "--frozen", "--extra", "dev") $Clone)) { exit 1 }
$py = Join-Path $Clone ".venv\Scripts\python.exe"
$sa = Join-Path $Clone ".venv\Scripts\superagent.exe"
Step "pytest" $py @("-m", "pytest", "-q", "-p", "no:cacheprovider") $Clone | Out-Null
foreach ($t in (Get-ChildItem -Directory $Data)) {
    $rd = Join-Path $Runs $t.Name
    if (Step "run_$($t.Name)" $sa (@("run", "`"$($t.FullName)`"", "--out", "`"$rd`"") + $RunExtra) $Clone) {
        Step "verify_$($t.Name)" $sa @("verify", "`"$rd`"") $Clone | Out-Null
        $pred = Join-Path $rd "final\predictions.csv"
        if (Test-Path $pred) {
            $h = (Get-FileHash -Algorithm SHA256 $pred).Hash.Substring(0, 16)
            [void]$steps.Add([ordered]@{ step = "sha_$($t.Name)"; exit = 0; minutes = 0; last_line = $h }); Save-Summary
        }
    }
}
Save-Summary
if ($allOk) { exit 0 } else { exit 1 }
