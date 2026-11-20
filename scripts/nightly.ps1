# Nightly regression on gpu2 (scheduled task `sa_nightly`, 02:00). Windows PowerShell 5.1 compatible.
#
#   powershell -File scripts\nightly.ps1 [-Repo D:\sa_git\superagent.git] [-DataRoot D:\sa_data]
#
# Runs scripts\clean_clone_check.ps1 from the bare repo's current main on
#   <DataRoot>\tasks            (the two course sample tasks)
#   <DataRoot>\practice\tasks   (practice sets; labels stay in <DataRoot>\practice\practice_labels)
# Each run uses --strategy ladder --budget-min 90; clean_clone_check.ps1 strips the LLM key/URL (LLM-free, s57).
# Summaries: runs\nightly\<date>\<set>\summary.json; runs\nightly\latest.json lists both and the overall result.
param(
    [string]$Repo = "D:\sa_git\superagent.git",
    [string]$DataRoot = "D:\sa_data"
)
$ErrorActionPreference = "Continue"
$Utf8 = New-Object System.Text.UTF8Encoding $false
$Root = Split-Path -Parent $PSScriptRoot
$Day = (Get-Date).ToString("yyyy-MM-dd")
$OutRoot = Join-Path $Root "runs\nightly\$Day"
New-Item -ItemType Directory -Force -Path $OutRoot | Out-Null

$results = [ordered]@{}
$allOk = $true
foreach ($set in @(@{ name = "tasks"; data = (Join-Path $DataRoot "tasks") },
                   @{ name = "practice"; data = (Join-Path $DataRoot "practice\tasks") })) {
    if (-not (Test-Path $set.data)) { $results[$set.name] = "missing: $($set.data)"; $allOk = $false; continue }
    $out = Join-Path $OutRoot $set.name
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "clean_clone_check.ps1") `
        -Repo $Repo -Data $set.data -Work "D:\sa_nightly_$($set.name)" -Out $out -Strategy ladder -BudgetMin 90
    $ok = ($LASTEXITCODE -eq 0)
    if (-not $ok) { $allOk = $false }
    $results[$set.name] = [ordered]@{ ok = $ok; summary = (Join-Path $out "summary.json") }
}
$latest = [ordered]@{ day = $Day; ok = $allOk; ended = (Get-Date).ToString("yyyy-MM-ddTHH:mm:ssK"); sets = $results }
[System.IO.File]::WriteAllText((Join-Path $Root "runs\nightly\latest.json"), ($latest | ConvertTo-Json -Depth 4), $Utf8)
if ($allOk) { exit 0 } else { exit 1 }
