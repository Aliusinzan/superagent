# Collect gpu2 gate results (s57). Windows PowerShell 5.1 compatible. Read-only on gpu2; no LLM, no Claude.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\collect_gpu2_results.ps1 [-Out "D:\Superagent\Superagent Main working folder\superagent\runs\gpu2_gate_log"]
#
# Each run: reads gpu2's runs\status.json and runs\queue_done.json over ssh, copies them plus runs\nightly\latest.json
# and every runs\nightly\<day>\<set>\summary.json written in the last 3 days into <Out>\<timestamp>\, and appends one
# plain-text result line to <Out>\latest.md. Registered as the per-user scheduled task `sa_gpu2_results` (every 15 min).
param(
    [string]$Out = "D:\Superagent\Superagent Main working folder\superagent\runs\gpu2_gate_log",
    [string]$HostName = "gpu2",
    [string]$RemoteRuns = "D:/superagent/runs"
)
$ErrorActionPreference = "Continue"
$Utf8 = New-Object System.Text.UTF8Encoding $false
$Stamp = (Get-Date).ToString("yyyyMMdd-HHmmss")
$Dir = Join-Path $Out $Stamp
New-Item -ItemType Directory -Force -Path $Dir | Out-Null
$Latest = Join-Path $Out "latest.md"
$SshOpts = @("-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "LogLevel=ERROR")

function Get-Remote([string]$RemotePath, [string]$LocalName) {
    $dest = Join-Path $Dir $LocalName
    & scp @SshOpts "${HostName}:$RemotePath" "$dest" 2>$null | Out-Null
    if ((Test-Path $dest) -and ((Get-Item $dest).Length -gt 0)) { return $dest }
    return $null
}

function Read-Json([string]$Path) {
    if (-not $Path) { return $null }
    try { return (Get-Content -Raw -Encoding UTF8 $Path | ConvertFrom-Json) } catch { return $null }
}

$parts = New-Object System.Collections.ArrayList
$statusFile = Get-Remote "$RemoteRuns/status.json" "status.json"
$doneFile = Get-Remote "$RemoteRuns/queue_done.json" "queue_done.json"
$nightlyFile = Get-Remote "$RemoteRuns/nightly/latest.json" "nightly_latest.json"

$st = Read-Json $statusFile
if ($st) {
    $hb = ""; $age = ""
    try { $hb = [datetime]::Parse($st.heartbeat); $age = [math]::Round(((Get-Date) - $hb).TotalMinutes, 1) } catch {}
    $lastTxt = ""
    if ($st.last) { $lastTxt = "last=$($st.last.name) exit=$($st.last.exit) ($($st.last.minutes) min)" }
    [void]$parts.Add("queue=$($st.queue_id) state=$($st.state) pos=$($st.position)/$($st.total) current=$($st.current) heartbeat_age_min=$age $lastTxt")
} else {
    [void]$parts.Add("status.json unreadable (ssh/scp failed?)")
}
$qd = Read-Json $doneFile
if ($qd) { [void]$parts.Add("done[$($qd.queue_id)]=" + (@($qd.done) -join ",")) }

# Nightly summaries written in the last 3 days (one ssh listing, then scp each).
$list = & ssh @SshOpts $HostName "Get-ChildItem D:\superagent\runs\nightly -Recurse -Filter summary.json -EA SilentlyContinue | Where-Object { `$_.LastWriteTime -gt (Get-Date).AddDays(-3) } | ForEach-Object { `$_.FullName }" 2>$null
foreach ($p in @($list)) {
    if (-not $p) { continue }
    $p = $p.Trim()
    $rel = $p -replace '^.*\\runs\\nightly\\', ''
    $name = ($rel -replace '\\', '_')
    $local = Get-Remote ($p -replace '\\', '/') $name
    $s = Read-Json $local
    if ($s) {
        $steps = @($s.steps)
        $bad = @($steps | Where-Object { $_.exit -ne 0 } | ForEach-Object { $_.step })
        $commit = (@($steps | Where-Object { $_.step -eq "commit" }) | Select-Object -First 1).last_line
        $txt = "$rel ok=$($s.ok) steps=$($steps.Count) commit=$commit updated=$($s.updated)"
        if ($bad.Count -gt 0) { $txt += " failed=" + ($bad -join ",") }
        [void]$parts.Add($txt)
    }
}
$nl = Read-Json $nightlyFile
if ($nl) { [void]$parts.Add("nightly_latest day=$($nl.day) ok=$($nl.ok) ended=$($nl.ended)") }

$line = "- $((Get-Date).ToString('yyyy-MM-dd HH:mm:ss')) [$Stamp] " + ($parts -join " | ")
if (-not (Test-Path $Latest)) {
    [System.IO.File]::WriteAllText($Latest, "# gpu2 gate results (scripts/collect_gpu2_results.ps1, task sa_gpu2_results)`r`n`r`n", $Utf8)
}
[System.IO.File]::AppendAllText($Latest, $line + "`r`n", $Utf8)
exit 0
