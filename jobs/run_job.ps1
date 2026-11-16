# Job runner for the second device. Run by the scheduled task `sa_job`.
# Windows PowerShell 5.1 compatible.
#
# Reads jobs/queue.json:  { "queue_id": "...", "jobs": [ { "name": "...", "cmd": "..." }, ... ] }
# Runs each job in order (cwd = repo root), one log pair per job in runs/logs/.
# Writes runs/status.json after every job AND every 60 s while a job runs (heartbeat).
# runs/running.lock prevents a second runner from starting; a lock whose PID is dead is stale and removed.
# Finished jobs are recorded per queue_id in runs/queue_done.json, so a restart skips them.

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Runs = Join-Path $Root "runs"
$Logs = Join-Path $Runs "logs"
New-Item -ItemType Directory -Force -Path $Logs | Out-Null

$Utf8 = New-Object System.Text.UTF8Encoding $false
function Write-JsonAtomic($Path, $Obj) {
    $tmp = "$Path.tmp"
    [System.IO.File]::WriteAllText($tmp, ($Obj | ConvertTo-Json -Depth 6), $Utf8)
    Move-Item -Force -Path $tmp -Destination $Path
}
function Now() { (Get-Date).ToString("yyyy-MM-ddTHH:mm:ssK") }

$LockPath = Join-Path $Runs "running.lock"
$StatusPath = Join-Path $Runs "status.json"
$DonePath = Join-Path $Runs "queue_done.json"

# --- lock ---
if (Test-Path $LockPath) {
    $oldPid = 0
    [int]::TryParse(((Get-Content $LockPath -Raw) -as [string]).Trim(), [ref]$oldPid) | Out-Null
    if ($oldPid -gt 0 -and (Get-Process -Id $oldPid -ErrorAction SilentlyContinue)) {
        exit 0   # another runner is alive
    }
    Remove-Item -Force $LockPath
}
try {
    $fs = [System.IO.File]::Open($LockPath, [System.IO.FileMode]::CreateNew)
    $bytes = $Utf8.GetBytes([string]$PID)
    $fs.Write($bytes, 0, $bytes.Length); $fs.Close()
} catch { exit 0 }  # lost the race to another runner

try {
    $queuePath = Join-Path $Root "jobs\queue.json"
    $queue = [System.IO.File]::ReadAllText($queuePath, $Utf8) | ConvertFrom-Json
    $qid = [string]$queue.queue_id
    $jobs = @($queue.jobs)

    $done = @{}
    if (Test-Path $DonePath) {
        $d = [System.IO.File]::ReadAllText($DonePath, $Utf8) | ConvertFrom-Json
        if ($d.queue_id -eq $qid) { foreach ($n in @($d.done)) { $done[[string]$n] = $true } }
    }

    $status = [ordered]@{
        host = $env:COMPUTERNAME; queue_id = $qid; state = "running"; runner_pid = $PID
        total = $jobs.Count; position = 0; current = $null; current_started = $null
        started = (Now); heartbeat = (Now); last = $null; results = @()
    }
    Write-JsonAtomic $StatusPath $status

    for ($i = 0; $i -lt $jobs.Count; $i++) {
        $job = $jobs[$i]; $name = [string]$job.name
        $status.position = $i + 1
        if ($done.ContainsKey($name)) { continue }

        $status.current = $name; $status.current_started = (Now); $status.heartbeat = (Now)
        Write-JsonAtomic $StatusPath $status

        $out = Join-Path $Logs "$name.out.log"; $err = Join-Path $Logs "$name.err.log"
        $t0 = Get-Date
        # Each command goes into its own script file: passing it via -Command mangles embedded quotes in PS 5.1.
        $jobScript = Join-Path $Logs "$name.cmd.ps1"
        [System.IO.File]::WriteAllText($jobScript, "`$ErrorActionPreference = 'Stop'`r`n" + [string]$job.cmd + "`r`nexit `$LASTEXITCODE`r`n", (New-Object System.Text.UTF8Encoding $true))
        $p = Start-Process -FilePath "powershell.exe" `
            -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$jobScript`"") `
            -WorkingDirectory $Root -RedirectStandardOutput $out -RedirectStandardError $err `
            -NoNewWindow -PassThru
        $null = $p.Handle   # PS 5.1: cache the handle so ExitCode is readable later
        while (-not $p.WaitForExit(60000)) {
            $status.heartbeat = (Now); Write-JsonAtomic $StatusPath $status
        }
        $p.WaitForExit()
        $code = $p.ExitCode
        $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 2)

        $status.last = [ordered]@{ name = $name; exit = $code; minutes = $mins; ended = (Now) }
        $status.results += ,$status.last
        $status.current = $null; $status.heartbeat = (Now)
        Write-JsonAtomic $StatusPath $status

        $done[$name] = $true
        Write-JsonAtomic $DonePath ([ordered]@{ queue_id = $qid; done = @($done.Keys) })
    }
    $status.state = "idle"; $status.heartbeat = (Now)
    Write-JsonAtomic $StatusPath $status
}
catch {
    $status = [ordered]@{ host = $env:COMPUTERNAME; state = "runner_error"; error = $_.Exception.Message; heartbeat = (Now) }
    Write-JsonAtomic $StatusPath $status
}
finally {
    Remove-Item -Force -ErrorAction SilentlyContinue $LockPath
}
