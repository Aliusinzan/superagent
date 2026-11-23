# S65 decision C evidence on gpu2: fault case 10 (quick) with and without the embed_image rate, 2 repeats each.
# Not part of the agent. Run from the repo root (sa_job). bench/hardware.json is machine-local (gitignored): it is
# backed up first and ALWAYS restored (finally), so gpu2's planner state is unchanged afterwards.
# Conditions: norates = no bench/hardware.json; oldrates = gpu2's own active file (no embed_* rates);
#             rates = bench/hardware_gpu2.json (gpu2's later benchmark, has embed_image).
$ErrorActionPreference = "Continue"
$py = "D:\superagent\.venv\Scripts\python.exe"
$hw = "bench\hardware.json"
$bak = "bench\hardware.json.s65bak"
$out = "runs\s65_case10"
New-Item -ItemType Directory -Force $out | Out-Null
Copy-Item $hw $bak -Force
try {
    foreach ($rep in 1, 2) {
        foreach ($cond in "norates", "oldrates", "rates") {
            if ($cond -eq "norates") { Remove-Item $hw -Force -ErrorAction SilentlyContinue }
            elseif ($cond -eq "oldrates") { Copy-Item $bak $hw -Force }
            else { Copy-Item "bench\hardware_gpu2.json" $hw -Force }
            $line = & $py scripts\case10_prereq.py "$out\$cond-$rep" "$cond-$rep" 2>> "$out\stderr.log" | Select-Object -Last 1
            Add-Content "$out\results.jsonl" $line -Encoding ascii
            Write-Output $line
        }
    }
}
finally {
    Copy-Item $bak $hw -Force
    Remove-Item $bak -Force
    Write-Output "restored bench\hardware.json"
}
