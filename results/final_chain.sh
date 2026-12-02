#!/bin/bash
# v1.0 FINAL released-task runs (s93, user go 2026-12-01): smoke gate -> coupon hybrid+ 720 --watchdog -> headlines same; each verify + costs --detail.
# One job at a time: after `run` returns, wait while the watchdog cron line for that run is still installed (a restarted run is still going).
source ~/sa_env.sh; cd ~/sa_repo; S=~/sa/final; st(){ echo "$(date +%F_%T) $*" | tee -a $S/STATUS; }
st "start $(git describe --tags) $(git rev-parse --short HEAD)"
for i in $(seq 1 60); do .venv/bin/python scripts/llm_smoke.py --profile deepseek > $S/smoke.log 2>&1 && { st "smoke ok"; break; }; st "smoke failed ($i), retry in 2 min"; sleep 120; done
run(){ name=$1; task=$2; st "$name run start"
  .venv/bin/superagent run $task --out $S/runs/$name --strategy hybrid+ --budget-min 720 --watchdog > $S/$name.log 2>&1; st "$name run exit $?"
  for j in $(seq 1 1440); do crontab -l 2>/dev/null | grep -q "runs/$name" || break; [ $j -eq 1 ] && st "$name: watchdog line still installed, waiting"; sleep 60; done
  [ -f $S/runs/$name/final/predictions.csv ] && st "$name predictions present" || st "$name NO predictions"
  .venv/bin/superagent verify $S/runs/$name > $S/${name}_verify.txt 2>&1; st "$name verify exit $?"
  .venv/bin/superagent costs $S/runs --detail > $S/${name}_costs.txt 2>&1; st "$name costs written"; }
run coupon ~/sa_data/tasks/in_vehicle_coupon_recommendation
run headlines ~/sa_data/tasks/headlines_ctr_clean
st "chain done"
