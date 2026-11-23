import os
import subprocess

log = '/content/sa/run.log'
print('run.log exists:', os.path.exists(log))
if os.path.exists(log):
    print('log tail:', open(log, errors='replace').read()[-1500:])
print(subprocess.run(['pgrep', '-af', 'colab_s65_check'],
                     capture_output=True, text=True).stdout[:300])
print('summary exists:', os.path.exists('/content/sa/summary.json'))
