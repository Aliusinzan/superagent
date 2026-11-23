import subprocess

log = open('/content/sa/run_w.log', 'w')
p = subprocess.Popen(
    ['python', '/content/sa/colab_s65_case10_weights.py'],
    stdout=log, stderr=subprocess.STDOUT, cwd='/content/sa',
    start_new_session=True)
print('launched pid', p.pid, flush=True)
