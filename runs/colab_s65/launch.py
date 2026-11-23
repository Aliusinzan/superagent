import subprocess

log = open('/content/sa/run.log', 'w')
p = subprocess.Popen(
    ['python', '/content/sa/colab_s65_check.py'],
    stdout=log, stderr=subprocess.STDOUT, cwd='/content/sa',
    start_new_session=True)
print('launched pid', p.pid, flush=True)
