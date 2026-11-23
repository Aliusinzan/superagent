import os

r = '/content/sa/c10w/results.jsonl'
print('done:', os.path.exists('/content/sa/c10w/DONE'))
if os.path.exists(r):
    print(open(r, errors='replace').read()[-6000:])
if os.path.exists('/content/sa/run_w.log'):
    print('run_w tail:', open('/content/sa/run_w.log', errors='replace').read()[-800:])
