import json
import math
import os
from pathlib import Path
import subprocess
import sys

for path in sys.argv[1:]:
    package = Path(path)
    obs = [0.0] * 585
    obs[:500] = [0.01] * 500
    obs[512] = obs[583] = 620000.0
    for index in range(32):
        angle = 2 * math.pi * index / 32
        obs[513+index*2:515+index*2] = [0.95 + 0.28 * math.cos(angle), 0.55 * math.sin(angle)]
    high = [2000.0] + [750.0] * 11
    requests = [
        dict(request_id='reset', op='reset', context=dict(environment='mastu_diverted_hold', family='hold',
             seed=0, machine='MAST-U-like', env_version='tokagym-mastu/v0.3', control_dt=.0005, horizon=700),
             observation_shape=[585], action_shape=[12], action_low=[-x for x in high], action_high=high),
        dict(request_id='act', op='act', observation=obs),
        dict(request_id='close', op='close'),
    ]
    data = ''.join(json.dumps(dict(q, protocol='tokamak-policy/v1')) + '\n' for q in requests)
    env = os.environ.copy()
    env['PATH'] = os.pathsep.join([str(Path(sys.executable).parent), env.get('PATH', '')])
    p = subprocess.run(['bash', str(package/'infer.sh')], input=data, text=True,
                       capture_output=True, timeout=30, env=env)
    if p.returncode:
        raise RuntimeError(f'{package} exited {p.returncode}: {p.stderr.strip()}')
    r, a, c = [json.loads(l) for l in p.stdout.splitlines()]
    assert r == {'request_id':'reset','ready':True}
    assert c == {'request_id':'close','closed':True}
    assert a['request_id']=='act' and len(a['action'])==12
    assert all(math.isfinite(x) and abs(x)<=hi for x,hi in zip(a['action'],high))
    print(f'{package} controller protocol smoke passed')
