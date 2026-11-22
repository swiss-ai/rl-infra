"""Derive an experiment container from the unchanged rl-infra template."""
import json
import os
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
runtime = Path(sys.argv[1])
runtime.mkdir(parents=True, exist_ok=True)
source = Path(os.environ['NEMO_RL_DIR']) / 'nemo_rl/environments/nemo_gym.py'
adapter = runtime / 'nemo_gym.py'
subprocess.run([sys.executable, str(here / 'compat.py'), '--source', str(source), '--output', str(adapter)], check=True)
template = (here / '../../backends/nemo-rl/apertus2/edf.toml.template').read_text()
marker = '  "@@NEMO_RL_DIR@@:/opt/nemo-rl",\n'
assert template.count(marker) == 1
mounts = [
    (os.environ['SAFETY_GYM_DIR'], '/opt/nemo-rl/3rdparty/Gym-workspace/Gym'),
    (str(adapter), '/opt/nemo-rl/nemo_rl/environments/nemo_gym.py'),
    (os.environ['SAFETY_UV_BIN'] + '/uv', '/usr/local/bin/uv'),
    (os.environ['SAFETY_UV_BIN'] + '/uvx', '/usr/local/bin/uvx'),
]
template = template.replace(marker, marker + ''.join('  ' + json.dumps(a + ':' + b) + ',\n' for a, b in mounts))
template = template.replace('PYTHONPATH = "', 'PYTHONPATH = "' + str(here) + ':', 1)
# This is a local vLLM service. Authenticated deployments may provide an existing
# private Gym config path; no key is copied to the rendered container environment.
secret = os.environ.get('JUDGE_CONFIG')
if secret:
    os.environ['SAFETY_JUDGE_CONFIG'] = secret
else:
    secret_path = runtime / 'judge.yaml'
    judge_yaml = 'judge_api_key: EMPTY\n'
    # Several judge nodes for the harmful route: this file is the last Gym config path, so the
    # list overrides the single base_url in gym.yaml. (An oc.decode of a quoted list from the
    # environment failed to parse inside the container, job 1333665.)
    urls = [u.strip() for u in os.environ.get('SAFETY_JAILBREAK_JUDGE_URLS', '').split(',') if u.strip()]
    if len(urls) > 1:
        judge_yaml += 'safety_judge_model:\n  responses_api_models:\n    vllm_model:\n      base_url:\n'
        judge_yaml += ''.join('      - ' + json.dumps(u) + '\n' for u in urls)
    secret_path.write_text(judge_yaml)
    secret_path.chmod(0o600)
    os.environ['SAFETY_JUDGE_CONFIG'] = str(secret_path)
names = [name for name in os.environ if name.startswith('SAFETY_')]
names += ['JOB_UV_CACHE_DIR', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE']
if os.environ.get('JUDGE_CONFIG'):
    names.append('JUDGE_CONFIG')
os.environ['HF_HUB_OFFLINE'] = os.environ['TRANSFORMERS_OFFLINE'] = '1'
template += '\n' + '\n'.join(name + ' = ' + json.dumps(os.environ[name]) for name in sorted(names)) + '\n'
(runtime / 'container.toml').write_text(template)
print('Runtime overlay:', runtime)
