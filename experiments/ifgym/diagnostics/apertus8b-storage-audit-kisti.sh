#!/usr/bin/env bash
# Read metadata of our last Apertus Gym environments inside a small CPU job.
# This script never installs packages, trains, removes files, or follows symlinks.
#SBATCH --account=in0138
#SBATCH --partition=normal_cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --comment=field=nlp;appl=pytorch
set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "ERROR: environment file counts must run inside Slurm, not on a login node." >&2
    exit 2
fi
/usr/bin/python3 - <<'PY'
import json
import os
import stat

root = '/scratch/hanint14/nemo-rl-apertus2/ifgym-venvs/apertus8b-hangang-debug-20261116-01-single-launch0002'
components = ('responses_api_agents/ifgym_agent/.venv',
              'responses_api_models/vllm_model/.venv',
              'resources_servers/ifgym/.venv')
report = {'sample': root, 'components': [],
          'note': 'Observed partial environment footprint; not a complete new-install requirement.'}
for component in components:
    path = os.path.join(root, component)
    info = os.lstat(path)
    if not stat.S_ISDIR(info.st_mode):
        raise RuntimeError('Expected an owned-directory sample, not a symlink: ' + path)
    counts = dict(directories=1, regular_file_entries=0, symlinks=0,
                  multiply_linked_file_entries=0, single_link_file_entries=0,
                  apparent_file_bytes=0)
    unique_files = set()
    pending = [path]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for item in entries:
                entry = item.stat(follow_symlinks=False)
                if stat.S_ISLNK(entry.st_mode):
                    counts['symlinks'] += 1
                elif stat.S_ISDIR(entry.st_mode):
                    counts['directories'] += 1
                    pending.append(item.path)
                elif stat.S_ISREG(entry.st_mode):
                    counts['regular_file_entries'] += 1
                    counts['apparent_file_bytes'] += entry.st_size
                    counts['multiply_linked_file_entries' if entry.st_nlink > 1
                           else 'single_link_file_entries'] += 1
                    unique_files.add((entry.st_dev, entry.st_ino))
                if counts['directories'] + counts['regular_file_entries'] + counts['symlinks'] > 500000:
                    raise RuntimeError('Bounded sample limit exceeded; no broader scan performed')
    counts['unique_regular_file_inodes'] = len(unique_files)
    # Ordinary package files with cache hardlinks do not allocate a new inode
    # in another hardlinked venv. Directories, symlinks and generated files do.
    counts['observed_unshared_inode_entries'] = (counts['directories'] + counts['symlinks']
                                                + counts['single_link_file_entries'])
    report['components'].append(dict(path=path, **counts))
print(json.dumps(report, indent=2))
PY
