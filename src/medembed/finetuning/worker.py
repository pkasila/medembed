"""Run the long CPU experiment independently of an interactive terminal lifetime."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ..paths import project_root

ROOT=project_root()
OUT=ROOT/'runs/encoder-finetuning'


def status(**values):
    values.update(pid=os.getpid(),updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    path=OUT/'worker-state.json';temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(values,indent=2)+'\n');temporary.replace(path)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'worker.lock').open('a')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('A fine-tuning worker already holds this experiment lock.')
    prior=OUT/'worker-state.json'
    if prior.exists():
        previous=json.loads(prior.read_text()).get('pid')
        if previous and previous!=os.getpid():
            cmdline=Path(f'/proc/{previous}/cmdline')
            if cmdline.exists() and str(Path(__file__).resolve()).encode() in cmdline.read_bytes():
                raise SystemExit(f'A fine-tuning worker is already running (PID {previous}).')
    env={**os.environ,'OPENBLAS_NUM_THREADS':'2','OMP_NUM_THREADS':'2'}
    for phase in ['cache','train','analyze']:
        started=time.time();status(status='running',phase=phase)
        with (OUT/f'{phase}.log').open('a') as log:
            log.write('\nRESUMED '+datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n');log.flush()
            result=subprocess.run([sys.executable,"-m","medembed","finetune",phase],cwd=ROOT,
                                  env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            status(status='failed',phase=phase,exit_code=result.returncode,seconds_this_phase=time.time()-started)
            return result.returncode
    status(status='complete',phase='analyze')
    return 0


if __name__=='__main__':raise SystemExit(main())
