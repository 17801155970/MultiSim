"""Run from the CANN shell after building probe. No credentials needed."""
import re
import time
import subprocess
from pathlib import Path


def idle(s, dev):
    row = rf'\|\s*{dev}\s*\|\s*Ascend950PR\s*\|\s*OK\s*\|[^\n]*\n\|\s*\|\s*\|\s*[\w:.]+\s*\|\s*0\s+'
    pid = rf'\|\s*{dev}\s*\|\s*\d+\s*\|'
    return (bool(re.search(row,s)) and not re.search(pid,s)
            and f'No running processes found in NPU {dev}' in s)


def sample():
    s = subprocess.check_output(['npu-smi','info'], text=True, timeout=60)
    safe = {d for d in (1,2) if idle(s,d)}
    print('idle:',sorted(safe),flush=True)
    return safe


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('target', choices=['probe','cube','sweep_v','sweep_c','blind_v','blind_c','extended','check_grid','cv_dev','cv_test','layer'], nargs='?', default='probe')
    parser.add_argument('--device', type=int, choices=[1,2], default=None)
    args = parser.parse_args()
    target = args.target
    safe = sample()
    if safe:
        time.sleep(5)
        safe &= sample()
    if not safe:
        raise SystemExit('no confirmed idle device')
    if args.device is not None:
        if args.device not in safe:
            raise SystemExit('requested device is not idle')
        dev = args.device
    else:
        dev = min(safe)
    status = subprocess.check_output(['npu-smi','info','-t','board','-i',str(dev)],text=True,timeout=60)
    if not re.search(r'NPU Name\s*:\s*9579\b',status) or dev not in sample():
        raise SystemExit('SKU mismatch or device busy')
    print('running on',dev,flush=True)
    tmp = Path(target+'.partial')
    with tmp.open('w') as f:
        subprocess.run(['./'+target,str(dev)],stdout=f,check=True,timeout=300)
    tmp.replace('measured.csv' if target=='probe' else target+'_measured.csv')
    print('validated output on',dev)
