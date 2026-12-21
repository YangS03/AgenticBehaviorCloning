"""Observe host CI slots and live runners without acquiring their locks."""
import os
import re
from pathlib import Path
import subprocess


def ci_root():
    """Optional CI runner checkout: ARS_CI_ROOT, default ~/ars-ci."""
    return Path(os.environ.get('ARS_CI_ROOT') or Path.home()/'ars-ci')


def reserved_gpus():
    ci=ci_root()
    slots={}
    for slot in (ci/'locks').glob('slot-*.lock'):
        st=slot.stat()
        slots[os.major(st.st_dev),os.minor(st.st_dev),st.st_ino]=slot
    held=set()
    for line in Path('/proc/locks').read_text().splitlines():
        fields=line.split()
        if fields[1:2]==['FLOCK']:
            major,minor,inode=fields[5].split(':')
            slot=slots.get((int(major,16),int(minor,16),int(inode)))
            if slot:
                held.add(slot)

    live={}
    scripts={str(ci/'bin'/name) for name in ('ars-select.sh','ars-pair.sh')}
    matches=subprocess.run(['pgrep','-f','/ars-(select|pair)[.]sh( |$)'],capture_output=True,text=True)
    for pid in matches.stdout.split():
        try:
            argv=os.fsdecode(Path('/proc',pid,'cmdline').read_bytes()).split('\0')
            if not scripts.intersection(argv[:2]):
                continue
            if '--name' in argv:
                files=[ci/'runs'/argv[argv.index('--name')+1]/'pid']
            else:
                files=(ci/'runs').glob('*/pid')
            if not any(f.is_file() and f.read_text().strip()==pid for f in files):
                continue
        except (FileNotFoundError,ProcessLookupError):
            continue
        base=head=''
        for opt,value in zip(argv,argv[1:]):
            if opt in ('--gpu','--base-gpu'):
                base=value
            if opt in ('--gpu','--head-gpu'):
                head=value
        values=(base+','+head).split(',')
        live[pid]=set(map(int,values)) if all(v.isdigit() for v in values) else set(range(4))
    for slot in held:
        owner=slot.with_suffix('.owner')
        fields=owner.read_text().split() if owner.exists() else []
        if not fields or fields[-1] not in live:
            return set(range(4))
    return set().union(*live.values())

def gate_cpu_mask(allowed):
    limit=os.environ.get('MAX_LOAD')
    if not limit:
        root=ci_root()
        check=(root/'bin/ars-5090-check.sh').read_text()
        limit=re.search(r'MAX_LOAD=\$\{MAX_LOAD:-([0-9.]+)\}',check)[1]
    return set(sorted(allowed)[:int(float(limit)/2)])


def set_process_cpus(pid,cpus):
    # Affinity is per thread. Existing native pools predate the gate.
    for task in Path('/proc',str(pid),'task').glob('[0-9]*'):
        try:
            tid=int(task.name)
            if os.sched_getaffinity(tid)!=cpus:
                os.sched_setaffinity(tid,cpus)
        except ProcessLookupError:
            pass
