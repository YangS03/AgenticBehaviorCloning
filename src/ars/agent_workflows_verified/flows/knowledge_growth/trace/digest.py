"""Trace digest: one finished agent run as numbered evidence units, with no model.

Runs where the traces are (standard library only, so it also runs from a plain copy of this file):
  python digest.py --recon <run>/out/recon/<id> --run <name> --out <name>.digest.json [--host H]

Units are the log.md sections (L1, L2, ... one per `## ` heading: understanding, builds, appearance passes, trials
with the driver's line and the agent's reasons, and the behaviour-tree revisions inside them) and the agent's
commentary messages (M1, ...) from the session event logs. Each unit has a locator (`log.md ## Trial 6: failed`,
`session-001 turn 9 message 812`) that becomes a section of the run's source card when the tree cites it. Tool
output is left out: the labelling reads what the agent concluded, not the raw readings."""
import argparse
import json
import re
from pathlib import Path

SCHEMA = 'ars.trace-digest.v1'
MESSAGE_CHARS = 2000  # per commentary message; the long ones are plans that log.md repeats
_TRIAL = re.compile(r'^Trial (\d+): (failed|succeeded)\b')
_REVISION = re.compile(r'changed ([\w.-]+?)\.method \((.*?)\)(?=; changed |\s*$)')


def log_units(text):
    """[(heading, body)] of a log.md, one per `## ` heading (text before the first heading is dropped)."""
    out, head, body = [], None, []
    for line in text.splitlines():
        if line.startswith('## '):
            if head is not None:
                out.append((head, '\n'.join(body).strip()))
            head, body = line[3:].strip(), []
        elif head is not None:
            body.append(line)
    if head is not None:
        out.append((head, '\n'.join(body).strip()))
    return out


def unit_kind(heading):
    m = _TRIAL.match(heading)
    if m:
        return 'trial_' + m.group(2)
    return heading.split()[0].lower() if heading else 'other'


def revisions(text):
    """[{step, note}] of the `bt revision` lines of a text (the method each revision changed, and why)."""
    out = []
    for line in text.splitlines():
        if line.startswith('bt revision'):
            out += [dict(step=m.group(1), note=m.group(2)) for m in _REVISION.finditer(line)]
    return out


def messages(pipeline_dir):
    """[(locator, during, text)] of the agent's final commentary messages in every session of a run, in order;
    `during` is the first line of the driver input that opened the turn (e.g. `Trial 6 is running ...`)."""
    out, turn = [], 0
    for events in sorted(Path(pipeline_dir).glob('agent/session-*/events.jsonl')):
        session, during = events.parent.name, ''
        with open(events, encoding='utf-8', errors='replace') as f:
            for line in f:
                if '"input"' not in line and '"message"' not in line:  # skip parsing the bulky tool events
                    continue
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if e.get('kind') == 'input' and e.get('state') == 'requested':
                    turn += 1
                    during = (e.get('text') or '').strip().splitlines()[0][:160] if (e.get('text') or '').strip() else ''
                elif e.get('kind') == 'message' and e.get('final') and e.get('role') == 'assistant':
                    text = ' '.join((e.get('text') or '').split())
                    if text:
                        out.append((f"{session} turn {turn} message {e.get('seq')}", during, text[:MESSAGE_CHARS]))
    return out


def embodiment(workspace):
    """The robot pack ids of a run (robot_spec.json: each robot's pack manifest `id`, else its folder name)."""
    try:
        spec = json.loads((Path(workspace) / 'robot_spec.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return []
    ids = []
    for r in spec.get('robots') or []:
        pack = ((r or {}).get('scene') or {}).get('pack') or ''
        if not pack:
            continue
        path = Path(pack.replace('\\', '/'))
        pid = ''
        try:
            pid = json.loads(Path(pack).read_text(encoding='utf-8')).get('id') or ''
        except (OSError, ValueError, AttributeError):
            pass
        pid = pid or path.parent.name
        if pid and pid not in ids:
            ids.append(pid)
    return ids


def digest(recon, run, host=''):
    recon = Path(recon)
    ws = recon / 'workspace'
    log = ws / 'scene' / 'log.md'
    text = log.read_text(encoding='utf-8', errors='replace')
    units, trials = [], []
    for i, (head, body) in enumerate(log_units(text), 1):
        kind = unit_kind(head)
        units.append(dict(id=f'L{i}', kind=kind, locator=f'log.md ## {head}', text=body))
        m = _TRIAL.match(head)
        if m:
            trials.append(dict(n=int(m.group(1)), state=m.group(2), unit=f'L{i}'))
    pipes = sorted((recon / 'data' / 'runs' / 'pipeline').glob('*'))
    for k, (loc, during, body) in enumerate([m for p in pipes for m in messages(p)], 1):
        units.append(dict(id=f'M{k}', kind='message', locator=loc, during=during, text=body))
    task = {}
    try:
        t = json.loads((ws / 'task.json').read_text(encoding='utf-8'))
        task = dict(name=t.get('name', ''), text=t.get('text', ''))
    except (OSError, ValueError):
        pass
    return dict(schema=SCHEMA, run=run, recon=recon.name, host=host, log=str(log), task=task,
                embodiment=embodiment(ws), trials=trials, revisions=revisions(text), units=units)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--recon', required=True, help='<run>/out/recon/<id>')
    p.add_argument('--run', required=True, help='the run name (source card id trace-<run>)')
    p.add_argument('--out', required=True)
    p.add_argument('--host', default='', help='the host holding the traces, for the source card url')
    a = p.parse_args(argv)
    d = digest(a.recon, a.run, a.host)
    Path(a.out).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(dict(run=a.run, units=len(d['units']), trials=len(d['trials']), revisions=len(d['revisions']),
                          chars=sum(len(u['text']) for u in d['units']))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
