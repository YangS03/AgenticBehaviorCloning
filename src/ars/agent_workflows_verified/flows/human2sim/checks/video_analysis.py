"""human2sim phase 1: the agent's reading of the video, `<D>`/video-analysis.md (records.py), written before any ARS docs or tools.

The driver (flows/human2sim/flow.py `video_session`) gives a fresh session only the task input, the frame commands and the
phase-1 prompt (prompts/human2sim/video.md, the one source of the understanding instructions and of the file's headings),
with every ARS tool class withheld. The build session starts from the file and corrects it in place. `problems` is the
driver's minimal check: the headings, at least one step, and frames plus an `End state:` line in every step, then the
inventory beside it (inventory.py; objects live there, not under a heading). It never judges content.
"""
import re

from . import inventory

NAME = 'video-analysis.md'
HEADINGS = ('Understanding', 'Steps', 'Work sites', 'Appearance', 'Open questions')
STEP = re.compile(r'^\s*\d+[.)]\s+', re.M)
FRAMES = re.compile(r'\bframes?\b\W{0,3}\d', re.I)  # "frames 120-245", "Frames: 12"


def sections(text):
    """{heading: body} of the `## ` sections."""
    found, heading = {}, None
    for line in text.splitlines():
        if line.startswith('## '):
            heading = line[3:].strip()
            found.setdefault(heading, [])
        elif heading is not None:
            found[heading].append(line)
    return {k: '\n'.join(v).strip() for k, v in found.items()}


def steps(body):
    """The numbered steps of the Steps section, each with the lines below it."""
    starts = [m.start() for m in STEP.finditer(body)]
    return [body[a:b] for a, b in zip(starts, starts[1:] + [len(body)])]


def problems(path):
    """What `<D>`/video-analysis.md (path) and `<D>`/evidence/inventory.json miss, as short sentences; [] when both pass."""
    return analysis_problems(path) + [f'inventory.json: {p}' for p in inventory.problems(path.parent / inventory.NAME)]


def analysis_problems(path):
    if not path.is_file():
        return [f'{path} does not exist']
    found = sections(path.read_text(encoding='utf-8', errors='replace'))
    out = [f'no `## {h}` heading' for h in HEADINGS if h not in found]
    if 'Understanding' in found and not found['Understanding']:
        out.append('`## Understanding` is empty')
    if 'Steps' in found:
        listed = steps(found['Steps'])
        if not listed:
            out.append('`## Steps` has no numbered step')
        for number, step in enumerate(listed, 1):
            if not FRAMES.search(STEP.sub('', step, count=1)):
                out.append(f'step {number} has no frame numbers')
            if 'End state:' not in step:
                out.append(f'step {number} has no `End state:` line')
    return out
