"""Default limits of an ars.task.v2 episode."""
from functools import cache
import json
from pathlib import Path


@cache
def episode_defaults():
    return json.loads(Path(__file__).with_suffix('.json').read_bytes())
