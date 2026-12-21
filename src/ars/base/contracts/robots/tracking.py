"""How far a joint may sit from its command (rad for hinges, m for slides), read from tracking.json: motion results
name a joint farther than this in `deviation`, and a waypoint counts as reached within it."""
import json
from pathlib import Path

DEVIATION_LIMIT = json.loads(Path(__file__).with_name('tracking.json').read_text(encoding='utf-8'))['deviation_limit']
