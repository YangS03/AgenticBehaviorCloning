"""Robot choice by draw (ars.robot-draw.v2): the record and the rules the tool and the seal check share.

When a run gives no robot, the agent composes several candidate robots and one is drawn by a driver seed. A
candidate's identity (ars.world.robots.parts.draw.identity) lists its parts per role (`arm`, `ee` for the end effector,
`support`), each with its taxonomy class and product chains, its arm count and its (arm products, end effector
products) `pair`. Run requirements (ars.robot-requirements.v1) name taxonomy ids of the part catalogue, the
vocabulary of `ars_robot_parts_search`: `arm`, `ee` and `support` each {class, product} (lists of ids once
resolved), and `arms` (at least that many arms; without it a robot may have no arm, e.g. a hand alone).

Only physical invalidity refuses a candidate: it did not compose, or its parts penetrate each other at home
(`home_problems`, the composer's home-contact rows). A candidate's `check` records its last `ars_robot_check` static
rows ({check: passed}) for one pack (manifest sha256), as information: they inform placement and feasibility and never
gate the draw.
"""
import random

SCHEMA = 'ars.robot-draw.v2'
REQUIREMENTS_SCHEMA = 'ars.robot-requirements.v1'
RECORD = 'evidence/robot_draw.json'
CANDIDATES = 5  # candidates asked for when the catalogue offers that many distinct (arm, end effector) pairs
ROLES = ('arm', 'ee', 'support')


def unmet(identity, required):
    """The resolved requirements a candidate identity misses, as text (empty when it meets them all)."""
    misses = []
    for role in ROLES:
        for key, ids in (required.get(role) or {}).items():
            chains = 'classes' if key == 'class' else 'products'
            if not any(set(ids) & set(row[chains]) for row in identity[role]):
                misses.append(f'{role} {key} {"|".join(ids)}')
    if identity['arm_count'] < required.get('arms', 0):
        misses.append(f'at least {required["arms"]} arms')
    return misses


def home_problems(provenance):
    """Why a candidate is physically invalid, as text (empty when it is not): parts penetrating each other at home
    (the composer's `home_contacts` rows in the pack provenance)."""
    return [f"{row['check']}: {row['value']:.4g} m penetration at home"
            for row in (provenance or {}).get('home_contacts', []) if row.get('passed') is False]


def check_record(pack_sha256, rows):
    """A candidate's check record from one ars_robot_check call: {check: passed} of its rows for that pack
    (passed None for a row that only reports). Information only."""
    return dict(pack_sha256=pack_sha256, checks={row['check']: row.get('passed') for row in rows})


def needed(available):
    """Candidates a draw needs: CANDIDATES when that many distinct pairs exist, else all of them (at least one)."""
    return max(1, min(CANDIDATES, available))


def has_end_effector(candidate):
    """Whether a draw candidate carries an end effector (from its resolved identity or pair). Information only."""
    ident = candidate.get('identity')
    if isinstance(ident, dict) and ident.get('ee'):
        return True
    pair = candidate.get('pair')
    return bool(isinstance(pair, (list, tuple)) and len(pair) >= 2 and pair[1])


def pick(seed, candidates, drawn=()):
    """The candidate a seeded draw picks from those not drawn before. Candidates are ordered by pair, so the order the
    agent lists them in does not change the pick. Default picks prefer undrawn candidates that carry an end effector;
    when none remain (e.g. an explicit bare-arm pool), bare-flange candidates remain eligible."""
    remaining = [c for c in candidates if c['manifest'] not in drawn]
    with_ee = [c for c in remaining if has_end_effector(c)]
    pool = sorted(with_ee or remaining, key=lambda c: repr(c['pair']))
    return random.Random(f'{seed}:{len(drawn)}').choice(pool)
