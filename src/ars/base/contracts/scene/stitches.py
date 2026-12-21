"""Stitch evidence of a scene, independent of the cloth backend that sews it.

A backend that simulates needle and thread (today the libuipc cloth, world.physics.effects.uipc.stitching) fills the
state snapshot key STATE_KEY: {needles: {name: {pose, tip}}, holes: {cloth: count}, threads: {thread: {<every
STITCH_METRICS entry>, stitches, events, end, knot}}}. The goal leaf kind 'stitch' (subject '<thread>/<metric>') reads
it through stitch_value.

A stitch is a stretch of thread between two holes it runs through at the time of the snapshot, so a stitch whose thread
has slipped out no longer counts, and one whose needle still sticks in the second hole does not count yet.

Metrics of a thread: count front stitches (thread on the front between coming up and next going down), back_count the
others, punctures every pass the needle made, length_min/max/mean of front stitches (m, hole to hole on the fabric),
on_line front stitches whose both holes lie within pattern_tolerance of the cloth's pattern, off_line punctures farther
from it, coverage the fraction of the pattern's length spanned by on-line stitches, shared_holes repeated passes through
one hole (back stitch), taut_min the smallest chord/arc ratio of the thread over a front stitch (1 = straight).
"""

STATE_KEY = 'embroidery'
STITCH_METRICS = ('count', 'back_count', 'punctures', 'length_min', 'length_max', 'length_mean', 'on_line', 'off_line',
                  'coverage', 'shared_holes', 'taut_min')


def stitch_value(state, subject):
    """Value of the stitch metric `subject` ('<thread>/<metric>') in a state snapshot."""
    thread, _, metric = subject.partition('/')
    return state[STATE_KEY]['threads'][thread][metric]
