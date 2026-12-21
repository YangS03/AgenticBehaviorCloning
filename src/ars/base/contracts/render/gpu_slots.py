"""GPU subprocess slots of one process: the agent tools' renders and view checks
(front/agent_terminal/tools/scene.py) and the seal stage's final video render (agent_workflows_verified/driver/seal.py) each hold one
while their subprocess runs; later ones wait. Standard library only."""
import asyncio
import weakref

GPU_SLOTS = 2  # GPU subprocesses at once per process
_slots = weakref.WeakKeyDictionary()  # event loop -> its semaphore (a semaphore belongs to one loop)


def gpu_slot(size=GPU_SLOTS):
    """The running loop's GPU slot semaphore (``size`` slots, fixed when the loop first asks)."""
    loop = asyncio.get_running_loop()
    if loop not in _slots:
        _slots[loop] = asyncio.Semaphore(size)
    return _slots[loop]
