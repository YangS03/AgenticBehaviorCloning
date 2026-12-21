"""Slide the bottom gate clear and signal the opening."""
def advance(execution):
    execution.robots.set_actuator_controls('rig', {'open_gate': .075})
    if execution.state_0.joint_q.numpy()[0] > .052:
        execution.solver.pbf.measures.emitters['content'].open()
    execution.step()
