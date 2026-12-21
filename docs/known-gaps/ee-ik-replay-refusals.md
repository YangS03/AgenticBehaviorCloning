# KG-ROB-002 Replay of end-effector actions is all or nothing

When a recording holds end-effector poses, ARS solves inverse kinematics for each frame and refuses the whole recording (`TrackingError`) if one frame misses by more than 1 mm or 0.01 rad. It also refuses joint steps above 0.05 m or 0.5 rad and robots without one native position servo per joint.

**Workaround.** Record joint actions if you can. Otherwise state `ik.frame`, `ik.state_stream` and `max_joint_delta`.
