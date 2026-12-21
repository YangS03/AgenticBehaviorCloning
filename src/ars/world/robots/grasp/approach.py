"""Screen a mounted hand's approach, closure and lift against the complete MuJoCo scene."""
from dataclasses import dataclass

import mujoco
import numpy as np

from ars.base.contracts.robots.acceptance import LIFT_M, PEN_M, SLIP_M


@dataclass
class Stage:
    phase: str
    target: np.ndarray
    seconds: float

    def samples(self, start, hz):
        count = round(self.seconds * hz)
        for t in np.arange(1, count + 1) / count:
            yield start + (self.target - start) * (t * t * (3 - 2 * t))


def preview(model, initial, body, robot, stages):
    """Return the first failed criterion, leaving the live scene untouched."""
    data = mujoco.MjData(model)
    mujoco.mj_copyData(data, model, initial)
    start = data.xpos[body].copy()
    wrench = np.zeros(6)
    for stage in stages:
        if stage.phase == 'hold':
            held = data.xpos[body].copy()
        for ctrl in stage.samples(data.ctrl.copy(), 1 / model.opt.timestep):
            data.ctrl[:] = ctrl
            mujoco.mj_step(model, data)
            if data.contact.dist.min(initial=0.) < -PEN_M:
                return 'penetration'
            if stage.phase in ('clearance', 'hold'):
                pairs = model.geom_bodyid[data.contact.geom]
                touching = np.flatnonzero(np.any((pairs == body) & robot[pairs[:, ::-1]], axis=1))
                if stage.phase == 'clearance' and touching.size:
                    return 'target contact in transit'
                if stage.phase == 'hold':
                    load = 0.
                    for index in touching:
                        mujoco.mj_contactForce(model, data, index, wrench)
                        load += wrench[0]
                    if load <= 0:
                        return 'no hand contact during hold'
            if stage.phase in ('clearance', 'approach') and np.linalg.norm(data.xpos[body] - start) > SLIP_M:
                return 'target displaced before closure'
    end = data.xpos[body]
    if end[2] - start[2] < LIFT_M - SLIP_M or np.linalg.norm(end - held) > SLIP_M:
        return 'lift or hold slip'
    return None


def _stages(initial, arm_ids, finger_ids, arm, opened, grip):
    def stage(phase, q, fingers, seconds):
        ctrl = initial.copy()
        ctrl[arm_ids] = q
        ctrl[finger_ids] = fingers
        return Stage(phase, ctrl, seconds)

    stages = [stage('clearance', arm[0], opened, 1.5)]
    stages.extend(stage('approach', q, opened, 1.5) for q in arm[1:-2])
    return stages + [stage('approach', arm[-2], opened, .85), stage('close', arm[-2], grip, .65),
                     stage('lift', arm[-1], grip, 1.2), stage('settle', arm[-1], grip, 1.),
                     stage('hold', arm[-1], grip, 1.)]


def plan_approach(model, initial, body, robot_bodies, candidates, arm_ids, actuators, solve, clearance):
    """Solve consecutive waypoints on one IK branch, then rehearse the motion from the current state."""
    robot = np.zeros(model.nbody, dtype=bool)
    robot[robot_bodies] = True
    rejected = {}
    # If the nominal contact poses miss, sample slightly farther along the synthesized approach.
    for inset in (0., .2):
        for candidate in candidates:
            if not candidate['reachability']['reachable']:
                continue
            grasp = np.array(candidate['wrist_pose'])
            retreat = np.array(candidate['pregrasp_wrist_pose'])
            above = grasp.copy()
            above[2] += clearance
            grasp[:3] += inset * (grasp[:3] - retreat[:3])
            lifted = grasp.copy()
            lifted[2] += LIFT_M
            ids = [actuators[n] for n in candidate['actuators']]
            preshape = np.array([candidate['pregrasp_actuators'][n] for n in candidate['actuators']])
            closed = np.array(list(candidate['actuators'].values()))
            for poses in ([above, grasp, lifted], [above, retreat, grasp, lifted]):
                arm = solve(poses)
                if arm is None:
                    continue
                for opened in (preshape, initial.ctrl[ids]):
                    for squeeze in (1., .75, 1.25):
                        grip = opened + squeeze * (closed - opened)
                        limited = model.actuator_ctrllimited[ids].astype(bool)
                        bounds = model.actuator_ctrlrange[np.asarray(ids)[limited]]
                        grip[limited] = np.clip(grip[limited], bounds[:, 0], bounds[:, 1])

                        stages = _stages(initial.ctrl, arm_ids, ids, arm, opened, grip)
                        reason = preview(model, initial, body, robot, stages)
                        if reason is None:
                            return stages, dict(rank=candidate['rank'], strategy=candidate['strategy'],
                                                inset=inset, preshape='synthesized' if opened is preshape else 'current',
                                                closure_fraction=squeeze, rejected=rejected)
                        rejected[reason] = rejected.get(reason, 0) + 1
    return [], dict(rejected=rejected)
