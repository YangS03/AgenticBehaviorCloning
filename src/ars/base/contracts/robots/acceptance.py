"""Physical acceptance bounds of robot playtests and the rules that judge a measurement against them. The playtest
scenarios, composition checks, gripper and free-block checklists, hand checklist and RL reset sets share them."""

# tests/integration/test_panda_2f85_acceptance.py: unchanged physical bounds.
REST_M, REST_DEG, SLIP_M, PEN_M, PLACE_M = .001, .5, .005, .003, .01
LIFT_M = .1  # commanded lift of the grasp sequences; the measured lift is reported, not bounded
CLAMP_JOINT, CLAMP_OBJECT_M, CLAMP_CONTACT_STEPS, CLAMP_FORCE, CLAMP_COUPLING_M = 1e-4, 1e-4, 10, 1e-5, 1e-3
CYLINDER_STEP_RAD = .02


def sag_validated(config):
    """The pack's playtest config holds a validated static-sag reference (its P-only servos sag like the real arm)."""
    return 'static_sag' in config


def missed(*bounds):
    """The plain-text findings of the (passed, finding) bounds that did not pass."""
    return [finding for passed, finding in bounds if not passed]


def health_failures(metrics):
    """The health bounds a playtest missed, with the measured values (empty when healthy)."""
    return missed((metrics['finite'], 'non-finite state'),
                  (metrics['fault'] is None, f"solver fault {metrics['fault']}"),
                  (metrics['overflow']['events'] == 0, f"{metrics['overflow']['events']} contact overflow events"),
                  (metrics['penetration_m'] <= PEN_M, f"penetration {metrics['penetration_m'] * 1000:.1f} mm > {PEN_M * 1000:.0f} mm "
                                                     f"({metrics.get('penetration_pair')}, {metrics.get('penetration_phase')})"),
                  (metrics['self_collision']['max_depth_m'] <= PEN_M,
                   f"self-collision {metrics['self_collision']['max_depth_m'] * 1000:.1f} mm > {PEN_M * 1000:.0f} mm"))


def healthy(metrics):
    return not health_failures(metrics)
