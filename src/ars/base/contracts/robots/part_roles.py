"""Part roles of an object's evidence sidecar: ``evidence/<object>.json`` ``"parts": {geom or body name: role}``.

The one vocabulary for the writer (ars_scene_write_evidence), the scene-recon checkers (which select geoms by these
roles) and the part drawings. A role outside it used to be stored and then ignored by every checker.
"""

PART_ROLES = ("carcass", "door", "drawer", "front", "handle", "shelf", "panel", "fixed")
GUIDE = ("a handle's posts and mounts are handle; front is the face of a door or drawer that its handle stands off; "
         "fixed marks a part the video shows never moving (it must carry no joint); leave other geoms untagged")


def part_roles_problem(parts):
    """None, or one readable line naming every entry whose role is not in PART_ROLES."""
    if not isinstance(parts, dict):
        return "parts must be an object {geom or body name: role}"
    bad = [f"{name!r}: {role!r}" for name, role in parts.items() if role not in PART_ROLES]
    if not bad:
        return None
    return (f"unknown part roles {', '.join(bad)}; allowed roles: {', '.join(PART_ROLES)} ({GUIDE})")
