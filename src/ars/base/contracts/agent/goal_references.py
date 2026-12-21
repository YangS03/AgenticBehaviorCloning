"""References in the serialized task goal used by validation and trial diagnostics."""

REGION_KINDS = frozenset({"point_in_region", "particles_in_region", "pieces_in_region", "bodies_in_region"})
SHEET_KINDS = frozenset({"crease_angle", "fold_line_error", "fold_alignment", "sheet_layers", "sheet_flatness", "sheet_outline"})


def leaf_references(node):
    """Yield (field, role, name) for the references of this node only."""
    kind, subject, frame = node["kind"], node.get("subject"), node.get("frame", "world")
    if kind in {"body_axis","body_speed","object_link_axis","relative_pose"}:
        yield "subject","body",subject
        if kind in {"object_link_axis","relative_pose"} and frame!="world":yield "frame","body",frame
    elif kind in {"particle_set_axis","particle_set_distance"}:
        yield "subject","particle set",subject
        if kind=="particle_set_distance":yield "other","particle set",node.get('other')
        if frame!="world":yield "frame","body",frame
    elif kind in {"surface_clean","surface_polished"}:yield "surface","surface",node["surface"]
    elif kind == "button_sequence":
        for joint in node["buttons"]:
            yield "buttons", "object joint", joint
    elif kind in {"object_joint","object_joint_velocity"}:yield "subject","object joint",subject
    elif kind in {"piece_count","piece_volume","piece_length","cut_angle","piece_aspect","piece_extent","piece_face_angle"}:
        yield "subject","cuttable",subject
    elif kind in REGION_KINDS or kind=="mixing_index":
        groups = (subject, node['other'], *node.get('additional', ())) if kind == 'mixing_index' else (subject,)
        for i,group in enumerate(groups):
            field="subject" if not i else "other" if i==1 else "additional"
            for name in ([group] if isinstance(group, str) else group):yield field,"member",name
        if isinstance(node['region'], str):yield 'region', 'liquid container', node['region']
        elif frame!="world":yield "frame","body",frame
    elif kind in {"contact_force","contact_time","contact_patch_area"}:
        yield "subject","contact body",subject
        for name in node.get('targets', ()):yield "targets","contact body",name
        if node.get('other'):yield "other","contact body",node['other']
    elif kind in {"indentation","rod_path","rod_end","rod_route","rod_twist"}:
        yield "subject","particle set" if kind=="indentation" else "rod",subject
        if frame!="world":yield "frame","body",frame
    elif kind=="temperature":yield "subject","thermal node",subject
    elif kind=="object_state":yield "subject","object state",subject
    elif kind=="liquid_volume":
        yield "subject","liquid",subject
        yield "container","liquid container",node["container"]
    elif kind in SHEET_KINDS:
        yield "subject","sheet",subject
        if kind=="fold_line_error" and frame not in ("world","rest"):yield "frame","body",frame
    elif kind=="beanbag_shape":yield "subject","filled_shell",subject
    elif kind=="particle_load":yield "subject","particle body",subject
    elif kind=="film_state":yield "subject","film",subject
    elif kind=="surface_pattern":yield "subject","surface fluid",subject
    elif kind=="surface_canvas":yield "subject","surface canvas",subject
    elif kind=="display_text":yield "subject","key display",subject
    elif kind=="joint":yield "subject","effector",subject
    elif kind=="stitch":yield "subject","stitch metric",subject
