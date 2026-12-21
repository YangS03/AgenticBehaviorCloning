def sheet_transmission(material):
    """An authored zero overrides the clear-sheet default for an explicit optical thickness."""
    return material.get('transmission', 1. if 'thickness' in material else 0.)


def has_boundary(faces):
    import numpy as np
    faces = np.asarray(faces).reshape(-1, 3)
    edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2)
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    return bool(np.any(counts == 1))


def open_sheet(shape_type, points, triangles):
    """A plane or triangle surface with a boundary after welding UV/normal seams."""
    if shape_type == 'PLANE':
        return True
    if shape_type not in ('MESH', 'CONVEX_MESH'):
        return False
    import numpy as np
    _, vertex = np.unique(np.asarray(points).reshape(-1, 3), axis=0, return_inverse=True)
    return has_boundary(vertex.reshape(-1)[np.asarray(triangles)])
