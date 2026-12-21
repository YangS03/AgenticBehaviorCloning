"""Explicit, content-addressed triangle inputs; no catalog or task discovery."""
import hashlib
import io
import zipfile
from ars.world.assets.sources import contained, digest


def _read_mesh(source, element):
    import numpy as np
    path = contained(source.root, source.path)
    if path.suffix.lower() != '.npz' or path.stat().st_size > 64*1024*1024:
        raise ValueError('mesh requires an NPZ asset below 64 MiB')
    if digest(path) != source.sha256:
        raise ValueError('surface asset digest mismatch')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != source.sha256:
        raise ValueError('surface asset changed during loading')
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        entries = archive.infolist()
        if sorted(i.filename for i in entries) != sorted([element+'.npy', 'vertices.npy']) or sum(i.file_size for i in entries) > 64*1024*1024:
            raise ValueError('mesh archive requires only bounded vertices and elements')
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        vertices, indices = archive['vertices'], archive[element]
    return vertices, indices


def read_surface(source):
    import numpy as np
    vertices,faces=_read_mesh(source,"faces")
    if vertices.dtype.kind != 'f' or vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3 or not np.isfinite(vertices).all():
        raise ValueError('surface vertices must be finite floating [n,3]')
    if faces.dtype.kind not in 'iu' or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError('surface faces must be integral [m,3]')
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError('surface index out of range')
    vertices = np.asarray(vertices, dtype=np.float64)*source.scale
    faces = np.asarray(faces, dtype=np.int64)
    if not np.isfinite(vertices).all():
        raise ValueError('scaled surface is nonfinite')
    if np.any(np.linalg.norm(np.cross(vertices[faces[:,1]]-vertices[faces[:,0]], vertices[faces[:,2]]-vertices[faces[:,0]]), axis=1) <= 1e-14):
        raise ValueError('degenerate surface triangle')
    if len(np.unique(np.sort(faces, axis=1), axis=0)) != len(faces):
        raise ValueError('duplicate surface triangle')
    edges = {}
    adjacency = [set() for _ in vertices]
    for face in faces:
        for a, b in zip(face, np.roll(face, -1)):
            a, b = int(a), int(b)
            edges.setdefault(tuple(sorted((a, b))), []).append((a, b))
            adjacency[a].add(b)
            adjacency[b].add(a)
    if any(len(e) > 2 or len(e) == 2 and e[0] == e[1] for e in edges.values()):
        raise ValueError('surface must be consistently wound and edge-manifold')
    seen, pending = set(), [0]
    while pending:
        index = pending.pop()
        if index not in seen:
            seen.add(index)
            pending.extend(adjacency[index]-seen)
    if len(seen) != len(vertices):
        raise ValueError('surface must be connected without unused vertices')
    links = [{} for _ in vertices]
    for face in faces:
        for i, vertex in enumerate(face):
            a, b = int(face[(i+1)%3]), int(face[(i+2)%3])
            links[vertex].setdefault(a, set()).add(b)
            links[vertex].setdefault(b, set()).add(a)
    for link in links:
        if any(len(v) > 2 for v in link.values()) or sum(len(v) == 1 for v in link.values()) not in (0, 2):
            raise ValueError('nonmanifold surface vertex')
        reached, queue = set(), [next(iter(link))]
        while queue:
            vertex = queue.pop()
            if vertex not in reached:
                reached.add(vertex)
                queue.extend(link[vertex]-reached)
        if len(reached) != len(link):
            raise ValueError('disconnected surface vertex fan')
    return vertices, faces


def read_volume(source):
    """Validate orientation and face-connected manifold tets before native construction."""
    import numpy as np
    vertices,tets=_read_mesh(source,"tets")
    if vertices.dtype.kind!='f' or vertices.ndim!=2 or vertices.shape[1]!=3 or len(vertices)<4 or not np.isfinite(vertices).all():
        raise ValueError("volume vertices must be finite floating [n,3]")
    if tets.dtype.kind not in 'iu' or tets.ndim!=2 or tets.shape[1]!=4 or not len(tets):raise ValueError("volume tets must be integral [m,4]")
    if tets.min()<0 or tets.max()>=len(vertices):raise ValueError("volume index out of range")
    vertices=np.asarray(vertices,dtype=np.float64)*source.scale;tets=np.asarray(tets,dtype=np.int64)
    if not np.isfinite(vertices).all():raise ValueError("scaled volume is nonfinite")
    q=vertices[tets];six=np.linalg.det(np.stack((q[:,1]-q[:,0],q[:,2]-q[:,0],q[:,3]-q[:,0]),axis=2))
    if not np.isfinite(six).all() or np.any(six<=1e-15):raise ValueError("nonpositive or degenerate tetrahedron")
    if len(np.unique(np.sort(tets,axis=1),axis=0))!=len(tets):raise ValueError("duplicate tetrahedron")
    if len(np.unique(tets))!=len(vertices):raise ValueError("unused volume vertices")
    faces={};adj=[set() for _ in tets]
    for index,tet in enumerate(tets):
        for local in ((1,2,3),(0,3,2),(0,1,3),(0,2,1)):
            face=tuple(int(tet[i]) for i in local);key=tuple(sorted(face))
            parity=sum(face[i]>face[j] for i in range(3) for j in range(i+1,3))%2
            rows=faces.setdefault(key,[]);rows.append((index,parity))
            if len(rows)>2 or len(rows)==2 and rows[0][1]==parity:raise ValueError("nonmanifold or overlapping tet face")
            if len(rows)==2:
                other=rows[0][0];adj[index].add(other);adj[other].add(index)
    seen=set();pending=[0]
    while pending:
        i=pending.pop()
        if i not in seen:seen.add(i);pending.extend(adj[i]-seen)
    if len(seen)!=len(tets):raise ValueError("volume must be face-connected")
    return vertices,tets
