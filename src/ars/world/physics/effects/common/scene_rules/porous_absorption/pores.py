"""Whole PBF parcels draining from deforming tetrahedral pores."""
import numpy as np
from scipy.spatial import cKDTree


class Pores:
    def __init__(self, rest, tets, parcel_nl, count, porosity):
        self.tets = tets
        self.parcel_nl = parcel_nl
        self.owner = np.full(count, -1, dtype=np.int32)
        self.wet_fraction = np.zeros(len(tets))
        cells = rest[tets].astype(np.float64)
        self.rest_det = np.linalg.det(cells[:, 1:] - cells[:, :1])
        self.rest_nl = abs(self.rest_det) * (1.e12 / 6)
        self.capacity = self.rest_nl * porosity
        self.solid = self.rest_nl - self.capacity
        faces = tets[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
        _, index, counts = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
        exterior = index[counts == 1]
        self.surface = faces[exterior]
        self.surface_cells = exterior // 4
        self.opposite = tets.ravel()[exterior]

    @property
    def stored_nl(self):
        return np.bincount(self.owner[self.owner >= 0], minlength=len(self.tets)) * self.parcel_nl

    def _outlets(self, nodes, speeds, spacing):
        faces = nodes[self.surface]
        normal = np.cross(faces[:,1]-faces[:,0], faces[:,2]-faces[:,0])
        normal /= np.linalg.norm(normal, axis=1)[:,None]
        inward = np.einsum('ij,ij->i', normal, nodes[self.opposite]-faces[:,0]) > 0
        normal[inward] *= -1
        positions, velocities, normals, owners = [], [], [], []
        for face, ids, n, owner in zip(faces, self.surface, normal, self.surface_cells):
            side = np.linalg.norm(face-np.roll(face, 1, axis=0), axis=1).max()
            steps = max(1, int(np.ceil(2*side/spacing)))
            bary = np.array([(a+1/3, b+1/3, steps-a-b-2/3)
                             for a in range(steps) for b in range(steps-a)]) / steps
            positions.extend(bary @ face + .5*spacing*n)
            velocities.extend(bary @ speeds[ids])
            owners.extend([owner]*len(bary))
            normals.extend(np.broadcast_to(n, (len(bary), 3)))
        return np.array(positions), np.array(velocities), np.array(normals), np.array(owners)

    def exchange(self, nodes, speeds, drops, active, spacing):
        cells = nodes[self.tets].astype(np.float64)
        edges = cells[:, 1:] - cells[:, :1]
        volume = self.rest_nl * (np.linalg.det(edges) / self.rest_det)
        void = np.maximum(0., volume - self.solid)
        capacity = np.floor(void / self.parcel_nl).astype(np.int64)
        # On drainage water and air share the shrinking void at the last imbibed fraction.
        target = np.minimum(capacity, np.ceil(self.wet_fraction*void/self.parcel_nl).astype(np.int64))
        previous = self.owner.copy()
        excess = []
        for i, cap in enumerate(capacity):
            held = np.flatnonzero(previous == i)
            excess.extend(held[target[i]:])
            free = cap - len(held)
            if free <= 0 or len(held) > target[i]:
                continue
            cell = cells[i]
            candidates = np.flatnonzero(active & (self.owner < 0)
                                        & np.all((drops >= cell.min(0)) & (drops <= cell.max(0)), axis=1))
            if len(candidates):
                weights = np.linalg.solve(edges[i].T, (drops[candidates] - cell[0]).T).T
                inside = np.all(weights >= 0., axis=1) & (weights.sum(axis=1) <= 1.)
                incoming = candidates[inside][:free]
                if len(incoming):
                    self.owner[incoming] = i
                    self.wet_fraction[i] = (len(held)+len(incoming))*self.parcel_nl/void[i]
        consumed = np.flatnonzero((previous < 0) & (self.owner >= 0))
        released, positions, velocities = [], [], []
        if excess:
            sites, carrier, normal, owners = self._outlets(nodes, speeds, spacing)
            # Mask occupied sites before transfer, then reserve a spacing sphere at each new parcel.
            clearance = spacing * (1.+1.e-5)
            available = cKDTree(drops[active & (self.owner < 0)]).query(sites)[0] >= clearance
            rate_edges = speeds[self.tets[:,1:]] - speeds[self.tets[:,:1]]
            gradients = np.cross(np.roll(edges,-1,axis=1), np.roll(edges,-2,axis=1))
            dvol = np.sign(self.rest_det)*np.sum(rate_edges*gradients,axis=(1,2))/6
            area = (np.linalg.norm(gradients,axis=2).sum(axis=1)
                    + np.linalg.norm(gradients.sum(axis=1),axis=1))/2
            outflow = np.maximum(-dvol, 0.)/area
            for parcel in excess:
                i = previous[parcel]
                near = np.sum((sites-cells[i].mean(axis=0))**2,axis=1)
                # A blocked outlet leaves the parcel in its original tet for the next substep.
                surface = owners == i
                if not np.any(surface):
                    # An interior tet drains through the nearest exposed boundary tet.
                    surface = owners == owners[np.argmin(near)]
                local = available & surface
                if np.any(local):
                    k = int(np.argmin(np.where(local, near, np.inf)))
                    released.append(parcel)
                    positions.append(sites[k])
                    velocities.append(carrier[k] + normal[k]*outflow[i])
                    self.owner[parcel] = -1
                    available &= np.sum((sites-sites[k])**2,axis=1) >= clearance**2
        return (consumed, np.array(released,dtype=int), np.asarray(positions).reshape(-1,3),
                np.asarray(velocities).reshape(-1,3))
