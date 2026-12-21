"""Free-heap measurements for a single settled granular deposit on a horizontal plane."""
import numpy as np


def heap_angle_deg(positions, spacing_m):
    """Median flank inclination in eight azimuths, omitting the apex and thin toe."""
    points = np.asarray(positions)
    if len(points) < 2:
        return None
    xy = points[:, :2] - np.median(points[:, :2], axis=0)
    radius = np.linalg.norm(xy, axis=1)
    sector = ((np.arctan2(xy[:, 1], xy[:, 0]) + np.pi) * 4 / np.pi).astype(int) % 8
    width = 2 * spacing_m
    ring = np.floor(radius / width).astype(int)
    flank = (ring > 0) & (ring * width < .85 * np.percentile(radius, 95))
    angles = []
    for i in range(8):
        selected = flank & (sector == i)
        bins, index = np.unique(ring[selected], return_inverse=True)
        if len(bins) >= 3:
            roof = np.full(len(bins), -np.inf)
            np.maximum.at(roof, index, points[selected, 2])
            slope = np.polyfit((bins + .5) * width, roof, 1)[0]
            angles.append(np.degrees(np.arctan(-slope)))
    return float(np.median(angles)) if len(angles) >= 5 else None


def deposit_readout(positions, spacing_m):
    return {'heap_angle_deg': heap_angle_deg(positions, spacing_m)}
