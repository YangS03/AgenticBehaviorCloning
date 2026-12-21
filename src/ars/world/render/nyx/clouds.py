"""Depth-tested Gaussian puffs over the Nyx color film."""
import numpy as np


def composite(image, depth, view, clouds):
    camera = np.asarray(view['world_from_optical'])
    h, w = image.shape[:2]
    layers = []
    for points, radius, alpha, color in clouds:
        local = (points-camera[:3, 3]) @ camera[:3, :3]
        for (x, y, z), opacity in zip(local, alpha, strict=True):
            if z > view.get('near_m', .01):
                layers.append((z, view['cx']+view['fx']*x/z, view['cy']+view['fy']*y/z,
                               view['fx']*radius/z, view['fy']*radius/z, opacity, color))
    film = image.astype(np.float32)
    for z, x, y, rx, ry, opacity, color in sorted(layers, key=lambda row: -row[0]):
        left, right = max(0, int(np.floor(x-3*rx))), min(w, int(np.ceil(x+3*rx))+1)
        top, bottom = max(0, int(np.floor(y-3*ry))), min(h, int(np.ceil(y+3*ry))+1)
        if left >= right or top >= bottom:
            continue
        yy, xx = np.ogrid[top:bottom, left:right]
        visible = depth[top:bottom, left:right]
        weight = .23*opacity*np.exp(-.5*(((xx-x)/rx)**2 + ((yy-y)/ry)**2))
        weight *= (visible <= 0) | (z <= visible)
        patch = film[top:bottom, left:right]
        patch += weight[..., None] * (255*np.asarray(color)-patch)
    return film.astype(np.uint8)


def draw_views(depth_renderer, images, state, views, clouds):
    for image, view in zip(images, views, strict=True):
        frame, = depth_renderer.render(state, [view], {'depth_z'})
        yield composite(image, frame['depth_z'], view, clouds)
