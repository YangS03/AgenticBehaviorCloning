"""The symmetric Nyx film behind an off-centre pinhole view, and the requested view sampled back out of it."""


def film(view):
    """Focal length fitting the requested ray rectangle in the symmetric Nyx film."""
    w, h = view['width'], view['height']
    return min(view['fx'] * w / (w + abs(2*view['cx'] + 1 - w)),
               view['fy'] * h / (h + abs(2*view['cy'] + 1 - h)))


def film_axis(torch, n_out, n_in, scale, offset, device):
    """Pillow's bilinear affine sampling along one axis: per output pixel whether its centre falls on the film, the
    two clamped film indices and the weight of the second. Pixel edge coordinates map; centres index pixels."""
    pos = scale * (torch.arange(n_out, device=device, dtype=torch.float64) + .5) + offset
    inside = (pos >= 0) & (pos < n_in)
    pos = pos - .5
    low = torch.floor(pos)
    return inside, low.clamp(0, n_in - 1).long(), (low + 1).clamp(0, n_in - 1).long(), (pos - low).float()


def sample_film(image, view, focal):
    """The requested view (host H x W x 3 uint8) from the symmetric Nyx film ``image`` (a device tensor): the
    bilinear affine resample Pillow's ``Image.transform(AFFINE, BILINEAR)`` does (black outside the film, values
    truncated), computed on the render device before the read back."""
    w, h = view['width'], view['height']
    sx, sy = focal/view['fx'], focal/view['fy']
    dx, dy = w/2 - (view['cx']+.5)*sx, h/2 - (view['cy']+.5)*sy
    if (sx, sy, dx, dy) == (1., 1., 0., 0.):
        return image.cpu().numpy().copy()
    import torch
    x_in, x0, x1, wx = film_axis(torch, w, image.shape[1], sx, dx, image.device)
    y_in, y0, y1, wy = film_axis(torch, h, image.shape[0], sy, dy, image.device)
    film = image.float()
    top, bottom, wx = film[y0], film[y1], wx[None, :, None]
    top = top[:, x0] + (top[:, x1] - top[:, x0]) * wx
    bottom = bottom[:, x0] + (bottom[:, x1] - bottom[:, x0]) * wx
    out = (top + (bottom - top) * wy[:, None, None]).to(torch.uint8)
    out[~y_in] = 0
    out[:, ~x_in] = 0
    return out.cpu().numpy()
