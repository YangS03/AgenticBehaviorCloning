"""Camera-ray transmission across open dielectric sheets."""
import warp as wp


@wp.func
def transmitted(c: float, ior: float, weight: float):
    # Unpolarized Fresnel, including internal reflections between parallel interfaces.
    if ior == 1.:
        return weight
    ct = wp.sqrt(1. - (1. - c*c)/(ior*ior))
    rs = (c-ior*ct)/(c+ior*ct)
    rp = (ior*c-ct)/(ior*c+ct)
    return weight*.5*((1.-rs*rs)/(1.+rs*rs) + (1.-rp*rp)/(1.+rp*rp))


@wp.struct
class Sheet:
    mesh: wp.uint64
    local: wp.transform
    ior: float
    weight: float


@wp.kernel
def sheet_weights(sheets: wp.array(dtype=Sheet), optical: wp.mat33, eye: wp.vec3, focal: float,
                  near: float, result: wp.array2d(dtype=float)):
    y, x = wp.tid()
    ray = wp.normalize(optical*wp.vec3(float(x)+.5-.5*float(result.shape[1]),
                                       float(y)+.5-.5*float(result.shape[0]), focal))
    gain = float(1.)
    crossed = bool(False)
    receiver_gain = float(0.)
    for j in range(sheets.shape[0]):
        s = sheets[j]
        receiver_gain += transmitted(1., s.ior, s.weight)
        d = wp.transform_vector(s.local, ray)
        p = wp.transform_point(s.local, eye+near*ray)
        for i in range(8):
            hit = wp.mesh_query_ray(s.mesh, p, d, 1.e5)
            if not hit.result:
                break
            crossed = True
            gain *= transmitted(wp.min(1., wp.abs(wp.dot(hit.normal, d))), s.ior, s.weight)
            p += (hit.t+.00001)*d
    result[y,x] = gain if crossed else receiver_gain/float(sheets.shape[0])
