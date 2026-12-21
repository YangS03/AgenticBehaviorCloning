"""ARS world frame conventions, the single definition every renderer backend converts from.

World: right-handed, +Z up, metres. Environment maps (``render_appearance`` ``environment``) are equirectangular
lat-long images, row 0 at the zenith, with the Blender world convention: the image centre (u = 0.5) faces +X and
u decreases counter-clockwise seen from above (+Y at u = 0.25, -X at the seam u = 0, -Y at u = 0.75).
``environment.rotation_deg`` is in degrees and turns the map like Blender's Mapping-node Z rotation of the world
vector: the lookup direction is rotated by +rotation_deg about +Z before the lookup, so the visible map turns
clockwise seen from above (rotation_deg = 90 brings the map centre from +X to -Y). Measured: Nyx (gs-nyx 0.1.9)
draws exactly this. Every backend must pass tests/unit/test_world_frame.py (its own mapping, math level) and the
render check tests/integration/test_env_map_convention.py.

Quaternions are (x, y, z, w), scalar last, everywhere in ARS (Newton/Warp ``transform`` order, ``local_pose`` rows,
scene files). A renderer that takes scalar-first quaternions reorders with ``WXYZ_FROM_XYZW``.

Camera poses are optical camera-to-world 4x4 matrices: columns right, down, forward (the pinhole ``K`` basis,
``world_from_optical`` in ``ars.render-view.v1``). Renderers take one of two other forms of the same pose: the
back basis (columns right, up, back: OpenGL, Newton, Nyx; the optical axes scaled by ``OPTICAL_TO_BACK``) and that
back basis in USD's row-vector layout (basis vectors in the rows, translation in the last row). The array helpers
that apply these (``quat_wxyz``, ``optical_to_back``, ``usd_camera_matrix``) are ``world.render.poses``: this
module stays free of numpy.
"""
import math

UP_AXIS = 'Z'
UP = (0., 0., 1.)
METRES_PER_UNIT = 1.
ENV_U_OF_PLUS_X = .5  # lat-long u at which +X is seen with rotation_deg = 0
QUAT_ORDER = 'xyzw'
WXYZ_FROM_XYZW = (3, 0, 1, 2)  # indices into an (x, y, z, w) quaternion that give (w, x, y, z)
OPTICAL_TO_BACK = (1., -1., -1.)  # optical camera axes scaled into right/up/back (diagonal of the basis change)


def env_uv(direction, rotation_deg=0.):
    """(u, v) in [0, 1) x [0, 1] of the environment texel seen along world ``direction`` (v = 0 is the top row)."""
    x, y, z = (float(c) for c in direction)
    azimuth = math.degrees(math.atan2(y, x)) + float(rotation_deg)
    u = (ENV_U_OF_PLUS_X - azimuth / 360.) % 1.
    return u, .5 - math.degrees(math.asin(max(-1., min(1., z / math.sqrt(x * x + y * y + z * z))))) / 180.


def env_direction(u, v, rotation_deg=0.):
    """Unit world direction from which environment texel (u, v) is seen (inverse of ``env_uv``)."""
    azimuth = math.radians(360. * (ENV_U_OF_PLUS_X - u) - float(rotation_deg))
    elevation = math.radians(180. * (.5 - v))
    return (math.cos(elevation) * math.cos(azimuth), math.cos(elevation) * math.sin(azimuth), math.sin(elevation))


def latlong_yaw_deg(rotation_deg, native_u_of_plus_x):
    """Yaw (degrees about world +Z) of a renderer's lat-long frame that draws the ARS convention.

    For a renderer whose own lat-long has its pole on its local +Z, u decreasing counter-clockwise and its local +X at
    ``native_u_of_plus_x``: placing that frame at world_from_native = Rz(yaw) shows texel (u, v) along
    ``env_direction(u, v, rotation_deg)``."""
    return (360. * (ENV_U_OF_PLUS_X - float(native_u_of_plus_x)) - float(rotation_deg) + 180.) % 360. - 180.


def rotation_z(degrees):
    """3x3 column-vector rotation about +Z (rows as tuples)."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return ((c, -s, 0.), (s, c, 0.), (0., 0., 1.))


def compose_pose(a, b):
    """Compose two poses in metres/xyzw: parent_from_child * child_from_target."""
    x, y, z, w = a[3:]
    vx, vy, vz = b[:3]
    tx, ty, tz = 2*(y*vz-z*vy), 2*(z*vx-x*vz), 2*(x*vy-y*vx)
    qx, qy, qz, qw = b[3:]
    return [a[0]+vx+w*tx+y*tz-z*ty, a[1]+vy+w*ty+z*tx-x*tz, a[2]+vz+w*tz+x*ty-y*tx,
            w*qx+x*qw+y*qz-z*qy, w*qy-x*qz+y*qw+z*qx, w*qz+x*qy-y*qx+z*qw,
            w*qw-x*qx-y*qy-z*qz]


def tcp_pose_in_base(world_from_base, world_from_tcp):
    """TCP in robot base coordinates; both inputs and output are (x,y,z,qx,qy,qz,qw), metres/xyzw."""
    bx, by, bz, bw = world_from_base[3:]
    x, y, z, w = world_from_tcp[3:]
    dx, dy, dz = (world_from_tcp[i] - world_from_base[i] for i in range(3))
    # Inverse base rotation applied to the world displacement and TCP orientation.
    px = (1-2*(by*by+bz*bz))*dx + 2*(bx*by+bz*bw)*dy + 2*(bx*bz-by*bw)*dz
    py = 2*(bx*by-bz*bw)*dx + (1-2*(bx*bx+bz*bz))*dy + 2*(by*bz+bx*bw)*dz
    pz = 2*(bx*bz+by*bw)*dx + 2*(by*bz-bx*bw)*dy + (1-2*(bx*bx+by*by))*dz
    return (px, py, pz, bw*x-bx*w-by*z+bz*y, bw*y+bx*z-by*w-bz*x,
            bw*z-bx*y+by*x-bz*w, bw*w+bx*x+by*y+bz*z)


def rpy_from_quat(q):
    """(roll, pitch, yaw) in rad of an xyzw quaternion: extrinsic X-Y-Z, R = Rz(yaw) Ry(pitch) Rx(roll) (scipy 'xyz',
    Blender XYZ); at pitch = +-pi/2 the roll carries the whole rotation about the remaining axis and yaw is 0."""
    r = rotation_matrix(q)
    sine = max(-1., min(1., -r[2][0]))
    if abs(sine) < 1 - 1e-9:
        return math.atan2(r[2][1], r[2][2]), math.asin(sine), math.atan2(r[1][0], r[0][0])
    return math.atan2(-r[1][2], r[1][1]), math.copysign(math.pi / 2, sine), 0.


def cloth_corner(center, size, quaternion):
    """Grid cloth local origin is its corner; tool placement is its centre (metres/xyzw)."""
    return compose_pose([*center, *quaternion], [-size[0]/2, -size[1]/2, 0., 0., 0., 0., 1.])[:3]


def rotation_matrix(q):
    w,x,y,z=(q[i] for i in WXYZ_FROM_XYZW)
    return ((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)),
            (2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)),
            (2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)))


def base_velocity(pose, com_twist, local_com):
    """Velocity at the chassis origin, expressed on chassis axes (m/s and rad/s)."""
    rotation = rotation_matrix(pose[3:])
    linear, angular = com_twist[:3], com_twist[3:]
    v, w = ([sum(float(row[i])*float(x) for row, x in zip(rotation, vector)) for i in range(3)]
            for vector in (linear, angular))
    x, y, z = local_com
    return (v[0]-w[1]*z+w[2]*y, v[1]-w[2]*x+w[0]*z, v[2]-w[0]*y+w[1]*x, *w)


def planar_base_state(pose, com_twist, local_com):
    """World-frame x/y/yaw and twist at the chassis origin from Newton body state."""
    x, y, z, w = map(float, pose[3:])
    vx, vy, _, wx, wy, wz = map(float, com_twist)
    rx, ry, rz = compose_pose([0., 0., 0., x, y, z, w], [*local_com, 0., 0., 0., 1.])[:3]
    hx, hy = 1 - 2*(y*y + z*z), 2*(w*z + x*y)
    return dict(base_pose=dict(x=float(pose[0]), y=float(pose[1]), yaw_deg=math.degrees(math.atan2(hy, hx))),
                base_twist=dict(vx_m_s=vx - wy*rz + wz*ry, vy_m_s=vy - wz*rx + wx*rz,
                                wz_deg_s=math.degrees(wz)))


def qmul(a, b):
    ax, ay, az, aw = a; bx, by, bz, bw = b
    return [aw*bx+ax*bw+ay*bz-az*by, aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw, aw*bw-ax*bx-ay*by-az*bz]

def qaxis(v):
    """Unit xyzw quaternion of an axis-angle vector (rad)."""
    angle = math.sqrt(sum(c*c for c in v))
    if angle < 1e-12:
        return [0., 0., 0., 1.]
    s = math.sin(angle / 2) / angle
    return [v[0]*s, v[1]*s, v[2]*s, math.cos(angle / 2)]


def normalized(q):
    n = math.sqrt(sum(c*c for c in q)) or 1.
    return [c/n for c in q]
