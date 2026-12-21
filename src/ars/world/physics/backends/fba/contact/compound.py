"""Remove buried constituent surfaces from an external rigid compound contact."""
import numpy as np
import warp as wp
from .face import shape_sdf
from newton import GeoType, ShapeFlags
wp.set_module_options({'max_unroll':0,'enable_backward':False})

@wp.struct
class Geometry:
    transforms: wp.array[wp.transform]
    bodies: wp.array[wp.int32]
    types: wp.array[wp.int32]
    scales: wp.array[wp.vec3]
    meshes: wp.array[wp.uint64]
    mesh_properties: wp.array[wp.int32]
    flags: wp.array[wp.int32]
    margins: wp.array[wp.float32]
    offsets: wp.array[wp.int32]
    indices: wp.array[wp.int32]
    radii: wp.array[wp.float32]

@wp.func
def distance(g:Geometry,p:wp.vec3,s:int):
    return shape_sdf(g.types[s],g.scales[s],g.meshes[s],g.mesh_properties[s],wp.transform_point(wp.transform_inverse(g.transforms[s]),p),0.)[0]


@wp.func
def contact_radius(g:Geometry,s:int,radius:float):
    if g.radii[s]>=0.:return g.radii[s]
    return radius

@wp.func
def union_distance(g:Geometry,p:wp.vec3,body:int,radius:float):
    best=float(1.e6)
    for entry in range(g.offsets[body],g.offsets[body+1]):
        s=g.indices[entry]
        if True:
            best=wp.min(best,distance(g,p,s)-contact_radius(g,s,radius)-g.margins[s])
    return best

@wp.kernel
def hidden(g:Geometry,shape:wp.array[wp.int32],particle:wp.array[wp.int32],
           points:wp.array[wp.vec3],normals:wp.array[wp.vec3],body_q:wp.array[wp.transform],
           radii:wp.array[wp.float32],particle_q:wp.array[wp.vec3],
           flag:wp.array[wp.int32],penetrating:wp.array[wp.bool]):
    i=wp.tid();s=shape[i];body=g.bodies[s];flag[i]=0
    if body>=0:
        radius=radii[particle[i]]
        n=wp.transform_vector(wp.transform_inverse(body_q[body]),normals[i])
        boundary=points[i]+(contact_radius(g,s,radius)+g.margins[s])*n
        center=wp.transform_point(wp.transform_inverse(body_q[body]),particle_q[particle[i]])
        penetrating[i]=wp.dot(center-boundary,n)<0.
        for entry in range(g.offsets[body],g.offsets[body+1]):
            other=g.indices[entry]
            if other!=s:
                if distance(g,boundary,other)-contact_radius(g,other,radius)-g.margins[other]<-1.e-6:
                    flag[i]=1


@wp.func
def exit_length(g:Geometry,p:wp.vec3,body:int,radius:float,direction:wp.vec3):
    travel=float(0.)
    for j in range(64):
        d=union_distance(g,p+travel*direction,body,radius)
        if d>=-1.e-7:return travel
        travel+=wp.max(-d,1.e-7)
    return float(1.e6)

@wp.kernel
def project(g:Geometry,p:wp.array[wp.vec3],bodies:wp.array[wp.int32],radii:wp.array[wp.float32],point:wp.array[wp.vec3],normal:wp.array[wp.vec3],length:wp.array[wp.float32],shape:wp.array[wp.int32]):
    i=wp.tid();x=p[i];body=bodies[i];r=radii[i]
    best=float(1.e6);direction=wp.vec3(1.,0.,0.)
    for a in range(-1,2):
        for b in range(-1,2):
            for c in range(-1,2):
                if a!=0 or b!=0 or c!=0:
                    v=wp.normalize(wp.vec3(float(a),float(b),float(c)));t=exit_length(g,x,body,r,v)
                    if t<best:best=t;direction=v
    delta=float(.5)
    for iteration in range(32):
        old=best;start=direction
        for axis in range(3):
            for sign in range(-1,2,2):
                offset=wp.vec3(0.);offset[axis]=float(sign)*delta
                v=wp.normalize(start+offset);t=exit_length(g,x,body,r,v)
                if t<best:best=t;direction=v
        if best==old:delta*=.5
    result=x+best*direction;active=int(-1);dmin=float(1.e6)
    for entry in range(g.offsets[body],g.offsets[body+1]):
        s=g.indices[entry]
        if True:
            d=distance(g,result,s)-contact_radius(g,s,r)-g.margins[s]
            if d<dmin:dmin=d;active=s
    length[i]=best;normal[i]=direction;shape[i]=active
    point[i]=result-(contact_radius(g,active,r)+g.margins[active])*direction

@wp.kernel
def seed_trials(g:Geometry,p:wp.array[wp.vec3],body:wp.array[wp.int32],radius:wp.array[wp.float32],directions:wp.array2d[wp.vec3],distances:wp.array2d[wp.float32]):
    i,k=wp.tid()
    a=k//9-1;b=(k%9)//3-1;c=k%3-1
    direction=wp.vec3(1.,0.,0.);length=float(1.e6)
    if a!=0 or b!=0 or c!=0:
        direction=wp.normalize(wp.vec3(float(a),float(b),float(c)))
        length=exit_length(g,p[i],body[i],radius[i],direction)
    directions[i,k]=direction;distances[i,k]=length


@wp.kernel
def choose_seed(directions:wp.array2d[wp.vec3],distances:wp.array2d[wp.float32],direction:wp.array[wp.vec3],length:wp.array[wp.float32],delta:wp.array[wp.float32]):
    i=wp.tid();best=float(1.e6);d=wp.vec3(1.,0.,0.)
    for k in range(27):
        if distances[i,k]<best:best=distances[i,k];d=directions[i,k]
    direction[i]=d;length[i]=best;delta[i]=.5


@wp.kernel
def refine_trials(g:Geometry,p:wp.array[wp.vec3],body:wp.array[wp.int32],radius:wp.array[wp.float32],direction:wp.array[wp.vec3],delta:wp.array[wp.float32],directions:wp.array2d[wp.vec3],distances:wp.array2d[wp.float32]):
    i,k=wp.tid();offset=wp.vec3(0.);offset[k//2]=float(2*(k%2)-1)*delta[i]
    d=wp.normalize(direction[i]+offset)
    directions[i,k]=d;distances[i,k]=exit_length(g,p[i],body[i],radius[i],d)


@wp.kernel
def choose_refinement(directions:wp.array2d[wp.vec3],distances:wp.array2d[wp.float32],direction:wp.array[wp.vec3],length:wp.array[wp.float32],delta:wp.array[wp.float32]):
    i=wp.tid();old=length[i];best=old;d=direction[i]
    for k in range(6):
        if distances[i,k]<best:best=distances[i,k];d=directions[i,k]
    direction[i]=d;length[i]=best
    if best==old:delta[i]=delta[i]*.5


@wp.kernel
def finish_projection(g:Geometry,p:wp.array[wp.vec3],body:wp.array[wp.int32],radius:wp.array[wp.float32],normal:wp.array[wp.vec3],length:wp.array[wp.float32],point:wp.array[wp.vec3],shape:wp.array[wp.int32]):
    i=wp.tid();result=p[i]+length[i]*normal[i];active=int(-1);dmin=float(1.e6);b=body[i]
    for entry in range(g.offsets[b],g.offsets[b+1]):
        s=g.indices[entry];d=distance(g,result,s)-contact_radius(g,s,radius[i])-g.margins[s]
        if d<dmin:dmin=d;active=s
    shape[i]=active;point[i]=result-(contact_radius(g,active,radius[i])+g.margins[active])*normal[i]


class CompoundContacts:
    """Model-derived body-local geometry; no physical history or clock."""
    def __init__(self, model, max_contacts=None, memory_budget=None, shape_radius=None):
        self.model = model
        self.max_contacts = max_contacts
        self.memory_budget = memory_budget
        self._capacity = 0
        self._buffers = None
        self._graphs = {}
        g = Geometry()
        for dest, src in [('transforms','shape_transform'), ('bodies','shape_body'),
                          ('types','shape_type'), ('scales','shape_scale'),
                          ('meshes','shape_source_ptr'), ('mesh_properties','_shape_mesh_properties'), ('flags','shape_flags'),
                          ('margins','shape_margin')]:
            setattr(g, dest, getattr(model, src))
        bodies = model.shape_body.numpy()
        flags = model.shape_flags.numpy()
        types = model.shape_type.numpy()
        supported = {int(t) for t in (GeoType.MESH,GeoType.CONVEX_MESH,GeoType.BOX,
                     GeoType.SPHERE,GeoType.CAPSULE,GeoType.CYLINDER,GeoType.CONE,GeoType.ELLIPSOID)}
        offsets = [0]; indices = []
        for body in range(model.body_count):
            parts=np.flatnonzero((bodies == body) & ((flags & int(ShapeFlags.COLLIDE_PARTICLES)) != 0))
            if len(parts)>1 and any(int(types[s]) not in supported for s in parts):
                raise ValueError('FBA compound contacts require finite primitive or mesh shapes')
            indices.extend(parts.tolist())
            offsets.append(len(indices))
        g.offsets = wp.array(offsets, dtype=wp.int32, device=model.device)
        g.indices = wp.array(indices, dtype=wp.int32, device=model.device)
        g.radii = shape_radius if shape_radius is not None else wp.full(model.shape_count,-1.,dtype=wp.float32,device=model.device)
        self.geometry = g

    def repair(self, state, contacts, count):
        if not count:
            return 0
        return _repair(self, state, contacts, count)

    def project(self, points, bodies, radii):
        """Same bounded search as the CPU kernel, with independent rays in parallel."""
        count=len(points);device=self.model.device
        if self.max_contacts is not None and count>self.max_contacts:
            raise RuntimeError('FBA compound contact capacity exceeded')
        if self._capacity<count:
            capacity=max(count,int(self._capacity*1.5))
            if self.memory_budget is not None and capacity*640+1024**2>self.memory_budget:
                raise RuntimeError('FBA compound projection exceeds memory budget')
            self._buffers={name:wp.empty((capacity,*shape),dtype=dtype,device=device)
                for name,dtype,shape in [('p',wp.vec3,()),('body',wp.int32,()),('radius',wp.float32,()),
                    ('point',wp.vec3,()),('normal',wp.vec3,()),('length',wp.float32,()),('shape',wp.int32,()),
                    ('directions',wp.vec3,(27,)),('distances',wp.float32,(27,)),('delta',wp.float32,())]}
            self._capacity=capacity;self._graphs={}
        b=self._buffers
        for name,values in [('p',points),('body',bodies),('radius',radii)]:
            wp.copy(b[name],wp.array(values,dtype=b[name].dtype,device=device),count=count)
        if not wp.get_device(device).is_cuda:
            wp.launch(project,count,[self.geometry,b['p'],b['body'],b['radius'],b['point'],b['normal'],b['length'],b['shape']],device=device)
        else:
            if count not in self._graphs:
                if len(self._graphs)>=8:self._graphs={}
                try:
                    with wp.ScopedCapture(device=device) as capture:self._project_parallel(count)
                    self._graphs[count]=capture.graph
                except RuntimeError:
                    self._graphs[count]=None
            graph=self._graphs[count]
            if graph is None:self._project_parallel(count)
            else:wp.capture_launch(graph)
        return tuple(b[name].numpy()[:count].copy() for name in ('point','normal','length','shape'))

    def _project_parallel(self,count):
        b=self._buffers;g=self.geometry;device=self.model.device
        query=[g,b['p'],b['body'],b['radius']]
        choose=[b['directions'],b['distances'],b['normal'],b['length'],b['delta']]
        wp.launch(seed_trials,(count,27),query+[b['directions'],b['distances']],device=device)
        wp.launch(choose_seed,count,choose,device=device)
        for _ in range(32):
            wp.launch(refine_trials,(count,6),query+[b['normal'],b['delta'],b['directions'],b['distances']],device=device)
            wp.launch(choose_refinement,count,choose,device=device)
        wp.launch(finish_projection,count,query+[b['normal'],b['length'],b['point'],b['shape']],device=device)


def _repair(owner,state,contacts,n):
    g,model=owner.geometry,owner.model
    flag=wp.empty(n,dtype=wp.int32,device=model.device)
    penetrating=wp.empty(n,dtype=wp.bool,device=model.device)
    wp.launch(hidden,n,[g,contacts.soft_contact_shape,contacts.soft_contact_particle,contacts.soft_contact_body_pos,contacts.soft_contact_normal,state.body_q,model.particle_radius,state.particle_q,flag,penetrating],device=model.device)
    bad=flag.numpy()!=0
    if not bad.any():return 0
    shape=contacts.soft_contact_shape.numpy()[:n];particle=contacts.soft_contact_particle.numpy()[:n];body=model.shape_body.numpy()[shape]
    groups=sorted(set(zip(particle[bad].tolist(),body[bad].tolist())))
    bq=state.body_q.numpy();q=state.particle_q.numpy();radii=model.particle_radius.numpy()
    keep=np.ones(n,bool);overlap=penetrating.numpy()
    points=[];bs=[];rs=[];projected=[]
    for p,b in groups:
        inds=np.flatnonzero((particle==p)&(body==b))
        if not overlap[inds].any():
            # Speculative planes can be culled, but cannot seed an interior projection.
            if not bad[inds].all():keep[inds]=~bad[inds]
            continue
        projected.append(inds)
        xf=wp.transform(wp.vec3(*bq[b,:3]),wp.quat(*bq[b,3:]));points.append(wp.transform_point(wp.transform_inverse(xf),wp.vec3(*q[p])));bs.append(b);rs.append(radii[p])
    size=len(groups);dev=model.device
    if projected:
        anchors,normals,lengths,ss=owner.project(points,bs,rs)
        if not np.isfinite(lengths).all() or (lengths>=1.e6).any():raise RuntimeError('compound projection failed')
    fields=('soft_contact_particle','soft_contact_shape','soft_contact_body_pos','soft_contact_body_vel','soft_contact_normal','soft_contact_indices','soft_contact_barycentric')
    data={name:getattr(contacts,name).numpy()[:n].copy() for name in fields}
    for k,inds in enumerate(projected):
        b=bs[k]
        if lengths[k]==0:
            # Outside the envelope: retain visible speculative rows unchanged.
            keep[inds]=~bad[inds]
            continue
        i=inds[0];keep[inds[1:]]=False
        xf=wp.transform(wp.vec3(*bq[b,:3]),wp.quat(*bq[b,3:]));data['soft_contact_shape'][i]=ss[k];data['soft_contact_body_pos'][i]=anchors[k];data['soft_contact_normal'][i]=wp.transform_vector(xf,wp.vec3(*normals[k]));data['soft_contact_body_vel'][i]=0
    count=int(keep.sum())
    for name in fields:
        arr=getattr(contacts,name);wp.copy(arr,wp.array(data[name][keep],dtype=arr.dtype,device=dev),count=count)
    contacts.soft_contact_count.assign(np.array([count],np.int32))
    return size
