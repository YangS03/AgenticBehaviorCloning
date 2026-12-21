"""Immutable texture samples are portable; texture and array handles are local."""
import hashlib
import inspect
import json
from pathlib import Path
import numpy as np
import warp as wp
from warp._src.texture import Texture
from newton._src.geometry.sdf_texture import TextureSDFData
from ars.world.physics.core.pins import methods_pinned

TABLE_FIELDS = tuple('coarse_texture subgrid_texture subgrid_start_slots sdf_box_lower sdf_box_upper inv_sdf_dx subgrid_size subgrid_size_f subgrid_samples_f fine_to_coarse num_subgrids voxel_size voxel_radius subgrids_min_sdf_value subgrids_sdf_value_range paired_samples scale_baked'.split())
TEXTURE_FIELDS = frozenset('_array_handle _array_owner _is_mipmapped _tex_handle _surface_handle _runtime device _width _height _depth _ndim _num_channels _dtype _dtype_code _filter_mode _mip_filter_mode _num_mip_levels _mip_shapes _address_mode_u _address_mode_v _address_mode_w _normalized_coords _surface_access'.split())
PARAMETERS = tuple('_width _height _depth _ndim _num_channels _dtype_code _filter_mode _mip_filter_mode _num_mip_levels _address_mode_u _address_mode_v _address_mode_w _normalized_coords'.split())

class TextureSdfHistory:
    def __init__(self, model):
        self.model=model
        self.table=model._texture_sdf_data
        self.indices=model._shape_sdf_index
        self.entries=tuple(zip(model._texture_sdf_coarse_textures,model._texture_sdf_subgrid_textures,
                               model._texture_sdf_subgrid_start_slots,strict=True))
        texture_source=Path(inspect.getfile(Texture))
        sdf_source=Path(inspect.getfile(TextureSDFData.cls))
        # Warp 1.19 / Newton 1.9, reviewed: the texture descriptor packs num_channels/dtype/modes into one metadata
        # word (binding check below compares every descriptor field) and the SDF module gains read-only segment-bound
        # samplers; the SDF table fields, texture owner fields and copy_to/copy_from are unchanged and still validated.
        if hashlib.sha256(texture_source.read_bytes()).hexdigest()!='65b195872d52b56705fd84cf8a558751f9b593a5a9e598fb657013a149660563':
            raise RuntimeError('Warp texture source mismatch')
        if hashlib.sha256(sdf_source.read_bytes()).hexdigest()!='638af5a264aaaf53b3f3b468a2b97bba611630d473ee9ef27e807fa5b33dc9bc':
            raise RuntimeError('Newton texture SDF source mismatch')
        self.methods=methods_pinned(Texture,texture_source,('__init__','copy_to','copy_from'))
        self.methods+=methods_pinned(wp.Texture3D,texture_source,('__init__','__ctype__'))
        self._validate()
        self.addresses=self._addresses()
        self.fixed=self._content_digest()

    def _validate(self):
        m=self.model
        if any(getattr(cls,name) is not method for cls,name,method in self.methods):
            raise ValueError('SDF texture methods changed')
        if m._texture_sdf_data is not self.table or m._shape_sdf_index is not self.indices:
            raise ValueError('SDF table or shape mapping replaced')
        current=tuple(zip(m._texture_sdf_coarse_textures,m._texture_sdf_subgrid_textures,
                          m._texture_sdf_subgrid_start_slots,strict=True))
        if len(current)!=len(self.entries) or any(a is not b for left,right in zip(current,self.entries) for a,b in zip(left,right)):
            raise ValueError('SDF resource owners replaced')
        if self.table.dtype is not TextureSDFData or self.table.device!=m.device or self.table.requires_grad:
            raise ValueError('SDF table type, device or gradient is not adapted')
        data=self.table.numpy()
        if data.dtype.names!=TABLE_FIELDS or len(data)!=len(self.entries):
            raise ValueError('SDF table fields or resource count changed')
        indices=self.indices.numpy()
        if indices.shape!=(m.shape_count,) or np.any(indices < -1) or np.any(indices >= len(self.entries)):
            raise ValueError('SDF shape mapping is invalid')
        for row,(coarse,subgrid,slots) in zip(data,self.entries):
            for field,texture in (('coarse_texture',coarse),('subgrid_texture',subgrid)):
                descriptor=wp.Texture3D._wp_ctype_.from_buffer_copy(row[field].tobytes())
                if texture is None:
                    if any(getattr(descriptor,name) for name,_ in descriptor._fields_):
                        raise ValueError('SDF absent texture has a live binding')
                    continue
                expected_fields=TEXTURE_FIELDS | (frozenset(('_host_ptr','_mip_host_ptrs')) if m.device.is_cpu else frozenset())
                if type(texture) is not wp.Texture3D or set(vars(texture))!=expected_fields or texture.device!=m.device:
                    raise ValueError('SDF texture owner fields or device changed')
                if texture._is_mipmapped or texture._num_mip_levels!=1 or texture._surface_access or texture._surface_handle:
                    raise ValueError('SDF mipmapped or writable texture is not adapted')
                expected=texture.__ctype__()
                if any(getattr(descriptor,name)!=getattr(expected,name) for name,_ in descriptor._fields_):
                    raise ValueError('SDF table texture binding mismatch')
            slot=row['subgrid_start_slots']
            if slots is None:
                if any(np.any(slot[field]) for field in slot.dtype.names):
                    raise ValueError('SDF absent indirection has a live binding')
            else:
                if slots.device!=m.device or slots.requires_grad or slots.dtype is not wp.uint32:
                    raise ValueError('SDF indirection type or device changed')
                expected=slots.__ctype__()
                for field in slot.dtype.names:
                    actual=getattr(expected,field)
                    actual=list(actual) if field in ('shape','strides') else actual
                    if not np.array_equal(slot[field],actual):
                        raise ValueError('SDF table indirection binding mismatch')
            for field in TABLE_FIELDS[3:]:
                if not np.isfinite(row[field]).all():raise ValueError('non-finite SDF metadata')

    def _addresses(self):
        result=[(id(self.table),self.table.ptr,self.table.numpy().tobytes()),(id(self.indices),self.indices.ptr)]
        for coarse,subgrid,slots in self.entries:
            for texture in (coarse,subgrid):
                result.append(None if texture is None else (id(texture),texture._array_handle,texture._tex_handle,
                              getattr(texture,'_host_ptr',None),id(texture._runtime)))
            result.append(None if slots is None else (id(slots),slots.ptr,tuple(slots.shape),tuple(slots.strides)))
        return tuple(result)

    def _content_digest(self):
        digest=hashlib.sha256(self.indices.numpy().tobytes())
        data=self.table.numpy()
        for row,(coarse,subgrid,slots) in zip(data,self.entries):
            for field in TABLE_FIELDS[3:]:
                digest.update(field.encode());digest.update(row[field].tobytes())
            for texture in (coarse,subgrid):
                if texture is None:digest.update(b'absent-texture');continue
                params=[int(getattr(texture,k)) for k in PARAMETERS]
                digest.update(json.dumps(params).encode())
                shape=(texture.depth,texture.height,texture.width)+((texture.num_channels,) if texture.num_channels>1 else ())
                samples=np.empty(shape,dtype=np.dtype(texture.dtype.__name__))
                texture.copy_to(samples)
                if not np.isfinite(samples).all():raise ValueError('non-finite SDF texture samples')
                digest.update(samples.dtype.str.encode());digest.update(samples.tobytes())
            if slots is None:digest.update(b'absent-slots')
            else:
                digest.update(json.dumps(list(slots.shape)).encode());digest.update(slots.numpy().tobytes())
        return digest.hexdigest()

    def check_live(self):
        self._validate()
        if self._addresses()!=self.addresses:raise ValueError('SDF resource address or table changed')
        if self._content_digest()!=self.fixed:raise ValueError('SDF samples or metadata changed')
