"""Scene-write tools for physics fields (contamination, deformables, liquids); a mixin of SceneTools."""

from ..session.common import ToolError



FILM_TOOL_SPEC = ('write', 'Replace libuipc adhered films (cloth_uipc.films) and colliders; presets foil/pe_cling/pet_protector; compatible with behavior scripts.',
                  {'type': 'object', 'additionalProperties': False, 'required': ['films'], 'properties': {
                      'films': {'type': 'array', 'items': {'type': 'object'}},
                      'colliders': {'type': 'array', 'items': {'type': 'object'}},
                      'soft_substrates': {'type': 'array', 'items': {'type': 'object'}},
                      'cloth_friction': {'type': 'number'},
                      'tolerance': {'type': 'string', 'enum': ['tight', 'fast']}}})

class PhysicsFieldTools:
    """Needs `self._scene_fields`, `self._repo` and `self._inside_agent` from SceneTools."""

    @staticmethod
    def particle_readout(state):
        """ars_state particle fields. liquids: per liquid, mL and fraction in each measured container and P90 level (m) per container.
        Outside containers, material supported by a non-container surface, directly or through a deposit, is spilled.
        Airborne material is in flight. particle_loads (two-way scenes): force (N, world xyz) the liquid or grains applied
        to each body over the last step."""
        out = {}
        regions = state.get('particle_regions') or {}
        bags = [k for k, v in regions.items() if v.get('material') == 'filled_shell']
        if bags:
            from ars.base.tasks.particle_goals import shell_readout
            out['beanbags'] = {k: shell_readout(state, k) for k in bags}
        elif regions:
            out['liquids'] = {name: dict(volumes_ml={k: round(v, 2) for k, v in row['volumes_ml'].items()},
                                         fractions={k: round(v, 4) for k, v in row['fractions'].items()},
                                         levels_m={k: round(v, 4) for k, v in row['levels'].items()})
                              for name, row in regions.items()}
            for name, row in regions.items():
                if 'emitter' in row:
                    out['liquids'][name]['emitter'] = row['emitter']
                if 'lifecycle' in row:
                    lc = row['lifecycle']
                    out['liquids'][name]['lifecycle'] = {
                        k: ({bk: round(bv, 4) for bk, bv in v.items()} if isinstance(v, dict) else round(v, 4))
                        for k, v in lc.items()
                    }
        if 'gas' in state:
            out['gas'] = state['gas']
        if state.get('particle_loads'):
            out['particle_loads'] = {k: [round(v, 4) for v in f] for k, f in state['particle_loads'].items()}
        if 'temperature_k' in state:
            out.update(temperature_k=state['temperature_k'], thermal_energy_j=state['thermal_energy_j'])
        if state.get('surface_fluids'):
            out['surface_fluids'] = dict(state['surface_fluids'])
        if state.get('particle_sinks'):
            out['particle_sinks'] = dict(state['particle_sinks'])
        return out

    async def ars_scene_set_contamination(self, surfaces=None, writing=None):
        fields = {}
        if surfaces is not None:
            fields['contaminated_surfaces'] = surfaces
        if writing is not None:
            fields['writing'] = writing
        return await self._scene_fields('ars_scene_set_contamination', fields)

    async def ars_scene_set_liquids(self, liquids, containers=None, particle_options=None, surface_fluids=None, thermal=..., gas=...):
        # Material defaults to water when omitted; the scene's other particle_options are kept.
        rows = [dict(row, material=row.get('material', 'water')) if isinstance(row, dict) else row for row in liquids]
        options = dict(self._repo().scene().get('particle_options') or {})
        options.update(particle_options or {})
        if containers is not None:options['containers'] = containers
        if surface_fluids is not None:options['surface_fluids'] = surface_fluids
        fields = dict(particles=rows, particle_options=options if rows else None)
        if thermal is not ...:
            fields['thermal'] = thermal
        if gas is not ...:
            fields['gas'] = gas
        return await self._scene_fields('ars_scene_set_liquids', fields)

    async def ars_scene_set_deformables(self, softs, fba=None, soft_iterations=None, substeps=None, solver_iterations=None,
                                       control_hz=None, cloths=None, contact_stiffness=None, self_contact=True,
                                       backend=None, cloth_uipc=None, porous_bath=None):
        from ars.base.contracts.scene import cushions
        from .cloth import grid_cloths, uipc_cloths
        if backend not in (None, 'uipc', 'fba'):
            raise ToolError("cloth backend must be 'uipc' or 'fba'")
        scene = self._repo().scene()
        assets = {}
        report = None
        staged = lambda path: self._inside_agent(self._repo(), path)
        has_loops = bool(cloth_uipc and cloth_uipc.get('elastic_loops'))
        if cloths or has_loops:
            chosen = backend
            if chosen is None:
                chosen = 'fba' if (softs or fba is not None or contact_stiffness is not None) else 'uipc'
            if chosen == 'uipc':
                if porous_bath is not None:
                    raise ToolError('porous_bath requires an FBA soft volume')
                if softs:
                    raise ToolError('cloth_uipc cannot be combined with volumetric softs; use backend="fba" when softs are present')
                if fba is not None or contact_stiffness is not None:
                    raise ToolError('backend="uipc" does not take FBA options (fba, contact_stiffness); use cloth_uipc instead')
                uipc_cfg, report = uipc_cloths(cloths or [], self._repo().root, cloth_uipc, staged=staged, assets=assets)
                fields = dict(softs=[], cloths=[], cloth_uipc=uipc_cfg, fba=None, fba_coupling=None, solver='mujoco')
                fields.update({k: v for k, v in dict(substeps=substeps, solver_iterations=solver_iterations,
                                                     control_hz=control_hz).items() if v is not None})
                return await self._scene_fields('ars_scene_set_deformables', fields, cloth_report=report, surface_assets=assets)
            if cloth_uipc is not None:
                raise ToolError('backend="fba" does not take cloth_uipc options')
        if backend == 'uipc' and not cloths:
            raise ToolError('backend="uipc" requires at least one cloth')
        if cloth_uipc is not None and not cloths:
            raise ToolError('cloth_uipc options require cloths')
        options = dict(fba or {})
        # Cushion, pillow and bolster rows (base.contracts.scene.cushions) expand into shaped softs and the FBA options
        # their fills were validated with.
        pillows = [row for row in softs if cushions.is_cushion(row)] if isinstance(softs, list) else []
        if pillows:
            try:
                softs = [cushions.expand(row) if cushions.is_cushion(row) else row for row in softs]
                options = cushions.fba_options(pillows, options)
            except (ValueError, TypeError) as exc:raise ToolError(f'cushion soft: {exc}') from exc
            if soft_iterations is None:soft_iterations = cushions.SOFT_ITERATIONS
        if soft_iterations is None:soft_iterations = 10
        fields = dict(softs=softs)
        if porous_bath is not None:
            fields['porous_bath'] = porous_bath
        elif scene.get('porous_bath') and scene['porous_bath']['body'] not in {s['name'] for s in softs}:
            fields['porous_bath'] = None
        if cloths is not None and not cloths:
            fields['cloths'] = []
            fields['cloth_uipc'] = None
        if softs and scene.get('cloth_uipc') is not None and cloths is None:
            raise ToolError('volumetric softs cannot be combined with existing cloth_uipc; pass cloths=[] or backend="fba"')
        present = bool(cloths) if cloths is not None else bool(scene.get('cloths'))
        if present:
            if contact_stiffness is None:raise ToolError('contact_stiffness is required when cloth is present')
            options.update(contact_stiffness=contact_stiffness, particle_enable_self_contact=self_contact)
            options.setdefault('memory_budget_bytes', 24 << 30)
            if substeps is None:substeps = max(4, scene.get('substeps', 4))
        if cloths is not None and cloths:
            declared, report, friction = grid_cloths(cloths, self._repo().root, options, self_contact,
                                                     staged=staged, assets=assets)
            fields['cloths'] = declared
            fields['cloth_uipc'] = None
            fields['soft_contact'] = dict(scene.get('soft_contact', {}), friction=friction)
        if pillows and 'soft_contact' not in fields:
            fields['soft_contact'] = dict(scene.get('soft_contact') or {})
            fields['soft_contact'].setdefault('friction', cushions.SOFT_FRICTION)
        fields.update(fba=options if softs or present else None,
                      fba_coupling=dict(direction='two_way', soft_iterations=soft_iterations) if softs or present else None)
        if (porous_bath or scene.get('porous_bath')) and not any(scene.get(k) for k in ('bodies','model_robots','objects')):
            fields.update(solver='fba', fba_coupling=None)
        fields.update({k: v for k, v in dict(substeps=substeps, solver_iterations=solver_iterations, control_hz=control_hz).items() if v is not None})
        return await self._scene_fields('ars_scene_set_deformables', fields, cloth_report=report, surface_assets=assets)

    async def ars_scene_set_films(self, films, colliders=None, soft_substrates=None, cloth_friction=None, tolerance=None):
        existing = dict(self._repo().scene().get('cloth_uipc') or {})
        cloths = list(existing.get('cloths') or ())
        if not films and not cloths:
            return await self._scene_fields('ars_scene_set_films', dict(cloth_uipc=None))
        uipc = dict(existing, films=list(films))
        if colliders is not None:
            uipc['colliders'] = list(colliders)
        if soft_substrates is not None:
            uipc['soft_substrates'] = list(soft_substrates)
        if cloth_friction is not None:
            uipc['cloth_friction'] = cloth_friction
        if tolerance is not None:
            uipc['tolerance'] = tolerance
        return await self._scene_fields('ars_scene_set_films', dict(cloth_uipc=uipc))
