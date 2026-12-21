"""Compile the supported rigid scene; no discovery or implicit content."""
from ars.base.contracts.scene.config import SceneConfig


def cuda_graph_supported(config: SceneConfig, device, *, checkpoints=False):
    """Whether this scene can run its control step as a CUDA graph on this device: the rules compile_scene and
    Execution enforce when a graph is requested (FBA and Host contact_impulse without exchange_substeps need eager
    steps), plus the checkpoint preflight when checkpoints are on. Callers that run any scene (the trial pipeline)
    request the graph only where it holds."""
    if not str(device).startswith('cuda'):
        return False
    if config.fba is not None:
        return False
    if config.host is not None and config.host.feedback == 'contact_impulse' and config.host.exchange_substeps is None:
        return False
    if checkpoints:
        from ars.base.contracts.checkpoint import assess_configuration
        return not assess_configuration(config, device=device, use_cuda_graph=True, num_worlds=None)['issues']
    return True


def compile_scene(config: SceneConfig, *, device, use_cuda_graph, cache, num_worlds=None, progress=None, checkpoints=False, checkpoint_context=None, warmup=True, worlds_mode='batched', _pieces=None, _template=None, _cable_cuts=None):
    """warmup=False: an execution that only reads its start state (renders, inspection); it skips the two warmup control
    blocks, so its solver buffers are not those of a stepped execution. Single world without checkpoints only.
    worlds_mode='process' with num_worlds: ProcessWorlds (world.scene.process_worlds), one single-world execution per
    world in its own worker process; device may then list one device per world."""
    if config.initial_checkpoint:
        # Saved solver history uses the eager single-world boundary profile.
        checkpoints = checkpoints or 'boundaries'
        warmup, use_cuda_graph = True, False
    if not warmup and (num_worlds is not None or checkpoints or checkpoint_context or (use_cuda_graph and _pieces is None)):
        raise ValueError('warmup=False is for a single-world start-state execution without checkpoints or CUDA graph')
    from ars.base.contracts.checkpoint import CheckpointMode, validate_profile
    from ars.world.physics.core.registry import build_effects, check_combination
    mode = CheckpointMode.parse(checkpoints)
    # Before the process branch too: a restore context with checkpoints off is refused there as well.
    if checkpoint_context is not None and not mode.enabled:
        raise ValueError('checkpoint context requires enabled checkpoints')
    if worlds_mode == 'process':
        devices = [device] if isinstance(device, str) else list(device)
        for each in dict.fromkeys(devices):
            check_combination(config, num_worlds, mode, use_cuda_graph, device=each, worlds_mode=worlds_mode)
        from ars.world.scene.process_worlds import ProcessWorlds
        return ProcessWorlds(config, num_worlds, device=device, use_cuda_graph=use_cuda_graph, cache=cache)
    check_combination(config, num_worlds, mode, use_cuda_graph, device=device, worlds_mode=worlds_mode)
    from ars.world.physics.core.assembly import (make_solver, make_collision, build_scene_interactions, cutting_backend,
                                                   warm_cut_kernels, cable_cutting_backend, contact_materials, sleep_steps)
    cable_cuts = any(c.cuttable for c in config.cables)
    if config.cuttables and cable_cuts:
        raise ValueError('cuttable cables and cuttable objects cannot share a scene')
    if config.cuttables and _pieces is None:
        from ars.world.scene.cutting import CuttingExecution
        template = {}
        fracture = any(c.fracture for c in config.cuttables)
        def build(parts, *, carry=False):
            # A fracture carry publishes the fresh solver sample before its first stepped graph.
            initialize = not carry or (use_cuda_graph and not fracture) or mode.enabled or bool(config.particles or config.cloth_uipc)
            return compile_scene(config, device=device, use_cuda_graph=use_cuda_graph, cache=cache, progress=progress,
                                 checkpoints=checkpoints, checkpoint_context=checkpoint_context, warmup=warmup and initialize,
                                 _pieces=parts, _template=template)
        return CuttingExecution(config, build, cutting_backend())
    if cable_cuts and _cable_cuts is None:
        if num_worlds is not None:
            raise ValueError('cuttable cables run in a single world')
        from ars.world.scene.cable_cutting import CableCuttingExecution
        def build(cuts):
            return compile_scene(config, device=device, use_cuda_graph=use_cuda_graph, cache=cache, progress=progress,
                                 checkpoints=checkpoints, checkpoint_context=checkpoint_context, warmup=warmup,
                                 _cable_cuts=cuts)
        return CableCuttingExecution(config, build, cable_cutting_backend())
    def phase(stage, **details):
        if progress is not None:progress(stage,**details)
    if mode.enabled:
        validate_profile(config, device=device, use_cuda_graph=use_cuda_graph, num_worlds=num_worlds)
    phase('engine_initialization')
    from ars.base.records.artifacts import checked_root
    from ars.world.physics.core.execution.execution import Execution
    import newton
    import warp as wp

    cache = checked_root(cache)
    if config.model_robots or config.objects:
        from ars.world.robots.adapters import newton as robot_models, verified as robot_options
    if config.model_robots:
        config = robot_options.scene_with_verified_options(config, cache)
    # Holds core.device_lock for the whole build; kernels go to <cache>/warp or the opt-in shared cache.
    from ars.world.scene.engine import warp_initialized
    # A cold single-world CUDA start gets a helper process that compiles its kernels on the other cores.
    from contextlib import nullcontext
    from ars.world.scene.kernel_helper import assisted
    whole = num_worlds is None and _pieces is None and _template is None and _cable_cuts is None and checkpoint_context is None
    helper = assisted(config, device=device, cache=cache, use_cuda_graph=use_cuda_graph, warmup=warmup,
                      checkpoints=mode.value) if whole else nullcontext()
    with warp_initialized(cache), helper:
        with wp.ScopedDevice(device):
            phase('model_assembly')
            from ars.world.physics.core.builders.rigid import build_ground, build_statics, build_bodies, filter_tangent_planes
            if not _template:
                builder = newton.ModelBuilder(gravity=(0., 0., config.gravity))
                if config.solver == "mujoco":
                    # Per-shape MuJoCo contact attributes exist for every MuJoCo scene (imported MJCF registers them too), so
                    # the ARS contact defaults apply to builder-made boxes and the ground as well.
                    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
                # Build order fixes shape/body/joint indices and so the model identity: do not reorder.
                shape_entities = build_ground(builder, config)
                shape_entities.update(build_statics(builder, config.statics, config.contact_gap))
                shape_entities.update(build_bodies(builder, config.bodies, config.contact_gap, config.thermal))
                pending=()
                if config.robots:
                    from ars.world.robots.build import add_robot
                    pending=tuple(add_robot(builder,robot) for robot in config.robots)
                imported = [];managers = {}
                if config.model_robots:
                    imported, entities = robot_models.add_instances(builder, config.model_robots, managers=managers, cache=cache,
                        solver=config.solver, phase=phase, force_sdf=bool(config.one_way and config.one_way.full_surface))
                    shape_entities.update(entities)
                objects = []
                if config.objects:
                    # Passive objects take the robot MJCF path but get no command bindings.
                    objects, entities = robot_models.add_instances(builder, config.objects, managers=managers, cache=cache,
                        solver=config.solver, phase=phase, passive=True,
                        force_sdf=bool(config.one_way and config.one_way.full_surface))
                    shape_entities.update(entities)
                if _template is not None:
                    # Fragments have free joints and cannot be tangent-plane exclusions.
                    filter_tangent_planes(builder)
                    _template['assembly'] = builder, shape_entities, pending, imported, objects
            if _template:
                from copy import deepcopy
                source, entities, pending, imported, objects = _template['assembly']
                # Mesh.finalize caches device meshes by device and BVH mode. Share geometry,
                # isolate mutable builder tables (including custom MJCF attributes).
                builder = deepcopy(source, {id(mesh): mesh for mesh in source.shape_source})
                shape_entities = entities.copy()
            if _pieces is not None:shape_entities.update(_pieces.build(builder,config.contact_gap))
            contact_materials(builder, config, shape_entities)
            owners = build_scene_interactions(builder, config)
            rod_spans=()
            if config.rods and config.host is None:
                from ars.world.physics.core.builders.rope import build_rods
                rod_spans=build_rods(builder,config.rods)
            particle_spans=()
            if config.cloths or config.softs or config.particles or config.cables:
                from ars.world.physics.core.builders.particles import build_particles
                particle_spans=build_particles(builder,config,_cable_cuts)
            if config.host is not None:
                if config.rods:
                    from ars.world.physics.core.builders.rope import build_host_rods
                    particle_spans+=build_host_rods(builder,config.rods)
                builder.particle_flags=[int(v)&~int(newton.ParticleFlags.ACTIVE) for v in builder.particle_flags]
            # add_builder copies global defaults; the resolved scene remains authoritative.
            builder.gravity=(0.,0.,config.gravity)
            if config.solver=="vbd" or config.one_way is not None:builder.color()
            if config.solver == "mujoco" and _template is None:
                filter_tangent_planes(builder)
            template_counts=(builder.body_count,builder.shape_count,builder.joint_count,builder.joint_coord_count,builder.joint_dof_count)
            if num_worlds is not None:
                replicated=newton.ModelBuilder(gravity=(0.,0.,config.gravity))
                replicated.replicate(builder,world_count=num_worlds)
                builder=replicated
            phase('model_finalization')
            model = builder.finalize(device=device)
            if (config.fba is not None or config.particles) and model.particle_colors is not None:
                # Newton allocates this VBD-only buffer without initializing it
                # when coloring is skipped. FBA, PBF and MPM solvers never consume it, but the
                # portable model identity must not hash allocator residue.
                model.particle_colors.zero_()
            from dataclasses import replace
            target_starts=model.joint_q_start.numpy()
            bindings=tuple(replace(binding,target_indices=tuple(int(target_starts[j]) for j in joints)) for binding,joints in pending)
            if config.solver != 'mujoco':collision = make_collision(model, config)
            particle_sets=[]
            if config.cloths or config.softs:
                from ars.world.physics.core.builders.particles import apply_particle_materials, resolve_particle_sets
                apply_particle_materials(model,config,particle_spans)
                if any(c.sets for c in config.cloths+config.softs):
                    particle_sets=resolve_particle_sets(model,config.cloths+config.softs,particle_spans)
            phase('physics_initialization')
            fba_options = None
            if config.fba is not None:
                from ars.world.physics.backends.fba.integration.assembly import resolve_options
                fba_options = resolve_options(model,config,particle_spans,shape_entities)
            solver = make_solver(model,config,checkpoints=mode.enabled,fba_options=fba_options, particle_spans=particle_spans, pieces=_pieces)
            if config.solver == 'mujoco':collision = make_collision(model, config, solver)
            if _template and "bindings" not in _template and warmup:
                warm_cut_kernels(solver)
            # Imported shapes and actuators precede every cut piece, so their indices stay fixed.
            if _template and 'bindings' in _template:
                model_bindings, render = _template['bindings']
                owners.update(render)
            else:
                model_bindings = ()
                if imported:
                    model_bindings = robot_models.bind(model, imported, replicated=num_worlds is not None)
                if objects:
                    if num_worlds is None:
                        owners['render_skins'] = robot_models.object_render_skins(model, objects)
                    owners['render_materials'] = robot_models.object_render_materials(model, objects, replicated=num_worlds is not None)
                    owners['render_srgb'] = robot_models.object_render_srgb(model, objects, replicated=num_worlds is not None)
                if _template:
                    _template['bindings'] = model_bindings, owners.copy()
            # Physics owners that Execution (world.physics.core.execution.execution) builds at its original construction points.
            from ars.world.physics.manipulation.body_drag import BodyDrag
            from ars.world.physics.manipulation.dragging import ObjectDragger
            from ars.world.physics.backends.mujoco.static_positions import StaticPositions
            from ars.world.scene.checkpoints import CheckpointProviders
            owners.update(sleep_steps=sleep_steps(),rigid_dragger=ObjectDragger,static_positions=StaticPositions,checkpoint_providers=CheckpointProviders,body_drag=BodyDrag)
            if model_bindings:
                from ars.world.robots.drives.live import base_drives
                owners['base_drives'] = base_drives(model_bindings, config, device)
            if num_worlds is not None:
                from ars.world.physics.core.execution.worlds import WorldExecution,WorldLayout
                layout=WorldLayout(num_worlds,*template_counts,len(model.joint_target_q)//num_worlds)
                return WorldExecution(model,solver,collision,config,use_cuda_graph=use_cuda_graph,bindings=bindings,layout=layout,model_bindings=model_bindings,checkpoint_mode=mode,checkpoint_context=checkpoint_context,
                                      effects=build_effects(config, num_worlds=num_worlds, base_drives=owners.get('base_drives')),**owners)
            topology = []
            if config.cloths or config.softs:
                from ars.world.physics.core.builders.particles import deformable_topology
                topology = deformable_topology(model, config, particle_spans, particle_sets,
                                               backend='ars-fba' if config.fba is not None else None)
            host=None
            if config.host is not None:
                from ars.world.physics.backends.superdex.stage import Host
                host=Host(model,config,particle_sets,checkpoint_constraints=mode.enabled);topology=[]
            phase('execution_initialization')
            from ars.world.physics.backends.mujoco import health as health_signals
            effects=build_effects(config, particle_sets=particle_sets, base_drives=owners.get('base_drives'), host=host,
                                  pieces=_pieces, cable_cuts=_cable_cuts)
            try:return Execution(model, solver, collision, config, health_contacts=health_signals.MuJoCoHealthSignals, cloth_health=health_signals.cloth_health, checkpoint_mode=mode,checkpoint_context=checkpoint_context, effects=effects, deformable_topology=topology, use_cuda_graph=use_cuda_graph, bindings=bindings, particle_spans=particle_spans, rod_spans=rod_spans, model_bindings=model_bindings, warmup=warmup, **owners)
            except Exception:
                if host is not None:host.close()
                raise
