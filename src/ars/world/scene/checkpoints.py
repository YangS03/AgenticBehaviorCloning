"""Checkpoint provider registry injected into base.sim.checkpoint.composer.SceneCheckpoints by compile_scene; the provider choice and order
live in world.physics.core.registry."""


def _robot_assets():
    from ars.world.robots.library import asset_identity
    return asset_identity


class CheckpointProviders:
    @staticmethod
    def providers_for(execution, *, solver_only=False):
        from ars.world.physics.core.registry import providers_for
        return providers_for(execution, solver_only=solver_only)

    @staticmethod
    def asset_identity(execution):
        return _robot_assets().identity(execution)

    @staticmethod
    def portable_config(config):
        return _robot_assets().portable_config(config)

    @staticmethod
    def portable_assets(assets):
        return _robot_assets().portable_assets(assets)

    @staticmethod
    def read_start(reference):
        from ars.base.records.checkpoint.store import read_scene_checkpoint
        return read_scene_checkpoint(reference)[0]

    @staticmethod
    def tcp_descriptors(execution):
        from ars.world.robots.tcp import descriptors
        return descriptors(execution)
