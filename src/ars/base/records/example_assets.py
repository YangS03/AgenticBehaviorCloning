"""Versioned built-in scene assets, committed under content/examples/<scene> (SHA256SUMS pins each file)."""
from ars.base.records.artifacts import CHECKOUT


def example_assets(scene):
    directory = CHECKOUT / 'content' / 'examples' / scene
    if not (directory / 'SHA256SUMS').is_file():
        raise FileNotFoundError(f'{directory}: no built-in assets for example scene {scene!r}')
    return directory
