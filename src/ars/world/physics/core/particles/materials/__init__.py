"""Particle materials, one module each; particles.registry indexes KINDS by name."""
from .beanbag import BEANBAG
from .dough import DOUGH
from .granular import CEREAL_REPOSE, RICE_REPOSE, SAND_REPOSE, SUGAR_REPOSE
from .granular import BEANS, CEREAL, RICE, SAND, SUGAR
from .milk import MILK
from .viscous import HONEY, SHAMPOO
from .thermal import BUTTER, CHOCOLATE
from .water import WATER

KINDS = (WATER, MILK, DOUGH, SAND, RICE, BEANS, SUGAR, CEREAL, SHAMPOO, HONEY, BEANBAG, BUTTER, CHOCOLATE,
         CEREAL_REPOSE, RICE_REPOSE, SAND_REPOSE, SUGAR_REPOSE)
