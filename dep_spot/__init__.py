# =============================================================================
# dep_spot — Departamento de Trading SPOT
# =============================================================================
# Exporta las clases principales del departamento spot para que el orquestador
# central pueda importarlas con: from dep_spot import CoordinadorSpot
# =============================================================================

from dep_spot.coordinador_spot import CoordinadorSpot
from dep_spot.cazador_caidas   import CazadorCaidas
from dep_spot.gestor_cartera_spot import GestorCarteraSpot
from dep_spot.ejecutor_spot    import EjecutorSpot

__all__ = [
    "CoordinadorSpot",
    "CazadorCaidas",
    "GestorCarteraSpot",
    "EjecutorSpot",
]
