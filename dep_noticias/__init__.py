# =============================================================================
# dep_noticias — Módulo de análisis de riesgo por noticias
# =============================================================================

from dep_noticias.monitor_noticias    import MonitorNoticias
from dep_noticias.clasificador_riesgo import ClasificadorRiesgo
from dep_noticias.fuente_noticias     import FuenteNoticias

__all__ = ["MonitorNoticias", "ClasificadorRiesgo", "FuenteNoticias"]
