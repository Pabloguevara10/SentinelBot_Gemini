# =============================================================================
# NOMBRE: config_splits.py
# UBICACION: /ia_local/
# OBJETIVO: Definicion de los rangos temporales Train / Validation / Test.
#
# METODOLOGIA  60 / 20 / 20  (split temporal estricto — nunca aleatorio)
# ─────────────────────────────────────────────────────────────────────────
# Historico disponible: Ene 2024 → presente (~27 meses, corte Abr 2026)
#
#  T1 — Entrenamiento : 2024-01-01 → 2025-05-31  (~17 meses, 60%)
#  T2 — Validacion    : 2025-06-01 → 2025-10-31  (~ 5 meses, 18%)
#  T3 — Certificacion : 2025-11-01 → hoy          (~ 5.5 m,  20%)
#
# REGLA CRITICA: el agente NUNCA ve datos de T2/T3 durante el entrenamiento.
# T3 es de solo lectura — ningun reentrenamiento se hace con esos datos.
#
# USO RAPIDO:
#   from ia_local.config_splits import get_rango, describir_splits
#   inicio, fin = get_rango("T1")   # -> ("2024-01-01", "2025-05-31")
#
# DESDE CLI (cualquier entrenador):
#   python offline_trainer.py --tercio T1 --pasos 200000   # entrena
#   python offline_trainer.py --tercio T2                  # valida sin entrenar
#   python offline_trainer.py --tercio T3                  # certifica sin entrenar
# =============================================================================

from __future__ import annotations
from typing import Optional, Tuple

# ---------------------------------------------------------------------------
# Definicion de splits
# ---------------------------------------------------------------------------
SPLITS: dict[str, dict] = {
    "T1": {
        "inicio":      "2024-01-01",
        "fin":         "2025-05-31",
        "descripcion": "Entrenamiento  (60%  ~ 17 meses)",
        "modo_default": "entrenar",
    },
    "T2": {
        "inicio":      "2025-06-01",
        "fin":         "2025-10-31",
        "descripcion": "Validacion     (18%  ~  5 meses)",
        "modo_default": "validar",
    },
    "T3": {
        "inicio":      "2025-11-01",
        "fin":         None,           # abierto: crece con el tiempo
        "descripcion": "Certificacion  (20%  ~  5.5 meses, hasta hoy)",
        "modo_default": "certificar",
    },
}


def get_rango(tercio: str) -> Tuple[str, Optional[str]]:
    """
    Devuelve (fecha_inicio, fecha_fin) para el tercio indicado.

    Args:
        tercio: "T1", "T2" o "T3"

    Returns:
        Tupla (fecha_inicio: str, fecha_fin: str | None)
        fecha_fin=None significa "hasta hoy".

    Raises:
        ValueError si el tercio no es valido.
    """
    if tercio not in SPLITS:
        raise ValueError(
            f"Tercio invalido: {tercio!r}. Usa 'T1', 'T2' o 'T3'."
        )
    s = SPLITS[tercio]
    return s["inicio"], s["fin"]


def get_modo(tercio: str) -> str:
    """Devuelve el modo de operacion asociado al tercio ('entrenar'/'validar'/'certificar')."""
    if tercio not in SPLITS:
        raise ValueError(f"Tercio invalido: {tercio!r}.")
    return SPLITS[tercio]["modo_default"]


def describir_splits() -> None:
    """Imprime un resumen de los splits en consola."""
    sep = "=" * 62
    print(f"\n{sep}")
    print("  SPLIT TEMPORAL  60 / 20 / 20")
    print(f"  Historico: 2024-01-01 → hoy  (~27 meses)")
    print(sep)
    for key, info in SPLITS.items():
        fin_str = info["fin"] or "hoy (abierto)"
        modo    = info["modo_default"].upper()
        print(f"  {key}  [{info['inicio']} → {fin_str}]  {info['descripcion']}  [{modo}]")
    print(sep)
    print("  Uso: python <entrenador>.py --tercio T1|T2|T3")
    print(sep + "\n")
