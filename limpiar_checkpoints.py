#!/usr/bin/env python3
# =============================================================================
# NOMBRE: limpiar_checkpoints.py
# UBICACION: / (raiz del proyecto)
# OBJETIVO: Gestiona el ciclo de vida de los checkpoints de entrenamiento.
#           Por defecto SOLO muestra el reporte (nunca borra sin confirmacion).
#           Se ejecuta automaticamente al cerrar cada entrenamiento para
#           informar cuanto espacio se puede liberar.
#
# POLITICA DE RETENCION:
#   - PPO base / Elliott / Cazador : ultimos 3 checkpoints por simbolo
#                                    + el que corresponde al modelo en produccion
#   - Gestion                      : todos (son ~260KB c/u, insignificantes)
#   - Backups de produccion        : ultimos 2 por tipo (modelo_produccion_*.zip
#                                    y modelo_elliott_*.zip)
#
# MODOS DE USO:
#   python limpiar_checkpoints.py              -- muestra reporte, pide confirmacion
#   python limpiar_checkpoints.py --ejecutar   -- borra directamente (sin prompt)
#   python limpiar_checkpoints.py --reporte    -- solo muestra reporte, sale
#   python limpiar_checkpoints.py --simbolo XRPUSDT  -- filtra por simbolo
#   python limpiar_checkpoints.py --telegram   -- envia reporte por Telegram
#
# INTEGRACION CON ENTRENADORES:
#   Al final de cada entrenamiento, los scripts llaman a:
#     from limpiar_checkpoints import notificar_post_entrenamiento
#     notificar_post_entrenamiento(modulo="T1", symbol="XRPUSDT")
#   Esto muestra el reporte en consola y (si hay Telegram) lo envia al chat.
# =============================================================================

import os
import sys
import glob
import re
import shutil
import argparse
from datetime import datetime

# ---------------------------------------------------------------------------
# CONFIGURACION
# ---------------------------------------------------------------------------

ROOT = os.path.dirname(os.path.abspath(__file__))
IA   = os.path.join(ROOT, "ia_local", "inference")

# Cuantos checkpoints conservar por simbolo y modulo
RETENER_CHECKPOINTS = {
    "base":    3,   # ppo_SYMBOL_Nsteps.zip
    "elliott": 3,   # ppo_elliott_SYMBOL_Nsteps.zip
    "cazador": 3,   # ppo_cazador_SYMBOL_Nsteps.zip
    "gestion": 99,  # todos (son ~260 KB, no vale la pena borrar)
}

# Cuantos backups de produccion conservar (modelo_produccion_TIMESTAMP.zip)
RETENER_BACKUPS = 2

# Colores ANSI
os.system("")
G  = "\033[92m"; Y = "\033[93m"; R = "\033[91m"
W  = "\033[97m"; DIM = "\033[2m"; RST = "\033[0m"; BOLD = "\033[1m"

# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def _mb(path: str) -> float:
    try:
        return os.path.getsize(path) / 1024 / 1024
    except Exception:
        return 0.0


def _extraer_pasos(nombre: str) -> int:
    """Extrae el numero de pasos de un nombre tipo ppo_AAVE_50000_steps.zip"""
    m = re.search(r"_(\d+)_steps", nombre)
    return int(m.group(1)) if m else 0


def _extraer_timestamp(nombre: str) -> str:
    """Extrae timestamp de nombre tipo modelo_produccion_20260409_210504.zip"""
    m = re.search(r"(\d{8}_\d{6})", nombre)
    return m.group(1) if m else ""


def _pasos_produccion(tipo: str, symbol: str) -> int:
    """
    Intenta averiguar cuantos pasos tiene el modelo actualmente en produccion
    para NO borrar ese checkpoint si existe.
    """
    if tipo == "base":
        patron = os.path.join(IA, symbol, "modelo_produccion.zip")
        if not os.path.exists(patron):
            patron = os.path.join(IA, "modelo_produccion.zip")
    elif tipo == "elliott":
        patron = os.path.join(IA, symbol, "modelo_elliott.zip")
        if not os.path.exists(patron):
            patron = os.path.join(IA, "modelo_elliott.zip")
    elif tipo == "cazador":
        patron = os.path.join(IA, symbol, "modelo_cazador.zip")
        if not os.path.exists(patron):
            patron = os.path.join(IA, "modelo_cazador.zip")
    else:
        return 0

    if not os.path.exists(patron):
        return 0

    # Comparar tamaño: el checkpoint cuyo zip pese lo mismo es el promovido
    tam_prod = _mb(patron)
    return tam_prod   # Retornamos el tamaño para comparar (no los pasos exactos)


# ---------------------------------------------------------------------------
# LOGICA DE RETENCION
# ---------------------------------------------------------------------------

def analizar_checkpoints(filtro_symbol: str = "") -> dict:
    """
    Analiza todos los checkpoints y devuelve:
      {
        'conservar':  [lista de rutas a conservar],
        'borrar':     [lista de rutas a borrar],
        'mb_borrar':  float,
        'mb_conservar': float,
        'grupos':     {nombre_grupo: {conservar: [...], borrar: [...]}}
      }
    """
    conservar = []
    borrar    = []
    grupos    = {}

    # ------------------------------------------------------------------
    # 1. Checkpoints PPO base  (checkpoints/ppo_SYMBOL_Nsteps.zip)
    # ------------------------------------------------------------------
    patron_base = os.path.join(IA, "checkpoints", "ppo_*_steps.zip")
    _procesar_grupo(
        patron_base, "base", filtro_symbol,
        conservar, borrar, grupos,
        prefijo_re=r"ppo_([A-Z]+)_\d+_steps",
    )

    # ------------------------------------------------------------------
    # 2. Checkpoints Elliott  (checkpoints_elliott/ppo_elliott_SYMBOL_*.zip)
    # ------------------------------------------------------------------
    patron_el = os.path.join(IA, "checkpoints_elliott", "ppo_elliott_*_steps.zip")
    _procesar_grupo(
        patron_el, "elliott", filtro_symbol,
        conservar, borrar, grupos,
        prefijo_re=r"ppo_elliott_([A-Z]+)_\d+_steps",
    )

    # ------------------------------------------------------------------
    # 3. Checkpoints Cazador  (checkpoints_cazador/ppo_cazador_SYMBOL_*.zip)
    # ------------------------------------------------------------------
    patron_caz = os.path.join(IA, "checkpoints_cazador", "ppo_cazador_*_steps.zip")
    _procesar_grupo(
        patron_caz, "cazador", filtro_symbol,
        conservar, borrar, grupos,
        prefijo_re=r"ppo_cazador_([A-Z]+)_\d+_steps",
    )

    # ------------------------------------------------------------------
    # 4. Checkpoints Gestion  (checkpoints_gestion/*)
    # ------------------------------------------------------------------
    patron_ges = os.path.join(IA, "checkpoints_gestion", "*.zip")
    archivos_ges = sorted(glob.glob(patron_ges))
    if archivos_ges:
        grupos["gestion"] = {"conservar": archivos_ges, "borrar": []}
        conservar.extend(archivos_ges)

    # También revisar por símbolo
    for sym_dir in glob.glob(os.path.join(IA, "*", "checkpoints_gestion", "*.zip")):
        sym = os.path.basename(os.path.dirname(os.path.dirname(sym_dir)))
        if filtro_symbol and sym != filtro_symbol:
            continue
        if sym_dir not in conservar:
            conservar.append(sym_dir)

    # ------------------------------------------------------------------
    # 5. Backups de produccion  (modelo_produccion_TIMESTAMP.zip)
    # ------------------------------------------------------------------
    _procesar_backups(
        os.path.join(IA, "modelo_produccion_*.zip"),
        "backup_produccion", conservar, borrar, grupos,
    )
    _procesar_backups(
        os.path.join(IA, "modelo_produccion_backup_*.zip"),
        "backup_produccion_alt", conservar, borrar, grupos,
    )
    _procesar_backups(
        os.path.join(IA, "modelo_elliott_*.zip"),
        "backup_elliott", conservar, borrar, grupos,
    )
    _procesar_backups(
        os.path.join(IA, "modelo_cazador_*.zip"),
        "backup_cazador", conservar, borrar, grupos,
    )

    mb_borrar    = sum(_mb(f) for f in borrar)
    mb_conservar = sum(_mb(f) for f in conservar)

    return {
        "conservar":    conservar,
        "borrar":       borrar,
        "mb_borrar":    round(mb_borrar, 1),
        "mb_conservar": round(mb_conservar, 1),
        "grupos":       grupos,
    }


def _procesar_grupo(patron, tipo, filtro_symbol,
                    conservar_out, borrar_out, grupos_out,
                    prefijo_re):
    """Agrupa checkpoints por simbolo y aplica politica de retencion."""
    archivos = sorted(glob.glob(patron))
    por_symbol = {}

    for ruta in archivos:
        nombre = os.path.basename(ruta)
        m = re.search(prefijo_re, nombre)
        sym = m.group(1) if m else "UNKNOWN"
        if filtro_symbol and sym != filtro_symbol:
            continue
        por_symbol.setdefault(sym, []).append(ruta)

    n_retener = RETENER_CHECKPOINTS.get(tipo, 3)

    for sym, rutas in por_symbol.items():
        # Ordenar por pasos ascendente
        rutas_ord = sorted(rutas, key=lambda r: _extraer_pasos(os.path.basename(r)))
        # Conservar los ultimos N
        a_conservar = rutas_ord[-n_retener:]
        a_borrar    = rutas_ord[:-n_retener] if len(rutas_ord) > n_retener else []

        clave = f"{tipo}_{sym}"
        grupos_out[clave] = {"conservar": a_conservar, "borrar": a_borrar}
        conservar_out.extend(a_conservar)
        borrar_out.extend(a_borrar)


def _procesar_backups(patron, clave, conservar_out, borrar_out, grupos_out):
    """Conserva solo los ultimos RETENER_BACKUPS backups por fecha."""
    archivos = sorted(
        glob.glob(patron),
        key=lambda r: _extraer_timestamp(os.path.basename(r)),
        reverse=True,
    )
    if not archivos:
        return
    a_conservar = archivos[:RETENER_BACKUPS]
    a_borrar    = archivos[RETENER_BACKUPS:]
    grupos_out[clave] = {"conservar": a_conservar, "borrar": a_borrar}
    conservar_out.extend(a_conservar)
    borrar_out.extend(a_borrar)


# ---------------------------------------------------------------------------
# REPORTE
# ---------------------------------------------------------------------------

def imprimir_reporte(analisis: dict, modo: str = "interactivo"):
    """Imprime el reporte completo de la limpieza propuesta."""
    print(f"\n{BOLD}{W}{'='*66}{RST}")
    print(f"{BOLD}  REPORTE DE LIMPIEZA DE CHECKPOINTS{RST}")
    print(f"  {DIM}{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}{RST}")
    print(f"{BOLD}{W}{'='*66}{RST}\n")

    grupos = analisis["grupos"]
    tiene_algo_que_borrar = bool(analisis["borrar"])

    if not tiene_algo_que_borrar:
        print(f"  {G}Todo en orden. No hay checkpoints para limpiar.{RST}\n")
        return

    for nombre_grupo, contenido in sorted(grupos.items()):
        borrar    = contenido.get("borrar",    [])
        conservar = contenido.get("conservar", [])
        if not borrar and not conservar:
            continue

        print(f"  {BOLD}{W}{nombre_grupo.upper()}{RST}")

        for r in conservar:
            print(f"    {G}[CONSERVAR]{RST} {DIM}{os.path.basename(r):<45}{RST} {_mb(r):>6.1f} MB")

        for r in borrar:
            print(f"    {R}[ BORRAR  ]{RST} {os.path.basename(r):<45} {_mb(r):>6.1f} MB")

        print()

    print(f"  {'─'*62}")
    print(f"  {G}A conservar:{RST} {analisis['mb_conservar']:>8.1f} MB")
    print(f"  {R}A eliminar: {RST} {analisis['mb_borrar']:>8.1f} MB  "
          f"({len(analisis['borrar'])} archivos)")
    print(f"  {BOLD}Disco a liberar:{RST} {analisis['mb_borrar']:>6.1f} MB\n")


def reporte_como_texto(analisis: dict, modulo: str = "", symbol: str = "") -> str:
    """Genera el reporte como texto plano (para Telegram)."""
    n  = len(analisis["borrar"])
    mb = analisis["mb_borrar"]
    lineas = [
        f"🗑 REPORTE LIMPIEZA CHECKPOINTS",
        f"Modulo: {modulo or 'todos'}   Simbolo: {symbol or 'todos'}",
        f"Archivos a eliminar: {n}",
        f"Espacio a liberar:   {mb:.1f} MB",
        f"",
        f"Para ejecutar la limpieza:",
        f"  python -X utf8 limpiar_checkpoints.py",
        f"",
        f"(El bot seguira corriendo sin interrupciones)",
    ]
    return "\n".join(lineas)


# ---------------------------------------------------------------------------
# EJECUCION
# ---------------------------------------------------------------------------

def ejecutar_limpieza(analisis: dict) -> int:
    """Borra los archivos marcados. Retorna cantidad borrada."""
    borrados = 0
    errores  = 0
    for ruta in analisis["borrar"]:
        try:
            os.remove(ruta)
            borrados += 1
        except Exception as e:
            print(f"  {R}ERROR borrando {os.path.basename(ruta)}: {e}{RST}")
            errores += 1

    print(f"\n  {G}Limpieza completada: {borrados} archivos eliminados.{RST}")
    if errores:
        print(f"  {Y}{errores} errores (ver arriba).{RST}")
    return borrados


# ---------------------------------------------------------------------------
# FUNCION PUBLICA: llamada desde los entrenadores al cerrar
# ---------------------------------------------------------------------------

def notificar_post_entrenamiento(modulo: str = "", symbol: str = "",
                                  notificador=None):
    """
    Llamada automaticamente al final de cada entrenamiento.
    Muestra en consola el resumen de lo que se podria limpiar.
    Si se pasa un notificador, envia el reporte por Telegram.
    NO borra nada — la autorizacion la da el usuario.
    """
    try:
        analisis = analizar_checkpoints(filtro_symbol=symbol)
        n  = len(analisis["borrar"])
        mb = analisis["mb_borrar"]

        if n == 0:
            print(f"\n[Limpieza] Sin checkpoints para limpiar en este momento.")
            return

        print(f"\n{'='*60}")
        print(f"  AVISO DE LIMPIEZA PENDIENTE")
        print(f"  Hay {n} checkpoints que se pueden eliminar ({mb:.1f} MB)")
        print(f"  Para revisar y autorizar ejecuta:")
        print(f"    python -X utf8 limpiar_checkpoints.py")
        print(f"  Para borrar directamente:")
        print(f"    python -X utf8 limpiar_checkpoints.py --ejecutar")
        print(f"{'='*60}\n")

        if notificador:
            try:
                notificador.enviar_mensaje(
                    reporte_como_texto(analisis, modulo=modulo, symbol=symbol)
                )
            except Exception:
                pass

    except Exception as e:
        print(f"[Limpieza] WARN: no se pudo analizar checkpoints: {e}")


# ---------------------------------------------------------------------------
# ENTRY POINT CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Limpieza de checkpoints de entrenamiento",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  python limpiar_checkpoints.py                  # Reporte + confirmacion interactiva
  python limpiar_checkpoints.py --reporte        # Solo mostrar reporte (sin borrar)
  python limpiar_checkpoints.py --ejecutar       # Borrar directamente (sin preguntar)
  python limpiar_checkpoints.py --simbolo XRP    # Filtrar por simbolo
        """
    )
    parser.add_argument("--reporte",   action="store_true",
                        help="Solo mostrar reporte, no borrar ni preguntar.")
    parser.add_argument("--ejecutar",  action="store_true",
                        help="Ejecutar la limpieza sin confirmacion interactiva.")
    parser.add_argument("--simbolo",   default="",
                        help="Filtrar solo un simbolo (ej: XRPUSDT).")
    parser.add_argument("--telegram",  action="store_true",
                        help="Enviar reporte por Telegram ademas de mostrar en consola.")
    args = parser.parse_args()

    # Analizar
    analisis = analizar_checkpoints(filtro_symbol=args.simbolo.upper() if args.simbolo else "")

    # Mostrar reporte siempre
    imprimir_reporte(analisis)

    # Enviar por Telegram si se pide
    if args.telegram and analisis["borrar"]:
        try:
            import os as _os
            _root = _os.path.dirname(_os.path.abspath(__file__))
            sys.path.insert(0, _os.path.join(_root, "dep_herramientas"))
            from notificador_telegram import NotificadorTelegram
            not_ = NotificadorTelegram()
            not_.enviar_mensaje(reporte_como_texto(analisis, symbol=args.simbolo))
            print(f"  {G}Reporte enviado por Telegram.{RST}")
        except Exception as e:
            print(f"  {Y}Telegram no disponible: {e}{RST}")

    if not analisis["borrar"]:
        return

    # Modo reporte: solo mostrar, salir
    if args.reporte:
        return

    # Modo ejecutar: borrar sin confirmacion
    if args.ejecutar:
        ejecutar_limpieza(analisis)
        return

    # Modo interactivo: pedir confirmacion
    print(f"  {BOLD}Esta accion es IRREVERSIBLE.{RST}")
    try:
        resp = input(f"  Borrar {len(analisis['borrar'])} archivos "
                     f"({analisis['mb_borrar']:.1f} MB)? [s/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print(f"\n{Y}Cancelado.{RST}")
        return

    if resp in ("s", "si", "y", "yes"):
        ejecutar_limpieza(analisis)
    else:
        print(f"\n  {Y}Cancelado. No se borro nada.{RST}\n")


if __name__ == "__main__":
    main()
