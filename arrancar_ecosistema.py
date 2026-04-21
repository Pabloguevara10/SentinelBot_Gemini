# =============================================================================
# NOMBRE: arrancar_ecosistema.py
# UBICACION: / (raiz del proyecto)
# OBJETIVO: Script de despliegue completo del Ecosistema Evolutivo Bot.
#           Abre cada terminal en la secuencia correcta con los tiempos de
#           espera necesarios para que los modulos dependientes arranquen
#           antes que sus clientes.
#
# SECUENCIA DE ARRANQUE:
#   T2 (Servidor IA)      — arranca primero; el bot depende de el
#   T3 (Bot Principal)    — arranca 8s despues de T2 para darle tiempo
#   T7 (Monitor Pasivo)   — arranca 5s despues de T3
#   T4 (Diagnostico)      — arranca al final; monitorea todo lo anterior
#
#   ENTRENAMIENTO (solo fin de semana, Saturday/Sunday):
#   T1 (Offline Trainer)  — bloqueado en dias de semana
#   T5 (Elliott Trainer)  — bloqueado en dias de semana
#   T6 (Cazador + Gestion)— bloqueado en dias de semana
#
# USO:
#   python -X utf8 arrancar_ecosistema.py             # arranque completo
#   python -X utf8 arrancar_ecosistema.py --solo-bot  # solo T2 + T3 + T7
#   python -X utf8 arrancar_ecosistema.py --forzar-entrenamiento  # ignorar dia semana
#   python -X utf8 arrancar_ecosistema.py --dry-run   # mostrar plan sin ejecutar
#
# PLATAFORMA: Windows 10/11 (usa cmd.exe + start para abrir terminales)
# =============================================================================

import os
import sys
import time
import argparse
import subprocess
from datetime import datetime, timedelta

# ---------------------------------------------------------------------------
# Colores ANSI (funcionan en Windows 10+ con modo consola virtual)
# ---------------------------------------------------------------------------
os.system("")   # Activa ANSI en Windows 10+
G    = "\033[92m"; Y  = "\033[93m"; C  = "\033[96m"
R    = "\033[91m"; W  = "\033[97m"; DIM = "\033[2m"
RST  = "\033[0m"; BOLD = "\033[1m"


# =============================================================================
# CONFIGURACION
# =============================================================================

# Ruta raiz del proyecto (donde vive este script)
ROOT = os.path.dirname(os.path.abspath(__file__))

# Python a usar (el mismo que corre este script)
PYTHON = sys.executable

# Colores de las ventanas CMD (codigo de color de fondo Windows)
# Format: "0A" = fondo negro + texto verde, "1E" = fondo azul + texto amarillo, etc.
COLOR_T1 = "1E"   # T1 Entrenador Offline:  fondo azul, texto amarillo
COLOR_T2 = "5F"   # T2 Servidor IA:         fondo magenta, texto blanco
COLOR_T3 = "0A"   # T3 Bot Principal:        fondo negro, texto verde (produccion)
COLOR_T4 = "09"   # T4 Diagnostico:          fondo negro, texto cyan
COLOR_T5 = "1B"   # T5 Entrenador Elliott:   fondo azul, texto cyan
COLOR_T6 = "13"   # T6 Entrenador Cazador:   fondo azul oscuro, texto magenta
COLOR_T7 = "08"   # T7 Monitor Pasivo:       fondo negro, texto gris
COLOR_T8 = "02"   # T8 Monitor Spot:         fondo negro, texto verde oscuro

# Esperas entre terminales (segundos)
ESPERA_T2_ARRANQUE    = 8    # Dar a T2 tiempo de cargar el modelo antes de T3
ESPERA_T3_ARRANQUE    = 5    # Dar a T3 tiempo de conectar antes de T7
ESPERA_T7_ARRANQUE    = 3    # T4 espera a T7 para tener todo en pantalla
ESPERA_DIAGNOSTICO    = 4    # T4 espera adicional antes de arrancar

# Siguiente fin de semana (para mostrar cuando va a correr el entrenamiento)
def _proximo_finde():
    hoy = datetime.now()
    dias_hasta_sabado = (5 - hoy.weekday()) % 7
    if dias_hasta_sabado == 0 and hoy.hour < 2:  # Sabado antes de las 2am
        dias_hasta_sabado = 0
    elif dias_hasta_sabado == 0:
        dias_hasta_sabado = 7
    return hoy + timedelta(days=dias_hasta_sabado)


# =============================================================================
# DEFINICION DE TERMINALES
# =============================================================================

def _definir_terminales(symbol: str = "AAVEUSDT",
                        pasos_entrenamiento: int = 200_000,
                        forzar_entrenamiento: bool = False) -> list:
    """
    Retorna la lista ordenada de terminales a abrir.
    Cada entrada es un dict con:
      - id:       Identificador (T1..T7)
      - titulo:   Titulo de la ventana CMD
      - cmd:      Comando a ejecutar dentro de la terminal
      - espera:   Segundos a esperar ANTES de abrir la siguiente terminal
      - color:    Codigo de color CMD (fondo+texto)
      - finde:    True si solo se abre en fin de semana
      - descripcion: Para el log de arranque
    """
    es_finde = datetime.now().weekday() >= 5  # Saturday=5, Sunday=6

    terminales = [
        # -----------------------------------------------------------------
        # T2 — Servidor IA (FastAPI + modelo PPO)
        # Debe arrancar ANTES que el bot para que la IA este disponible.
        # -----------------------------------------------------------------
        {
            "id":          "T2",
            "titulo":      f"T2 | Servidor IA | {symbol} | 127.0.0.1:8080",
            "cmd":         f'{PYTHON} -X utf8 -m ia_local.inference.model_server --symbol {symbol}',
            "espera":      ESPERA_T2_ARRANQUE,
            "color":       COLOR_T2,
            "finde":       False,
            "descripcion": f"Servidor IA (FastAPI + modelo PPO) en :8080 [{symbol}]",
        },

        # -----------------------------------------------------------------
        # T3 — Bot Principal (Orquestador Central)
        # Nucleo del sistema. Depende de T2 para inferencia IA.
        # -----------------------------------------------------------------
        {
            "id":          "T3",
            "titulo":      f"T3 | BOT PRINCIPAL | {symbol}",
            "cmd":         f'{PYTHON} -X utf8 main_orquestador.py --symbol {symbol}',
            "espera":      ESPERA_T3_ARRANQUE,
            "color":       COLOR_T3,
            "finde":       False,
            "descripcion": f"Orquestador Central — {symbol} (PRODUCCION)",
        },

        # -----------------------------------------------------------------
        # T7 — Monitor Pasivo de Gestion
        # Observa posiciones abiertas. Alimenta la DB de aprendizaje.
        # -----------------------------------------------------------------
        {
            "id":          "T7",
            "titulo":      f"T7 | Monitor Pasivo | {symbol}",
            "cmd":         f'{PYTHON} -X utf8 monitor_gestion_standalone.py --symbol {symbol} --intervalo 15',
            "espera":      ESPERA_T7_ARRANQUE,
            "color":       COLOR_T7,
            "finde":       False,
            "descripcion": "Monitor Pasivo de Gestion (observador, sin ordenes)",
        },

        # -----------------------------------------------------------------
        # T4 — Diagnostico del Sistema
        # Panel de salud en tiempo real. Ultimo en abrirse para ver todo.
        # -----------------------------------------------------------------
        {
            "id":          "T4",
            "titulo":      "T4 | Diagnostico del Sistema",
            "cmd":         f'{PYTHON} -X utf8 diagnostico_sistema.py --watch',
            "espera":      ESPERA_DIAGNOSTICO,
            "color":       COLOR_T4,
            "finde":       False,
            "descripcion": "Panel de salud (logs, servidor IA, checkpoints)",
        },

        # -----------------------------------------------------------------
        # T1 — Entrenador Offline (Modelo Base) — SOLO FIN DE SEMANA
        # Entrena el modelo PPO principal desde cero con datos historicos.
        # -----------------------------------------------------------------
        {
            "id":          "T1",
            "titulo":      "T1 | Entrenador Offline | modelo_produccion",
            "cmd":         (
                f'{PYTHON} -X utf8 -m ia_local.training.offline_trainer '
                f'--symbol {symbol} --pasos {pasos_entrenamiento}'
            ),
            "espera":      2,
            "color":       COLOR_T1,
            "finde":       True,
            "descripcion": f"Entrenador Base PPO ({pasos_entrenamiento:,} pasos) — genera modelo_produccion.zip",
        },

        # -----------------------------------------------------------------
        # T5 — Entrenador Elliott — SOLO FIN DE SEMANA
        # Entrena agente especializado en entradas Elliott.
        # -----------------------------------------------------------------
        {
            "id":          "T5",
            "titulo":      "T5 | Entrenador Elliott | modelo_elliott",
            "cmd":         (
                f'{PYTHON} -X utf8 -m ia_local.training.entrenador_elliott '
                f'--symbol {symbol} --pasos {pasos_entrenamiento}'
            ),
            "espera":      2,
            "color":       COLOR_T5,
            "finde":       True,
            "descripcion": f"Entrenador Elliott PPO ({pasos_entrenamiento:,} pasos) — genera modelo_elliott.zip",
        },

        # -----------------------------------------------------------------
        # T6A — Entrenador Cazador — SOLO FIN DE SEMANA
        # Entrena agente especializado en entradas Bollinger Band.
        # -----------------------------------------------------------------
        {
            "id":          "T6A",
            "titulo":      "T6A | Entrenador Cazador | modelo_cazador",
            "cmd":         (
                f'{PYTHON} -X utf8 -m ia_local.training.entrenador_cazador '
                f'--symbol {symbol} --pasos {pasos_entrenamiento}'
            ),
            "espera":      2,
            "color":       COLOR_T6,
            "finde":       True,
            "descripcion": f"Entrenador Cazador PPO ({pasos_entrenamiento:,} pasos) — genera modelo_cazador.zip",
        },

        # -----------------------------------------------------------------
        # T6B — Entrenador Gestion (Fase 3) — SOLO FIN DE SEMANA
        # Entrena el agente de gestion de posiciones con snapshots etiquetados.
        # -----------------------------------------------------------------
        {
            "id":          "T6B",
            "titulo":      f"T6B | Entrenador Gestion | modelo_gestion | {symbol}",
            "cmd":         (
                f'{PYTHON} -X utf8 dep_gestion_posicion/entrenador_gestion.py '
                f'--pasos 50000 --symbol {symbol}'
            ),
            "espera":      0,
            "color":       COLOR_T6,
            "finde":       True,
            "descripcion": f"Entrenador Gestion PPO (50k pasos) — modelo_gestion [{symbol}]",
        },

        # -----------------------------------------------------------------
        # T8 — Monitor Spot (solo-lectura, lee SQLite)
        # Muestra posiciones spot, P&L y eventos recientes.
        # El coordinador spot ya corre dentro de T3 (hilo daemon).
        # Este terminal es puramente informativo — sin ordenes.
        # -----------------------------------------------------------------
        {
            "id":          "T8",
            "titulo":      f"T8 | Monitor SPOT | {symbol}",
            "cmd":         f'{PYTHON} -X utf8 reporte_spot_standalone.py --symbol {symbol} --intervalo 10',
            "espera":      0,
            "color":       COLOR_T8,
            "finde":       False,
            "descripcion": f"Monitor SPOT (solo-lectura, SQLite) [{symbol}]",
        },
    ]

    # Si forzamos entrenamiento, quitar flag finde de los entrenadores
    if forzar_entrenamiento:
        for t in terminales:
            t["finde"] = False

    return terminales


# =============================================================================
# FUNCIONES DE APERTURA DE TERMINAL
# =============================================================================

def _abrir_terminal_windows(titulo: str, cmd: str, color: str):
    """
    Abre una ventana cmd.exe nueva con el titulo y color indicados.
    El proceso hijo vive de forma independiente (no bloquea este script).

    REGLAS DE CONSTRUCCION DEL COMANDO:
      - start "{titulo}"  establece el titulo de la ventana (acepta | en el titulo
                          porque esta dentro de comillas del start externo).
      - /D "{ROOT}"       fija el directorio de trabajo — equivale a cd /d.
                          Por eso los cmds NO incluyen "cd /d ..." (evita el
                          problema de comillas anidadas dentro de cmd /k "...").
      - cmd /k "..."      el contenido NO debe tener comillas dobles internas;
                          los cmds se definen sin cd ni paths entre comillas.

    PROBLEMAS EVITADOS:
      - "title T3 | BOT..." dentro de cmd /k → | interpretado como pipe.
      - cd /d "ruta" dentro de cmd /k → las \" anidadas rompen el parsing de CMD.
    """
    # Los cmds vienen sin comillas dobles (sin cd /d "..."),
    # por lo tanto no necesitan escaping. Se usan directamente.
    arranque = (
        f'start "{titulo}" '
        f'/D "{ROOT}" '
        f'cmd /k "color {color} && {cmd}"'
    )
    subprocess.Popen(arranque, shell=True, cwd=ROOT)


def _abrir_terminal(titulo: str, cmd: str, color: str):
    """
    Wrapper multiplataforma. En Windows usa cmd.exe.
    En Linux/Mac usa gnome-terminal/osascript como fallback.
    """
    plataforma = sys.platform
    if plataforma == "win32":
        _abrir_terminal_windows(titulo, cmd, color)
    elif plataforma == "darwin":
        # macOS: osascript para abrir Terminal.app
        script = f'tell application "Terminal" to do script "cd {ROOT!r} && {cmd}"'
        subprocess.Popen(["osascript", "-e", script])
    else:
        # Linux: probar gnome-terminal, luego xterm
        for emulator in [["gnome-terminal", "--", "bash", "-c"],
                          ["xterm", "-e"],
                          ["konsole", "-e", "bash", "-c"]]:
            try:
                subprocess.Popen(emulator + [f"cd {ROOT!r} && {cmd}; exec bash"])
                break
            except FileNotFoundError:
                continue


# =============================================================================
# PLAN DE ARRANQUE (display)
# =============================================================================

def _mostrar_plan(terminales: list, solo_bot: bool, es_finde: bool,
                  forzar: bool):
    """Imprime el plan de arranque antes de ejecutar."""
    hoy = datetime.now()
    dia_nombre = ["Lunes","Martes","Miercoles","Jueves","Viernes","Sabado","Domingo"][hoy.weekday()]

    # Recuperar simbolo del primer terminal T3
    _sym_display = next(
        (t["id"] for t in terminales if t["id"] == "T3"), ""
    )
    _sym_display = next(
        (t["titulo"].split("|")[2].strip() for t in terminales if t["id"] == "T3"),
        "AAVEUSDT"
    )
    print(f"\n{BOLD}{C}{'═'*62}{RST}")
    print(f"{BOLD}  ECOSISTEMA EVOLUTIVO BOT — Plan de Arranque{RST}")
    print(f"{BOLD}{C}{'═'*62}{RST}")
    print(f"  Simbolo: {G}{BOLD}{_sym_display}{RST}")
    print(f"  Fecha:   {W}{hoy.strftime('%Y-%m-%d %H:%M')}{RST}  ({dia_nombre})")
    print(f"  Directorio: {DIM}{ROOT}{RST}")

    if es_finde:
        print(f"  Modo:    {G}FIN DE SEMANA — entrenadores activos{RST}")
    elif forzar:
        print(f"  Modo:    {Y}FORZADO — entrenadores activos (ignorando dia de semana){RST}")
    else:
        proximo = _proximo_finde()
        print(f"  Modo:    {W}DIA DE SEMANA — entrenadores bloqueados{RST}")
        print(f"  Entren.: {DIM}Proxima ejecucion: {proximo.strftime('%A %d/%m')} a las 00:00{RST}")

    print(f"\n  {'ID':<5}  {'Descripcion':<45}  {'Estado'}")
    print(f"  {'─'*62}")
    for t in terminales:
        bloqueado = t["finde"] and not es_finde and not forzar
        if solo_bot and t["id"] in ("T1", "T4", "T5", "T6A", "T6B", "T8"):
            estado = f"{DIM}OMITIDO (--solo-bot){RST}"
        elif bloqueado:
            proximo = _proximo_finde()
            estado  = f"{Y}FIN DE SEMANA ({proximo.strftime('%d/%m')}){RST}"
        else:
            estado  = f"{G}SE ABRIRA{RST}"

        print(f"  {W}{t['id']:<5}{RST}  {DIM}{t['descripcion'][:44]:<44}{RST}  {estado}")

    print(f"{BOLD}{C}{'═'*62}{RST}\n")


# =============================================================================
# LANZADOR PRINCIPAL
# =============================================================================

def arrancar(solo_bot:            bool = False,
             forzar_entrenamiento: bool = False,
             dry_run:             bool = False,
             symbol:              str  = "AAVEUSDT",
             pasos:               int  = 200_000):
    """
    Lanza las terminales del ecosistema en la secuencia correcta.

    Args:
        solo_bot:            Solo abrir T2 + T3 + T7 (sin diagnostico ni entrenadores)
        forzar_entrenamiento: Abrir entrenadores aunque sea dia de semana
        dry_run:             Mostrar plan sin abrir ningun terminal
        symbol:              Par de trading
        pasos:               Pasos de entrenamiento para T1/T5/T6A
    """
    es_finde = datetime.now().weekday() >= 5

    terminales = _definir_terminales(
        symbol               = symbol,
        pasos_entrenamiento  = pasos,
        forzar_entrenamiento = forzar_entrenamiento,
    )

    _mostrar_plan(terminales, solo_bot, es_finde, forzar_entrenamiento)

    if dry_run:
        print(f"{Y}  [DRY-RUN] No se abrio ningun terminal.{RST}\n")
        return

    # Confirmar antes de ejecutar
    try:
        resp = input(f"  {BOLD}¿Continuar con el arranque? [s/N] {RST}").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print(f"\n{Y}Cancelado.{RST}\n")
        return

    if resp not in ("s", "si", "y", "yes"):
        print(f"{Y}Arranque cancelado.{RST}\n")
        return

    print()
    abiertos = 0
    for t in terminales:
        tid   = t["id"]
        finde = t["finde"]
        desc  = t["descripcion"]

        # ---- Omitir segun modo ----
        if solo_bot and tid in ("T1", "T4", "T5", "T6A", "T6B", "T8"):
            print(f"  {DIM}[OMITIDO]  {tid} — {desc}{RST}")
            continue

        if finde and not es_finde and not forzar_entrenamiento:
            proximo = _proximo_finde()
            print(f"  {Y}[BLOQUEADO]{RST} {tid} — {desc}")
            print(f"             {DIM}Programado para {proximo.strftime('%A %d/%m')}{RST}")
            continue

        # ---- Abrir terminal ----
        print(f"  {G}[ABRIENDO]{RST}  {W}{tid}{RST} — {desc}")
        _abrir_terminal(t["titulo"], t["cmd"], t["color"])
        abiertos += 1

        # ---- Esperar antes de la siguiente ----
        if t["espera"] > 0:
            print(f"             {DIM}Esperando {t['espera']}s para el siguiente...{RST}")
            _barra_progreso(t["espera"])

    # ---- Resumen ----
    print(f"\n{BOLD}{C}{'═'*62}{RST}")
    print(f"  {G}Arranque completo: {abiertos} terminales abiertas{RST}")

    if not solo_bot and not (es_finde or forzar_entrenamiento):
        proximo = _proximo_finde()
        sabado  = proximo.strftime("%A %d/%m a las 00:00")
        print(f"\n  {Y}REAPRENDIZAJE:{RST}")
        print(f"  {DIM}Los entrenadores (T1, T5, T6A, T6B) se abriran automaticamente{RST}")
        print(f"  {DIM}el proximo {sabado}.{RST}")
        print(f"  {DIM}Para entrenar ahora: python -X utf8 arrancar_ecosistema.py --forzar-entrenamiento{RST}")

    print(f"\n  {DIM}Usa T4 (Diagnostico) para verificar el estado del sistema.{RST}")
    print(f"  {DIM}Ctrl+C en cada terminal para detener el modulo correspondiente.{RST}")
    print(f"{BOLD}{C}{'═'*62}{RST}\n")


# =============================================================================
# BARRA DE PROGRESO DE ESPERA
# =============================================================================

def _barra_progreso(segundos: int, ancho: int = 30):
    """Muestra una barra de progreso animada durante la espera."""
    for i in range(segundos):
        proporcion = (i + 1) / segundos
        relleno    = int(ancho * proporcion)
        barra      = "█" * relleno + "░" * (ancho - relleno)
        print(f"\r             {DIM}[{barra}] {i+1}/{segundos}s{RST}", end="", flush=True)
        time.sleep(1)
    print()  # Salto de linea al terminar


# =============================================================================
# SCHEDULER DE FIN DE SEMANA (modo daemon)
# =============================================================================

def _programar_entrenamiento_finde(symbol: str, pasos: int):
    """
    Modo daemon: espera hasta el proximo sabado y lanza los entrenadores.
    Corre en primer plano (este terminal se convierte en el scheduler).
    """
    while True:
        ahora   = datetime.now()
        es_finde = ahora.weekday() >= 5

        if es_finde and ahora.hour < 23:
            # Es fin de semana y no es tarde — arrancar entrenamiento
            print(f"\n{G}{BOLD}Es fin de semana ({ahora.strftime('%A')}) — Arrancando entrenadores...{RST}")
            terminales_finde = _definir_terminales(
                symbol              = symbol,
                pasos_entrenamiento = pasos,
                forzar_entrenamiento = True,
            )
            for t in terminales_finde:
                if t["finde"]:
                    print(f"  {G}[ABRIENDO]{RST} {t['id']} — {t['descripcion']}")
                    _abrir_terminal(t["titulo"], t["cmd"], t["color"])
                    if t["espera"] > 0:
                        time.sleep(t["espera"])
            print(f"\n{G}Entrenadores lanzados. Esperando al lunes para volver a bloquear...{RST}")
            # Esperar hasta el lunes
            while datetime.now().weekday() >= 5:
                time.sleep(3600)  # Revisar cada hora
        else:
            # Dia de semana — calcular tiempo hasta el proximo sabado
            proximo = _proximo_finde()
            proximo = proximo.replace(hour=0, minute=5, second=0, microsecond=0)
            segundos_restantes = (proximo - ahora).total_seconds()
            horas   = int(segundos_restantes // 3600)
            minutos = int((segundos_restantes % 3600) // 60)
            print(f"\r  {DIM}Esperando fin de semana... {horas}h {minutos}m restantes  "
                  f"(proximo: {proximo.strftime('%A %d/%m')}){RST}",
                  end="", flush=True)
            # Revisar cada 15 minutos
            time.sleep(min(900, max(1, segundos_restantes - 300)))


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Lanzador del Ecosistema Evolutivo Bot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  python arrancar_ecosistema.py                          # Arranque completo
  python arrancar_ecosistema.py --solo-bot               # Solo T2 + T3 + T7
  python arrancar_ecosistema.py --forzar-entrenamiento   # Con entrenadores aunque sea lunes
  python arrancar_ecosistema.py --dry-run                # Solo mostrar el plan
  python arrancar_ecosistema.py --scheduler              # Modo daemon: espera al sabado
        """
    )
    parser.add_argument("--solo-bot",
                        action="store_true",
                        help="Solo abrir T2 (IA), T3 (bot) y T7 (monitor). Sin diagnostico ni entrenadores.")
    parser.add_argument("--forzar-entrenamiento",
                        action="store_true",
                        help="Abrir terminales de entrenamiento aunque sea dia de semana.")
    parser.add_argument("--dry-run",
                        action="store_true",
                        help="Mostrar el plan sin abrir ningun terminal.")
    parser.add_argument("--scheduler",
                        action="store_true",
                        help="Modo daemon: espera el fin de semana y lanza los entrenadores automaticamente.")
    parser.add_argument("--symbol",
                        default=None,
                        help=(
                            "Par de trading a operar (ej: XRPUSDT). "
                            "Si se omite, usa el simbolo activo en simbolo_activo.json. "
                            "Cambialo con: python activar_simbolo.py XRPUSDT"
                        ))
    parser.add_argument("--pasos",
                        type=int,
                        default=200_000,
                        help="Pasos de entrenamiento para T1/T5/T6A (default: 200000).")
    args = parser.parse_args()

    # Resolver simbolo: --symbol > simbolo_activo.json > AAVEUSDT
    if args.symbol is None:
        try:
            _root_here = os.path.dirname(os.path.abspath(__file__))
            if _root_here not in sys.path:
                sys.path.insert(0, _root_here)
            from dep_herramientas.gestor_simbolos import GestorSimbolos
            args.symbol = GestorSimbolos().simbolo
            print(f"  {DIM}Simbolo activo leido de simbolo_activo.json: {W}{args.symbol}{RST}")
        except Exception as _e:
            args.symbol = "AAVEUSDT"
            print(f"  {Y}WARN: No se pudo leer simbolo activo ({_e}). Usando: {args.symbol}{RST}")

    if args.scheduler:
        print(f"\n{BOLD}{C}Modo Scheduler activado — esperando fin de semana{RST}")
        print(f"{DIM}Ctrl+C para cancelar{RST}\n")
        try:
            _programar_entrenamiento_finde(args.symbol, args.pasos)
        except KeyboardInterrupt:
            print(f"\n{Y}Scheduler detenido.{RST}\n")
        return

    arrancar(
        solo_bot             = args.solo_bot,
        forzar_entrenamiento = args.forzar_entrenamiento,
        dry_run              = args.dry_run,
        symbol               = args.symbol,
        pasos                = args.pasos,
    )


if __name__ == "__main__":
    main()
