# =============================================================================
# NOMBRE: gestor_simbolos.py
# UBICACION: /dep_herramientas/
# OBJETIVO: Fuente de verdad para el simbolo activo y todas sus rutas derivadas.
#           Permite operar con multiples criptomonedas organizando cada una en
#           su propio espacio de datos, modelos y registros.
#
# ESTRUCTURA DE DIRECTORIOS POR SIMBOLO:
#   data_historica/
#     AAVEUSDT/  historico_1m.csv, 5m, 15m, 1h, 4h, 1d
#     XRPUSDT/   (idem)
#   registro/
#     AAVEUSDT/  posiciones_YYYY_MM.db, gestion_YYYY_MM.db
#     XRPUSDT/
#   ia_local/inference/
#     AAVEUSDT/  modelo_produccion.zip, modelo_gestion.zip, etc.
#     XRPUSDT/
#
# COMPATIBILIDAD HACIA ATRAS:
#   Si no existe registro/AAVEUSDT/ pero si registro/*.db, los archivos
#   legacy se usan directamente (sin romper sesiones activas).
#
# USO:
#   from dep_herramientas.gestor_simbolos import GestorSimbolos
#   gs = GestorSimbolos()
#   gs.activar("XRPUSDT")
#   print(gs.simbolo)          # "XRPUSDT"
#   print(gs.ruta_data)        # ".../data_historica/XRPUSDT"
#   print(gs.ruta_registro)    # ".../registro/XRPUSDT"
#   print(gs.ruta_inference)   # ".../ia_local/inference/XRPUSDT"
#
# ACTIVAR SIMBOLO DESDE CONSOLA:
#   python activar_simbolo.py XRPUSDT
# =============================================================================

import os
import json
import threading
from typing import Optional, List

# ---------------------------------------------------------------------------
# Simbolos soportados (Binance Futures USDT-M)
# ---------------------------------------------------------------------------
SIMBOLOS_SOPORTADOS = {
    "AAVEUSDT", "XRPUSDT", "SOLUSDT", "COMPUSDT",
    "BTCUSDT",  "ETHUSDT", "BNBUSDT", "ADAUSDT",
    "DOTUSDT",  "AVAXUSDT","MATICUSDT","LINKUSDT",
    # Agregar mas pares segun se necesiten
}

SIMBOLO_DEFECTO = "AAVEUSDT"

# Archivo JSON en la raiz del proyecto que guarda el simbolo activo
_ARCHIVO_SIMBOLO = "simbolo_activo.json"

# ---------------------------------------------------------------------------
# Deteccion de raiz del proyecto
# ---------------------------------------------------------------------------
def _detectar_root() -> str:
    """Sube desde dep_herramientas hasta encontrar la raiz del proyecto."""
    aqui = os.path.dirname(os.path.abspath(__file__))
    candidato = os.path.dirname(aqui)  # dep_herramientas/../ = raiz
    if os.path.exists(os.path.join(candidato, "main_orquestador.py")):
        return candidato
    # Fallback: subir hasta 4 niveles
    cur = candidato
    for _ in range(4):
        if os.path.exists(os.path.join(cur, "main_orquestador.py")):
            return cur
        cur = os.path.dirname(cur)
    return candidato  # usar lo mejor que tenemos


# =============================================================================
# CLASE PRINCIPAL
# =============================================================================

class GestorSimbolos:
    """
    Administrador del simbolo activo y sus rutas derivadas.

    Thread-safe. Un solo archivo JSON persiste el simbolo entre reinicios.
    """

    _instancia: Optional["GestorSimbolos"] = None
    _lock = threading.Lock()

    def __init__(self, root: Optional[str] = None):
        self._root = root or _detectar_root()
        self._archivo = os.path.join(self._root, _ARCHIVO_SIMBOLO)
        self._simbolo: str = self._leer_simbolo()

    # ------------------------------------------------------------------
    # SINGLETON (opcional — se puede instanciar normalmente tambien)
    # ------------------------------------------------------------------
    @classmethod
    def instancia(cls) -> "GestorSimbolos":
        if cls._instancia is None:
            with cls._lock:
                if cls._instancia is None:
                    cls._instancia = cls()
        return cls._instancia

    # ------------------------------------------------------------------
    # SIMBOLO ACTIVO
    # ------------------------------------------------------------------

    @property
    def simbolo(self) -> str:
        return self._simbolo

    def activar(self, simbolo: str, validar: bool = True) -> str:
        """
        Establece el simbolo activo y lo persiste en disco.

        Args:
            simbolo : Par a activar (ej: "XRPUSDT"). Sin USDT se agrega auto.
            validar : Si True, verifica que el simbolo este en la lista soportada.

        Returns:
            El simbolo normalizado.
        """
        simbolo = simbolo.upper().strip()
        if not simbolo.endswith("USDT"):
            simbolo += "USDT"

        if validar and simbolo not in SIMBOLOS_SOPORTADOS:
            raise ValueError(
                f"Simbolo '{simbolo}' no reconocido. "
                f"Soportados: {sorted(SIMBOLOS_SOPORTADOS)}\n"
                f"Para agregar un nuevo par, añadelo a SIMBOLOS_SOPORTADOS "
                f"en dep_herramientas/gestor_simbolos.py"
            )

        self._simbolo = simbolo
        self._guardar_simbolo(simbolo)
        return simbolo

    def _leer_simbolo(self) -> str:
        """Lee el simbolo activo del JSON; usa SIMBOLO_DEFECTO si no existe."""
        try:
            if os.path.exists(self._archivo):
                with open(self._archivo, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return data.get("simbolo", SIMBOLO_DEFECTO)
        except Exception:
            pass
        return SIMBOLO_DEFECTO

    def _guardar_simbolo(self, simbolo: str):
        """Persiste el simbolo activo en disco."""
        try:
            data = {}
            if os.path.exists(self._archivo):
                with open(self._archivo, "r", encoding="utf-8") as f:
                    data = json.load(f)
            data["simbolo"] = simbolo
            with open(self._archivo, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"[GestorSimbolos] WARN: No se pudo guardar simbolo_activo.json: {e}")

    # ------------------------------------------------------------------
    # RUTAS DERIVADAS
    # ------------------------------------------------------------------

    @property
    def ruta_data(self) -> str:
        """Directorio de datos historicos del simbolo activo."""
        return os.path.join(self._root, "data_historica", self._simbolo)

    @property
    def ruta_registro(self) -> str:
        """Directorio de bases de datos de posiciones y gestion."""
        ruta_nueva = os.path.join(self._root, "registro", self._simbolo)
        # Compatibilidad AAVEUSDT legacy (registro/*.db sin subcarpeta)
        if self._simbolo == "AAVEUSDT":
            ruta_legacy = os.path.join(self._root, "registro")
            # Usar legacy si existe y la nueva esta vacia o no existe
            if os.path.exists(ruta_legacy) and not os.path.exists(ruta_nueva):
                return ruta_legacy
        return ruta_nueva

    @property
    def ruta_inference(self) -> str:
        """Directorio de modelos entrenados del simbolo activo."""
        ruta_nueva = os.path.join(self._root, "ia_local", "inference", self._simbolo)
        # Compatibilidad AAVEUSDT legacy (inference/*.zip sin subcarpeta)
        if self._simbolo == "AAVEUSDT":
            ruta_legacy = os.path.join(self._root, "ia_local", "inference")
            if not os.path.exists(ruta_nueva):
                return ruta_legacy
        return ruta_nueva

    def get_rutas(self, simbolo: Optional[str] = None) -> dict:
        """Retorna todas las rutas para un simbolo (activo si simbolo=None)."""
        sym = simbolo or self._simbolo
        root = self._root

        # Inference con compat legacy AAVEUSDT
        inf_nueva = os.path.join(root, "ia_local", "inference", sym)
        if sym == "AAVEUSDT" and not os.path.exists(inf_nueva):
            inf = os.path.join(root, "ia_local", "inference")
        else:
            inf = inf_nueva

        # Registro con compat legacy AAVEUSDT
        reg_nueva = os.path.join(root, "registro", sym)
        if sym == "AAVEUSDT":
            reg_legacy = os.path.join(root, "registro")
            reg = reg_nueva if os.path.exists(reg_nueva) else reg_legacy
        else:
            reg = reg_nueva

        return {
            "simbolo":        sym,
            "data":           os.path.join(root, "data_historica", sym),
            "registro":       reg,
            "inference":      inf,
            "modelo_prod":    os.path.join(inf, "modelo_produccion.zip"),
            "modelo_onnx":    os.path.join(inf, "modelo_produccion.onnx"),
            "modelo_gestion": os.path.join(inf, "modelo_gestion.zip"),
            "modelo_vecnorm": os.path.join(inf, "modelo_gestion_vecnorm.pkl"),
            "modelo_elliott": os.path.join(inf, "modelo_elliott.zip"),
            "checkpoints":    os.path.join(inf, "checkpoints"),
        }

    def crear_estructura(self, simbolo: Optional[str] = None):
        """Crea los directorios necesarios para un simbolo si no existen."""
        sym = simbolo or self._simbolo
        rutas = self.get_rutas(sym)

        os.makedirs(rutas["data"],      exist_ok=True)
        os.makedirs(rutas["registro"],  exist_ok=True)
        os.makedirs(rutas["inference"], exist_ok=True)
        os.makedirs(rutas["checkpoints"], exist_ok=True)
        os.makedirs(
            os.path.join(rutas["inference"], "checkpoints_gestion"),
            exist_ok=True
        )

    # ------------------------------------------------------------------
    # ESTADO DE TODOS LOS SIMBOLOS
    # ------------------------------------------------------------------

    def estado_todos(self) -> List[dict]:
        """
        Retorna el estado de disponibilidad de datos y modelos
        para todos los simbolos que tienen algun directorio creado.
        """
        estados = []
        data_base = os.path.join(self._root, "data_historica")
        if not os.path.exists(data_base):
            return estados

        for sym in sorted(os.listdir(data_base)):
            if not os.path.isdir(os.path.join(data_base, sym)):
                continue
            rutas = self.get_rutas(sym)

            # Rango de datos historicos
            csv_1m = os.path.join(rutas["data"], "historico_1m.csv")
            n_velas = 0
            rango = "sin datos"
            if os.path.exists(csv_1m):
                try:
                    with open(csv_1m, "r") as f:
                        lineas = f.readlines()
                    n_velas = max(0, len(lineas) - 1)
                    if n_velas > 1:
                        primera = lineas[1].split(",")[0]
                        ultima  = lineas[-1].split(",")[0]
                        rango   = f"{primera[:10]} → {ultima[:10]}"
                except Exception:
                    pass

            # Sesiones en DB
            n_sesiones = 0
            try:
                import glob, sqlite3
                patron = os.path.join(rutas["registro"], "posiciones_*.db")
                for db in glob.glob(patron):
                    conn = sqlite3.connect(db)
                    row = conn.execute(
                        "SELECT COUNT(*) FROM posiciones WHERE estado='CERRADA'"
                    ).fetchone()
                    n_sesiones += row[0] if row else 0
                    conn.close()
            except Exception:
                pass

            estados.append({
                "simbolo":          sym,
                "activo":           sym == self._simbolo,
                "datos_1m":         os.path.exists(csv_1m),
                "n_velas_1m":       n_velas,
                "rango":            rango,
                "n_sesiones":       n_sesiones,
                "modelo_produccion": os.path.exists(rutas["modelo_prod"]),
                "modelo_gestion":    os.path.exists(rutas["modelo_gestion"]),
                "modelo_elliott":    os.path.exists(rutas["modelo_elliott"]),
            })

        return estados

    def __repr__(self):
        return f"GestorSimbolos(simbolo={self._simbolo}, root={self._root})"


# =============================================================================
# FUNCIONES DE CONVENIENCIA (importables directamente)
# =============================================================================

def obtener_simbolo() -> str:
    """Retorna el simbolo activo actual."""
    return GestorSimbolos.instancia().simbolo

def obtener_rutas(simbolo: Optional[str] = None) -> dict:
    """Retorna dict con todas las rutas del simbolo activo (o el especificado)."""
    return GestorSimbolos.instancia().get_rutas(simbolo)

def activar_simbolo(simbolo: str) -> str:
    """Activa un simbolo y retorna el nombre normalizado."""
    return GestorSimbolos.instancia().activar(simbolo)
