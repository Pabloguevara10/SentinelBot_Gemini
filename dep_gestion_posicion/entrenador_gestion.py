# =============================================================================
# NOMBRE: entrenador_gestion.py
# UBICACION: /dep_gestion_posicion/
# OBJETIVO: Fase 3 — Pipeline de entrenamiento PPO para el agente de gestion
#           de posiciones. Lee sesiones etiquetadas de gestion_YYYY_MM.db,
#           entrena un PPO con GestorPosicionEnv, valida con MC y guarda
#           como modelo_gestion.zip.
#
# DIFERENCIAS con entrenador_cazador.py / entrenador_elliott.py:
#   - No requiere CSVs historicos (datos vienen de la DB SQLite)
#   - Politica MLP simple (no TemporalEncoder — el estado ya es compacto)
#   - Episodios cortos (1 sesion = 10..200 snapshots, no 1500 velas de 15m)
#   - Reward hibrido: retrospectivo (etiquetador) + alineacion de accion
#   - Modelo guardado como modelo_gestion.zip — NUNCA toca modelo_produccion.zip
#
# REQUISITOS:
#   pip install stable-baselines3 gymnasium
#   (torch se instala como dependencia de stable-baselines3)
#
# USO:
#   # Entrenar con todos los meses de datos disponibles
#   python -X utf8 dep_gestion_posicion/entrenador_gestion.py --pasos 50000
#
#   # Entrenar con DB especifica
#   python -X utf8 dep_gestion_posicion/entrenador_gestion.py --db registro/gestion_2026_04.db
#
#   # Validar el modelo existente sin entrenar
#   python -X utf8 dep_gestion_posicion/entrenador_gestion.py --solo-validar
#
# CICLO DE VIDA ESPERADO:
#   1. Acumular datos (monitor_pasivo.py corriendo dias/semanas)
#   2. Etiquetar (etiquetador_retrospectivo.py)
#   3. Entrenar aqui (fin de semana, sin bot corriendo en el mismo proceso)
#   4. Certificar con BlockBootstrapMC (incluido en este script)
#   5. Si aprobado: copiar modelo_gestion.zip → disponible para Fase 4
# =============================================================================

import os
import sys
import time
import glob
import shutil
import argparse
import random
import numpy as np
from datetime import datetime
from typing import Optional, List

# --- Vincular rutas del ecosistema ---
_THIS  = os.path.dirname(os.path.abspath(__file__))
_ROOT  = os.path.dirname(_THIS)
_IA    = os.path.join(_ROOT, "ia_local")
_TOOLS = os.path.join(_ROOT, "dep_herramientas")
for _p in [_ROOT, _IA, _TOOLS]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# --- Rutas de modelo (nunca tocan modelo_produccion) ---
_MODELO_GESTION_ZIP = os.path.join(_IA, "inference", "modelo_gestion.zip")
_CKPT_DIR           = os.path.join(_IA, "inference", "checkpoints_gestion")

# Colores ANSI
G   = "\033[92m"; Y = "\033[93m"; C = "\033[96m"
R   = "\033[91m"; W = "\033[97m"; DIM = "\033[2m"
RST = "\033[0m";  BOLD = "\033[1m"


# =============================================================================
# IMPORTS CONDICIONALES (no fallar si SB3/torch no instalados)
# =============================================================================
try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
    from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
    _SB3_OK = True
except ImportError:
    _SB3_OK = False
    print(f"{Y}[WARN] stable-baselines3 no instalado. pip install stable-baselines3{RST}")

try:
    import mlflow
    _MLFLOW_OK = True
except ImportError:
    _MLFLOW_OK = False

try:
    from ecosistema_v2.validation.bootstrap_mc import BlockBootstrapMC as _MC_Class
    _MC_OK = True
except ImportError:
    try:
        from dep_desarrollo.certificador_estrategias import CertificadorMonteCarlo as _MC_Class
        _MC_OK = True
    except ImportError:
        _MC_Class = None
        _MC_OK = False

from dep_gestion_posicion.gestor_posicion_env import (
    GestorPosicionEnv, cargar_sesiones_entrenamiento, NOMBRE_ACCIONES
)


# =============================================================================
# HIPERPARAMETROS
# =============================================================================
# Criterio unificado v2 (2026-04-18):
#   Objetivo: clip_fraction < 0.15  |  approx_kl < 0.03
#
# Este entrenador usa reward binario ±1 (sin norm_reward).
# Los gradientes son mas grandes que en cazador/elliott (reward continuo normalizado),
# por eso CLIP_RANGE y LR son mas conservadores que en config.py:
#   config.py  → CLIP_RANGE=0.15, LR=2e-4  (reward normalizado, episodios 1500+ pasos)
#   aqui       → CLIP_RANGE=0.10, LR=1e-4  (reward ±1 puro,    episodios 100-400 pasos)
LR              = 1e-4    # era 3e-4 — reward binario da gradientes mas grandes
GAMMA           = 0.99
GAE_LAMBDA      = 0.95
CLIP_RANGE      = 0.10    # era 0.2  — mas conservador que config.py por reward binario
N_EPOCHS        = 8       # era 5 — mas pasadas por batch para exprimir la señal rara
BATCH_SIZE      = 256
MINI_BATCH_SIZE = 64
ENTROPY_COEF    = 0.10    # ALTO DELIBERADAMENTE: datos 82.7% HOLD + reward escalonado
                           # crean un minimo local en HOLD≈0. Con ent_coef bajo la entropia
                           # decae y P(no-HOLD)→0 antes de encontrar los +1.0 de clases raras.
                           # Con 0.10 la politica mantiene P(accion)~20% por mas pasos,
                           # garantizando exposicion a todas las clases durante el aprendizaje.
VF_COEF         = 0.5

# Capas del MLP (estado compacto: no necesita TemporalEncoder)
POLICY_KWARGS = dict(
    net_arch=[128, 64],   # Actor y Critic comparten base; dos capas ocultas
)

MIN_SESIONES_ENTRENAMIENTO = 10   # Minimo de sesiones para entrenar
MIN_SESIONES_TEST          = 3
SHARPE_MINIMO_DEPLOY       = 1.0
ACCURACY_MINIMA_DEPLOY     = 0.55  # >= 55% acciones alineadas con optimo


# =============================================================================
# CALLBACK DE METRICAS
# =============================================================================
class GestionMetricasCallback(BaseCallback):
    """Loguea accuracy y reward al monitor de SB3 (y MLflow si disponible)."""

    def __init__(self, log_freq: int = 500, verbose: int = 0):
        super().__init__(verbose)
        self.log_freq = log_freq

    def _on_step(self) -> bool:
        if self.n_calls % self.log_freq == 0:
            infos = self.locals.get("infos", [{}])
            for info in infos:
                acc = info.get("accuracy", 0.0)
                rw  = info.get("reward_total", 0.0)
                self.logger.record("gestion/accuracy",    acc)
                self.logger.record("gestion/reward_total", rw)
                if _MLFLOW_OK:
                    try:
                        mlflow.log_metrics({
                            "gestion_accuracy":    acc,
                            "gestion_reward_total": rw,
                        }, step=self.n_calls)
                    except Exception:
                        pass
        return True


# =============================================================================
# CARGADOR MULTI-DB (une todos los meses disponibles)
# =============================================================================

def _encontrar_todas_dbs(directorio_registro: str) -> List[str]:
    patron = os.path.join(directorio_registro, "gestion_*.db")
    return sorted(glob.glob(patron))


def cargar_sesiones_multiples_dbs(dbs: List[str],
                                   min_snaps: int = 5,
                                   split_test: float = 0.2,
                                   semilla: int = 42,
                                   fecha_inicio: Optional[str] = None,
                                   fecha_fin:    Optional[str] = None,
                                   ):
    """
    Carga y une sesiones de multiples DBs mensuales.
    Retorna (train, test) con sesiones mezcladas y shuffled.

    Args:
        fecha_inicio: Solo incluir sesiones con timestamp_cierre >= este valor.
        fecha_fin:    Solo incluir sesiones con timestamp_cierre <= este valor.
    """
    todas_train, todas_test = [], []
    for db in dbs:
        try:
            tr, te = cargar_sesiones_entrenamiento(
                db, min_snapshots=min_snaps,
                split_test=split_test, semilla=semilla,
                fecha_inicio=fecha_inicio, fecha_fin=fecha_fin,
            )
            todas_train.extend(tr)
            todas_test.extend(te)
        except Exception as e:
            print(f"{Y}  [WARN] No se pudo leer {db}: {e}{RST}")

    # Re-shuffle global con semilla
    rng = random.Random(semilla)
    rng.shuffle(todas_train)
    rng.shuffle(todas_test)
    return todas_train, todas_test


# =============================================================================
# ENTRENADOR PRINCIPAL
# =============================================================================

class EntrenadorGestion:
    """
    Orquestador del ciclo de entrenamiento del agente PPO de gestion:
      1. Cargar sesiones etiquetadas
      2. Crear entorno GestorPosicionEnv
      3. Entrenar PPO con MLP simple
      4. Validar accuracy y Sharpe sobre test
      5. Guardar como modelo_gestion.zip si aprueba
    """

    def __init__(self,
                 dbs: Optional[List[str]] = None,
                 verbose: bool = True,
                 fecha_inicio: Optional[str] = None,
                 fecha_fin:    Optional[str] = None):
        self.dbs          = dbs or []
        self.verbose      = verbose
        self.fecha_inicio = fecha_inicio
        self.fecha_fin    = fecha_fin
        self._run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.sesiones_train: List[List[dict]] = []
        self.sesiones_test:  List[List[dict]] = []
        self.env_train = None
        self.agente    = None

        os.makedirs(_CKPT_DIR, exist_ok=True)

    # -------------------------------------------------------------------------
    # PASO 1: Cargar datos
    # -------------------------------------------------------------------------
    def cargar_datos(self, min_snaps: int = 5) -> bool:
        print(f"\n{BOLD}{C}{'='*60}{RST}")
        print(f"{BOLD}  ENTRENADOR GESTION — Fase 3{RST}")
        print(f"{BOLD}{C}{'='*60}{RST}")
        print(f"  ID run: {W}{self._run_id}{RST}")
        print(f"  DBs:    {W}{len(self.dbs)} archivo(s){RST}")
        for db in self.dbs:
            print(f"          {DIM}{db}{RST}")
        if self.fecha_inicio or self.fecha_fin:
            fi = self.fecha_inicio or "inicio"
            ff = self.fecha_fin    or "hoy"
            print(f"  Rango:  {W}[{fi} → {ff}]{RST}")

        self.sesiones_train, self.sesiones_test = cargar_sesiones_multiples_dbs(
            self.dbs, min_snaps=min_snaps,
            fecha_inicio=self.fecha_inicio, fecha_fin=self.fecha_fin,
        )

        n_tr = len(self.sesiones_train)
        n_te = len(self.sesiones_test)
        n_snaps_tr = sum(len(s) for s in self.sesiones_train)
        n_snaps_te = sum(len(s) for s in self.sesiones_test)

        print(f"\n  {G}Sesiones train: {n_tr}{RST}  ({n_snaps_tr} snapshots)")
        print(f"  {G}Sesiones test:  {n_te}{RST}  ({n_snaps_te} snapshots)")

        if n_tr < MIN_SESIONES_ENTRENAMIENTO:
            print(f"\n{R}  ERROR: Pocas sesiones de entrenamiento ({n_tr} < {MIN_SESIONES_ENTRENAMIENTO}){RST}")
            print(f"  Ejecuta el monitor mas tiempo y luego el etiquetador.")
            return False
        if n_te < MIN_SESIONES_TEST:
            print(f"{Y}  WARN: Pocas sesiones de test ({n_te}). Metricas pueden ser ruidosas.{RST}")

        # Distribucion de acciones en train
        conteo: dict = {}
        for sesion in self.sesiones_train:
            for snap in sesion:
                a = snap.get("accion_optima") or "?"
                conteo[a] = conteo.get(a, 0) + 1
        total = sum(conteo.values())
        print(f"\n  Distribucion de acciones (train):")
        for a, n in sorted(conteo.items(), key=lambda x: -x[1]):
            barra = "█" * int(n / total * 25)
            print(f"    {W}{a:<18}{RST} {G}{barra:<25}{RST} {DIM}{n:>5}{RST} ({n/total:.1%})")

        return True

    # -------------------------------------------------------------------------
    # PASO 2: Crear entorno
    # -------------------------------------------------------------------------
    def _crear_entorno(self, sesiones: List[List[dict]]) -> VecNormalize:
        def _make():
            return GestorPosicionEnv(sesiones, render_mode="none", verbose=False)

        base = DummyVecEnv([_make])
        env  = VecNormalize(
            base,
            norm_obs    = True,    # Normalizar obs (estado compacto)
            norm_reward = False,   # Reward ya es ±1 — no escalar ni centrar
            clip_obs    = 10.0,
            gamma       = GAMMA,
        )
        return env

    # -------------------------------------------------------------------------
    # PASO 3: Entrenar
    # -------------------------------------------------------------------------
    def entrenar(self, pasos_totales: int = 50_000) -> None:
        if not _SB3_OK:
            raise ImportError("stable-baselines3 no instalado. pip install stable-baselines3")

        print(f"\n{BOLD}[1/3] Preparando entorno de entrenamiento...{RST}")
        self.env_train = self._crear_entorno(self.sesiones_train)

        print(f"{BOLD}[2/3] Creando agente PPO (MLP 128-64)...{RST}")

        if _MLFLOW_OK:
            try:
                from ia_local.config import MLFLOW_TRACKING_URI
                mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
                mlflow.set_experiment("ia_gestion_posicion")
                self._mlflow_run = mlflow.start_run(
                    run_name=f"gestion_{self._run_id}"
                )
                mlflow.log_params({
                    "run_id":        self._run_id,
                    "pasos":         pasos_totales,
                    "sesiones_train": len(self.sesiones_train),
                    "sesiones_test": len(self.sesiones_test),
                    "lr":            LR,
                    "gamma":         GAMMA,
                    "policy":        "MlpPolicy",
                    "net_arch":      str(POLICY_KWARGS["net_arch"]),
                })
            except Exception:
                pass  # MLflow fallo al configurar; continuar sin el

        self.agente = PPO(
            policy        = "MlpPolicy",
            env           = self.env_train,
            learning_rate = LR,
            gamma         = GAMMA,
            gae_lambda    = GAE_LAMBDA,
            clip_range    = CLIP_RANGE,
            n_epochs      = N_EPOCHS,
            batch_size    = BATCH_SIZE,
            n_steps       = min(BATCH_SIZE * 2, 1024),
            ent_coef      = ENTROPY_COEF,
            vf_coef       = VF_COEF,
            policy_kwargs = POLICY_KWARGS,
            verbose       = 1 if self.verbose else 0,
        )

        ckpt_cb = CheckpointCallback(
            save_freq   = max(5_000, pasos_totales // 10),
            save_path   = _CKPT_DIR,
            name_prefix = f"gestion_{self._run_id}",
        )
        metrics_cb = GestionMetricasCallback(
            log_freq = 500,
            verbose  = 1 if self.verbose else 0,
        )

        print(f"{BOLD}[3/3] Entrenando ({pasos_totales:,} pasos)...{RST}")
        t0 = time.time()
        self.agente.learn(
            total_timesteps = pasos_totales,
            callback        = [ckpt_cb, metrics_cb],
            progress_bar    = True,
        )
        tiempo = time.time() - t0
        print(f"\n  {G}Entrenamiento completado en {tiempo/60:.1f} min{RST}")

        if _MLFLOW_OK:
            try:
                mlflow.log_metric("tiempo_min", tiempo / 60)
            except Exception:
                pass

    # -------------------------------------------------------------------------
    # PASO 4: Validar
    # -------------------------------------------------------------------------
    def validar(self) -> dict:
        """
        Evalua el agente entrenado sobre el conjunto de test.
        Calcula accuracy (alineacion con accion_optima) y reward promedio.
        """
        if self.agente is None:
            raise RuntimeError("No hay agente entrenado. Llamar entrenar() primero.")
        if not self.sesiones_test:
            print(f"{Y}  [WARN] Sin sesiones de test. Saltando validacion.{RST}")
            return {}

        print(f"\n{BOLD}Validando sobre {len(self.sesiones_test)} sesiones de test...{RST}")

        env_test = GestorPosicionEnv(
            self.sesiones_test, render_mode="none", verbose=False
        )

        total_correctas = 0
        total_pasos     = 0
        total_reward    = 0.0
        rewards_por_sesion = []
        distribucion_pred: dict = {}

        for i, sesion in enumerate(self.sesiones_test):
            # Forzar sesion especifica
            obs, _ = env_test.reset(options={"sesion_idx": i})
            done   = False
            r_sesion = 0.0

            while not done:
                accion, _ = self.agente.predict(obs, deterministic=True)
                accion = int(accion)
                obs, reward, term, trunc, info = env_test.step(accion)
                done = term or trunc

                nombre_a = NOMBRE_ACCIONES.get(accion, "?")
                distribucion_pred[nombre_a] = distribucion_pred.get(nombre_a, 0) + 1

                if env_test._trades_episodio:
                    last = env_test._trades_episodio[-1]
                    total_correctas += (1 if last["accion"] == last["accion_optima"] else 0)

                total_pasos  += 1
                total_reward += float(reward)
                r_sesion     += float(reward)

            rewards_por_sesion.append(r_sesion)

        accuracy     = total_correctas / max(1, total_pasos)
        reward_medio = total_reward    / max(1, len(self.sesiones_test))

        # Sharpe sobre rewards por sesion (proxy de estabilidad)
        arr    = np.array(rewards_por_sesion)
        sharpe = float(np.mean(arr) / (np.std(arr) + 1e-8) * np.sqrt(252)) \
                 if len(arr) > 1 else 0.0

        print(f"\n  {BOLD}Resultados de validacion:{RST}")
        print(f"    Accuracy:     {G if accuracy >= ACCURACY_MINIMA_DEPLOY else Y}{accuracy:.1%}{RST}"
              f"  (minimo: {ACCURACY_MINIMA_DEPLOY:.0%})")
        print(f"    Reward medio: {W}{reward_medio:.4f}{RST}")
        print(f"    Sharpe:       {G if sharpe >= SHARPE_MINIMO_DEPLOY else Y}{sharpe:.3f}{RST}"
              f"  (minimo: {SHARPE_MINIMO_DEPLOY:.1f})")
        print(f"\n  Distribucion de predicciones:")
        total_pred = sum(distribucion_pred.values())
        for a, n in sorted(distribucion_pred.items(), key=lambda x: -x[1]):
            barra = "█" * int(n / total_pred * 25) if total_pred else ""
            print(f"    {W}{a:<18}{RST} {G}{barra:<25}{RST} {DIM}{n:>5}{RST} ({n/total_pred:.1%})")

        metricas = {
            "accuracy":     accuracy,
            "reward_medio": reward_medio,
            "sharpe":       sharpe,
            "n_test":       len(self.sesiones_test),
            "distribucion_pred": distribucion_pred,
        }

        # Certificacion MC si disponible
        if _MC_OK and len(rewards_por_sesion) >= 20:
            print(f"\n  Certificando con BlockBootstrapMC...")
            try:
                trades_fmt = [{"PnL_Pct": r / max(1, len(s))}
                              for r, s in zip(rewards_por_sesion, self.sesiones_test)]
                cert    = _MC_Class(trades_fmt, iteraciones=500, leverage=1)
                reporte = cert.ejecutar_certificacion()
                aprobado = reporte.get("aprobado", False)
                print(f"    MC Estado: {G if aprobado else R}{'APROBADO' if aprobado else 'RECHAZADO'}{RST}")
                metricas["mc_aprobado"] = aprobado
                metricas["mc_ruina"]    = reporte.get("riesgo_ruina_absoluta", None)
            except Exception as e:
                print(f"    {Y}[WARN] MC fallido: {e}{RST}")

        if _MLFLOW_OK:
            try:
                mlflow.log_metrics({
                    "gestion_accuracy_test": accuracy,
                    "gestion_sharpe_test":   sharpe,
                    "gestion_reward_test":   reward_medio,
                })
            except Exception:
                pass

        aprobado_general = (accuracy >= ACCURACY_MINIMA_DEPLOY and
                            sharpe   >= SHARPE_MINIMO_DEPLOY)
        metricas["aprobado"] = aprobado_general

        if aprobado_general:
            print(f"\n  {G}{BOLD}✓ AGENTE APROBADO para deploy{RST}")
        else:
            print(f"\n  {Y}{BOLD}⚠ AGENTE no cumple umbrales — acumular mas datos{RST}")

        return metricas

    # -------------------------------------------------------------------------
    # PASO 5: Guardar
    # -------------------------------------------------------------------------
    def guardar(self, forzar: bool = False, metricas: Optional[dict] = None) -> str:
        """
        Guarda el modelo como modelo_gestion.zip.
        Solo guarda si aprobado (o si forzar=True).
        NUNCA toca modelo_produccion.zip.
        """
        if self.agente is None:
            raise RuntimeError("No hay agente. Entrenar primero.")

        aprobado = (metricas or {}).get("aprobado", False)
        if not forzar and not aprobado:
            print(f"\n{Y}  Modelo no guardado (no aprobado). Usa --forzar-guardado para forzar.{RST}")
            return ""

        os.makedirs(os.path.dirname(_MODELO_GESTION_ZIP), exist_ok=True)

        path_audit = _MODELO_GESTION_ZIP.replace(".zip", f"_{self._run_id}.zip")
        self.agente.save(path_audit)
        print(f"\n  {G}Checkpoint: {path_audit}{RST}")

        if os.path.exists(_MODELO_GESTION_ZIP):
            ts_bk = datetime.now().strftime("%Y%m%d_%H%M%S")
            bk    = _MODELO_GESTION_ZIP.replace(".zip", f"_backup_{ts_bk}.zip")
            shutil.copy2(_MODELO_GESTION_ZIP, bk)
            print(f"  {DIM}Backup anterior: {bk}{RST}")

        shutil.copy2(path_audit, _MODELO_GESTION_ZIP)
        print(f"  {G}{BOLD}Modelo guardado: {_MODELO_GESTION_ZIP}{RST}")
        print(f"  {DIM}modelo_produccion.zip NO fue modificado.{RST}")

        # Guardar VecNormalize stats (importantes para inference)
        stats_path = _MODELO_GESTION_ZIP.replace(".zip", "_vecnorm.pkl")
        if self.env_train is not None:
            try:
                self.env_train.save(stats_path)
                print(f"  {DIM}VecNormalize stats: {stats_path}{RST}")
            except Exception:
                pass

        if _MLFLOW_OK:
            try:
                mlflow.log_artifact(path_audit)
                mlflow.end_run()
            except Exception:
                pass

        return _MODELO_GESTION_ZIP


# =============================================================================
# VALIDAR MODELO EXISTENTE (sin reentrenar)
# =============================================================================

def validar_modelo_existente(dbs: List[str]) -> dict:
    """Carga modelo_gestion.zip existente y lo valida sobre sesiones de test."""
    if not os.path.exists(_MODELO_GESTION_ZIP):
        print(f"{R}No existe {_MODELO_GESTION_ZIP}{RST}")
        return {}

    _, sesiones_test = cargar_sesiones_multiples_dbs(dbs)
    if not sesiones_test:
        print(f"{R}Sin sesiones de test en las DBs indicadas.{RST}")
        return {}

    print(f"\nCargando modelo: {_MODELO_GESTION_ZIP}")
    agente = PPO.load(_MODELO_GESTION_ZIP)

    env_test = GestorPosicionEnv(sesiones_test, render_mode="none")
    total_correctas = 0
    total_pasos     = 0
    total_reward    = 0.0

    for i in range(len(sesiones_test)):
        obs, _ = env_test.reset(options={"sesion_idx": i})
        done   = False
        while not done:
            accion, _ = agente.predict(obs, deterministic=True)
            obs, r, term, trunc, _ = env_test.step(int(accion))
            done = term or trunc
            if env_test._trades_episodio:
                last = env_test._trades_episodio[-1]
                total_correctas += (1 if last["accion"] == last["accion_optima"] else 0)
            total_pasos  += 1
            total_reward += float(r)

    accuracy = total_correctas / max(1, total_pasos)
    print(f"  Accuracy: {accuracy:.1%}  |  Reward total: {total_reward:.2f}")
    return {"accuracy": accuracy, "reward_total": total_reward}


# =============================================================================
# ENTRY POINT
# =============================================================================

def entrenar_gestion(dbs: List[str],
                     pasos: int = 50_000,
                     forzar_guardado: bool = False,
                     fecha_inicio: Optional[str] = None,
                     fecha_fin:    Optional[str] = None) -> bool:
    """
    Funcion de conveniencia para llamar desde otros scripts.

    Args:
        fecha_inicio: Solo usar sesiones con timestamp_cierre >= este valor (split T1/T2/T3).
        fecha_fin:    Solo usar sesiones con timestamp_cierre <= este valor.
    """
    trainer = EntrenadorGestion(
        dbs          = dbs,
        fecha_inicio = fecha_inicio,
        fecha_fin    = fecha_fin,
    )

    if not trainer.cargar_datos():
        return False

    trainer.entrenar(pasos_totales=pasos)
    metricas = trainer.validar()
    ruta = trainer.guardar(forzar=forzar_guardado, metricas=metricas)
    return bool(ruta)


def main():
    parser = argparse.ArgumentParser(
        description="Entrenador PPO — Agente de Gestion de Posiciones (Fase 3)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--db",
                        nargs="+",
                        help="Ruta(s) a DB(s) gestion_YYYY_MM.db. "
                             "Default: todas las DBs en registro/<SYMBOL>/")
    parser.add_argument("--pasos", type=int, default=50_000,
                        help="Pasos de entrenamiento PPO")
    parser.add_argument("--solo-validar", action="store_true",
                        help="Validar modelo existente sin entrenar")
    parser.add_argument("--forzar-guardado", action="store_true",
                        help="Guardar aunque no apruebe los umbrales")
    parser.add_argument("--symbol", default=None,
                        help="Simbolo para resolver ruta de registro (ej: XRPUSDT). "
                             "Si se omite, usa el simbolo activo en simbolo_activo.json.")
    # --- Split 60/20/20 ---
    parser.add_argument("--tercio",
                        choices=["T1", "T2", "T3"],
                        default=None,
                        help="Split temporal: T1/T2/T3. Atajo para --fecha-inicio/--fecha-fin.")
    parser.add_argument("--fecha-inicio", default=None,
                        help="Solo sesiones con timestamp_cierre >= YYYY-MM-DD.")
    parser.add_argument("--fecha-fin",    default=None,
                        help="Solo sesiones con timestamp_cierre <= YYYY-MM-DD.")
    args = parser.parse_args()

    # Resolver --tercio
    fecha_inicio = args.fecha_inicio
    fecha_fin    = args.fecha_fin
    if args.tercio is not None:
        try:
            import sys as _sys
            _sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from ia_local.config_splits import get_rango, describir_splits
            describir_splits()
            fecha_inicio, fecha_fin = get_rango(args.tercio)
        except ImportError:
            _MAP = {
                "T1": ("2024-01-01", "2025-05-31"),
                "T2": ("2025-06-01", "2025-10-31"),
                "T3": ("2025-11-01", None),
            }
            fecha_inicio, fecha_fin = _MAP[args.tercio]

    # Resolver DBs
    if args.db:
        dbs = [d for d in args.db if os.path.exists(d)]
        if not dbs:
            print(f"{R}Ninguna DB encontrada: {args.db}{RST}")
            sys.exit(1)
    else:
        # Intentar obtener ruta de registro desde GestorSimbolos
        registro = None
        try:
            from dep_herramientas.gestor_simbolos import GestorSimbolos
            _gs = GestorSimbolos()
            if args.symbol:
                _gs.activar(args.symbol)
            registro = _gs.ruta_registro
            print(f"  Buscando DBs en registro de {_gs.simbolo}: {registro}")
        except Exception:
            pass

        if registro is None:
            # Fallback: buscar en /registro/ clasico
            registro = os.path.join(_ROOT, "registro")

        dbs = _encontrar_todas_dbs(registro)
        if not dbs:
            # Probar un nivel arriba
            registro2 = os.path.join(os.path.dirname(_ROOT), "registro")
            dbs = _encontrar_todas_dbs(registro2)
        if not dbs:
            print(f"{R}No se encontraron DBs gestion_*.db en {registro}{RST}")
            print(f"  Usa --db <ruta> para especificar.")
            print(f"  O genera datos sinteticos con:")
            print(f"    python dep_gestion_posicion/generar_datos_sinteticos.py --n 200")
            sys.exit(1)

    # Modo: solo validar
    if args.solo_validar:
        if not _SB3_OK:
            print(f"{R}stable-baselines3 no instalado{RST}")
            sys.exit(1)
        result = validar_modelo_existente(dbs)
        sys.exit(0 if result else 1)

    # Modo: entrenar
    if not _SB3_OK:
        print(f"{R}stable-baselines3 no instalado. pip install stable-baselines3{RST}")
        sys.exit(1)

    ok = entrenar_gestion(
        dbs             = dbs,
        pasos           = args.pasos,
        forzar_guardado = args.forzar_guardado,
        fecha_inicio    = fecha_inicio,
        fecha_fin       = fecha_fin,
    )
    print(f"\n{BOLD}Resultado: {G if ok else R}{'COMPLETADO' if ok else 'FALLIDO'}{RST}")

    # Notificar pendiente de limpieza de checkpoints (nunca borra sin confirmacion)
    try:
        import sys as _sys, os as _os
        _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
        from limpiar_checkpoints import notificar_post_entrenamiento
        notificar_post_entrenamiento(modulo="entrenador_gestion", symbol=getattr(args, 'symbol', '') or '')
    except Exception:
        pass

    sys.exit(0 if ok else 1)


def _encontrar_todas_dbs(directorio: str) -> List[str]:
    if not os.path.isdir(directorio):
        return []
    import glob as _glob
    return sorted(_glob.glob(os.path.join(directorio, "gestion_*.db")))


if __name__ == "__main__":
    main()
