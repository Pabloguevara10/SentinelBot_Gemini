# =============================================================================
# NOMBRE: simulador_maestro_cazador.py
# UBICACION: /simuladores/
# OBJETIVO: Backtesting forense con captura de telemetria MTF en extremos
#           diarios (MAX y MIN) para data-mining de patrones previos.
# =============================================================================
#
# CORRECCIONES APLICADAS:
#   1. DESACOPLADO de dep_analisis.monitor_mercado. Ahora usa directamente
#      CalculadoraIndicadores.preparar_dataframe_mtf (misma pandas_ta, misma
#      formula). Elimina el acoplamiento entre backtest y motor de produccion.
#   2. Indexado por timestamp en cada DF preparado + uso de searchsorted O(log N)
#      para capturar_estado_previo. Antes hacia un filtro booleano O(N) por
#      cada (evento x timeframe), explotando en data de 1m.
#   3. Segmentacion diaria del 1m via groupby precomputado (O(N) total) en lugar
#      de una mascara booleana por dia (O(dias x N)).
#   4. Manejo de errores granular: logs el tipo concreto en lugar de 'except:
#      return N/A' silencioso.
# =============================================================================

import os
import sys
import pandas as pd

# --- CONFIGURACION DE RUTAS ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
tools_path = os.path.join(project_root, 'dep_herramientas')
sys.path.append(tools_path)

try:
    from calculadoras_indicadores import CalculadoraIndicadores
except ImportError:
    print("Error: no se pudo importar CalculadoraIndicadores desde dep_herramientas.")
    sys.exit(1)


class MaestroCazador:
    COLUMNAS_ESTADO = ["RSI", "MACD", "Stoch", "ADX", "BB_Ancho", "BB_Dist"]

    def __init__(self, symbol="AAVEUSDT", data_dir="data_historica"):
        self.symbol = symbol.upper()
        # FIX: base_path absoluto al project_root (antes dependia del cwd de ejecucion).
        self.base_path = os.path.join(project_root, data_dir, self.symbol)
        self.output_file = os.path.join(self.base_path, "reporte_maestro_cazador.csv")
        self.tfs = ["1m", "5m", "15m", "1h", "4h", "1d"]
        self.data_mtf = {}
        self.timestamps_por_tf = {}  # ndarray cacheado para searchsorted
        self.errores_por_tf = {}

    def cargar_y_preparar(self):
        for tf in self.tfs:
            file_path = os.path.join(self.base_path, f"historico_{tf}.csv")
            if not os.path.exists(file_path):
                print(f"[WARN] Archivo ausente: {file_path}")
                continue

            df = pd.read_csv(file_path)
            df = CalculadoraIndicadores.normalizar_timestamp(df)

            # Uso directo de la herramienta compartida (sin pasar por dep_analisis).
            df = CalculadoraIndicadores.preparar_dataframe_mtf(df)

            # Ordenar + reset_index para que iloc y searchsorted sean coherentes.
            df = df.sort_values('timestamp').reset_index(drop=True)

            self.data_mtf[tf] = df
            # Cacheamos el array de timestamps (O(1) posterior).
            self.timestamps_por_tf[tf] = df['timestamp'].values
            self.errores_por_tf[tf] = 0
            print(f"[OK] Data {tf} lista ({len(df)} velas).")

    @staticmethod
    def calcular_pivotes_fibo(high, low, close):
        p = (high + low + close) / 3
        r = high - low
        return {
            'p': p,
            'r1': p + (r * 0.382),
            'r2': p + (r * 0.618),
            's1': p - (r * 0.382),
            's2': p - (r * 0.618),
        }

    def _na_row(self, tf):
        return {f"{tf}_{k}": "N/A" for k in self.COLUMNAS_ESTADO}

    def capturar_estado_previo(self, timestamp, tf, intervalos=5):
        """
        Captura indicadores N velas antes del evento, usando searchsorted O(log N).
        Antes: df.index[df['timestamp'] <= ts].tolist() era O(N) por llamada.
        """
        if tf not in self.data_mtf:
            return self._na_row(tf)

        df = self.data_mtf[tf]
        ts_array = self.timestamps_por_tf[tf]

        try:
            # searchsorted con side='right' - 1 devuelve el ultimo indice <= timestamp.
            idx_actual = ts_array.searchsorted(
                pd.Timestamp(timestamp).to_datetime64(), side='right'
            ) - 1
            if idx_actual < 0:
                return self._na_row(tf)

            idx_target = max(0, idx_actual - intervalos)
            row = df.iloc[idx_target]

            bb_mid = row.get('bb_mid', 0) or 0
            bb_ancho = 0
            bb_dist = 0
            if bb_mid and bb_mid > 0:
                bb_upper = row.get('bb_upper', 0) or 0
                bb_lower = row.get('bb_lower', 0) or 0
                bb_ancho = ((bb_upper - bb_lower) / bb_mid) * 100
                bb_dist = ((row.get('close', 0) - bb_mid) / bb_mid) * 100

            return {
                f"{tf}_RSI":       round(row.get('rsi', 0) or 0, 2),
                f"{tf}_MACD":      round(row.get('macd', 0) or 0, 4),
                f"{tf}_Stoch":     round(row.get('stochrsi', 0) or 0, 2),
                f"{tf}_ADX":       round(row.get('adx', 0) or 0, 2),
                f"{tf}_BB_Ancho":  round(bb_ancho, 2),
                f"{tf}_BB_Dist":   round(bb_dist, 3),
            }
        except Exception as e:
            # FIX: log granular en vez de silencio.
            self.errores_por_tf[tf] = self.errores_por_tf.get(tf, 0) + 1
            if self.errores_por_tf[tf] <= 3:  # limita spam
                print(f"[WARN] capturar_estado_previo({tf}, {timestamp}): {type(e).__name__}: {e}")
            return self._na_row(tf)

    def _pre_segmentar_1m(self):
        """
        Agrupa el DF de 1m por fecha (dia) una sola vez.
        Antes se recalculaba con una mascara booleana por cada dia -> O(dias x N).
        """
        if '1m' not in self.data_mtf:
            return {}
        df = self.data_mtf['1m']
        fecha = df['timestamp'].dt.normalize()  # trunca a medianoche
        return dict(tuple(df.groupby(fecha)))

    def ejecutar_simulacion(self):
        print("Iniciando Simulacion Maestro Cazador...")
        self.cargar_y_preparar()

        if '1d' not in self.data_mtf or '1m' not in self.data_mtf:
            print("No hay suficiente data base (1d/1m).")
            return

        df_1d = self.data_mtf['1d']
        segmentos_1m = self._pre_segmentar_1m()
        reporte = []

        for i in range(1, len(df_1d)):
            dia_actual = df_1d.iloc[i]
            dia_previo = df_1d.iloc[i - 1]
            fecha_key = pd.Timestamp(dia_actual['timestamp']).normalize()
            fecha_str = fecha_key.strftime('%Y-%m-%d')

            pivotes = self.calcular_pivotes_fibo(
                dia_previo['high'], dia_previo['low'], dia_previo['close']
            )
            if dia_previo['close'] > dia_previo['open']:
                trend_prev = "Alcista"
            elif dia_previo['close'] < dia_previo['open']:
                trend_prev = "Bajista"
            else:
                trend_prev = "Lateral"

            data_dia = segmentos_1m.get(fecha_key)
            if data_dia is None or data_dia.empty:
                continue

            ts_max = data_dia.loc[data_dia['high'].idxmax(), 'timestamp']
            ts_min = data_dia.loc[data_dia['low'].idxmin(),  'timestamp']

            for tipo, ts, precio in [
                ("MAX", ts_max, dia_actual['high']),
                ("MIN", ts_min, dia_actual['low']),
            ]:
                dist_p = (precio - pivotes['p']) / pivotes['p'] * 100
                fila = {
                    "Fecha": fecha_str,
                    "Evento": tipo,
                    "Precio": precio,
                    "Trend_Previo": trend_prev,
                    "Distancia_Pivot_P_%": round(dist_p, 3),
                }
                for tf in ["1m", "5m", "15m", "1h", "4h"]:
                    fila.update(self.capturar_estado_previo(ts, tf))
                reporte.append(fila)

        if reporte:
            os.makedirs(os.path.dirname(self.output_file), exist_ok=True)
            pd.DataFrame(reporte).to_csv(self.output_file, index=False)
            print(f"Simulacion exitosa. Reporte en: {self.output_file}")
            total_err = sum(self.errores_por_tf.values())
            if total_err:
                print(f"[INFO] Errores capturados por TF: {self.errores_por_tf}")
        else:
            print("Sin datos generados.")


if __name__ == "__main__":
    MaestroCazador().ejecutar_simulacion()
