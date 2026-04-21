# =============================================================================
# NOMBRE: simulador_master_cazador.py
# UBICACION: /simuladores/
# OBJETIVO: Simulador de piramidacion Bollinger multinivel (LONG/SHORT
#           simultaneos) con rebalanceo dinamico segun sesgo macro.
# =============================================================================
#
# CORRECCIONES APLICADAS:
#   1. DESACOPLADO de dep_analisis.monitor_mercado. Usa directamente
#      CalculadoraIndicadores.preparar_dataframe_mtf (pandas_ta compartido).
#   2. Sincronizacion MTF via pd.merge_asof (O(N)) en lugar de la mascara
#      booleana O(N^2) que hacia por cada vela de 1m. Esto acelera el backtest
#      entre 10x y 100x en data de 1 mes de 1m.
#   3. Reporte con metricas agregadas (PnL total, trades, win rate) y CSV de
#      salida escrito en data_historica/SYMBOL para mantener el ecosistema
#      coherente con maestro_cazador.
#   4. Eliminados prints por evento en favor de un resumen agregado (los prints
#      masivos por vela eran el otro cuello de botella en backtests largos).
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


class SimuladorPiramideMaster:
    def __init__(self, symbol="AAVEUSDT", data_dir="data_historica", verbose=False):
        self.symbol = symbol.upper()
        self.base_path = os.path.join(project_root, data_dir, self.symbol)
        self.output_file = os.path.join(self.base_path, "resultados_piramide_master.csv")
        self.verbose = verbose

        # Inventario
        self.lotes_long = 0.0
        self.lotes_short = 0.0
        self.precio_prom_long = 0.0
        self.precio_prom_short = 0.0

        self.historial_pnl = []

    # -------------------------------------------------------------------------
    # Gestion de inventario
    # -------------------------------------------------------------------------
    def abrir_o_rebalancear(self, lado, cantidad, precio, ts, motivo):
        if lado == 'LONG':
            total_cant = self.lotes_long + cantidad
            self.precio_prom_long = (
                (self.lotes_long * self.precio_prom_long) + (cantidad * precio)
            ) / total_cant
            self.lotes_long = total_cant
        else:
            total_cant = self.lotes_short + cantidad
            self.precio_prom_short = (
                (self.lotes_short * self.precio_prom_short) + (cantidad * precio)
            ) / total_cant
            self.lotes_short = total_cant

        if self.verbose:
            print(f"[{ts}] {motivo} | {lado}: +{cantidad} lotes a ${precio:.2f} (Total: {total_cant:.1f})")

    def cerrar_parcial(self, lado, cantidad, precio, ts, motivo):
        if lado == 'LONG' and self.lotes_long > 0:
            cant_a_cerrar = min(cantidad, self.lotes_long)
            pnl = (precio - self.precio_prom_long) / self.precio_prom_long * 100
            self.lotes_long -= cant_a_cerrar
            self.historial_pnl.append({
                "ts": ts, "clase": "LONG_PARTIAL", "pnl_pct": pnl,
                "cantidad": cant_a_cerrar, "precio": precio, "motivo": motivo,
            })
            if self.verbose:
                print(f"[{ts}] {motivo} | LONG -{cant_a_cerrar:.1f} | PnL: {pnl:.2f}%")

        elif lado == 'SHORT' and self.lotes_short > 0:
            cant_a_cerrar = min(cantidad, self.lotes_short)
            pnl = (self.precio_prom_short - precio) / self.precio_prom_short * 100
            self.lotes_short -= cant_a_cerrar
            self.historial_pnl.append({
                "ts": ts, "clase": "SHORT_PARTIAL", "pnl_pct": pnl,
                "cantidad": cant_a_cerrar, "precio": precio, "motivo": motivo,
            })
            if self.verbose:
                print(f"[{ts}] {motivo} | SHORT -{cant_a_cerrar:.1f} | PnL: {pnl:.2f}%")

    # -------------------------------------------------------------------------
    # Carga + preparacion
    # -------------------------------------------------------------------------
    def _cargar_df(self, tf, enriquecer=True):
        path = os.path.join(self.base_path, f"historico_{tf}.csv")
        if not os.path.exists(path):
            return None
        df = pd.read_csv(path)
        df = CalculadoraIndicadores.normalizar_timestamp(df)
        df = df.sort_values('timestamp').reset_index(drop=True)
        if enriquecer:
            df = CalculadoraIndicadores.preparar_dataframe_mtf(df)
        return df

    @staticmethod
    def _merge_asof_prefijado(df_base, df_ctx, prefijo, columnas):
        """
        Une un DataFrame de contexto (timeframe mayor) al DataFrame base (1m)
        usando merge_asof hacia atras. Complejidad O(N + M).
        """
        if df_ctx is None or df_ctx.empty:
            return df_base
        ctx = df_ctx[['timestamp'] + columnas].rename(
            columns={c: f"{prefijo}_{c}" for c in columnas}
        )
        return pd.merge_asof(
            df_base.sort_values('timestamp'),
            ctx.sort_values('timestamp'),
            on='timestamp',
            direction='backward',
        )

    # -------------------------------------------------------------------------
    # Simulacion principal
    # -------------------------------------------------------------------------
    def ejecutar_simulacion(self):
        print(f"Cargando ecosistema MTF para {self.symbol}...")

        df_1m  = self._cargar_df("1m",  enriquecer=False)
        df_5m  = self._cargar_df("5m",  enriquecer=True)
        df_15m = self._cargar_df("15m", enriquecer=True)
        df_1h  = self._cargar_df("1h",  enriquecer=True)

        if df_1m is None or df_1h is None or df_5m is None or df_15m is None:
            print("No se pudieron cargar todos los CSVs necesarios (1m/5m/15m/1h).")
            return

        # FIX: sincronizacion via merge_asof (O(N)) en vez de mascara por vela (O(N^2)).
        print("Sincronizando contextos MTF via merge_asof...")
        cols_bb = ['bb_upper', 'bb_mid', 'bb_lower']
        df_sync = df_1m.copy()
        df_sync = self._merge_asof_prefijado(df_sync, df_5m,  'ctx5m',  cols_bb)
        df_sync = self._merge_asof_prefijado(df_sync, df_15m, 'ctx15m', cols_bb)
        df_sync = self._merge_asof_prefijado(df_sync, df_1h,  'ctx1h',  cols_bb)

        # Descartar velas que no tengan todos los contextos disponibles.
        req_cols = [
            'ctx5m_bb_upper', 'ctx5m_bb_lower',
            'ctx15m_bb_upper', 'ctx15m_bb_lower',
            'ctx1h_bb_mid',
        ]
        df_sync = df_sync.dropna(subset=req_cols).reset_index(drop=True)

        print(f"Iniciando bucle de simulacion sobre {len(df_sync)} velas 1m...")

        # Vectorizado + acceso por posicion (evita .iterrows()).
        ts_arr      = df_sync['timestamp'].values
        open_arr    = df_sync['open'].values
        close_arr   = df_sync['close'].values
        up5_arr     = df_sync['ctx5m_bb_upper'].values
        lo5_arr     = df_sync['ctx5m_bb_lower'].values
        up15_arr    = df_sync['ctx15m_bb_upper'].values
        lo15_arr    = df_sync['ctx15m_bb_lower'].values
        mid1h_arr   = df_sync['ctx1h_bb_mid'].values

        for i in range(len(df_sync)):
            ts = ts_arr[i]
            p  = close_arr[i]
            o  = open_arr[i]

            sesgo = "ALCISTA" if p > mid1h_arr[i] else "BAJISTA"

            # B. Accion en Banda Superior (Rechazo Short)
            if p >= up15_arr[i] or p >= up5_arr[i]:
                if p < o:  # vela bajista
                    if self.lotes_long > 0:
                        self.cerrar_parcial('LONG', 0.5, p, ts, "Rebalanceo Techo")
                    self.abrir_o_rebalancear('SHORT', 1.0, p, ts, "Apertura Short")

            # C. Accion en Banda Inferior (Rechazo Long)
            elif p <= lo15_arr[i] or p <= lo5_arr[i]:
                if p > o:  # vela alcista
                    if self.lotes_short > 0:
                        self.cerrar_parcial('SHORT', self.lotes_short * 0.5, p, ts, "Rebalanceo Suelo")
                    cant_long = 1.5 if sesgo == "ALCISTA" else 1.0
                    self.abrir_o_rebalancear('LONG', cant_long, p, ts, f"Apertura Long ({sesgo})")

            # D. Gestion de 'La Ola' (stop por ruptura al 2%)
            if self.lotes_short > 0 and p >= self.precio_prom_short * 1.02:
                self.cerrar_parcial('SHORT', self.lotes_short, p, ts, "OLA ALCISTA (SL Short)")
            if self.lotes_long > 0 and p <= self.precio_prom_long * 0.98:
                self.cerrar_parcial('LONG', self.lotes_long, p, ts, "OLA BAJISTA (SL Long)")

        self._reportar()

    # -------------------------------------------------------------------------
    # Reporte
    # -------------------------------------------------------------------------
    def _reportar(self):
        if not self.historial_pnl:
            print("Finalizado sin operaciones registradas.")
            return

        res_df = pd.DataFrame(self.historial_pnl)
        os.makedirs(os.path.dirname(self.output_file), exist_ok=True)
        res_df.to_csv(self.output_file, index=False)

        total_trades = len(res_df)
        ganadoras = (res_df['pnl_pct'] > 0).sum()
        win_rate = (ganadoras / total_trades) * 100
        pnl_total = res_df['pnl_pct'].sum()
        pnl_prom  = res_df['pnl_pct'].mean()
        peor      = res_df['pnl_pct'].min()
        mejor     = res_df['pnl_pct'].max()

        print("=" * 60)
        print(f"REPORTE Piramide Master | {self.symbol}")
        print("=" * 60)
        print(f"Trades parciales cerrados: {total_trades}")
        print(f"Win rate:                  {win_rate:.1f}%")
        print(f"PnL acumulado (suma %):    {pnl_total:.2f}%")
        print(f"PnL promedio por cierre:   {pnl_prom:.2f}%")
        print(f"Mejor cierre:              {mejor:.2f}%")
        print(f"Peor cierre:               {peor:.2f}%")
        print(f"CSV: {self.output_file}")
        print("=" * 60)


if __name__ == "__main__":
    SimuladorPiramideMaster().ejecutar_simulacion()
