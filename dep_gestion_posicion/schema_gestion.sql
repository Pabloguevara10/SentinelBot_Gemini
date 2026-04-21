-- =============================================================================
-- SCHEMA: gestion_YYYY_MM.db
-- UBICACION: /registro/
-- OBJETIVO: Datos de observacion pasiva de posiciones abiertas.
--           Fuente de entrenamiento para el modelo PPO de gestion de salidas.
-- Compatible con SQLite >= 3.24
-- =============================================================================

PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;

-- =============================================================================
-- TABLA: gestion_sesiones
-- Una fila por posicion monitorizada (desde apertura hasta cierre).
-- Contiene el resumen estadistico final de cada trade.
-- =============================================================================
CREATE TABLE IF NOT EXISTS gestion_sesiones (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    id_posicion_local   INTEGER NOT NULL,   -- FK logica a posiciones_YYYY_MM.db
    symbol              TEXT NOT NULL,
    direccion           TEXT NOT NULL,      -- LONG / SHORT
    precio_entrada      REAL NOT NULL,
    cantidad            REAL NOT NULL,
    estrategia_origen   TEXT,               -- MTF / VIP / DETECTADA_BINANCE
    timestamp_apertura  TEXT NOT NULL,
    timestamp_cierre    TEXT,

    -- Metricas de resultado (se completan al cerrar)
    precio_cierre       REAL,
    pnl_pct_final       REAL,              -- % ganado/perdido sobre precio entrada
    mfe_pct             REAL,              -- Maximum Favorable Excursion (mejor PnL visto)
    mae_pct             REAL,              -- Maximum Adverse Excursion (peor PnL visto)
    eficiencia_salida   REAL,              -- pnl_final / mfe (1.0 = salida perfecta)
    duracion_segundos   INTEGER,
    n_snapshots         INTEGER DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_gs_pos_local ON gestion_sesiones(id_posicion_local);
CREATE INDEX IF NOT EXISTS idx_gs_symbol    ON gestion_sesiones(symbol);
CREATE INDEX IF NOT EXISTS idx_gs_cerrada   ON gestion_sesiones(timestamp_cierre);

-- =============================================================================
-- TABLA: gestion_snapshots
-- Una fila cada ~10s por posicion abierta. Dataset de entrenamiento del PPO.
-- Cada fila es un punto de decision: estado en T → que accion es optima.
-- =============================================================================
CREATE TABLE IF NOT EXISTS gestion_snapshots (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    id_sesion           INTEGER NOT NULL REFERENCES gestion_sesiones(id),
    id_posicion_local   INTEGER NOT NULL,
    symbol              TEXT NOT NULL,
    direccion           TEXT NOT NULL,
    timestamp           TEXT NOT NULL,

    -- Precio y PnL en este momento
    precio_actual       REAL,
    precio_entrada      REAL,
    pnl_pct             REAL,
    pnl_maximo_hasta_ahora REAL,          -- MFE acumulado hasta este snapshot
    pnl_minimo_hasta_ahora REAL,          -- MAE acumulado hasta este snapshot
    tiempo_en_trade_seg INTEGER,          -- segundos desde apertura

    -- Indicadores 1m
    rsi_1m              REAL,
    macd_hist_1m        REAL,
    atr_1m              REAL,
    atr_norm_1m         REAL,             -- ATR / precio (volatilidad relativa)
    volumen_relativo_1m REAL,             -- volumen_actual / promedio_20_periodos

    -- Indicadores 5m
    rsi_5m              REAL,
    macd_hist_5m        REAL,
    atr_5m              REAL,
    atr_norm_5m         REAL,

    -- Estado de gestion en este momento (leido de ordenes Binance)
    sl_actual           REAL,
    tp_actual           REAL,
    be_activado         INTEGER DEFAULT 0,    -- 0 / 1
    trailing_activado   INTEGER DEFAULT 0,    -- 0 / 1
    distancia_sl_pct    REAL,                 -- % distancia SL desde precio actual

    -- Etiqueta retrospectiva (se llena al cerrar la sesion por el etiquetador Fase 2)
    accion_optima       TEXT DEFAULT NULL,    -- HOLD/BE_CONSERVADOR/BE_AGRESIVO/TRAILING/REDUCIR
    reward_retrospectivo REAL DEFAULT NULL
);

CREATE INDEX IF NOT EXISTS idx_sn_sesion    ON gestion_snapshots(id_sesion);
CREATE INDEX IF NOT EXISTS idx_sn_pos_local ON gestion_snapshots(id_posicion_local);
CREATE INDEX IF NOT EXISTS idx_sn_timestamp ON gestion_snapshots(timestamp);
CREATE INDEX IF NOT EXISTS idx_sn_no_etiq   ON gestion_snapshots(accion_optima)
    WHERE accion_optima IS NULL;            -- Indice parcial: filas pendientes de etiqueta
