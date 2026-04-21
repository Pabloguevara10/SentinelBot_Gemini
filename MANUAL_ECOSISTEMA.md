# ECOSISTEMA EVOLUTIVO BOT — Manual de Operaciones
**Directorio de trabajo:** `C:\Users\Santi\Downloads\pablo\ecosistema_evolutivo_bot_2`

---

## ARRANQUE RAPIDO

```powershell
cd C:\Users\Santi\Downloads\pablo\ecosistema_evolutivo_bot_2
python -X utf8 arrancar_ecosistema.py
```

---

## INDICE

1. [Script de Despliegue](#1-script-de-despliegue)
2. [T2 — Servidor IA](#2-t2--servidor-ia)
3. [T3 — Bot Principal](#3-t3--bot-principal)
4. [T4 — Diagnostico del Sistema](#4-t4--diagnostico-del-sistema)
5. [T7 — Monitor Pasivo de Gestion](#5-t7--monitor-pasivo-de-gestion)
6. [T1 — Entrenador Offline (Base)](#6-t1--entrenador-offline-base)
7. [T5 — Entrenador Elliott](#7-t5--entrenador-elliott)
8. [T6A — Entrenador Cazador](#8-t6a--entrenador-cazador)
9. [T6B — Entrenador Gestion de Posicion](#9-t6b--entrenador-gestion-de-posicion)
10. [Etiquetador Retrospectivo (Fase 2)](#10-etiquetador-retrospectivo-fase-2)
11. [Gestor de Ordenes Testnet](#11-gestor-de-ordenes-testnet)
12. [Barrida Forense](#12-barrida-forense)
13. [Limpiador de Ordenes Duplicadas](#13-limpiador-de-ordenes-duplicadas)
14. [Promover Checkpoint](#14-promover-checkpoint)
15. [Estructura de Archivos](#15-estructura-de-archivos)
16. [Flujo Semanal Recomendado](#16-flujo-semanal-recomendado)

---

## 1. Script de Despliegue

Abre todos los terminales en la secuencia y tiempos correctos.
Detecta automaticamente si es fin de semana para activar entrenadores.

```powershell
cd C:\Users\Santi\Downloads\pablo\ecosistema_evolutivo_bot_2

# Arranque completo (dia de semana: T2+T3+T7+T4 / fin de semana: +T1+T5+T6A+T6B)
python -X utf8 arrancar_ecosistema.py

# Solo el bot operativo (T2 + T3 + T7)
python -X utf8 arrancar_ecosistema.py --solo-bot

# Abrir entrenadores aunque sea dia de semana
python -X utf8 arrancar_ecosistema.py --forzar-entrenamiento

# Ver el plan sin abrir nada
python -X utf8 arrancar_ecosistema.py --dry-run

# Modo daemon: espera automaticamente al sabado y lanza entrenadores
python -X utf8 arrancar_ecosistema.py --scheduler

# Cambiar simbolo (default: AAVEUSDT)
python -X utf8 arrancar_ecosistema.py --symbol BTCUSDT

# Cambiar pasos de entrenamiento (default: 200000)
python -X utf8 arrancar_ecosistema.py --pasos 500000
```

**Secuencia de apertura:**
| Orden | Terminal | Espera post-apertura | Funcion |
|-------|----------|---------------------|---------|
| 1 | T2 Servidor IA | 8 segundos | Carga el modelo PPO |
| 2 | T3 Bot Principal | 5 segundos | Conecta a Binance y arranca |
| 3 | T7 Monitor Pasivo | 3 segundos | Observa posiciones abiertas |
| 4 | T4 Diagnostico | — | Monitorea todo el sistema |

---

## 2. T2 — Servidor IA

Servidor FastAPI que expone el modelo PPO via REST en `http://127.0.0.1:8080`.
El bot consume este servidor para obtener decisiones de la IA.

```powershell
cd C:\Users\Santi\Downloads\pablo\ecosistema_evolutivo_bot_2
python -X utf8 -m ia_local.inference.model_server
```

**Endpoints disponibles:**

| Metodo | URL | Descripcion |
|--------|-----|-------------|
| POST | `http://127.0.0.1:8080/predecir` | Inferencia del modelo |
| GET  | `http://127.0.0.1:8080/estado` | Estado del servidor y modelo cargado |
| GET  | `http://127.0.0.1:8080/metricas` | Metricas del online trainer |
| POST | `http://127.0.0.1:8080/experiencia` | Enviar experiencia para fine-tuning |

**Modelos que carga (en orden de prioridad):**
1. `ia_local/inference/modelo_produccion.onnx` — mas rapido (<3ms)
2. `ia_local/inference/modelo_produccion.zip` — fallback PyTorch
3. Modo sin modelo — acciones aleatorias

---

## 3. T3 — Bot Principal

Nucleo del ecosistema. Ejecuta el ciclo completo: analisis, senales, ejecucion, control de riesgo.

```powershell
cd C:\Users\Santi\Downloads\pablo\ecosistema_evolutivo_bot_2
python -X utf8 main_orquestador.py
```

**No acepta argumentos.** Configuracion interna: `symbol = "AAVEUSDT"`.

**Modulos que ejecuta en paralelo:**
- `dep_analisis/` — Analisis tecnico y senales MTF
- `dep_ejecucion/` — Colocacion y gestion de ordenes
- `dep_control/` — Trailing stop, breakeven, blindaje
- `dep_salud/` — Logs, alertas, monitoreo de recursos
- `ia_local/training/online_trainer.py` — Aprendizaje continuo (hilo de fondo)

---

## 4. T4 — Diagnostico del Sistema

Panel de salud en tiempo real. Verifica T1, T2 y T3 desde un solo lugar.

```powershell
cd C:\Users\Santi\Downloads\pablo\ecosistema_evolutivo_bot_2

# Lectura unica
python -X utf8 diagnostico_sistema.py

# Modo watch (refresca automaticamente)
python -X utf8 diagnostico_sistema.py --watch

# Intervalo personalizado (default: 10 segundos)
python -X utf8 diagnostico_sistema.py --watch --intervalo 5
```

**Que verifica:**
- Estado de T2 (si el servidor responde en :8080)
- Checkpoints disponibles en `ia_local/inference/checkpoints/`
- Si existe `modelo_produccion.zip` y su fecha
- Errores recientes en los logs de T3
- Aviso cuando hay un checkpoint mas nuevo que el modelo activo

---

## 5. T7 — Monitor Pasivo de Gestion

Observa posiciones abiertas en segundo plano. Graba snapshots cada 15s en la DB de aprendizaje.
No coloca ordenes. No modifica nada. Alimenta las Fases 2 y 3 del sistema de gestion IA.

```powershell
cd C:\Users\Santi\Downloads\pablo\ecosistema_evolutivo_bot_2

# Monitoreo normal (AAVEUSDT, cada 15 segundos)
python -X utf8 monitor_gestion_standalone.py

# Simbolo personalizado
python -X utf8 monitor_gestion_standalone.py --symbol BTCUSDT

# Intervalo personalizado
python -X utf8 monitor_gestion_standalone.py --intervalo 30

# Ver resumen de la DB y salir
python -X utf8 monitor_gestion_standalone.py --estado

# Ver resumen de otro mes
python -X utf8 monitor_gestion_standalone.py --estado --symbol AAVEUSDT
```

**Donde guarda los datos:**
`registro/gestion_YYYY_MM.db` — SQLite con tablas `gestion_sesiones` y `gestion_snapshots`

---

## 6. T1 — Entrenador Offline (Base)

Entrena el modelo PPO principal desde cero con datos historicos.
Genera `modelo_produccion.zip` y lo exporta a ONNX.
**Solo recomendado en fin de semana** (tarda 2-6 horas).

```powershell
cd C:\Users\Santi\Downloads\pablo\ecosistema_evolutivo_bot_2

# Entrenamiento estandar
python -X utf8 -m ia_local.training.offline_trainer --pasos 200000

# Mas pasos (mayor calidad, mas tiempo)
python -X utf8 -m ia_local.training.offline_trainer --pasos 500000

# Entornos paralelos (mas rapido si hay suficiente RAM)
python -X utf8 -m ia_local.training.offline_trainer --pasos 200000 --envs 4

# Solo ultimos 6 meses de datos
python -X utf8 -m ia_local.training.offline_trainer --pasos 200000 --meses 6

# Simbolo diferente
python -X utf8 -m ia_local.training.offline_trainer --symbol BTCUSDT --pasos 200000
```

**Output:**
- `ia_local/inference/modelo_produccion.zip`
- `ia_local/inference/modelo_produccion.onnx`
- Checkpoints en `ia_local/inference/checkpoints/`

**Nota:** Reiniciar T2 despues para que cargue el nuevo modelo.

---

## 7. T5 — Entrenador Elliott

Entrena un agente especializado en entradas de la estrategia Elliott Wave.
Genera `modelo_elliott.zip` — nunca sobreescribe `modelo_produccion.zip`.

```powershell
cd C:\Users\Santi\Downloads\pablo\ecosistema_evolutivo_bot_2

python -X utf8 -m ia_local.training.entrenador_elliott --pasos 200000

python -X utf8 -m ia_local.training.entrenador_elliott --symbol AAVEUSDT --pasos 300000 --envs 2
```

**Output:** `ia_local/inference/modelo_elliott.zip`

---

## 8. T6A — Entrenador Cazador

Entrena un agente especializado en entradas de Bollinger Band Pyramid.
Genera `modelo_cazador.zip` — nunca sobreescribe `modelo_produccion.zip`.

```powershell
cd C:\Users\Santi\Downloads\pablo\ecosistema_evolutivo_bot_2

python -X utf8 -m ia_local.training.entrenador_cazador --pasos 200000

python -X utf8 -m ia_local.training.entrenador_cazador --symbol AAVEUSDT --pasos 300000
```

**Output:** `ia_local/inference/modelo_cazador.zip`

---

## 9. T6B — Entrenador Gestion de Posicion

Entrena el agente de gestion de posiciones abiertas (Fase 3).
Requiere datos acumulados por T7 y etiquetados por el Etiquetador (Fase 2).
Genera `modelo_gestion.zip`.

```powershell
cd C:\Users\Santi\Downloads\pablo\ecosistema_evolutivo_bot_2

# Entrenamiento con todos los datos disponibles (auto-detecta DBs en /registro/)
python -X utf8 dep_gestion_posicion/entrenador_gestion.py --pasos 50000

# DB especifica
python -X utf8 dep_gestion_posicion/entrenador_gestion.py --db registro/gestion_2026_04.db --pasos 100000

# Multiples DBs (varios meses)
python -X utf8 dep_gestion_posicion/entrenador_gestion.py --db registro/gestion_2026_03.db registro/gestion_2026_04.db

# Solo validar modelo existente sin reentrenar
python -X utf8 dep_gestion_posicion/entrenador_gestion.py --solo-validar

# Guardar aunque no alcance los umbrales
python -X utf8 dep_gestion_posicion/entrenador_gestion.py --forzar-guardado
```

**Requisitos:**
- Sesiones cerradas en `registro/gestion_YYYY_MM.db` (T7 debe haber corrido)
- Sesiones etiquetadas (Etiquetador Retrospectivo debe haber corrido)
- Minimo 10 sesiones de entrenamiento

**Output:** `ia_local/inference/modelo_gestion.zip`

---

## 10. Etiquetador Retrospectivo (Fase 2)

Analiza sesiones cerradas y determina cual hubiera sido la accion optima en cada momento.
Escribe `accion_optima` y `reward_retrospectivo` en la DB — entrenamiento de T6B.
Ejecutar periodicamente (por ejemplo, cada semana).

```powershell
cd C:\Users\Santi\Downloads\pablo\ecosistema_evolutivo_bot_2

# Etiquetar todo lo pendiente (auto-detecta DB del mes actual)
python -X utf8 dep_gestion_posicion/etiquetador_retrospectivo.py

# Ver estadisticas sin escribir
python -X utf8 dep_gestion_posicion/etiquetador_retrospectivo.py --stats

# Dry-run: calcular sin modificar DB
python -X utf8 dep_gestion_posicion/etiquetador_retrospectivo.py --dry-run

# DB especifica
python -X utf8 dep_gestion_posicion/etiquetador_retrospectivo.py --db registro/gestion_2026_04.db

# Etiquetar una sesion especifica por ID
python -X utf8 dep_gestion_posicion/etiquetador_retrospectivo.py --sesion 5
```

**Acciones que puede asignar:**

| Accion | Condicion | Reward |
|--------|-----------|--------|
| `HOLD` | Hay upside >= 0.30% por delante | upside disponible |
| `BE_CONSERVADOR` | PnL >= 0.25%, sin BE activo | pnl * 0.20 |
| `BE_AGRESIVO` | PnL >= 0.40%, sin BE activo | pnl * 0.40 |
| `TRAILING` | PnL >= 0.70% o pasado el pico | pnl actual |
| `REDUCIR` | PnL >= 1.40% | pnl * 0.50 |

---

## 11. Gestor de Ordenes Testnet

Herramienta interactiva para ver y cancelar ordenes en Testnet (incluyendo ordenes condicionales algo).

```powershell
cd C:\Users\Santi\Downloads\pablo\ecosistema_evolutivo_bot_2
python -X utf8 gestor_ordenes_testnet.py
```

**Comandos disponibles dentro del gestor:**

```
l                  Listar todas las ordenes abiertas (regulares + condicionales)
l AAVE             Listar ordenes del simbolo AAVEUSDT
l pos              Listar posiciones abiertas
d <ID>             Cancelar orden por ID
d <ID1> <ID2>      Cancelar multiples ordenes
D AAVEUSDT         Cancelar TODAS las ordenes de un simbolo (pide confirmacion)
DD                 Cancelar ABSOLUTAMENTE TODAS (doble confirmacion)
q                  Salir
```

**Nota:** Detecta y cancela tanto ordenes regulares como ordenes condicionales (STOP_MARKET/TAKE_PROFIT_MARKET via API Algo Orders).

---

## 12. Barrida Forense

Escaneo completo de todas las ordenes abiertas en multiples simbolos. Util para detectar ordenes huerfanas.

```powershell
cd C:\Users\Santi\Downloads\pablo\ecosistema_evolutivo_bot_2

# Escaneo de todos los simbolos configurados
python -X utf8 barrida_forense.py
```

---

## 13. Limpiador de Ordenes Duplicadas

Detecta y limpia ordenes SL/TP duplicadas de un simbolo especifico.

```powershell
cd C:\Users\Santi\Downloads\pablo\ecosistema_evolutivo_bot_2

# Ver que eliminaria sin hacer nada
python -X utf8 limpiar_ordenes_duplicadas.py --symbol AAVEUSDT --dry-run

# Ejecutar limpieza real
python -X utf8 limpiar_ordenes_duplicadas.py --symbol AAVEUSDT
```

---

## 14. Promover Checkpoint

Copia manualmente un checkpoint especifico a `modelo_produccion.zip`.
Util cuando el entrenamiento automatico no supero los umbrales pero quieres
probar un checkpoint especifico.

```powershell
cd C:\Users\Santi\Downloads\pablo\ecosistema_evolutivo_bot_2

# Promover el checkpoint mas reciente
python promover_checkpoint.py

# Promover un checkpoint especifico por numero de pasos
python promover_checkpoint.py --steps 150000
```

**Despues de promover:** reiniciar T2 para que cargue el nuevo modelo.

---

## 15. Estructura de Archivos

```
ecosistema_evolutivo_bot_2/
│
├── arrancar_ecosistema.py          LANZADOR principal del ecosistema
├── main_orquestador.py             T3  Bot principal
├── monitor_gestion_standalone.py   T7  Monitor pasivo de posiciones
├── diagnostico_sistema.py          T4  Panel de salud
├── gestor_ordenes_testnet.py            Gestor interactivo de ordenes
├── barrida_forense.py                   Escaneo forense de ordenes
├── limpiar_ordenes_duplicadas.py        Limpiador de duplicadas
├── promover_checkpoint.py               Promotor manual de checkpoints
│
├── dep_gestion_posicion/           MODULO DE GESTION INTELIGENTE (nuevo)
│   ├── schema_gestion.sql          Esquema de la DB de aprendizaje
│   ├── gestor_snapshots.py         Gestor SQLite de sesiones y snapshots
│   ├── monitor_pasivo.py           Hilo observador (usado por T7)
│   ├── etiquetador_retrospectivo.py  Fase 2: labeling de datos
│   ├── gestor_posicion_env.py      Fase 3: entorno Gymnasium PPO
│   └── entrenador_gestion.py       T6B Entrenador PPO de gestion
│
├── ia_local/                       SISTEMA DE IA LOCAL
│   ├── config.py                   Configuracion global (simbolo, features, hiperparams)
│   ├── requirements.txt            Dependencias Python (pip install -r ia_local/requirements.txt)
│   ├── inference/
│   │   ├── model_server.py         T2  Servidor IA FastAPI
│   │   ├── modelo_produccion.zip   Modelo activo (PPO completo)
│   │   ├── modelo_produccion.onnx  Version ONNX (mas rapida)
│   │   ├── modelo_elliott.zip      Modelo especialista Elliott
│   │   ├── modelo_cazador.zip      Modelo especialista Cazador
│   │   ├── modelo_gestion.zip      Modelo de gestion de posicion
│   │   └── checkpoints/            Checkpoints intermedios del entrenamiento
│   ├── training/
│   │   ├── offline_trainer.py      T1  Entrenador base
│   │   ├── entrenador_elliott.py   T5  Entrenador Elliott
│   │   ├── entrenador_cazador.py   T6A Entrenador Cazador
│   │   └── online_trainer.py       Aprendizaje continuo (hilo interno de T2)
│   └── environment/
│       └── trading_env.py          Entorno Gymnasium para entrenamiento
│
├── dep_herramientas/
│   ├── binance_ordenes_helper.py   Helper centralizado para ordenes algo/regulares
│   ├── calculadoras_indicadores.py Indicadores tecnicos (RSI, MACD, ATR, BB...)
│   └── notificador_telegram.py     Alertas Telegram
│
├── dep_ejecucion/                  Ejecucion de ordenes en Binance
├── dep_control/                    Control de riesgo (trailing, BE, blindaje)
├── dep_analisis/                   Analisis tecnico y senales
├── dep_salud/                      Monitoreo de salud del sistema
├── dep_registro/                   Registro SQLite de posiciones
├── dep_desarrollo/                 Backtesting y certificacion
├── ecosistema_v2/                  Modulos avanzados (Kelly, Bootstrap MC, Calmar)
├── simuladores/                    Simuladores de estrategias para entrenamiento
│
├── registro/                       Bases de datos SQLite (runtime)
│   ├── posiciones_YYYY_MM.db       Posiciones abiertas/cerradas
│   └── gestion_YYYY_MM.db          Sesiones y snapshots de T7
│
├── logs/                           Archivos de log del bot
├── data_historica/                 CSVs OHLCV por simbolo (para entrenamiento)
└── .env                            Credenciales Binance (NO versionar)
```

---

## 16. Flujo Semanal Recomendado

### Lunes a Viernes (operacion)

```powershell
# 1. Arrancar el ecosistema (abre T2, T3, T7, T4)
python -X utf8 arrancar_ecosistema.py

# 2. Si necesitas revisar ordenes huerfanas
python -X utf8 gestor_ordenes_testnet.py

# 3. Verificar salud en cualquier momento
python -X utf8 diagnostico_sistema.py --watch
```

### Sabado (entrenamiento y aprendizaje)

```powershell
# 1. El lanzador lo detecta automaticamente y abre T1, T5, T6A, T6B
python -X utf8 arrancar_ecosistema.py

# 2. O activar solo el entrenamiento sin el bot
python -X utf8 arrancar_ecosistema.py --forzar-entrenamiento --solo-bot

# 3. Etiquetar sesiones acumuladas por T7 durante la semana
python -X utf8 dep_gestion_posicion/etiquetador_retrospectivo.py

# 4. Ver estadisticas de etiquetado
python -X utf8 dep_gestion_posicion/etiquetador_retrospectivo.py --stats

# 5. Entrenar el modelo de gestion (si hay suficientes sesiones etiquetadas)
python -X utf8 dep_gestion_posicion/entrenador_gestion.py --pasos 50000

# 6. Promover el mejor checkpoint si el entrenamiento no lo hizo auto
python promover_checkpoint.py --steps 200000
```

### Despues de cada entrenamiento

```powershell
# Reiniciar T2 para cargar el nuevo modelo
# (cerrar la terminal T2 y volver a abrir)
python -X utf8 -m ia_local.inference.model_server

# Verificar que cargo correctamente
python -X utf8 diagnostico_sistema.py
```

---

## VARIABLES DE ENTORNO (.env)

```
BINANCE_API_KEY=...
BINANCE_API_SECRET=...
TELEGRAM_BOT_TOKEN=...
TELEGRAM_CHAT_ID=...
```

---

## INSTALACION DE DEPENDENCIAS IA

```powershell
cd C:\Users\Santi\Downloads\pablo\ecosistema_evolutivo_bot_2
pip install -r ia_local/requirements.txt
```

---

*Generado: 2026-04-17*
