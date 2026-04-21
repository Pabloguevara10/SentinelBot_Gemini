# dep_gestion_posicion — Gestor de Posiciones Inteligente (PPO de gestion de salidas)
#
# Fase 1 [OK]: Monitor Pasivo — graba snapshots en tiempo real
#              monitor_pasivo.py, gestor_snapshots.py, schema_gestion.sql
#
# Fase 2 [OK]: Etiquetador Retrospectivo — label optimo por snapshot
#              etiquetador_retrospectivo.py
#
# Fase 3 [OK]: Entrenamiento PPO — agente MLP (128-64) sobre sesiones etiquetadas
#              gestor_posicion_env.py, entrenador_gestion.py
#              Salidas: ia_local/inference/modelo_gestion.zip + _vecnorm.pkl
#
# Fase 4 [OK]: Integracion Live — recomendaciones en tiempo real en el orquestador
#              recomendador_gestion.py
#              Integrado en: main_orquestador._aplicar_recomendacion_gestion()
#                            hilo_control_riesgo (cada 5s, tras auditar_posiciones)
#
# NO modifica ningun archivo del ecosistema de trading (solo observa y recomienda).
