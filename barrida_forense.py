import os
from binance.client import Client
from dotenv import load_dotenv
from dep_herramientas.binance_ordenes_helper import obtener_todas_ordenes

# Carga tus credenciales (asegúrate de que la ruta al .env sea correcta)
load_dotenv(".env")
API_KEY = os.getenv("BINANCE_API_KEY_TESTNET")
API_SECRET = os.getenv("BINANCE_API_SECRET_TESTNET")

client = Client(API_KEY, API_SECRET, testnet=True)

# Pon aquí los símbolos donde crees que hay órdenes atascadas
SIMBOLOS_SOSPECHOSOS = ["AAVEUSDT", "BTCUSDT", "ETHUSDT"]

def barrida_total():
    print("Iniciando escaneo forense de órdenes en Testnet (Modo Hedge)...\n")
    print("(Incluye ordenes regulares + condicionales/algo)\n")

    ordenes_totales = 0

    for sym in SIMBOLOS_SOSPECHOSOS:
        print(f"--- Escaneando símbolo: {sym} ---")
        try:
            ordenes = obtener_todas_ordenes(client, sym)

            if not ordenes:
                print("  > Ninguna orden abierta detectada por la API.")
            else:
                for o in ordenes:
                    ordenes_totales += 1
                    oid = o.get('orderId') or o.get('algoId')
                    tipo = o.get('type')
                    side = o.get('side')
                    pos_side = o.get('positionSide', 'N/A')
                    status = o.get('status')
                    es_algo = "ALGO" if o.get('_es_algo') else "REG"

                    print(f"  [!] ORDEN ENCONTRADA ({es_algo}):")
                    print(f"      ID:           {oid}")
                    print(f"      Tipo:         {tipo}")
                    print(f"      Lado (Side):  {side}")
                    print(f"      PosSide:      {pos_side}")
                    print(f"      Estado:       {status}")
                    print(f"      JSON Crudo:   {o}\n")

        except Exception as e:
            print(f"  [X] Error consultando {sym}: {e}\n")

    print(f"--- Fin de la barrida. Total de órdenes encontradas: {ordenes_totales} ---")

if __name__ == "__main__":
    barrida_total()