# =============================================================================
# NOMBRE: fuente_noticias.py
# UBICACION: /dep_noticias/
# OBJETIVO: Obtiene noticias recientes de crypto desde CryptoPanic API y/o
#           feeds RSS publicos. Retorna lista normalizada de articulos.
#
# PRIORIDAD DE FUENTES:
#   1. CryptoPanic API (si CRYPTOPANIC_TOKEN esta configurado)
#   2. RSS publicos (CoinTelegraph, CoinDesk, Decrypt, Bitcoin Magazine)
#
# Sin dependencias externas mas alla de requests (ya en el proyecto).
# Parseo RSS con xml.etree.ElementTree (stdlib, sin feedparser).
# =============================================================================

import time
import requests
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
from email.utils import parsedate_to_datetime
from typing import List, Dict, Optional

from dep_noticias.config_noticias import (
    CRYPTOPANIC_API_URL, CRYPTOPANIC_TOKEN,
    FUENTES_RSS, KEYWORDS_RELEVANTES,
    VENTANA_HORAS, N_NOTICIAS_CLASIFICAR,
    HTTP_TIMEOUT_SEG,
)


# Tipo de articulo normalizado
Articulo = Dict[str, object]
# {
#   'titulo':    str
#   'texto':     str   (resumen si disponible, sino titulo repetido)
#   'fuente':    str
#   'url':       str
#   'timestamp': float  (epoch UTC)
# }


class FuenteNoticias:
    """
    Obtiene noticias crypto recientes de multiples fuentes.
    Normaliza y filtra los articulos por relevancia y ventana temporal.
    """

    def __init__(self, symbol: str = "BTC", bitacora=None):
        # Extraer la moneda base del symbol (ej: BTCUSDT → BTC)
        self.moneda = symbol.replace("USDT", "").replace("BUSD", "").upper()
        self.bitacora = bitacora
        self._session = requests.Session()
        self._session.headers.update({
            "User-Agent": "Mozilla/5.0 (compatible; CryptoBot/1.0)"
        })

    # -------------------------------------------------------------------------
    # INTERFAZ PRINCIPAL
    # -------------------------------------------------------------------------

    def obtener_noticias(self) -> List[Articulo]:
        """
        Obtiene las noticias mas recientes de todas las fuentes disponibles.
        Retorna lista ordenada por timestamp descendente (mas nueva primero),
        filtrada por ventana temporal y palabras clave.
        """
        articulos: List[Articulo] = []

        # Fuente 1: CryptoPanic API (mayor calidad, filtrada por moneda)
        if CRYPTOPANIC_TOKEN:
            try:
                cp_arts = self._obtener_cryptopanic()
                articulos.extend(cp_arts)
            except Exception as e:
                self._log(f"WARN: CryptoPanic no disponible: {e}")

        # Fuente 2: RSS publicos (siempre intentar al menos uno)
        for url in FUENTES_RSS:
            try:
                rss_arts = self._obtener_rss(url)
                articulos.extend(rss_arts)
                if len(articulos) >= N_NOTICIAS_CLASIFICAR:
                    break   # Suficientes noticias, no seguir consumiendo APIs
            except Exception as e:
                self._log(f"WARN: RSS {url[:40]}... no disponible: {e}")

        # Deduplicar por titulo (puede haber solapamiento entre fuentes)
        vistos = set()
        unicos = []
        for a in articulos:
            clave = a['titulo'][:60].lower()
            if clave not in vistos:
                vistos.add(clave)
                unicos.append(a)

        # Ordenar por timestamp descendente y limitar
        unicos.sort(key=lambda x: x['timestamp'], reverse=True)
        return unicos[:N_NOTICIAS_CLASIFICAR]

    # -------------------------------------------------------------------------
    # CRYPTOPANIC API
    # -------------------------------------------------------------------------

    def _obtener_cryptopanic(self) -> List[Articulo]:
        """Obtiene noticias de CryptoPanic API filtradas por la moneda del symbol."""
        params = {
            "auth_token": CRYPTOPANIC_TOKEN,
            "currencies": self.moneda,
            "kind":       "news",
            "public":     "true",
        }
        resp = self._session.get(
            CRYPTOPANIC_API_URL, params=params, timeout=HTTP_TIMEOUT_SEG
        )
        resp.raise_for_status()
        data = resp.json()

        articulos = []
        corte = time.time() - VENTANA_HORAS * 3600
        for item in data.get("results", []):
            try:
                ts = self._parsear_iso(item.get("published_at", ""))
                if ts < corte:
                    break
                titulo = item.get("title", "")
                url    = item.get("url", "")
                fuente = item.get("source", {}).get("title", "CryptoPanic")
                articulos.append({
                    "titulo":    titulo,
                    "texto":     titulo,  # CryptoPanic free no da cuerpo completo
                    "fuente":    fuente,
                    "url":       url,
                    "timestamp": ts,
                })
            except Exception:
                continue
        return articulos

    # -------------------------------------------------------------------------
    # RSS FEEDS
    # -------------------------------------------------------------------------

    def _obtener_rss(self, url: str) -> List[Articulo]:
        """Parsea un feed RSS y extrae articulos relevantes."""
        resp = self._session.get(url, timeout=HTTP_TIMEOUT_SEG)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)

        # Buscar el canal (RSS 2.0) o feed (Atom)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        channel = root.find("channel")

        articulos = []
        corte = time.time() - VENTANA_HORAS * 3600

        # --- RSS 2.0 ---
        if channel is not None:
            for item in channel.findall("item"):
                try:
                    titulo = (item.findtext("title") or "").strip()
                    link   = (item.findtext("link") or "").strip()
                    pub    = item.findtext("pubDate") or ""
                    desc   = item.findtext("description") or ""
                    ts     = self._parsear_rfc2822(pub)

                    if ts < corte:
                        continue
                    if not self._es_relevante(titulo + " " + desc):
                        continue

                    # Limpiar HTML del description
                    desc_limpio = self._limpiar_html(desc)[:300]

                    fuente = url.split("/")[2].replace("www.", "")
                    articulos.append({
                        "titulo":    titulo,
                        "texto":     (desc_limpio or titulo),
                        "fuente":    fuente,
                        "url":       link,
                        "timestamp": ts,
                    })
                except Exception:
                    continue

        # --- Atom feeds ---
        else:
            for entry in root.findall("atom:entry", ns):
                try:
                    titulo = (entry.findtext("atom:title", namespaces=ns) or "").strip()
                    link_el = entry.find("atom:link", ns)
                    link   = link_el.get("href", "") if link_el is not None else ""
                    pub    = entry.findtext("atom:published", namespaces=ns) or \
                             entry.findtext("atom:updated",   namespaces=ns) or ""
                    summary = entry.findtext("atom:summary", namespaces=ns) or ""
                    ts     = self._parsear_iso(pub)

                    if ts < corte:
                        continue
                    if not self._es_relevante(titulo + " " + summary):
                        continue

                    fuente = url.split("/")[2].replace("www.", "")
                    articulos.append({
                        "titulo":    titulo,
                        "texto":     (self._limpiar_html(summary)[:300] or titulo),
                        "fuente":    fuente,
                        "url":       link,
                        "timestamp": ts,
                    })
                except Exception:
                    continue

        return articulos

    # -------------------------------------------------------------------------
    # HELPERS
    # -------------------------------------------------------------------------

    def _es_relevante(self, texto: str) -> bool:
        """True si el texto contiene al menos una keyword relevante."""
        t = texto.lower()
        return any(kw in t for kw in KEYWORDS_RELEVANTES)

    def _parsear_rfc2822(self, fecha_str: str) -> float:
        """Parsea fecha RFC-2822 (formato RSS pubDate) a epoch UTC."""
        if not fecha_str:
            return time.time()
        try:
            dt = parsedate_to_datetime(fecha_str)
            return dt.timestamp()
        except Exception:
            return time.time()

    def _parsear_iso(self, fecha_str: str) -> float:
        """Parsea fecha ISO-8601 a epoch UTC."""
        if not fecha_str:
            return time.time()
        try:
            # Python 3.7+ acepta Z si se reemplaza por +00:00
            s = fecha_str.replace("Z", "+00:00")
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except Exception:
            return time.time()

    def _limpiar_html(self, html: str) -> str:
        """Elimina tags HTML basicos del texto."""
        import re
        return re.sub(r"<[^>]+>", " ", html).strip()

    def _log(self, msg: str):
        if self.bitacora:
            try:
                self.bitacora.registrar_diagnostico("FuenteNoticias", msg)
            except Exception:
                pass
        else:
            print(f"[FuenteNoticias] {msg}")
