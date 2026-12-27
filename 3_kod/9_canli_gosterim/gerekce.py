"""Kart kararının nedenleri, günlük dille. Kararı değiştirmez, yalnız modelin ağırlıklarını okur.

Bir ölçümün etkisi = modelin o karta verdiği ağırlık × (bu pozisyonun değeri − eğitim ortalaması).
Birbirine bağlı ölçümler tek neden sayılır, etkileri toplanır: gövde eğimi ile düşme modelde ters yönde çalışıp
birbirini götürüyor, ayrı yazılınca kararda payı olmayan bir ölçüm baş neden gibi görünüyordu.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from kart_onerisi import PARCA_AD, deger_yazisi
from kural_karar import UZMAN_DUSME_DERECE, Esikler
from ozellikler import KARELER

EN_COK_NEDEN = 3
EN_AZ_ETKI = 0.05                    # bundan küçük etki neden sayılmaz
ETKI_ADLARI = ((0.30, "güçlü"), (0.10, "orta"), (0.0, "az"))
# Aşağıdaki sınırlar yalnız cümleyi seçer, karara girmez.
BOSLUK_BOY = 0.25                    # en yakın noktalar bundan uzaksa "temas" denmez
KALCAYA_YAKIN_BOY = -0.5             # uzman kuralın ayak yüksekliği eşiğiyle aynı
DUSME_DERECE, DIK_DERECE = 45.0, 45.0
COK_BUKUK_DIZ, DUZ_BACAK = 60.0, 150.0
AYNI_PARCA = {"bas": "kafa kafaya", "kol": "kol kola", "govde": "gövde gövdeye", "diz": "diz dize", "ayak": "ayak ayağa"}
Cumle = tuple[str, str]              # (günlük dille neden, dayandığı ölçüm)


@dataclass(frozen=True)
class Neden:
    cumle: str
    olcum: str
    etki: float

    @property
    def etki_adi(self) -> str:
        return next(ad for sinir, ad in ETKI_ADLARI if abs(self.etki) >= sinir)


# --- Cümleler: h = pozisyonun ham ölçümleri, o = eğitim ortalamaları ------------------------------------------
def _temas(h: pd.Series, _: pd.Series) -> Cumle:
    parcalar = [p for p in PARCA_AD if h[f"temas_{p}"] == 1]
    if not parcalar:
        return "Temas bölgesi ölçülemedi", "iki oyuncu temas çevresinde birlikte görülmedi"
    ikili = f"{PARCA_AD[parcalar[0]]} ile {PARCA_AD[parcalar[-1]]}"
    mesafe = f"aradaki en küçük mesafe {deger_yazisi('min_mesafe_boy', h['min_mesafe_boy'])}"
    if h["min_mesafe_boy"] > BOSLUK_BOY:
        return f"Oyuncular tam değmiyor, en yakın noktalar {ikili}", mesafe
    return f"Temas {AYNI_PARCA[parcalar[0]] if len(parcalar) == 1 else ikili + ' arasında'}", mesafe


def _mesafe(h: pd.Series, o: pd.Series) -> Cumle:
    uzak = h["min_mesafe_boy"] > o["min_mesafe_boy"]
    return ("Oyuncular arasında boşluk var" if uzak else "Oyuncular birbirine çok yakın"), _olcum("en küçük mesafe", "min_mesafe_boy", h, o)


def _ayak_yuksekligi(h: pd.Series, o: pd.Series) -> Cumle:
    v = h["max_ayak_kalca"]
    if pd.isna(v):
        return "Ayak yüksekliği ölçülemedi", "ayak ya da kalça noktası görünmedi"
    if v <= o["max_ayak_kalca"]:
        cumle = "Ayak yükseğe kalkmamış"
    elif v < KALCAYA_YAKIN_BOY:
        cumle = "Ayak ortalamadan biraz yüksekte"
    else:
        cumle = "Ayak kalça hizasına yaklaşmış" if v < 0 else "Ayak kalça hizasına kadar kalkmış"
    return cumle, _olcum("ayağın kalçaya göre yüksekliği", "max_ayak_kalca", h, o)


def _diz(h: pd.Series, o: pd.Series) -> Cumle:
    v = h["min_diz_acisi"]
    if pd.isna(v):
        return "Diz açısı ölçülemedi", "bacak noktaları görünmedi"
    if v <= o["min_diz_acisi"]:
        cumle = "Diz çok bükük" if v < COK_BUKUK_DIZ else "Diz bükük"
    else:
        cumle = "Bacak düze yakın" if v >= DUZ_BACAK else "Diz fazla bükük değil"
    return cumle, _olcum("en küçük diz açısı", "min_diz_acisi", h, o)


def _yaklasma(h: pd.Series, o: pd.Series) -> Cumle:
    v = h["max_yaklasma_hizi"]
    if pd.isna(v):
        return "Yaklaşma hızı ölçülemedi", "en yakın andan önce iki oyuncu birlikte görülmedi"
    return ("Müdahale hızlı gelmiş" if v > o["max_yaklasma_hizi"] else "Müdahale hızlı değil"), _olcum("yaklaşma hızı", "max_yaklasma_hizi", h, o)


def _ayak_hizi(h: pd.Series, o: pd.Series) -> Cumle:
    v = h["max_ayak_hizi"]
    if pd.isna(v):
        return "Ayak hızı ölçülemedi", "ayak ve kalça noktaları yeterli karede birlikte görünmedi"
    return ("Ayak hızlı savrulmuş" if v > o["max_ayak_hizi"] else "Ayak hızlı savrulmamış"), _olcum("ayak hızı", "max_ayak_hizi", h, o)


def _dusme(h: pd.Series, o: pd.Series) -> Cumle:
    egim, artis = h["max_egim"], h["egim_artisi"]
    if pd.isna(egim) or pd.isna(artis):
        return "Düşme ölçülemedi", "gövde noktaları temastan önce ya da sonra görünmedi"
    if artis >= UZMAN_DUSME_DERECE:
        cumle = "Oyuncu temastan sonra düşmüş" if artis >= DUSME_DERECE else "Oyuncu temastan sonra belirgin eğilmiş"
    else:
        cumle = "Belirgin bir düşme görünmüyor" if egim < DIK_DERECE else "Gövde eğik, ama eğim temastan sonra fazla artmamış"
    return cumle, _olcum("gövde eğimindeki artış", "egim_artisi", h, o)


def _izlenme(h: pd.Series, _: pd.Series) -> Cumle:
    kare = round(h["iz_orani"] * len(KARELER))
    kac = "hepsinde" if kare == len(KARELER) else f"{kare} tanesinde"
    return f"İki oyuncu {len(KARELER)} karenin {kac} birlikte görülmüş", "futbol kuralı değil, modelin veriden öğrendiği ipucu"


def _olcum(ad: str, sutun: str, h: pd.Series, o: pd.Series) -> str:
    return f"{ad} {deger_yazisi(sutun, h[sutun]).replace('-0°', '0°')}, eğitim ortalaması {deger_yazisi(sutun, o[sutun])}"


# Neden: (ölçüm sütunları, cümlesi). Eksiklik bayrakları kendi ölçümünün nedenine eklenir.
NEDENLER: tuple[tuple[tuple[str, ...], Callable[[pd.Series, pd.Series], Cumle]], ...] = (
    (tuple(f"temas_{p}" for p in PARCA_AD), _temas), (("min_mesafe_boy",), _mesafe), (("max_ayak_kalca",), _ayak_yuksekligi),
    (("min_diz_acisi",), _diz), (("max_yaklasma_hizi",), _yaklasma), (("max_ayak_hizi",), _ayak_hizi),
    (("max_egim", "egim_artisi"), _dusme), (("iz_orani",), _izlenme))


def etkiler(lr, x: np.ndarray, x_ort: np.ndarray, sinif: int) -> np.ndarray:
    """Her girdinin `sinif` kararına etkisi (üç kartın ortalamasına göre; artı: destekliyor)."""
    return (lr.coef_[sinif] - lr.coef_.mean(axis=0)) * (x - x_ort)


def nedenleri_bul(etki: np.ndarray, sutunlar: list[str], h: pd.Series, o: pd.Series) -> tuple[list[Neden], Neden | None]:
    """(kararı destekleyen en güçlü nedenler, karara karşı en güçlü neden)."""
    e = dict(zip(sutunlar, etki))
    hepsi = []
    for olcumler, cumle_kur in NEDENLER:
        toplam = float(sum(e.get(s, 0.0) + e.get(f"eksik_{s}", 0.0) for s in olcumler))
        cumle, olcum = cumle_kur(h, o)
        if cumle_kur is _temas and toplam > 0 and h["temas_ayak"] == 0 and e["temas_ayak"] > 0 and h["min_mesafe_boy"] <= BOSLUK_BOY:
            cumle += ", ayakla değil"          # ayak temasının olmaması bu kartı destekliyor
        hepsi.append(Neden(cumle, olcum, toplam))
    hepsi.sort(key=lambda n: -n.etki)
    karsi = hepsi[-1] if hepsi[-1].etki <= -EN_AZ_ETKI else None
    return [n for n in hepsi if n.etki >= EN_AZ_ETKI][:EN_COK_NEDEN], karsi


def kural_nedeni(h: pd.Series, esik: Esikler) -> str:
    """Uzman kuralın (kural_karar.kural_tahmin, öncelik K > B > S) hangi kuralla karar verdiği."""
    if h["max_ayak_kalca"] >= esik.ayak_kalca and h["max_ayak_hizi"] >= esik.ayak_hizi:
        return "ayak kalçaya yakın ve hızlı"
    if h["temas_bas"] == 1:
        return "temas başa gelmiş"
    if h["egim_artisi"] >= esik.egim_artisi and h["min_diz_acisi"] <= esik.diz_acisi:
        return f"gövde temastan sonra {esik.egim_artisi:.0f}°'den fazla eğilmiş, bir diz de bükük (düşme kuralı)"
    return "yüksek ve hızlı ayak, başa temas ya da düşme kuralı tutmadı"
