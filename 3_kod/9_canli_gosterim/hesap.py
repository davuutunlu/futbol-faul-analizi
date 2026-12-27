"""Canlı gösterimin hesapları: tek pozisyon, kareler diskten okunur, gerisi o anda hesaplanır.

Yeni yöntem YOK: her adım projenin kendi fonksiyonunu çağırır (saha_maskesi, oyuncu_bolgeleri, kisileri_bul,
pozisyon_iskeletleri, adaylari_izle, ozellik_cikar, lojistik regresyon). Kayıtlı iskelet ve ölçüm dosyaları
girdi olarak kullanılmaz ve hiçbirine yazılmaz; kayıtlı ölçümler yalnız `kayitla_karsilastir` içinde okunur.

Her adım ilk istendiğinde bir kez hesaplanır, süresi `sureler` sözlüğüne yazılır.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from functools import cached_property, wraps
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

KOD_KOK = Path(__file__).resolve().parents[1]
for _klasor in ("2_on_isleme", "3_oyuncu_tespiti", "4_vucut_noktalari", "5_karar"):
    sys.path.insert(0, str(KOD_KOK / _klasor))
import yolo_poz  # noqa: E402
from dogruluk_olc import haar_kutulari, haar_yukle  # noqa: E402
from faul_bolgesi_denemesi import TEMAS_KARESI, VERI_KOK, model_hazirla, temas_kareleri  # noqa: E402
from gerekce import Neden, etkiler, kural_nedeni, nedenleri_bul  # noqa: E402
from kart_onerisi import model_ve_veri  # noqa: E402
from kural_karar import SARI, kural_tahmin, uzman_esikler  # noqa: E402
from on_isleme import clahe_uygula, gauss_filtre, histogram_esitle, saha_maskesi, uyarlamali_gama  # noqa: E402
from oyuncu_bolgeleri import oyuncu_bolgeleri, zamansal_degisim  # noqa: E402
from ozellikler import OZELLIKLER, adaylari_izle, kareleri_oku, ozellik_cikar  # noqa: E402
from saha_cizgileri import oyuncu_kutu_maskesi, saha_cizgileri  # noqa: E402
from tum_pozisyonlar import aday_ikililer, pozisyon_iskeletleri  # noqa: E402
from veri_hazirla import SINIFLAR, SUREKLI, hazirla  # noqa: E402

HAAR_MODELI = "haar_upperbody"       # dört Haar denemesinin en iyisi (dogruluk_ozet.csv)
UZMAN_KURALLAR = frozenset({"K", "B", "S"})
OLCUM_TOLERANSI = 0.002              # tablo 3 ondalığa yuvarlanmış; bundan küçük fark yuvarlamadır


@dataclass(frozen=True)
class Araclar:
    """Bir kez yüklenen modeller ve karar verisi."""
    yolo: object
    poz_modeli: object
    haar: object
    veri: object
    lr: object


@dataclass(frozen=True)
class Karar:
    olasilik: np.ndarray             # SINIFLAR sırasıyla
    oneri: str
    kural: str                       # uzman kuralın kartı
    kural_nedeni: str
    nedenler: list[Neden]            # kararı en çok destekleyenler
    karsi: Neden | None              # karara karşı en güçlü ölçüm


def araclari_yukle() -> Araclar:
    """YOLO, Haar ve yalnız eğitim kümesiyle kurulan lojistik regresyon (tahminleri kayıtla aynı değilse durur)."""
    veri, lr = model_ve_veri()
    yolo = yolo_poz.model_yukle()
    poz_modeli, _ = model_hazirla("yolo", yolo)
    return Araclar(yolo, poz_modeli, haar_yukle()[HAAR_MODELI], veri, lr)


def sureli(islev):
    @wraps(islev)
    def sarili(self):
        bas = time.perf_counter()
        sonuc = islev(self)
        self.sureler[islev.__name__] = time.perf_counter() - bas
        return sonuc
    return cached_property(sarili)


class CanliPozisyon:
    """Tek pozisyonun adım adım canlı sonucu."""

    def __init__(self, araclar: Araclar, aksiyon_id: str):
        self.araclar, self.aksiyon_id = araclar, aksiyon_id
        self.sureler: dict[str, float] = {}
        self.kareler = kareleri_oku(aksiyon_id)
        if TEMAS_KARESI not in self.kareler:
            raise FileNotFoundError(f"{aksiyon_id}: temas karesi (kare_{TEMAS_KARESI:03d}.jpg) bulunamadı")
        self.kare = self.kareler[TEMAS_KARESI]

    # Klasik görüntü işleme adımları
    @sureli
    def saha(self):
        return saha_maskesi(self.kare)

    @sureli
    def on_islemeler(self) -> dict[str, np.ndarray]:
        gamali, gama = uyarlamali_gama(self.kare, self.saha.saha_bolgesi)
        return {"Ham kare": self.kare, "Histogram eşitleme": histogram_esitle(self.kare),
                "CLAHE": clahe_uygula(self.kare), f"Uyarlamalı gama (γ = {gama:.2f})".replace(".", ","): gamali}

    @sureli
    def oyuncular(self):
        gri = [cv2.cvtColor(k, cv2.COLOR_BGR2GRAY) for k in self.kareler.values()]
        return oyuncu_bolgeleri(self.kare, self.saha, zamansal_degisim(gri))

    @sureli
    def cizgiler(self):
        haric = oyuncu_kutu_maskesi(self.kare.shape[:2], self.oyuncular.kutular)
        return saha_cizgileri(self.kare, self.saha.saha_bolgesi, haric)

    @cached_property
    def gauss(self) -> np.ndarray:
        return gauss_filtre(self.kare)

    @sureli
    def haar_kutular(self):
        return haar_kutulari(self.araclar.haar, self.kare)

    # Ana akış
    @sureli
    def kisiler(self):
        return yolo_poz.kisileri_bul(self.araclar.yolo, self.kare)

    @sureli
    def iskeletler(self) -> tuple[list, list, list[int]]:
        """(bakılan pencereler, iskeletler, her iskeletin kare numarası)"""
        pencereler, tum = pozisyon_iskeletleri(self.araclar.poz_modeli, self.araclar.yolo,
                                               temas_kareleri(self.aksiyon_id))
        return pencereler, [p for _, p in tum], [n for n, _ in tum]

    @cached_property
    def adaylar(self) -> list[tuple[int, int]]:
        _, pozlar, kare_no = self.iskeletler
        h, w = self.kare.shape[:2]
        bulunan = [a[:2] for a in aday_ikililer(pozlar, kare_no, w, h)]
        if not bulunan:
            raise ValueError(f"{self.aksiyon_id}: aynı karede iki oyuncu bulunamadı")
        return bulunan

    @sureli
    def izler(self):
        """[(puan, aday sırası, 1. oyuncunun izi, 2. oyuncunun izi)], en iyi aday başta."""
        _, pozlar, kare_no = self.iskeletler
        return adaylari_izle(self.araclar.poz_modeli, self.kareler, pozlar, kare_no, self.adaylar)

    @cached_property
    def secilen(self) -> int:
        return self.izler[0][1]

    @cached_property
    def ikili(self) -> tuple[np.ndarray, np.ndarray]:
        _, pozlar, _ = self.iskeletler
        i, j = self.adaylar[self.secilen]
        return pozlar[i], pozlar[j]

    @cached_property
    def olcumler(self) -> dict[str, float]:
        _, _, a_iz, b_iz = self.izler[0]
        return ozellik_cikar(a_iz, b_iz)

    # Karar
    @cached_property
    def _karar_verisi(self):
        """Karar tablosunun kopyası; yalnız bu pozisyonun satırına canlı ölçümler yazılır.
        Ölçekleme eğitim kümesinden geldiği için diğer satırlar ve model değişmez."""
        ham = self.araclar.veri.ham.copy()
        satir = ham.index[ham["aksiyon_id"] == self.aksiyon_id][0]
        for ad in OZELLIKLER:
            ham.loc[satir, ad] = self.olcumler[ad]
        return hazirla(ham), ham.loc[[satir]]

    @sureli
    def karar(self) -> Karar:
        veri, satir = self._karar_verisi
        kume = veri.test if self.aksiyon_id in veri.test.kimlik else veri.dogrulama
        x = kume.X[kume.kimlik.index(self.aksiyon_id)]
        olasilik = self.araclar.lr.predict_proba(x[None])[0]
        k = int(np.argmax(olasilik))
        esik = uzman_esikler(veri.ham[veri.ham["kume"] == "egitim"])
        kural = SINIFLAR[int(kural_tahmin(satir, UZMAN_KURALLAR, SARI, esik)[0])]
        etki = etkiler(self.araclar.lr, x, veri.egitim.X.mean(axis=0), k)
        nedenler, karsi = nedenleri_bul(etki, veri.sutunlar, satir.iloc[0], self.egitim_ortalamasi)
        return Karar(olasilik, SINIFLAR[k], kural, kural_nedeni(satir.iloc[0], esik), nedenler, karsi)

    @cached_property
    def egitim_ortalamasi(self) -> pd.Series:
        """Modelin karşılaştırdığı ortalama: veri_hazirla.hazirla gibi, eksikler ortancayla doldurulduktan sonra."""
        ham = self.araclar.veri.ham
        egitim = ham.loc[ham["kume"] == "egitim", SUREKLI]
        return egitim.fillna(egitim.median()).mean()

    @property
    def hakem_karari(self) -> str:
        ham = self.araclar.veri.ham
        return ham.loc[ham["aksiyon_id"] == self.aksiyon_id, "kart"].iloc[0]

    def kayitla_karsilastir(self) -> list[str]:
        """Canlı ölçüm ve öneri, projenin kayıtlı sonucuyla aynı mı; farkların listesi (boşsa aynı)."""
        veri = self.araclar.veri
        kayit = veri.ham.set_index("aksiyon_id").loc[self.aksiyon_id]
        farklar = [f"{ad}: canlı {self.olcumler[ad]} / kayıt {kayit[ad]}" for ad in OZELLIKLER
                   if not np.isclose(float(self.olcumler[ad]), float(kayit[ad]), atol=OLCUM_TOLERANSI, equal_nan=True)]
        kume = veri.test if self.aksiyon_id in veri.test.kimlik else veri.dogrulama
        eski = SINIFLAR[int(self.araclar.lr.predict(kume.X[[kume.kimlik.index(self.aksiyon_id)]])[0])]
        if eski != self.karar.oneri:
            farklar.append(f"ÖNERİ: canlı {self.karar.oneri} / kayıt {eski}")
        return farklar

