"""Sıralı model (18 Ara; ön kayıt HAFTA4_PLAN.md): kart kararı iki adımda, aynı iskelet ölçüleriyle.

Kart yok < sarı < kırmızı sıralıdır. Düz 3 sınıflı LR kırmızı için 69 örnekle ayrı bir sınır öğrenir. Burada:
  model A: kart var mı? (bütün eğitim katı)
  model B: kart varsa kırmızı mı? (eğitim katının yalnız kartlı pozisyonları)
  olasılıklar: yok = 1 - A, sarı = A * (1 - B), kırmızı = A * B
Yeni ölçü yok, hazır ağ yok. Ayar araması yok: C = 10 ve 3 sınıflı ağırlıklar (üs 0,75) iskeletle aynı.

Düzenek goruntu_olcum.py / cevre_poz_olcum.py ile aynı: eski 492 eğitim pozisyonu, 10 x 5 ÇD maça göre gruplu (aynı
bölmeler), kırmızı tahmin sayısı iskeletinkine eşitlenir. Doğrulama ve test açılmaz.

Çalıştırma (PowerShell, proje klasöründe; CPU, ~1 dk):
  %USERPROFILE%/futbol_veri/gpu_env/Scripts/python.exe 3_kod/8_iyilestirme/sirali_model.py
Çıktı: 5_sonuclar/tablolar/iyilestirme_sirali.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

KOD_KOK = Path(__file__).resolve().parents[1]
for klasor in ("5_karar", "8_iyilestirme", "ortak"):
    sys.path.insert(0, str(KOD_KOK / klasor))
import goruntu_olcum as gm  # noqa: E402
from veri_hazirla import SINIFLAR, TABLO_KOK, hazirla, oku  # noqa: E402

YOK, SARI, KIRMIZI = 0, 1, 2
TEKRAR, KAT, BOOTSTRAP, TOHUM = gm.TEKRAR, gm.KAT, gm.BOOTSTRAP, gm.TOHUM


def sirali_olasilik(Xe: np.ndarray, ye: np.ndarray, w: np.ndarray, Xs: np.ndarray) -> np.ndarray:
    kartli = ye != YOK
    a = gm.lr(gm.LR_C).fit(Xe, kartli.astype(int), sample_weight=w).predict_proba(Xs)[:, 1]
    b = gm.lr(gm.LR_C).fit(Xe[kartli], (ye[kartli] == KIRMIZI).astype(int),
                           sample_weight=w[kartli]).predict_proba(Xs)[:, 1]
    return np.column_stack([1 - a, a * (1 - b), a * b])


def cd_olasiliklari(X: np.ndarray, y: np.ndarray, mac: np.ndarray) -> dict[str, np.ndarray]:
    P = {a: np.full((TEKRAR, len(y), 3), np.nan) for a in ("iskelet", "sirali")}
    for r in range(TEKRAR):
        for e, s in StratifiedGroupKFold(KAT, shuffle=True, random_state=r).split(X, y, mac):
            w = gm.agirlik(y[e], y[e])
            P["iskelet"][r, s] = gm.lr(gm.LR_C).fit(X[e], y[e], sample_weight=w).predict_proba(X[s])
            P["sirali"][r, s] = sirali_olasilik(X[e], y[e], w, X[s])
    assert not any(np.isnan(p).any() for p in P.values()), "eksik ÇD tahmini"
    return P


def ozet(P: dict[str, np.ndarray], y: np.ndarray, mac: np.ndarray) -> pd.DataFrame:
    taban = P["iskelet"].argmax(-1)
    adet = (taban == KIRMIZI).sum(1)
    tah = {"iskelet": taban, "sirali": gm.esit_kirmizi(P["sirali"], adet),
           "(teshis) sirali, kirmizi esitlenmemis": P["sirali"].argmax(-1)}
    rng, adlar = np.random.default_rng(TOHUM), np.unique(mac)
    yerler = [np.flatnonzero(mac == m) for m in adlar]
    secim = [np.concatenate([yerler[i] for i in rng.integers(0, len(adlar), len(adlar))]) for _ in range(BOOTSTRAP)]
    tb = (taban == y).mean(0)
    satirlar = []
    for ad, t in tah.items():
        dogru = (t == y).mean(0)
        alt, ust = np.percentile([(dogru - tb)[o].mean() for o in secim], [2.5, 97.5])
        satirlar.append({"sistem": ad, "dogruluk": dogru.mean(), "fark_alt": alt, "fark_ust": ust,
                         "makro_f1": np.mean([f1_score(y, x, average="macro") for x in t]),
                         "ort_mutlak_hata": np.abs(t - y).mean(), "kirmizi_tahmin": (t == KIRMIZI).sum(1).mean(),
                         **{f"yakalama_{s}": (t[:, y == k] == k).mean() for k, s in enumerate(SINIFLAR)}})
    return pd.DataFrame(satirlar).round(4)


def main() -> None:
    egitim = hazirla(oku().query("kume == 'egitim'")).egitim
    m = gm.maclar()
    mac = np.array([m[a] for a in egitim.kimlik])
    y = np.asarray(egitim.y)
    assert list(SINIFLAR) == ["kart_yok", "sari", "kirmizi"], SINIFLAR
    t = ozet(cd_olasiliklari(egitim.X, y, mac), y, mac)
    print(f"sınıflar {list(SINIFLAR)}, ölçüm {len(y)} ({np.bincount(y).tolist()}), maç {len(set(mac))}")
    print(t.to_string(index=False))
    t.to_csv(TABLO_KOK / "iyilestirme_sirali.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
