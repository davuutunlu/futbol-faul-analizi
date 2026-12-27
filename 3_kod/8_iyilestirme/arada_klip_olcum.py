"""Arada kalan klipler kart kararını iyileştiriyor mu? (18 Ara; ön kayıt HAFTA4_PLAN.md)

Şiddet 2 (kart yok / sarı arası) eğitim klipleri yumuşak hedefle yalnız eğitim katına girer: her klip iki kez,
bir kez "kart yok" bir kez "sarı", her biri 0,5 x o sınıfın ağırlığı (üs 0,75'li ağırlıklar eski eğitim katından).
Bu, [0,5; 0,5; 0] hedefli çapraz entropinin aynısıdır. Ölçüm yalnız eski 492 eğitim pozisyonunda.
  arada       : ana aday (yukarıdaki gibi)
  arada_denge : teşhis; her sınıfın toplam ağırlığı eski katın oranına çekilir (artış sınıf oranından mı?)
Düzenek cevre_poz_olcum.py ile aynı: 10 x 5 ÇD maça göre gruplu (aynı bölmeler), LR C=10, kırmızı sayısı eşit.
Bir klip, maçı ölçüm katında olmayan katlara girer. Ortanca ve ölçek eski eğitimden. Doğrulama ve test açılmaz.

Çalıştırma (PowerShell, proje klasöründe; CPU, ~1 dk; çıkarma bitmeden çalışmaz):
  %USERPROFILE%/futbol_veri/gpu_env/Scripts/python.exe 3_kod/8_iyilestirme/arada_klip_olcum.py
Çıktı: 5_sonuclar/tablolar/iyilestirme_arada.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

KOD_KOK = Path(__file__).resolve().parents[1]
for klasor in ("5_karar", "8_iyilestirme", "1_veri_toplama", "4_vucut_noktalari", "ortak"):
    sys.path.insert(0, str(KOD_KOK / klasor))
import arada_klip_verisi as ak  # noqa: E402
import cevre_poz_olcum as cp  # noqa: E402
import goruntu_olcum as gm  # noqa: E402
from veri_hazirla import TABLO_KOK, TEMAS, hazirla, oku  # noqa: E402

YOK, SARI = 0, 1


def arada_tablosu() -> pd.DataFrame:
    istenen, biten = ak.liste(), ak.kayitlar()
    eksik = sum(a not in biten for a in istenen)
    if eksik:
        raise SystemExit(f"DURDU: {eksik} klip çıkarılmamış; önce arada_klip_verisi.py (sonuca erken bakılmasın)")
    tablo = pd.DataFrame([biten[a] for a in istenen])
    print("Çıkarma durumu:", tablo["durum"].str.split(":").str[0].value_counts().to_dict())
    tablo = tablo[tablo["durum"] == "tamam"]
    return tablo[tablo[["min_mesafe_boy"] + TEMAS].notna().all(axis=1)].reset_index(drop=True)


def donustur(egitim_tablo: pd.DataFrame, arada: pd.DataFrame, X_eski: np.ndarray) -> np.ndarray:
    """Arada klipler eski eğitimin ortancası ve ölçeğiyle: 'dogrulama' yerine konup aynı işlemden geçer."""
    birlesik = pd.concat([egitim_tablo, arada.assign(kume="dogrulama", kart="kart_yok")], ignore_index=True)
    veri = hazirla(birlesik)
    if not np.allclose(veri.egitim.X, X_eski):
        raise SystemExit("DURDU: eski eğitim dönüşümü değişti")
    return veri.dogrulama.X


def egit_tahmin(X, y, w, Xa, wa_yok, wa_sari, Xs, denge: bool) -> np.ndarray:
    Xt = np.vstack([X, Xa, Xa])
    yt = np.concatenate([y, np.full(len(Xa), YOK), np.full(len(Xa), SARI)])
    wt = np.concatenate([w, np.full(len(Xa), wa_yok), np.full(len(Xa), wa_sari)])
    if denge:
        eski_toplam = np.bincount(y, weights=w, minlength=3)
        yeni_toplam = np.bincount(yt, weights=wt, minlength=3)
        wt = wt * (eski_toplam / yeni_toplam)[yt]
    return gm.lr(gm.LR_C).fit(Xt, yt, sample_weight=wt).predict_proba(Xs)


def cd(X, y, mac, Xa, mac_a) -> dict[str, np.ndarray]:
    P = {a: np.full((gm.TEKRAR, len(y), 3), np.nan) for a in ("iskelet", "arada", "(teshis) arada_denge")}
    for r in range(gm.TEKRAR):
        for e, s in StratifiedGroupKFold(gm.KAT, shuffle=True, random_state=r).split(X, y, mac):
            w = gm.agirlik(y[e], y[e])
            sinif_w = {k: float(w[y[e] == k][0]) for k in (YOK, SARI)}
            ek = ~np.isin(mac_a, mac[s])
            P["iskelet"][r, s] = gm.lr(gm.LR_C).fit(X[e], y[e], sample_weight=w).predict_proba(X[s])
            for ad, denge in (("arada", False), ("(teshis) arada_denge", True)):
                P[ad][r, s] = egit_tahmin(X[e], y[e], w, Xa[ek], 0.5 * sinif_w[YOK], 0.5 * sinif_w[SARI],
                                          X[s], denge)
    assert not any(np.isnan(p).any() for p in P.values()), "eksik ÇD tahmini"
    return P


def main() -> None:
    egitim_tablo = oku().query("kume == 'egitim'").reset_index(drop=True)
    egitim = hazirla(egitim_tablo).egitim
    arada = arada_tablosu()
    Xa = donustur(egitim_tablo, arada, egitim.X)
    m = gm.maclar()
    mac = np.array([m[a] for a in egitim.kimlik])
    mac_a = np.array([m[a] for a in arada["aksiyon_id"]])
    y = np.asarray(egitim.y)
    print(f"arada klip (ölçülebilen) {len(Xa)}, maçı eski eğitimde de olan {np.isin(mac_a, mac).sum()}")
    t = cp.ozet(cd(egitim.X, y, mac, Xa, mac_a), y, mac)
    print(f"ölçüm {len(y)}, maç {len(set(mac))}\n{t.to_string(index=False)}")
    t.to_csv(TABLO_KOK / "iyilestirme_arada.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
