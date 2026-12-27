"""Ek eğitim verisi kart kararını iyileştiriyor mu? (17 Ara; ön kayıt: HAFTA4_PLAN.md)

Yalnız eğitim + doğrulama, test yok. LR (C=10), sınıf ağırlığı = dengeli ağırlık ^ üs. Sistemler:
  simdiki  : eski eğitim, üs 1 (ana sistem)
  eski     : eski eğitim, üs 0,75 (karşılaştırmanın tabanı)
  ek       : eski + ek eğitim, üs 0,75 (sınanan sistem)
  ek_denge : ek ile aynı veri, ama her sınıfın toplam ağırlığı "eski"deki oranda tutulur. Yalnız teşhis: fark
             yeni örneklerin bilgisinden mi, değişen sınıf oranından mı geliyor?
Çapraz doğrulama yalnız ESKİ eğitim pozisyonlarında ölçülür; ek pozisyonlar her katta yalnız eğitime girer.
Ortanca ve ölçekleme hep eski eğitimden gelir, böylece sistemler arasında yalnız eğitim örnekleri değişir.

Çalıştırma (PowerShell, proje klasöründe; CPU):
  %USERPROFILE%/futbol_veri/gpu_env/Scripts/python.exe 3_kod/8_iyilestirme/ek_egitim_olcum.py
Çıktı: 5_sonuclar/tablolar/iyilestirme_ek_egitim.csv (özet). 1. aşama bitmeden çalışmaz (sonuca erken bakılmasın).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

KOD_KOK = Path(__file__).resolve().parents[1]
for klasor in ("5_karar", "8_iyilestirme"):
    sys.path.insert(0, str(KOD_KOK / klasor))
from tekrar_kamera_olcum import BOOTSTRAP, IZINLI_KUMELER, KARISTIRMA, LR_C, TOHUM, makro_f1  # noqa: E402
from veri_hazirla import OZELLIK_CSV, TABLO_KOK, TEMAS, hazirla  # noqa: E402

OZET_CSV = TABLO_KOK / "iyilestirme_ek_egitim.csv"
ASAMA = 1
US = 0.75
SISTEMLER = ("simdiki", "eski", "ek", "ek_denge")
TABAN = "eski"


def gecerli(tablo: pd.DataFrame) -> pd.DataFrame:
    """Faul ikilisi ölçülebilen pozisyonlar (veri_hazirla.oku ile aynı süzme)."""
    return tablo[tablo[["min_mesafe_boy"] + TEMAS].notna().all(axis=1)].reset_index(drop=True)


def ek_tablo() -> pd.DataFrame:
    import ek_egitim_verisi as ev
    istenen, biten = ev.liste().query("asama == @ASAMA")["aksiyon_id"], ev.kayitlar()
    eksik = sum(a not in biten for a in istenen)
    if eksik:
        raise SystemExit(f"DURDU: {ASAMA}. aşamada {eksik} pozisyon eksik; önce ek_egitim_verisi.py --asama {ASAMA}")
    tablo = pd.DataFrame([biten[a] for a in istenen])
    print(pd.crosstab(tablo["kart"], tablo["durum"].str.split(":").str[0]))
    return gecerli(tablo)


def sinif_agirligi(y: np.ndarray, us: float) -> np.ndarray:
    return (len(y) / (3 * np.bincount(y, minlength=3))) ** us


def ornek_agirligi(sistem: str, y_eski: np.ndarray, y_ek: np.ndarray) -> np.ndarray:
    """Eski + ek sırasıyla örnek ağırlıkları; ek veriyi kullanmayan sistemlerde ek ağırlığı 0."""
    if sistem in ("simdiki", "eski"):
        w = sinif_agirligi(y_eski, 1.0 if sistem == "simdiki" else US)
        return np.concatenate([w[y_eski], np.zeros(len(y_ek))])
    y = np.concatenate([y_eski, y_ek])
    if sistem == "ek":
        return sinif_agirligi(y, US)[y]
    # Sınıf toplamları "eski" sistemdekiyle aynı; aynı toplam daha çok örneğe bölünür.
    toplam = sinif_agirligi(y_eski, US) * np.bincount(y_eski, minlength=3)
    return (toplam / np.bincount(y, minlength=3))[y]


def tahmin(sistem: str, X_eski, y_eski, X_ek, y_ek, X) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    w = ornek_agirligi(sistem, y_eski, y_ek)
    sec = w > 0
    X_eg, y_eg = np.vstack([X_eski, X_ek])[sec], np.concatenate([y_eski, y_ek])[sec]
    return LogisticRegression(C=LR_C, max_iter=5000).fit(X_eg, y_eg, sample_weight=w[sec]).predict(X)


def dogruluk(y: np.ndarray, p: np.ndarray) -> float:
    return float((y == p).mean())


def esli_fark(olcu, y: np.ndarray, p_eski: list, p_yeni: list) -> tuple[float, float]:
    """Pozisyonlar yeniden örneklenir; farkın (karıştırmalar üzerinden ortalama) %95 aralığı."""
    rng = np.random.default_rng(TOHUM)
    farklar = []
    for _ in range(BOOTSTRAP):
        o = rng.integers(0, len(y), len(y))
        farklar.append(np.mean([olcu(y[o], b[o]) - olcu(y[o], a[o]) for a, b in zip(p_eski, p_yeni)]))
    return tuple(np.percentile(farklar, [2.5, 97.5]))


def olc(canli: pd.DataFrame, ek: pd.DataFrame) -> pd.DataFrame:
    from sklearn.model_selection import StratifiedKFold
    if set(canli["aksiyon_id"]) & set(ek["aksiyon_id"]):
        raise SystemExit("DURDU: ek pozisyonlardan bazıları zaten eğitimde ya da doğrulamada")
    veri = hazirla(canli)
    # Ek pozisyonlar eski eğitimin ortancası ve ölçeğiyle dönüştürülür: "dogrulama" yerine konup aynı işlemden geçer.
    egitim = canli[canli["kume"] == "egitim"]
    X_ek, y_ek = (lambda k: (k.X, k.y))(hazirla(pd.concat([egitim, ek.assign(kume="dogrulama")],
                                                          ignore_index=True)).dogrulama)
    X, y, Xd, yd = veri.egitim.X, veri.egitim.y, veri.dogrulama.X, veri.dogrulama.y

    cd = {ad: [] for ad in SISTEMLER}
    for tohum in range(KARISTIRMA):
        p = {ad: np.empty_like(y) for ad in SISTEMLER}
        for eg, ds in StratifiedKFold(5, shuffle=True, random_state=tohum).split(y, y):
            for ad in SISTEMLER:
                p[ad][ds] = tahmin(ad, X[eg], y[eg], X_ek, y_ek, X[ds])
        for ad in SISTEMLER:
            cd[ad].append(p[ad])
    dg = {ad: [tahmin(ad, X, y, X_ek, y_ek, Xd)] for ad in SISTEMLER}

    satirlar = []
    for ad in SISTEMLER:
        s = {"sistem": ad, "egitim_n": len(y) + (len(y_ek) if ad.startswith("ek") else 0)}
        for kume, gercek, tahminler in (("cd", y, cd), ("dg", yd, dg)):
            for olcu_adi, olcu in (("dogruluk", dogruluk), ("makro_f1", makro_f1)):
                s[f"{kume}_{olcu_adi}"] = np.mean([olcu(gercek, p) for p in tahminler[ad]])
                if ad != TABAN:
                    s[f"{kume}_{olcu_adi}_fark_alt"], s[f"{kume}_{olcu_adi}_fark_ust"] = esli_fark(
                        olcu, gercek, tahminler[TABAN], tahminler[ad])
            for sinif, sinif_adi in enumerate(("kart_yok", "sari", "kirmizi")):
                s[f"{kume}_yakalama_{sinif_adi}"] = np.mean([(p[gercek == sinif] == sinif).mean() for p in tahminler[ad]])
        satirlar.append(s)
    return pd.DataFrame(satirlar).round(4)


def main() -> None:
    canli = pd.read_csv(OZELLIK_CSV, encoding="utf-8-sig")
    canli = gecerli(canli[canli["kume"].isin(IZINLI_KUMELER)])
    ozet = olc(canli, ek_tablo())
    ozet.to_csv(OZET_CSV, index=False, encoding="utf-8")
    print(ozet.set_index("sistem").T.to_string())


if __name__ == "__main__":
    main()
