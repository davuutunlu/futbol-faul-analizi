"""Ayrıcalıklı bilgiyle öğrenme: öğretmen → öğrenci (18 Ara; ön kayıt HAFTA4_PLAN.md).

Öğretmen (yalnız eğitimde): iskelet ölçüleri + hakemin gerçek kavramları (faul türü, vücut bölgesi, Try to play,
Touch ball, Multiple fouls) ile LR; iç ÇD ile katdışı (OOF) yumuşak kart olasılıkları üretir.
Öğrenci (test anında çalışan): yalnız iskelet ölçüleri; hedef = (1 − λ) · gerçek kart + λ · öğretmen olasılığı.
Hazır ağ yok, yeni ölçü yok, CPU. Ölçüm her zamanki düzenek (cevre_poz_olcum.ozet, kırmızı sayısı eşit).

Çalıştırma (proje klasöründe):  .../gpu_env/Scripts/python.exe 3_kod/8_iyilestirme/ogretmen_ogrenci.py
Çıktı: 5_sonuclar/tablolar/iyilestirme_ogretmen_us1.csv, iyilestirme_ogretmen_us075.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

KOD_KOK = Path(__file__).resolve().parents[1]
for klasor in ("5_karar", "8_iyilestirme", "ortak"):
    sys.path.insert(0, str(KOD_KOK / klasor))
import cevre_poz_olcum as cp  # noqa: E402
import goruntu_olcum as gm  # noqa: E402
import kavram_oracle as ko  # noqa: E402
from veri_hazirla import TABLO_KOK, hazirla, oku  # noqa: E402

OGRETMEN_C, IC_KAT, KARISTIRMA_TOHUMU = 1.0, 5, 209
SISTEMLER = {"ogretmen": (0.5, False), "ogretmen_saf": (1.0, False), "(kontrol) karisik": (0.5, True),
             "(kod kontrolu) lambda0": (0.0, False)}


def ayricalikli_bilgi(kimlikler: list[str]) -> np.ndarray:
    eylemler = json.loads((gm.go.VIDEO_KOK / "train" / "annotations.json").read_text(encoding="utf-8"))["Actions"]
    kayit = [eylemler[k.split("_")[-1]] for k in kimlikler]
    return np.hstack([ko.tek_sicak([f(a) for a in kayit]) for f in ko.ALANLAR.values()])


def tam_olasilik(model: LogisticRegression, X: np.ndarray) -> np.ndarray:
    p = np.zeros((len(X), 3))
    p[:, model.classes_] = model.predict_proba(X)
    return p


def sinif_agirligi(y: np.ndarray) -> np.ndarray:
    n = np.bincount(y, minlength=3)
    return (len(y) / (3 * np.maximum(n, 1))) ** gm.US


def ogretmen_oof(X: np.ndarray, Z: np.ndarray, y: np.ndarray, mac: np.ndarray, tohum: int) -> np.ndarray:
    P = np.full((len(y), 3), np.nan)
    for e, s in StratifiedGroupKFold(IC_KAT, shuffle=True, random_state=tohum).split(X, y, mac):
        W = np.hstack([X, cp._blok(Z, e)])
        P[s] = tam_olasilik(LogisticRegression(C=OGRETMEN_C, max_iter=5000).fit(W[e], y[e]), W[s])
    assert not np.isnan(P).any()
    return P


def ogrenci(X_e: np.ndarray, q: np.ndarray, c: np.ndarray, X_s: np.ndarray) -> np.ndarray:
    n = len(X_e)
    Xd, yd = np.vstack([X_e] * 3), np.repeat([0, 1, 2], n)
    w = np.concatenate([q[:, k] * c[k] for k in range(3)])
    w = w * (n / w.sum())
    tut = w > 0
    return gm.lr(gm.LR_C).fit(Xd[tut], yd[tut], sample_weight=w[tut]).predict_proba(X_s)


def olasiliklar(X, y, mac, Z, Z_karisik) -> tuple[dict[str, np.ndarray], float]:
    P = {a: np.full((gm.TEKRAR, len(y), 3), np.nan) for a in ["iskelet", *SISTEMLER]}
    ogretmen_dogru = []
    for r in range(gm.TEKRAR):
        for e, s in StratifiedGroupKFold(gm.KAT, shuffle=True, random_state=r).split(X, y, mac):
            P["iskelet"][r, s] = gm.lr(gm.LR_C).fit(X[e], y[e], sample_weight=gm.agirlik(y[e], y[e])).predict_proba(X[s])
            c, tek = sinif_agirligi(y[e]), np.eye(3)[y[e]]
            ogr = {k: ogretmen_oof(X[e], B[e], y[e], mac[e], r) for k, B in ((False, Z), (True, Z_karisik))}
            ogretmen_dogru.append((ogr[False].argmax(1) == y[e]).mean())
            for ad, (lam, karisik) in SISTEMLER.items():
                q = (1 - lam) * tek + lam * ogr[karisik]
                P[ad][r, s] = ogrenci(X[e], q, c, X[s])
    return P, float(np.mean(ogretmen_dogru))


def olc(us: float, X, y, mac, Z, Z_karisik):
    gm.US = us
    P, ogretmen_dogruluk = olasiliklar(X, y, mac, Z, Z_karisik)
    fark = np.abs(P["(kod kontrolu) lambda0"] - P["iskelet"]).max()
    t = cp.ozet(P, y, mac)
    print(f"\nağırlık üssü {us}: ölçüm {len(y)}, maç {len(set(mac))}; öğretmenin kendi OOF doğruluğu "
          f"(ayrıcalıklı bilgiyle, sistem değil) {ogretmen_dogruluk:.3f}; λ=0 ile taban en büyük olasılık farkı {fark:.2e}")
    print(t.to_string(index=False))
    return t


def main() -> None:
    egitim = hazirla(oku().query("kume == 'egitim'")).egitim
    X, y, kimlik = egitim.X, np.asarray(egitim.y), list(egitim.kimlik)
    m = gm.maclar()
    mac = np.array([m[a] for a in kimlik])
    Z = ayricalikli_bilgi(kimlik)
    Z_karisik = Z[np.random.default_rng(KARISTIRMA_TOHUMU).permutation(len(Z))]
    print(f"ayrıcalıklı bilgi sütunu: {Z.shape[1]}")
    for us, dosya in ((1.0, "iyilestirme_ogretmen_us1.csv"), (0.75, "iyilestirme_ogretmen_us075.csv")):
        olc(us, X, y, mac, Z, Z_karisik).to_csv(TABLO_KOK / dosya, index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
