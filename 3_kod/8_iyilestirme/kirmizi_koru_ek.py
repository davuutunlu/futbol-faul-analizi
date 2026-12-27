"""Kırmızı kararı ana modelden, kart yok / sarı kararı ek veriyle eğitilmiş ikili modelden (18 Ara; ön kayıt HAFTA4_PLAN.md).

Kırmızı denen pozisyonlar ana (üç sınıflı) modelinkiyle birebir aynı: kırmızı sayısı ve kırmızı yakalama değişmez.
Kırmızı denmeyen pozisyonlarda kart yok / sarı kararını ayrı bir ikili LR verir:
  ikili_ek   : eski kart yok / sarı pozisyonları + maçı tutulan katta olmayan 927 ek pozisyon
  ikili_eski : yalnız eski pozisyonlar (teşhis)
Ölçüm her zamanki düzenek (cevre_poz_olcum.ozet).

Çalıştırma (proje klasöründe):  .../gpu_env/Scripts/python.exe 3_kod/8_iyilestirme/kirmizi_koru_ek.py
Çıktı: 5_sonuclar/tablolar/iyilestirme_kirmizi_koru_us1.csv, iyilestirme_kirmizi_koru_us075.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

KOD_KOK = Path(__file__).resolve().parents[1]
for klasor in ("5_karar", "8_iyilestirme", "ortak"):
    sys.path.insert(0, str(KOD_KOK / klasor))
import cevre_poz_olcum as cp  # noqa: E402
import ek_egitim_olcum as eo  # noqa: E402
import goruntu_olcum as gm  # noqa: E402
from veri_hazirla import TABLO_KOK, hazirla, oku  # noqa: E402

YOK, SARI, KIRMIZI = 0, 1, 2
ADAYLAR = ("ikili_ek", "ikili_eski")


def veriler():
    tablo = oku().query("kume == 'egitim'").reset_index(drop=True)
    egitim = hazirla(tablo).egitim
    ek = eo.ek_tablo()
    if set(ek["aksiyon_id"]) & set(tablo["aksiyon_id"]):
        raise SystemExit("DURDU: ek pozisyonlardan bazıları zaten eğitimde")
    birlikte = hazirla(pd.concat([tablo, ek.assign(kume="dogrulama")], ignore_index=True))
    assert np.allclose(birlikte.egitim.X, egitim.X), "eski eğitimin dönüşümü değişti"
    X_ek, y_ek, kimlik_ek = birlikte.dogrulama.X, np.asarray(birlikte.dogrulama.y), list(birlikte.dogrulama.kimlik)
    assert set(np.unique(y_ek)) <= {YOK, SARI}, np.unique(y_ek)
    m = gm.maclar()
    mac = np.array([m[a] for a in egitim.kimlik])
    mac_ek = np.array([m[a] for a in kimlik_ek])
    print(f"eski {len(mac)} (maç {len(set(mac))}), ek {len(y_ek)} (kart yok {int((y_ek == YOK).sum())}, "
          f"sarı {int((y_ek == SARI).sum())}, maçı eski eğitimde de olan {int(np.isin(mac_ek, mac).sum())})")
    return egitim.X, np.asarray(egitim.y), mac, X_ek, y_ek, mac_ek


def ikili_olasilik(X_e, y_e, X_s) -> np.ndarray:
    """P(sarı); iki sınıf eşit toplam ağırlıkta."""
    n = np.bincount(y_e, minlength=2)
    w = (len(y_e) / (2 * n))[y_e]
    return gm.lr(gm.LR_C).fit(X_e, y_e, sample_weight=w / w.mean()).predict_proba(X_s)[:, 1]


def kararlar(X, y, mac, X_ek, y_ek, mac_ek) -> tuple[dict, dict]:
    P = {"iskelet": np.full((gm.TEKRAR, len(y), 3), np.nan)}
    K = {a: np.zeros((gm.TEKRAR, len(y)), int) for a in ADAYLAR}
    sari_olasilik = {a: np.full((gm.TEKRAR, len(y)), np.nan) for a in ADAYLAR}
    for r in range(gm.TEKRAR):
        for e, s in StratifiedGroupKFold(gm.KAT, shuffle=True, random_state=r).split(X, y, mac):
            P["iskelet"][r, s] = gm.lr(gm.LR_C).fit(X[e], y[e], sample_weight=gm.agirlik(y[e], y[e])).predict_proba(X[s])
            eski = e[y[e] != KIRMIZI]
            ek_tut = ~np.isin(mac_ek, mac[s])
            egitimler = {"ikili_eski": (X[eski], y[eski]),
                         "ikili_ek": (np.vstack([X[eski], X_ek[ek_tut]]), np.concatenate([y[eski], y_ek[ek_tut]]))}
            for ad, (X_e, y_e) in egitimler.items():
                sari_olasilik[ad][r, s] = ikili_olasilik(X_e, y_e, X[s])
    taban = P["iskelet"].argmax(-1)
    for ad in ADAYLAR:
        K[ad] = np.where(taban == KIRMIZI, KIRMIZI, (sari_olasilik[ad] >= 0.5).astype(int))
    return P, K


def kararlari_olasiliga(K: np.ndarray) -> np.ndarray:
    """cp.ozet'in kırmızı eşitlemesi kırmızı kümesini değiştirmesin diye kararlar keskin olasılığa çevrilir."""
    return np.eye(3)[K] * 0.98 + 0.01


def olc(us: float, X, y, mac, X_ek, y_ek, mac_ek) -> pd.DataFrame:
    gm.US = us
    P, K = kararlar(X, y, mac, X_ek, y_ek, mac_ek)
    taban = P["iskelet"].argmax(-1)
    for ad in ADAYLAR:
        assert np.array_equal(K[ad] == KIRMIZI, taban == KIRMIZI)
        P[ad] = kararlari_olasiliga(K[ad])
    t = cp.ozet(P, y, mac)
    print(f"\nağırlık üssü {us}: ölçüm {len(y)}; kırmızı tahmin sayısı (tekrar ortalaması) {(taban == KIRMIZI).sum(1).mean():.0f}")
    print(t[~t.sistem.str.contains("esitlenmemis")].to_string(index=False))
    gercek_yok_sari = y != KIRMIZI
    for ad, karar in (("iskelet", taban), *K.items()):
        kirmizi_degil = (karar != KIRMIZI) & gercek_yok_sari
        print(f"  teşhis {ad}: gerçekte kırmızı olmayan ve kırmızı denmeyen pozisyonlarda kart yok / sarı doğruluğu "
              f"{(karar[kirmizi_degil] == np.broadcast_to(y, karar.shape)[kirmizi_degil]).mean():.3f}")
    return t


def main() -> None:
    veri = veriler()
    for us, dosya in ((1.0, "iyilestirme_kirmizi_koru_us1.csv"), (0.75, "iyilestirme_kirmizi_koru_us075.csv")):
        olc(us, *veri).to_csv(TABLO_KOK / dosya, index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
