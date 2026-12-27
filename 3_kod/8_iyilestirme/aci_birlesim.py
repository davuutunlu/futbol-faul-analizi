"""Canlı + tekrar açısını özellik düzeyinde birleştirme (18 Ara; ön kayıt HAFTA4_PLAN.md).

en_belirgin : her ölçü iki açıdan "daha belirgin" olanla (temas herhangi bir açıda görünüyorsa var)
yan_yana    : canlı ölçülere tekrarın ölçüleri ayrı sütun olarak eklenir
Kayıtlı ozellikler_tekrar.csv kullanılır (GPU yok). Ölçüm her zamanki düzenek (cevre_poz_olcum).

Çalıştırma (proje klasöründe):  .../gpu_env/Scripts/python.exe 3_kod/8_iyilestirme/aci_birlesim.py
Çıktı: 5_sonuclar/tablolar/iyilestirme_aci_us1.csv, iyilestirme_aci_us075.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

KOD_KOK = Path(__file__).resolve().parents[1]
for klasor in ("4_vucut_noktalari", "5_karar", "8_iyilestirme", "ortak"):
    sys.path.insert(0, str(KOD_KOK / klasor))
import cevre_poz_olcum as cp  # noqa: E402
import goruntu_olcum as gm  # noqa: E402
import tekrar_kamera_olcum as tk  # noqa: E402
from veri_hazirla import TABLO_KOK, TEMAS, hazirla  # noqa: E402

EN_BUYUK = [*TEMAS, "max_ayak_kalca", "max_yaklasma_hizi", "max_ayak_hizi", "max_egim", "egim_artisi"]
EN_KUCUK = ["min_mesafe_boy", "min_diz_acisi"]
OLCULER = ["min_mesafe_boy", *TEMAS, "max_ayak_kalca", "min_diz_acisi", "max_yaklasma_hizi", "max_ayak_hizi",
           "max_egim", "egim_artisi", "iz_orani"]


def tablolar() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(canlı, en_belirgin, tekrar ham) : aynı pozisyonlar, aynı sıra; tekrar ham ölçülemeyende eksik."""
    canli, _, _ = tk.tablolari_hazirla()
    tekrar = pd.read_csv(tk.TEKRAR_CSV).set_index("aksiyon_id").reindex(canli["aksiyon_id"]).reset_index()
    kullan = tekrar[["min_mesafe_boy", *TEMAS]].notna().all(axis=1).to_numpy()
    belirgin = canli.copy()
    for ad in EN_BUYUK + EN_KUCUK:
        a, b = canli[ad].to_numpy(float), tekrar[ad].to_numpy(float)
        birlesik = np.fmax(a, b) if ad in EN_BUYUK else np.fmin(a, b)
        belirgin[ad] = np.where(kullan, birlesik, a)
    ham = tekrar[OLCULER].astype(float).where(np.repeat(kullan[:, None], len(OLCULER), axis=1), np.nan)
    print(f"tekrar ölçülebilen: {kullan.mean():.3f}")
    return canli, belirgin, ham


def olc(us: float, canli, belirgin, ham) -> pd.DataFrame:
    gm.US = us
    v_canli, v_belirgin = hazirla(canli).egitim, hazirla(belirgin).egitim
    assert list(v_canli.kimlik) == list(v_belirgin.kimlik)
    y = np.asarray(v_canli.y)
    assert np.array_equal(y, np.asarray(v_belirgin.y))
    m = gm.maclar()
    mac = np.array([m[a] for a in v_canli.kimlik])
    sira = canli.set_index("aksiyon_id").index.get_indexer(list(v_canli.kimlik))
    assert (sira >= 0).all()
    P = cp.cd_olasiliklari(v_canli.X, y, mac, {"yan_yana": ham.to_numpy(float)[sira]})
    P["en_belirgin"] = cp.cd_olasiliklari(v_belirgin.X, y, mac, {})["iskelet"]
    t = cp.ozet(P, y, mac)
    print(f"\nağırlık üssü {us}: ölçüm {len(y)}, maç {len(set(mac))}\n{t.to_string(index=False)}")
    return t


def main() -> None:
    canli, belirgin, ham = tablolar()
    for us, dosya in ((1.0, "iyilestirme_aci_us1.csv"), (0.75, "iyilestirme_aci_us075.csv")):
        olc(us, canli, belirgin, ham).to_csv(TABLO_KOK / dosya, index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
