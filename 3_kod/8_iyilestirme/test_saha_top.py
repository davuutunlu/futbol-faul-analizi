"""İyileştirme turu B4: "saha dışı + top" sistemi testte BİR KEZ (ikinci ve son test bakışı).

Ön kayıt: 2_planlar/HAFTA4_PLAN.md, "B4 ön kaydı (14 Ara)". Sonuç görüldükten sonra hiçbir ayar değişmez.
  --toplar  (GPU) test pozisyonlarında 063–069 topları -> futbol_veri/toplar_test.csv (NDA)
  --ozellik (GPU) aday listesi eskisinden farklı test pozisyonları yeniden hesaplanır, diğerleri ozellikler.csv'den
            -> 5_sonuclar/tablolar/ozellikler_saha_top_test.csv (NDA)
  --olc     (CPU) LR (C=10, dengeli) yalnız eğitimde (ozellikler_saha_top.csv) eğitilir, testte ölçülür; eski LR
            (ozellikler.csv, test_olc.py ile aynı) yanında. 5000 bootstrap (tohum 0), permütasyon p (5000),
            eşli bootstrap yeni − eski. -> iyilestirme_test.csv, test_tahminleri_saha_top.csv
            (test_sonuclari.csv'nin üzerine YAZILMAZ.)

Çalıştırma (PowerShell, proje klasöründe):
  & "$env:USERPROFILE\\futbol_veri\\gpu_env\\Scripts\\python.exe" 3_kod/8_iyilestirme/test_saha_top.py --toplar --ozellik
  python 3_kod/8_iyilestirme/test_saha_top.py --olc
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KOD_KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOD_KOK / "8_iyilestirme"))
sys.path.insert(0, str(KOD_KOK / "5_karar"))
import aday_degisikligi as ad  # noqa: E402
import saha_disi_elemesi as sd  # noqa: E402
import top_bulma as tb  # noqa: E402

TEST_OZ_CSV = tb.TABLO_KOK / "ozellikler_saha_top_test.csv"
OZET_CSV = tb.TABLO_KOK / "iyilestirme_test.csv"
TAHMIN_CSV = tb.TABLO_KOK / "test_tahminleri_saha_top.csv"
TEST = ("test",)


def lr_test_tahmini(tablo: pd.DataFrame):
    from sklearn.linear_model import LogisticRegression
    from veri_hazirla import TEMAS, hazirla
    ikili_yok = tablo[["min_mesafe_boy"] + TEMAS].isna().any(axis=1)   # veri_hazirla.oku ile aynı süzme
    veri = hazirla(tablo.loc[~ikili_yok].reset_index(drop=True))
    model = LogisticRegression(C=ad.LR_C, class_weight="balanced", max_iter=5000).fit(veri.egitim.X, veri.egitim.y)
    return pd.DataFrame({"aksiyon_id": veri.test.kimlik, "y": veri.test.y, "tahmin": model.predict(veri.test.X)})


def olc() -> None:
    from kural_karar import makro_f1
    from test_olc import BOOTSTRAP_TEKRAR, PERMUTASYON_TEKRAR, TOHUM, _dengeli, olcumler, permutasyon_p
    eski = pd.read_csv(ad.ESKI_CSV, encoding="utf-8-sig")
    yeni = pd.concat([pd.read_csv(sd.YENI_CSV, encoding="utf-8"), pd.read_csv(TEST_OZ_CSV, encoding="utf-8")],
                     ignore_index=True)
    if yeni["kume"].value_counts().to_dict() != eski["kume"].value_counts().to_dict():
        print("Not: küme sayıları farklı (aday kalmayan pozisyonlar):", yeni["kume"].value_counts().to_dict(),
              "eski:", eski["kume"].value_counts().to_dict())
    tahmin = {"eski": lr_test_tahmini(eski), "saha_disi_ve_top": lr_test_tahmini(yeni)}

    rng = np.random.default_rng(TOHUM)
    satirlar = []
    for ad_, t in tahmin.items():
        y, p = t["y"].to_numpy(), t["tahmin"].to_numpy()
        bs = []
        for _ in range(BOOTSTRAP_TEKRAR):
            i = rng.integers(0, len(y), len(y))
            bs.append((makro_f1(y[i], p[i]), _dengeli(y[i], p[i])))
        bs = np.array(bs)
        satirlar.append({"sistem": ad_, "n": len(y), **olcumler(y, p),
                         "makro_f1_alt": np.percentile(bs[:, 0], 2.5), "makro_f1_ust": np.percentile(bs[:, 0], 97.5),
                         "dengeli_alt": np.percentile(bs[:, 1], 2.5), "dengeli_ust": np.percentile(bs[:, 1], 97.5),
                         "p_permutasyon": permutasyon_p(y, p, rng)})

    ortak = tahmin["eski"].merge(tahmin["saha_disi_ve_top"], on=["aksiyon_id", "y"], suffixes=("_eski", "_yeni"))
    y, pe, py = ortak["y"].to_numpy(), ortak["tahmin_eski"].to_numpy(), ortak["tahmin_yeni"].to_numpy()
    fark = []
    for _ in range(BOOTSTRAP_TEKRAR):
        i = rng.integers(0, len(y), len(y))
        fark.append(makro_f1(y[i], py[i]) - makro_f1(y[i], pe[i]))
    fark = np.array(fark)
    ozet = pd.DataFrame(satirlar).round(3)
    ozet["esli_fark_ort"] = [np.nan, round(float(fark.mean()), 3)]
    ozet["esli_fark_alt"] = [np.nan, round(float(np.percentile(fark, 2.5)), 3)]
    ozet["esli_fark_ust"] = [np.nan, round(float(np.percentile(fark, 97.5)), 3)]
    ozet["esli_fark_sifir_alti"] = [np.nan, round(float((fark <= 0).mean()), 3)]
    ozet["karari_degisen"] = [np.nan, int((pe != py).sum())]
    ozet.to_csv(OZET_CSV, index=False, encoding="utf-8")
    from veri_hazirla import SINIFLAR
    ortak.assign(gercek=[SINIFLAR[c] for c in y], eski=[SINIFLAR[c] for c in pe],
                 saha_disi_ve_top=[SINIFLAR[c] for c in py])[["aksiyon_id", "gercek", "eski", "saha_disi_ve_top"]
                                                             ].to_csv(TAHMIN_CSV, index=False, encoding="utf-8")
    print(ozet.T.to_string(header=False))
    print(f"(Eşli bootstrap {BOOTSTRAP_TEKRAR}, {len(ortak)} ortak test pozisyonu; permütasyon {PERMUTASYON_TEKRAR})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--toplar", action="store_true")
    ap.add_argument("--ozellik", action="store_true")
    ap.add_argument("--olc", action="store_true")
    arg = ap.parse_args()
    if arg.toplar:
        tb.hepsi(tb.yolo_poz.model_yukle(tb.TOP_MODEL), TEST, tb.TOP_TEST_CSV)
    if arg.ozellik:
        ad.say(sd.saha_top_adaylari_fn(tb.TOP_TEST_CSV), kumeler=TEST)
        ad.yeniden_hesapla(sd.saha_top_adaylari_fn(tb.TOP_TEST_CSV), TEST_OZ_CSV, kumeler=TEST)
    if arg.olc:
        olc()


if __name__ == "__main__":
    main()
