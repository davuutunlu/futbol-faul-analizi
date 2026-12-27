"""İyileştirme turu ortak düzeneği: aday ikili listesini değiştiren bir fikrin kart kararına etkisini ölçer.

Bir fikir, kayıtlı iskeletlerden (pozlar/*.npz) yeni bir aday listesi kuran bir fonksiyon verir:
    aday_fn(aid, pozlar, kare_no, kw, kh) -> [(i, j), ...]   (en çok ADAY_SAYISI, iyiden kötüye)
  degisenler : (CPU) kayıtlı adaylar elemesiz yeniden kurulup birebir aynı çıktığı doğrulanır; fikrin listesi
               hangi pozisyonlarda farklı, sayılır.
  yeniden_hesapla : (GPU) yalnız listesi değişen pozisyonlarda iz + seçim + özellikler (ozellikler.py'nin
               fonksiyonları); diğer satırlar ozellikler.csv'den aynen. Değişmeyen GURULTU_SAYISI pozisyon da
               yeniden hesaplanıp eskisiyle karşılaştırılır (GPU gürültüsü).
  karsilastir : (CPU) LR (C=10, dengeli; testteki modelin aynısı) eski ve yeni özelliklerle: eğitimde 5 katlı
               çapraz doğrulama (CD_TEKRAR karıştırma, eski ve yeni AYNI karıştırmalarla) ve eğitimde kurulup
               doğrulamada ölçülen makro F1.
Yalnız eğitim + doğrulama; test pozisyonu girerse durur.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

KOD_KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOD_KOK / "5_karar"))
sys.path.insert(0, str(KOD_KOK / "4_vucut_noktalari"))
import yolo_poz  # noqa: E402
from faul_bolgesi_denemesi import KARE_KOK, TABLO_KOK, TEMAS_KARESI  # noqa: E402
from tum_pozisyonlar import POZ_KOK, aday_ikililer, secimi_oku  # noqa: E402

GURULTU_SAYISI = 15
CD_TEKRAR = 20
LR_C = 10.0
BOOTSTRAP_TEKRAR = 2000
BOOTSTRAP_TOHUM = 209
ESKI_CSV = TABLO_KOK / "ozellikler.csv"
IZINLI_KUMELER = ("egitim", "dogrulama")

AdayFn = Callable[[str, list, list, int, int], list]


def pozisyon(aid: str) -> tuple[list, list[int], list[tuple[int, int]], int, int] | None:
    yol = POZ_KOK / f"{aid}.npz"
    kare = cv2.imread(str(KARE_KOK / aid / f"kare_{TEMAS_KARESI:03d}.jpg"))
    if not yol.exists() or kare is None:
        return None
    with np.load(yol) as d:
        pozlar = list(d["pozlar"])
        kare_no = [int(n) for n in d["kare_no"]]
        adaylar = [tuple(int(v) for v in a) for a in d["adaylar"]]
    return pozlar, kare_no, adaylar, kare.shape[1], kare.shape[0]


def taban_adaylari(taban_fn: AdayFn | None, aid: str, pozlar, kare_no, kayitli, kw: int, kh: int) -> list:
    """Karşılaştırma tabanının aday listesi: taban_fn yoksa kayıtlı (eski akış) adaylar."""
    return kayitli if taban_fn is None else taban_fn(aid, pozlar, kare_no, kw, kh)


def degisenler(aday_fn: AdayFn, taban_fn: AdayFn | None = None, taban_csv: Path = ESKI_CSV,
               kumeler: tuple[str, ...] = IZINLI_KUMELER) -> pd.DataFrame:
    """taban_fn / taban_csv: başka bir fikrin üstüne kurulan fikir için taban (ör. topa yakınlık); verilmezse eski akış.
    kumeler: yalnız B4 (tek test bakışı, ön kayıtlı) ("test",) verir; varsayılan eğitim + doğrulama."""
    eski = pd.read_csv(taban_csv, encoding="utf-8-sig").set_index("aksiyon_id")
    satirlar, uyusmayan = [], []
    for s in secimi_oku():
        if s["kume"] not in kumeler:
            continue
        p = pozisyon(s["aksiyon_id"])
        if p is None:
            continue
        pozlar, kare_no, kayitli, kw, kh = p
        if [(i, j) for i, j, _ in aday_ikililer(pozlar, kare_no, kw, kh)] != kayitli:
            uyusmayan.append(s["aksiyon_id"])
        taban = taban_adaylari(taban_fn, s["aksiyon_id"], pozlar, kare_no, kayitli, kw, kh)
        yeni = aday_fn(s["aksiyon_id"], pozlar, kare_no, kw, kh)
        secilen = int(eski.at[s["aksiyon_id"], "secilen_aday"]) if s["aksiyon_id"] in eski.index else -1
        satirlar.append({"aksiyon_id": s["aksiyon_id"], "kume": s["kume"], "degisti": yeni != taban,
                         "secilen_elendi": 0 <= secilen < len(taban) and taban[secilen] not in yeni,
                         "yeni_aday_sayisi": len(yeni)})
    if uyusmayan:
        raise SystemExit(f"DURDU: {len(uyusmayan)} pozisyonda kayıtlı adaylar yeniden kurulamadı: {uyusmayan[:5]}")
    return pd.DataFrame(satirlar)


def say(aday_fn: AdayFn, taban_fn: AdayFn | None = None, taban_csv: Path = ESKI_CSV,
        kumeler: tuple[str, ...] = IZINLI_KUMELER) -> None:
    t = degisenler(aday_fn, taban_fn, taban_csv, kumeler)
    print(f"Kayıtlı ilk 3 aday, elemesiz yeniden kurulumla {len(t)}/{len(t)} pozisyonda aynı (doğrulandı)."
          + ("" if taban_fn is None else f" Değişiklikler tabana göre: {Path(taban_csv).name}."))
    for kume, g in t.groupby("kume"):
        print(f"  {kume:<9} pozisyon {len(g):>3}  aday listesi değişen {int(g['degisti'].sum()):>3}  "
              f"seçilen ikilisi listeden çıkan {int(g['secilen_elendi'].sum()):>3}  "
              f"aday kalmayan {int((g['yeni_aday_sayisi'] == 0).sum())}")


def yeniden_hesapla(aday_fn: AdayFn, yeni_csv: Path, taban_fn: AdayFn | None = None,
                    taban_csv: Path = ESKI_CSV, kumeler: tuple[str, ...] = IZINLI_KUMELER) -> None:
    """Değişmeyen satırlar taban_csv'den aynen; gürültü kontrolü taban adaylarıyla taban_csv'ye karşı."""
    from faul_bolgesi_denemesi import model_hazirla
    from ozellikler import adaylari_izle, kareleri_oku, ozellik_cikar   # GPU modeli yalnız burada
    t = degisenler(aday_fn, taban_fn, taban_csv, kumeler)
    eski = pd.read_csv(taban_csv, encoding="utf-8-sig")
    eski = eski[eski["kume"].isin(kumeler)].set_index("aksiyon_id")
    degisen = t.loc[t["degisti"], "aksiyon_id"].tolist()
    degismeyen = t.loc[~t["degisti"] & t["aksiyon_id"].isin(eski.index), "aksiyon_id"]
    gurultu = degismeyen.sample(min(GURULTU_SAYISI, len(degismeyen)), random_state=209).tolist()
    yolo = yolo_poz.model_yukle()
    model, kapat = model_hazirla("yolo", yolo)
    yeni_satir, gurultu_fark = {}, []
    try:
        for n, aid in enumerate(degisen + gurultu, start=1):
            pozlar, kare_no, kayitli, kw, kh = pozisyon(aid)
            adaylar = (aday_fn(aid, pozlar, kare_no, kw, kh) if aid in degisen
                       else taban_adaylari(taban_fn, aid, pozlar, kare_no, kayitli, kw, kh))
            if not adaylar:
                yeni_satir[aid] = None
                continue
            _, sira, a_iz, b_iz = adaylari_izle(model, kareleri_oku(aid), pozlar, kare_no, adaylar)[0]
            r = {"secilen_aday": sira, **ozellik_cikar(a_iz, b_iz)}
            if aid in degisen:
                yeni_satir[aid] = r
            else:
                fark = [abs(r[k] - eski.at[aid, k]) for k in r if k in eski.columns
                        and pd.notna(eski.at[aid, k]) and not np.isnan(r[k])]
                gurultu_fark.append(max(fark, default=0.0))
            print(f"\r  {n}/{len(degisen) + len(gurultu)}", end="", flush=True)
    finally:
        kapat()
    print()
    satirlar = []
    for aid, s in eski.iterrows():
        if aid in yeni_satir:
            if yeni_satir[aid] is not None:
                satirlar.append({"aksiyon_id": aid, "kume": s["kume"], "kart": s["kart"], **yeni_satir[aid]})
        else:
            satirlar.append({"aksiyon_id": aid, **s.to_dict()})
    pd.DataFrame(satirlar)[["aksiyon_id", *eski.columns]].to_csv(yeni_csv, index=False, encoding="utf-8")
    print(f"Yeniden hesaplanan: {len(degisen)} pozisyon -> {yeni_csv.name} ({len(satirlar)} satır, "
          f"kümeler: {', '.join(kumeler)})")
    print(f"GPU gürültüsü ({len(gurultu_fark)} değişmeyen pozisyon yeniden hesaplandı): en büyük özellik farkı "
          f"ortanca {np.median(gurultu_fark):.4f}, en çok {max(gurultu_fark):.4f}")


def lr_skorlari(tablo: pd.DataFrame) -> tuple[list[float], float]:
    cd, dogrulama, _ = lr_skorlari_tahminli(tablo)
    return cd, dogrulama


def lr_skorlari_tahminli(tablo: pd.DataFrame) -> tuple[list[float], float, pd.DataFrame]:
    """lr_skorlari + doğrulama tahminleri (aksiyon_id, y, tahmin): eşli bootstrap için."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from veri_hazirla import TEMAS, hazirla, olc
    ikili_yok = tablo[["min_mesafe_boy"] + TEMAS].isna().any(axis=1)   # veri_hazirla.oku ile aynı süzme
    veri = hazirla(tablo.loc[~ikili_yok].reset_index(drop=True))
    X, y = veri.egitim.X, veri.egitim.y

    def lr():
        return LogisticRegression(C=LR_C, class_weight="balanced", max_iter=5000)

    cd = []
    for tohum in range(CD_TEKRAR):
        tahmin = np.empty_like(y)
        for eg, ds in StratifiedKFold(5, shuffle=True, random_state=tohum).split(X, y):
            tahmin[ds] = lr().fit(X[eg], y[eg]).predict(X[ds])
        cd.append(olc(y, tahmin)["makro_f1"])
    tahmin_dg = lr().fit(X, y).predict(veri.dogrulama.X)
    dogrulama = olc(veri.dogrulama.y, tahmin_dg)["makro_f1"]
    tahminler = pd.DataFrame({"aksiyon_id": veri.dogrulama.kimlik, "y": veri.dogrulama.y, "tahmin": tahmin_dg})
    return cd, dogrulama, tahminler


def esli_bootstrap(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, float]:
    """Doğrulamada makro F1 farkı (b - a), iki sistemde de olan pozisyonlar üzerinde eşli bootstrap."""
    from veri_hazirla import olc
    ortak = a.merge(b, on=["aksiyon_id", "y"], suffixes=("_a", "_b"))
    rng = np.random.default_rng(BOOTSTRAP_TOHUM)
    farklar = []
    for _ in range(BOOTSTRAP_TEKRAR):
        o = ortak.iloc[rng.integers(0, len(ortak), len(ortak))]
        farklar.append(olc(o["y"].to_numpy(), o["tahmin_b"].to_numpy())["makro_f1"]
                       - olc(o["y"].to_numpy(), o["tahmin_a"].to_numpy())["makro_f1"])
    farklar = np.array(farklar)
    return {"n": len(ortak), "karari_degisen": int((ortak["tahmin_a"] != ortak["tahmin_b"]).sum()),
            "alt": float(np.percentile(farklar, 2.5)), "ust": float(np.percentile(farklar, 97.5)),
            "sifir_alti_olasilik": float((farklar <= 0).mean())}


def coklu_karsilastir(sistemler: list[tuple[str, Path]], ozet_csv: Path) -> None:
    """Sistemler sırayla (ilki taban, ör. eski): her biri için ÇD + doğrulama; ilkine ve bir öncekine göre
    aynı karıştırmalarla ÇD farkı ve doğrulamada eşli bootstrap. Yalnız eğitim + doğrulama."""
    sonuc, cd_l, tahmin_l = [], [], []
    for ad_, yol in sistemler:
        tablo = pd.read_csv(yol, encoding="utf-8-sig")
        if tablo["kume"].eq("test").any() and yol != ESKI_CSV:
            raise SystemExit(f"DURDU: {yol.name} tablosunda test satırı var")
        tablo = tablo[tablo["kume"].isin(IZINLI_KUMELER)]
        cd, dg, tahmin = lr_skorlari_tahminli(tablo)
        cd_l.append(np.array(cd))
        tahmin_l.append(tahmin)
        sonuc.append({"ozellikler": ad_, "egitim_n": int((tablo["kume"] == "egitim").sum()),
                      "cd_makro_f1": round(float(np.mean(cd)), 4), "cd_std_tekrarlar": round(float(np.std(cd)), 4),
                      "dogrulama_makro_f1": round(dg, 4)})
    for k in range(1, len(sistemler)):
        for r, etiket in ((0, "ilk"), (k - 1, "onceki")):
            if etiket == "onceki" and r == 0:
                continue
            bs = esli_bootstrap(tahmin_l[r], tahmin_l[k])
            fark = cd_l[k] - cd_l[r]
            sonuc[k].update({f"{etiket}_cd_fark": round(float(fark.mean()), 4),
                             f"{etiket}_cd_iyi_karistirma": int((fark > 0).sum()),
                             f"{etiket}_dg_fark_alt": round(bs["alt"], 4), f"{etiket}_dg_fark_ust": round(bs["ust"], 4),
                             f"{etiket}_dg_sifir_alti_olasilik": round(bs["sifir_alti_olasilik"], 3),
                             f"{etiket}_dg_karari_degisen": bs["karari_degisen"]})
    ozet = pd.DataFrame(sonuc)
    ozet.to_csv(ozet_csv, index=False, encoding="utf-8")
    print(ozet.T.to_string(header=False))
    print(f"(ÇD farkı: aynı {CD_TEKRAR} karıştırma; doğrulama: eşli bootstrap {BOOTSTRAP_TEKRAR}, %95 aralık)")


def karsilastir(yeni_csv: Path, ozet_csv: Path, ad: str) -> None:
    eski = pd.read_csv(ESKI_CSV, encoding="utf-8-sig")
    yeni = pd.read_csv(yeni_csv, encoding="utf-8")
    if yeni["kume"].eq("test").any():
        raise SystemExit("DURDU: yeni tabloda test satırı var")
    eski = eski[eski["kume"].isin(IZINLI_KUMELER)]
    sonuc, cd_listeleri = [], []
    for etiket, tablo in (("eski", eski), (ad, yeni)):
        cd, dg = lr_skorlari(tablo)
        cd_listeleri.append(np.array(cd))
        sonuc.append({"ozellikler": etiket, "egitim_n": int((tablo["kume"] == "egitim").sum()),
                      "cd_makro_f1": round(float(np.mean(cd)), 4), "cd_std_tekrarlar": round(float(np.std(cd)), 4),
                      "dogrulama_makro_f1": round(dg, 4)})
    fark = cd_listeleri[1] - cd_listeleri[0]
    ozet = pd.DataFrame(sonuc)
    ozet.to_csv(ozet_csv, index=False, encoding="utf-8")
    print(ozet.to_string(index=False))
    print(f"\nAynı karıştırmalarla ÇD farkı (yeni - eski): ortalama {fark.mean():+.4f}, "
          f"{int((fark > 0).sum())}/{len(fark)} karıştırmada yeni daha iyi")
