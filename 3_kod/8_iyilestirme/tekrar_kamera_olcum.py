"""Tekrar kamerası kart kararını iyileştiriyor mu? (16 Ara; ön kayıt: HAFTA4_PLAN.md)

Yalnız eğitim + doğrulama. Üç sistem, aynı pozisyonlar, LR (C=10, dengeli):
  canli    : ozellikler.csv (eski sistem)
  tekrar   : ilk yakın çekim tekrardan ölçülen özellikler (tekrar_kamera_denemesi.py akışı); tekrar yoksa ya da
             ikili kurulamadıysa canlı özellikler
  birlikte : iki LR'nin olasılık ortalaması
Çalıştırma (PowerShell, proje klasöründe; %USERPROFILE%/futbol_veri/gpu_env/Scripts/python.exe ile):
  ... 3_kod/8_iyilestirme/tekrar_kamera_olcum.py --ozellik       (GPU, ~25 dk; kaldığı yerden sürer)
  ... 3_kod/8_iyilestirme/tekrar_kamera_olcum.py --karsilastir   (CPU, ~1 dk)
Çıktı: 5_sonuclar/tablolar/ozellikler_tekrar.csv (pozisyon bazında, paylaşılmaz), iyilestirme_tekrar.csv (özet)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KOD_KOK = Path(__file__).resolve().parents[1]
for klasor in ("4_vucut_noktalari", "5_karar", "8_iyilestirme"):
    sys.path.insert(0, str(KOD_KOK / klasor))
from veri_hazirla import OZELLIK_CSV, TABLO_KOK, TEMAS, hazirla  # noqa: E402

TEKRAR_CSV = TABLO_KOK / "ozellikler_tekrar.csv"
OZET_CSV = TABLO_KOK / "iyilestirme_tekrar.csv"
IZINLI_KUMELER = ("egitim", "dogrulama")
KARISTIRMA = 20
LR_C = 10.0
BOOTSTRAP = 2000
TOHUM = 209


def klip_sec(klasor: Path, klipler: list[dict], min_bayt: int) -> tuple[int, float] | None:
    for i, k in enumerate(klipler):
        yol = klasor / f"clip_{i}.mp4"
        if i and k["Camera type"].startswith("Close-up player") and yol.exists() and yol.stat().st_size > min_bayt:
            return i, float(k["Replay speed"])
    return None


def ozellikleri_cikar() -> None:
    import tekrar_kamera_denemesi as td   # GPU modeli yalnız burada
    ara = td.CIKTI / "ozellik_ara_kayit.jsonl"
    biten = {}
    if ara.exists():
        biten = {r["aksiyon_id"]: r for r in map(json.loads, ara.read_text(encoding="utf-8").splitlines())}
    secim = [s for s in td.secimi_oku() if s["kume"] in IZINLI_KUMELER]
    etiket = {k: json.loads((td.VIDEO_KOK / k / "annotations.json").read_text(encoding="utf-8"))["Actions"]
              for k in {s["kume_mvfoul"] for s in secim}}
    yolo = td.yolo_poz.model_yukle()
    with ara.open("a", encoding="utf-8") as f:
        for n, s in enumerate(secim, start=1):
            aid = s["aksiyon_id"]
            if aid in biten:
                continue
            klip = klip_sec(td.VIDEO_KOK / aid, etiket[s["kume_mvfoul"]][s["action_id"]]["Clips"], td.MIN_KLIP_BAYT)
            sonuc = td.tekrar_isle(yolo, td.tekrar_kareleri(aid, *klip)) if klip else None
            durum = "tekrar_yok" if klip is None else ("ikili_yok" if sonuc is None else "tamam")
            biten[aid] = {"aksiyon_id": aid, "kume": s["kume"], "kart": s["kart"], "durum": durum,
                          **({k: float(v) for k, v in sonuc[0].items()} if sonuc else {})}
            f.write(json.dumps(biten[aid]) + "\n")
            f.flush()
            if n % 50 == 0:
                print(f"  {n}/{len(secim)}", flush=True)
    tablo = pd.DataFrame([biten[s["aksiyon_id"]] for s in secim])
    tablo.to_csv(TEKRAR_CSV, index=False, encoding="utf-8")
    print(pd.crosstab(tablo["kume"], tablo["durum"]))


def tablolari_hazirla() -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """(canlı, tekrar) tabloları: aynı pozisyonlar, aynı sıra."""
    canli = pd.read_csv(OZELLIK_CSV, encoding="utf-8-sig")
    canli = canli[canli["kume"].isin(IZINLI_KUMELER)]
    gecerli = ["min_mesafe_boy"] + TEMAS
    canli = canli[canli[gecerli].notna().all(axis=1)].reset_index(drop=True)
    tekrar = pd.read_csv(TEKRAR_CSV).set_index("aksiyon_id").reindex(canli["aksiyon_id"]).reset_index()
    kullan = tekrar[gecerli].notna().all(axis=1)
    sutunlar = [c for c in canli.columns if c not in ("aksiyon_id", "kume", "kart", "secilen_aday")]
    yeni = canli.copy()
    yeni[sutunlar] = tekrar[sutunlar].where(kullan, canli[sutunlar])
    return canli, yeni, float(kullan.mean())


def makro_f1(y: np.ndarray, p: np.ndarray) -> float:
    m = np.bincount(3 * y + p, minlength=9).reshape(3, 3)
    payda = m.sum(0) + m.sum(1)
    return float(np.mean(np.divide(2 * np.diag(m), payda, out=np.zeros(3), where=payda > 0)))


def esli_aralik(y, p_eski: list, p_yeni: list) -> tuple[float, float, float]:
    """Pozisyonlar yeniden örneklenir; tahmin listeleri (karıştırmalar) üzerinden ortalama makro F1 farkı."""
    rng = np.random.default_rng(TOHUM)
    farklar = []
    for _ in range(BOOTSTRAP):
        o = rng.integers(0, len(y), len(y))
        farklar.append(np.mean([makro_f1(y[o], b[o]) - makro_f1(y[o], a[o]) for a, b in zip(p_eski, p_yeni)]))
    return (*np.percentile(farklar, [2.5, 97.5]), float(np.mean(np.array(farklar) <= 0)))


def karsilastir() -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    canli, tekrar, oran = tablolari_hazirla()
    veriler = {"canli": hazirla(canli), "tekrar": hazirla(tekrar)}
    y, yd = veriler["canli"].egitim.y, veriler["canli"].dogrulama.y
    for v in veriler.values():
        assert np.array_equal(v.egitim.y, y) and np.array_equal(v.dogrulama.y, yd)

    def olasilik(v, X_eg, y_eg, X):
        return LogisticRegression(C=LR_C, class_weight="balanced", max_iter=5000).fit(X_eg, y_eg).predict_proba(X)

    cd = {ad: [] for ad in ("canli", "tekrar", "birlikte")}
    for tohum in range(KARISTIRMA):
        ol = {ad: np.zeros((len(y), 3)) for ad in veriler}
        for eg, ds in StratifiedKFold(5, shuffle=True, random_state=tohum).split(y, y):
            for ad, v in veriler.items():
                ol[ad][ds] = olasilik(v, v.egitim.X[eg], y[eg], v.egitim.X[ds])
        for ad in veriler:
            cd[ad].append(ol[ad].argmax(1))
        cd["birlikte"].append((ol["canli"] + ol["tekrar"]).argmax(1))
    od = {ad: olasilik(v, v.egitim.X, y, v.dogrulama.X) for ad, v in veriler.items()}
    dg = {**{ad: o.argmax(1) for ad, o in od.items()}, "birlikte": (od["canli"] + od["tekrar"]).argmax(1)}

    satirlar = []
    for ad in cd:
        f = [makro_f1(y, p) for p in cd[ad]]
        s = {"sistem": ad, "egitim_n": len(y), "dogrulama_n": len(yd), "tekrar_kullanilan_oran": round(oran, 3),
             "cd_makro_f1": np.mean(f), "cd_dogruluk": np.mean([(p == y).mean() for p in cd[ad]]),
             "dg_makro_f1": makro_f1(yd, dg[ad]), "dg_dogruluk": (dg[ad] == yd).mean()}
        if ad != "canli":
            s["cd_iyi_karistirma"] = sum(a > b for a, b in zip(f, [makro_f1(y, p) for p in cd["canli"]]))
            s["cd_fark_alt"], s["cd_fark_ust"], s["cd_sifir_alti"] = esli_aralik(y, cd["canli"], cd[ad])
            s["dg_fark_alt"], s["dg_fark_ust"], s["dg_sifir_alti"] = esli_aralik(yd, [dg["canli"]], [dg[ad]])
            s["dg_karari_degisen"] = int((dg[ad] != dg["canli"]).sum())
        satirlar.append(s)
    ozet = pd.DataFrame(satirlar).round(4)
    ozet.to_csv(OZET_CSV, index=False, encoding="utf-8")
    print(ozet.T.to_string(header=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ozellik", action="store_true")
    ap.add_argument("--karsilastir", action="store_true")
    args = ap.parse_args()
    if args.ozellik:
        ozellikleri_cikar()
    if args.karsilastir:
        karsilastir()


if __name__ == "__main__":
    main()
