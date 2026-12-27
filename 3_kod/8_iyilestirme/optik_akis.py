"""Optik akış (18 Ara; ön kayıt HAFTA4_PLAN.md): müdahalenin sertliği ve düşüş, iskeletsiz, piksel hareketinden.

Klasik görüntü işleme: Farnebäck yoğun optik akışı (cv2.calcOpticalFlowFarneback), hazır ağ yok, CPU.
  - Kareler 063 … 087 (adım 0,08 sn); akış yarım çözünürlükte, tam çözünürlük pikseline çevrilir.
  - Kamera hareketi: her adımda bütün karenin ortanca akışı çıkarılır (artık akış).
  - Bölge: 075'te ilk 3 aday ikilideki bütün iskeletlerin birleşik kutusu (+0,5 kutu boyu); iskelet yoksa kare ortası.
  - 6 ölçü (ortanca kişi boyu / sn): enerji_once, enerji_temas, enerji_sonra, tepe, asagi_sonra, hareketli_alan.

Çalıştırma (PowerShell, proje klasöründe; CPU):
  ... gpu_env/Scripts/python.exe 3_kod/8_iyilestirme/optik_akis.py --cikar   (~10 dk; kaldığı yerden sürer)
  ... gpu_env/Scripts/python.exe 3_kod/8_iyilestirme/optik_akis.py           (~1 dk; ölçüm)
Girdi: kamera_yogunluk.jsonl (kişi boyu için; önce kamera_yogunluk.py --cikar)
Çıktı: futbol_veri/optik_akis.jsonl (pozisyon bazında, NDA), 5_sonuclar/tablolar/iyilestirme_akis.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

KOD_KOK = Path(__file__).resolve().parents[1]
for klasor in ("5_karar", "8_iyilestirme", "4_vucut_noktalari", "ortak"):
    sys.path.insert(0, str(KOD_KOK / klasor))
import cevre_poz_olcum as cp  # noqa: E402
import goruntu_olcum as gm  # noqa: E402
from veri_hazirla import TABLO_KOK, hazirla, oku  # noqa: E402
from yollar import VERI_KOK  # noqa: E402

KARE_KOK, POZ_KOK = VERI_KOK / "kareler", VERI_KOK / "pozlar"
KAYIT, KUTU_KAYIT = VERI_KOK / "optik_akis.jsonl", VERI_KOK / "kamera_yogunluk.jsonl"
KARELER = tuple(range(63, 88, 2))
ADIM_SN, OLCEK, GORUNUR, PAY = 0.08, 0.5, 0.3, 0.5
ADLAR = ["enerji_once", "enerji_temas", "enerji_sonra", "tepe", "asagi_sonra", "hareketli_alan"]


def bolge(aid: str, h: int, w: int) -> tuple[int, int, int, int] | None:
    """Aday ikililerdeki bütün iskeletlerin birleşik kutusu (+PAY kutu boyu); yoksa kare ortası. (x0, y0, x1, y1)"""
    with np.load(POZ_KOK / f"{aid}.npz") as d:
        pozlar, adaylar = d["pozlar"], d["adaylar"]
    noktalar = [p[p[:, 2] > GORUNUR, :2] for k in sorted({int(i) for i in adaylar.ravel()}) for p in [pozlar[k]]]
    noktalar = [n for n in noktalar if len(n)]
    if not noktalar:
        return None
    hep = np.vstack(noktalar)
    (x0, y0), (x1, y1) = hep.min(0), hep.max(0)
    pay = PAY * max(y1 - y0, 1.0)
    return (int(max(x0 - pay, 0)), int(max(y0 - pay, 0)), int(min(x1 + pay, w)), int(min(y1 + pay, h)))


def pozisyon_cikar(aid: str) -> dict:
    gri = {}
    for k in KARELER:
        kare = cv2.imread(str(KARE_KOK / aid / f"kare_{k:03d}.jpg"), cv2.IMREAD_GRAYSCALE)
        if kare is None:
            return {"aksiyon_id": aid, "hata": "kare eksik"}
        gri[k] = kare
    h, w = gri[KARELER[0]].shape
    kutu = bolge(aid, h, w)
    yedek = kutu is None
    x0, y0, x1, y1 = (w // 3, h // 4, 2 * w // 3, 3 * h // 4) if yedek else kutu
    b = (slice(int(y0 * OLCEK), max(int(y1 * OLCEK), int(y0 * OLCEK) + 1)),
         slice(int(x0 * OLCEK), max(int(x1 * OLCEK), int(x0 * OLCEK) + 1)))
    kucuk = {k: cv2.resize(v, None, fx=OLCEK, fy=OLCEK, interpolation=cv2.INTER_AREA) for k, v in gri.items()}
    adimlar = []
    for a, c in zip(KARELER, KARELER[1:]):
        akis = cv2.calcOpticalFlowFarneback(kucuk[a], kucuk[c], None, 0.5, 3, 15, 3, 5, 1.2, 0) / OLCEK
        artik = akis - np.median(akis.reshape(-1, 2), axis=0)
        r = artik[b]
        buyukluk = np.hypot(r[..., 0], r[..., 1])
        adimlar.append({"bitis": c, "ort": float(buyukluk.mean()), "p95": float(np.percentile(buyukluk, 95)),
                        "asagi": float(np.clip(r[..., 1], 0, None).mean()), "hareketli_px": buyukluk})
    return {"aksiyon_id": aid, "bolge": [x0, y0, x1, y1], "yedek_bolge": yedek, "adimlar": adimlar}


def _ozetle(r: dict, boy: float) -> dict:
    """Ham adım listesini kaydedilecek küçük ölçülere indirger (piksel dizisi saklanmaz)."""
    hiz = boy * ADIM_SN  # 1 kişi boyu/sn'nin bir adımdaki piksel karşılığı
    for s in r["adimlar"]:
        s["hareketli_oran"] = float((s.pop("hareketli_px") > hiz).mean())
    return r


def kisi_boylari() -> dict[str, float]:
    boy = {}
    for s in KUTU_KAYIT.read_text(encoding="utf-8").splitlines():
        r = json.loads(s)
        boy[r["aksiyon_id"]] = float(np.median([k[3] for k in r["kutular"]])) if r.get("kutular") else np.nan
    return boy


def cikar(kimlikler: list[str]) -> None:
    boy = kisi_boylari()
    bitti = {json.loads(s)["aksiyon_id"] for s in KAYIT.read_text(encoding="utf-8").splitlines()} if KAYIT.exists() else set()
    kalan = [a for a in kimlikler if a not in bitti]
    print(f"bitmiş {len(bitti)}, kalan {len(kalan)}", flush=True)
    t0 = time.time()
    with KAYIT.open("a", encoding="utf-8") as f:
        for i, aid in enumerate(kalan, 1):
            try:
                r = pozisyon_cikar(aid)
                r = r if "hata" in r else _ozetle(r, boy.get(aid, np.nan))
            except Exception as hata:  # noqa: BLE001 - bir pozisyonun hatası işi durdurmasın, kaydedilsin
                r = {"aksiyon_id": aid, "hata": repr(hata)}
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 25 == 0 or i == len(kalan):
                print(f"{i}/{len(kalan)}  {(time.time() - t0) / i:.2f} sn/pozisyon", flush=True)


def olculer(r: dict, boy: float) -> dict[str, float]:
    if "hata" in r or not boy > 0:
        return {a: np.nan for a in ADLAR}
    birim = boy * ADIM_SN
    s = {d["bitis"]: d for d in r["adimlar"]}
    ort = lambda bitisler, alan: float(np.mean([s[b][alan] for b in bitisler])) / birim  # noqa: E731
    once, temas, sonra = (65, 67, 69, 71), (73, 75, 77, 79), (81, 83, 85, 87)
    return {"enerji_once": ort(once, "ort"), "enerji_temas": ort(temas, "ort"), "enerji_sonra": ort(sonra, "ort"),
            "tepe": max(d["p95"] for d in r["adimlar"]) / birim,
            "asagi_sonra": ort((77, 79, *sonra), "asagi"),
            "hareketli_alan": float(np.mean([s[b]["hareketli_oran"] for b in temas]))}


def olc(egitim) -> None:
    kayit = {(r := json.loads(s))["aksiyon_id"]: r for s in KAYIT.read_text(encoding="utf-8").splitlines()}
    eksik = [a for a in egitim.kimlik if a not in kayit]
    assert not eksik, f"çıkarılmamış {len(eksik)} pozisyon: önce --cikar"
    boy = kisi_boylari()
    C = pd.DataFrame([olculer(kayit[a], boy.get(a, np.nan)) for a in egitim.kimlik])[ADLAR].to_numpy(float)
    yedek = sum(bool(kayit[a].get("yedek_bolge")) for a in egitim.kimlik)
    print("Hatalı:", sum("hata" in kayit[a] for a in egitim.kimlik), " Eksik oranı:",
          dict(zip(ADLAR, np.isnan(C).mean(0).round(2))), " Yedek bölge:", yedek)
    print("Ortancalar:", dict(zip(ADLAR, np.nanmedian(C, 0).round(3))))
    m = gm.maclar()
    mac = np.array([m[a] for a in egitim.kimlik])
    y = np.asarray(egitim.y)
    sahte = np.random.default_rng(0).normal(size=C.shape)
    t = cp.ozet(cp.cd_olasiliklari(egitim.X, y, mac, {"akis": C, "(kontrol) sahte": sahte}), y, mac)
    print(f"ölçüm {len(y)}, maç {len(set(mac))}\n{t.to_string(index=False)}")
    t.to_csv(TABLO_KOK / "iyilestirme_akis.csv", index=False, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cikar", action="store_true", help="optik akış ölçülerini çıkar (CPU)")
    args = ap.parse_args()
    egitim = hazirla(oku().query("kume == 'egitim'")).egitim
    cikar(list(egitim.kimlik)) if args.cikar else olc(egitim)


if __name__ == "__main__":
    main()
