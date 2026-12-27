"""Kamera hareketi + oyuncu yoğunluğu (18 Ara; ön kayıt HAFTA4_PLAN.md): ikiliden bağımsız taktik vekiller.

Yayın kamerası topu izler: faulden önce hızlı kaydırma hızlı atak demek (umut vaat eden atağı kesmek sarı kart).
Faul çevresindeki kişi sayısı açık alan / kalabalık farkını gösterir. İkili seçimi yok, hazır ağ yok: kamera
dönüşümü klasik LK akışı + RANSAC (sure_rol_denemesi.kamera_gecisi), kişi kutuları sistemin kendi YOLO bulucusu.

7 ölçü (ön kayıtta sabit): kaydirma_once, kaydirma_sonra (ortanca kişi boyu / sn), yakinlasma_log, bos_adim,
kisi_merkez (kare merkezine 3 ortanca boydan yakın), kisi_toplam, boy_orani (ortanca kişi boyu / kare yüksekliği).

Çalıştırma (PowerShell, proje klasöründe):
  ... gpu_env/Scripts/python.exe 3_kod/8_iyilestirme/kamera_yogunluk.py --cikar   (GPU, ~10-15 dk; kaldığı yerden sürer)
  ... gpu_env/Scripts/python.exe 3_kod/8_iyilestirme/kamera_yogunluk.py           (CPU, ~1 dk; ölçüm)
Çıktı: futbol_veri/kamera_yogunluk.jsonl (pozisyon bazında, NDA), 5_sonuclar/tablolar/iyilestirme_kamera.csv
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

KARE_KOK = VERI_KOK / "kareler"
KAYIT = VERI_KOK / "kamera_yogunluk.jsonl"
KARELER = tuple(range(63, 88, 2))
TEMAS, ADIM_SN, MERKEZ_BOY = 75, 0.08, 3.0
ADLAR = ["kaydirma_once", "kaydirma_sonra", "yakinlasma_log", "bos_adim", "kisi_merkez", "kisi_toplam", "boy_orani"]


def kamera_olculeri(kareler: dict[int, np.ndarray]) -> tuple[list[float], list[float], float, int]:
    from sure_rol_denemesi import kamera_gecisi
    once, sonra, log_olcek, bos = [], [], 0.0, 0
    for a, b in zip(KARELER, KARELER[1:]):
        M = kamera_gecisi(kareler[a], kareler[b])
        if M is None:
            bos += 1
            continue
        oteleme = float(np.hypot(*M[:, 2]))
        (once if b <= TEMAS else sonra).append(oteleme)
        log_olcek += float(np.log(np.hypot(M[0, 0], M[1, 0])))
    return once, sonra, log_olcek, bos


def pozisyon_cikar(model, aid: str) -> dict:
    klasor = KARE_KOK / aid
    kareler = {k: cv2.imread(str(klasor / f"kare_{k:03d}.jpg")) for k in KARELER}
    if any(v is None for v in kareler.values()):
        return {"aksiyon_id": aid, "hata": "kare eksik"}
    import yolo_poz
    kisiler = yolo_poz.kisileri_bul(model, kareler[TEMAS])
    once, sonra, log_olcek, bos = kamera_olculeri(kareler)
    return {"aksiyon_id": aid, "kare_hw": list(kareler[TEMAS].shape[:2]),
            "kutular": [[k.x, k.y, k.w, k.h] for k in kisiler],
            "oteleme_once": once, "oteleme_sonra": sonra, "yakinlasma_log": log_olcek, "bos_adim": bos}


def cikar(kimlikler: list[str]) -> None:
    import yolo_poz
    bitti = {json.loads(s)["aksiyon_id"] for s in KAYIT.read_text(encoding="utf-8").splitlines()} if KAYIT.exists() else set()
    kalan = [a for a in kimlikler if a not in bitti]
    print(f"bitmiş {len(bitti)}, kalan {len(kalan)}", flush=True)
    model, t0 = yolo_poz.model_yukle(), time.time()
    with KAYIT.open("a", encoding="utf-8") as f:
        for i, aid in enumerate(kalan, 1):
            try:
                r = pozisyon_cikar(model, aid)
            except Exception as hata:  # noqa: BLE001 - bir pozisyonun hatası işi durdurmasın, kaydedilsin
                r = {"aksiyon_id": aid, "hata": repr(hata)}
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 25 == 0 or i == len(kalan):
                print(f"{i}/{len(kalan)}  {(time.time() - t0) / i:.1f} sn/pozisyon", flush=True)


def olculer(r: dict) -> dict[str, float]:
    if "hata" in r:
        return {a: np.nan for a in ADLAR}
    h, w = r["kare_hw"]
    boylar = [k[3] for k in r["kutular"]]
    boy = float(np.median(boylar)) if boylar else np.nan
    hiz = lambda v: float(np.median(v)) / boy / ADIM_SN if v and boy > 0 else np.nan  # noqa: E731
    merkez = sum(np.hypot(x + kw / 2 - w / 2, y + kh / 2 - h / 2) <= MERKEZ_BOY * boy for x, y, kw, kh in r["kutular"])
    return {"kaydirma_once": hiz(r["oteleme_once"]), "kaydirma_sonra": hiz(r["oteleme_sonra"]),
            "yakinlasma_log": r["yakinlasma_log"], "bos_adim": float(r["bos_adim"]),
            "kisi_merkez": float(merkez) if boylar else np.nan, "kisi_toplam": float(len(boylar)),
            "boy_orani": boy / h if boylar else np.nan}


def olc(egitim) -> None:
    kayit = {(r := json.loads(s))["aksiyon_id"]: r for s in KAYIT.read_text(encoding="utf-8").splitlines()}
    eksik = [a for a in egitim.kimlik if a not in kayit]
    assert not eksik, f"çıkarılmamış {len(eksik)} pozisyon: önce --cikar"
    C = pd.DataFrame([olculer(kayit[a]) for a in egitim.kimlik])[ADLAR].to_numpy(float)
    print("Hatalı:", sum("hata" in kayit[a] for a in egitim.kimlik), " Eksik oranı:",
          dict(zip(ADLAR, np.isnan(C).mean(0).round(2))))
    print("Ortancalar:", dict(zip(ADLAR, np.nanmedian(C, 0).round(3))))
    m = gm.maclar()
    mac = np.array([m[a] for a in egitim.kimlik])
    y = np.asarray(egitim.y)
    sahte = np.random.default_rng(0).normal(size=C.shape)
    t = cp.ozet(cp.cd_olasiliklari(egitim.X, y, mac, {"kamera": C, "(kontrol) sahte": sahte}), y, mac)
    print(f"ölçüm {len(y)}, maç {len(set(mac))}\n{t.to_string(index=False)}")
    t.to_csv(TABLO_KOK / "iyilestirme_kamera.csv", index=False, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cikar", action="store_true", help="kutular ve kamera dönüşümleri (GPU)")
    args = ap.parse_args()
    egitim = hazirla(oku().query("kume == 'egitim'")).egitim
    cikar(list(egitim.kimlik)) if args.cikar else olc(egitim)


if __name__ == "__main__":
    main()
