"""Eğitim kümesine kullanılmamış pozisyonları ekler: aynı akışla (canlı açı) karar özelliklerini çıkarır (16 Ara).

1. aşama: kullanılmamış 467 sarı + rastgele 467 kart yok, dönüşümlü sırada (yarıda kesilse de dengeli kalır).
2. aşama: kalan kart yoklar. Yalnız resmî EĞİTİM kümesi; doğrulama ve test pozisyonu alınmaz.
Akış eskisiyle aynı: faul_karelerini_cikar (13 kare, JPEG 95) → tum_pozisyonlar → ozellikler. Ana tablolara yazmaz.
Her pozisyon bitince kaydedilir; durdurulup yeniden başlatılınca kaldığı yerden sürer. Çalışırken bilgisayarın
uykuya geçmesini engeller (ayar değiştirmez, script bitince etkisi kalkar).

Çalıştırma (PowerShell, proje klasöründe; %USERPROFILE%/futbol_veri/gpu_env/Scripts/python.exe ile):
  ... 3_kod/8_iyilestirme/ek_egitim_verisi.py --kontrol 4   (eski pozisyonlarla aynı sonuç mu)
  ... 3_kod/8_iyilestirme/ek_egitim_verisi.py --asama 1     (GPU, ~3 saat)
  ... 3_kod/8_iyilestirme/ek_egitim_verisi.py --durum
Çıktı (NDA, OneDrive dışı): futbol_veri/ek_egitim/ozellikler.jsonl ve pozlar/
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

KOD_KOK = Path(__file__).resolve().parents[1]
for klasor in ("1_veri_toplama", "4_vucut_noktalari"):
    sys.path.insert(0, str(KOD_KOK / klasor))
import faul_karelerini_cikar as fk  # noqa: E402
import secim_olustur as so  # noqa: E402

CIKTI = fk.VERI_KOK / "ek_egitim"
KAYIT = CIKTI / "ozellikler.jsonl"
LISTE = CIKTI / "liste.csv"
TOHUM = 209
UYANIK_KAL = 0x80000000 | 0x00000001    # ES_CONTINUOUS | ES_SYSTEM_REQUIRED


def liste() -> pd.DataFrame:
    """Sabit sıra; bir kez oluşturulur, sonra dosyadan okunur."""
    if LISTE.exists():
        return pd.read_csv(LISTE)
    kullanilan = set(pd.read_csv(fk.SECIM_CSV, encoding="utf-8-sig")["aksiyon_id"])
    gruplar: dict[str, list[str]] = {"sari": [], "kart_yok": []}
    for s in sorted(so.etiketleri_oku(), key=lambda s: int(s["action_id"])):
        aid, sinif = f"train/action_{s['action_id']}", so.sinifi(s)
        if s["kume"] == "train" and sinif in gruplar and aid not in kullanilan and so.video_var("train", s["action_id"]):
            gruplar[sinif].append(aid)
    for sinif, g in gruplar.items():
        random.Random(f"{TOHUM}-{sinif}").shuffle(g)
    n = len(gruplar["sari"])
    satirlar = [(aid, kart, 1) for cift in zip(gruplar["sari"], gruplar["kart_yok"][:n])
                for aid, kart in zip(cift, ("sari", "kart_yok"))]
    satirlar += [(aid, "kart_yok", 2) for aid in gruplar["kart_yok"][n:]]
    tablo = pd.DataFrame(satirlar, columns=["aksiyon_id", "kart", "asama"])
    CIKTI.mkdir(parents=True, exist_ok=True)
    tablo.to_csv(LISTE, index=False)
    return tablo


def kayitlar() -> dict[str, dict]:
    """Biten pozisyonlar; elektrik kesintisinde yarım kalan son satır atlanır."""
    biten = {}
    if KAYIT.exists():
        for satir in KAYIT.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(satir)
            except json.JSONDecodeError:
                continue
            biten[r["aksiyon_id"]] = r
    return biten


def kareleri_al(aid: str) -> dict[int, np.ndarray]:
    """faul_karelerini_cikar ile aynı okuma ve JPEG 95 sıkıştırması, diske yazmadan."""
    cap, kareler = cv2.VideoCapture(str(fk.VIDEO_KOK / aid / fk.KLIP_ADI)), {}
    cap.set(cv2.CAP_PROP_POS_FRAMES, fk.BASLANGIC_KARE)
    for n in range(fk.BASLANGIC_KARE, fk.BITIS_KARE + 1):
        ok, kare = cap.read()
        if not ok:
            break
        if n in fk.KARE_NOLARI:
            _, veri = cv2.imencode(".jpg", kare, [cv2.IMWRITE_JPEG_QUALITY, fk.JPEG_KALITE])
            kareler[n] = cv2.imdecode(veri, cv2.IMREAD_COLOR)
    cap.release()
    return kareler


class Akis:
    def __init__(self) -> None:
        import ozellikler as oz
        import tum_pozisyonlar as tp
        self.oz, self.tp = oz, tp
        self.yolo = tp.yolo_poz.model_yukle()
        self.model, self.kapat = tp.model_hazirla("yolo", self.yolo)

    def isle(self, aid: str, kaydet: bool) -> dict:
        kareler = kareleri_al(aid)
        if self.tp.TEMAS_KARESI not in kareler:
            return {"durum": "kare_yok"}
        yakin = {n: kareler[n] for n in (self.tp.TEMAS_KARESI, *self.tp.KOMSU_KARELER) if n in kareler}
        _, tum = self.tp.pozisyon_iskeletleri(self.model, self.yolo, yakin)
        pozlar, kare_no = [p for _, p in tum], [int(n) for n, _ in tum]
        kh, kw = kareler[self.tp.TEMAS_KARESI].shape[:2]
        adaylar = [a[:2] for a in self.tp.aday_ikililer(pozlar, kare_no, kw, kh)]
        if kaydet and pozlar:
            yol = CIKTI / "pozlar" / f"{aid}.npz"
            yol.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(yol, pozlar=np.stack(pozlar), kare_no=np.array(kare_no, np.int16),
                                adaylar=np.array(adaylar, np.int16).reshape(-1, 2))
        if not adaylar:
            return {"durum": "ikili_yok"}
        _, sira, a_iz, b_iz = self.oz.adaylari_izle(self.model, kareler, pozlar, kare_no, adaylar)[0]
        ozellik = {k: float(v) for k, v in self.oz.ozellik_cikar(a_iz, b_iz).items()}
        return {"durum": "tamam", "secilen_aday": int(sira), **ozellik}


def kontrol(adet: int) -> None:
    akis = Akis()
    eski = pd.read_csv(akis.oz.OZELLIK_CSV, encoding="utf-8-sig")
    eski = eski[eski["kume"] == "egitim"].sample(adet, random_state=TOHUM).set_index("aksiyon_id")
    for aid in eski.index:
        bas = time.perf_counter()
        r = akis.isle(aid, kaydet=False)
        fark = max((abs(r[k] - eski.at[aid, k]) for k in akis.oz.OZELLIKLER
                    if not (np.isnan(r[k]) and pd.isna(eski.at[aid, k]))), default=0.0)
        print(f"{aid}: en büyük fark {fark:.4f}, {time.perf_counter() - bas:.1f} sn", flush=True)
    akis.kapat()


def calistir(asama: int) -> None:
    isler = liste().query("asama == @asama")
    biten = kayitlar()
    kalan = isler[~isler["aksiyon_id"].isin(biten)]
    print(f"Aşama {asama}: {len(isler)} pozisyon, biten {len(isler) - len(kalan)}, kalan {len(kalan)}", flush=True)
    if hasattr(ctypes, "windll"):
        ctypes.windll.kernel32.SetThreadExecutionState(UYANIK_KAL)
    akis, bas = Akis(), time.perf_counter()
    with KAYIT.open("a", encoding="utf-8") as f:
        f.write("\n" if KAYIT.stat().st_size else "")     # yarım kalmış satır varsa yenisine yapışmasın
        for n, s in enumerate(kalan.itertuples(), start=1):
            try:
                r = akis.isle(s.aksiyon_id, kaydet=True)
            except Exception as e:      # uzun koşu tek bozuk pozisyonda durmasın; hata kayda geçer
                r = {"durum": f"hata: {type(e).__name__}: {e}"}
            f.write(json.dumps({"aksiyon_id": s.aksiyon_id, "kume": "egitim", "kart": s.kart, **r}) + "\n")
            f.flush()
            os.fsync(f.fileno())
            if n % 25 == 0 or n == len(kalan):
                gecen = time.perf_counter() - bas
                print(f"  {n}/{len(kalan)}  {gecen / n:.1f} sn/pozisyon, kalan ~{gecen / n * (len(kalan) - n) / 60:.0f} dk", flush=True)
    akis.kapat()


def durum() -> None:
    tablo = liste()
    biten = kayitlar()
    tablo["durum"] = [biten.get(a, {}).get("durum", "bekliyor") for a in tablo["aksiyon_id"]]
    print(pd.crosstab([tablo["asama"], tablo["kart"]], tablo["durum"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kontrol", type=int, default=0)
    ap.add_argument("--asama", type=int, choices=(1, 2))
    ap.add_argument("--durum", action="store_true")
    args = ap.parse_args()
    if args.kontrol:
        kontrol(args.kontrol)
    if args.asama:
        calistir(args.asama)
    if args.durum:
        durum()


if __name__ == "__main__":
    main()
