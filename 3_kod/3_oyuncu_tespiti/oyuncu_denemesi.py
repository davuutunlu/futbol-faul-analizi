"""Oyuncu bölgeleri denemesi: 630 pozisyonun faul anı karesinde (kare_075) oyuncu kutularını bulur.

Ne yapar:
  1. Her karede saha maskesi (on_isleme.py) + oyuncu bölgeleri (oyuncu_bolgeleri.py) çalışır.
  2. Kare başına: Otsu eşiği, kutu sayısı, watershed ile bölünen (birleşik) kutu sayısı →
     5_sonuclar/tablolar/oyuncu_bolgeleri_olcumleri.csv
  3. Sınıf başına ortalamalar ekrana yazılır.
  4. Her sınıftan --ornek kadar pozisyon için 4 parçalı görsel (NDA: futbol_veri/oyuncu_ornekleri/):
     kutular (yeşil = tek oyuncu, turuncu = watershed ile bölünmüş) | çimden uzaklık | Otsu | temizlenmiş

Çalıştırma (PowerShell, proje klasöründe), ~2,5 dk:
  python 3_kod/3_oyuncu_tespiti/oyuncu_denemesi.py
  python 3_kod/3_oyuncu_tespiti/oyuncu_denemesi.py --ornek 6 --kare 81
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_on_isleme"))
from on_isleme import saha_maskesi  # noqa: E402
from oyuncu_bolgeleri import OyuncuSonucu, oyuncu_bolgeleri  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ortak"))
from yollar import VERI_KOK  # noqa: E402  (veri klasörü tek yerde: 3_kod/ortak/yollar.py)
SECIM_CSV = VERI_KOK / "secim.csv"
KARE_KOK = VERI_KOK / "kareler"
ORNEK_KOK = VERI_KOK / "oyuncu_ornekleri"            # NDA: OneDrive dışı
PROJE_KOK = Path(__file__).resolve().parents[2]
OLCUM_CSV = PROJE_KOK / "5_sonuclar" / "tablolar" / "oyuncu_bolgeleri_olcumleri.csv"

VARSAYILAN_KARE = 75
VARSAYILAN_ORNEK = 4
TOHUM = 42
PARCA_BOYUT = (640, 360)
JPEG_KALITE = 90
TEK_RENK, BIRLESIK_RENK = (0, 255, 0), (0, 140, 255)  # BGR
SINIF_SIRASI = ("kart_yok", "sari", "kirmizi")


@dataclass(frozen=True)
class Pozisyon:
    aksiyon_id: str
    kume_mvfoul: str
    action_id: str
    kart: str


def secimi_oku(yol: Path) -> list[Pozisyon]:
    if not yol.exists():
        sys.exit(f"Seçim dosyası yok: {yol} (önce secim_olustur.py çalışmalı)")
    with yol.open(encoding="utf-8-sig", newline="") as f:
        return [Pozisyon(s["aksiyon_id"], s["kume_mvfoul"], s["action_id"], s["kart"])
                for s in csv.DictReader(f)]


def ornekleri_sec(pozisyonlar: list[Pozisyon], sinif_basina: int) -> set[str]:
    rng = random.Random(TOHUM)
    gruplar: dict[str, list[Pozisyon]] = defaultdict(list)
    for p in pozisyonlar:
        gruplar[p.kart].append(p)
    secilen: set[str] = set()
    for kart in sorted(gruplar):
        grup = gruplar[kart]
        secilen.update(p.aksiyon_id for p in rng.sample(grup, min(sinif_basina, len(grup))))
    return secilen


def _parca(goruntu: np.ndarray, yazi: str) -> np.ndarray:
    if goruntu.ndim == 2:
        goruntu = cv2.cvtColor(goruntu, cv2.COLOR_GRAY2BGR)
    kopya = cv2.resize(goruntu, PARCA_BOYUT, interpolation=cv2.INTER_AREA)
    cv2.rectangle(kopya, (0, 0), (PARCA_BOYUT[0], 30), (0, 0, 0), cv2.FILLED)
    cv2.putText(kopya, yazi, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return kopya


def gorsel_olustur(kare: np.ndarray, kart: str, sonuc: OyuncuSonucu) -> np.ndarray:
    cizim = kare.copy()
    for k in sonuc.kutular:
        renk = BIRLESIK_RENK if k.birlesik else TEK_RENK
        cv2.rectangle(cizim, (k.x, k.y), (k.x + k.w, k.y + k.h), renk, 2)
    birlesik = sum(k.birlesik for k in sonuc.kutular)
    baslik = (f"[{kart}] YAKIN PLAN (ipucu), {len(sonuc.kutular)} kutu" if sonuc.yakin_plan
              else f"[{kart}] {len(sonuc.kutular)} kutu, {birlesik} bolunmus")
    ust = np.hstack([
        _parca(cizim, baslik),
        _parca(sonuc.uzaklik, "Cimden uzaklik (LAB)"),
    ])
    alt = np.hstack([
        _parca(sonuc.otsu_maske, f"Otsu  esik={sonuc.otsu_esik:.0f}"),
        _parca(sonuc.temiz_maske, "Acma + geri buyutme + sekil filtresi"),
    ])
    return np.vstack([ust, alt])


def jpeg_yaz(yol: Path, goruntu: np.ndarray) -> None:
    ok, veri = cv2.imencode(".jpg", goruntu, [cv2.IMWRITE_JPEG_QUALITY, JPEG_KALITE])
    if not ok:
        raise OSError(f"JPEG kodlanamadı: {yol}")
    yol.write_bytes(veri.tobytes())


def ozeti_yazdir(satirlar: list[dict]) -> None:
    gruplar: dict[str, list[dict]] = defaultdict(list)
    for s in satirlar:
        gruplar[s["kart"]].append(s)
        gruplar["TUMU"].append(s)
    print("(kutu istatistikleri sadece uzak plan ve sahası görünen karelerde)")
    print(f"\n{'sinif':<9}{'n':>5}{'yakin':>7}{'saha yok':>10}{'ort kutu':>10}{'medyan':>8}"
          f"{'0 kutu':>8}{'bolunmus%':>11}{'ort esik':>10}")
    for kart in [k for k in SINIF_SIRASI if k in gruplar] + ["TUMU"]:
        hepsi = gruplar[kart]
        g = [s for s in hepsi if not s["yakin_plan"] and not s["saha_yok"]]
        if not g:
            continue
        sayilar = np.array([s["kutu_sayisi"] for s in g])
        bolunmus = sum(s["birlesik_kutu"] > 0 for s in g)
        esikler = [s["otsu_esik"] for s in g if s["otsu_esik"] >= 0]
        print(f"{kart:<9}{len(hepsi):>5}{sum(s['yakin_plan'] for s in hepsi):>7}"
              f"{sum(s['saha_yok'] for s in hepsi):>10}{sayilar.mean():>10.1f}"
              f"{np.median(sayilar):>8.0f}{int((sayilar == 0).sum()):>8}"
              f"{100 * bolunmus / len(g):>11.1f}"
              f"{(np.mean(esikler) if esikler else float('nan')):>10.1f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kare", type=int, default=VARSAYILAN_KARE)
    ap.add_argument("--ornek", type=int, default=VARSAYILAN_ORNEK)
    args = ap.parse_args()

    pozisyonlar = secimi_oku(SECIM_CSV)
    ornekler = ornekleri_sec(pozisyonlar, args.ornek)
    ORNEK_KOK.mkdir(parents=True, exist_ok=True)

    satirlar: list[dict] = []
    eksik: list[str] = []
    for i, p in enumerate(pozisyonlar, 1):
        yol = KARE_KOK / p.kume_mvfoul / f"action_{p.action_id}" / f"kare_{args.kare:03d}.jpg"
        kare = cv2.imread(str(yol)) if yol.exists() else None
        if kare is None:
            eksik.append(p.aksiyon_id)
            continue
        sonuc = oyuncu_bolgeleri(kare, saha_maskesi(kare))
        satirlar.append({
            "aksiyon_id": p.aksiyon_id, "kart": p.kart,
            "saha_yok": int(sonuc.otsu_esik < 0),
            "yakin_plan": int(sonuc.yakin_plan),
            # Not: eşik, karenin kendi %99,5'lik değerine göre ölçeklenmiş haritada; kareler arası
            # karşılaştırma için değil, kayıt için tutuluyor
            "otsu_esik": round(sonuc.otsu_esik, 1),
            # kutu sayısı ≠ oyuncu sayısı (hakem, logo, bölünmüş oyuncu da sayılır); doğruluk etiketle ölçülecek
            "kutu_sayisi": len(sonuc.kutular),
            "birlesik_kutu": sum(k.birlesik for k in sonuc.kutular),
            "ort_kutu_alani": round(float(np.mean([k.alan for k in sonuc.kutular])), 1)
            if sonuc.kutular else "",
        })
        if p.aksiyon_id in ornekler:
            ad = f"{p.kart}_{p.kume_mvfoul}_action_{p.action_id}_kare{args.kare:03d}.jpg"
            jpeg_yaz(ORNEK_KOK / ad, gorsel_olustur(kare, p.kart, sonuc))
        if i % 100 == 0:
            print(f"  {i}/{len(pozisyonlar)} kare işlendi")

    if not satirlar:
        sys.exit("Hiç kare okunamadı; önce faul_karelerini_cikar.py çalışmalı.")
    OLCUM_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OLCUM_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        yazici = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        yazici.writeheader()
        yazici.writerows(satirlar)
    ozeti_yazdir(satirlar)
    print(f"\nİşlenen: {len(satirlar)}, eksik kare: {len(eksik)}")
    print(f"Ölçümler: {OLCUM_CSV}\nGörseller: {ORNEK_KOK} ({len(ornekler)} adet)")


if __name__ == "__main__":
    main()
