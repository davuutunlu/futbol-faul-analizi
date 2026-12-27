"""Faul anı karelerini çıkar: seçilen MVFoul pozisyonlarının clip_0'ından 13 kare alır.

Ne yapar:
  1. secim.csv'yi okur (dengeli alt küme: aksiyon_id, kume_mvfoul, action_id, kart, kume, ...).
  2. Her pozisyonun clip_0.mp4'ünden (canlı yayın açısı, 720p, 25 fps) faul anı çevresindeki
     63..87. kareleri 2'şer adımla alır (13 kare). Faul anı ≈ 75. kare; MVFoul/VARS
     referansı da 63–87 aralığını kullanır.
     Video bir kez 63. kareye konumlanır, sonra kareler SIRAYLA okunur (H.264'te her kare
     için ayrı ayrı atlamak yanlış kareye düşebilir).
  3. Kareleri JPEG (kalite 95) olarak futbol_veri/kareler/<kume_mvfoul>/action_<id>/kare_063.jpg
     ... biçiminde kaydeder (NDA: kareler OneDrive'a GİRMEZ).
  4. Klasöründe 13 karenin hepsi olan pozisyonları atlar (yarıda kalırsa tekrar çalıştırılabilir).
     Video yoksa, açılamazsa ya da eksik kare verirse not eder ve devam eder.
  5. (kume, kart) başına pozisyon / başarılı / eksik sayılarını
     5_sonuclar/tablolar/kare_cikarma_raporu.csv'ye yazar; eksik aksiyonları ekrana basar.

Çalıştırma (PowerShell, proje klasöründe):
  python 3_kod/1_veri_toplama/faul_karelerini_cikar.py
  python 3_kod/1_veri_toplama/faul_karelerini_cikar.py --secim deneme.csv --cikti $env:TEMP\\kareler --rapor $env:TEMP\\rapor.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2

# --- Yollar ve ayarlar ---------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ortak"))
from yollar import VERI_KOK  # noqa: E402  (veri klasörü tek yerde: 3_kod/ortak/yollar.py)
SECIM_CSV = VERI_KOK / "secim.csv"
VIDEO_KOK = VERI_KOK / "mvfoul_720p"
KARE_KOK = VERI_KOK / "kareler"                 # NDA: OneDrive dışı
PROJE_KOK = Path(__file__).resolve().parents[2]
RAPOR_CSV = PROJE_KOK / "5_sonuclar" / "tablolar" / "kare_cikarma_raporu.csv"

KLIP_ADI = "clip_0.mp4"                         # canlı yayın açısı
BASLANGIC_KARE = 63
BITIS_KARE = 87                                 # dahil
ADIM = 2
KARE_NOLARI = tuple(range(BASLANGIC_KARE, BITIS_KARE + 1, ADIM))   # 13 kare
JPEG_KALITE = 95
GEREKLI_SUTUNLAR = ("aksiyon_id", "kume_mvfoul", "action_id", "kart", "kume")


@dataclass(frozen=True)
class Pozisyon:
    aksiyon_id: str
    kume_mvfoul: str
    action_id: str
    kart: str
    kume: str


@dataclass(frozen=True)
class Sonuc:
    pozisyon: Pozisyon
    basarili: bool
    atlandi: bool
    neden: str


# --- Girdi ---------------------------------------------------------------------
def secimi_oku(yol: Path) -> list[Pozisyon]:
    if not yol.exists():
        sys.exit(f"Seçim dosyası yok: {yol}\n"
                 "Önce dengeli alt küme seçimi bitmeli (secim.csv yazılıyor olabilir).")
    with yol.open(encoding="utf-8-sig", newline="") as f:
        okuyucu = csv.DictReader(f)
        eksik = [s for s in GEREKLI_SUTUNLAR if s not in (okuyucu.fieldnames or [])]
        if eksik:
            sys.exit(f"Seçim dosyasında sütun eksik: {', '.join(eksik)} ({yol})")
        satirlar = list(okuyucu)
    if not satirlar:
        sys.exit(f"Seçim dosyası boş: {yol}")
    return [Pozisyon(s["aksiyon_id"], s["kume_mvfoul"], s["action_id"], s["kart"], s["kume"])
            for s in satirlar]


def klip_yolu(p: Pozisyon) -> Path:
    return VIDEO_KOK / p.kume_mvfoul / f"action_{p.action_id}" / KLIP_ADI


def cikti_klasoru(cikti_kok: Path, p: Pozisyon) -> Path:
    return cikti_kok / p.kume_mvfoul / f"action_{p.action_id}"


def kare_dosyasi(klasor: Path, kare_no: int) -> Path:
    return klasor / f"kare_{kare_no:03d}.jpg"


def zaten_tamam(klasor: Path) -> bool:
    return all(kare_dosyasi(klasor, n).exists() for n in KARE_NOLARI)


# --- Kare çıkarma --------------------------------------------------------------
def _jpeg_yaz(yol: Path, kare) -> bool:
    """Önce geçici dosyaya yazıp sonra adını değiştirir: yarıda kesilirse bozuk JPEG 'tamam' sayılmaz."""
    ok, veri = cv2.imencode(".jpg", kare, [cv2.IMWRITE_JPEG_QUALITY, JPEG_KALITE])
    if not ok:
        return False
    gecici = yol.with_suffix(".tmp")
    gecici.write_bytes(veri.tobytes())
    os.replace(gecici, yol)
    return True



def kareleri_cikar(klip: Path, klasor: Path) -> tuple[int, str]:
    """Klipten KARE_NOLARI karelerini sırayla okuyup kaydeder. (kaydedilen sayı, hata) döner."""
    if not klip.exists():
        return 0, "video yok"
    cap = cv2.VideoCapture(str(klip))
    if not cap.isOpened():
        return 0, "video açılamadı"
    klasor.mkdir(parents=True, exist_ok=True)
    kaydedilen = 0
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, BASLANGIC_KARE)   # tek konumlanma
        for kare_no in range(BASLANGIC_KARE, BITIS_KARE + 1):
            ok, kare = cap.read()
            if not ok:
                break
            if kare_no not in KARE_NOLARI:
                continue
            if not _jpeg_yaz(kare_dosyasi(klasor, kare_no), kare):
                return kaydedilen, f"yazılamadı: kare {kare_no}"
            kaydedilen += 1
    finally:
        cap.release()
    if kaydedilen < len(KARE_NOLARI):
        return kaydedilen, f"eksik kare ({kaydedilen}/{len(KARE_NOLARI)})"
    return kaydedilen, ""


def pozisyonu_isle(p: Pozisyon, cikti_kok: Path) -> Sonuc:
    klasor = cikti_klasoru(cikti_kok, p)
    if zaten_tamam(klasor):
        return Sonuc(p, basarili=True, atlandi=True, neden="")
    _, hata = kareleri_cikar(klip_yolu(p), klasor)
    return Sonuc(p, basarili=not hata, atlandi=False, neden=hata)


# --- Rapor ---------------------------------------------------------------------
def rapor_satirlari(sonuclar: list[Sonuc]) -> list[dict]:
    toplam = Counter((s.pozisyon.kume, s.pozisyon.kart) for s in sonuclar)
    basarili = Counter((s.pozisyon.kume, s.pozisyon.kart) for s in sonuclar if s.basarili)
    return [{"kume": kume, "kart": kart, "pozisyon": n,
             "basarili": basarili[(kume, kart)], "eksik": n - basarili[(kume, kart)]}
            for (kume, kart), n in sorted(toplam.items())]


def raporu_yaz(satirlar: list[dict], yol: Path) -> None:
    yol.parent.mkdir(parents=True, exist_ok=True)
    with yol.open("w", encoding="utf-8-sig", newline="") as f:
        yazici = csv.DictWriter(f, fieldnames=["kume", "kart", "pozisyon", "basarili", "eksik"])
        yazici.writeheader()
        yazici.writerows(satirlar)


def ozeti_bas(sonuclar: list[Sonuc], satirlar: list[dict], rapor: Path) -> None:
    atlanan = sum(s.atlandi for s in sonuclar)
    basarisiz = [s for s in sonuclar if not s.basarili]
    print("\nÖZET")
    for r in satirlar:
        print(f"  {r['kume']:<10} {r['kart']:<9} pozisyon={r['pozisyon']:<4} "
              f"basarili={r['basarili']:<4} eksik={r['eksik']}")
    print(f"  Toplam: {len(sonuclar)} pozisyon, {len(sonuclar) - len(basarisiz)} başarılı "
          f"({atlanan} zaten vardı), {len(basarisiz)} eksik")
    if basarisiz:
        print("\nEksik kalan aksiyonlar:")
        for s in basarisiz:
            print(f"  {s.pozisyon.aksiyon_id}: {s.neden}")
    print(f"\nRapor: {rapor}")


def main() -> None:
    ap = argparse.ArgumentParser(description="MVFoul faul anı karelerini çıkar")
    ap.add_argument("--secim", type=Path, default=SECIM_CSV, help="seçim CSV'si")
    ap.add_argument("--cikti", type=Path, default=KARE_KOK, help="karelerin kök klasörü")
    ap.add_argument("--rapor", type=Path, default=RAPOR_CSV, help="rapor CSV yolu")
    args = ap.parse_args()

    pozisyonlar = secimi_oku(args.secim)
    print(f"{len(pozisyonlar)} pozisyon, her birinden {len(KARE_NOLARI)} kare "
          f"({BASLANGIC_KARE}..{BITIS_KARE}, adım {ADIM}) -> {args.cikti}", flush=True)

    sonuclar: list[Sonuc] = []
    try:
        for i, p in enumerate(pozisyonlar, 1):
            sonuc = pozisyonu_isle(p, args.cikti)
            durum = "atlandı (zaten var)" if sonuc.atlandi else (sonuc.neden or "tamam")
            print(f"[{i}/{len(pozisyonlar)}] {p.aksiyon_id} ({p.kart}): {durum}", flush=True)
            sonuclar.append(sonuc)
    finally:   # beklenmedik hata olsa da o ana kadarki rapor yazılır
        if sonuclar:
            satirlar = rapor_satirlari(sonuclar)
            raporu_yaz(satirlar, args.rapor)
            ozeti_bas(sonuclar, satirlar, args.rapor)


if __name__ == "__main__":
    main()
