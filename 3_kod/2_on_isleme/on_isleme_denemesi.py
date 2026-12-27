"""Ön işleme denemesi: saha maskesi + histogram eşitleme + CLAHE, faul anı karesinde (kare_075).

Ne yapar:
  1. secim.csv'deki 630 pozisyonun her birinde kare_075.jpg'yi okur (faul anı).
  2. Her kareye on_isleme.py'deki saha maskesini, histogram eşitlemeyi ve CLAHE'yi uygular.
  3. Kare başına ölçümleri 5_sonuclar/tablolar/on_isleme_olcumleri.csv'ye yazar:
     saha oranı, çimin ton değeri, oyuncu adayı oranı, ham / eşitlenmiş / CLAHE kontrast ve entropi.
  4. Kart sınıfı başına ortalamaları ekrana ve on_isleme_ozet.csv'ye yazar.
  5. Her sınıftan --ornek kadar rastgele pozisyon için 6 parçalı karşılaştırma görseli çizer:
     ham | saha maskesi (yeşil boyalı) | oyuncu adayları
     hist. eşitleme | CLAHE | L kanalı histogramları (gri=ham, kırmızı=eşitleme, mavi=CLAHE)
     Görseller NDA nedeniyle OneDrive dışına yazılır: futbol_veri/on_isleme_ornekleri/.

Çalıştırma (PowerShell, proje klasöründe), ~1 dk:
  python 3_kod/2_on_isleme/on_isleme_denemesi.py
  python 3_kod/2_on_isleme/on_isleme_denemesi.py --ornek 6 --kare 81
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from on_isleme import (clahe_uygula, entropi, histogram_esitle, kontrast, parlaklik,
                       saha_maskesi)

# --- Yollar ve ayarlar ---------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ortak"))
from yollar import VERI_KOK  # noqa: E402  (veri klasörü tek yerde: 3_kod/ortak/yollar.py)
SECIM_CSV = VERI_KOK / "secim.csv"
KARE_KOK = VERI_KOK / "kareler"
ORNEK_KOK = VERI_KOK / "on_isleme_ornekleri"     # NDA: OneDrive dışı
PROJE_KOK = Path(__file__).resolve().parents[2]
TABLO_KOK = PROJE_KOK / "5_sonuclar" / "tablolar"
OLCUM_CSV = TABLO_KOK / "on_isleme_olcumleri.csv"
OZET_CSV = TABLO_KOK / "on_isleme_ozet.csv"

VARSAYILAN_KARE = 75
VARSAYILAN_ORNEK = 4             # sınıf başına görsel sayısı
TOHUM = 42
SAHA_YOK_ESIGI = 0.20            # saha bölgesi karenin %20'sinden azsa "saha görünmüyor" (yakın çekim vb.)
PARCA_BOYUT = (640, 360)         # görseldeki her parçanın genişlik x yüksekliği
JPEG_KALITE = 90
SINIF_SIRASI = ("kart_yok", "sari", "kirmizi")


@dataclass(frozen=True)
class Pozisyon:
    aksiyon_id: str
    kume_mvfoul: str
    action_id: str
    kart: str


@dataclass(frozen=True)
class Olcum:
    aksiyon_id: str
    kart: str
    saha_orani: float
    saha_var: int
    tepe_ton: float              # saha yoksa NaN (ortalamaya girmez)
    aday_orani: float            # saha yoksa NaN; saha çizgileri de dahil (henüz ayıklanmadı)
    kontrast_ham: float          # tüm kare (tribün, skor tabelası dahil)
    kontrast_esit: float
    kontrast_clahe: float
    kontrast_saha_ham: float     # sadece saha bölgesi içinde; saha yoksa NaN
    kontrast_saha_esit: float
    kontrast_saha_clahe: float
    entropi_ham: float
    entropi_esit: float
    entropi_clahe: float


# --- Girdi / çıktı ---------------------------------------------------------------
def secimi_oku(yol: Path) -> list[Pozisyon]:
    if not yol.exists():
        sys.exit(f"Seçim dosyası yok: {yol} (önce secim_olustur.py çalışmalı)")
    with yol.open(encoding="utf-8-sig", newline="") as f:
        satirlar = list(csv.DictReader(f))
    if not satirlar:
        sys.exit(f"Seçim dosyası boş: {yol}")
    return [Pozisyon(s["aksiyon_id"], s["kume_mvfoul"], s["action_id"], s["kart"])
            for s in satirlar]


def kare_yolu(p: Pozisyon, kare_no: int) -> Path:
    return KARE_KOK / p.kume_mvfoul / f"action_{p.action_id}" / f"kare_{kare_no:03d}.jpg"


def jpeg_yaz(yol: Path, goruntu: np.ndarray) -> None:
    ok, veri = cv2.imencode(".jpg", goruntu, [cv2.IMWRITE_JPEG_QUALITY, JPEG_KALITE])
    if not ok:
        raise OSError(f"JPEG kodlanamadı: {yol}")
    yol.write_bytes(veri.tobytes())


def csv_yaz(yol: Path, satirlar: list[dict]) -> None:
    yol.parent.mkdir(parents=True, exist_ok=True)
    with yol.open("w", encoding="utf-8-sig", newline="") as f:
        yazici = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        yazici.writeheader()
        yazici.writerows(satirlar)


# --- Ölçüm -----------------------------------------------------------------------
def olc(p: Pozisyon, kare: np.ndarray) -> tuple[Olcum, dict]:
    """Kareyi işler; ölçümü ve görselleştirme için ara görüntüleri döndürür."""
    saha = saha_maskesi(kare)
    esit = histogram_esitle(kare)
    clahe = clahe_uygula(kare)
    l_ham, l_esit, l_clahe = parlaklik(kare), parlaklik(esit), parlaklik(clahe)
    # Saha görünmüyorsa (yakın çekim vb.) sahaya bağlı ölçümler NaN: ortalamayı aşağı çekmesin
    saha_var = saha.saha_orani >= SAHA_YOK_ESIGI
    bolge = saha.saha_bolgesi
    nan = float("nan")

    def saha_kontrasti(l_kanali: np.ndarray) -> float:
        return round(kontrast(l_kanali, bolge), 2) if saha_var else nan

    aday_orani = np.count_nonzero(saha.aday_maske) / np.count_nonzero(bolge) if saha_var else nan
    olcum = Olcum(
        aksiyon_id=p.aksiyon_id, kart=p.kart,
        saha_orani=round(saha.saha_orani, 4),
        saha_var=int(saha_var),
        tepe_ton=float(saha.tepe_ton) if saha_var else nan,
        aday_orani=round(aday_orani, 4),
        kontrast_ham=round(kontrast(l_ham), 2),
        kontrast_esit=round(kontrast(l_esit), 2),
        kontrast_clahe=round(kontrast(l_clahe), 2),
        kontrast_saha_ham=saha_kontrasti(l_ham),
        kontrast_saha_esit=saha_kontrasti(l_esit),
        kontrast_saha_clahe=saha_kontrasti(l_clahe),
        entropi_ham=round(entropi(l_ham), 3),
        entropi_esit=round(entropi(l_esit), 3),
        entropi_clahe=round(entropi(l_clahe), 3),
    )
    ara = {"saha": saha, "esit": esit, "clahe": clahe, "l": (l_ham, l_esit, l_clahe)}
    return olcum, ara


# --- Görselleştirme --------------------------------------------------------------
def _etiketle(goruntu: np.ndarray, yazi: str) -> np.ndarray:
    kopya = cv2.resize(goruntu, PARCA_BOYUT, interpolation=cv2.INTER_AREA)
    cv2.rectangle(kopya, (0, 0), (PARCA_BOYUT[0], 30), (0, 0, 0), cv2.FILLED)
    cv2.putText(kopya, yazi, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2,
                cv2.LINE_AA)
    return kopya


def _maske_boya(kare: np.ndarray, maske: np.ndarray, renk: tuple[int, int, int]) -> np.ndarray:
    boyali = kare.copy()
    boyali[maske > 0] = (0.5 * boyali[maske > 0] + 0.5 * np.array(renk)).astype(np.uint8)
    return boyali


def _histogram_cizimi(l_kanallari: tuple[np.ndarray, ...]) -> np.ndarray:
    gen, yuk = PARCA_BOYUT
    tuval = np.full((yuk, gen, 3), 255, np.uint8)
    renkler = ((128, 128, 128), (0, 0, 220), (220, 0, 0))   # ham, eşitleme, CLAHE (BGR)
    histogramlar = [np.bincount(l.ravel(), minlength=256).astype(np.float64) for l in l_kanallari]
    tepe = max(h.max() for h in histogramlar) or 1.0
    xs = np.linspace(10, gen - 10, 256)
    for h, renk in zip(histogramlar, renkler):
        ys = yuk - 10 - (h / tepe) * (yuk - 50)
        noktalar = np.stack([xs, ys], axis=1).astype(np.int32)
        cv2.polylines(tuval, [noktalar], False, renk, 2, cv2.LINE_AA)
    return tuval


def _bolge_ciz(kare: np.ndarray, bolge: np.ndarray) -> np.ndarray:
    """Saha bölgesinin (saha_orani'nın ölçüldüğü alan) sınırını sarı çizgiyle çizer."""
    konturlar, _ = cv2.findContours(bolge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.drawContours(kare.copy(), konturlar, -1, (0, 255, 255), 4)


def gorsel_olustur(kare: np.ndarray, olcum: Olcum, ara: dict) -> np.ndarray:
    saha = ara["saha"]
    ust = np.hstack([
        _etiketle(kare, f"Ham  [{olcum.kart}]  kontrast {olcum.kontrast_ham}"),
        _etiketle(_bolge_ciz(_maske_boya(kare, saha.yesil_maske, (0, 255, 0)), saha.saha_bolgesi),
                  f"Saha maskesi  ton={saha.tepe_ton}  oran={olcum.saha_orani:.2f}"),
        _etiketle(cv2.cvtColor(saha.aday_maske, cv2.COLOR_GRAY2BGR),
                  f"Oyuncu adaylari  oran={olcum.aday_orani:.2f}"),
    ])
    alt = np.hstack([
        _etiketle(ara["esit"], f"Hist. esitleme  kontrast {olcum.kontrast_esit}"),
        _etiketle(ara["clahe"], f"CLAHE  kontrast {olcum.kontrast_clahe}"),
        _etiketle(_histogram_cizimi(ara["l"]), "L hist: gri=ham kirmizi=esit mavi=CLAHE"),
    ])
    return np.vstack([ust, alt])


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


# --- Özet ------------------------------------------------------------------------
def ozetle(olcumler: list[Olcum]) -> list[dict]:
    sayisal = [k for k in asdict(olcumler[0]) if k not in ("aksiyon_id", "kart")]
    gruplar: dict[str, list[Olcum]] = defaultdict(list)
    for o in olcumler:
        gruplar[o.kart].append(o)
        gruplar["TUMU"].append(o)
    sira = [k for k in SINIF_SIRASI if k in gruplar] + \
           sorted(k for k in gruplar if k not in SINIF_SIRASI and k != "TUMU") + ["TUMU"]
    ozet = []
    for kart in sira:
        grup = gruplar[kart]
        satir = {"kart": kart, "n": len(grup), "saha_yok": sum(1 - o.saha_var for o in grup)}
        for alan in sayisal:
            degerler = np.array([getattr(o, alan) for o in grup], dtype=np.float64)
            satir[alan] = round(float(np.nanmean(degerler)), 3) if np.isfinite(degerler).any() \
                else float("nan")
        ozet.append(satir)
    return ozet


def ozeti_yazdir(ozet: list[dict]) -> None:
    print(f"\n{'sinif':<9}{'n':>5}{'saha yok':>9}{'saha%':>7}{'aday%':>7}"
          f"{'kont ham':>10}{'esit':>6}{'clahe':>6}{'saha ham':>10}{'esit':>6}{'clahe':>6}"
          f"{'ent ham':>9}{'esit':>6}{'clahe':>6}")
    for s in ozet:
        print(f"{s['kart']:<9}{s['n']:>5}{s['saha_yok']:>9}{100 * s['saha_orani']:>7.1f}"
              f"{100 * s['aday_orani']:>7.1f}{s['kontrast_ham']:>10.1f}{s['kontrast_esit']:>6.1f}"
              f"{s['kontrast_clahe']:>6.1f}{s['kontrast_saha_ham']:>10.1f}"
              f"{s['kontrast_saha_esit']:>6.1f}{s['kontrast_saha_clahe']:>6.1f}"
              f"{s['entropi_ham']:>9.2f}{s['entropi_esit']:>6.2f}{s['entropi_clahe']:>6.2f}")


# --- Ana akış --------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kare", type=int, default=VARSAYILAN_KARE, help="kare numarası (63..87, tek)")
    ap.add_argument("--ornek", type=int, default=VARSAYILAN_ORNEK, help="sınıf başına görsel sayısı")
    args = ap.parse_args()

    pozisyonlar = secimi_oku(SECIM_CSV)
    ornekler = ornekleri_sec(pozisyonlar, args.ornek)
    ORNEK_KOK.mkdir(parents=True, exist_ok=True)

    olcumler: list[Olcum] = []
    eksik: list[str] = []
    for i, p in enumerate(pozisyonlar, 1):
        yol = kare_yolu(p, args.kare)
        kare = cv2.imread(str(yol)) if yol.exists() else None
        if kare is None:
            eksik.append(p.aksiyon_id)
            continue
        olcum, ara = olc(p, kare)
        olcumler.append(olcum)
        if p.aksiyon_id in ornekler:
            ad = f"{p.kart}_{p.kume_mvfoul}_action_{p.action_id}_kare{args.kare:03d}.jpg"
            jpeg_yaz(ORNEK_KOK / ad, gorsel_olustur(kare, olcum, ara))
        if i % 100 == 0:
            print(f"  {i}/{len(pozisyonlar)} kare işlendi")

    if not olcumler:
        sys.exit("Hiç kare okunamadı; önce faul_karelerini_cikar.py çalışmalı.")
    csv_yaz(OLCUM_CSV, [asdict(o) for o in olcumler])
    ozet = ozetle(olcumler)
    csv_yaz(OZET_CSV, ozet)
    ozeti_yazdir(ozet)

    print(f"\nİşlenen: {len(olcumler)}, eksik kare: {len(eksik)}")
    if eksik:
        print("  Eksik:", ", ".join(eksik[:20]) + (" ..." if len(eksik) > 20 else ""))
    print(f"Ölçümler: {OLCUM_CSV}\nÖzet:     {OZET_CSV}\nGörseller: {ORNEK_KOK} ({len(ornekler)} adet)")


if __name__ == "__main__":
    main()
