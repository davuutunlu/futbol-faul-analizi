"""Saha çizgileri denemesi (ders 7–9): Canny + Hough, Canny öncesi filtre karşılaştırması.

Ne yapar (630 pozisyonun kare_075'i):
  1. Saha maskesi + Otsu v2 oyuncu kutuları (beyaz formalar çizgi sanılmasın diye çizgi aramasından çıkarılır).
  2. Canny öncesi üç seçenek karşılaştırılır: filtre yok / Gauss 5x5 / medyan 5x5.
       kenar_orani_saha : saha içinde kenar pikseli oranı (çim + oyuncu + çizgi, eski ölçü)
       kenar_orani_cim  : sadece çimde (oyuncu kutuları ve çizgi adaylarının çevresi hariç) kenar oranı
                          = filtre sonrası kalan çim gürültüsü; düşük = temiz
       cizgi_kenar_orani: çizgi adaylarının hemen çevresinde kenar oranı = filtre çizgiyi koruyor mu;
                          yüksek = iyi (medyan ince uzak çizgileri silebilir, bu yüzden ayrı ölçülür)
       cizgi            : birleştirilmiş Hough çizgisi sayısı
     Asıl akış Gauss kullanır.
  3. Gauss ile: enine / boyuna çizgi sayısı, orta çizgi bulundu mu, ceza sahası köşesi bulundu mu.
     Ceza sahası sadece ipucu (doğruluğu ölçülmedi; bkz. saha_cizgileri.py "Bilinen sınır").
  4. Tablolar: 5_sonuclar/tablolar/saha_cizgileri_olcumleri.csv (kare başına),
     saha_cizgileri_ozet.csv (filtre başına).
     Görseller (NDA, OneDrive dışı): futbol_veri/cizgi_ornekleri/ — mavi = boyuna, kırmızı = enine,
     sarı = orta çizgi, yeşil = ceza sahası ön çizgisi; sol üstte ham Canny vs. çizgi adayları.

Çalıştırma (PowerShell, proje klasöründe), ~5–6 dk:
  python 3_kod/2_on_isleme/saha_cizgileri_denemesi.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

KOD_KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOD_KOK / "2_on_isleme"))
sys.path.insert(0, str(KOD_KOK / "3_oyuncu_tespiti"))
from on_isleme import saha_maskesi  # noqa: E402
from saha_cizgileri import CizgiSonucu, _elips, ham_canny, oyuncu_kutu_maskesi, saha_cizgileri  # noqa: E402
from oyuncu_bolgeleri import oyuncu_bolgeleri  # noqa: E402
from dogruluk_olc import KARE_KOK, csv_yaz, jpeg_yaz, zaman_degisimi_oku  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ortak"))
from yollar import VERI_KOK  # noqa: E402  (veri klasörü tek yerde: 3_kod/ortak/yollar.py)
SECIM_CSV = VERI_KOK / "secim.csv"
GORSEL_KOK = VERI_KOK / "cizgi_ornekleri"            # NDA: OneDrive dışı
TABLO_KOK = Path(__file__).resolve().parents[2] / "5_sonuclar" / "tablolar"
KARE_CSV = TABLO_KOK / "saha_cizgileri_olcumleri.csv"
OZET_CSV = TABLO_KOK / "saha_cizgileri_ozet.csv"

FILTRELER = ("yok", "gauss", "medyan")
ANA_FILTRE = "gauss"
CIM_DISI_GENISLETME = 21    # px; çizgi adayının bu kadar çevresi çim ölçüsüne girmez
CIZGI_YAKINI_GENISLETME = 7  # px; çizgi kenarları adayın bu kadar çevresinde aranır
GORSEL_ARALIGI = 60          # her 60. kare görsel (630 karede ~11 görsel)
RENK_BOYUNA, RENK_ENINE = (255, 0, 0), (0, 0, 255)
RENK_ORTA, RENK_CEZA = (0, 255, 255), (0, 255, 0)


def secimi_oku() -> list[tuple[str, str]]:
    if not SECIM_CSV.exists():
        sys.exit(f"Seçim dosyası yok: {SECIM_CSV}")
    with SECIM_CSV.open(encoding="utf-8-sig", newline="") as f:
        return [(s["aksiyon_id"], s["kart"]) for s in csv.DictReader(f)]


def _p(c) -> tuple[tuple[int, int], tuple[int, int]]:
    return (int(c[0]), int(c[1])), (int(c[2]), int(c[3]))


def gorsel(kare: np.ndarray, r: CizgiSonucu, ham_kenar: np.ndarray, baslik: str) -> np.ndarray:
    cizim = kare.copy()
    for c in r.boyuna:
        cv2.line(cizim, *_p(c), RENK_BOYUNA, 3, cv2.LINE_AA)
    for c in r.enine:
        cv2.line(cizim, *_p(c), RENK_ENINE, 3, cv2.LINE_AA)
    if r.orta_cizgi:
        cv2.line(cizim, *_p(r.orta_cizgi), RENK_ORTA, 5, cv2.LINE_AA)
    if r.ceza_sahasi:
        cv2.line(cizim, *_p(r.ceza_sahasi.on_cizgi), RENK_CEZA, 6, cv2.LINE_AA)
    h, w = kare.shape[:2]
    kucuk = (w // 4, h // 4)
    ek = np.hstack([cv2.resize(cv2.cvtColor(ham_kenar, cv2.COLOR_GRAY2BGR), kucuk),
                    cv2.resize(cv2.cvtColor(r.kenarlar, cv2.COLOR_GRAY2BGR), kucuk)])
    cizim[40:40 + ek.shape[0], :ek.shape[1]] = ek
    cv2.rectangle(cizim, (0, 0), (w, 34), (0, 0, 0), cv2.FILLED)
    cv2.putText(cizim, baslik, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return cizim


def _oran(kenar: np.ndarray, bolge: np.ndarray) -> float | None:
    n = int(bolge.sum())
    return round(float(np.count_nonzero(kenar[bolge])) / n, 4) if n else None


def kare_olc(aid: str, kart: str, kare: np.ndarray, sira: int) -> list[dict] | None:
    """None: karede saha yok (yakın çekim), ölçülmez."""
    saha = saha_maskesi(kare)
    if not np.any(saha.saha_bolgesi):
        return None
    kutular = oyuncu_bolgeleri(kare, saha, zaman_degisimi=zaman_degisimi_oku(aid)).kutular
    haric = oyuncu_kutu_maskesi(kare.shape[:2], kutular)
    ic = saha.saha_bolgesi > 0
    oyuncu_disi = ic & (haric == 0)
    satirlar = []
    for f in FILTRELER:
        ham = ham_canny(kare, f)
        r = saha_cizgileri(kare, saha.saha_bolgesi, haric, on_filtre=f)
        cim = oyuncu_disi & (cv2.dilate(r.aday_maske, _elips(CIM_DISI_GENISLETME)) == 0)
        cizgi_yakini = oyuncu_disi & (cv2.dilate(r.aday_maske, _elips(CIZGI_YAKINI_GENISLETME)) > 0)
        satirlar.append({
            "aksiyon_id": aid, "kart": kart, "filtre": f,
            "kenar_orani_saha": _oran(ham, ic),
            "kenar_orani_cim": _oran(ham, cim),
            "cizgi_kenar_orani": _oran(ham, cizgi_yakini),
            "cizgi": len(r.cizgiler), "enine": len(r.enine), "boyuna": len(r.boyuna),
            "orta_cizgi": int(r.orta_cizgi is not None), "ceza_sahasi": int(r.ceza_sahasi is not None),
        })
        if f == ANA_FILTRE and sira % GORSEL_ARALIGI == 0:
            GORSEL_KOK.mkdir(parents=True, exist_ok=True)
            baslik = f"{aid} ({kart}): {len(r.cizgiler)} cizgi, orta={r.orta_cizgi is not None}, " \
                     f"ceza={r.ceza_sahasi is not None}"
            jpeg_yaz(GORSEL_KOK / f"{aid.replace('/', '_')}.jpg", gorsel(kare, r, ham, baslik))
    return satirlar


def _ort(g: list[dict], anahtar: str) -> float | None:
    v = [s[anahtar] for s in g if s[anahtar] is not None]
    return round(float(np.mean(v)), 4) if v else None


def ozetle(satirlar: list[dict]) -> list[dict]:
    ozet = []
    for f in FILTRELER:
        g = [s for s in satirlar if s["filtre"] == f]
        ozet.append({
            "filtre": f, "kare": len(g),
            "kenar_orani_saha": _ort(g, "kenar_orani_saha"),
            "kenar_orani_cim": _ort(g, "kenar_orani_cim"),
            "cizgi_kenar_orani": _ort(g, "cizgi_kenar_orani"),
            "kare_basina_cizgi": round(float(np.mean([s["cizgi"] for s in g])), 2),
            "kare_basina_enine": round(float(np.mean([s["enine"] for s in g])), 2),
            "kare_basina_boyuna": round(float(np.mean([s["boyuna"] for s in g])), 2),
            "cizgisiz_kare": sum(1 for s in g if s["cizgi"] == 0),
            "orta_cizgi_kare": sum(s["orta_cizgi"] for s in g),
            "ceza_sahasi_kare": sum(s["ceza_sahasi"] for s in g),
        })
    return ozet


def main() -> None:
    secim = secimi_oku()
    satirlar: list[dict] = []
    okunamayan = 0
    sahasiz: list[str] = []
    for i, (aid, kart) in enumerate(secim):
        kare = cv2.imread(str(KARE_KOK / aid / "kare_075.jpg"))
        if kare is None:
            okunamayan += 1
            continue
        olcum = kare_olc(aid, kart, kare, i)
        if olcum is None:
            sahasiz.append(aid)
        else:
            satirlar.extend(olcum)
        print(f"\r  {i + 1}/{len(secim)}", end="", flush=True)
    print()
    if okunamayan:
        print(f"UYARI: {okunamayan} kare okunamadı")
    if sahasiz:
        print(f"UYARI: {len(sahasiz)} karede saha yok (yakın çekim), ölçülmedi: {', '.join(sahasiz)}")
    if not satirlar:
        sys.exit("Ölçülecek kare yok.")
    csv_yaz(KARE_CSV, satirlar)
    ozet = ozetle(satirlar)
    csv_yaz(OZET_CSV, ozet)
    anahtarlar = list(ozet[0].keys())
    print("  ".join(f"{a:>18}" for a in anahtarlar))
    for s in ozet:
        print("  ".join(f"{str(s[a]):>18}" for a in anahtarlar))
    print(f"\nTablolar: {KARE_CSV.name}, {OZET_CSV.name}; görseller: {GORSEL_KOK}")


if __name__ == "__main__":
    main()
