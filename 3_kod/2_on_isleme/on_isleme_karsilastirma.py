"""Ön işleme karşılaştırması: gama (ders 4–5), hist. eşitleme / CLAHE (ders 6), Gauss / medyan (ders 7–9).

İki ölçüm yapar:
  A) GAMA ile ışık dengeleme (630 pozisyonun kare_075'i):
     Her karede saha içinin ortalama parlaklığı (L) ölçülür. Maçlar farklı stadyum / hava / saatte
     oynandığı için bu değer kareden kareye çok değişir. Uyarlamalı gama her kareye ayrı bir gama seçip
     saha parlaklığını aynı hedefe çeker. Ölçüt: kareler arası parlaklık farkı (std ve 5–95 yüzdelik aralığı)
     ham → sabit gama → uyarlamalı gama. Gürültü ile ilgisi yok, sadece ışık farkı.
  B) Oyuncu tespitine ETKİSİ (elle işaretlenmiş 50 kare, 708 kişi):
     Her ön işleme kareye uygulanır, sonra aynı Otsu v2 yöntemi (saha maskesi dahil) çalıştırılır ve
     dogruluk_olc.py ile aynı kurallarla puanlanır (kişi noktası kutu içinde = isabet).
     Logo filtresinin zamansal haritası ham karelerden hesaplanır (hepsinde aynı, adil olsun).
     Not: Otsu yöntemi içeride zaten 3x3 Gauss kullanıyor; buradaki filtreler onun önüne eklenir.
  C) Rapor için örnek görsel (NDA, OneDrive dışı): futbol_veri/on_isleme_karsilastirma/
     bir oyuncunun 4x büyütülmüş kırpması ham / gama / CLAHE / Gauss / medyan yan yana.

Çıktılar (5_sonuclar/tablolar/):
  gama_isik_dengeleme.csv        A ölçümünün özeti
  on_isleme_tespit_etkisi.csv    B ölçümü: ön işleme başına duyarlılık, kesinlik, F1, faul ikilisi

Çalıştırma (PowerShell, proje klasöründe), ~2–3 dk:
  python 3_kod/2_on_isleme/on_isleme_karsilastirma.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

KOD_KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOD_KOK / "2_on_isleme"))
sys.path.insert(0, str(KOD_KOK / "3_oyuncu_tespiti"))
from on_isleme import (clahe_uygula, gama_uygula, gauss_filtre, histogram_esitle,  # noqa: E402
                       medyan_filtre, parlaklik, saha_maskesi, uyarlamali_gama)
from oyuncu_bolgeleri import oyuncu_bolgeleri  # noqa: E402
from dogruluk_olc import (ETIKET_CSV, KARE_KOK, KARE_LISTESI_CSV, KareSonucu, csv_yaz,  # noqa: E402
                          eslestir, etiketleri_oku, jpeg_yaz, kartlari_oku, zaman_degisimi_oku)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ortak"))
from yollar import VERI_KOK  # noqa: E402  (veri klasörü tek yerde: 3_kod/ortak/yollar.py)
SECIM_CSV = VERI_KOK / "secim.csv"
GORSEL_KOK = VERI_KOK / "on_isleme_karsilastirma"      # NDA: OneDrive dışı
TABLO_KOK = Path(__file__).resolve().parents[2] / "5_sonuclar" / "tablolar"
GAMA_CSV = TABLO_KOK / "gama_isik_dengeleme.csv"
TESPIT_CSV = TABLO_KOK / "on_isleme_tespit_etkisi.csv"

SABIT_GAMALAR = (0.7, 1.4)
ORNEK_KIRPMA = 64          # px; örnek görselde oyuncu çevresinden kırpılan kare
ORNEK_BUYUTME = 4
ORNEK_SAYISI = 3


def _uyarlamali(kare: np.ndarray) -> np.ndarray:
    return uyarlamali_gama(kare, saha_maskesi(kare).saha_bolgesi)[0]


ON_ISLEMELER: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "ham": lambda k: k,
    "gama_0.7": lambda k: gama_uygula(k, 0.7),
    "gama_1.4": lambda k: gama_uygula(k, 1.4),
    "gama_uyarlamali": _uyarlamali,
    "hist_esitleme": histogram_esitle,
    "clahe": clahe_uygula,
    "gauss_5": gauss_filtre,
    "medyan_5": medyan_filtre,
}


# --- A) Gama ile ışık dengeleme ---------------------------------------------------
def saha_parlakligi(kare: np.ndarray, bolge: np.ndarray) -> float:
    l = parlaklik(kare)
    return float(l[bolge > 0].mean()) if np.any(bolge) else float("nan")


def gama_olcumu() -> list[dict]:
    with SECIM_CSV.open(encoding="utf-8-sig", newline="") as f:
        kimlikler = [s["aksiyon_id"] for s in csv.DictReader(f)]
    degerler: dict[str, list[float]] = {"ham": [], **{f"gama_{g}": [] for g in SABIT_GAMALAR},
                                        "gama_uyarlamali": []}
    gamalar: list[float] = []
    okunamayan, sahasiz = 0, 0
    for i, aid in enumerate(kimlikler, start=1):
        kare = cv2.imread(str(KARE_KOK / aid / "kare_075.jpg"))
        if kare is None:
            okunamayan += 1
            continue
        bolge = saha_maskesi(kare).saha_bolgesi    # aynı bölge her sürümde ölçülür
        if not np.any(bolge):
            sahasiz += 1
            continue
        degerler["ham"].append(saha_parlakligi(kare, bolge))
        for g in SABIT_GAMALAR:
            degerler[f"gama_{g}"].append(saha_parlakligi(gama_uygula(kare, g), bolge))
        duzeltilmis, gama = uyarlamali_gama(kare, bolge)
        gamalar.append(gama)
        degerler["gama_uyarlamali"].append(saha_parlakligi(duzeltilmis, bolge))
        print(f"\r  A) gama: {i}/{len(kimlikler)}", end="", flush=True)
    print()
    _atlananlari_yazdir("A", okunamayan, sahasiz)
    if not gamalar:
        sys.exit("A) Ölçülecek kare yok.")
    satirlar = []
    for ad, d in degerler.items():
        a = np.array(d)
        satirlar.append({"surum": ad, "kare": a.size, "saha_L_ort": round(float(a.mean()), 1),
                         "kareler_arasi_std": round(float(a.std()), 1),
                         "yuzdelik_5": round(float(np.percentile(a, 5)), 1),
                         "yuzdelik_95": round(float(np.percentile(a, 95)), 1),
                         "aralik_5_95": round(float(np.percentile(a, 95) - np.percentile(a, 5)), 1)})
    g = np.array(gamalar)
    satirlar.append({"surum": "secilen_gama_dagilimi", "kare": g.size, "saha_L_ort": round(float(g.mean()), 2),
                     "kareler_arasi_std": round(float(g.std()), 2),
                     "yuzdelik_5": round(float(np.percentile(g, 5)), 2),
                     "yuzdelik_95": round(float(np.percentile(g, 95)), 2),
                     "aralik_5_95": round(float(np.percentile(g, 95) - np.percentile(g, 5)), 2)})
    return satirlar


# --- B) Oyuncu tespitine etkisi ----------------------------------------------------
def tespit_olcumu() -> list[dict]:
    etiketler = etiketleri_oku(ETIKET_CSV)
    kartlar = kartlari_oku(KARE_LISTESI_CSV)
    sonuclar: dict[str, list[KareSonucu]] = {ad: [] for ad in ON_ISLEMELER}
    okunamayan = 0
    for i, (aid, noktalar) in enumerate(etiketler.items(), start=1):
        kare = cv2.imread(str(KARE_KOK / aid / "kare_075.jpg"))
        if kare is None:
            okunamayan += 1
            continue
        degisim = zaman_degisimi_oku(aid)
        for ad, islem in ON_ISLEMELER.items():
            k = islem(kare)
            kutular = oyuncu_bolgeleri(k, saha_maskesi(k), zaman_degisimi=degisim).kutular
            sonuclar[ad].append(eslestir(aid, kartlar.get(aid, "?"), ad, noktalar,
                                         [(b.x, b.y, b.w, b.h) for b in kutular]))
        print(f"\r  B) tespit: {i}/{len(etiketler)}", end="", flush=True)
    print()
    _atlananlari_yazdir("B", okunamayan, 0)
    return [_ozet_satiri(ad, grup) for ad, grup in sonuclar.items()]


def _atlananlari_yazdir(bolum: str, okunamayan: int, sahasiz: int) -> None:
    if okunamayan:
        print(f"UYARI ({bolum}): {okunamayan} kare okunamadı")
    if sahasiz:
        print(f"UYARI ({bolum}): {sahasiz} karede saha yok (yakın çekim), ölçülmedi")


def _ozet_satiri(ad: str, grup: list[KareSonucu]) -> dict:
    kisi, kutu = sum(s.kisi for s in grup), sum(s.kutu for s in grup)
    isabet, yanlis = sum(s.isabet for s in grup), sum(s.yanlis_alarm for s in grup)
    duy = isabet / kisi if kisi else float("nan")
    kes = (kutu - yanlis) / kutu if kutu else float("nan")
    # kişi ya da kutu yoksa duy/kes NaN olur; NaN "doğru" sayıldığı için açıkça kontrol edilir
    f1 = 2 * duy * kes / (duy + kes) if kisi and kutu and duy + kes > 0 else 0.0
    faullu = [s for s in grup if s.faul_ikisi_bulundu is not None]
    return {"on_isleme": ad, "kare": len(grup), "kisi": kisi, "kutu": kutu, "isabet": isabet,
            "yanlis_alarm": yanlis, "birlesik_kutu": sum(s.birlesik for s in grup),
            "duyarlilik": round(duy, 3), "kesinlik": round(kes, 3), "f1": round(f1, 3),
            "faul_karesi": len(faullu),
            "faul_ikisi_bulundu": sum(bool(s.faul_ikisi_bulundu) for s in faullu),
            "faul_ayni_kutuda": sum(bool(s.faul_ayni_kutuda) for s in faullu)}


# --- C) Örnek görsel ---------------------------------------------------------------
def _etiketli(goruntu: np.ndarray, yazi: str) -> np.ndarray:
    g = goruntu.copy()
    cv2.rectangle(g, (0, 0), (g.shape[1], 22), (0, 0, 0), cv2.FILLED)
    cv2.putText(g, yazi, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return g


def ornek_gorseller() -> None:
    GORSEL_KOK.mkdir(parents=True, exist_ok=True)
    etiketler = etiketleri_oku(ETIKET_CSV)
    for aid, noktalar in list(etiketler.items())[:ORNEK_SAYISI]:
        kare = cv2.imread(str(KARE_KOK / aid / "kare_075.jpg"))
        faul = [n for n in noktalar if n.faul] or noktalar
        if kare is None or not faul:
            continue
        h, w = kare.shape[:2]
        x0 = int(np.clip(faul[0].x - ORNEK_KIRPMA // 2, 0, w - ORNEK_KIRPMA))
        y0 = int(np.clip(faul[0].y - ORNEK_KIRPMA // 2, 0, h - ORNEK_KIRPMA))
        parcalar = []
        for ad in ("ham", "gama_uyarlamali", "clahe", "gauss_5", "medyan_5"):
            kirp = ON_ISLEMELER[ad](kare)[y0:y0 + ORNEK_KIRPMA, x0:x0 + ORNEK_KIRPMA]
            buyuk = cv2.resize(kirp, None, fx=ORNEK_BUYUTME, fy=ORNEK_BUYUTME, interpolation=cv2.INTER_NEAREST)
            parcalar.append(_etiketli(buyuk, ad))
        jpeg_yaz(GORSEL_KOK / f"{aid.replace('/', '_')}.jpg", np.hstack(parcalar))


# --- Ana akış ----------------------------------------------------------------------
def _tablo_yazdir(satirlar: list[dict], sutunlar: tuple[str, ...]) -> None:
    print("  ".join(f"{s:>18}" for s in sutunlar))
    for r in satirlar:
        print("  ".join(f"{str(r[s]):>18}" for s in sutunlar))


def main() -> None:
    if not SECIM_CSV.exists():
        sys.exit(f"Seçim dosyası yok: {SECIM_CSV}")
    gama = gama_olcumu()
    csv_yaz(GAMA_CSV, gama)
    tespit = tespit_olcumu()
    csv_yaz(TESPIT_CSV, tespit)
    ornek_gorseller()

    print(f"\nA) Saha parlaklığı (L, 0–255), {gama[0]['kare']} kare "
          "(uyarlamalı gamanın düşük std'si tasarım gereği = sağlama kontrolü; asıl kanıt B tablosu):")
    _tablo_yazdir(gama, ("surum", "saha_L_ort", "kareler_arasi_std", "aralik_5_95"))
    print(f"\nB) Otsu v2 oyuncu tespitine etkisi, {tespit[0]['kare']} kare:")
    _tablo_yazdir(tespit, ("on_isleme", "isabet", "yanlis_alarm", "duyarlilik", "kesinlik", "f1",
                           "faul_ikisi_bulundu", "faul_ayni_kutuda"))
    print(f"\nTablolar: {GAMA_CSV.name}, {TESPIT_CSV.name}; örnek görseller: {GORSEL_KOK}")


if __name__ == "__main__":
    main()
