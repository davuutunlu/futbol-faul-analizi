"""Dengeli alt küme seçimi: secim.csv'yi oluşturur.

Ne yapar:
  1. futbol_veri/mvfoul/mvfoul_etiketler.csv'yi okur ve her pozisyona 24 Kasım tanımıyla sınıf verir:
       kart_yok = "Offence" + şiddet 1,  sari = şiddet 3,  kirmizi = şiddet 4 veya 5 ("ağır faul").
     "No offence", "Between", şiddet 2 ve boş etiketler ayıklanır.
  2. MVFoul'un RESMÎ train/valid/test bölmesini korur (aynı faulün tüm kamera açıları aynı
     pozisyon klasöründe olduğu için kümeler arasında sızıntı olmaz).
  3. Her kümede kırmızıların HEPSİNİ alır; sarı ve kart yoktan kırmızı sayısının ORAN katı kadar
     rastgele seçer (sabit tohum, tekrar çalıştırınca aynı seçim).
  4. Seçimden ÖNCE 720p clip_0 videosu bozuk olan pozisyonları atar (bu üç sınıfta 18: 9 kart yok,
     8 sarı, 1 kırmızı; böylece 91 kırmızıdan 90'ı kalır).
  5. Çıktılar:
       futbol_veri/secim.csv                               (pozisyon listesi; NDA, OneDrive dışı)
       5_sonuclar/tablolar/secim_sinif_sayilari.csv        (sadece sayılar)

Çalıştırma (PowerShell, proje klasöründe):
  python 3_kod/1_veri_toplama/secim_olustur.py
"""

from __future__ import annotations

import csv
import random
import sys
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ortak"))
from yollar import VERI_KOK  # noqa: E402  (veri klasörü tek yerde: 3_kod/ortak/yollar.py)
ETIKET_CSV = VERI_KOK / "mvfoul" / "mvfoul_etiketler.csv"
VIDEO_720P = VERI_KOK / "mvfoul_720p"
SECIM_CSV = VERI_KOK / "secim.csv"
PROJE_KOK = Path(__file__).resolve().parents[2]
SAYI_TABLOSU = PROJE_KOK / "5_sonuclar" / "tablolar" / "secim_sinif_sayilari.csv"

TOHUM = 42
EN_AZ_KARE = 88              # faul anı kareleri 63..87 -> en az 88 kare olmalı
ORAN = 3                    # sarı ve kart yok = kırmızı sayısı x ORAN (her kümede)
SINIFLAR = ("kart_yok", "sari", "kirmizi")
KUME_ADI = {"train": "egitim", "valid": "dogrulama", "test": "test"}
SIDDET_SINIF = {1.0: "kart_yok", 3.0: "sari", 4.0: "kirmizi", 5.0: "kirmizi"}


def sinifi(satir: dict) -> str | None:
    """24 Kasım tanımı. Sınıfa girmeyen pozisyon için None."""
    if satir.get("faul_mu") != "Offence":
        return None
    try:
        return SIDDET_SINIF.get(float(satir["siddet"]))
    except (ValueError, TypeError, KeyError):
        return None


def video_var(kume: str, action_id: str) -> bool:
    """720p clip_0 açılıyor ve faul anı karelerini (0..EN_AZ_KARE-1) içeriyor mu?

    MVFoul 720p'de bazı clip_0 dosyaları bozuk (262 baytlık boş dosya veya 16 kare);
    bunlar seçime alınmaz, yerlerine aynı sınıftan başka pozisyon seçilir.
    """
    yol = VIDEO_720P / kume / f"action_{action_id}" / "clip_0.mp4"
    if not yol.exists():
        return False
    cap = cv2.VideoCapture(str(yol))
    try:
        return cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) >= EN_AZ_KARE
    finally:
        cap.release()


def etiketleri_oku() -> list[dict]:
    if not ETIKET_CSV.exists():
        sys.exit(f"Etiket dosyası yok: {ETIKET_CSV}")
    with ETIKET_CSV.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def kumeyi_sec(satirlar: list[dict], kume: str) -> tuple[list[dict], list[str]]:
    """Bir kümede: tüm kırmızılar + sarı ve kart yoktan ORAN x kırmızı. Uyarıları da döndürür."""
    gruplar: dict[str, list[dict]] = {s: [] for s in SINIFLAR}
    eksik_video = 0
    for s in satirlar:
        sinif = sinifi(s)
        if s["kume"] != kume or sinif is None:
            continue
        if not video_var(kume, s["action_id"]):
            eksik_video += 1
            continue
        gruplar[sinif].append({**s, "sinif": sinif})

    uyarilar = ([f"{kume}: 720p clip_0 videosu bozuk/eksik {eksik_video} pozisyon atlandı"]
                if eksik_video else [])
    hedef = len(gruplar["kirmizi"]) * ORAN
    secilen = list(gruplar["kirmizi"])
    for sinif in ("sari", "kart_yok"):
        aday = sorted(gruplar[sinif], key=lambda s: int(s["action_id"]))  # tohum tekrar üretilebilir olsun
        if len(aday) < hedef:
            uyarilar.append(f"{kume}/{sinif}: {hedef} isteniyordu, {len(aday)} var; hepsi alındı")
        rng = random.Random(f"{TOHUM}-{kume}-{sinif}")   # her grup kendi tohumu: biri değişse diğerleri aynı kalır
        secilen.extend(rng.sample(aday, min(hedef, len(aday))))
    return secilen, uyarilar


def secim_satiri(s: dict) -> dict:
    return {
        "aksiyon_id": f"{s['kume']}/action_{s['action_id']}",
        "kume_mvfoul": s["kume"],
        "action_id": s["action_id"],
        "kart": s["sinif"],
        "kume": KUME_ADI[s["kume"]],
        "faul_turu": s.get("hareket", ""),
        "siddet": s["siddet"],
    }


def yaz(yol: Path, satirlar: list[dict]) -> None:
    yol.parent.mkdir(parents=True, exist_ok=True)
    with yol.open("w", encoding="utf-8-sig", newline="") as f:
        yazici = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        yazici.writeheader()
        yazici.writerows(satirlar)


def sayi_tablosu(secim: list[dict]) -> list[dict]:
    sayac = Counter((s["kume"], s["kart"]) for s in secim)
    tablo = []
    for kume in KUME_ADI.values():
        satir = {"kume": kume, **{s: sayac[(kume, s)] for s in SINIFLAR}}
        satir["toplam"] = sum(satir[s] for s in SINIFLAR)
        tablo.append(satir)
    tablo.append({"kume": "toplam", **{s: sum(t[s] for t in tablo) for s in (*SINIFLAR, "toplam")}})
    return tablo


def main() -> None:
    satirlar = etiketleri_oku()
    secim: list[dict] = []
    for kume in KUME_ADI:
        secilen, uyarilar = kumeyi_sec(satirlar, kume)
        for u in uyarilar:
            print("UYARI:", u)
        secim.extend(secim_satiri(s) for s in secilen)

    if not secim:
        sys.exit("Hiç pozisyon seçilemedi. 720p videolar indirildi mi?")
    # Tekrar kontrolü: aynı pozisyon iki kez seçilmemeli. (Kümeler arası sızıntıyı resmî bölme
    # önler: MVFoul'da action numaraları her kümede 0'dan başlar, farklı kümelerdeki aynı numara farklı faullerdir.)
    if len({(s["kume_mvfoul"], s["action_id"]) for s in secim}) != len(secim):
        sys.exit("HATA: aynı pozisyon birden fazla kez seçildi")

    secim.sort(key=lambda s: (s["kume_mvfoul"], int(s["action_id"])))
    yaz(SECIM_CSV, secim)
    tablo = sayi_tablosu(secim)
    yaz(SAYI_TABLOSU, tablo)

    print(f"\nSeçim: {SECIM_CSV}  ({len(secim)} pozisyon)")
    print(f"Sayılar: {SAYI_TABLOSU}\n")
    print(f"{'küme':<10}" + "".join(f"{k:>10}" for k in (*SINIFLAR, "toplam")))
    for t in tablo:
        print(f"{t['kume']:<10}" + "".join(f"{t[k]:>10}" for k in (*SINIFLAR, "toplam")))


if __name__ == "__main__":
    main()
