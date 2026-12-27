"""Oyuncu işaretleme aracı: 50 karede sahadaki her kişiye bir kez tıklanır (doğruluk ölçümü için etiket).

İki küme var (--kume):
  gelistirme (varsayılan): aşağıda anlatılan 50 kare, herkes işaretlenir. Yöntemler bu karelerde ayarlanır.
  ayrik: hiç kullanılmamış 60 YENİ kare (20 kart yok / 20 sarı / 20 kırmızı), eski 50 kareyle ortak yok.
         Sadece FAUL İKİLİSİ işaretlenir (her karede 2 tıklama, her tık faul noktasıdır, F tuşu yok).
         Faul ikilisi görünmüyorsa / ayırt edilemiyorsa hiç tıklamadan Enter (kare ölçümden düşer).
         Bu kümede yöntem AYARLANMAZ; faul ikilisi oranı yalnız sürüm sonlarında ölçülür (iki kez: 30 Kas, 1 Ara).

Ne yapar:
  1. İlk çalıştırmada 50 kare seçer ve listeyi kaydeder (sonraki çalıştırmalarda aynı liste kullanılır):
     sadece sahası görünen, uzak plan kareler (oyuncu_bolgeleri_olcumleri.csv'den), sınıf başına dengeli
     (17 kart yok, 17 sarı, 16 kırmızı), sabit tohumla rastgele. Kare: faul anı (kare_075).
  2. Kareyi pencerede açar. Sen her kişinin GÖVDESİNE (göğüs/bel) bir kez tıklarsın.
  3. Her kareden sonra noktaları hemen kaydeder; kapatıp tekrar açınca kaldığın kareden devam eder.

Tuşlar (pencere seçiliyken):
  Sol tık        nokta ekle (yeşil)
  F              faul modu aç/kapa (kırmızı). Açıkken var olan noktanın üstüne tıklamak onu faul
                 oyuncusu yapar (tekrar tıklamak geri alır); boş yere tıklamak yeni faul noktası ekler
  Sağ tık        imlece en yakın noktayı sil
  U              son noktayı geri al
  Enter / Boşluk kaydet, sonraki kare
  B              kaydet, önceki kare
  Q / Esc        kaydet ve çık

Kurallar:
  - Sahadaki HERKES işaretlenir: iki takımın oyuncuları, kaleci, hakem (yöntemler kişi ile hakemi ayıramıyor).
  - Kenar çizgisi dışındaki yedekler, teknik ekip, top toplayıcı, tribün İŞARETLENMEZ.
  - Kare kenarında yarısı görünen oyuncu: gövdesi görünüyorsa işaretle.
  - Üst üste binen iki oyuncu: ikisine ayrı ayrı tıkla.
  - Faule karışan iki oyuncuyu F modunda işaretle (bulamazsan normal işaretle, sorun değil).

Çıktılar (sadece koordinat, görüntü yok):
  5_sonuclar/tablolar/etiket_kareleri.csv      seçilen 50 kare
  5_sonuclar/tablolar/oyuncu_etiketleri.csv    aksiyon_id, kare, x, y, faul (her nokta bir satır)

  ayrik kümede: etiket_kareleri_ayrik.csv, faul_ikilisi_etiketleri_ayrik.csv (aynı sütunlar, faul hep 1)

Çalıştırma (PowerShell, proje klasöründe):
  python 3_kod/3_oyuncu_tespiti/oyunculari_isaretle.py
  python 3_kod/3_oyuncu_tespiti/oyunculari_isaretle.py --kume ayrik
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ortak"))
from yollar import VERI_KOK  # noqa: E402  (veri klasörü tek yerde: 3_kod/ortak/yollar.py)
KARE_KOK = VERI_KOK / "kareler"
PROJE_KOK = Path(__file__).resolve().parents[2]
TABLO_KOK = PROJE_KOK / "5_sonuclar" / "tablolar"
OLCUM_CSV = TABLO_KOK / "oyuncu_bolgeleri_olcumleri.csv"

KARE_NO = 75
PENCERE = "Oyuncu isaretleme"
NORMAL_RENK, FAUL_RENK = (0, 255, 0), (0, 0, 255)
SILME_YARICAPI = 25          # px; sağ tıkta bu kadar yakındaki en yakın nokta silinir
TUS_ENTER, TUS_BOSLUK, TUS_ESC = (13, 10), 32, 27


@dataclass(frozen=True)
class Ayar:
    """Bir etiket kümesinin dosyaları ve seçim kuralı."""
    ad: str
    liste_csv: Path
    etiket_csv: Path
    kota: dict[str, int]
    tohum: int
    haric_liste: Path | None      # bu listedeki kareler seçilmez (kümeler ayrık kalsın)
    sadece_faul: bool             # True: her tık faul noktası, F modu yok


KUMELER = {
    "gelistirme": Ayar("gelistirme", TABLO_KOK / "etiket_kareleri.csv", TABLO_KOK / "oyuncu_etiketleri.csv",
                       {"kart_yok": 17, "sari": 17, "kirmizi": 16}, 2026, None, False),
    "ayrik": Ayar("ayrik", TABLO_KOK / "etiket_kareleri_ayrik.csv",
                  TABLO_KOK / "faul_ikilisi_etiketleri_ayrik.csv",
                  {"kart_yok": 20, "sari": 20, "kirmizi": 20}, 1127, TABLO_KOK / "etiket_kareleri.csv", True),
}


@dataclass(frozen=True)
class Nokta:
    x: int
    y: int
    faul: bool


@dataclass
class Durum:
    """Arayüzün değişen durumu (fare olayları bunu günceller)."""
    noktalar: list[Nokta] = field(default_factory=list)
    faul_modu: bool = False
    sadece_faul: bool = False


# --- Kare listesi --------------------------------------------------------------
def _liste_oku(yol: Path) -> list[tuple[str, str]]:
    with yol.open(encoding="utf-8-sig", newline="") as f:
        return [(s["aksiyon_id"], s["kart"]) for s in csv.DictReader(f)]


def kare_listesi(ayar: Ayar) -> list[tuple[str, str]]:
    """[(aksiyon_id, kart)]; varsa kayıtlı listeyi okur, yoksa seçip kaydeder."""
    if ayar.liste_csv.exists():
        return _liste_oku(ayar.liste_csv)
    if not OLCUM_CSV.exists():
        sys.exit(f"Önce oyuncu_denemesi.py çalışmalı (yok: {OLCUM_CSV})")
    haric: set[str] = set()
    if ayar.haric_liste is not None:
        if not ayar.haric_liste.exists():
            sys.exit(f"Ayrık seçim için eski liste gerekli (yok: {ayar.haric_liste})")
        haric = {a for a, _ in _liste_oku(ayar.haric_liste)}
    with OLCUM_CSV.open(encoding="utf-8-sig", newline="") as f:
        uygun = [s for s in csv.DictReader(f) if s["saha_yok"] == "0" and s["yakin_plan"] == "0"
                 and s["aksiyon_id"] not in haric]
    gruplar: dict[str, list[str]] = defaultdict(list)
    for s in uygun:
        gruplar[s["kart"]].append(s["aksiyon_id"])
    rng = random.Random(ayar.tohum)
    secim: list[tuple[str, str]] = []
    for kart, adet in ayar.kota.items():
        aday = sorted(gruplar[kart])
        if len(aday) < adet:
            sys.exit(f"{kart} için yeterli uygun kare yok ({len(aday)} < {adet})")
        secim.extend((a, kart) for a in rng.sample(aday, adet))
    rng.shuffle(secim)                       # sınıflar karışık gelsin (işaretlerken tarafsız ol)
    ayar.liste_csv.parent.mkdir(parents=True, exist_ok=True)
    with ayar.liste_csv.open("w", encoding="utf-8-sig", newline="") as f:
        yazici = csv.writer(f)
        yazici.writerow(["sira", "aksiyon_id", "kart"])
        yazici.writerows((i, a, k) for i, (a, k) in enumerate(secim, 1))
    return secim


# --- Etiket dosyası --------------------------------------------------------------
def etiketleri_oku(etiket_csv: Path) -> tuple[dict[str, list[Nokta]], set[str]]:
    """(aksiyon_id → noktalar, bitmiş kareler). Boş kare de 'bitmiş' sayılır (x = -1 satırıyla)."""
    noktalar: dict[str, list[Nokta]] = defaultdict(list)
    biten: set[str] = set()
    if etiket_csv.exists():
        with etiket_csv.open(encoding="utf-8-sig", newline="") as f:
            for s in csv.DictReader(f):
                biten.add(s["aksiyon_id"])
                if int(s["x"]) >= 0:
                    noktalar[s["aksiyon_id"]].append(Nokta(int(s["x"]), int(s["y"]), s["faul"] == "1"))
    return noktalar, biten


def etiketleri_yaz(etiket_csv: Path, noktalar: dict[str, list[Nokta]], biten: set[str]) -> None:
    """Tüm etiketleri geçici dosyaya yazıp yerine koyar (yarıda kesilirse eski dosya bozulmaz)."""
    gecici = etiket_csv.with_suffix(".tmp")
    with gecici.open("w", encoding="utf-8-sig", newline="") as f:
        yazici = csv.writer(f)
        yazici.writerow(["aksiyon_id", "kare", "x", "y", "faul"])
        for aksiyon in sorted(biten):
            liste = noktalar.get(aksiyon, [])
            if not liste:                    # hiç kişi yok: kare yine de "bitti" olarak kalsın
                yazici.writerow([aksiyon, KARE_NO, -1, -1, 0])
            for n in liste:
                yazici.writerow([aksiyon, KARE_NO, n.x, n.y, int(n.faul)])
    os.replace(gecici, etiket_csv)


# --- Arayüz ----------------------------------------------------------------------
def en_yakin_indeks(noktalar: list[Nokta], x: int, y: int) -> int | None:
    if not noktalar:
        return None
    uzakliklar = [(n.x - x) ** 2 + (n.y - y) ** 2 for n in noktalar]
    i = int(np.argmin(uzakliklar))
    return i if uzakliklar[i] <= SILME_YARICAPI ** 2 else None


def fare_olayi(olay: int, x: int, y: int, _bayrak: int, durum: Durum) -> None:
    if olay == cv2.EVENT_LBUTTONDOWN and durum.sadece_faul:
        durum.noktalar.append(Nokta(x, y, True))     # ayrık küme: her tık faul oyuncusu
    elif olay == cv2.EVENT_LBUTTONDOWN:
        yakin = en_yakin_indeks(durum.noktalar, x, y) if durum.faul_modu else None
        if yakin is not None:
            # Faul modunda zaten işaretli bir kişinin üstüne tıklandı: yeni nokta ekleme
            # (çift sayılır), o noktanın faul durumunu değiştir
            eski = durum.noktalar[yakin]
            durum.noktalar[yakin] = Nokta(eski.x, eski.y, not eski.faul)
        else:
            durum.noktalar.append(Nokta(x, y, durum.faul_modu))
    elif olay == cv2.EVENT_RBUTTONDOWN:
        i = en_yakin_indeks(durum.noktalar, x, y)
        if i is not None:
            durum.noktalar.pop(i)


def ciz(kare: np.ndarray, durum: Durum, sira: int, toplam: int, aksiyon: str) -> np.ndarray:
    goruntu = kare.copy()
    for n in durum.noktalar:
        renk = FAUL_RENK if n.faul else NORMAL_RENK
        cv2.circle(goruntu, (n.x, n.y), 6, renk, 2, cv2.LINE_AA)
        cv2.circle(goruntu, (n.x, n.y), 1, renk, -1)
    faul_sayisi = sum(n.faul for n in durum.noktalar)
    if durum.sadece_faul:
        yazi = (f"{sira}/{toplam}  {aksiyon}  FAUL IKILISI: {faul_sayisi}/2   (gorunmuyorsa tiklamadan Enter)"
                "   Enter: sonraki  B: geri  U: geri al  Sag tik: sil  Q: cik")
    else:
        mod = "FAUL MODU (F)" if durum.faul_modu else "normal (F: faul modu)"
        yazi = (f"{sira}/{toplam}  {aksiyon}  kisi: {len(durum.noktalar)}  faul: {faul_sayisi}  [{mod}]"
                "   Enter: sonraki  B: geri  U: geri al  Sag tik: sil  Q: cik")
    cv2.rectangle(goruntu, (0, 0), (goruntu.shape[1], 28), (0, 0, 0), cv2.FILLED)
    vurgu = durum.faul_modu or (durum.sadece_faul and faul_sayisi != 2)
    cv2.putText(goruntu, yazi, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                FAUL_RENK if vurgu else (255, 255, 255), 1, cv2.LINE_AA)
    return goruntu


def kareyi_isaretle(kare: np.ndarray, baslangic: list[Nokta], sira: int, toplam: int,
                    aksiyon: str, sadece_faul: bool) -> tuple[str, list[Nokta]]:
    """Tek kare için döngü. ('sonraki' | 'onceki' | 'cik', noktalar) döner."""
    durum = Durum(noktalar=list(baslangic), sadece_faul=sadece_faul)
    cv2.setMouseCallback(PENCERE, fare_olayi, durum)
    while True:
        cv2.imshow(PENCERE, ciz(kare, durum, sira, toplam, aksiyon))
        tus = cv2.waitKey(30) & 0xFF
        if cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1:
            return "cik", durum.noktalar               # pencere X ile kapatıldı
        if tus in TUS_ENTER or tus == TUS_BOSLUK:
            return "sonraki", durum.noktalar
        if tus in (ord("b"), ord("B")):
            return "onceki", durum.noktalar
        if tus in (ord("q"), ord("Q"), TUS_ESC):
            return "cik", durum.noktalar
        if tus in (ord("u"), ord("U")) and durum.noktalar:
            durum.noktalar.pop()
        if tus in (ord("f"), ord("F")) and not sadece_faul:
            durum.faul_modu = not durum.faul_modu


def ilk_bitmemis(liste: list[tuple[str, str]], biten: set[str]) -> int:
    return next((i for i, (a, _) in enumerate(liste) if a not in biten), len(liste))


def main() -> None:
    ap = argparse.ArgumentParser(description="Oyuncu / faul ikilisi işaretleme aracı")
    ap.add_argument("--kume", choices=sorted(KUMELER), default="gelistirme",
                    help="gelistirme: eski 50 kare, herkes; ayrik: yeni 60 kare, sadece faul ikilisi")
    ayar = KUMELER[ap.parse_args().kume]
    liste = kare_listesi(ayar)
    noktalar, biten = etiketleri_oku(ayar.etiket_csv)
    i = ilk_bitmemis(liste, biten)
    if i == len(liste):
        print(f"{len(liste)} karenin hepsi işaretlenmiş: {ayar.etiket_csv}\n"
              "Düzeltmek için tekrar açılır: B ile geri gidebilirsin.")
        i = len(liste) - 1

    cv2.namedWindow(PENCERE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(PENCERE, 1280, 720)
    try:
        while 0 <= i < len(liste):
            aksiyon, _kart = liste[i]          # kart gösterilmez: işaretlerken etkilenme
            yol = KARE_KOK / aksiyon / f"kare_{KARE_NO:03d}.jpg"
            kare = cv2.imread(str(yol))
            if kare is None:
                print(f"Kare okunamadı, atlanıyor: {yol}")
                i += 1
                continue
            komut, yeni = kareyi_isaretle(kare, noktalar.get(aksiyon, []), i + 1, len(liste), aksiyon,
                                          ayar.sadece_faul)
            noktalar[aksiyon] = yeni
            biten.add(aksiyon)
            etiketleri_yaz(ayar.etiket_csv, noktalar, biten)
            if komut == "cik":
                break
            i = i + 1 if komut == "sonraki" else max(i - 1, 0)
    finally:
        cv2.destroyAllWindows()

    bitmis = sum(a in biten for a, _ in liste)
    kisi = sum(len(noktalar.get(a, [])) for a, _ in liste)
    print(f"İşaretlenen kare: {bitmis}/{len(liste)}, toplam kişi: {kisi}")
    if ayar.sadece_faul:
        tam = sum(len(noktalar.get(a, [])) == 2 for a, _ in liste if a in biten)
        print(f"Faul ikilisi tam (2 nokta) işaretli kare: {tam}/{bitmis}")
    print(f"Etiketler: {ayar.etiket_csv}")
    if bitmis < len(liste):
        print("Devam etmek için aynı komutu tekrar çalıştır; kaldığın kareden açılır.")


if __name__ == "__main__":
    main()
