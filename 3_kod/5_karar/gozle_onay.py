"""5. hafta, 2. gün: hata görsellerini KÖR olarak gözle onaylama aracı.

Ne yapar:
  - 56 test pozisyonunun görselini (hata_analizi.py'nin çizdiği) sabit karışık sırayla tek tek gösterir;
    kullanıcı tek tuşla cevaplar. İki grup, 6 Aralık sınıflamasının donmuş yedeğinden seçilir:
      supheli : 'ayni_kisi' (15) + 'belirsiz' (8) = 23 görsel  -> hata_gozle_onay.csv
      kalan   : geri kalan 33 görsel ('dogru_ikili' 30, 'yanlis_ikili' 3) -> hata_gozle_onay_kalan.csv
  - Kör: görselin üst bandı (hakem / LR / kural kararı) ve alt metni (olasılıklar, gerekçe) kesilip atılır;
    dosya adı ve önceki sınıflama gösterilmez. Dört seçenek her görselde aynıdır, böylece soru da önceki
    sınıflamayı ele vermez.
  - Her cevaptan hemen sonra çıktı dosyasına yazar; kapatıp yeniden açınca kaldığı yerden devam eder.
  - hata_gozle_siniflama.csv'ye DOKUNMAZ (birleştirme özet adımında, yedek alınarak yapılır).
  - Grup bitince terminale 6 Aralık sınıflaması ile yeni cevapların çapraz tablosunu yazar.
  - Model, özellikler ve test sonucu değişmez; yeni ölçüm yok.

Tuşlar: 1 doğru ikili, 2 yanlış ikili, 3 aynı oyuncu, 4 belirsiz, G geri, Q / Esc çık.

Çalıştırma (PowerShell, proje klasöründe; GPU gerekmez):
  python 3_kod/5_karar/gozle_onay.py                    (şüpheli 23)
  python 3_kod/5_karar/gozle_onay.py --grup kalan       (kalan 33)
  python 3_kod/5_karar/gozle_onay.py --grup ayni_kisi_egitim
        (iyileştirme turu: EĞİTİM + DOĞRULAMA pozisyonlarından yakın ikililer; görseller
         8_iyilestirme/ayni_kisi_ornekleri.py ile çizilir, bant kesilmez; test pozisyonu yok)
  python 3_kod/5_karar/gozle_onay.py --kontrol KLASOR   (pencere açmaz; ekranları KLASOR'e kaydeder, NDA)
  python 3_kod/5_karar/gozle_onay.py --bastan 1tur      (eski cevaplar ..._1tur.csv olur, baştan başlar)
"""

from __future__ import annotations

import argparse
import random
from datetime import datetime
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

PROJE_KOK = Path(__file__).resolve().parents[2]
TABLO_KOK = PROJE_KOK / "5_sonuclar" / "tablolar"
GOZLE_CSV = TABLO_KOK / "hata_gozle_siniflama.csv"              # güncel sınıflama; burada yalnız okunur
ESKI_GOZLE_CSV = TABLO_KOK / "hata_gozle_siniflama_eski_0612.csv"  # 6 Ara sınıflaması, donmuş; gruplar buradan
CIKTI = {"supheli": TABLO_KOK / "hata_gozle_onay.csv",
         "kalan": TABLO_KOK / "hata_gozle_onay_kalan.csv",
         "ayni_kisi_egitim": TABLO_KOK / "ayni_kisi_gozle_onay.csv"}
TEST_GRUPLARI = ("supheli", "kalan")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ortak"))
from yollar import VERI_KOK  # noqa: E402  (veri klasörü tek yerde: 3_kod/ortak/yollar.py)
GORSEL_KOK = VERI_KOK / "hata_ornekleri"  # NDA: OneDrive dışı
AYNI_KISI_KOK = VERI_KOK / "ayni_kisi_ornekleri"  # NDA: 8_iyilestirme/ayni_kisi_ornekleri.py çizer

UST_BANT = 44       # hata_analizi.gorsel_olustur: kararların yazdığı başlık bandı
ALT_METIN = 190     # hata_analizi.METIN_YUKSEKLIK: olasılıklar ve gerekçe
SUPHELI = ("ayni_kisi", "belirsiz")
KARISTIRMA_TOHUMU = 209
EKRAN_GENISLIK = 1400
BANT_YUKSEKLIK = 150
PENCERE = "Gozle onay"
FONT = "C:/Windows/Fonts/arial.ttf"
FONT_KALIN = "C:/Windows/Fonts/arialbd.ttf"

SECENEKLER = (  # (tuş, kayıt değeri, ekranda ad, açıklama)
    ("1", "dogru_ikili", "Doğru ikili", "iki ayrı oyuncu: faulü yapan ve faule uğrayan"),
    ("2", "yanlis_ikili", "Yanlış ikili", "iki AYRI kişi ama faulün ikilisi değil (ör. hakem)"),
    ("3", "ayni_kisi", "Aynı oyuncu", "iki iskelet de TEK oyuncunun üstünde"),
    ("4", "belirsiz", "Belirsiz", "bulanık / temas öncesi-sonrası, karar veremiyorum"),
)
TUS_DEGER = {ord(t): deger for t, deger, _, _ in SECENEKLER}
DEGER_AD = {deger: ad for _, deger, ad, _ in SECENEKLER}
CIKIS_TUSLARI = {ord("q"), ord("Q"), 27}
GERI_TUSLARI = {ord("g"), ord("G"), 8}


def eski_siniflama() -> pd.DataFrame:
    """6 Aralık sınıflaması: yedek varsa ondan (güncel dosya 12 Ara'da değişti), yoksa güncel dosyadan."""
    kaynak = ESKI_GOZLE_CSV if ESKI_GOZLE_CSV.exists() else GOZLE_CSV
    return pd.read_csv(kaynak, encoding="utf-8")


def pozisyon_listesi(grup: str) -> list[str]:
    """Gruptaki pozisyonlar; sabit tohumla karıştırılır (her açılışta aynı sıra)."""
    if grup == "ayni_kisi_egitim":
        kimlikler = sorted(pd.read_csv(AYNI_KISI_KOK / "liste.csv", encoding="utf-8")["aksiyon_id"])
        if any(k.startswith("test/") for k in kimlikler):
            raise SystemExit("DURDU: iyileştirme listesinde test pozisyonu var")
    else:
        gozle = eski_siniflama()
        supheli = gozle["ikili_gozle"].isin(SUPHELI)
        kimlikler = sorted(gozle.loc[supheli if grup == "supheli" else ~supheli, "aksiyon_id"])
    random.Random(KARISTIRMA_TOHUMU).shuffle(kimlikler)
    return kimlikler


def gorsel_yolu(aksiyon_id: str) -> Path:
    no = aksiyon_id.split("_")[-1]
    bulunan = list(GORSEL_KOK.glob(f"*_action_{no}.jpg"))
    if len(bulunan) != 1:
        raise FileNotFoundError(f"{aksiyon_id}: {GORSEL_KOK} içinde {len(bulunan)} görsel bulundu (1 bekleniyordu)")
    return bulunan[0]


def kor_goruntu(aksiyon_id: str) -> np.ndarray:
    """Görseli okur; kararların ve gerekçenin yazdığı bantları keser."""
    goruntu = cv2.imread(str(gorsel_yolu(aksiyon_id)))
    if goruntu is None:
        raise OSError(f"{aksiyon_id}: görsel okunamadı")
    return goruntu[UST_BANT: goruntu.shape[0] - ALT_METIN]


def iyilestirme_goruntusu(aksiyon_id: str) -> np.ndarray:
    """8_iyilestirme görseli: üzerinde yazı yok, kesilecek bant yok."""
    goruntu = cv2.imread(str(AYNI_KISI_KOK / f"{aksiyon_id.replace('/', '_')}.jpg"))
    if goruntu is None:
        raise OSError(f"{aksiyon_id}: görsel okunamadı")
    return goruntu


def goruntu_okuyucu(grup: str):
    return iyilestirme_goruntusu if grup == "ayni_kisi_egitim" else kor_goruntu


def ekran_olustur(kirpik: np.ndarray, sira: int, toplam: int, onceki: str | None) -> np.ndarray:
    olcek = EKRAN_GENISLIK / kirpik.shape[1]
    goruntu = cv2.resize(kirpik, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
    bant = Image.new("RGB", (goruntu.shape[1], BANT_YUKSEKLIK), (20, 20, 20))
    ciz = ImageDraw.Draw(bant)
    kalin, ince = ImageFont.truetype(FONT_KALIN, 21), ImageFont.truetype(FONT, 18)
    ciz.text((12, 10), f"{sira} / {toplam}    Kırmızı ve mavi iskelet (sağda büyütülmüş) için hangisi doğru?",
             font=kalin, fill=(240, 240, 240))
    for k, (tus, _, ad, aciklama) in enumerate(SECENEKLER):
        x, y = 12 + (k % 2) * (EKRAN_GENISLIK // 2), 46 + (k // 2) * 30
        ciz.text((x, y), f"{tus}   {ad}: {aciklama}", font=ince, fill=(225, 225, 225))
    alt = "G: geri     Q / Esc: çık (kaldığın yerden devam edilir)"
    if onceki:
        alt += f"     Bu görsele önceki cevabın: {DEGER_AD[onceki]}"
    ciz.text((12, 116), alt, font=ince, fill=(160, 160, 160))
    return np.vstack([goruntu, cv2.cvtColor(np.asarray(bant), cv2.COLOR_RGB2BGR)])


def kayitli_cevaplar(liste: list[str], cikti: Path) -> tuple[dict[str, str], dict[str, str]]:
    """(cevaplar, zamanlar); dosya yoksa ikisi de boş."""
    if not cikti.exists():
        return {}, {}
    eski = pd.read_csv(cikti, encoding="utf-8", dtype=str).fillna("")
    gecerli = eski[eski["aksiyon_id"].isin(liste) & eski["gozle_onay"].isin(DEGER_AD)]
    return (dict(zip(gecerli["aksiyon_id"], gecerli["gozle_onay"])),
            dict(zip(gecerli["aksiyon_id"], gecerli["zaman"])))


def cevaplari_yaz(liste: list[str], cevaplar: dict[str, str], zamanlar: dict[str, str], cikti: Path) -> None:
    satirlar = [{"aksiyon_id": a, "gozle_onay": cevaplar[a], "zaman": zamanlar.get(a, "")}
                for a in liste if a in cevaplar]
    pd.DataFrame(satirlar).to_csv(cikti, index=False, encoding="utf-8")


def tus_bekle(ekran: np.ndarray) -> str | None:
    """'geri', bir kayıt değeri ya da çıkış için None döner."""
    cv2.imshow(PENCERE, ekran)
    while True:
        tus = cv2.waitKey(100)
        if cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1:
            return None
        if tus == -1:
            continue
        tus &= 0xFF
        if tus in CIKIS_TUSLARI:
            return None
        if tus in GERI_TUSLARI:
            return "geri"
        if tus in TUS_DEGER:
            return TUS_DEGER[tus]


def ozet_yazdir(liste: list[str], cevaplar: dict[str, str]) -> None:
    gozle = eski_siniflama().set_index("aksiyon_id")
    tablo = pd.DataFrame({"eski": [gozle.at[a, "ikili_gozle"] for a in liste],
                          "yeni": [cevaplar[a] for a in liste]})
    print("\n6 Aralık sınıflaması (satır) × senin cevabın (sütun):")
    print(pd.crosstab(tablo["eski"], tablo["yeni"], margins=True, margins_name="toplam"))
    print(f"\nDeğişen: {(tablo['eski'] != tablo['yeni']).sum()} / {len(tablo)}")


def calistir(liste: list[str], cikti: Path, goruntu_al=kor_goruntu, ozet: bool = True) -> None:
    cevaplar, zamanlar = kayitli_cevaplar(liste, cikti)
    i = next((k for k, a in enumerate(liste) if a not in cevaplar), len(liste))
    cv2.namedWindow(PENCERE, cv2.WINDOW_AUTOSIZE)
    while i < len(liste):
        aid = liste[i]
        secim = tus_bekle(ekran_olustur(goruntu_al(aid), i + 1, len(liste), cevaplar.get(aid)))
        if secim is None:
            break
        if secim == "geri":
            i = max(0, i - 1)
            continue
        cevaplar = {**cevaplar, aid: secim}
        zamanlar = {**zamanlar, aid: datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
        cevaplari_yaz(liste, cevaplar, zamanlar, cikti)
        i += 1
    cv2.destroyAllWindows()
    print(f"Cevaplanan: {len(cevaplar)} / {len(liste)}  ->  {cikti}")
    if len(cevaplar) == len(liste):
        if ozet:
            ozet_yazdir(liste, cevaplar)
        else:
            print(pd.Series([cevaplar[a] for a in liste]).value_counts().to_string())


def bastan_basla(etiket: str, cikti: Path) -> None:
    """Eski cevap dosyasını silmeden yeniden adlandırır; araç cevapsız başlar."""
    if not cikti.exists():
        return
    yedek = cikti.with_name(f"{cikti.stem}_{etiket}{cikti.suffix}")
    if yedek.exists():
        raise FileExistsError(f"{yedek} zaten var; başka bir etiket ver")
    cikti.rename(yedek)
    print(f"Eski cevaplar yedeklendi: {yedek}")


def kontrol(liste: list[str], klasor: Path, goruntu_al=kor_goruntu) -> None:
    """Pencere açmadan: görselleri bulur, kırpar, ekranları kaydeder (gözle kör olduğunu doğrulamak için)."""
    klasor.mkdir(parents=True, exist_ok=True)
    for k, aid in enumerate(liste, start=1):
        ekran = ekran_olustur(goruntu_al(aid), k, len(liste), None)
        cv2.imwrite(str(klasor / f"ekran_{k:02d}.jpg"), ekran)
    print(f"{len(liste)} ekran yazıldı: {klasor}  (ekran boyutu {ekran.shape[1]}x{ekran.shape[0]})")


def main() -> None:
    ayrac = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ayrac.add_argument("--grup", choices=sorted(CIKTI), default="supheli", help="hangi görseller (varsayılan: supheli)")
    ayrac.add_argument("--kontrol", type=Path, help="pencere açmadan ekranları bu klasöre kaydet")
    ayrac.add_argument("--bastan", metavar="ETIKET", help="eski cevapları ..._ETIKET.csv olarak yedekleyip baştan başla")
    arg = ayrac.parse_args()
    liste, cikti = pozisyon_listesi(arg.grup), CIKTI[arg.grup]
    if arg.bastan:
        bastan_basla(arg.bastan, cikti)
    goruntu_al = goruntu_okuyucu(arg.grup)
    if arg.kontrol:
        kontrol(liste, arg.kontrol, goruntu_al)
    else:
        calistir(liste, cikti, goruntu_al, ozet=arg.grup in TEST_GRUPLARI)


if __name__ == "__main__":
    main()
