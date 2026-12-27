"""5. hafta, 3. gün: gerekçeli kart önerisi görseli (öneri formundaki "gerekçeli öneri" çıktısı).

YENİ ÖLÇÜM YOK, model değişmez. Bir pozisyon numarası verilince tek bir görsel çizer:
  - Üstte: modelin kart önerisi (5. gündeki LR, C=10, yalnız eğitimle) ve hakemin gerçek kararı.
  - Ortada: faul anı karesi (075) ve faul ikilisinin büyütülmüş görüntüsü; seçilen ikili kırmızı/mavi iskelet,
    diğer kişiler gri. Sarı halka = 075. karede iki oyuncunun birbirine en yakın vücut noktaları (temas yeri).
  - Altta: üç sınıfın olasılık çubukları; "Neden?" = modeli bu karara en çok iten 3 ipucu, düz Türkçe cümleyle
    (ham değer + eğitim kümesinin ortancası); vücut noktalarından ölçülenler (temas parçası, ayak yüksekliği,
    diz açısı, yaklaşma hızı, düşme).
  Gerekçe = LR'nin katkısı: (sınıf katsayısı − katsayıların sınıf ortalaması) × ölçeklenmiş özellik
  (hata_analizi.katkilar ile aynı). Sürekli özellikler eğitim ortalamasına göre ölçeklendiği için "yüksek/düşük"
  eğitim ortalamasına göredir.

Güvence: LR yeniden kurulur ve test tahminlerinin 5. günün kaydıyla (test_tahminleri.csv) birebir aynı olduğu
kontrol edilir; aynı değilse durur. Yalnız test ve doğrulama pozisyonları çizilir (eğitim pozisyonunu model
eğitimde gördüğü için örnek olarak yanıltıcı olur).

Not: Sarı halka yalnız 075. karedir; modelin "temas" özelliği 071–079 (±0,16 sn) arasındaki en yakın andan
ölçülür, iki yer farklı olabilir.

Çıktı: %USERPROFILE%\\futbol_veri\\kart_onerisi\\<kume>_action_<no>.jpg (NDA: MVFoul karesi, OneDrive dışı)
Çalıştırma (PowerShell, proje klasöründe; ~10 sn, GPU gerekmez):
  python 3_kod/5_karar/kart_onerisi.py <no> <no>           (test pozisyonları; tam kimlik de olur: test/action_<no>)
  python 3_kod/5_karar/kart_onerisi.py --ornekler          (testten seçim kuralıyla 5 örnek, aşağıda)
--ornekler seçim kuralı (elle seçim yok): her gerçek sınıf için LR doğru + gözle "doğru ikili" olanlar arasından
LR olasılığı en yüksek 1 pozisyon; ayrıca 2 hata örneği: ikili doğruyken LR'nin en emin yanıldığı pozisyon ve
gözle "aynı oyuncu" olup LR'nin yanıldığı en emin pozisyon.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

KOD_KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOD_KOK / "5_karar"))
sys.path.insert(0, str(KOD_KOK / "4_vucut_noktalari"))
from faul_bolgesi_denemesi import KARE_KOK, TEMAS_KARESI, VERI_KOK  # noqa: E402
from hata_analizi import (FONT, FONT_KALIN, KART_RENK, TAM_GENISLIK, YAKIN_BOY, cizimli_kareler,  # noqa: E402
                          ikili_kutusu, ikili_pozlari, katkilar, lr_kur, tahminleri_dogrula)
from ozellikler import NOKTA_PARCA, _en_yakin_noktalar  # noqa: E402  (özelliklerle aynı "en yakın nokta" tanımı)
from test_olc import LR, tahmin_et  # noqa: E402
from veri_hazirla import SINIF_ADI, SINIFLAR, SUREKLI, TABLO_KOK, hazirla  # noqa: E402

CIKTI_KOK = VERI_KOK / "kart_onerisi"            # NDA: OneDrive dışı
GOZLE_CSV = TABLO_KOK / "hata_gozle_siniflama.csv"
GORULEN_KUMELER = ("test", "dogrulama")
UST_BANT = 64
ALT_PANEL = 300
TEMAS_RENK = (0, 225, 255)                       # BGR sarı
ZEMIN, YAZI, SOLUK = (20, 20, 20), (235, 235, 235), (150, 150, 150)
CUBUK_GENISLIK = 300

PARCA_AD = {"bas": "baş", "kol": "kol", "govde": "gövde", "diz": "diz", "ayak": "ayak"}
OZELLIK_AD = {  # sütun: (Türkçe ad, birim, ondalık)
    "min_mesafe_boy": ("iki oyuncu arası en küçük mesafe", "boy", 2),
    "max_ayak_kalca": ("ayağın kalçaya göre yüksekliği", "boy", 2),
    "min_diz_acisi": ("en küçük diz açısı", "°", 0),
    "max_yaklasma_hizi": ("yaklaşma hızı", "boy/sn", 2),
    "max_ayak_hizi": ("ayak hızı (kalçaya göre)", "boy/sn", 2),
    "max_egim": ("temas sonrası gövde eğimi", "°", 0),
    "egim_artisi": ("düşme: gövde eğimindeki artış", "°", 0),
    "iz_orani": ("iki oyuncunun birlikte izlendiği kare oranı", "", 2),
}
PARCA_AD_SUTUN = [f"temas_{p}" for p in PARCA_AD]


# --- Veri ve model --------------------------------------------------------------------
def model_ve_veri():
    """5. günün LR'si; tahminler kayıtla aynı değilse durur."""
    veri = hazirla()
    tahminler, _ = tahmin_et(veri)
    tahminleri_dogrula(veri, tahminler)
    lr = lr_kur(veri)
    if not np.array_equal(lr.predict(veri.test.X), tahminler[LR]):
        raise ValueError("lr_kur() ile 5. günün LR tahminleri farklı")
    return veri, lr


def kimlik_coz(girdi: str, ham: pd.DataFrame) -> str:
    """'<no>' → 'test/action_<no>'; tam kimlik olduğu gibi. Yalnız test / doğrulama."""
    aid = girdi if "/" in girdi else f"test/action_{int(girdi)}"
    satir = ham.loc[ham["aksiyon_id"] == aid]
    if satir.empty:
        raise ValueError(f"{aid}: karar tablosunda yok (ikili hiç birlikte görülmemiş ya da kimlik yanlış)")
    kume = satir["kume"].iloc[0]
    if kume not in GORULEN_KUMELER:
        raise ValueError(f"{aid}: {kume} kümesinde; model bu pozisyonu eğitimde gördü, örnek olarak çizilmez")
    return aid


def ozellik_satiri(veri, aid: str) -> tuple[np.ndarray, int]:
    """(ölçeklenmiş özellik vektörü, gerçek sınıf)."""
    for kume in (veri.test, veri.dogrulama):
        if aid in kume.kimlik:
            i = kume.kimlik.index(aid)
            return kume.X[i], int(kume.y[i])
    raise ValueError(f"{aid}: test / doğrulama kümesinde bulunamadı")


# --- Gerekçe cümleleri ---------------------------------------------------------------------
def deger_yazisi(sutun: str, deger: float) -> str:
    _, birim, ondalik = OZELLIK_AD[sutun]
    if pd.isna(deger):
        return "ölçülemedi"
    return f"{deger:.{ondalik}f}{'' if birim == '°' else ' '}{birim}".strip().replace(".", ",")


def bas_harf_buyuk(metin: str) -> str:
    """Türkçe büyük harf: i → İ (Python'un upper()'ı 'I' yapar)."""
    ilk = {"i": "İ", "ı": "I"}.get(metin[:1], metin[:1].upper())
    return ilk + metin[1:]


def gerekce_cumlesi(sutun: str, x: float, ham: pd.Series, ortanca: pd.Series) -> str:
    if sutun.startswith("temas_"):
        return f"Temas {PARCA_AD[sutun.removeprefix('temas_')]} bölgesinde"
    if sutun.startswith("eksik_"):
        ad = OZELLIK_AD.get(sutun.removeprefix("eksik_"), (sutun, "", 0))[0]
        return f"{bas_harf_buyuk(ad)} ölçülemedi (nokta görünmedi)"
    ad = OZELLIK_AD[sutun][0]
    yon = "ortalamanın üstünde" if x > 0 else "ortalamanın altında"
    return (f"{bas_harf_buyuk(ad)}: {deger_yazisi(sutun, ham[sutun])} "
            f"(eğitimde ortanca {deger_yazisi(sutun, ortanca[sutun])}; {yon})")


def olcum_satirlari(ham: pd.Series) -> list[str]:
    temas = " + ".join(PARCA_AD[p.removeprefix("temas_")] for p in PARCA_AD_SUTUN if ham[p] == 1) or "yok"
    olculer = ("max_ayak_kalca", "min_diz_acisi", "max_yaklasma_hizi", "egim_artisi")
    return [f"Temas: {temas}   |   mesafe {deger_yazisi('min_mesafe_boy', ham['min_mesafe_boy'])}",
            "   |   ".join(f"{OZELLIK_AD[s][0]} {deger_yazisi(s, ham[s])}" for s in olculer[:2]),
            "   |   ".join(f"{OZELLIK_AD[s][0]} {deger_yazisi(s, ham[s])}" for s in olculer[2:])]


# --- Görsel ----------------------------------------------------------------------------------
def temas_halkasi(aid: str, secilen: int, tam: np.ndarray, yakin: np.ndarray) -> str | None:
    """075'te iki iskeletin en yakın noktalarına sarı halka çizer; parça adlarını döner (ör. 'ayak – diz')."""
    ikili = ikili_pozlari(aid, secilen)
    kare = cv2.imread(str(KARE_KOK / aid / f"kare_{TEMAS_KARESI:03d}.jpg"))
    if ikili is None or kare is None or (r := _en_yakin_noktalar(ikili[0], ikili[1])) is None:
        return None
    a, b, _ = ikili
    _, ia, ib = r
    orta = (a[ia, :2] + b[ib, :2]) / 2
    x0, y0, x1, y1 = ikili_kutusu([a, b], kare.shape[1::-1])
    s_tam, s_yakin = TAM_GENISLIK / kare.shape[1], YAKIN_BOY / (y1 - y0)
    cv2.circle(tam, tuple(int(v) for v in orta * s_tam), 12, TEMAS_RENK, 2, cv2.LINE_AA)
    pa, pb, merkez = (tuple(int(v) for v in (p - (x0, y0)) * s_yakin) for p in (a[ia, :2], b[ib, :2], orta))
    cv2.line(yakin, pa, pb, TEMAS_RENK, 2, cv2.LINE_AA)
    cv2.circle(yakin, merkez, max(14, int(0.06 * YAKIN_BOY)), TEMAS_RENK, 3, cv2.LINE_AA)
    return f"{PARCA_AD[NOKTA_PARCA[ia]]} – {PARCA_AD[NOKTA_PARCA[ib]]}"


def kart_kutusu(ciz: ImageDraw.ImageDraw, x: int, y: int, sinif: str, font) -> int:
    """Kart renginde kutu içinde sınıf adı; kutunun sağ kenarını döner."""
    b, g, r = KART_RENK[sinif]
    ad = SINIF_ADI[sinif].upper()
    genislik = int(ciz.textlength(ad, font=font)) + 20
    ciz.rectangle((x, y, x + genislik, y + 40), fill=(r, g, b))
    ciz.text((x + 10, y + 6), ad, font=font, fill=(15, 15, 15))
    return x + genislik


def ust_bant(ciz, genislik: int, aid: str, oneri: str, guven: float, gercek: str) -> None:
    buyuk, kalin = ImageFont.truetype(FONT_KALIN, 26), ImageFont.truetype(FONT_KALIN, 22)
    ciz.text((12, 16), "Kart önerisi:", font=buyuk, fill=YAZI)
    x = kart_kutusu(ciz, 190, 11, oneri, buyuk)
    ciz.text((x + 14, 19), f"model olasılığı %{guven * 100:.0f}", font=kalin, fill=SOLUK)
    x += 14 + int(ciz.textlength(f"model olasılığı %{guven * 100:.0f}", font=kalin)) + 50
    ciz.text((x, 19), "Hakemin kararı:", font=kalin, fill=YAZI)
    kart_kutusu(ciz, x + int(ciz.textlength("Hakemin kararı:", font=kalin)) + 12, 11, gercek, kalin)
    ciz.text((genislik - 12 - int(ciz.textlength(aid, font=kalin)), 19), aid, font=kalin, fill=SOLUK)


def olasilik_cubuklari(ciz, x: int, y: int, olasilik: np.ndarray) -> None:
    kalin, ince = ImageFont.truetype(FONT_KALIN, 19), ImageFont.truetype(FONT, 18)
    ciz.text((x, y), "Modelin olasılıkları", font=kalin, fill=YAZI)
    for k, sinif in enumerate(SINIFLAR):
        yy = y + 36 + 38 * k
        b, g, r = KART_RENK[sinif]
        ciz.text((x, yy + 2), SINIF_ADI[sinif], font=ince, fill=YAZI)
        ciz.rectangle((x + 90, yy, x + 90 + CUBUK_GENISLIK, yy + 26), outline=(70, 70, 70))
        ciz.rectangle((x + 90, yy, x + 90 + int(CUBUK_GENISLIK * olasilik[k]), yy + 26), fill=(r, g, b))
        ciz.text((x + 100 + CUBUK_GENISLIK, yy + 2), f"%{olasilik[k] * 100:.0f}", font=ince, fill=YAZI)


def gerekce_paneli(ciz, x: int, y: int, oneri: str, cumleler: list[str], olcumler: list[str], temas: str | None) -> None:
    kalin, ince = ImageFont.truetype(FONT_KALIN, 19), ImageFont.truetype(FONT, 18)
    ciz.text((x, y), f"Neden {SINIF_ADI[oneri].lower()}? Modeli bu karara en çok iten ipuçları:", font=kalin, fill=YAZI)
    for k, cumle in enumerate(cumleler or ["(belirgin bir ipucu yok)"]):
        ciz.text((x + 8, y + 32 + 28 * k), f"•  {cumle}", font=ince, fill=YAZI)
    y2 = y + 32 + 28 * 3 + 10
    ciz.text((x, y2), "Vücut noktalarından ölçülenler (temas ±0,16 sn):", font=kalin, fill=YAZI)
    for k, satir in enumerate(olcumler):
        ciz.text((x + 8, y2 + 30 + 26 * k), satir, font=ince, fill=(205, 205, 205))
    alt = ("Kırmızı / mavi: seçilen faul ikilisi, gri: diğer kişiler, sarı halka: 075. karede en yakın noktalar"
           + (f" ({temas})" if temas else ""))
    ciz.text((12, y2 + 30 + 26 * len(olcumler) + 6), alt, font=ImageFont.truetype(FONT, 16), fill=SOLUK)


def gorsel_olustur(veri, lr, aid: str) -> Image.Image:
    ham = veri.ham.set_index("aksiyon_id").loc[aid]
    x, gercek = ozellik_satiri(veri, aid)
    olasilik = lr.predict_proba(x[None])[0]
    oneri_i = int(np.argmax(olasilik))
    oneri = SINIFLAR[oneri_i]
    ortanca = veri.ham.loc[veri.ham["kume"] == "egitim", SUREKLI].median()
    cumleler = [gerekce_cumlesi(s, x[veri.sutunlar.index(s)], ham, ortanca)
                for s, _ in katkilar(lr, x, oneri_i, veri.sutunlar)]

    kareler = cizimli_kareler(aid, int(ham["secilen_aday"]))
    if kareler is None:
        raise FileNotFoundError(f"{aid}: 075. kare ya da iskelet dosyası yok")
    tam, yakin = kareler
    temas = temas_halkasi(aid, int(ham["secilen_aday"]), tam, yakin)
    ust_y = max(tam.shape[0], yakin.shape[0])
    tuval = Image.new("RGB", (tam.shape[1] + yakin.shape[1], UST_BANT + ust_y + ALT_PANEL), ZEMIN)
    for k, xx in ((tam, 0), (yakin, tam.shape[1])):
        tuval.paste(Image.fromarray(cv2.cvtColor(k, cv2.COLOR_BGR2RGB)), (xx, UST_BANT))
    ciz = ImageDraw.Draw(tuval)
    ust_bant(ciz, tuval.width, aid, oneri, float(olasilik[oneri_i]), SINIFLAR[gercek])
    olasilik_cubuklari(ciz, 12, UST_BANT + ust_y + 14, olasilik)
    gerekce_paneli(ciz, 500, UST_BANT + ust_y + 14, oneri, cumleler, olcum_satirlari(ham), temas)
    return tuval


# --- Örnek seçimi ve ana akış -----------------------------------------------------------------
def ornek_sec(veri, lr) -> list[tuple[str, str]]:
    """Seçim kuralı modül açıklamasında. Dönüş: (kimlik, neden seçildi)."""
    olasilik = lr.predict_proba(veri.test.X)
    t = pd.DataFrame({"aksiyon_id": veri.test.kimlik, "gercek": veri.test.y, "lr": olasilik.argmax(1),
                      "guven": olasilik.max(1)})
    t = t.merge(pd.read_csv(GOZLE_CSV, encoding="utf-8"), on="aksiyon_id", how="left", validate="1:1")
    dogru, ikili_dogru = t["gercek"] == t["lr"], t["ikili_gozle"] == "dogru_ikili"
    secim = []
    for k, sinif in enumerate(SINIFLAR):
        aday = t[dogru & ikili_dogru & (t["gercek"] == k)]
        if not aday.empty:
            secim.append((aday.nlargest(1, "guven")["aksiyon_id"].iloc[0], f"doğru öneri, {SINIF_ADI[sinif]}"))
    for maske, neden in ((~dogru & ikili_dogru, "hata: ikili doğru, karar yanlış"),
                         (~dogru & (t["ikili_gozle"] == "ayni_kisi"), "hata: aynı oyuncu iki kez bulunmuş")):
        if maske.any():
            secim.append((t[maske].nlargest(1, "guven")["aksiyon_id"].iloc[0], neden))
    return secim


def main() -> None:
    ayrac = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ayrac.add_argument("pozisyonlar", nargs="*", help="test numarası ya da tam kimlik (test/action_<no>)")
    ayrac.add_argument("--ornekler", action="store_true", help="seçim kuralıyla 5 test örneği çiz")
    arg = ayrac.parse_args()
    if not arg.pozisyonlar and not arg.ornekler:
        ayrac.error("pozisyon numarası ya da --ornekler ver")

    veri, lr = model_ve_veri()
    isler = [(kimlik_coz(p, veri.ham), "istenen") for p in arg.pozisyonlar]
    if arg.ornekler:
        isler += ornek_sec(veri, lr)
    CIKTI_KOK.mkdir(parents=True, exist_ok=True)
    for aid, neden in isler:
        yol = CIKTI_KOK / f"{aid.replace('/', '_')}.jpg"
        gorsel_olustur(veri, lr, aid).save(yol, quality=92)
        print(f"{aid:<18} {neden:<40} -> {yol}")


if __name__ == "__main__":
    main()
