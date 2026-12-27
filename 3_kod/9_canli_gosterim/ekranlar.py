"""Canlı gösterimin 11 ekranı. Her ekran: solda o anda hesaplanan görsel, sağda ne yaptığı, neden seçildiği, ölçülen sonuç.

Metinlerdeki sayılar kayıtlı tablolardan (5_sonuclar/tablolar) ve plan günlüklerinden; yeni ölçüm yok.
Sağ üstteki etiket adımın rolünü söyler: ANA AKIŞ (karar buradan geçer) ya da DENENDİ / KARŞILAŞTIRMA.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from cizim import (KART_RGB, KIRMIZI, MAVI, PANEL, SARI, SOL, SOLUK, YAZI, YESIL, Alan, aciklama, bgr, bolumler,
                   cerceve, gorsel_koy, kart_ciz, satirlara_bol, yazi_tipi)
from hesap import CanliPozisyon, Karar
from gerekce import EN_COK_NEDEN
from dogruluk_olc import saha_icindekiler
from faul_bolgesi_denemesi import TEMAS_KARESI
from hata_analizi import RENK_A, RENK_B, RENK_GRI, TAHMIN_CSV, ikili_kutusu, iskelet_ciz
from kart_onerisi import PARCA_AD, deger_yazisi
from ozellikler import BACAKLAR, KARELER, NOKTA_PARCA, _en_yakin_noktalar, diz_acisi
from test_olc import LR
from veri_hazirla import SINIF_ADI, SINIFLAR

ADAY_RENK = (KIRMIZI, SARI, MAVI)
Metin = list[tuple[str, str]]


@dataclass(frozen=True)
class Ekran:
    baslik: str
    ders: str
    etiket: str
    ana_akis: bool
    adimlar: tuple[str, ...]                                   # süresi yazılacak hesaplar (hesap.py)
    ciz: Callable[[CanliPozisyon, Image.Image], None]
    metin: Callable[[CanliPozisyon], Metin]


def _kutulu(kare: np.ndarray, kutular, renk, kalinlik: int = 2) -> np.ndarray:
    c = kare.copy()
    for x, y, w, h in kutular:
        cv2.rectangle(c, (int(x), int(y)), (int(x + w), int(y + h)), bgr(renk), kalinlik)
    return c


def _dortgen(k) -> tuple[int, int, int, int]:
    return k.x, k.y, k.w, k.h


# --- 1. Ham görüntü ------------------------------------------------------------------------
def ham_ciz(p: CanliPozisyon, t: Image.Image, no: int = TEMAS_KARESI) -> None:
    ek = "  (temas anı)" if no == TEMAS_KARESI else ""
    gorsel_koy(t, p.kareler[no], SOL, f"Kare {no}{ek}")


def ham_metin(p: CanliPozisyon) -> Metin:
    return [("Ne yapıyor?", f"Faul anının çevresinden {len(p.kareler)} kare okuyor. Ortadaki 75. kare temas anı."),
            ("Neden 13 kare?", "Tek kareden hız ve düşme ölçülemez. Hareketi görmek için temasın yaklaşık yarım saniye "
                               "öncesine ve sonrasına bakıyoruz."),
            ("Neden 720p?", "224p'de oyuncular yaklaşık 20 piksel kalıyordu ve vücut noktaları bulunamıyordu."),
            ("Veri", "SoccerNet-MVFoul: 630 pozisyon. 270 kart yok, 270 sarı, 90 kırmızı.")]


# --- 2. Saha maskesi -----------------------------------------------------------------------
def saha_ciz(p: CanliPozisyon, t: Image.Image) -> None:
    ust, alt = Alan(SOL.x, SOL.y, SOL.en, 350), Alan(SOL.x, SOL.y + 364, SOL.en, SOL.boy - 364)
    sol, sag = bolumler(ust, 2, 1)
    gorsel_koy(t, p.kare, sol, "Ham kare")
    maskeli = np.where(p.saha.yesil_maske[..., None] > 0, p.kare, (p.kare * 0.12).astype(np.uint8))
    gorsel_koy(t, maskeli, sag, "Çim olarak bulunan pikseller")
    _ton_histogrami(t, p, alt)


def _ton_histogrami(t: Image.Image, p: CanliPozisyon, a: Alan) -> None:
    ciz = ImageDraw.Draw(t)
    ciz.rounded_rectangle((a.x, a.y, a.x + a.en, a.y + a.boy), 12, fill=PANEL)
    ciz.text((a.x + 20, a.y + 14), "Ton (H) histogramı: karedeki en baskın yeşil tepe noktası", font=yazi_tipi(20, True), fill=YAZI)
    hsv = cv2.cvtColor(p.kare, cv2.COLOR_BGR2HSV)
    h = np.bincount(hsv[hsv[..., 1] > 40][:, 0], minlength=180)[:120]
    taban, tavan, adim = a.y + a.boy - 44, a.y + 62, (a.en - 60) / 120
    for i, v in enumerate(h):
        x = a.x + 30 + i * adim
        icinde = abs(i - p.saha.tepe_ton) <= 12
        ciz.rectangle((x, taban - (taban - tavan) * v / max(h.max(), 1), x + adim - 1, taban), fill=YESIL if icinde else (96, 108, 102))
    for i in range(0, 120, 20):
        ciz.text((a.x + 30 + i * adim, taban + 8), str(i), font=yazi_tipi(17), fill=SOLUK)


def saha_metin(p: CanliPozisyon) -> Metin:
    return [("Ne yapıyor?", "Çimi bulup sahayı tribünden ve reklam panolarından ayırıyor."),
            ("Neden HSV?", "Renk tonu, gölge ve ışık değişince BGR değerlerinden daha az oynuyor."),
            ("Neden sabit eşik değil?", f"Her stadyumun çimi farklı. Çim tonu her karede histogramdan bulunuyor. Bu karede "
                                        f"tepe {p.saha.tepe_ton}, aralık ±12."),
            ("Neden morfoloji?", "Açma küçük lekeleri siliyor; üstteki maske bunun sonucu. Kapama, sahanın sınırını bulurken oyuncu ve çizgi boşluklarını dolduruyor."),
            ("Sonuç", "630 karenin %99'unda saha bulundu. Otsu ve çizgi bulma adımları bu maskeyi kullanıyor.")]


# --- 3. Işık ve kontrast ---------------------------------------------------------------------
def isik_ciz(p: CanliPozisyon, t: Image.Image) -> None:
    for (ad, g), a in zip(p.on_islemeler.items(), bolumler(SOL, 2, 2)):
        gorsel_koy(t, g, a, ad)


def isik_metin(_: CanliPozisyon) -> Metin:
    return [("Ne yapıyor?", "Işık ve kontrast farklarını düzeltmeyi deniyor. İşlem yalnız parlaklık (L) kanalına uygulanıyor, renkler bozulmuyor."),
            ("Neden denedik?", "Bazı maçlar karanlık, bazıları gölgeli. Görüntü netleşirse noktalar daha iyi bulunur diye düşündük."),
            ("Ölçtük (46 kare)", "Faule karışan iki oyuncunun birden bulunduğu kare sayısı: ham 26, CLAHE 25, uyarlamalı gama 24, histogram eşitleme 19."),
            ("Karar", "Bunlar ham kareyi geçemedi. Gauss filtresi 30'a çıktı ama fark şans düzeyinde (p = 0,34) ve yanlış iskelet de arttı. Ana akışta ham kare kullanılıyor.")]


# --- 4. Kenar ve saha çizgileri ------------------------------------------------------------------
def cizgi_ciz(p: CanliPozisyon, t: Image.Image) -> None:
    c = p.cizgiler
    son = p.kare.copy()
    for x0, y0, x1, y1 in c.cizgiler:
        cv2.line(son, (int(x0), int(y0)), (int(x1), int(y1)), bgr(SARI), 4, cv2.LINE_AA)
    if c.orta_cizgi is not None:
        x0, y0, x1, y1 = (int(v) for v in c.orta_cizgi)
        cv2.line(son, (x0, y0), (x1, y1), bgr(KIRMIZI), 5, cv2.LINE_AA)
    kalin = cv2.dilate(c.kenarlar, np.ones((3, 3), np.uint8))
    icerik = (("1. Beyaz çizgi adayları (ham kareden, top-hat)", c.aday_maske), ("2. Gauss filtresi (Canny için)", p.gauss),
              ("3. Canny kenarları (yalnız adayların çevresi)", kalin), (f"4. Hough çizgileri: {len(c.cizgiler)} çizgi", son))
    for (ad, g), a in zip(icerik, bolumler(SOL, 2, 2)):
        gorsel_koy(t, g, a, ad)


def cizgi_metin(p: CanliPozisyon) -> Metin:
    orta = "bulundu (kırmızı çizgi)" if p.cizgiler.orta_cizgi is not None else "bulunamadı"
    return [("Ne yapıyor?", f"Saha çizgilerini buluyor. Amaç, faulün sahanın neresinde olduğunu anlamak. Bu karede orta çizgi {orta}."),
            ("Neden Gauss?", "Canny gürültüye duyarlı, önce yumuşatmak gerekiyor. Medyan ince saha çizgilerini de sildiği için Gauss seçildi."),
            ("Neden Hough?", "Canny yalnız kenar noktası verir. Hough bunları düz çizgiye dönüştürür, oyuncunun kestiği parçaları birleştirir."),
            ("Sonuç", "626 karenin 145'inde orta çizgi, 62'sinde ceza sahası ipucu bulundu. Az karede çalıştığı için kart kararına eklenmedi.")]


# --- 5. Otsu ve morfoloji --------------------------------------------------------------------------
def otsu_ciz(p: CanliPozisyon, t: Image.Image) -> None:
    o = p.oyuncular
    icerik = (("1. Çim renginden uzaklık", o.uzaklik), (f"2. Otsu eşiği: {o.otsu_esik:.0f}", o.otsu_maske),
              ("3. Morfoloji ve çizgi temizliği", o.temiz_maske),
              (f"4. Bulunan bölgeler: {len(o.kutular)}", _kutulu(p.kare, map(_dortgen, o.kutular), SARI)))
    for (ad, g), a in zip(icerik, bolumler(SOL, 2, 2)):
        gorsel_koy(t, g, a, ad)


def otsu_metin(p: CanliPozisyon) -> Metin:
    return [("Ne yapıyor?", "Çime benzemeyen pikselleri oyuncu kabul edip kutuya alıyor."),
            ("Neden Otsu?", f"Eşiği elle vermiyoruz, histogramı iki gruba en iyi ayıran değeri kendisi buluyor. Bu karede {p.oyuncular.otsu_esik:.0f}."),
            ("Neden morfoloji ve watershed?", "Açma, saha çizgisi kalıntılarını siliyor. Watershed, birbirine değen iki oyuncuyu ayırmaya çalışıyor."),
            ("Sonuç", "Elle işaretlenen 50 karede F1 0,76. Formayı çimden ayırıyor ama iç içe geçen oyuncularda zorlanıyor.")]


# --- 6. Oyuncu bulma karşılaştırması -----------------------------------------------------------------
def _saha_ici(p: CanliPozisyon) -> tuple[list, list, list]:
    b = p.saha.saha_bolgesi
    return (saha_icindekiler([tuple(int(v) for v in k) for k in p.haar_kutular], b),
            [_dortgen(k) for k in p.oyuncular.kutular],
            saha_icindekiler([_dortgen(k) for k in p.kisiler], b))


def karsilastirma_ciz(p: CanliPozisyon, t: Image.Image) -> None:
    alanlar = bolumler(SOL, 2, 2)
    for ad, kutular, renk, a in zip(("Haar Cascade", "Otsu + morfoloji", "YOLO11m-pose"), _saha_ici(p), (MAVI, SARI, YESIL), alanlar):
        gorsel_koy(t, _kutulu(p.kare, kutular, renk, 3), a, f"{ad}: {len(kutular)} kutu")
    _f1_cubuklari(t, alanlar[3])


def _f1_cubuklari(t: Image.Image, a: Alan) -> None:
    ciz = ImageDraw.Draw(t)
    y0 = a.y + 30
    ciz.rounded_rectangle((a.x, y0, a.x + a.en, a.y + a.boy), 12, fill=PANEL)
    ciz.text((a.x, a.y + 2), "50 karede ölçülen F1 (saha içi)", font=yazi_tipi(20, True), fill=YAZI)
    for i, (ad, f1, renk) in enumerate((("Haar", 0.35, MAVI), ("Otsu", 0.76, SARI), ("YOLO", 0.94, YESIL))):
        y = y0 + 34 + i * 88
        ciz.text((a.x + 22, y + 26), ad, font=yazi_tipi(22, True), fill=YAZI, anchor="lm")
        ciz.rounded_rectangle((a.x + 105, y, a.x + 105 + int(330 * f1), y + 52), 8, fill=renk)
        ciz.text((a.x + 117 + int(330 * f1), y + 26), f"{f1:.2f}".replace(".", ","), font=yazi_tipi(24, True), fill=YAZI, anchor="lm")


def karsilastirma_metin(_: CanliPozisyon) -> Metin:
    return [("Ne yapıyor?", "Aynı karede üç oyuncu bulma yöntemini yan yana çalıştırıyor."),
            ("Haar neden zayıf?", "Hazır açık-koyu şablonları arıyor. Oyuncular küçük, eğilmiş ya da yerde olunca şablona uymuyor."),
            ("YOLO nasıl çalıştırılıyor?", "Kare, üst üste binen 6 parçaya bölünüp büyütülüyor. Yoksa uzaktaki oyuncular çok küçük kalıyor."),
            ("Karar", "Ölçümle seçtik: F1 Haar'da 0,35, Otsu'da 0,76, YOLO'da 0,94. Ana akışta oyuncuları YOLO buluyor.")]


# --- 7. Vücut noktaları ------------------------------------------------------------------------------------
def nokta_ciz(p: CanliPozisyon, t: Image.Image) -> None:
    pencereler, pozlar, kare_no = p.iskeletler
    c = p.kare.copy()
    for x0, y0, kenar in pencereler:
        cv2.rectangle(c, (x0, y0), (x0 + kenar, y0 + kenar), bgr(SARI), 1)
    for poz, n in zip(pozlar, kare_no):
        if n == TEMAS_KARESI:
            iskelet_ciz(c, poz, bgr(YESIL), 1)
    x0 = min(x for x, _, _ in pencereler); y0 = min(y for _, y, _ in pencereler)
    x1 = max(x + k for x, _, k in pencereler); y1 = max(y + k for _, y, k in pencereler)
    gorsel_koy(t, c[y0:y1, x0:x1], SOL, "Faul adayı bölgeler (sarı) ve bulunan iskeletler (yeşil)")


def nokta_metin(p: CanliPozisyon) -> Metin:
    pencereler, _, kare_no = p.iskeletler
    return [("Ne yapıyor?", f"Birbirine yakın oyuncuların olduğu {len(pencereler)} bölgeyi kırpıp büyütüyor, her oyuncuda 17 vücut noktası arıyor. "
                            f"Bu karede {kare_no.count(TEMAS_KARESI)} iskelet bulundu."),
            ("Neden MediaPipe değil?", "Faulde oyuncular iç içe geçiyor. MediaPipe 46 karenin en fazla 5'inde iki oyuncuyu birden buldu, YOLO11m-pose 26'sında."),
            ("Neden aynadaki hali de?", "Modele aynı bölgenin ters çevrilmiş ve farklı boyutlu halleri de veriliyor. Bir bakışta kaçan nokta diğerinde bulunuyor."),
            ("Sonuç", "Ayrı tutulan 58 karede iki oyuncunun birlikte bulunma oranı %53'ten %71'e çıktı. Hedef %70 idi.")]


# --- 8. Faul ikilisi ------------------------------------------------------------------------------------------
def ikili_ciz(p: CanliPozisyon, t: Image.Image) -> None:
    _, pozlar, _ = p.iskeletler
    c = p.kare.copy()
    boyut = p.kare.shape[1::-1]
    for sira in reversed(range(len(p.adaylar))):
        i, j = p.adaylar[sira]
        x0, y0, x1, y1 = ikili_kutusu([pozlar[i], pozlar[j]], boyut)
        cv2.rectangle(c, (x0, y0), (x1, y1), bgr(ADAY_RENK[sira]), 5 if sira == p.secilen else 2)
        cv2.putText(c, str(sira + 1), (x0 + 5, y0 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.95, bgr(ADAY_RENK[sira]), 3, cv2.LINE_AA)
    gorsel_koy(t, c, Alan(SOL.x, SOL.y, 690, 420), f"Adaylar; seçilen: {p.secilen + 1}. aday (kalın kutu)")
    gorsel_koy(t, _yakin(p)[0], Alan(SOL.x + 704, SOL.y, SOL.en - 704, 420), "Seçilen ikili")
    _film_seridi(p, t, Alan(SOL.x, SOL.y + 434, SOL.en, SOL.boy - 434))


def _film_seridi(p: CanliPozisyon, t: Image.Image, a: Alan) -> None:
    ciz = ImageDraw.Draw(t)
    ciz.text((a.x, a.y), "Aynı iki oyuncu 13 karede izleniyor", font=yazi_tipi(20, True), fill=YAZI)
    _, _, a_iz, b_iz = p.izler[0]
    x0, y0, x1, y1 = ikili_kutusu(list(p.ikili), p.kare.shape[1::-1])
    en = (a.en - 6 * 6) // 7
    boy = min((a.boy - 30 - 6) // 2, en)
    for i, no in enumerate(KARELER):
        if no not in p.kareler:
            continue
        parca, olcek = _buyut(p.kareler[no], (x0, y0, x1, y1), 260)
        for poz, renk in ((a_iz[i], RENK_A), (b_iz[i], RENK_B)):
            if poz is not None:
                iskelet_ciz(parca, poz, renk, 3, (x0, y0), olcek)
        x, y = a.x + (i % 7) * (en + 6), a.y + 30 + (i // 7) * (boy + 6)
        kes = cv2.resize(parca, (en, int(parca.shape[0] * en / parca.shape[1])), interpolation=cv2.INTER_AREA)
        bas = max((kes.shape[0] - boy) // 2, 0)
        t.paste(Image.fromarray(cv2.cvtColor(kes[bas:bas + boy], cv2.COLOR_BGR2RGB)), (x, y))
        ciz.text((x + 6, y + 4), str(no), font=yazi_tipi(17, True), fill=SARI if no == TEMAS_KARESI else YAZI,
                 stroke_width=2, stroke_fill=(0, 0, 0))


def _buyut(kare: np.ndarray, kutu, boy: int) -> tuple[np.ndarray, float]:
    x0, y0, x1, y1 = kutu
    olcek = boy / (y1 - y0)
    return cv2.resize(kare[y0:y1, x0:x1], (max(int(olcek * (x1 - x0)), 1), boy), interpolation=cv2.INTER_CUBIC), olcek


def ikili_metin(_: CanliPozisyon) -> Metin:
    return [("Ne yapıyor?", "Sahadaki oyunculardan hangilerinin faule karıştığını kendisi seçiyor."),
            ("Nasıl seçiyor?", "Birbirine ve kare merkezine yakın 3 ikiliyi aday alıyor, 13 karede izliyor. Temastan sonra gövdesi eğilen, yani düşen oyuncu varsa o aday öne geçiyor."),
            ("Nasıl izliyor?", "Her karede iki oyuncuyu birlikte, toplam kayma en az olacak şekilde eşleştiriyor. Kamera hızlı dönerse kırmızı ve mavi yer değiştirebiliyor."),
            ("Zayıf noktamız", "Testteki 56 pozisyonun 30'unda doğru ikili seçildi. 16'sında başka oyuncular seçildi, 10'unda aynı oyuncu iki kez bulundu.")]


# --- 9. Ölçümler ------------------------------------------------------------------------------------------------
def _yakin(p: CanliPozisyon, boy: int = 720) -> tuple[np.ndarray, tuple[int, int], float]:
    a, b = p.ikili
    kutu = ikili_kutusu([a, b], p.kare.shape[1::-1])
    c, olcek = _buyut(p.kare, kutu, boy)
    for poz, renk in ((a, RENK_A), (b, RENK_B)):
        iskelet_ciz(c, poz, renk, 3, kutu[:2], olcek)
    return c, kutu[:2], olcek


def olcum_ciz(p: CanliPozisyon, t: Image.Image) -> None:
    c, kaydir, olcek = _yakin(p)
    konum = lambda poz, i: tuple(int(v) for v in (poz[i, :2] - np.array(kaydir)) * olcek)  # noqa: E731
    a, b = p.ikili
    acilar = [(d, poz, bacak) for poz in (a, b) for bacak in BACAKLAR if (d := diz_acisi(poz, bacak)) is not None]
    if acilar:
        d, poz, (kalca, diz, ayak) = min(acilar, key=lambda s: s[0])
        for u, v in ((kalca, diz), (diz, ayak)):
            cv2.line(c, konum(poz, u), konum(poz, v), bgr(YESIL), 7, cv2.LINE_AA)
        x, y = konum(poz, diz)
        cv2.putText(c, f"{d:.0f}", (x + 26, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 7, cv2.LINE_AA)
        cv2.putText(c, f"{d:.0f}", (x + 26, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.2, bgr(YESIL), 3, cv2.LINE_AA)
    if (r := _en_yakin_noktalar(a, b)) is not None:
        orta = tuple(int((u + v) / 2) for u, v in zip(konum(a, r[1]), konum(b, r[2])))
        cv2.circle(c, orta, 40, bgr(SARI), 5, cv2.LINE_AA)
    gorsel_koy(t, c, Alan(SOL.x, SOL.y, 560, SOL.boy), "Kare 75: en yakın noktalar (sarı), bu karedeki en bükük diz (yeşil)")
    _olcum_tablosu(p, t, Alan(SOL.x + 574, SOL.y + 30, SOL.en - 574, 560))


def _olcum_tablosu(p: CanliPozisyon, t: Image.Image, a: Alan) -> None:
    ciz = ImageDraw.Draw(t)
    ciz.rounded_rectangle((a.x, a.y, a.x + a.en, a.y + a.boy), 12, fill=PANEL)
    for metin, x, capa in (("Ölçüm", 18, "lm"), ("Bu faul", 395, "rm"), ("Ortalama", a.en - 16, "rm")):
        ciz.text((a.x + x, a.y + 28), metin, font=yazi_tipi(19, True), fill=SOLUK, anchor=capa)
    temas = " + ".join(PARCA_AD[k] for k in PARCA_AD if p.olcumler[f"temas_{k}"] == 1) or "yok"
    satirlar = [("Temas bölgesi", temas, "")]
    kisa = {"min_mesafe_boy": "En küçük mesafe (boy)", "max_ayak_kalca": "Ayak yüksekliği (boy)", "min_diz_acisi": "En küçük diz açısı",
            "max_yaklasma_hizi": "Yaklaşma hızı (boy/sn)", "max_ayak_hizi": "Ayak hızı (boy/sn)", "max_egim": "Gövde eğimi",
            "egim_artisi": "Düşme (eğim artışı)", "iz_orani": "Birlikte izlenme oranı"}
    satirlar += [(ad, *(_birimsiz(s, tablo[s]) for tablo in (p.olcumler, p.egitim_ortalamasi))) for s, ad in kisa.items()]
    for i, (ad, deger, ortalama) in enumerate(satirlar):
        y = a.y + 78 + i * 55
        ciz.text((a.x + 18, y), ad, font=yazi_tipi(20), fill=YAZI, anchor="lm")
        ciz.text((a.x + 395, y), deger, font=yazi_tipi(20, True), fill=YESIL, anchor="rm")
        ciz.text((a.x + a.en - 16, y), ortalama, font=yazi_tipi(19), fill=SOLUK, anchor="rm")
    for i, satir in enumerate(satirlara_bol(ciz, "Temas bölgesi: iki oyuncunun birbirine en yakın noktaları. Ortalama: eğitimdeki pozisyonların ortalaması. "
                                                 "Tablodaki mesafe, ayak ve diz değerleri temas çevresindeki 5 karenin en uç değeridir. Bu yüzden diz açısı "
                                                 "soldaki tek kareden farklı olabilir.", yazi_tipi(18), a.en)):
        ciz.text((a.x, a.y + a.boy + 16 + i * 25), satir, font=yazi_tipi(18), fill=SOLUK)


def _birimsiz(sutun: str, deger: float) -> str:
    """deger_yazisi, uzunluk ve hız birimi olmadan (birim satır adında yazıyor)."""
    return deger_yazisi(sutun, deger).removesuffix(" boy/sn").removesuffix(" boy")


def olcum_metin(_: CanliPozisyon) -> Metin:
    return [("Ne yapıyor?", "İskeletlerden faulü sayılara çeviriyor. Projenin noktasal kısmı burası."),
            ("Neden bu ölçümler?", "Hakemin baktığı şeylere karşılık geliyorlar: temas nerede, ayak ne kadar yüksekte, müdahale ne kadar hızlı, oyuncu düştü mü."),
            ("Neden 'boy' birimi?", "Yakındaki oyuncu görüntüde büyük, uzaktaki küçük. Uzaklıkları gövde boyuna bölünce bu fark azalıyor. Ayak yüksekliğinin eksi olması, ayağın kalçanın altında olduğunu gösterir."),
            ("Sınırı", "Tek kameradan derinlik bilinmiyor. Bulanık karede nokta kayarsa ölçüm de yanlış çıkıyor.")]


# --- 10. Kart önerisi --------------------------------------------------------------------------------------------------
def karar_ciz(p: CanliPozisyon, t: Image.Image) -> None:
    ciz, k = ImageDraw.Draw(t), p.karar
    ciz.text((SOL.x, SOL.y + 32), "Sistemin önerisi:", font=yazi_tipi(30, True), fill=YAZI, anchor="lm")
    kart_ciz(ciz, SOL.x + 270, SOL.y, k.oneri, SINIF_ADI[k.oneri])
    ciz.text((SOL.x + 540, SOL.y + 32), "Kural tabanlı öneri:", font=yazi_tipi(24), fill=SOLUK, anchor="lm")
    kart_ciz(ciz, SOL.x + 775, SOL.y + 7, k.kural, SINIF_ADI[k.kural], 170, 50)
    for i, s in enumerate(SINIFLAR):
        y = SOL.y + 110 + i * 78
        ciz.text((SOL.x, y + 26), SINIF_ADI[s], font=yazi_tipi(24), fill=YAZI, anchor="lm")
        ciz.rounded_rectangle((SOL.x + 130, y, SOL.x + 960, y + 52), 8, fill=PANEL)
        ciz.rounded_rectangle((SOL.x + 130, y, SOL.x + 130 + max(int(830 * k.olasilik[i]), 16), y + 52), 8, fill=KART_RGB[s])
        ciz.text((SOL.x + 980, y + 26), f"%{k.olasilik[i] * 100:.0f}", font=yazi_tipi(26, True), fill=YAZI, anchor="lm")
    _nedenleri_yaz(ciz, k, SOL.y + 346)


def _nedenleri_yaz(ciz: ImageDraw.ImageDraw, k: Karar, y: int) -> None:
    ciz.text((SOL.x, y), f"Karar {SINIF_ADI[k.oneri].lower()}, çünkü:", font=yazi_tipi(28, True), fill=YAZI)
    y += 50
    if not k.nedenler:
        ciz.text((SOL.x, y), "Öne çıkan bir ölçüm yok, olasılıklar birbirine yakın.", font=yazi_tipi(23), fill=YAZI)
    for no, n in enumerate(k.nedenler, 1):
        ciz.ellipse((SOL.x, y + 4, SOL.x + 40, y + 44), fill=KART_RGB[k.oneri])
        ciz.text((SOL.x + 20, y + 24), str(no), font=yazi_tipi(22, True), fill=(16, 18, 17), anchor="mm")
        ciz.text((SOL.x + 56, y), n.cumle, font=yazi_tipi(24, True), fill=YAZI)
        ciz.text((SOL.x + 56, y + 31), n.olcum, font=yazi_tipi(19), fill=SOLUK)
        ciz.text((SOL.x + SOL.en - 10, y + 3), f"etkisi {n.etki_adi}", font=yazi_tipi(21), fill=KART_RGB[k.oneri], anchor="ra")
        y += 68
    y = SOL.y + 346 + 50 + EN_COK_NEDEN * 68 + 12
    if k.karsi:
        ciz.text((SOL.x, y), f"Bu karara karşı: {k.karsi.cumle} (etkisi {k.karsi.etki_adi})", font=yazi_tipi(21), fill=SOLUK)
        y += 38
    ciz.text((SOL.x, y), f"Kurallara göre {SINIF_ADI[k.kural].lower()}: {k.kural_nedeni}", font=yazi_tipi(21), fill=SOLUK)


def karar_metin(_: CanliPozisyon) -> Metin:
    return [("Ne yapıyor?", "Ölçümleri lojistik regresyona verip üç kartın olasılığını hesaplıyor, en yükseğini öneriyor."),
            ("Neden lojistik regresyon?", "Üç model denedik. Doğrulamada makro F1: lojistik regresyon 0,38, rastgele orman 0,30, yapay sinir ağı 0,29. Eğitimde 492 pozisyon var, az veride basit model daha iyi çalıştı."),
            ("Nedenler nereden?", "Her ölçümü eğitim ortalamasıyla karşılaştırıp modelin ağırlığıyla çarpıyor. Kararı en çok destekleyenleri yazıyor."),
            ("Kırmızı az olunca?", "Eğitimde yalnız 69 kırmızı var. Sınıf ağırlığıyla kırmızı hataları daha pahalı sayılıyor.")]


# --- 11. Hakemle karşılaştırma ve genel sonuç ---------------------------------------------------------------------------------
def sonuc_ciz(p: CanliPozisyon, t: Image.Image) -> None:
    ciz, oneri, hakem = ImageDraw.Draw(t), p.karar.oneri, p.hakem_karari
    for x, ad, s in ((0, "Sistem", oneri), (380, "Hakem", hakem)):
        ciz.text((SOL.x + x, SOL.y + 32), f"{ad}:", font=yazi_tipi(28, True), fill=YAZI, anchor="lm")
        kart_ciz(ciz, SOL.x + x + 125, SOL.y, s, SINIF_ADI[s])
    ayni = oneri == hakem
    ciz.text((SOL.x + 760, SOL.y + 32), "Aynı karar" if ayni else "Farklı karar", font=yazi_tipi(30, True),
             fill=YESIL if ayni else SARI, anchor="lm")
    _karisiklik(t, Alan(SOL.x, SOL.y + 100, 620, SOL.boy - 100))
    _yontem_tablosu(t, Alan(SOL.x + 650, SOL.y + 140, SOL.en - 650, 330))


def _karisiklik(t: Image.Image, a: Alan) -> None:
    ciz = ImageDraw.Draw(t)
    tablo = pd.read_csv(TAHMIN_CSV)
    ciz.text((a.x, a.y), "Test: 56 pozisyonda sistemin kararları", font=yazi_tipi(22, True), fill=YAZI)
    ciz.text((a.x + 130 + 240, a.y + 48), "Sistemin önerisi", font=yazi_tipi(19), fill=SOLUK, anchor="mm")
    for c, s in enumerate(SINIFLAR):
        ciz.text((a.x + 130 + c * 160 + 77, a.y + 80), SINIF_ADI[s], font=yazi_tipi(20, True), fill=YAZI, anchor="mm")
    for r, g in enumerate(SINIFLAR):
        y = a.y + 100 + r * 150
        ciz.text((a.x, y + 60), "Hakem:", font=yazi_tipi(18), fill=SOLUK, anchor="lm")
        ciz.text((a.x, y + 86), SINIF_ADI[g], font=yazi_tipi(20, True), fill=YAZI, anchor="lm")
        for c, s in enumerate(SINIFLAR):
            n = int(((tablo["gercek"] == g) & (tablo[LR] == s)).sum())
            x = a.x + 130 + c * 160
            ciz.rounded_rectangle((x, y, x + 154, y + 144), 10, fill=KART_RGB[g] if r == c else PANEL)
            ciz.text((x + 77, y + 72), str(n), font=yazi_tipi(44, True), fill=(16, 18, 17) if r == c else YAZI, anchor="mm")


def _yontem_tablosu(t: Image.Image, a: Alan) -> None:
    ciz = ImageDraw.Draw(t)
    ciz.rounded_rectangle((a.x, a.y, a.x + a.en, a.y + a.boy), 12, fill=PANEL)
    satirlar = (("", "Makro F1", "Doğruluk"), ("Sistemimiz", "0,41", "%43"), ("Rastgele", "0,33", "%39"), ("Kurallar", "0,26", "%36"),
                ("Hep kart yok", "0,20", "%43"))
    for i, satir in enumerate(satirlar):
        y = a.y + 38 + i * 63
        for metin, x, capa in zip(satir, (18, 290, a.en - 20), ("lm", "rm", "rm")):
            ciz.text((a.x + x, y), metin, font=yazi_tipi(21, i < 2), fill=SOLUK if i == 0 else YESIL if i == 1 else YAZI, anchor=capa)


def sonuc_metin(_: CanliPozisyon) -> Metin:
    return [("Genel sonuç", "Testte 56 pozisyonun 24'ünde hakemle aynı karar: %43. Sekiz kırmızı kartın dördü bulundu."),
            ("Neden makro F1?", "Hep 'kart yok' demek de %43 doğruluk veriyor ama hiç kart bulamıyor. Makro F1 üç sınıfa eşit önem verdiği için farkı gösteriyor."),
            ("Neden daha yüksek değil?", "32 hatanın 16'sında ikili yanlış: ya başka oyuncu seçilmiş ya da aynı oyuncu iki kez bulunmuş. Diğer 16'sında ikili doğru ama ölçümler kartı ayırmaya yetmemiş."),
            ("Dürüst sınır", "Test kümesi küçük. Rastgele tahmine üstünlük kesin değil (p = 0,054).")]


EKRANLAR: tuple[Ekran, ...] = (
    Ekran("Ham görüntü", "", "ANA AKIŞ", True, (), ham_ciz, ham_metin),
    Ekran("Saha maskesi: HSV ve histogram", "Ders 4–5", "DENENDİ, ÖLÇÜLDÜ", False, ("saha",), saha_ciz, saha_metin),
    Ekran("Işık ve kontrast: CLAHE, eşitleme, gama", "Ders 6", "DENENDİ, ÖLÇÜLDÜ", False, ("on_islemeler",), isik_ciz, isik_metin),
    Ekran("Kenar bulma: Gauss, Canny, Hough", "Ders 7–9", "DENENDİ, ÖLÇÜLDÜ", False, ("oyuncular", "cizgiler"), cizgi_ciz, cizgi_metin),
    Ekran("Oyuncu ayırma: Otsu ve morfoloji", "Ders 10–11", "DENENDİ, ÖLÇÜLDÜ", False, ("oyuncular",), otsu_ciz, otsu_metin),
    Ekran("Oyuncu bulma: Haar, Otsu, YOLO", "Ders 12", "KARŞILAŞTIRMA", False, ("haar_kutular", "kisiler"), karsilastirma_ciz, karsilastirma_metin),
    Ekran("Vücut noktaları", "Ders 13", "ANA AKIŞ", True, ("iskeletler",), nokta_ciz, nokta_metin),
    Ekran("Faule karışan iki oyuncu", "", "ANA AKIŞ", True, ("izler",), ikili_ciz, ikili_metin),
    Ekran("Vücut noktalarından ölçümler", "", "ANA AKIŞ", True, (), olcum_ciz, olcum_metin),
    Ekran("Kart önerisi ve gerekçesi", "Ders 14", "ANA AKIŞ", True, ("karar",), karar_ciz, karar_metin),
    Ekran("Hakemle karşılaştırma ve genel sonuç", "", "SONUÇ", True, (), sonuc_ciz, sonuc_metin),
)


def ekran_olustur(p: CanliPozisyon, i: int) -> Image.Image:
    e = EKRANLAR[i]
    t = cerceve(i + 1, len(EKRANLAR), e.baslik, e.ders, e.etiket, e.ana_akis)
    e.ciz(p, t)
    aciklama(t, e.metin(p))
    return t


def ham_kare_ekrani(p: CanliPozisyon, no: int) -> Image.Image:
    """İlk ekranın oynatılan karesi (13 kare sırayla)."""
    e = EKRANLAR[0]
    t = cerceve(1, len(EKRANLAR), e.baslik, e.ders, e.etiket, e.ana_akis)
    ham_ciz(p, t, no)
    aciklama(t, ham_metin(p))
    return t
