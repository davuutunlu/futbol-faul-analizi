"""Canlı gösterimin çizim yardımcıları: 1600x900 tuval, Türkçe yazı (PIL), görsel yerleştirme."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

EN, BOY = 1600, 900
UST, ALT = 84, 50                                   # üst başlık ve alt tuş bandının yüksekliği
SOL_X, SOL_Y, SOL_EN, SOL_BOY = 24, UST + 16, 1090, BOY - UST - ALT - 32     # görsel alanı
SAG_X, SAG_EN = 1144, 432                           # açıklama paneli
ZEMIN, PANEL, YAZI, SOLUK = (18, 22, 20), (32, 40, 36), (238, 242, 240), (160, 172, 166)
YESIL, SARI, KIRMIZI, MAVI = (74, 190, 110), (245, 200, 40), (228, 62, 58), (70, 160, 255)
KART_RGB = {"kart_yok": YESIL, "sari": SARI, "kirmizi": KIRMIZI}
ARALIK = 14


@dataclass(frozen=True)
class Alan:
    x: int
    y: int
    en: int
    boy: int


SOL = Alan(SOL_X, SOL_Y, SOL_EN, SOL_BOY)


def yazi_tipi(boyut: int, kalin: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(f"C:/Windows/Fonts/{'arialbd' if kalin else 'arial'}.ttf", boyut)


def satirlara_bol(ciz: ImageDraw.ImageDraw, metin: str, font, en: int) -> list[str]:
    satirlar, satir = [], ""
    for kelime in metin.split():
        deneme = f"{satir} {kelime}".strip()
        if satir and ciz.textlength(deneme, font=font) > en:
            satirlar.append(satir)
            satir = kelime
        else:
            satir = deneme
    return [*satirlar, satir] if satir else satirlar


def bolumler(alan: Alan, sutun: int, satir: int) -> list[Alan]:
    """Alanı eşit parçalara böler (soldan sağa, yukarıdan aşağıya)."""
    en = (alan.en - ARALIK * (sutun - 1)) // sutun
    boy = (alan.boy - ARALIK * (satir - 1)) // satir
    return [Alan(alan.x + s * (en + ARALIK), alan.y + r * (boy + ARALIK), en, boy)
            for r in range(satir) for s in range(sutun)]


def gorsel_koy(tuval: Image.Image, goruntu: np.ndarray, alan: Alan, baslik: str = "") -> None:
    """BGR ya da gri görüntüyü oranını bozmadan alana sığdırır; başlık görselin üstüne yazılır."""
    if goruntu.ndim == 2:
        goruntu = cv2.cvtColor(goruntu, cv2.COLOR_GRAY2BGR)
    ust = 30 if baslik else 0
    olcek = min(alan.en / goruntu.shape[1], (alan.boy - ust) / goruntu.shape[0])
    en, boy = int(goruntu.shape[1] * olcek), int(goruntu.shape[0] * olcek)
    kucuk = cv2.resize(goruntu, (en, boy), interpolation=cv2.INTER_AREA if olcek < 1 else cv2.INTER_CUBIC)
    x = alan.x + (alan.en - en) // 2
    tuval.paste(Image.fromarray(cv2.cvtColor(kucuk, cv2.COLOR_BGR2RGB)), (x, alan.y + ust))
    if baslik:
        ImageDraw.Draw(tuval).text((x, alan.y + 2), baslik, font=yazi_tipi(20, True), fill=YAZI)


def cerceve(sira: int, toplam: int, baslik: str, ders: str, etiket: str, ana_akis: bool) -> Image.Image:
    """Boş ekran: üstte adım numarası, başlık, ders konusu; sağ üstte adımın rolü."""
    tuval = Image.new("RGB", (EN, BOY), ZEMIN)
    ciz = ImageDraw.Draw(tuval)
    ciz.rectangle((0, 0, EN, UST), fill=PANEL)
    ciz.ellipse((24, 18, 72, 66), fill=YESIL)
    ciz.text((48, 42), str(sira), font=yazi_tipi(26, True), fill=ZEMIN, anchor="mm")
    ciz.text((90, 42), baslik, font=yazi_tipi(32, True), fill=YAZI, anchor="lm")
    if ders:
        x = 90 + ciz.textlength(baslik, font=yazi_tipi(32, True)) + 22
        ciz.text((x, 45), ders, font=yazi_tipi(21), fill=SOLUK, anchor="lm")
    f = yazi_tipi(19, True)
    en = ciz.textlength(etiket, font=f) + 32
    ciz.rounded_rectangle((EN - 24 - en, 24, EN - 24, 62), 19, fill=YESIL if ana_akis else (92, 104, 98))
    ciz.text((EN - 24 - en / 2, 43), etiket, font=f, fill=ZEMIN if ana_akis else YAZI, anchor="mm")
    for i in range(toplam):
        x = EN // 2 - toplam * 11 + i * 22
        ciz.ellipse((x, BOY - 31, x + 12, BOY - 19), fill=YESIL if i < sira else (70, 80, 75))
    return tuval


def alt_bant(tuval: Image.Image, sol: str, sag: str) -> None:
    ciz = ImageDraw.Draw(tuval)
    ciz.text((24, BOY - 25), sol, font=yazi_tipi(18), fill=SOLUK, anchor="lm")
    ciz.text((EN - 24, BOY - 25), sag, font=yazi_tipi(18), fill=SOLUK, anchor="rm")


def aciklama(tuval: Image.Image, parcalar: list[tuple[str, str]]) -> None:
    """Sağ panel: (başlık, metin) çiftleri. Sığmazsa yazıyı küçültür, yine sığmazsa hata verir."""
    ciz = ImageDraw.Draw(tuval)
    ic_en, tavan = SAG_EN - 40, SOL_BOY - 32
    for boyut in (22, 21, 20, 19, 18):
        f, fk, adim = yazi_tipi(boyut), yazi_tipi(boyut, True), int(boyut * 1.34)
        satirlar = [(b, satirlara_bol(ciz, m, f, ic_en)) for b, m in parcalar]
        boy = sum(adim + 4 + adim * len(s) + 18 for _, s in satirlar) - 18
        if boy <= tavan:
            break
    else:
        raise ValueError(f"açıklama panele sığmıyor: {parcalar[0][0]}")
    ciz.rounded_rectangle((SAG_X, SOL_Y, SAG_X + SAG_EN, SOL_Y + SOL_BOY), 14, fill=PANEL)
    y = SOL_Y + 18
    for baslik, metin in satirlar:
        ciz.text((SAG_X + 20, y), baslik, font=fk, fill=YESIL)
        y += adim + 4
        for satir in metin:
            ciz.text((SAG_X + 20, y), satir, font=f, fill=YAZI)
            y += adim
        y += 18


def kart_ciz(ciz: ImageDraw.ImageDraw, x: int, y: int, sinif: str, ad: str, en: int = 210, boy: int = 64) -> None:
    ciz.rounded_rectangle((x, y, x + en, y + boy), 10, fill=KART_RGB[sinif])
    ciz.text((x + en // 2, y + boy // 2), ad, font=yazi_tipi(26, True), fill=(16, 18, 17), anchor="mm")


def bgr(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    return rgb[2], rgb[1], rgb[0]


def ekrana(tuval: Image.Image, boyut: tuple[int, int]) -> np.ndarray:
    """Tuvali oranını bozmadan ekran boyutuna getirir (artan kenar zemin rengi), OpenCV'nin BGR düzenine çevirir."""
    olcek = min(boyut[0] / EN, boyut[1] / BOY)
    en, boy = round(EN * olcek), round(BOY * olcek)
    ekran = np.full((boyut[1], boyut[0], 3), bgr(ZEMIN), np.uint8)
    x, y = (boyut[0] - en) // 2, (boyut[1] - boy) // 2
    buyuk = cv2.resize(np.asarray(tuval), (en, boy), interpolation=cv2.INTER_CUBIC if olcek > 1 else cv2.INTER_AREA)
    ekran[y:y + boy, x:x + en] = cv2.cvtColor(buyuk, cv2.COLOR_RGB2BGR)
    return ekran
