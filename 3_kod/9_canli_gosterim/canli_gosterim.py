"""Hocaya canlı gösterim: bir faul pozisyonu, ham görüntüden kart önerisine kadar 11 ekranda adım adım işlenir.

Her ekranda solda o anda hesaplanan sonuç, sağda ne yapıldığı, neden o yöntemin seçildiği ve ölçülen sonuç yazar.
Yeni yöntem ya da yeni test ölçümü yok; model ve ayarlar projenin son hâli. Hiçbir sonuç dosyasına yazmaz.

Çalıştırma: 6_rapor_sunum/GOSTERIMI_BASLAT.bat dosyasına çift tıkla. Ya da PowerShell'de, proje klasöründe:
  & "$env:USERPROFILE\\futbol_veri\\gpu_env\\Scripts\\python.exe" 3_kod/9_canli_gosterim/canli_gosterim.py
Seçenekler:
  --kontrol <no> ...  pencere açmaz; canlı sonuç projenin kayıtlı sonucuyla aynı mı bakar
  --kaydet <no> ...   ekranları futbol_veri/canli_gosterim/ içine kaydeder (yedek; NDA, paylaşılmaz)

Tuşlar: Boşluk / sağ ok ileri, sol ok geri, Esc pozisyon seçimine döner, seçim ekranında Esc kapatır.
"""

from __future__ import annotations

import argparse
import ctypes
import random
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, TypeVar

import cv2
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cizim import BOY, EN, PANEL, SARI, SOLUK, YAZI, YESIL, ZEMIN, alt_bant, cerceve, ekrana, satirlara_bol, yazi_tipi  # noqa: E402

PENCERE = "Faul Analizi - Canli Gosterim"
ILERI, GERI = {32, 13, 2555904}, {8, 2424832}
ESC = 27
OYNATMA_MS = 160                      # 13 kare yarı hızda oynatılır (gerçekte 80 ms arayla)
ONERILEN = ("127", "144", "291", "266")     # önceden denenmiş örnekler; sonuçları anlatım kâğıdında yazıyor
TUS_YAZISI = "Boşluk: ileri     ←: geri     Esc: pozisyon seçimi"
YENILEME_MS = 100                     # hesap sürerken geçen sürenin yenilenme aralığı
ISCI = ThreadPoolExecutor(max_workers=1)
T = TypeVar("T")


def ekran_boyutu() -> tuple[int, int]:
    """Ekranın gerçek piksel boyutu. Windows ölçeklemesi (%125 gibi) açıkken yazılar bulanık çıkmasın diye."""
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
    return ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1)


EKRAN_BOYUTU = ekran_boyutu()


class PencereKapandi(Exception):
    """Kullanıcı pencereyi çarpıdan kapattı."""


def goster(tuval: Image.Image, bekle_ms: int = 1) -> int:
    """Ekranı çizer, bekle_ms kadar tuş bekler (0: tuşa basılana kadar). Tuş yoksa -1."""
    cv2.imshow(PENCERE, ekrana(tuval, EKRAN_BOYUTU))
    bitis = time.perf_counter() + bekle_ms / 1000
    while True:
        tus = cv2.waitKeyEx(30 if bekle_ms == 0 else max(1, min(30, bekle_ms)))
        if tus != -1:
            return tus
        if cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1:
            raise PencereKapandi
        if bekle_ms and time.perf_counter() >= bitis:
            return -1


def one_getir() -> None:
    """Pencereyi öne alır; tuşlar yalnız pencere öndeyken çalışır."""
    for ustte in (1, 0):              # bir an en üste al, sonra bırak: başka pencereye geçmeyi engellemesin
        cv2.setWindowProperty(PENCERE, cv2.WND_PROP_TOPMOST, ustte)
    pencere_bul = ctypes.windll.user32.FindWindowW
    pencere_bul.restype = ctypes.c_void_p
    ctypes.windll.user32.SetForegroundWindow(ctypes.c_void_p(pencere_bul(None, PENCERE)))


def arkada_calistir(is_: Callable[[], T], tuval: Image.Image) -> T:
    """İşi arka planda yapar. Bu sırada pencere donmaz, geçen süre yazar, basılan tuşlar yok sayılır."""
    basla, gelecek = time.perf_counter(), ISCI.submit(is_)
    while not gelecek.done():
        t = tuval.copy()
        ImageDraw.Draw(t).text((EN // 2, BOY // 2 + 90), f"{time.perf_counter() - basla:.0f} sn", font=yazi_tipi(26), fill=SOLUK, anchor="mm")
        goster(t, YENILEME_MS)
    return gelecek.result()


def mesaj_ekrani(baslik: str, metin: str) -> Image.Image:
    t = Image.new("RGB", (EN, BOY), ZEMIN)
    ciz = ImageDraw.Draw(t)
    ciz.text((EN // 2, 380), baslik, font=yazi_tipi(44, True), fill=YAZI, anchor="mm")
    for i, satir in enumerate(satirlara_bol(ciz, metin, yazi_tipi(26), 1100)[:6]):
        ciz.text((EN // 2, 450 + i * 38), satir, font=yazi_tipi(26), fill=SOLUK, anchor="mm")
    return t


# --- Pozisyon seçimi --------------------------------------------------------------------------
def secim_ekrani(yazilan: str, uyari: str) -> Image.Image:
    t = Image.new("RGB", (EN, BOY), ZEMIN)
    ciz = ImageDraw.Draw(t)
    ciz.text((120, 96), "Futbolda Faul Analizi ve Kart Önerisi", font=yazi_tipi(46, True), fill=YAZI)
    ciz.text((120, 164), "Faul görüntüsünden vücut ölçümlerine, ölçümlerden kart önerisine", font=yazi_tipi(26), fill=SOLUK)
    ciz.text((120, 262), "Test pozisyonu numarası yazıp Enter'a basın", font=yazi_tipi(28, True), fill=YAZI)
    ciz.rounded_rectangle((120, 312, 420, 392), 12, fill=PANEL, outline=YESIL, width=3)
    ciz.text((146, 352), yazilan + "|", font=yazi_tipi(44, True), fill=YESIL, anchor="lm")
    ciz.text((450, 352), uyari or "R: rastgele bir test pozisyonu", font=yazi_tipi(24), fill=SARI if uyari else SOLUK, anchor="lm")
    ciz.text((120, 462), "Önceden denenmiş örnekler", font=yazi_tipi(28, True), fill=YAZI)
    for i, no in enumerate(ONERILEN):
        x = 120 + i * 130
        ciz.rounded_rectangle((x, 516, x + 110, 576), 10, fill=PANEL)
        ciz.text((x + 55, 546), no, font=yazi_tipi(28, True), fill=YESIL, anchor="mm")
    alt_bant(t, "Esc: kapat", "Bu pozisyonları model eğitimde görmedi")
    return t


def pozisyon_sec(test_numaralari: list[str]) -> str | None:
    """Kullanıcının seçtiği test numarası; None: çıkış."""
    yazilan, uyari = "", ""
    while True:
        tus = goster(secim_ekrani(yazilan, uyari), 0)
        uyari = ""
        if tus == ESC:
            return None
        if tus in (ord("r"), ord("R")):
            return random.choice(test_numaralari)
        if tus == 8:
            yazilan = yazilan[:-1]
        elif ord("0") <= tus <= ord("9") and len(yazilan) < 4:
            yazilan += chr(tus)
        elif tus == 13 and yazilan:
            if yazilan in test_numaralari:
                return yazilan
            yazilan, uyari = "", f"{yazilan} numaralı test pozisyonu yok. R ile rastgele seçebilirsiniz."


# --- Ekranlar arasında gezinme ---------------------------------------------------------------------
def adimi_hesapla(p, ekran, sira: int, toplam: int) -> str:
    """Ekranın hesaplarını yapar (ilk kez ise "hesaplanıyor" gösterir), süre yazısını döner."""
    eksik = [a for a in ekran.adimlar if a not in p.sureler]
    if eksik:
        bekle = cerceve(sira + 1, toplam, ekran.baslik, ekran.ders, ekran.etiket, ekran.ana_akis)
        ImageDraw.Draw(bekle).text((EN // 2, BOY // 2), "Hesaplanıyor…", font=yazi_tipi(40, True), fill=YAZI, anchor="mm")
        arkada_calistir(lambda: [getattr(p, a) for a in eksik], bekle)
    sure = sum(p.sureler[a] for a in ekran.adimlar)
    return f"Hesap süresi: {sure:.2f} sn".replace(".", ",") if ekran.adimlar else ""


def pozisyonu_goster(araclar, no: str) -> None:
    from ekranlar import EKRANLAR, ekran_olustur, ham_kare_ekrani
    from hesap import CanliPozisyon
    p = CanliPozisyon(araclar, f"test/action_{no}")
    hazir: dict[int, list[Image.Image]] = {}
    i = 0
    while i < len(EKRANLAR):
        if i not in hazir:
            sure = adimi_hesapla(p, EKRANLAR[i], i, len(EKRANLAR))
            hazir[i] = [ham_kare_ekrani(p, n) for n in p.kareler] if i == 0 else [ekran_olustur(p, i)]
            for t in hazir[i]:
                alt_bant(t, TUS_YAZISI, "   ".join(x for x in (sure, f"Test pozisyonu {no}") if x))
        tus = _tus_bekle(hazir[i])
        if tus == ESC:
            return
        i = max(i - 1, 0) if tus in GERI else i + 1


def _tus_bekle(tuvaller: list[Image.Image]) -> int:
    """Tek ekranda tuş bekler; birden çok kare varsa döngüyle oynatır. Yalnız ileri / geri / Esc döner."""
    k = 0
    while True:
        tus = goster(tuvaller[k % len(tuvaller)], 0 if len(tuvaller) == 1 else OYNATMA_MS)
        if tus in ILERI | GERI | {ESC}:
            return tus
        k += tus == -1


def _yukle():
    from hesap import araclari_yukle  # ağır kütüphaneler: pencere açıldıktan sonra, arka planda
    return araclari_yukle()


def gosterim() -> None:
    cv2.namedWindow(PENCERE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.setWindowProperty(PENCERE, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    bekle = mesaj_ekrani("Modeller yükleniyor…", "Yaklaşık 20 saniye sürer.")
    goster(bekle, YENILEME_MS)
    one_getir()
    araclar = arkada_calistir(_yukle, bekle)
    one_getir()
    numaralar = [k.split("_")[-1] for k in araclar.veri.test.kimlik]
    while (no := pozisyon_sec(numaralar)) is not None:
        try:
            pozisyonu_goster(araclar, no)
        except PencereKapandi:
            raise
        except Exception as e:   # tek pozisyondaki hata gösterimi kapatmasın; ayrıntı terminalde
            traceback.print_exc()
            goster(mesaj_ekrani("Bu pozisyonda hata oluştu", f"{type(e).__name__}: {e}. Seçim ekranı için bir tuşa basın."), 0)


# --- Penceresiz kullanım -------------------------------------------------------------------------------
def kontrol_et(numaralar: list[str]) -> int:
    from hesap import CanliPozisyon, araclari_yukle
    araclar, farkli = araclari_yukle(), 0
    for no in numaralar:
        p = CanliPozisyon(araclar, f"test/action_{no}")
        farklar = p.kayitla_karsilastir()
        farkli += bool(farklar)
        print(f"{no:>4}: {'kayıtla aynı' if not farklar else 'FARKLI: ' + '; '.join(farklar)}", flush=True)
    print(f"{len(numaralar) - farkli}/{len(numaralar)} pozisyon kayıtla aynı")
    return 1 if farkli else 0


def kaydet(numaralar: list[str]) -> None:
    from ekranlar import EKRANLAR, ekran_olustur
    from hesap import CanliPozisyon, araclari_yukle, VERI_KOK
    araclar = araclari_yukle()
    for no in numaralar:
        p, klasor = CanliPozisyon(araclar, f"test/action_{no}"), VERI_KOK / "canli_gosterim" / f"test_action_{no}"
        klasor.mkdir(parents=True, exist_ok=True)
        for i in range(len(EKRANLAR)):
            t = ekran_olustur(p, i)
            alt_bant(t, "Kayıtlı yedek", f"Test pozisyonu {no}")
            t.save(klasor / f"{i + 1:02d}.jpg", quality=92)
        print(f"{no}: {klasor}", flush=True)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--kontrol", nargs="+", metavar="NO", help="canlı sonucu kayıtlı sonuçla karşılaştır")
    a.add_argument("--kaydet", nargs="+", metavar="NO", help="ekranları yedek olarak kaydet")
    arg = a.parse_args()
    if arg.kontrol:
        sys.exit(kontrol_et(arg.kontrol))
    if arg.kaydet:
        kaydet(arg.kaydet)
        return
    try:
        gosterim()
    except PencereKapandi:
        pass
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
