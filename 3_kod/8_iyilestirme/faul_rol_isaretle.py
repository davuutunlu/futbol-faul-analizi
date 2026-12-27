"""Faul rolü işaretleme aracı (18 Ara): eğitim pozisyonlarında faulü YAPAN, faulü YİYEN ve TEMAS noktası.

Amaç: sistemin faul ikilisini doğru seçip seçmediğini ölçmek ve doğru ikiliyi bulan küçük bir seçici
(sonra belki YOLO) eğitmek için elle etiket. YALNIZ EĞİTİM kümesi; test ve doğrulama hiç gösterilmez.
Kart etiketi, faul türü ve sistemin seçtiği ikili ekranda GÖSTERİLMEZ (işaretleme kör kalsın).

Ayırt etmek zorsa:
  - Canlı görüntüyü oynat (Boşluk), kare kare gez (sol/sağ ok), yavaşlat (S).
  - T ile yakın çekim TEKRARA geç: aynı ana atlar (ağır çekim katsayısı hesaba katılır). Tekrarda yalnız
    izlenir; kimin kim olduğunu anlayınca T ile canlıya dön.
  - Fare tekerleği / Z ile imlecin olduğu yere yakınlaş, C uzaklaş, R tam görüntü; sağ tuşla sürükle.
  - K: sistemin 75. karede bulduğu iskeletleri gri göster (hangi kişileri "görebildiğini" anlamak için;
    hangisini faul ikilisi seçtiği gösterilmez).
  - Gerçekten anlaşılmıyorsa N = "belli değil". Tahmin etme; belirsiz etiket seçiciyi bozar.

Tıklama yalnız CANLI görüntüde ve FAUL ANINDA (75. kare) kaydedilir, çünkü sistem ikiliyi o karede seçiyor.
Başka bir karede tıklarsan araç 75. kareye atlar, tekrar tıklarsın.

Sıra: 1) faulü yapan oyuncunun gövdesi  2) faulü yiyen oyuncunun gövdesi  3) temas noktası.

Tuşlar:
  Sol tık   sıradaki adımı işaretle          N   bu adım belli değil
  U         son adımı geri al                E   "emin değilim" işareti aç/kapa
  P         pozisyon kullanılamaz (faul görünmüyor, yanlış görüntü vb.; üç adım da belli değil)
  Boşluk    oynat / durdur                   Sol/sağ ok ya da , .   bir kare geri / ileri
  F         faul anına (75) git              S   hız: 1x / 0,5x / 0,25x
  T         kamera değiştir (canlı / tekrar) K   iskeletleri göster/gizle
  Z / C / R yakınlaş / uzaklaş / tam görüntü  (fare tekerleği ve sağ tuşla sürükleme de olur)
  Enter     kaydet, sonraki pozisyon         B   önceki pozisyon
  Q / Esc   kaydet ve çık

Kaydetme: her Enter/B/Q'da tüm cevaplar dosyaya yazılır; kapatıp açınca kaldığın yerden sürer.
Koordinatlar canlı kliptedir (clip_0, 1280x720 piksel), kare 75.

Çıktı (NDA, OneDrive dışı): futbol_veri/faul_rol_etiketleri/
  liste.csv      sabit sıra (eğitim pozisyonları, tohum 209 ile karışık; kart yazılmaz). --adet büyütülünce
                 ilk pozisyonlar aynı kalır.
  etiketler.csv  pozisyon başına bir satır: yapan_x/y, yiyen_x/y, temas_x/y (belli değilse boş),
                 *_durum (tiklandi / belli_degil), emin, kullanilamaz, tekrar_izlendi, sure_sn, zaman

Çalıştırma (PowerShell, proje klasöründe):
  python 3_kod/8_iyilestirme/faul_rol_isaretle.py              (ilk 100 pozisyon)
  python 3_kod/8_iyilestirme/faul_rol_isaretle.py --adet 300
  python 3_kod/8_iyilestirme/faul_rol_isaretle.py --olcek 0.7    (pencere ekrana sığmazsa küçült)
  python 3_kod/8_iyilestirme/faul_rol_isaretle.py --kontrol KLASOR  (pencere açmadan örnek ekran kaydeder)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ortak"))
from yollar import VERI_KOK  # noqa: E402

VIDEO_KOK = VERI_KOK / "mvfoul_720p"
POZ_KOK = VERI_KOK / "pozlar"
SECIM_CSV = VERI_KOK / "secim.csv"
CIKTI = VERI_KOK / "faul_rol_etiketleri"
LISTE_CSV, ETIKET_CSV = CIKTI / "liste.csv", CIKTI / "etiketler.csv"

TOHUM = 209
TEMAS = 75                      # faul anı karesi (sistem ikiliyi bu karede seçer)
OYNAT_ARALIK = (45, 105)        # canlıda döngü aralığı (faulün ±1,2 sn'si)
HIZLAR = (1.0, 0.5, 0.25)
KARE_MS = 40                    # 25 fps
YAKIN = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
MIN_KLIP_BAYT = 50_000          # MVFoul'da birkaç klip bozuk
PANEL_Y = 170
ADIMLAR = ("yapan", "yiyen", "temas")
ADIM_AD = {"yapan": "1) Faulü YAPAN oyuncunun gövdesine tıkla",
           "yiyen": "2) Faulü YİYEN oyuncunun gövdesine tıkla",
           "temas": "3) TEMAS noktasına tıkla (ayak-bacak, omuz...)"}
ADIM_RENK = {"yapan": (0, 0, 255), "yiyen": (255, 120, 0), "temas": (0, 230, 255)}   # BGR
KEMIKLER = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
            (23, 25), (25, 27), (24, 26), (26, 28), (0, 11), (0, 12))
OK_SOL, OK_SAG = (0x250000, ord(",")), (0x270000, ord("."))
TUS_ENTER, TUS_ESC = (13, 10), 27
ALANLAR = ["sira", "aksiyon_id"] + [f"{a}_{k}" for a in ADIMLAR for k in ("x", "y", "durum")] + \
          ["emin", "kullanilamaz", "tekrar_izlendi", "sure_sn", "zaman"]
PENCERE = "Faul rolu isaretleme"


# ---------------------------------------------------------------- liste ve kayıt
def liste_olustur() -> list[str]:
    """Uygun eğitim pozisyonlarının sabit karışık sırası (kart bilgisi yazılmaz)."""
    if LISTE_CSV.exists():
        with open(LISTE_CSV, encoding="utf-8", newline="") as f:
            return [r["aksiyon_id"] for r in csv.DictReader(f)]
    with open(SECIM_CSV, encoding="utf-8-sig", newline="") as f:
        secim = [r for r in csv.DictReader(f) if r["kume"] == "egitim"]
    uygun = sorted(r["aksiyon_id"] for r in secim
                   if r["aksiyon_id"].startswith("train/")
                   and (POZ_KOK / f"{r['aksiyon_id']}.npz").exists()
                   and _klip_saglam(VIDEO_KOK / r["aksiyon_id"] / "clip_0.mp4"))
    random.Random(TOHUM).shuffle(uygun)
    CIKTI.mkdir(parents=True, exist_ok=True)
    with open(LISTE_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sira", "aksiyon_id"])
        w.writerows(enumerate(uygun, 1))
    return uygun


def _klip_saglam(yol: Path) -> bool:
    return yol.exists() and yol.stat().st_size > MIN_KLIP_BAYT


def etiketleri_oku() -> dict[str, dict]:
    if not ETIKET_CSV.exists():
        return {}
    with open(ETIKET_CSV, encoding="utf-8", newline="") as f:
        return {r["aksiyon_id"]: r for r in csv.DictReader(f)}


def etiketleri_yaz(etiketler: dict[str, dict], sira: dict[str, int]) -> None:
    """Önce geçici dosyaya yazıp sonra yerine koyar: yarıda kesilirse eski dosya bozulmaz."""
    gecici = ETIKET_CSV.with_suffix(".tmp")
    with open(gecici, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ALANLAR)
        w.writeheader()
        for aid in sorted(etiketler, key=lambda a: sira[a]):
            w.writerow(etiketler[aid])
    os.replace(gecici, ETIKET_CSV)


# ---------------------------------------------------------------- video
@dataclass
class Klip:
    ad: str
    kareler: list[np.ndarray]
    hiz: float                  # ağır çekim katsayısı (canlı 1)

    def canli_to_klip(self, n: int) -> int:
        return int(np.clip(round(TEMAS + (n - TEMAS) * self.hiz), 0, len(self.kareler) - 1))

    def klip_to_canli(self, n: int) -> int:
        return int(round(TEMAS + (n - TEMAS) / self.hiz))


def klip_oku(yol: Path) -> list[np.ndarray]:
    v, kareler = cv2.VideoCapture(str(yol)), []
    while True:
        ok, kare = v.read()
        if not ok:
            break
        kareler.append(kare)
    v.release()
    return kareler


def tekrar_bilgileri(aid: str, aksiyonlar: dict) -> list[tuple[int, float, str]]:
    """Sağlam tekrar klipleri: (klip no, ağır çekim katsayısı, kamera adı)."""
    action = aksiyonlar[aid.split("_")[-1]]
    sonuc = []
    for i, k in enumerate(action["Clips"][1:], 1):
        if _klip_saglam(VIDEO_KOK / aid / f"clip_{i}.mp4"):
            sonuc.append((i, float(k.get("Replay speed") or 1.0), k.get("Camera type", "")))
    return sonuc


def iskeletler(aid: str) -> np.ndarray:
    d = np.load(POZ_KOK / f"{aid}.npz")
    return d["pozlar"][d["kare_no"] == TEMAS]


# ---------------------------------------------------------------- durum
@dataclass
class Durum:
    aid: str
    sira: int
    canli: Klip
    tekrarlar: list[tuple[int, float, str]]
    iskelet: np.ndarray
    cevap: dict = field(default_factory=dict)     # adım -> (x, y) ya da None (belli değil)
    emin: bool = True
    kullanilamaz: bool = False
    tekrar_izlendi: bool = False
    klip: Klip | None = None
    klip_sira: int = 0                            # 0 canlı, i: i. tekrar
    kare: int = TEMAS
    oynuyor: bool = False
    hiz_i: int = 0
    iskelet_goster: bool = False
    yakin_i: int = 0
    merkez: tuple[float, float] = (640.0, 360.0)
    fare: tuple[int, int] = (0, 0)
    surukle: tuple[int, int] | None = None
    mesaj: str = ""
    baslangic: float = field(default_factory=time.time)

    @property
    def aktif(self) -> Klip:
        return self.klip or self.canli

    @property
    def sonraki_adim(self) -> str | None:
        return next((a for a in ADIMLAR if a not in self.cevap), None)


def durum_kur(aid: str, sira: int, aksiyonlar: dict, eski: dict | None) -> Durum:
    canli = Klip("canlı", klip_oku(VIDEO_KOK / aid / "clip_0.mp4"), 1.0)
    d = Durum(aid, sira, canli, tekrar_bilgileri(aid, aksiyonlar), iskeletler(aid))
    if eski:
        for a in ADIMLAR:
            d.cevap[a] = (float(eski[f"{a}_x"]), float(eski[f"{a}_y"])) \
                if eski[f"{a}_durum"] == "tiklandi" else None
        d.emin, d.kullanilamaz = eski["emin"] == "1", eski["kullanilamaz"] == "1"
        d.tekrar_izlendi = eski["tekrar_izlendi"] == "1"
    return d


def kamera_degistir(d: Durum) -> None:
    canli_kare = d.kare if d.klip is None else d.klip.klip_to_canli(d.kare)
    d.klip_sira = (d.klip_sira + 1) % (len(d.tekrarlar) + 1)
    if d.klip_sira == 0:
        d.mesaj = ""
        d.klip, d.kare = None, int(np.clip(canli_kare, 0, len(d.canli.kareler) - 1))
    else:
        no, hiz, ad = d.tekrarlar[d.klip_sira - 1]
        d.klip = Klip(f"tekrar {d.klip_sira}/{len(d.tekrarlar)} ({ad}, {hiz:g}x ağır)",
                      klip_oku(VIDEO_KOK / d.aid / f"clip_{no}.mp4"), hiz)
        d.kare, d.tekrar_izlendi = d.klip.canli_to_klip(canli_kare), True
        d.mesaj = "Tekrarda yalnız izlenir; işaretlemek için T ile canlıya dön."
    d.yakin_i, d.merkez = 0, (d.aktif.kareler[0].shape[1] / 2, d.aktif.kareler[0].shape[0] / 2)
    if not d.tekrarlar:
        d.mesaj = "Bu pozisyonda sağlam tekrar klibi yok."


# ---------------------------------------------------------------- görünüm (yakınlaştırma)
def gorunum(d: Durum) -> tuple[float, float, float, float]:
    """Asıl karede gösterilen dikdörtgen (x0, y0, en, boy)."""
    h, w = d.aktif.kareler[0].shape[:2]
    en, boy = w / YAKIN[d.yakin_i], h / YAKIN[d.yakin_i]
    x0 = float(np.clip(d.merkez[0] - en / 2, 0, w - en))
    y0 = float(np.clip(d.merkez[1] - boy / 2, 0, h - boy))
    return x0, y0, en, boy


def ekrandan_kareye(d: Durum, px: int, py: int, ekran: tuple[int, int]) -> tuple[float, float]:
    x0, y0, en, boy = gorunum(d)
    return x0 + px * en / ekran[0], y0 + py * boy / ekran[1]


def kareden_ekrana(d: Durum, x: float, y: float, ekran: tuple[int, int]) -> tuple[int, int]:
    x0, y0, en, boy = gorunum(d)
    return int((x - x0) * ekran[0] / en), int((y - y0) * ekran[1] / boy)


def yakinlas(d: Durum, yon: int, ekran: tuple[int, int]) -> None:
    odak = ekrandan_kareye(d, *d.fare, ekran) if 0 <= d.fare[1] < ekran[1] else d.merkez
    d.yakin_i = int(np.clip(d.yakin_i + yon, 0, len(YAKIN) - 1))
    d.merkez = odak
    x0, y0, en, boy = gorunum(d)
    d.merkez = (x0 + en / 2, y0 + boy / 2)


# ---------------------------------------------------------------- çizim
def ciz(d: Durum, ekran: tuple[int, int], font: ImageFont.FreeTypeFont, ilerleme: str) -> np.ndarray:
    x0, y0, en, boy = gorunum(d)
    kare = d.aktif.kareler[min(d.kare, len(d.aktif.kareler) - 1)]
    kesit = kare[int(y0):int(y0 + boy), int(x0):int(x0 + en)]
    resim = cv2.resize(kesit, ekran, interpolation=cv2.INTER_CUBIC if d.yakin_i else cv2.INTER_AREA)
    if d.klip is None and d.kare == TEMAS:
        if d.iskelet_goster:
            _iskelet_ciz(d, resim, ekran)
        for a, nokta in d.cevap.items():
            if nokta is not None:
                p = kareden_ekrana(d, *nokta, ekran)
                cv2.circle(resim, p, 9, ADIM_RENK[a], 3)
                cv2.circle(resim, p, 2, ADIM_RENK[a], -1)
    tuval = np.zeros((ekran[1] + PANEL_Y, ekran[0], 3), np.uint8)
    tuval[:ekran[1]] = resim
    _zaman_cizgisi(d, tuval, ekran)
    return _panel_yazilari(d, tuval, ekran, font, ilerleme)


def _iskelet_ciz(d: Durum, resim: np.ndarray, ekran: tuple[int, int]) -> None:
    for poz in d.iskelet:
        for i, j in KEMIKLER:
            if poz[i, 2] > 0.3 and poz[j, 2] > 0.3:
                cv2.line(resim, kareden_ekrana(d, *poz[i, :2], ekran),
                         kareden_ekrana(d, *poz[j, :2], ekran), (235, 235, 235), 2, cv2.LINE_AA)


def _zaman_cizgisi(d: Durum, tuval: np.ndarray, ekran: tuple[int, int]) -> None:
    n, y, w = len(d.aktif.kareler), ekran[1] + 8, ekran[0]
    def xk(k: int) -> int:
        return int(k * (w - 1) / max(n - 1, 1))
    cv2.rectangle(tuval, (0, y), (w - 1, y + 10), (70, 70, 70), -1)
    temas = TEMAS if d.klip is None else d.klip.canli_to_klip(TEMAS)
    cv2.rectangle(tuval, (xk(temas) - 2, y - 3), (xk(temas) + 2, y + 13), (0, 200, 0), -1)
    cv2.rectangle(tuval, (xk(d.kare) - 1, y - 5), (xk(d.kare) + 1, y + 15), (0, 0, 255), -1)


def _panel_yazilari(d: Durum, tuval: np.ndarray, ekran: tuple[int, int],
                    font: ImageFont.FreeTypeFont, ilerleme: str) -> np.ndarray:
    adim = d.sonraki_adim
    kamera = "CANLI" if d.klip is None else d.klip.ad.upper()
    if adim and d.klip is None and d.kare == TEMAS:
        gorev = ADIM_AD[adim] + "   (anlaşılmıyorsa N)"
    elif adim:
        gorev = f"Sıradaki: {ADIM_AD[adim].split(' oyuncunun')[0].split(' noktasına')[0]}. İşaretlemek için " + \
            ("T ile canlıya dön, F ile faul anına git." if d.klip is not None else "F ile faul anına git.")
    else:
        gorev = "Üç adım tamam. Enter: kaydet ve sonraki  |  U: geri al"
    cevaplar = "  ".join(f"{a}: {'tamam' if d.cevap[a] else 'belli değil'}" for a in ADIMLAR if a in d.cevap)
    satirlar = [
        (f"{ilerleme}   |   {kamera}   kare {d.kare} (faul anı = yeşil çizgi)   |   "
         f"hız {HIZLAR[d.hiz_i]:g}x   yakınlık {YAKIN[d.yakin_i]:g}x"
         f"{'   |   EMİN DEĞİLİM' if not d.emin else ''}{'   |   KULLANILAMAZ' if d.kullanilamaz else ''}",
         (255, 255, 255)),
        (gorev, (80, 230, 255)),
        (cevaplar or " ", (200, 200, 200)),
        ("İzle:  Boşluk oynat · ←/→ kare · F faul anı · T kamera · S hız · Z/C/R yakınlık (tekerlek) · "
         "K iskelet", (150, 150, 150)),
        ("Etiket:  N belli değil · U geri al · E emin değilim · P kullanılamaz · Enter sonraki · "
         "B önceki · Q çık", (150, 150, 150)),
        (d.mesaj, (90, 90, 255)),
    ]
    pil = Image.fromarray(cv2.cvtColor(tuval, cv2.COLOR_BGR2RGB))
    ciz_ = ImageDraw.Draw(pil)
    for i, (metin, renk) in enumerate(satirlar):
        ciz_.text((8, ekran[1] + 26 + i * 23), metin, font=font, fill=renk[::-1])
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------- olaylar
def tikla(d: Durum, px: int, py: int, ekran: tuple[int, int]) -> None:
    if py >= ekran[1]:
        return
    if d.klip is not None or d.kare != TEMAS:
        if d.klip is not None:
            kamera_degistir_canliya(d)
        d.kare, d.oynuyor = TEMAS, False
        d.mesaj = "Faul anına (75. kare, canlı) geçildi. Şimdi tıkla."
        return
    adim = d.sonraki_adim
    if adim is None:
        d.mesaj = "Üç adım zaten tamam. Değiştirmek için U."
        return
    d.cevap[adim] = ekrandan_kareye(d, px, py, ekran)
    d.mesaj = ""


def kamera_degistir_canliya(d: Durum) -> None:
    while d.klip is not None:
        kamera_degistir(d)


def fare_olayi(olay: int, x: int, y: int, bayrak: int, veri: dict) -> None:
    d, ekran = veri["durum"], veri["ekran"]
    if d is None:
        return
    d.fare = (x, y)
    if olay == cv2.EVENT_LBUTTONDOWN:
        tikla(d, x, y, ekran)
    elif olay == cv2.EVENT_RBUTTONDOWN:
        d.surukle = (x, y)
    elif olay == cv2.EVENT_RBUTTONUP:
        d.surukle = None
    elif olay == cv2.EVENT_MOUSEMOVE and d.surukle and d.yakin_i:
        _, _, en, boy = gorunum(d)
        dx, dy = (x - d.surukle[0]) * en / ekran[0], (y - d.surukle[1]) * boy / ekran[1]
        d.merkez, d.surukle = (d.merkez[0] - dx, d.merkez[1] - dy), (x, y)
    elif olay == cv2.EVENT_MOUSEWHEEL:
        yakinlas(d, 1 if cv2.getMouseWheelDelta(bayrak) > 0 else -1, ekran)


def tus_isle(d: Durum, tus: int, ekran: tuple[int, int]) -> str | None:
    """Pozisyon değişecekse 'ileri' / 'geri' / 'cik' döner."""
    harf = chr(tus & 0xFF).lower() if tus < 0x10000 and (tus & 0xFF) < 128 else ""
    n = len(d.aktif.kareler)
    if tus in TUS_ENTER:
        if d.sonraki_adim is None:
            return "ileri"
        d.mesaj = "Önce üç adımı bitir (tıkla ya da N)."
    elif tus == TUS_ESC or harf == "q":
        return "cik"
    elif harf == "b":
        return "geri"
    elif harf == " ":
        d.oynuyor = not d.oynuyor
    elif tus in OK_SOL or tus in OK_SAG:
        d.oynuyor, d.kare = False, int(np.clip(d.kare + (1 if tus in OK_SAG else -1), 0, n - 1))
    elif harf == "f":
        d.oynuyor = False
        d.kare = TEMAS if d.klip is None else d.klip.canli_to_klip(TEMAS)
    elif harf == "t":
        kamera_degistir(d)
    elif harf in ("z", "c"):
        yakinlas(d, 1 if harf == "z" else -1, ekran)
    elif harf == "r":
        d.yakin_i = 0
    else:
        _etiket_tusu(d, harf)
    return None


def _etiket_tusu(d: Durum, harf: str) -> None:
    if harf == "s":
        d.hiz_i = (d.hiz_i + 1) % len(HIZLAR)
    elif harf == "k":
        d.iskelet_goster = not d.iskelet_goster
    elif harf == "n" and d.sonraki_adim:
        d.cevap[d.sonraki_adim], d.mesaj = None, ""
    elif harf == "u" and d.cevap:
        d.cevap.pop([a for a in ADIMLAR if a in d.cevap][-1])
        d.kullanilamaz = False
    elif harf == "e":
        d.emin = not d.emin
    elif harf == "p":
        d.kullanilamaz = not d.kullanilamaz
        d.cevap = {a: None for a in ADIMLAR} if d.kullanilamaz else {}


def oynat_adimi(d: Durum) -> None:
    if d.klip is None:
        bas, son = OYNAT_ARALIK
    else:
        bas, son = d.klip.canli_to_klip(OYNAT_ARALIK[0]), d.klip.canli_to_klip(OYNAT_ARALIK[1])
    d.kare = bas if d.kare >= son or d.kare < bas else d.kare + 1


def satir(d: Durum, onceki: dict | None) -> dict:
    s = {"sira": d.sira, "aksiyon_id": d.aid, "emin": int(d.emin), "kullanilamaz": int(d.kullanilamaz),
         "tekrar_izlendi": int(d.tekrar_izlendi),
         "sure_sn": round(time.time() - d.baslangic + float((onceki or {}).get("sure_sn") or 0), 1),
         "zaman": time.strftime("%Y-%m-%d %H:%M:%S")}
    for a in ADIMLAR:
        p = d.cevap[a]
        s[f"{a}_x"], s[f"{a}_y"] = (round(p[0], 1), round(p[1], 1)) if p else ("", "")
        s[f"{a}_durum"] = "tiklandi" if p else "belli_degil"
    return s


# ---------------------------------------------------------------- ana döngü
def pozisyon_dongusu(d: Durum, ekran: tuple[int, int], font, ilerleme: str, veri: dict) -> str:
    veri["durum"] = d
    while True:
        cv2.imshow(PENCERE, ciz(d, ekran, font, ilerleme))
        bekle = int(KARE_MS / HIZLAR[d.hiz_i]) if d.oynuyor else 30
        tus = cv2.waitKeyEx(bekle)
        if cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1:
            return "cik"
        if d.oynuyor:
            oynat_adimi(d)
        if tus != -1:
            sonuc = tus_isle(d, tus, ekran)
            if sonuc:
                return sonuc


def calistir(adet: int, olcek: float) -> None:
    liste = liste_olustur()[:adet]
    sira = {a: i for i, a in enumerate(liste, 1)}
    etiketler = etiketleri_oku()
    aksiyonlar = json.loads((VIDEO_KOK / "train" / "annotations.json").read_text(encoding="utf-8"))["Actions"]
    ekran = (int(1280 * olcek), int(720 * olcek))
    font = ImageFont.truetype("segoeui.ttf", 15)
    veri = {"durum": None, "ekran": ekran}
    cv2.namedWindow(PENCERE, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(PENCERE, fare_olayi, veri)
    i = next((k for k, a in enumerate(liste) if a not in etiketler), len(liste))
    while 0 <= i < len(liste):
        aid = liste[i]
        d = durum_kur(aid, i + 1, aksiyonlar, etiketler.get(aid))
        biten = sum(a in etiketler for a in liste)
        sonuc = pozisyon_dongusu(d, ekran, font, f"Pozisyon {i + 1}/{len(liste)} (biten {biten})", veri)
        if d.sonraki_adim is None:
            etiketler[aid] = satir(d, etiketler.get(aid))
            etiketleri_yaz(etiketler, {a: k for k, a in enumerate(liste_olustur(), 1)})
        if sonuc == "cik":
            break
        i += 1 if sonuc == "ileri" else -1
        i = max(i, 0)
    cv2.destroyAllWindows()
    biten = sum(a in etiketler for a in liste)
    print(f"Kaydedildi: {ETIKET_CSV}  ({biten}/{len(liste)} pozisyon bitti)")


def kontrol(klasor: Path, olcek: float) -> None:
    """Pencere açmadan birkaç örnek ekranı kaydeder (kodun doğru çizdiğini görmek için)."""
    klasor.mkdir(parents=True, exist_ok=True)
    liste = liste_olustur()
    aksiyonlar = json.loads((VIDEO_KOK / "train" / "annotations.json").read_text(encoding="utf-8"))["Actions"]
    ekran, font = (int(1280 * olcek), int(720 * olcek)), ImageFont.truetype("segoeui.ttf", 15)
    d = durum_kur(liste[0], 1, aksiyonlar, None)
    cv2.imwrite(str(klasor / "1_ilk.jpg"), ciz(d, ekran, font, "kontrol"))
    d.cevap["yapan"] = (600.0, 400.0)
    d.iskelet_goster, d.fare = True, (ekran[0] // 2, ekran[1] // 2)
    yakinlas(d, 2, ekran)
    cv2.imwrite(str(klasor / "2_yakin_iskelet.jpg"), ciz(d, ekran, font, "kontrol"))
    kamera_degistir(d)
    cv2.imwrite(str(klasor / "3_tekrar.jpg"), ciz(d, ekran, font, "kontrol"))
    print(f"{len(liste)} uygun eğitim pozisyonu; {len(d.tekrarlar)} tekrar; "
          f"{len(d.iskelet)} iskelet; canlı {len(d.canli.kareler)} kare -> {klasor}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--adet", type=int, default=100)
    p.add_argument("--olcek", type=float, default=0.82, help="pencere ölçeği (1536x864 ekranda 0.82 sığar)")
    p.add_argument("--kontrol", type=Path, help="pencere açmadan örnek ekranları bu klasöre kaydet")
    a = p.parse_args()
    if a.kontrol:
        kontrol(a.kontrol, a.olcek)
    else:
        calistir(a.adet, a.olcek)


if __name__ == "__main__":
    main()
