"""Saha çizgileri ve ceza sahası (ders 7–9: Gauss filtre, Canny kenar bulma, Hough dönüşümü).

Sonraki aşamalar içe aktarır; deneme ve ölçüm: saha_cizgileri_denemesi.py.

Adımlar:
  1. Çizgi adayı pikseller: saha bölgesinin içinde, L kanalında beyaz top-hat (çizgi çevresindeki çimden
     parlak ve ince) + düşük doygunluk (beyaz). Top-hat = görüntü − açma(görüntü): açma ince parlak
     yapıları siler, fark sadece onları bırakır. Eşik Otsu ile seçilir.
  2. Canny: Gauss ile yumuşatılmış gri kare üzerinde kenarlar bulunur ve sadece çizgi adaylarının
     yakınındaki kenarlar tutulur (oyuncu, gölge sınırı, reklam kenarları elenir).
  3. Olasılıksal Hough (HoughLinesP): kenarlardan düz çizgi parçaları. Aynı doğru üzerindeki parçalar
     (açı ve doğruya uzaklık yakın) tek çizgide birleştirilir. Çizginin iki kenarı (Canny her çizgiye iki
     kenar verir) da böylece tek çizgi olur.
  4. Yön sınıfı: ana kameradan bakınca kale çizgisine paralel çizgiler (kale çizgisi, ceza sahası ön
     çizgisi, orta çizgi) dik/eğik görünür = ENINE; taç çizgisine paralel çizgiler (ceza sahası yan
     çizgileri, taç çizgisi) yataya yakındır = BOYUNA.
  5. Ceza sahası (sadece İPUCU, doğruluğu ölçülmedi): bir enine çizgi + ucu o çizgiye değen en az bir boyuna çizgi = ceza sahası köşesi.
     Köşedeki boyuna çizginin uzandığı taraf ceza sahasının içidir (kaleye doğru). Orta çizgi saha boyunca
     uzanır ve köşesi yoktur, bu yüzden ceza sahası sayılmaz.
     Bölge: enine çizginin kale tarafı ∩ (iki yan çizgi görünürse) aralarındaki şerit.
     Bilinen sınır: perspektif yüzünden kaleye yakın çekimlerde ceza sahası ön çizgisi yatık, yan çizgileri
     dik görünebiliyor; sabit açı eşiği (ENINE_MIN_ACI) o zaman aileleri karıştırıyor. Sağlam çözüm kaçış
     noktası / homografi gerektirir (projenin kapsamı dışı, 26 Kasım kararı: sade tutuldu).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

TOPHAT_CEKIRDEK = 15          # px; 720p'de çizgi ~3–6 px, oyuncu gövdesi ~10–20 px
MAKS_DOYGUNLUK = 90           # beyaz çizgi: S düşük (yeşil çim ~100+)
MIN_TOPHAT = 12               # Otsu eşiği bundan düşük çıkarsa (karede çizgi yok) bu kullanılır
SAHA_ASINDIRMA = 9            # saha kenarındaki pano/tribün sınırını alma
GAUSS_CEKIRDEK = (5, 5)
MEDYAN_CEKIRDEK = 5
CANNY_ALT, CANNY_UST = 40, 120
ADAY_GENISLETME = 5           # kenarlar, çizgi adayının bu kadar yakınında olmalı
HOUGH_ESIK = 40
HOUGH_MIN_UZUNLUK = 60
HOUGH_MAX_BOSLUK = 20
BIRLESTIRME_ACI = 4.0         # derece; aynı doğru sayılmak için açı farkı
BIRLESTIRME_MESAFE = 10.0     # px; parçanın orta noktasının diğer doğruya uzaklığı
BIRLESTIRME_BOSLUK = 120.0    # px; iki parça arasında en fazla bu kadar boşluk
MIN_CIZGI_UZUNLUK = 80        # birleştirmeden sonra bundan kısa çizgi atılır
MIN_ENINE_UZUNLUK = 120      # px; daha kısa enine parça çoğunlukla oyuncu/çember kırıntısı
ENINE_MIN_ACI = 25.0          # derece; |açı| ≥ bu ise enine (kale çizgisine paralel)
KOSE_MESAFE = 25.0            # px; boyuna çizginin ucu enine çizgiye bu kadar yakınsa köşe
KOSE_MIN_ACI = 20.0           # derece; köşedeki iki çizgi arasında en az bu açı (neredeyse paralel = köşe değil)
YAN_MIN_ARALIK = 50.0         # px; iki yan çizginin orta noktaları bundan yakınsa aynı çizginin kopyası sayılır
ORTA_CIZGI_ORANI = 0.85       # enine çizgi saha bölgesinin dikey boyunun bu oranından uzunsa orta çizgi
                              # (ceza sahası ön çizgisi sahanın tamamını kesmez)

Cizgi = tuple[float, float, float, float]   # x1, y1, x2, y2


@dataclass(frozen=True)
class CezaSahasi:
    on_cizgi: Cizgi                 # ceza sahası ön çizgisi (enine)
    yan_cizgiler: tuple[Cizgi, ...]  # köşeye bağlanan boyuna çizgiler (1 veya 2)
    ic_isaret: float                # ön çizginin hangi tarafı içerisi (+1 / −1, işaretli uzaklıkla)


@dataclass(frozen=True)
class CizgiSonucu:
    aday_maske: np.ndarray          # beyaz çizgi adayı pikseller (top-hat + düşük doygunluk)
    kenarlar: np.ndarray            # Canny kenarları (adaylara yakın olanlar)
    cizgiler: tuple[Cizgi, ...]     # birleştirilmiş Hough çizgileri
    enine: tuple[Cizgi, ...]
    boyuna: tuple[Cizgi, ...]
    ceza_sahasi: CezaSahasi | None
    orta_cizgi: Cizgi | None        # sahayı boydan boya kesen enine çizgi


def _elips(boyut: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (boyut, boyut))


# --- 1–2: aday pikseller ve Canny ----------------------------------------------
def cizgi_adaylari(kare_bgr: np.ndarray, saha_bolgesi: np.ndarray,
                   haric_maske: np.ndarray | None = None) -> np.ndarray:
    lab_l = cv2.cvtColor(kare_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    tophat = cv2.morphologyEx(lab_l, cv2.MORPH_TOPHAT, _elips(TOPHAT_CEKIRDEK))
    bolge = cv2.erode(saha_bolgesi, _elips(SAHA_ASINDIRMA))
    if haric_maske is not None:          # oyuncular (beyaz forma çizgi gibi görünür)
        bolge = cv2.bitwise_and(bolge, cv2.bitwise_not(haric_maske))
    if not np.any(bolge):
        return np.zeros_like(lab_l)
    esik, _ = cv2.threshold(tophat[bolge > 0].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    esik = max(esik, MIN_TOPHAT)
    doygunluk = cv2.cvtColor(kare_bgr, cv2.COLOR_BGR2HSV)[:, :, 1]
    return np.where((tophat > esik) & (doygunluk < MAKS_DOYGUNLUK) & (bolge > 0), 255, 0).astype(np.uint8)


def ham_canny(kare_bgr: np.ndarray, on_filtre: str = "gauss") -> np.ndarray:
    """Gri karede Canny; önce gürültü filtresi: 'gauss', 'medyan' veya 'yok' (karşılaştırma için)."""
    gri = cv2.cvtColor(kare_bgr, cv2.COLOR_BGR2GRAY)
    if on_filtre == "gauss":
        gri = cv2.GaussianBlur(gri, GAUSS_CEKIRDEK, 0)
    elif on_filtre == "medyan":
        gri = cv2.medianBlur(gri, MEDYAN_CEKIRDEK)
    elif on_filtre != "yok":
        raise ValueError(f"Bilinmeyen filtre: {on_filtre}")
    return cv2.Canny(gri, CANNY_ALT, CANNY_UST)


def canny_kenarlari(kare_bgr: np.ndarray, aday: np.ndarray, on_filtre: str = "gauss") -> np.ndarray:
    """Canny kenarlarından sadece beyaz çizgi adaylarına yakın olanlar."""
    return cv2.bitwise_and(ham_canny(kare_bgr, on_filtre), cv2.dilate(aday, _elips(ADAY_GENISLETME)))


# --- 3: Hough ve birleştirme ----------------------------------------------------
def _aci(c: Cizgi) -> float:
    """Derece, (−90, 90]; 0 = yatay."""
    a = np.degrees(np.arctan2(c[3] - c[1], c[2] - c[0]))
    if a <= -90:
        a += 180
    elif a > 90:
        a -= 180
    return float(a)


def _uzunluk(c: Cizgi) -> float:
    return float(np.hypot(c[2] - c[0], c[3] - c[1]))


def _dogruya_uzaklik(p: np.ndarray, c: Cizgi) -> float:
    a, b = np.array(c[:2]), np.array(c[2:])
    d = b - a
    n = np.linalg.norm(d)
    if n == 0:
        return float(np.linalg.norm(p - a))
    return float(abs(d[0] * (p[1] - a[1]) - d[1] * (p[0] - a[0])) / n)


def _aci_farki(a: float, b: float) -> float:
    f = abs(a - b) % 180
    return min(f, 180 - f)


def _ayni_dogru(c1: Cizgi, c2: Cizgi) -> bool:
    if _aci_farki(_aci(c1), _aci(c2)) > BIRLESTIRME_ACI:
        return False
    for p in (np.array(c2[:2]), np.array(c2[2:])):
        if _dogruya_uzaklik(p, c1) > BIRLESTIRME_MESAFE:
            return False
    # Doğru boyunca aralarındaki boşluk
    yon = np.array(c1[2:]) - np.array(c1[:2])
    yon = yon / max(np.linalg.norm(yon), 1e-6)
    t1 = sorted([0.0, float(np.dot(np.array(c1[2:]) - np.array(c1[:2]), yon))])
    t2 = sorted(float(np.dot(np.array(p) - np.array(c1[:2]), yon)) for p in (c2[:2], c2[2:]))
    bosluk = max(t2[0] - t1[1], t1[0] - t2[1], 0.0)
    return bosluk <= BIRLESTIRME_BOSLUK


def _birlestir(grup: list[Cizgi]) -> Cizgi:
    """Gruptaki uç noktaların en uzak iki projeksiyonunu birleştirir (ortak yön boyunca)."""
    noktalar = np.array([p for c in grup for p in (c[:2], c[2:])], dtype=np.float64)
    merkez = noktalar.mean(axis=0)
    _, _, vt = np.linalg.svd(noktalar - merkez)
    yon = vt[0]
    t = (noktalar - merkez) @ yon
    a, b = merkez + t.min() * yon, merkez + t.max() * yon
    return (float(a[0]), float(a[1]), float(b[0]), float(b[1]))


def hough_cizgileri(kenarlar: np.ndarray) -> list[Cizgi]:
    ham = cv2.HoughLinesP(kenarlar, 1, np.pi / 180, HOUGH_ESIK,
                          minLineLength=HOUGH_MIN_UZUNLUK, maxLineGap=HOUGH_MAX_BOSLUK)
    if ham is None:
        return []
    # OpenCV sürümüne göre (N,1,4) veya (N,4) döner
    parcalar: list[Cizgi] = sorted((tuple(float(v) for v in h) for h in np.asarray(ham).reshape(-1, 4)),
                                   key=_uzunluk, reverse=True)
    # Tek tur yetmez: büyüyen bir grup, önceden ayrı kalmış bir grupla sonradan aynı doğruya düşebilir
    # (ör. oyuncu kutusunun ikiye böldüğü taç çizgisi). Çizgi sayısı değişmeyene kadar tekrarlanır.
    cizgiler = _bir_tur_birlestir(parcalar)
    while True:
        yeni = _bir_tur_birlestir(sorted(cizgiler, key=_uzunluk, reverse=True))
        if len(yeni) == len(cizgiler):
            break
        cizgiler = yeni
    return [c for c in cizgiler if _uzunluk(c) >= MIN_CIZGI_UZUNLUK]


def _bir_tur_birlestir(parcalar: list[Cizgi]) -> list[Cizgi]:
    """Her parçayı aynı doğrudaki ilk gruba ekler; grup yoksa yeni grup açar."""
    gruplar: list[list[Cizgi]] = []
    for p in parcalar:
        for g in gruplar:
            if _ayni_dogru(_birlestir(g), p):
                g.append(p)
                break
        else:
            gruplar.append([p])
    return [_birlestir(g) for g in gruplar]


# --- 4–5: yön sınıfı ve ceza sahası ----------------------------------------------
def isaretli_uzaklik(p: tuple[float, float], c: Cizgi) -> float:
    x1, y1, x2, y2 = c
    n = max(np.hypot(x2 - x1, y2 - y1), 1e-6)
    return float(((x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1)) / n)


def _orta_cizgi_mi(e: Cizgi, saha_boyu: float) -> bool:
    """Dikey boyu saha bölgesinin dikey boyunun ORTA_CIZGI_ORANI'ndan fazla olan enine çizgi."""
    return abs(e[3] - e[1]) >= ORTA_CIZGI_ORANI * saha_boyu


def _ceza_sahasi_bul(enine: list[Cizgi], boyuna: list[Cizgi], saha_boyu: float) -> CezaSahasi | None:
    adaylar = []
    for e in enine:
        if _orta_cizgi_mi(e, saha_boyu):
            continue                                   # sahayı boydan boya kesen: orta çizgi
        yanlar, isaretler = [], []
        for b in sorted(boyuna, key=_uzunluk, reverse=True):
            if _aci_farki(_aci(b), _aci(e)) < KOSE_MIN_ACI:
                continue                               # neredeyse paralel: köşe olamaz
            uclar = (b[:2], b[2:])
            uz = [abs(isaretli_uzaklik(u, e)) for u in uclar]
            yakin = int(np.argmin(uz))
            if uz[yakin] > KOSE_MESAFE:
                continue
            # Köşe ucu enine çizginin uzunluğu boyunca (biraz pay ile) olmalı
            if not _ucu_parcanin_icinde(uclar[yakin], e):
                continue
            if any(_orta_nokta_uzakligi(b, y) < YAN_MIN_ARALIK for y in yanlar):
                continue                               # aynı yan çizginin kopyası
            uzak = uclar[1 - yakin]
            yanlar.append(b)
            isaretler.append(np.sign(isaretli_uzaklik(uzak, e)))
        if yanlar:
            ic = float(np.sign(sum(isaretler)) or isaretler[0])
            adaylar.append((len(yanlar), _uzunluk(e), CezaSahasi(e, tuple(yanlar[:2]), ic)))
    if not adaylar:
        return None
    return max(adaylar, key=lambda a: (a[0], a[1]))[2]


def _orta_nokta_uzakligi(c1: Cizgi, c2: Cizgi) -> float:
    return float(np.hypot((c1[0] + c1[2] - c2[0] - c2[2]) / 2, (c1[1] + c1[3] - c2[1] - c2[3]) / 2))


def _ucu_parcanin_icinde(p, c: Cizgi) -> bool:
    a, b = np.array(c[:2]), np.array(c[2:])
    d = b - a
    t = float(np.dot(np.array(p) - a, d) / max(np.dot(d, d), 1e-6))
    pay = KOSE_MESAFE / max(np.linalg.norm(d), 1e-6)
    return -pay <= t <= 1 + pay


def saha_cizgileri(kare_bgr: np.ndarray, saha_bolgesi: np.ndarray,
                   haric_maske: np.ndarray | None = None, on_filtre: str = "gauss") -> CizgiSonucu:
    """haric_maske: çizgi aranmayacak pikseller (oyuncu kutuları, oyuncu_kutu_maskesi() ile)."""
    aday = cizgi_adaylari(kare_bgr, saha_bolgesi, haric_maske)
    kenar = canny_kenarlari(kare_bgr, aday, on_filtre)
    cizgiler = hough_cizgileri(kenar)
    enine = [c for c in cizgiler if abs(_aci(c)) >= ENINE_MIN_ACI and _uzunluk(c) >= MIN_ENINE_UZUNLUK]
    boyuna = [c for c in cizgiler if abs(_aci(c)) < ENINE_MIN_ACI]
    ys = np.flatnonzero(saha_bolgesi.any(axis=1))
    saha_boyu = float(ys[-1] - ys[0]) if ys.size else float(kare_bgr.shape[0])
    ceza = _ceza_sahasi_bul(enine, boyuna, saha_boyu)
    ortalar = [e for e in enine if _orta_cizgi_mi(e, saha_boyu)]
    orta = max(ortalar, key=_uzunluk) if ortalar else None
    return CizgiSonucu(aday, kenar, tuple(cizgiler), tuple(enine), tuple(boyuna), ceza, orta)


def ceza_sahasinda_mi(p: tuple[float, float], ceza: CezaSahasi | None) -> bool:
    """Nokta ceza sahasının içinde mi: ön çizginin kale tarafında ve (görünüyorsa) yan çizgiler arasında."""
    if ceza is None:
        return False
    if np.sign(isaretli_uzaklik(p, ceza.on_cizgi)) != ceza.ic_isaret:
        return False
    if len(ceza.yan_cizgiler) == 2:
        s1 = np.sign(isaretli_uzaklik(p, ceza.yan_cizgiler[0]))
        s2 = np.sign(isaretli_uzaklik(p, ceza.yan_cizgiler[1]))
        # İki yan çizgi paralel ve aynı yönde çizilmişse içerisi zıt işaretli taraftadır
        y0, y1 = ceza.yan_cizgiler
        if np.dot(np.subtract(y0[2:], y0[:2]), np.subtract(y1[2:], y1[:2])) < 0:
            s2 = -s2
        return bool(s1 != s2)
    return True


def oyuncu_kutu_maskesi(boyut: tuple[int, int], kutular, pay: int = 4) -> np.ndarray:
    """Oyuncu kutularını (x, y, w, h özellikli) pay kadar büyütüp içi dolu maske yapar."""
    maske = np.zeros(boyut, np.uint8)
    for k in kutular:
        cv2.rectangle(maske, (k.x - pay, k.y - pay), (k.x + k.w + pay, k.y + k.h + pay), 255, cv2.FILLED)
    return maske
