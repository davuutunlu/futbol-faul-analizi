"""Ön işleme fonksiyonları: HSV saha maskesi, gama, histogram eşitleme, CLAHE, Gauss / medyan filtre.

Sonraki aşamalar (oyuncu ayırma, MediaPipe) bu modülü içe aktarır; kendi başına çalıştırılmaz.
Deneme ve görselleştirme: on_isleme_denemesi.py.

Saha maskesi (ders 4–5, HSV):
  1. Kare Gauss filtresiyle hafifçe yumuşatılır (gürültülü pikseller maskeyi delmesin), HSV'ye çevrilir.
  2. "Yeşil olabilecek" pikseller (H 25..95, S ve V yeterince yüksek) seçilir ve bunların ton (H)
     histogramının tepesi bulunur. Her maçta çim tonu ve ışık farklı olduğu için sabit bir aralık
     yerine aralık bu tepenin ±TON_TOLERANS çevresinde kurulur (uyarlamalı eşik).
  3. Morfoloji: açma küçük yeşil gürültüyü siler, kapama saha çizgilerini ve küçük delikleri kapatır.
  4. Alanı yeterince büyük bağlı bileşenler "saha" kabul edilir. Bunların dış konturları içi dolu
     çizilerek "saha bölgesi" elde edilir (oyuncular dahil sahanın kapladığı alan).
  5. saha bölgesi VE yeşil değil = oyuncu / top / çizgi adayları (2. haftada oyuncu ayırmanın girdisi).

Kontrast (ders 6):
  - Histogram eşitleme: LAB uzayının L (parlaklık) kanalına uygulanır, renkler bozulmaz. Tüm kare için
    tek bir dönüşüm olduğundan parlak tribün / gölgeli saha gibi farklı bölgeleri birlikte zorlar.
  - CLAHE: kareyi döşemelere böler, her döşemede ayrı eşitleme yapar ve kırpma sınırıyla gürültünün
    aşırı büyümesini engeller. Gölgedeki oyuncunun detayını açarken parlak bölgeyi patlatmaz.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# --- Saha maskesi ayarları (OpenCV'de H: 0..179, S ve V: 0..255) -----------------
YESIL_H_MIN, YESIL_H_MAX = 25, 95      # "yeşil olabilir" geniş aralığı (tepe aramak için)
MIN_DOYGUNLUK = 40                     # gri/beyaz (çizgi, tribün betonu) yeşil sayılmasın
MIN_PARLAKLIK = 40                     # çok karanlık pikseller ton bilgisi taşımaz
TON_TOLERANS = 12                      # tepe tonun ± kaç birim çevresi saha sayılır
TEPE_YUMUSATMA = 5                     # ton histogramı tepe aranmadan önce kaç birimle yumuşatılır
BULANIKLIK_CEKIRDEK = (5, 5)
ACMA_CEKIRDEK = 5
KAPAMA_CEKIRDEK = 15
MIN_BILESEN_ORANI = 0.05               # karenin %5'inden küçük yeşil parçalar saha değil
MIN_YESIL_PIKSEL = 500                 # bundan az yeşil aday varsa karede saha yok sayılır
ADAY_ACMA_CEKIRDEK = 3                 # oyuncu adaylarında tek piksellik gürültüyü siler
MIN_ADAY_ALAN = 40                     # 720p'de uzak oyuncu bile ~100+ px; altı gürültü

# --- Kontrast ayarları ----------------------------------------------------------
CLAHE_KIRPMA = 2.0
CLAHE_DOSEME = (8, 8)
GAMA_HEDEF = 0.45                      # uyarlamalı gama: saha ortalama parlaklığı bu değere çekilir (0..1)
GAMA_MIN, GAMA_MAX = 0.4, 2.5          # aşırı dönüşümü engelle
FILTRE_CEKIRDEK = 5                    # Gauss / medyan filtre boyutu (720p'de oyuncu ~10–20 px genişlikte)


@dataclass(frozen=True)
class SahaSonucu:
    yesil_maske: np.ndarray      # 0/255, morfolojiden sonra çim pikselleri
    saha_bolgesi: np.ndarray     # 0/255, sahanın kapladığı alan (içindeki oyuncular dahil)
    aday_maske: np.ndarray       # 0/255, saha bölgesinde yeşil olmayan pikseller (oyuncu adayları)
    tepe_ton: int                # çimin bulunan ton değeri; saha yoksa -1
    saha_orani: float            # saha bölgesinin kareye oranı (0..1)


def _elips(boyut: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (boyut, boyut))


def tepe_tonu_bul(hsv: np.ndarray) -> int:
    """Yeşil aday piksellerin ton histogramındaki tepeyi döndürür; aday azsa -1."""
    h, s, v = cv2.split(hsv)
    aday = (h >= YESIL_H_MIN) & (h <= YESIL_H_MAX) & (s >= MIN_DOYGUNLUK) & (v >= MIN_PARLAKLIK)
    if int(aday.sum()) < MIN_YESIL_PIKSEL:
        return -1
    histogram = np.bincount(h[aday].ravel(), minlength=180).astype(np.float64)
    # 5 birimlik ortalama ile yumuşatılır: biçme şeritlerinin iki yakın tonu tepeyi oynatmasın
    yumusak = np.convolve(histogram, np.ones(TEPE_YUMUSATMA) / TEPE_YUMUSATMA, mode="same")
    return int(np.argmax(yumusak))


def _buyuk_bilesenler(maske: np.ndarray) -> np.ndarray:
    """Alanı MIN_BILESEN_ORANI'ndan büyük bileşenlerin dışbükey zarfını içi dolu çizer.

    Saha düz bir dikdörtgendir; perspektif izdüşümü de dışbükey bir dörtgendir. Dış kontur yerine
    dışbükey zarf kullanılınca saha kenarında (tribüne / panoya değerek) duran oyuncular da sahaya dahil
    olur; dış konturda bunlar sahanın "girintisi" sayılıp dışarıda kalıyordu.
    """
    min_alan = MIN_BILESEN_ORANI * maske.shape[0] * maske.shape[1]
    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    buyukler = [k for k in konturlar if cv2.contourArea(k) >= min_alan]
    bolge = np.zeros_like(maske)
    if buyukler:
        cv2.fillConvexPoly(bolge, cv2.convexHull(np.vstack(buyukler)), 255)
    return bolge


def saha_maskesi(kare_bgr: np.ndarray) -> SahaSonucu:
    """BGR kareden uyarlamalı HSV eşiğiyle saha maskesini, saha bölgesini ve oyuncu adaylarını çıkarır."""
    yumusak = cv2.GaussianBlur(kare_bgr, BULANIKLIK_CEKIRDEK, 0)
    hsv = cv2.cvtColor(yumusak, cv2.COLOR_BGR2HSV)
    bos = np.zeros(hsv.shape[:2], np.uint8)

    tepe = tepe_tonu_bul(hsv)
    if tepe < 0:
        return SahaSonucu(bos, bos, bos, -1, 0.0)

    alt = np.array([max(tepe - TON_TOLERANS, 0), MIN_DOYGUNLUK, MIN_PARLAKLIK], np.uint8)
    ust = np.array([min(tepe + TON_TOLERANS, 179), 255, 255], np.uint8)
    yesil = cv2.inRange(hsv, alt, ust)
    yesil = cv2.morphologyEx(yesil, cv2.MORPH_OPEN, _elips(ACMA_CEKIRDEK))
    # Büyük kapama sadece saha bölgesini bulmak için: çizgileri kapatır ama 720p'de ~10x25 px olan
    # oyuncuları da yeşille doldurur. Bu yüzden oyuncu adayları kapamasız maskeden çıkarılır.
    kapali = cv2.morphologyEx(yesil, cv2.MORPH_CLOSE, _elips(KAPAMA_CEKIRDEK))

    bolge = _buyuk_bilesenler(kapali)
    aday = cv2.bitwise_and(bolge, cv2.bitwise_not(yesil))
    aday = _kucukleri_at(cv2.morphologyEx(aday, cv2.MORPH_OPEN, _elips(ADAY_ACMA_CEKIRDEK)))
    oran = float(np.count_nonzero(bolge)) / bolge.size
    return SahaSonucu(yesil, bolge, aday, tepe, oran)


def _kucukleri_at(maske: np.ndarray) -> np.ndarray:
    """MIN_ADAY_ALAN pikselden küçük bağlı bileşenleri (gürültü, top izleri) siler."""
    sayi, etiketler, istatistik, _ = cv2.connectedComponentsWithStats(maske, connectivity=8)
    buyuk = np.flatnonzero(istatistik[1:, cv2.CC_STAT_AREA] >= MIN_ADAY_ALAN) + 1
    return np.where(np.isin(etiketler, buyuk), 255, 0).astype(np.uint8)


# --- Kontrast -------------------------------------------------------------------
def _l_kanalina_uygula(kare_bgr: np.ndarray, islem) -> np.ndarray:
    lab = cv2.cvtColor(kare_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    return cv2.cvtColor(cv2.merge((islem(l), a, b)), cv2.COLOR_LAB2BGR)


def histogram_esitle(kare_bgr: np.ndarray) -> np.ndarray:
    """Global histogram eşitleme (sadece L kanalı)."""
    return _l_kanalina_uygula(kare_bgr, cv2.equalizeHist)


def clahe_uygula(kare_bgr: np.ndarray, kirpma: float = CLAHE_KIRPMA,
                 doseme: tuple[int, int] = CLAHE_DOSEME) -> np.ndarray:
    """CLAHE (sadece L kanalı)."""
    clahe = cv2.createCLAHE(clipLimit=kirpma, tileGridSize=doseme)
    return _l_kanalina_uygula(kare_bgr, clahe.apply)


def gama_uygula(kare_bgr: np.ndarray, gama: float) -> np.ndarray:
    """Gama dönüşümü (ders 4–5), sadece L kanalı: L' = 255 · (L/255)^gama.

    gama < 1 karanlık bölgeleri açar, gama > 1 parlak bölgeleri koyulaştırır. Bakma tablosu (LUT) ile
    256 değer bir kez hesaplanır, her piksel tablodan okunur.
    """
    tablo = (255.0 * (np.arange(256) / 255.0) ** gama).round().clip(0, 255).astype(np.uint8)
    return _l_kanalina_uygula(kare_bgr, lambda l: cv2.LUT(l, tablo))


def uyarlamali_gama(kare_bgr: np.ndarray, maske: np.ndarray | None = None,
                    hedef: float = GAMA_HEDEF) -> tuple[np.ndarray, float]:
    """Her kare için ayrı gama: maske içindeki ortalama parlaklık hedef değere (0..1) çekilir.

    ort^gama = hedef  →  gama = log(hedef) / log(ort). Karanlık maçta gama < 1 (açar), çok parlak maçta
    gama > 1 (koyulaştırır). Böylece farklı stadyum / hava ışığı aynı düzeye getirilir.
    Not: L, OpenCV LAB'ın L* kanalıdır (algısal, doğrusal ışık değil); hedef 0,45 ≈ L* 45 demektir.
    Maske verilip boşsa (sahasız kare) kare değiştirilmez: gama = 1.
    """
    if maske is not None and not np.any(maske):
        return kare_bgr.copy(), 1.0
    l = parlaklik(kare_bgr)
    degerler = l[maske > 0] if maske is not None else l.ravel()
    ort = float(np.clip(degerler.mean() / 255.0, 0.02, 0.98))
    gama = float(np.clip(np.log(hedef) / np.log(ort), GAMA_MIN, GAMA_MAX))
    return gama_uygula(kare_bgr, gama), gama


# --- Gürültü filtreleri (ders 7–9) ---------------------------------------------
def _cekirdek_kontrol(cekirdek: int) -> None:
    if cekirdek < 3 or cekirdek % 2 == 0:
        raise ValueError(f"Filtre çekirdeği tek sayı ve ≥ 3 olmalı, verilen: {cekirdek}")


def gauss_filtre(kare_bgr: np.ndarray, cekirdek: int = FILTRE_CEKIRDEK) -> np.ndarray:
    """Gauss filtresi: komşuların ağırlıklı ortalaması; gürültüyü azaltır ama kenarları da yumuşatır."""
    _cekirdek_kontrol(cekirdek)
    return cv2.GaussianBlur(kare_bgr, (cekirdek, cekirdek), 0)


def medyan_filtre(kare_bgr: np.ndarray, cekirdek: int = FILTRE_CEKIRDEK) -> np.ndarray:
    """Medyan filtresi: komşuların ortancası; tuz-biber gürültüsünü siler, kenarları korur."""
    _cekirdek_kontrol(cekirdek)
    return cv2.medianBlur(kare_bgr, cekirdek)


def parlaklik(kare_bgr: np.ndarray) -> np.ndarray:
    """LAB L kanalı (0..255); ölçüm ve histogram çizimi için."""
    return cv2.cvtColor(kare_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]


def kontrast(l_kanali: np.ndarray, maske: np.ndarray | None = None) -> float:
    """RMS kontrast: parlaklığın standart sapması (istenirse sadece maske içinde)."""
    degerler = l_kanali[maske > 0] if maske is not None else l_kanali.ravel()
    return float(degerler.std()) if degerler.size else 0.0


def entropi(l_kanali: np.ndarray) -> float:
    """Parlaklık histogramının Shannon entropisi (bit). Yüksekse gri düzeyler daha dengeli dağılmış."""
    histogram = np.bincount(l_kanali.ravel(), minlength=256).astype(np.float64)
    p = histogram[histogram > 0] / histogram.sum()
    return float(-(p * np.log2(p)).sum())
