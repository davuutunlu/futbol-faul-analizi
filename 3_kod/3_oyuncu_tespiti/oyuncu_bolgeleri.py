"""Oyuncu bölgeleri: Otsu + morfoloji + şekil filtresi + watershed (ders 10–11).

Sonraki aşamalar (Haar karşılaştırması, MediaPipe kırpma) bu modülü içe aktarır.
Deneme ve görselleştirme: oyuncu_denemesi.py.

Adımlar:
  1. Çimden uzaklık haritası: her pikselin çevresindeki (101 px) çim piksellerinin ortalama LAB rengi
     "yerel çim rengi" kabul edilir (gölge / güneş ve biçme şeritleri dengelenir);
     her pikselin bu renge LAB uzaklığı hesaplanır (oyuncu, çizgi, top → büyük; çim → küçük).
  2. Otsu: eşik sadece saha bölgesi içindeki uzaklık değerlerinden otomatik bulunur. Sabit eşik yok,
     her karenin kendi histogramına göre çim / çim değil ayrımı yapılır.
  3. Çizgi temizliği: önce olasılıksal Hough dönüşümü 100 px'ten uzun düz çizgileri (orta çizgi, ceza
     sahası, kale çizgisi) bulup siler (ders 7–9). Sonra açma (elips) ince eğri çizgileri siler ama oyuncuların ince kol-bacaklarını da
     aşındırır. Bu yüzden ardından "geri büyütme" yapılır: kalan çekirdekler genişletilip orijinal Otsu
     maskesiyle VE'lenir (jeodezik genişleme). Oyuncunun şekli geri gelir, silinen çizgi geri gelmez
     (çekirdeği kalmadığı için).
  4. Şekil filtresi: alan, en-boy oranı, doluluk (alan / kutu alanı) ve katılık (alan / dışbükey zarf) ile çizgi parçaları, çember yayları,
     panel geçişleri gibi oyuncu olmayan bileşenler atılır.
  5. Watershed: medyan oyuncudan çok büyük bileşenler (birbirine değen oyuncular) ters mesafe haritasında
     gövde merkezlerinden başlatılan watershed ile bölünmeye çalışılır (parça çok küçükse bölme iptal). Bölünen bileşenin her parçası ayrı kutu olur,
     "birlesik" işaretlenir (faul anındaki temas genelde budur).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_on_isleme"))
from on_isleme import SahaSonucu  # noqa: E402

# --- Ayarlar (720p kareler için) ------------------------------------------------
UZAKLIK_BULANIKLIK = (3, 3)
YEREL_PENCERE = 101                  # px; yerel çim rengi bu pencerede ortalanır (oyuncudan büyük)
MIN_YEREL_CIM_ORANI = 0.2            # pencerenin en az %20'si çim değilse global çim rengi kullanılır
UZAKLIK_UST_YUZDELIK = 99.5          # uzaklık haritası bu yüzdeliğe göre 0..255'e ölçeklenir
SAHA_KENAR_ASINDIRMA = 7             # saha sınırındaki reklam panosu / tribün kırıntılarını at
CIZGI_ACMA_CEKIRDEK = 5              # 720p'de saha çizgisi ~3–4 px kalınlığında
GERI_BUYUTME_ADIM = 2                # jeodezik genişleme tekrar sayısı
BUYUK_BOLGE_CEKIRDEK = 31            # px; 720p'de en yakın oyuncunun gövdesi bile bundan dar
BUYUK_BOLGE_GENISLETME = 15
YAKIN_PLAN_ORANI = 0.02              # geniş ön plan karenin %2'sinden fazlaysa yakın çekim
YAKIN_PLAN_KENAR = 81                # px çaplı elipsle aşındırma ≈ saha kenarından 40 px içeride test
HOUGH_ESIK = 80                     # çizgi için gereken oy sayısı
HOUGH_MIN_UZUNLUK = 100              # px; oyuncu boyundan (~60 px) uzun olmalı
HOUGH_MAX_BOSLUK = 10                # px; oyuncunun kestiği çizgi parçaları birleşsin
HOUGH_CIZIM_KALINLIK = 9             # silinecek şeridin kalınlığı (perspektifte çizgi kalınlaşır)
MIN_ALAN = 80                        # px; uzak oyuncu bile ~150+ px
MAX_ALAN_ORANI = 0.03                # karenin %3'ünden büyük bileşen oyuncu değil (panel, geçiş efekti)
MAX_GENISLIK_ORANI = 0.15            # kare genişliğinin %15'inden geniş bileşen oyuncu değil
MIN_YUK_GEN, MAX_YUK_GEN = 0.4, 6.0  # kutu yükseklik / genişlik
MIN_DOLULUK = 0.25                   # alan / kutu alanı; çember yayı, çapraz çizgi ~0.05–0.15
BIRLESIK_KAT = 1.8                   # medyan alanın bu katından büyükse watershed denenir
WATERSHED_TEPE_ORANI = 0.5           # mesafe dönüşümünde maks. değerin bu oranı üstü = çekirdek
MIN_PARCA_ORANI = 0.35               # bölünen her parça en az tipik oyuncu alanının bu oranı olmalı
MIN_KATILIK = 0.45                   # alan / dışbükey zarf alanı; çember yayı içi boş → düşük
VARSAYILAN_OYUNCU_ALANI = 400        # karede az bileşen varsa medyan yerine kullanılır
# --- 2. sürüm (50 karelik doğruluk ölçümünden sonra eklenen yanlış alarm düzeltmeleri) ---
MIN_KALINLIK = 2.5                   # px; bileşenin içine sığan en büyük dairenin yarıçapı. Çizgi temizliği
                                     # 5 px açma yaptığı için kalan her bileşen ≥ 2,2; 2,0 eşiği hiçbir şey
                                     # atmıyordu (ölçüldü). 2,5: 5 yanlış alarm gider, oyuncu kaybı yok;
                                     # 3,0: 19 gider ama 1 oyuncu kaybolur
DIKEY_ORTUSME = 0.5                  # gövde–bacak birleştirme: yatay örtüşme ≥ dar kutunun %50'si
DIKEY_BOSLUK_ORANI = 0.4             # aradaki dikey boşluk ≤ kısa kutunun boyunun %40'ı
MAX_BIRLESIK_BOY_KAT = 3.0           # birleşen kutunun boyu ≤ karedeki medyan kutu boyunun 3 katı (medyana
                                     # küçük parçalar da girdiği için 2x gövde+bacağı birleştiremiyordu;
                                     # 3x'te 2+ kişili kutu 46 → 48, yani yanlış birleştirme nadir)
SABIT_STD_ESIGI = 4.0                # gri düzey; 13 karede (63–87) kutu piksellerinin medyan zamansal std'si
                                     # bunun altındaysa ekrana sabitlenmiş grafik (kanal logosu). 50 karede:
                                     # eşik 3–6 arası hiçbir oyuncu kutusunu atmıyor, ~32 logo kutusunu atıyor


@dataclass(frozen=True)
class Kutu:
    x: int
    y: int
    w: int
    h: int
    alan: int
    birlesik: bool    # watershed ile bölünmüş bir bileşenden mi geldi


@dataclass(frozen=True)
class OyuncuSonucu:
    uzaklik: np.ndarray       # 0..255 çimden uzaklık haritası
    otsu_esik: float          # -1: saha yok
    otsu_maske: np.ndarray    # ham Otsu ön planı (saha içinde)
    temiz_maske: np.ndarray   # çizgi temizliği + şekil filtresinden sonra
    kutular: tuple[Kutu, ...]
    yakin_plan: bool = False  # ipucu: MediaPipe önce tüm kareyi denesin (kutular yine de hesaplı)


def _elips(boyut: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (boyut, boyut))


def cimden_uzaklik(kare_bgr: np.ndarray, saha: SahaSonucu) -> np.ndarray:
    """Her pikselin YEREL çim rengine LAB uzaklığı, saha içindeki dağılıma göre 0..255 ölçekli.

    Yerel çim rengi (uyarlamalı arka plan kestirimi): her pikselin YEREL_PENCERE'lik çevresindeki
    sadece çim piksellerinin ortalaması (normalize edilmiş kutu filtresi: toplam(renk·maske) /
    toplam(maske)). Tek bir global çim rengi kullanılınca güneş/gölge ile ikiye bölünmüş sahalarda
    gölgedeki çimin tamamı ön plan çıkıyordu. Çevresinde yeterince çim olmayan pikseller (yakın plandaki
    büyük oyuncunun içi) global medyan çim rengiyle karşılaştırılır.
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(kare_bgr, UZAKLIK_BULANIKLIK, 0), cv2.COLOR_BGR2LAB)
    lab = lab.astype(np.float32)
    if not np.any(saha.yesil_maske):                 # medyan NaN olmasın
        return np.zeros(kare_bgr.shape[:2], np.uint8)
    cim = (saha.yesil_maske > 0).astype(np.float32)
    pencere = (YEREL_PENCERE, YEREL_PENCERE)
    payda = cv2.boxFilter(cim, -1, pencere, normalize=True)
    pay = cv2.boxFilter(lab * cim[:, :, None], -1, pencere, normalize=True)
    global_renk = np.median(lab[cim > 0], axis=0)
    yeterli = payda >= MIN_YEREL_CIM_ORANI
    cim_rengi = np.where(yeterli[:, :, None], pay / np.maximum(payda, 1e-6)[:, :, None], global_renk)
    uzaklik = np.linalg.norm(lab - cim_rengi, axis=2)
    ust = max(float(np.percentile(uzaklik[saha.saha_bolgesi > 0], UZAKLIK_UST_YUZDELIK)), 1.0)
    return np.clip(uzaklik * 255.0 / ust, 0, 255).astype(np.uint8)


def otsu_on_plan(uzaklik: np.ndarray, bolge: np.ndarray) -> tuple[float, np.ndarray]:
    """Otsu eşiği yalnız bölge içindeki piksellerden hesaplanır; (eşik, maske) döner."""
    degerler = uzaklik[bolge > 0].reshape(-1, 1)
    esik, _ = cv2.threshold(degerler, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    maske = np.where((uzaklik > esik) & (bolge > 0), 255, 0).astype(np.uint8)
    return float(esik), maske


def hough_cizgileri(maske: np.ndarray) -> np.ndarray:
    """Olasılıksal Hough ile uzun düz saha çizgilerini bulur, kalın çizilmiş çizgi maskesi döndürür.

    Oyuncular 720p geniş planda ~60 px'ten kısa olduğu için HOUGH_MIN_UZUNLUK'u geçemez.
    """
    cizgiler = cv2.HoughLinesP(maske, 1, np.pi / 180, HOUGH_ESIK,
                               minLineLength=HOUGH_MIN_UZUNLUK, maxLineGap=HOUGH_MAX_BOSLUK)
    sonuc = np.zeros_like(maske)
    if cizgiler is not None:
        # OpenCV 4: (N, 1, 4), OpenCV 5: (N, 4) → ikisinde de çalışsın (Colab'da 4.x var)
        for x1, y1, x2, y2 in cizgiler.reshape(-1, 4):
            cv2.line(sonuc, (int(x1), int(y1)), (int(x2), int(y2)), 255, HOUGH_CIZIM_KALINLIK)
    return sonuc


def cizgileri_temizle(maske: np.ndarray) -> np.ndarray:
    """Hough ile düz çizgileri, açma ile ince eğri çizgileri (çember) siler; sonra kalan çekirdekleri
    orijinal maske içinde geri büyütür (çizgi üstünde duran oyuncu, çizginin kestiği yeri geri kazanır)."""
    cekirdek = _elips(CIZGI_ACMA_CEKIRDEK)
    maske = cv2.bitwise_and(maske, cv2.bitwise_not(buyuk_bolgeler(maske)))
    cizgisiz = cv2.bitwise_and(maske, cv2.bitwise_not(hough_cizgileri(maske)))
    sonuc = cv2.morphologyEx(cizgisiz, cv2.MORPH_OPEN, cekirdek)
    for _ in range(GERI_BUYUTME_ADIM):
        sonuc = cv2.bitwise_and(cv2.dilate(sonuc, cekirdek), maske)
    return sonuc


def buyuk_bolgeler(maske: np.ndarray) -> np.ndarray:
    """Büyük çekirdekle açma: içine BUYUK_BOLGE_CEKIRDEK'lik daire sığan geniş düz alanlar kalır
    (ekran geçiş efekti, saha kenarındaki pano). Oyuncu ve çizgi bu kadar geniş değildir.
    Biraz genişletilip döndürülür ki kenar kırıntıları da gitsin."""
    buyuk = cv2.morphologyEx(maske, cv2.MORPH_OPEN, _elips(BUYUK_BOLGE_CEKIRDEK))
    return cv2.dilate(buyuk, _elips(BUYUK_BOLGE_GENISLETME))


def _oyuncu_gibi_mi(w: int, h: int, alan: int, kare_alani: int, kare_gen: int) -> bool:
    if not MIN_ALAN <= alan <= MAX_ALAN_ORANI * kare_alani:
        return False
    if w > MAX_GENISLIK_ORANI * kare_gen:
        return False
    if not MIN_YUK_GEN <= h / max(w, 1) <= MAX_YUK_GEN:
        return False
    return alan / float(w * h) >= MIN_DOLULUK


def sekil_filtresi(maske: np.ndarray, kalinlik_filtresi: bool = True
                   ) -> tuple[np.ndarray, list[tuple[int, int, int, int, int]]]:
    """Oyuncuya benzemeyen bileşenleri atar; (temiz maske, [(x, y, w, h, alan)]) döner."""
    yuk, gen = maske.shape
    sayi, etiketler, ist, _ = cv2.connectedComponentsWithStats(maske, connectivity=8)
    temiz = np.zeros_like(maske)
    kalanlar = []
    for i in range(1, sayi):
        x, y, w, h, alan = (int(v) for v in ist[i, :5])
        if not _oyuncu_gibi_mi(w, h, alan, yuk * gen, gen):
            continue
        bilesen = etiketler == i
        parca = bilesen[y:y + h, x:x + w]
        if _katilik(parca) < MIN_KATILIK or (kalinlik_filtresi and _kalinlik(parca) < MIN_KALINLIK):
            continue
        temiz[bilesen] = 255
        kalanlar.append((x, y, w, h, alan))
    return temiz, kalanlar


def _katilik(parca: np.ndarray) -> float:
    """Alan / dışbükey zarf alanı. Oyuncu ~0.6–0.9, ince eğri yay ~0.1–0.4."""
    konturlar, _ = cv2.findContours(parca.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    zarf_alani = cv2.contourArea(cv2.convexHull(np.vstack(konturlar)))
    return float(parca.sum()) / zarf_alani if zarf_alani > 0 else 0.0


def _kalinlik(parca: np.ndarray) -> float:
    """Bileşenin içine sığan en büyük dairenin yarıçapı (mesafe dönüşümünün tepesi).
    Saha çizgisi ve çember yayı birkaç piksel kalınlıktadır; oyuncu gövdesi daha kalındır."""
    dolgulu = cv2.copyMakeBorder(parca.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    return float(cv2.distanceTransform(dolgulu, cv2.DIST_L2, 5).max())


def _dikey_eslesir(ust: Kutu, alt: Kutu, max_boy: float) -> bool:
    """ust kutusunun hemen altında, aynı hizada duran alt kutusu aynı oyuncunun parçası mı?"""
    ortusme = min(ust.x + ust.w, alt.x + alt.w) - max(ust.x, alt.x)
    if ortusme < DIKEY_ORTUSME * min(ust.w, alt.w):
        return False
    bosluk = alt.y - (ust.y + ust.h)
    if bosluk > DIKEY_BOSLUK_ORANI * min(ust.h, alt.h):
        return False
    return max(ust.y + ust.h, alt.y + alt.h) - min(ust.y, alt.y) <= max_boy


def _birlestir(a: Kutu, b: Kutu) -> Kutu:
    x0, y0 = min(a.x, b.x), min(a.y, b.y)
    x1, y1 = max(a.x + a.w, b.x + b.w), max(a.y + a.h, b.y + b.h)
    return Kutu(x0, y0, x1 - x0, y1 - y0, a.alan + b.alan, False)


def dikey_parcalari_birlestir(kutular: list[Kutu]) -> list[Kutu]:
    """Gövdesi ve bacakları ayrı bileşen çıkan oyuncuyu tek kutu yapar (forma ile şort/çorap farklı
    renkte olunca Otsu arayı çim sayabiliyor). Morfolojik kapamanın kutu düzeyindeki karşılığı:
    üst üste, aynı hizada ve aralarında küçük boşluk olan iki kutu birleşir. Watershed ile bilerek
    bölünmüş (birlesik) kutulara dokunulmaz. Değişiklik kalmayana kadar tekrarlanır."""
    if len(kutular) < 2:
        return kutular
    max_boy = MAX_BIRLESIK_BOY_KAT * float(np.median([k.h for k in kutular]))
    sonuc = list(kutular)
    degisti = True
    while degisti:
        degisti = False
        for i in range(len(sonuc)):
            for j in range(len(sonuc)):
                a, b = sonuc[i], sonuc[j]
                if i == j or a.birlesik or b.birlesik or a.y > b.y:
                    continue
                if _dikey_eslesir(a, b, max_boy):
                    sonuc = [k for n, k in enumerate(sonuc) if n not in (i, j)] + [_birlestir(a, b)]
                    degisti = True
                    break
            if degisti:
                break
    return sonuc


def zamansal_degisim(gri_kareler: list[np.ndarray]) -> np.ndarray:
    """Aynı pozisyonun ardışık gri karelerinde her pikselin standart sapması. Kamera oyuncuyu takip
    ederken döndüğü için çim ve oyuncular ekranda kayar (yüksek std); kanal logosu gibi ekrana
    sabitlenmiş grafik piksel piksel yerinde kalır (std ≈ 0)."""
    return np.std(np.stack([g.astype(np.float32) for g in gri_kareler]), axis=0)


def sabit_kutulari_at(kutular: list[Kutu], degisim: np.ndarray, temiz: np.ndarray) -> list[Kutu]:
    """Ön plan piksellerinin medyan zamansal değişimi SABIT_STD_ESIGI'nin altındaki kutuları atar."""
    kalan = []
    for k in kutular:
        on_plan = temiz[k.y:k.y + k.h, k.x:k.x + k.w] > 0
        if not on_plan.any():
            kalan.append(k)
            continue
        if float(np.median(degisim[k.y:k.y + k.h, k.x:k.x + k.w][on_plan])) >= SABIT_STD_ESIGI:
            kalan.append(k)
    return kalan


def _sizanlari_cekirdege_ver(isaretler: np.ndarray, parca: np.ndarray, cekirdek: np.ndarray,
                            cekirdek_etiket: np.ndarray) -> np.ndarray:
    """Bileşen içinde arka plana (1) ya da sınıra (-1) düşmüş pikselleri en yakın çekirdeğin işaretine verir."""
    sizan = (parca > 0) & (isaretler <= 1)
    if not sizan.any():
        return isaretler
    # Her piksel için en yakın çekirdek pikselinin (sıfır pikselin) etiketi: Voronoi bölgeleri
    _, en_yakin = cv2.distanceTransformWithLabels(
        np.where(cekirdek > 0, 0, 255).astype(np.uint8), cv2.DIST_L2, 5,
        labelType=cv2.DIST_LABEL_PIXEL)
    # en_yakin piksel numarası → o çekirdek pikselinin watershed işareti (çekirdek etiketi + 1)
    cekirdek_pikselleri = cekirdek > 0
    tablo = np.zeros(int(en_yakin.max()) + 1, np.int32)
    tablo[en_yakin[cekirdek_pikselleri]] = cekirdek_etiket[cekirdek_pikselleri] + 1
    sonuc = isaretler.copy()
    sonuc[sizan] = tablo[en_yakin[sizan]]
    return sonuc


def _watershed_bol(maske: np.ndarray, kutu: tuple[int, int, int, int, int],
                   tipik_alan: float) -> list[Kutu]:
    """Tek bileşeni mesafe dönüşümü + watershed ile bölmeye çalışır; bölünemezse tek kutu döner.

    İşaretler: mesafe dönüşümünün tepeleri (gövde merkezleri) = çekirdekler, bileşen dışı = arka plan.
    Watershed renkli görüntü yerine ters mesafe haritası üzerinde çalışır (renkli görüntüde ikilinin
    birini neredeyse tamamen arka plana veriyordu). Arka plan işareti yine de ince kol-bacaklara ve
    sınır çizgisine (-1) birkaç piksel sızabildiği için, watershed'den sonra bileşenin çekirdeklere
    dağıtılmamış her pikseli EN YAKIN çekirdeğe verilir. Böylece hiçbir oyuncu pikseli kaybolmaz.
    """
    x, y, w, h, alan = kutu
    # Kutunun içine komşu bileşenlerin uçları da girebilir: sadece en büyük bileşen (kendisi) kalsın
    sayi_p, etiket_p, ist_p, _ = cv2.connectedComponentsWithStats(maske[y:y + h, x:x + w])
    kendisi = 1 + int(np.argmax(ist_p[1:, cv2.CC_STAT_AREA]))
    parca = np.where(etiket_p == kendisi, 255, 0).astype(np.uint8)
    mesafe = cv2.distanceTransform(parca, cv2.DIST_L2, 5)
    cekirdek = np.where(mesafe > WATERSHED_TEPE_ORANI * mesafe.max(), 255, 0).astype(np.uint8)
    sayi, cekirdek_etiket = cv2.connectedComponents(cekirdek)
    if sayi <= 2:                                    # arka plan + tek çekirdek: bölünemez
        return [Kutu(x, y, w, h, alan, False)]
    isaretler = cekirdek_etiket + 1                  # watershed'de 0 = bilinmeyen bölge
    isaretler[parca == 0] = 1                        # bileşen dışı = arka plan işareti
    isaretler[(parca > 0) & (cekirdek == 0)] = 0
    derinlik = 255 - cv2.normalize(mesafe, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.watershed(cv2.cvtColor(derinlik, cv2.COLOR_GRAY2BGR), isaretler)
    isaretler = _sizanlari_cekirdege_ver(isaretler, parca, cekirdek, cekirdek_etiket)
    kutular = []
    for etiket in range(2, sayi + 1):
        ys, xs = np.nonzero((isaretler == etiket) & (parca > 0))
        if xs.size == 0:
            continue
        kutular.append(Kutu(x + int(xs.min()), y + int(ys.min()), int(xs.max() - xs.min() + 1),
                            int(ys.max() - ys.min() + 1), int(xs.size), True))
    # Parçalardan biri tipik oyuncunun çok altındaysa bu bir kol/bacak/baş: bölme iptal
    if len(kutular) < 2 or min(k.alan for k in kutular) < MIN_PARCA_ORANI * tipik_alan:
        return [Kutu(x, y, w, h, alan, False)]
    return kutular


def yakin_plan_mi(otsu: np.ndarray, saha_bolgesi: np.ndarray) -> bool:
    """İçine BUYUK_BOLGE_CEKIRDEK'lik daire sığan ön plan alanı karenin YAKIN_PLAN_ORANI'ndan fazlaysa
    yakın çekimdir (uzak planda oyuncu gövdesi bu kadar geniş olmaz). Ekran geçiş efekti de bunu
    tetikleyebilir; o durumda da tüm kareyi MediaPipe'a vermek zararsızdır.

    Test saha kenarından YAKIN_PLAN_KENAR px içeride yapılır: dışbükey zarf sahanın üst kenarındaki
    pano / tribün şeritlerini de içine alıyor ve bunlar geniş olduğu için uzak planı yakın sanıyordu
    (ilk denemede işaretlenen 24 karenin sadece 7'si gerçek yakın plandı)."""
    ic_bolge = cv2.erode(saha_bolgesi, _elips(YAKIN_PLAN_KENAR))
    genis = cv2.morphologyEx(cv2.bitwise_and(otsu, ic_bolge), cv2.MORPH_OPEN,
                             _elips(BUYUK_BOLGE_CEKIRDEK))
    return np.count_nonzero(genis) >= YAKIN_PLAN_ORANI * otsu.size


def oyuncu_bolgeleri(kare_bgr: np.ndarray, saha: SahaSonucu,
                     zaman_degisimi: np.ndarray | None = None, surum: int = 2) -> OyuncuSonucu:
    """Saha maskesinden yola çıkarak oyuncu bölgelerini ve kutularını bulur.

    zaman_degisimi: zamansal_degisim() çıktısı (aynı pozisyonun 13 karesinden). Verilmezse logo filtresi
    çalışmaz (tek kareye bakarak ekrana sabit grafik ayırt edilemez).
    surum=1: ilk sürüm (karşılaştırma için); surum=2: kalınlık filtresi + logo filtresi + dikey birleştirme.
    """
    bos = np.zeros(kare_bgr.shape[:2], np.uint8)
    if saha.tepe_ton < 0 or not np.any(saha.saha_bolgesi):
        return OyuncuSonucu(bos, -1.0, bos, bos, ())

    uzaklik = cimden_uzaklik(kare_bgr, saha)
    bolge = cv2.erode(saha.saha_bolgesi, _elips(SAHA_KENAR_ASINDIRMA))
    if not np.any(bolge):
        return OyuncuSonucu(uzaklik, -1.0, bos, bos, ())
    esik, otsu = otsu_on_plan(uzaklik, bolge)
    # Yakın plan sadece ipucu: kutular yine de hesaplanır. MediaPipe aşaması yakın planda önce tüm
    # kareyi dener, kişi bulamazsa kutulara geçer (yanlış "yakın plan" işareti bir şey kaybettirmez).
    yakin = yakin_plan_mi(otsu, saha.saha_bolgesi)
    temiz, bilesenler = sekil_filtresi(cizgileri_temizle(otsu), kalinlik_filtresi=surum >= 2)

    alanlar = [b[4] for b in bilesenler]
    tipik = float(np.median(alanlar)) if len(alanlar) >= 3 else VARSAYILAN_OYUNCU_ALANI
    kutular: list[Kutu] = []
    for b in bilesenler:
        if b[4] > BIRLESIK_KAT * tipik:
            kutular.extend(_watershed_bol(temiz, b, tipik))
        else:
            kutular.append(Kutu(*b, birlesik=False))
    if surum >= 2:
        # Önce logo parçaları atılır; yoksa birleştirme onları tek kutuda toplayıp filtreden kaçırıyor
        if zaman_degisimi is not None and zaman_degisimi.shape == temiz.shape:
            kutular = sabit_kutulari_at(kutular, zaman_degisimi, temiz)
        kutular = dikey_parcalari_birlestir(kutular)
    return OyuncuSonucu(uzaklik, esik, otsu, temiz, tuple(kutular), yakin_plan=yakin)
