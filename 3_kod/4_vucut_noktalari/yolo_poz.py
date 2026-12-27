"""YOLO11-pose yardımcıları (3. hafta ana vücut noktası modeli; MediaPipe yerine).

Neden YOLO: Kehanet pencerelerinde (faul yerini kusursuz bilsek bile) MediaPipe iç içe geçmiş faul
ikilisinin ikisini birden 46 karenin ancak 5'inde buldu; YOLO11m-pose 23'ünde (%50). MediaPipe tek kişilik
bir "önce kişi bul, sonra noktalarını çıkar" modeli; YOLO-pose ise her kişiyi ayrı kutuyla aynı anda bulur,
üst üste binen iki oyuncuyu ayırmakta bu yüzden çok daha iyi.

Bu modül iki iş yapar:
  1. Kişi tespiti: 720p kareyi 3x2 örtüşen parçaya bölüp her parçayı büyüterek YOLO'ya verir (oyuncular
     ~58 px; tüm kare tek seferde verilince oyuncuların çoğu kaçıyor). Parça sınırında ikiye bölünen
     kişiler "küçük kutunun büyük kısmı örtüşüyor" kuralıyla teke indirilir.
  2. Vücut noktaları: bir pencere kırpıp YOLO-pose'a verir, 17 COCO noktasını MediaPipe'ın 33 noktalık
     dizilimine yerleştirir. Böylece eşleştirme, çizim ve ileride diz açısı / ayak yüksekliği gibi
     özellikler iki model için de AYNI indekslerle çalışır. YOLO'da olmayan 16 nokta (parmaklar, topuk,
     ağız…) görünürlük 0 ile gelir; görünür oran yalnızca YOLO'nun verdiği 17 noktada hesaplanmalıdır.

Faul ikilisi seçimi (etiket kullanmaz): bulunan kişi çiftlerinden puanı en düşük olan(lar):
  puan = (merkezler arası uzaklık / ortalama boy) + MERKEZ_AGIRLIGI × (ikili merkezinin kare merkezine
         uzaklığı / MERKEZ_OLCEGI)^2
  Yani birbirine değen ve yayın kamerasının ortaladığı iki oyuncu. Ağırlık 46 geliştirme karesinde seçildi
  (28 Kas, güven 0,15 ve 960 px ile: top-1 17/46, top-3 33/46); ayrık 58 karede ayarlanmadı.
"""

from __future__ import annotations

import itertools
import os
from dataclasses import dataclass
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("YOLO_VERBOSE", "False")
from ultralytics import YOLO  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ortak"))
from yollar import VERI_KOK  # noqa: E402  (veri klasörü tek yerde: 3_kod/ortak/yollar.py)
MODEL_KLASORU = VERI_KOK / "modeller"
VARSAYILAN_MODEL = "yolo11m-pose.pt"

# COCO 17 → MediaPipe 33 indeksleri (burun, gözler, kulaklar, omuz, dirsek, bilek, kalça, diz, ayak bileği)
COCO_MP = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
MP_NOKTA = 33
GOVDE_COCO = (5, 6, 11, 12)   # omuzlar + kalçalar (COCO indeksleri)

TESPIT_IZGARA = (3, 2)       # parça sayısı (yatay, dikey)
TESPIT_ORTUSME = 0.25        # komşu parçalar bu oranda örtüşür (sınırdaki oyuncu bir parçada tam kalsın)
TESPIT_BOYUT = 1280          # px; her parça bu boyuta büyütülür (29 Kas: 960 → 1280, faul oyuncusu kutuda
                             # 74/92 → 84/92; kare başına ~13 → ~17 sn)
TESPIT_GUVEN = 0.05          # 30 Kas: 0.15 → 0.05; yolo_ilk5_tek ikisi birden 23 → 26/46, poz isabeti 0,84 → 0,79,
                             # süre +%3 (46 geliştirme karesinde seçildi)
BOY_UST_KAT = 2.0            # karedeki ortanca kişi boyunun 2 katından uzun kutu kişi değildir
AYNI_KUTU_ORANI = 0.5       # kesişim / küçük kutu alanı bundan büyükse iki kutu aynı kişi
POZ_BOYUT = 480              # px; nokta penceresi bu boyuta büyütülür (160 px pencere → ×3)
POZ_GUVEN = 0.1              # kehanet testindeki ayar (m: 23/46)
POZ_NMS_IOU = 0.7            # poz modelinin NMS eşiği (ultralytics varsayılanı); iç içe ikilide ikinci kişi
                             # bu eşiği aşıp silinebilir (1 Ara denemesi: --poz-iou)
# Çoklu bakış (1 Ara, ana akışa alındı): pencere 480 + 384 + 640 px'te ve yatay çevrilmiş haliyle de modele
# verilir, pozlar birleştirilir (tekrarlar penceredeki_pozlar → tekrarlari_ayikla ile atılır). Model iç içe
# ikilide bir bakışta ikinci kişiyi kaçırıyor, başka bakışta buluyor. yolo_ilk5_tek ikisi birden:
# geliştirme 26 → 30/46 (+4 / −0), ayrık 31 → 41/58 (%53 → %71; +11 / −1, McNemar p = 0,006).
# Bedel: kare başına ~1,0 → ~2,4 sn; pencere başına daha çok yanlış iskelet (poz isabeti 0,79 → 0,64).
# Denenip yararsız bulunanlar: L/X poz modeli, tek başına 640/800 px, NMS IoU 0,85/0,95.
POZ_AYNA = True              # pencere yatay çevrilip bir kez daha verilir (--poz-ayna-yok ile kapatılır)
POZ_EK_BOYUTLAR: tuple[int, ...] = (384, 640)   # ek boyutlar (--poz-ek-boyut ile değiştirilir, 0 = yok)
COCO_AYNA = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15)   # çevrilince sol ↔ sağ
MERKEZ_AGIRLIGI = 0.5
MERKEZ_OLCEGI = 250.0        # px; faullerin ~%80'i kare merkezine 250 px'ten yakın
GENISLIK_AGIRLIGI = 1.0      # tek kutu adayı: karedeki ortanca en/boy oranından geniş kutu (birleşik ikili) öne


@dataclass(frozen=True)
class KisiKutusu:
    x: int
    y: int
    w: int
    h: int
    guven: float


def model_yukle(ad: str = VARSAYILAN_MODEL) -> YOLO:
    yol = MODEL_KLASORU / ad
    if not yol.exists():
        raise FileNotFoundError(f"YOLO modeli yok: {yol}")
    model = YOLO(str(yol))
    model.predict(np.zeros((POZ_BOYUT, POZ_BOYUT, 3), dtype=np.uint8), imgsz=POZ_BOYUT, verbose=False)  # ısınma:
    return model                                                # ilk çağrının yavaşlığı süre ölçümüne girmesin


# --- Kişi tespiti ----------------------------------------------------------------
def _parcalar(kare_w: int, kare_h: int):
    nx, ny = TESPIT_IZGARA
    pw = int(kare_w / (nx - (nx - 1) * TESPIT_ORTUSME))
    ph = int(kare_h / (ny - (ny - 1) * TESPIT_ORTUSME))
    for iy in range(ny):
        for ix in range(nx):
            yield (min(int(ix * pw * (1 - TESPIT_ORTUSME)), kare_w - pw),
                   min(int(iy * ph * (1 - TESPIT_ORTUSME)), kare_h - ph), pw, ph)


def _ayni_kisi(a: np.ndarray, b: np.ndarray) -> bool:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return False
    kucuk = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return iw * ih / max(kucuk, 1.0) > AYNI_KUTU_ORANI


def kisileri_bul(model: YOLO, kare: np.ndarray) -> list[KisiKutusu]:
    """Parçalı tespit; güveni yüksek kutu önce tutulur, BAŞKA parçadan gelen ve onunla aynı kişi olanlar
    atılır. Aynı parçanın kutuları YOLO'nun kendi ayıklamasından geçtiği için birbirine dokunulmaz: üst
    üste binen faul ikilisi (biri ötekinin arkasında) tam da bu durumdur ve silinmemelidir."""
    kh, kw = kare.shape[:2]
    adaylar = []
    for parca_no, (x0, y0, pw, ph) in enumerate(_parcalar(kw, kh)):
        r = model.predict(kare[y0:y0 + ph, x0:x0 + pw], imgsz=TESPIT_BOYUT, conf=TESPIT_GUVEN, verbose=False)[0]
        for (a, b, c, d), g in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            adaylar.append((parca_no, np.array([a + x0, b + y0, c + x0, d + y0, g], dtype=np.float32)))
    tutulan: list[tuple[int, np.ndarray]] = []
    for parca_no, k in sorted(adaylar, key=lambda pk: -pk[1][4]):
        if not any(pn != parca_no and _ayni_kisi(k, t) for pn, t in tutulan):
            tutulan.append((parca_no, k))
    tutulan = [k for _, k in tutulan]
    if len(tutulan) >= 3:   # parçalı tespitin uydurduğu dev kutular (çim/çizgi üstünde 200+ px "kişi") atılır
        boy_sinir = BOY_UST_KAT * float(np.median([k[3] - k[1] for k in tutulan]))
        tutulan = [k for k in tutulan if k[3] - k[1] <= boy_sinir]
    return [KisiKutusu(int(a), int(b), int(c - a), int(d - b), float(g)) for a, b, c, d, g in tutulan]


# --- Faul ikilisi seçimi ---------------------------------------------------------
def _merkez(k: KisiKutusu) -> np.ndarray:
    return np.array([k.x + k.w / 2, k.y + k.h / 2])


def ikili_puani(a: KisiKutusu, b: KisiKutusu, kare_w: int, kare_h: int) -> float:
    yakinlik = float(np.linalg.norm(_merkez(a) - _merkez(b))) / max(1.0, (a.h + b.h) / 2)
    orta = (_merkez(a) + _merkez(b)) / 2
    merkez = float(np.hypot(orta[0] - kare_w / 2, orta[1] - kare_h / 2)) / MERKEZ_OLCEGI
    return yakinlik + MERKEZ_AGIRLIGI * merkez ** 2


def ikili_kutusu(a: KisiKutusu, b: KisiKutusu) -> KisiKutusu:
    x0, y0 = min(a.x, b.x), min(a.y, b.y)
    x1, y1 = max(a.x + a.w, b.x + b.w), max(a.y + a.h, b.y + b.h)
    return KisiKutusu(x0, y0, x1 - x0, y1 - y0, min(a.guven, b.guven))


def en_iyi_ikililer(kisiler: list[KisiKutusu], kare_w: int, kare_h: int, adet: int) -> list[KisiKutusu]:
    """Puanı en düşük `adet` ikilinin birleşik kutuları. Tek kişi bulunduysa onun kutusu."""
    if len(kisiler) < 2:
        return list(kisiler[:1])
    sirali = sorted(itertools.combinations(kisiler, 2), key=lambda ab: ikili_puani(*ab, kare_w, kare_h))
    return [ikili_kutusu(a, b) for a, b in sirali[:adet]]


def birlesik_aday(kisiler: list[KisiKutusu], kare_w: int, kare_h: int) -> list[KisiKutusu]:
    """Tek kutu adayı: YOLO iç içe geçmiş faul ikilisini çoğu zaman TEK kutu olarak verir (46 karenin 12'si);
    böyle bir kutu ikili puanına hiç girmez. Bu kutular sıradan bir oyuncudan geniştir. Puan: merkeze yakınlık
    − GENISLIK_AGIRLIGI × (en/boy ÷ karedeki ortanca en/boy − 1); en düşük puanlı kutu döner."""
    if not kisiler:
        return []
    ortanca_oran = max(float(np.median([k.w / max(k.h, 1) for k in kisiler])), 1e-6)

    def puan(k: KisiKutusu) -> float:
        merkez = float(np.hypot(k.x + k.w / 2 - kare_w / 2, k.y + k.h / 2 - kare_h / 2)) / MERKEZ_OLCEGI
        return MERKEZ_AGIRLIGI * merkez ** 2 - GENISLIK_AGIRLIGI * (k.w / max(k.h, 1) / ortanca_oran - 1)

    return [min(kisiler, key=puan)]


# --- Vücut noktaları -------------------------------------------------------------
def _coco_noktalari(model: YOLO, goruntu_bgr: np.ndarray,
                    boyut: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(kişi, 17, 2) normalize xy ve (kişi, 17) güven; kimse yoksa boş diziler."""
    r = model.predict(goruntu_bgr, imgsz=boyut or POZ_BOYUT, conf=POZ_GUVEN, iou=POZ_NMS_IOU, verbose=False)[0]
    if r.keypoints is None or r.keypoints.conf is None:
        return np.zeros((0, 17, 2), np.float32), np.zeros((0, 17), np.float32)
    return r.keypoints.xyn.cpu().numpy(), r.keypoints.conf.cpu().numpy()


def pozlari_bul(model: YOLO, goruntu_bgr: np.ndarray) -> list[np.ndarray]:
    """Görüntüdeki pozlar; MediaPipe dizilimli, 0–1 normalize (33, 3): x, y, güven.
    POZ_AYNA açıksa çevrilmiş görüntünün pozları da eklenir (tekrarlar çağıran tarafta ayıklanır)."""
    xyn, guven = _coco_noktalari(model, goruntu_bgr)
    for boyut in POZ_EK_BOYUTLAR:
        ek_xy, ek_g = _coco_noktalari(model, goruntu_bgr, boyut)
        xyn, guven = np.concatenate([xyn, ek_xy]), np.concatenate([guven, ek_g])
    if POZ_AYNA:
        for boyut in (POZ_BOYUT, *POZ_EK_BOYUTLAR):
            ayna_xy, ayna_g = _coco_noktalari(model, goruntu_bgr[:, ::-1].copy(), boyut)
            ayna_xy = ayna_xy[:, list(COCO_AYNA)]
            ayna_xy[..., 0] = 1.0 - ayna_xy[..., 0]
            xyn = np.concatenate([xyn, ayna_xy])
            guven = np.concatenate([guven, ayna_g[:, list(COCO_AYNA)]])
    pozlar = []
    for kisi_xy, kisi_g in zip(xyn, guven):
        p = np.zeros((MP_NOKTA, 3), dtype=np.float32)
        p[:, :2] = kisi_xy[list(GOVDE_COCO)].mean(axis=0)   # YOLO'da olmayan noktalar gövde ortasında, görünürlük 0
        p[list(COCO_MP), :2] = kisi_xy
        p[list(COCO_MP), 2] = kisi_g
        pozlar.append(p)
    return pozlar
