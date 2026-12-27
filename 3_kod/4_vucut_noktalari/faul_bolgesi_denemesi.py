"""Faul bölgesi denemesi: faul ikilisinin çevresini kırpıp vücut noktası modeline vermek (3. hafta).

Ana model (28 Kasım kararı): YOLO11m-pose. MediaPipe (full / heavy) karşılaştırma için duruyor:
kehanet pencerelerinde bile iç içe iki oyuncunun ikisini birden 46 karenin ancak 5'inde buldu.

Ne yapar (elle işaretlenen geliştirme karelerinde, kare_075):
  1. Pencere seçimi (yöntemler):
       kehanet_<kenar> : pencere, elle tıklanan iki faul noktasının ortasında, kenar 128/160/192/256 px.
                         ÜST SINIR: faul yerini kusursuz bilseydik model ne yapardı? Son akışta kullanılamaz.
       enbuyuk_kutu, merkeze_yakin, puanli, puanli_ilk3 : Otsu kutularından seçim (2. hafta yöntemi)
       yolo_ikili      : YOLO kişi kutularında (kare 3x2 parçalı) puanı en iyi ikili: birbirine en yakın
                         ve kare merkezine yakın iki oyuncu (puan: yolo_poz.ikili_puani). ETİKET KULLANMAZ.
       yolo_ikili_ilk3 : en iyi 3 ikilinin pencereleri birlikte
       yolo_ilk3_tek   : en iyi 3 ikili + 1 tek kutu adayı (yolo_poz.birlesik_aday: merkeze yakın ve geniş
                         kutu; YOLO'nun iç içe ikiliyi tek kutuda birleştirdiği kareler için). 29 Kas eklendi.
       yolo_ilk5_tek   : en iyi 5 ikili + 1 tek kutu adayı (30 Kas denemesi: önbellekte bölge 40/46)
       yolo_ilk3_tek_dis : yolo_ilk3_tek, ama tek kutu adayının merkezi seçilmiş bir ikili penceresinin
                         içindeyse aday eklenmez (kod incelemesi önerisi: gereksiz pencere = yavaşlık)
     Pencere: kutu merkezinde, kenar = max(uzun kenar × KIRPMA_KAT, MIN_PENCERE).
  2. Pencere büyütülüp modele verilir (MediaPipe 256 px / num_poses 2, YOLO 480 px), noktalar tüm kareye
     taşınır. YOLO'nun 17 noktası MediaPipe'ın 33'lük dizilimine yerleşir (yolo_poz.py).
  3. Komşu kare desteği (13 kareyi kullanma, Sal 1 işi): bir pencerede kare_075'te 2'den az kişi bulunduysa
     aynı pencere komşu karelerde (073, 077, 071, 079 = temas anından ±0,08 / ±0,16 sn) denenir ve o pencere
     için 2 kişinin bulunduğu TEK kare kullanılır (kareler karıştırılmaz: aynı oyuncunun iki kareden iki hali
     iki kişi sayılmasın). Pencereler birleştirilirken farklı karelerden gelen pozlarda "aynı kişi" eşiği
     ~1 vücut boyudur. Kural etiket kullanmaz. Komşular ±4 kareyle sınırlı, çünkü etiket yalnızca
     kare_075'te var; daha uzak karelerde oyuncular yer değiştirir ve 075 tıklamasıyla ölçmek dürüst olmaz.
  4. Ölçütler: bolge_dogru = iki faul tıklaması da pencerelerden birinin içinde mi;
     faul_ikisi_075 = yalnız kare_075 ile faul ikilisinin ikisinin de noktaları bulundu mu;
     faul_ikisi = komşu kare desteğiyle (asıl ölçüt, hedef %70; Sal 1 karar eşiği %50); en_az_biri.

Ayrık ölçüm kümesi (58 kare): YÖNTEM AYARLANMAZ. İki kez ölçüldü (30 Kas, 1 Ara):
  python 3_kod/4_vucut_noktalari/faul_bolgesi_denemesi.py --kume ayrik --son-olcum

Çıktılar: 5_sonuclar/tablolar/faul_bolgesi_ozet_<model>[_ayrik].csv, faul_bolgesi_kare_bazinda_<...>.csv
          görseller (NDA, OneDrive dışı): futbol_veri/faul_bolgesi_ornekleri/<ek>/ (her ayar ayrı klasör)

Çalıştırma (PowerShell, proje klasöründe). GPU (30 Kas): YOLO'lu çalıştırmalarda python yerine %USERPROFILE%/futbol_veri/gpu_env/Scripts/python.exe
(CUDA torch; sonuçlar CPU ile kare kare aynı, ~11 kat hızlı: yolo_ilk5_tek 1,0 sn/kare). CPU'da tüm yöntemler
YOLO ~40–45 dk, yalnız --yontem yolo_ilk5_tek ~12 dk, MediaPipe ~8 dk.
Ana yöntem (30 Kas): yolo_ilk5_tek, kişi tespiti güveni 0,05 → 26/46 (geliştirme kümesi):
  python 3_kod/4_vucut_noktalari/faul_bolgesi_denemesi.py
  python 3_kod/4_vucut_noktalari/faul_bolgesi_denemesi.py --model full --gorsel 10
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

KOD_KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOD_KOK / "2_on_isleme"))
sys.path.insert(0, str(KOD_KOK / "3_oyuncu_tespiti"))
sys.path.insert(0, str(KOD_KOK / "4_vucut_noktalari"))
from on_isleme import saha_maskesi  # noqa: E402
from on_isleme_karsilastirma import ON_ISLEMELER  # noqa: E402
from oyuncu_bolgeleri import oyuncu_bolgeleri  # noqa: E402
from dogruluk_olc import (ETIKET_CSV, KARE_KOK, KARE_LISTESI_CSV, Nokta, csv_yaz,  # noqa: E402
                          etiketleri_oku, jpeg_yaz, kartlari_oku, zaman_degisimi_oku)
from nokta_denemesi import (AYNI_KISI_PX, GORUNURLUK_ESIGI, Poz, _pozlari_bul,  # noqa: E402
                            eslestir, govde_boyu, govde_merkezi, gorsel_ciz, landmarker_olustur,
                            tekrarlari_ayikla)
import yolo_poz  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ortak"))
from yollar import VERI_KOK  # noqa: E402  (veri klasörü tek yerde: 3_kod/ortak/yollar.py)
GORSEL_KOK = VERI_KOK / "faul_bolgesi_ornekleri"     # NDA: OneDrive dışı
TABLO_KOK = Path(__file__).resolve().parents[2] / "5_sonuclar" / "tablolar"
KARE_CSV = TABLO_KOK / "faul_bolgesi_kare_bazinda.csv"
OZET_CSV = TABLO_KOK / "faul_bolgesi_ozet.csv"
AYRIK_ETIKET_CSV = TABLO_KOK / "faul_ikilisi_etiketleri_ayrik.csv"
AYRIK_KARE_LISTESI_CSV = TABLO_KOK / "etiket_kareleri_ayrik.csv"

KEHANET_KENARLARI = (128, 160, 192, 256)
OTSU_YONTEMLERI = ("enbuyuk_kutu", "merkeze_yakin", "puanli", "puanli_ilk3")
YOLO_YONTEMLERI = ("yolo_ikili", "yolo_ikili_ilk3", "yolo_ilk3_tek", "yolo_ilk5_tek", "yolo_ilk3_tek_dis")
YOLO_IKILI_ADEDI = {"yolo_ikili": 1, "yolo_ikili_ilk3": 3, "yolo_ilk3_tek": 3, "yolo_ilk5_tek": 5,
                    "yolo_ilk3_tek_dis": 3}
YOLO_TEK_ADAYLI = ("yolo_ilk3_tek", "yolo_ilk5_tek", "yolo_ilk3_tek_dis")
YONTEMLER = tuple(f"kehanet_{k}" for k in KEHANET_KENARLARI) + OTSU_YONTEMLERI + YOLO_YONTEMLERI
KIRPMA_KAT = 1.6          # pencere: kutunun uzun kenarı × 1.6 (kol-bacak taşsa da kalsın)
MIN_PENCERE = 160         # px; faul ikilisi (~58 px boy, ~35 px ara) ve biraz bağlam sığsın
IKILI_MAX_PENCERE = 192   # px; YOLO ikili penceresinin üst sınırı (bkz. ikili_penceresi)
MP_KIRPMA_BOYUT = 256    # px; MediaPipe penceresi bu boyuta büyütülür (YOLO: yolo_poz.POZ_BOYUT)
KISI_SAYISI = 2           # MediaPipe num_poses: faul ikilisi
MERKEZ_OLCEGI = 250.0     # px; puanlı Otsu seçiminde merkeze uzaklığın ölçeği
ILK_K = 3
TEMAS_KARESI = 75
KOMSU_KARELER = (73, 77, 71, 79)   # yakından uzağa; ±4 kare = ±0,16 sn (25 fps)
PENCEREDE_ISTENEN = 2              # pencerede bundan az kişi varsa komşu karelere bakılır
KOMSU_AYNI_KAT = 2.5               # farklı karelerden iki poz, gövde boyunun bu katı içindeyse aynı kişi
                                   # (gövde ≈ boyun 1/3'ü → ~1 vücut boyu; 4 karede oyuncu 20–40 px kayar)
VARSAYILAN_GORSEL = 8
GORSEL_YONTEMI = "yolo_ikili"  # görsel için en basit yöntem; ana yöntem yolo_ilk5_tek

Pencere = tuple[int, int, int]   # x0, y0, kenar
PozBulucu = Callable[[np.ndarray], list[np.ndarray]]   # kırpılmış görüntü → 0–1 normalize pozlar


@dataclass(frozen=True)
class KareSonucu:
    aksiyon_id: str
    kart: str
    yontem: str
    pencere: int
    poz: int
    eslesen_poz: int          # bir tıklamayla eşleşen poz (geliştirme kümesinde tüm oyuncular işaretli)
    komsu_poz: int            # komşu kareden gelen poz sayısı
    komsu_faul: int           # faul oyuncularından kaçı komşu kare pozuyla bulundu
    bolge_dogru: bool
    faul_ikisi_075: bool
    faul_ikisi: bool
    en_az_biri: bool
    faul_gorunur_oran: float
    sure_sn: float


@dataclass(frozen=True)
class Model:
    ad: str
    kirpma_boyut: int
    bul: PozBulucu
    nokta_indeksleri: tuple[int, ...]   # modelin gerçekten verdiği noktalar (görünür oran için)


# --- Pencere seçimi ------------------------------------------------------------
def pencere_olustur(cx: float, cy: float, kenar: int, kare_w: int, kare_h: int) -> Pencere:
    """(cx, cy) merkezli kare pencere; kare dışına taşarsa içeri kaydırılır."""
    kenar = int(min(kenar, kare_w, kare_h))
    x0 = int(np.clip(cx - kenar / 2, 0, kare_w - kenar))
    y0 = int(np.clip(cy - kenar / 2, 0, kare_h - kenar))
    return x0, y0, kenar


def kutu_penceresi(k, kare_w: int, kare_h: int) -> Pencere:
    kenar = max(int(max(k.w, k.h) * KIRPMA_KAT), MIN_PENCERE)
    return pencere_olustur(k.x + k.w / 2, k.y + k.h / 2, kenar, kare_w, kare_h)


def _merkeze_uzaklik(k, kare_w: int, kare_h: int) -> float:
    return float(np.hypot(k.x + k.w / 2 - kare_w / 2, k.y + k.h / 2 - kare_h / 2))


def _puan(k, kare_w: int, kare_h: int) -> float:
    return k.w * k.h / (1.0 + (_merkeze_uzaklik(k, kare_w, kare_h) / MERKEZ_OLCEGI) ** 2)


def otsu_secimi(yontem: str, kutular, kare_w: int, kare_h: int) -> list:
    if not kutular:
        return []
    if yontem == "enbuyuk_kutu":
        return [max(kutular, key=lambda k: k.w * k.h)]
    if yontem == "merkeze_yakin":
        return [min(kutular, key=lambda k: _merkeze_uzaklik(k, kare_w, kare_h))]
    sirali = sorted(kutular, key=lambda k: _puan(k, kare_w, kare_h), reverse=True)
    if yontem == "puanli":
        return sirali[:1]
    if yontem == "puanli_ilk3":
        return sirali[:ILK_K]
    raise ValueError(f"Bilinmeyen yöntem: {yontem}")


def pencereleri_sec(yontem: str, faul: list[Nokta], otsu_kutular, yolo_kisiler,
                    kare_w: int, kare_h: int) -> list[Pencere]:
    if yontem.startswith("kehanet_"):
        cx = (faul[0].x + faul[1].x) / 2
        cy = (faul[0].y + faul[1].y) / 2
        return [pencere_olustur(cx, cy, int(yontem.split("_")[1]), kare_w, kare_h)]
    if yontem in YOLO_YONTEMLERI:
        ikililer = yolo_poz.en_iyi_ikililer(yolo_kisiler, kare_w, kare_h, YOLO_IKILI_ADEDI[yontem])
        pencereler = [ikili_penceresi(k, kare_w, kare_h) for k in ikililer]
        if yontem in YOLO_TEK_ADAYLI:
            for k in yolo_poz.birlesik_aday(yolo_kisiler, kare_w, kare_h):
                merkez = Nokta(k.x + k.w / 2, k.y + k.h / 2, False)
                if yontem == "yolo_ilk3_tek_dis" and any(pencere_icinde(merkez, p) for p in pencereler):
                    continue
                pencereler.append(ikili_penceresi(k, kare_w, kare_h))
        # aynı pencere iki kez gelebilir (tek kişi bulunduysa ya da birleşik kutu bir ikilinin kutusuyla aynıysa)
        return list(dict.fromkeys(pencereler))
    return [kutu_penceresi(k, kare_w, kare_h) for k in otsu_secimi(yontem, otsu_kutular, kare_w, kare_h)]


def ikili_penceresi(k, kare_w: int, kare_h: int) -> Pencere:
    """YOLO ikilisinin penceresi küçük tutulur: kehanet testinde YOLO-pose 160 px pencerede 23/46,
    256 px'te 15/46, 320 px'te 8/46 buldu (pencere büyüdükçe oyuncular büyütmede küçük kalıyor)."""
    kenar = int(np.clip(max(k.w, k.h) * KIRPMA_KAT, MIN_PENCERE, IKILI_MAX_PENCERE))
    return pencere_olustur(k.x + k.w / 2, k.y + k.h / 2, kenar, kare_w, kare_h)


def pencere_icinde(n: Nokta, p: Pencere) -> bool:
    x0, y0, kenar = p
    return x0 <= n.x < x0 + kenar and y0 <= n.y < y0 + kenar


# --- Vücut noktaları -------------------------------------------------------------
def penceredeki_pozlar(model: Model, kare: np.ndarray, pencere: Pencere) -> list[Poz]:
    x0, y0, kenar = pencere
    parca = cv2.resize(kare[y0:y0 + kenar, x0:x0 + kenar], (model.kirpma_boyut, model.kirpma_boyut),
                       interpolation=cv2.INTER_CUBIC)
    pozlar = []
    for p in model.bul(parca):
        tam = p.copy()
        tam[:, 0] = x0 + p[:, 0] * kenar
        tam[:, 1] = y0 + p[:, 1] * kenar
        pozlar.append(tam)
    return tekrarlari_ayikla(pozlar)


KarePozu = tuple[int, Poz]   # (kare numarası, poz)


def pencere_karesi_sec(model: Model, kareler: dict[int, np.ndarray], pencere: Pencere,
                       temas_pozlari: list[Poz]) -> tuple[int, list[Poz]]:
    """Pencere için TEK bir kare seçer, kareler karıştırılmaz. Temas karesinde 2 kişi varsa o kare kalır;
    yoksa komşulardan (yakından uzağa) 2 kişinin bulunduğu ilk kare alınır, o da yoksa en çok kişili kare.
    Aynı oyuncunun 075 ve 079'daki iki hali böylece "iki ayrı kişi" sayılamaz."""
    en_iyi = (TEMAS_KARESI, temas_pozlari)
    for n in KOMSU_KARELER:
        if len(en_iyi[1]) >= PENCEREDE_ISTENEN:
            break
        if n in kareler:
            pozlar = penceredeki_pozlar(model, kareler[n], pencere)
            if len(pozlar) > len(en_iyi[1]):
                en_iyi = (n, pozlar)
    return en_iyi


def _ayni_kisi_mi(a: KarePozu, b: KarePozu) -> bool:
    """Aynı karede 12 px kuralı; farklı karelerde oyuncu yer değiştirdiği için gövde boyunun
    KOMSU_AYNI_KAT katı (~1 vücut boyu) içindeki iki poz aynı kişi sayılır (temkinli: azımsatır)."""
    esik = AYNI_KISI_PX if a[0] == b[0] else max(AYNI_KISI_PX, KOMSU_AYNI_KAT * govde_boyu(b[1]))
    return float(np.linalg.norm(govde_merkezi(a[1]) - govde_merkezi(b[1]))) < esik


def pencereleri_birlestir(secimler: list[tuple[int, list[Poz]]]) -> list[KarePozu]:
    """Pencerelerin pozlarını birleştirir; temas karesi pozları önce, sonra görünürlüğe göre."""
    adaylar = [(n, p) for n, pozlar in secimler for p in pozlar]
    adaylar.sort(key=lambda np_: (np_[0] != TEMAS_KARESI, -float(np.mean(np_[1][:, 2]))))
    tutulan: list[KarePozu] = []
    for a in adaylar:
        if not any(_ayni_kisi_mi(a, t) for t in tutulan):
            tutulan.append(a)
    return tutulan


def gorunur_oran(model: Model, p: Poz) -> float:
    return float(np.mean(p[list(model.nokta_indeksleri), 2] >= GORUNURLUK_ESIGI))


def kare_sonucu(model: Model, aksiyon_id: str, kart: str, yontem: str, noktalar: list[Nokta],
                faul_idx: list[int], pencereler: list[Pencere], temas: list[Poz], tum: list[KarePozu],
                sure: float) -> KareSonucu:
    eslesme_075 = eslestir(noktalar, temas)
    pozlar = [p for _, p in tum]
    eslesme = eslestir(noktalar, pozlar)
    bolge = all(any(pencere_icinde(noktalar[i], p) for p in pencereler) for i in faul_idx)
    oranlar = [gorunur_oran(model, pozlar[eslesme[i]]) for i in faul_idx if i in eslesme]
    return KareSonucu(aksiyon_id, kart, yontem, len(pencereler), len(tum), len(eslesme),
                      sum(n != TEMAS_KARESI for n, _ in tum),
                      sum(i in eslesme and tum[eslesme[i]][0] != TEMAS_KARESI for i in faul_idx), bolge,
                      all(i in eslesme_075 for i in faul_idx), all(i in eslesme for i in faul_idx),
                      any(i in eslesme for i in faul_idx),
                      round(float(np.mean(oranlar)), 3) if oranlar else float("nan"), round(sure, 3))


# --- Özet ----------------------------------------------------------------------
def _oran(pay: int, payda: int) -> float:
    return round(pay / payda, 3) if payda else float("nan")


def ozetle(sonuclar: list[KareSonucu], model: str) -> list[dict]:
    satirlar = []
    for y in YONTEMLER:
        g = [s for s in sonuclar if s.yontem == y]
        if not g:
            continue
        bolge = sum(s.bolge_dogru for s in g)
        ikisi = sum(s.faul_ikisi for s in g)
        gor = [s.faul_gorunur_oran for s in g if not np.isnan(s.faul_gorunur_oran)]
        satirlar.append({
            "model": model, "yontem": y, "kare": len(g),
            "bolge_dogru": bolge, "bolge_orani": _oran(bolge, len(g)),
            "faul_ikisi_075": sum(s.faul_ikisi_075 for s in g),
            "faul_ikisi_075_orani": _oran(sum(s.faul_ikisi_075 for s in g), len(g)),
            "faul_ikisi": ikisi, "faul_ikisi_orani": _oran(ikisi, len(g)),
            "en_az_biri": sum(s.en_az_biri for s in g),
            "en_az_biri_orani": _oran(sum(s.en_az_biri for s in g), len(g)),
            "bolge_dogruyken_ikisi_orani": _oran(sum(s.faul_ikisi for s in g if s.bolge_dogru), bolge),
            "komsu_kare_kullanan": sum(s.komsu_poz > 0 for s in g),
            "komsudan_bulunan_faul": sum(s.komsu_faul for s in g),
            "ort_poz": round(float(np.mean([s.poz for s in g])), 2),
            "poz_isabet_orani": _oran(sum(s.eslesen_poz for s in g), sum(s.poz for s in g)),
            "faul_gorunur_oran": round(float(np.mean(gor)), 3) if gor else float("nan"),
            "kare_basina_sn": round(float(np.mean([s.sure_sn for s in g])), 2),
        })
    return satirlar


def ozeti_yazdir(ozet: list[dict]) -> None:
    print(f"\n{'yöntem':<17}{'bölge':>8}{'2/2 075':>9}{'2/2 komşu':>11}{'oran':>7}{'≥1':>6}"
          f"{'bölgedeyken':>13}{'komşu':>7}{'poz':>6}{'isabet':>8}{'sn/kare':>9}")
    for s in ozet:
        print(f"{s['yontem']:<17}{s['bolge_dogru']:>8}{s['faul_ikisi_075']:>9}{s['faul_ikisi']:>11}"
              f"{s['faul_ikisi_orani']:>7.2f}{s['en_az_biri']:>6}{s['bolge_dogruyken_ikisi_orani']:>13.2f}"
              f"{s['komsudan_bulunan_faul']:>7}{s['ort_poz']:>6.1f}{s['poz_isabet_orani']:>8.2f}"
              f"{s['kare_basina_sn']:>9.2f}   (/{s['kare']})")


# --- Ana akış ------------------------------------------------------------------
def gorsel_kaydet(kare: np.ndarray, noktalar: list[Nokta], pozlar: list[Poz], pencereler: list[Pencere],
                  s: KareSonucu, klasor: Path) -> None:
    cizim = gorsel_ciz(kare, noktalar, pozlar, [], f"{s.yontem}: bolge {s.bolge_dogru}, faul 2/2 {s.faul_ikisi}")
    for x0, y0, kenar in pencereler:
        cv2.rectangle(cizim, (x0, y0), (x0 + kenar, y0 + kenar), (255, 128, 0), 2)
    klasor.mkdir(parents=True, exist_ok=True)
    jpeg_yaz(klasor / f"{s.aksiyon_id.replace('/', '_')}_{s.yontem}.jpg", cizim)


def model_hazirla(ad: str, yolo) -> tuple[Model, Callable[[], None]]:
    """(model, kapatma işlevi). YOLO hem kişi tespiti hem ana nokta modeli olarak tek kez yüklenir."""
    if ad == "yolo":
        return (Model("yolo", yolo_poz.POZ_BOYUT, lambda g: yolo_poz.pozlari_bul(yolo, g), yolo_poz.COCO_MP),
                lambda: None)
    landmarker = landmarker_olustur(ad, KISI_SAYISI)
    return (Model(ad, MP_KIRPMA_BOYUT, lambda g: _pozlari_bul(landmarker, g), tuple(range(33))),
            landmarker.close)


def temas_kareleri(aksiyon_id: str, on_isleme: str = "ham") -> dict[int, np.ndarray]:
    """Temas karesi ve komşuları; ön işleme (ders 5–9) TÜM kareye, tespitten ve pozdan önce uygulanır."""
    islem = ON_ISLEMELER[on_isleme]
    kareler = {}
    for n in (TEMAS_KARESI, *KOMSU_KARELER):
        k = cv2.imread(str(KARE_KOK / aksiyon_id / f"kare_{n:03d}.jpg"))
        if k is not None:
            kareler[n] = islem(k)
    return kareler


def pozisyonu_isle(model: Model, yolo, aksiyon_id: str, kart: str, noktalar: list[Nokta],
                   kareler: dict[int, np.ndarray], gorsel_klasoru: Path | None,
                   yontemler: tuple[str, ...] = YONTEMLER) -> list[KareSonucu]:
    """gorsel_klasoru None ise görsel kaydedilmez."""
    kare = kareler[TEMAS_KARESI]
    kh, kw = kare.shape[:2]
    faul_idx = [i for i, n in enumerate(noktalar) if n.faul]
    faul = [noktalar[i] for i in faul_idx]
    bas = time.perf_counter()
    otsu = oyuncu_bolgeleri(kare, saha_maskesi(kare), zaman_degisimi=zaman_degisimi_oku(aksiyon_id)).kutular
    otsu_sn = time.perf_counter() - bas
    bas = time.perf_counter()
    kisiler = yolo_poz.kisileri_bul(yolo, kare)
    yolo_sn = time.perf_counter() - bas
    sonuclar = []
    for yontem in yontemler:
        bas = time.perf_counter()
        pencereler = pencereleri_sec(yontem, faul, otsu, kisiler, kw, kh)
        temas_pozlari = [penceredeki_pozlar(model, kare, p) for p in pencereler]
        secimler = [pencere_karesi_sec(model, kareler, p, t) for p, t in zip(pencereler, temas_pozlari)]
        tum = pencereleri_birlestir(secimler)
        temas = [p for _, p in pencereleri_birlestir([(TEMAS_KARESI, t) for t in temas_pozlari])]
        on_sure = yolo_sn if yontem in YOLO_YONTEMLERI else otsu_sn if yontem in OTSU_YONTEMLERI else 0.0
        s = kare_sonucu(model, aksiyon_id, kart, yontem, noktalar, faul_idx, pencereler, temas, tum,
                        time.perf_counter() - bas + on_sure)
        sonuclar.append(s)
        if gorsel_klasoru is not None and yontem == GORSEL_YONTEMI:
            gorsel_kaydet(kare, noktalar, [q for _, q in tum], pencereler, s, gorsel_klasoru)
    return sonuclar


def cikti_eki(args) -> str:
    """Tablo / görsel adlarının eki: hangi ayarla üretildiği dosya adından okunur."""
    parcalar = [f"_{args.model}"]
    if args.kume == "ayrik":
        parcalar.append("_ayrik")
    if args.yontem:
        parcalar.append("_secim")
    if args.tespit_guven is not None:
        parcalar.append(f"_g{args.tespit_guven:g}")
    if args.on_isleme != "ham":
        parcalar.append(f"_oi{args.on_isleme}")
    if args.poz_model:
        parcalar.append(f"_pm{args.poz_model.replace('yolo11', '').replace('-pose', '').replace('.pt', '')}")
    if args.poz_boyut:
        parcalar.append(f"_pb{args.poz_boyut}")
    if args.poz_iou is not None:
        parcalar.append(f"_iou{args.poz_iou:g}")
    if args.poz_ayna_yok:
        parcalar.append("_aynayok")
    if args.poz_ek_boyut is not None:
        parcalar.append("_eb" + "-".join(str(b) for b in args.poz_ek_boyut))
    return "".join(parcalar)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=("yolo", "full", "heavy"), default="yolo")
    ap.add_argument("--kume", choices=("gelistirme", "ayrik"), default="gelistirme")
    ap.add_argument("--son-olcum", action="store_true", help="ayrık kümeyi açmak için zorunlu onay")
    ap.add_argument("--gorsel", type=int, default=VARSAYILAN_GORSEL, help="kaç kare için görsel (0 = hiç)")
    ap.add_argument("--yontem", nargs="+", choices=YONTEMLER, metavar="YONTEM",
                    help="yalnız bu yöntemler (tablolar _secim ekiyle yazılır, tam tablolar ezilmez)")
    ap.add_argument("--on-isleme", choices=tuple(ON_ISLEMELER), default="ham",
                    help="kareye tespitten önce uygulanan ön işleme (ders 6: CLAHE / eşitleme; tablolara _oi<ad> eki)")
    ap.add_argument("--tespit-guven", type=float, default=None,
                    help=f"YOLO kişi tespiti güven eşiği (varsayılan {yolo_poz.TESPIT_GUVEN}; tablolara _g<eşik> eki)")
    ap.add_argument("--poz-model", default=None,
                    help="vücut noktası için ayrı YOLO-pose modeli, ör. yolo11x-pose.pt (kişi tespiti yine "
                         f"{yolo_poz.VARSAYILAN_MODEL}; tablolara _pm<boy> eki)")
    ap.add_argument("--poz-boyut", type=int, default=None,
                    help=f"poz penceresinin büyütüldüğü boyut (varsayılan {yolo_poz.POZ_BOYUT}; tablolara _pb<px> eki)")
    ap.add_argument("--poz-iou", type=float, default=None,
                    help=f"poz modelinin NMS IoU eşiği (varsayılan {yolo_poz.POZ_NMS_IOU}; büyütmek örtüşen "
                         "ikinci kişiyi tutar; tablolara _iou<eşik> eki)")
    ap.add_argument("--poz-ayna-yok", action="store_true",
                    help="çevrilmiş pencereyle ikinci bakışı kapat (1 Ara öncesi akış; tablolara _aynayok eki)")
    ap.add_argument("--poz-ek-boyut", type=int, nargs="+", default=None,
                    help=f"ek poz boyutları (varsayılan {' '.join(map(str, yolo_poz.POZ_EK_BOYUTLAR))}; "
                         "0 = ek boyut yok; tablolara _eb<px> eki)")
    args = ap.parse_args()
    if args.poz_ek_boyut is not None:
        ek = tuple(b for b in args.poz_ek_boyut if b)
        if any(not 160 <= b <= 1280 or b % 32 for b in ek):
            sys.exit("--poz-ek-boyut değerleri 160–1280 arasında ve 32'nin katı olmalı (ya da 0).")
        yolo_poz.POZ_EK_BOYUTLAR = ek
    if args.poz_ayna_yok:
        yolo_poz.POZ_AYNA = False
    if args.poz_iou is not None:
        if not 0.0 < args.poz_iou <= 1.0:
            sys.exit("--poz-iou 0 ile 1 arasında olmalı.")
        yolo_poz.POZ_NMS_IOU = args.poz_iou   # pozlari_bul bu modül değişkenini çalışırken okur
    if args.poz_boyut is not None:
        if not 160 <= args.poz_boyut <= 1280 or args.poz_boyut % 32:
            sys.exit("--poz-boyut 160–1280 arasında ve 32'nin katı olmalı.")
        yolo_poz.POZ_BOYUT = args.poz_boyut   # model_hazirla ve pozlari_bul bu modül değişkenini okur
    if args.kume == "ayrik" and not args.son_olcum:
        sys.exit("Ayrık küme ayar için kullanılmaz, yalnız son ölçüm içindir: --son-olcum ekleyin.")

    ayrik = args.kume == "ayrik"
    if args.tespit_guven is not None:
        if not 0.0 < args.tespit_guven < 1.0:
            sys.exit("--tespit-guven 0 ile 1 arasında olmalı.")
        yolo_poz.TESPIT_GUVEN = args.tespit_guven   # kisileri_bul bu modül değişkenini çalışırken okur
    yontemler = tuple(dict.fromkeys(args.yontem)) if args.yontem else YONTEMLER   # tekrar verilen yöntem iki kez sayılmasın
    ek = cikti_eki(args)
    gorsel_klasoru = GORSEL_KOK / ek.lstrip("_")   # her ayarın görselleri ayrı klasörde
    etiketler = etiketleri_oku(AYRIK_ETIKET_CSV if ayrik else ETIKET_CSV)
    kartlar = kartlari_oku(AYRIK_KARE_LISTESI_CSV if ayrik else KARE_LISTESI_CSV)
    yolo = yolo_poz.model_yukle()
    poz_yolo = yolo_poz.model_yukle(args.poz_model) if args.poz_model else yolo
    model, kapat = model_hazirla(args.model, poz_yolo)
    sonuclar: list[KareSonucu] = []
    eksik, faulsuz, komsusuz, islenen = [], 0, 0, 0
    try:
        for sira, (aksiyon_id, noktalar) in enumerate(etiketler.items(), start=1):
            if sum(n.faul for n in noktalar) != 2:
                faulsuz += 1
                continue
            kareler = temas_kareleri(aksiyon_id, args.on_isleme)
            if TEMAS_KARESI not in kareler:
                eksik.append(aksiyon_id)
                continue
            komsusuz += len(kareler) < 1 + len(KOMSU_KARELER)
            sonuclar += pozisyonu_isle(model, yolo, aksiyon_id, kartlar.get(aksiyon_id, "?"), noktalar,
                                       kareler, gorsel_klasoru if islenen < args.gorsel else None,
                                       yontemler)
            islenen += 1
            print(f"\r  {sira}/{len(etiketler)}", end="", flush=True)
    finally:
        kapat()

    print(f"\nModel: {args.model}, küme: {args.kume}, ön işleme: {args.on_isleme}. Faul ikilisi işaretli olmadığı için atlanan kare: {faulsuz}")
    if eksik:
        print(f"UYARI: {len(eksik)} temas karesi okunamadı: {', '.join(eksik)}")
    if komsusuz:
        print(f"UYARI: {komsusuz} pozisyonda komşu karelerden en az biri okunamadı (destek eksik kaldı)")
    if not sonuclar:
        sys.exit("Ölçülecek kare yok.")
    kare_csv = KARE_CSV.with_name(f"{KARE_CSV.stem}{ek}.csv")
    ozet_csv = OZET_CSV.with_name(f"{OZET_CSV.stem}{ek}.csv")
    csv_yaz(kare_csv, [vars(s) for s in sonuclar])
    ozet = ozetle(sonuclar, args.model)
    csv_yaz(ozet_csv, ozet)
    ozeti_yazdir(ozet)
    print(f"\nTablolar: {kare_csv.name}, {ozet_csv.name} (5_sonuclar/tablolar/)")
    if args.gorsel and GORSEL_YONTEMI in yontemler:
        print(f"Görseller ({GORSEL_YONTEMI}): {gorsel_klasoru}")


if __name__ == "__main__":
    main()
