"""Faul ikilisinin 13 karedeki vücut noktalarından karar özellikleri (3. hafta, Cum 4 işi).

Girdi: tum_pozisyonlar.py'nin kaydettiği iskeletler (futbol_veri/pozlar/<kume>/action_<id>.npz; ilk 3 aday ikili)
ve faul anı kareleri (kare_063 … kare_087, 2 adımla 13 kare, kare_075 = temas anı, kareler arası 0,08 sn).

Adımlar:
  1. İz: her aday ikili için ikilinin penceresi (faul_bolgesi_denemesi.ikili_penceresi) sabit tutulur, 13 karenin
     her birinde YOLO-pose çalışır; iki oyuncu kareden kareye gövde merkezi en yakın iskeletle izlenir
     (izin kopması: en yakın iskelet ~1 gövde boyundan uzaksa o kare boş kalır).
  2. Aday seçimi: puan = ikili puanı (tum_pozisyonlar sırası) − EGIM_AGIRLIGI × (temas anı ve sonrasında iki
     oyuncudan birinin en büyük gövde eğimi / 90°). Faul yiyen oyuncu çoğu zaman düşer: 46 geliştirme karesinde
     gövde eğimi > 45° olan iskeletlerin 7'sinden 6'sı faul oyuncusu (diğer 245 iskeletten 1'i).
  3. Özellikler (seçilen ikili; hangi oyuncunun faul yapan olduğu bilinmediği için iki oyuncunun en büyüğü/küçüğü):
       min_mesafe_boy    : iki oyuncunun en yakın vücut noktaları arası en küçük uzaklık / gövde boyu
       temas_<parça>     : en yakın anda birbirine en yakın iki noktanın parçası (ayak, diz, govde, kol, bas);
                           iki oyuncudan birinde o parça ise 1 (ör. ayak–diz teması: temas_ayak = temas_diz = 1)
       max_ayak_kalca    : ayak bileğinin kalçaya göre yüksekliği / gövde boyu, en büyük değer (ayakta ≈ −1,5…−2;
                           0'a yaklaşması = ayak kalça hizasına kalkmış, tehlikeli müdahale)
       min_diz_acisi     : kalça–diz–ayak bileği açısı, en küçük (derece; 180 = düz bacak)
       max_yaklasma_hizi : en yakın andan önceki 3 adımda gövde merkezlerinin ortalama yaklaşma hızı (gövde boyu / sn)
       max_ayak_hizi     : ayak bileğinin KALÇAYA GÖRE hızı, en büyük (gövde boyu / sn; kamera kayması ve koşu
                           hızı çıkarılmış: tekme, kayarak müdahale)
       max_egim, egim_artisi : temas sonrası en büyük gövde eğimi (derece; 90 = yatay, >90 baş aşağı) ve AYNI
                           oyuncuda temas öncesine göre artışı (düşme)
       iz_orani          : iki oyuncunun birlikte izlendiği kare oranı (özelliklerin güvenilirliği)
     Temas, ayak yüksekliği, diz açısı ve ayak hızı yalnız temas çevresinde (071–079, ±0,16 sn) ölçülür.
     Gövde boyu = omuz ortası–kalça ortası uzaklığı (ölçek bağımsızlığı: oyuncu küçük/büyük görünse de aynı oran).
     Eksik değer (NaN): o ölçü için gerekli noktalar görünmedi; 4. haftada sınıflandırıcıdan önce doldurulacak.

Bilinen sınırlar (kod incelemesi, 30 Kas): düşme ipucu düşen oyuncuyu içeren ikiliyi öne alır ama "düşen + yanındaki
seyirci oyuncu" ikilisini doğru ikiliden ayıramaz; seçim düşme ipucunu kullandığı için max_egim tüm sınıflarda biraz
şişer. Faul yapan oyuncu bilinmediği için özellikler iki oyuncunun en büyüğü/küçüğüdür.

`--dogrula`: 46 etiketli geliştirme karesinde 1. aday doğruluğu (izden önce / sonra). Etiket yalnızca ölçmek için.

Çıktılar: 5_sonuclar/tablolar/ozellikler.csv (630 pozisyon, 4. haftanın sınıflandırıcı girdisi),
          ozellikler_ozet.csv (kart sınıfına göre ortancalar), ozellikler_dogrulama.csv
Çalıştırma (PowerShell, proje klasöründe; GPU ~10 dk):
  %USERPROFILE%/futbol_veri/gpu_env/Scripts/python.exe 3_kod/4_vucut_noktalari/ozellikler.py
  %USERPROFILE%/futbol_veri/gpu_env/Scripts/python.exe 3_kod/4_vucut_noktalari/ozellikler.py --dogrula
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import yolo_poz  # noqa: E402
from faul_bolgesi_denemesi import (AYRIK_ETIKET_CSV, AYRIK_KARE_LISTESI_CSV, ETIKET_CSV, KARE_KOK, KARE_LISTESI_CSV, TABLO_KOK, TEMAS_KARESI,  # noqa: E402
                                   Poz, csv_yaz, eslestir, etiketleri_oku, ikili_penceresi, kartlari_oku,
                                   model_hazirla, penceredeki_pozlar, temas_kareleri)
from nokta_denemesi import GORUNURLUK_ESIGI  # noqa: E402
from tum_pozisyonlar import (POZ_KOK, aday_ikililer, gorunur_govde_merkezi, iskelet_kutusu,  # noqa: E402
                             pozisyon_iskeletleri, secimi_oku)

KARELER = tuple(range(63, 88, 2))        # 13 kare, 075 ortada
KARE_ARASI_SN = 2 / 25                   # 2 kare adım, 25 fps
EGIM_AGIRLIGI = 1.0                      # 46 dev karesinde seçildi (tek kare eğimiyle: 1. aday 18 → 20 / 26)
IZ_KOPMA_KAT = 1.5                       # kare adımı başına izin verilen kayma: referans gövde boyunun bu katı
MIN_REFERANS_BOY_PX = 15.0               # gövde de kutu da yoksa (olmamalı: adaylar iskelet_kutusu'ndan geçti)
TEMAS_CEVRESI = tuple(range(KARELER.index(71), KARELER.index(79) + 1))   # 071–079: temas ±0,16 sn
YAKLASMA_ADIM = 3                        # yaklaşma hızı: en yakın andan önceki 3 adım (0,24 sn) ortalaması
OZELLIK_CSV = TABLO_KOK / "ozellikler.csv"
OZET_CSV = TABLO_KOK / "ozellikler_ozet.csv"
DOGRULAMA_CSV = TABLO_KOK / "ozellikler_dogrulama.csv"

PARCALAR = {"bas": (0, 2, 5, 7, 8), "kol": (13, 14, 15, 16), "govde": (11, 12, 23, 24),
            "diz": (25, 26), "ayak": (27, 28)}
NOKTA_PARCA = {i: ad for ad, idx in PARCALAR.items() for i in idx}
BACAKLAR = ((23, 25, 27), (24, 26, 28))  # (kalça, diz, ayak bileği) sol / sağ
OZELLIKLER = ("min_mesafe_boy", *(f"temas_{p}" for p in PARCALAR), "max_ayak_kalca", "min_diz_acisi",
              "max_yaklasma_hizi", "max_ayak_hizi", "max_egim", "egim_artisi", "iz_orani")

Iz = list  # kare sırasına göre Poz | None (13 eleman)


# --- Tek iskelet ölçüleri -------------------------------------------------------------
def gorunur(p: Poz, i: int) -> bool:
    return bool(p[i, 2] >= GORUNURLUK_ESIGI)


def govde_boyu(p: Poz) -> float | None:
    om = [i for i in (11, 12) if gorunur(p, i)]
    ka = [i for i in (23, 24) if gorunur(p, i)]
    if not om or not ka:
        return None
    return float(np.linalg.norm(p[om, :2].mean(0) - p[ka, :2].mean(0))) or None


def egim(p: Poz) -> float | None:
    """Gövde ekseninin dikeyle açısı (derece): 0 = dik, 90 = yatay."""
    om = [i for i in (11, 12) if gorunur(p, i)]
    ka = [i for i in (23, 24) if gorunur(p, i)]
    if not om or not ka:
        return None
    v = p[om, :2].mean(0) - p[ka, :2].mean(0)
    return float(np.degrees(np.arctan2(abs(v[0]), -v[1])))


def diz_acisi(p: Poz, bacak: tuple[int, int, int]) -> float | None:
    if not all(gorunur(p, i) for i in bacak):
        return None
    k, d, a = (p[i, :2] for i in bacak)
    u, v = k - d, a - d
    payda = float(np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / payda, -1, 1)))) if payda else None


def ayak_kalca(p: Poz, bacak: tuple[int, int, int], boy: float) -> float | None:
    """Ayak bileğinin kalçadan yüksekliği / gövde boyu (görüntüde y aşağı doğru artar)."""
    kalca, _, ayak = bacak
    if not (gorunur(p, kalca) and gorunur(p, ayak)):
        return None
    return float(p[kalca, 1] - p[ayak, 1]) / boy


# --- İz ----------------------------------------------------------------------------------
def iz_cikar(model, kareler: dict[int, np.ndarray], pencere, bas_kare: int, a0: Poz, b0: Poz) -> tuple[Iz, Iz]:
    """İki oyuncuyu bas_kare'den ileri ve geri izler. Dönüş: KARELER sırasıyla iki iz (Poz | None).

    Atama her karede ORTAK yapılır (iki oyuncunun toplam kayması en küçük olan eşleşme; kod incelemesi:
    sırayla atamada A, B'nin pozunu kapıp kimlikleri kalıcı olarak değiştirebiliyordu). Kopma eşiği sabit bir
    referans boydan (başlangıç iskeletleri) ve kare aralığından hesaplanır: düşen oyuncunun gövdesi görüntüde
    kısalınca eşik küçülüp iz tam da düşme anında kopmasın."""
    if bas_kare not in KARELER:
        raise ValueError(f"başlangıç karesi {bas_kare} 13 karelik dizide değil")
    ref_boy = _referans_boy(a0, b0)
    a_iz, b_iz = {bas_kare: a0}, {bas_kare: b0}
    sira = list(KARELER)
    bas = sira.index(bas_kare)
    for yon in (sira[bas + 1:], sira[:bas][::-1]):
        a_son, b_son, adim_a, adim_b = a0, b0, 0, 0
        for n in yon:
            adim_a, adim_b = adim_a + 1, adim_b + 1
            if n not in kareler:
                continue
            pozlar = [p for p in penceredeki_pozlar(model, kareler[n], pencere) if gorunur_govde_merkezi(p) is not None]
            a, b = _ortak_ata(pozlar, a_son, b_son, IZ_KOPMA_KAT * ref_boy * adim_a, IZ_KOPMA_KAT * ref_boy * adim_b)
            if a is not None:
                a_iz[n], a_son, adim_a = a, a, 0
            if b is not None:
                b_iz[n], b_son, adim_b = b, b, 0
    return [a_iz.get(n) for n in KARELER], [b_iz.get(n) for n in KARELER]


def _referans_boy(a0: Poz, b0: Poz) -> float:
    """Başlangıç iskeletlerinin gövde boyu; görünmüyorsa iskelet kutusunun 1/3'ü (gövde ≈ boyun 1/3'ü)."""
    boylar = [govde_boyu(p) for p in (a0, b0)]
    boylar = [x for x in boylar if x] or [k.h / 3 for p in (a0, b0) if (k := iskelet_kutusu(p)) is not None]
    return max(boylar, default=MIN_REFERANS_BOY_PX)


def _ortak_ata(pozlar: list[Poz], a_son: Poz, b_son: Poz, esik_a: float, esik_b: float) -> tuple[Poz | None, Poz | None]:
    """A ve B için birlikte en iyi eşleşme: tüm (pa, pb) seçenekleri (biri ya da ikisi boş olabilir) arasından
    eşik içinde kalan ve toplam kayması en küçük olan; eşleşen poz sayısı fazla olan seçenek önce."""
    ma, mb = gorunur_govde_merkezi(a_son), gorunur_govde_merkezi(b_son)
    merkezler = [gorunur_govde_merkezi(p) for p in pozlar]
    da = [float(np.linalg.norm(m - ma)) for m in merkezler]
    db = [float(np.linalg.norm(m - mb)) for m in merkezler]
    secenekler = [(0, 0.0, None, None)]
    for i in range(len(pozlar)):
        if da[i] <= esik_a:
            secenekler.append((1, da[i], i, None))
        if db[i] <= esik_b:
            secenekler.append((1, db[i], None, i))
        for j in range(len(pozlar)):
            if i != j and da[i] <= esik_a and db[j] <= esik_b:
                secenekler.append((2, da[i] + db[j], i, j))
    _, _, i, j = min(secenekler, key=lambda s: (-s[0], s[1]))
    return (pozlar[i] if i is not None else None), (pozlar[j] if j is not None else None)


# --- Özellikler ----------------------------------------------------------------------------
def _en_yakin_noktalar(a: Poz, b: Poz) -> tuple[float, int, int] | None:
    ia = [i for i in NOKTA_PARCA if gorunur(a, i)]
    ib = [i for i in NOKTA_PARCA if gorunur(b, i)]
    if not ia or not ib:
        return None
    d = np.linalg.norm(a[ia, None, :2] - b[None, ib, :2], axis=2)
    k = np.unravel_index(int(np.argmin(d)), d.shape)
    return float(d[k]), ia[k[0]], ib[k[1]]


def _maks(xs) -> float:
    xs = [x for x in xs if x is not None]
    return round(float(max(xs)), 3) if xs else float("nan")


def _min(xs) -> float:
    xs = [x for x in xs if x is not None]
    return round(float(min(xs)), 3) if xs else float("nan")


def _yaklasma_hizi(ikisi: list[tuple[int, Poz, Poz]], boy: float) -> float:
    """En yakın ana (gövde merkezleri en yakın kare) kadar son YAKLASMA_ADIM adımda ortalama yaklaşma hızı
    (gövde boyu / sn). Gövde merkezi kullanılır: en yakın nokta çifti kareden kareye değişip sahte sıçrama yapmasın;
    tek bir fark yerine bir aralığın ortalaması: gürültüye dayanıklı."""
    d = [(i, float(np.linalg.norm(gorunur_govde_merkezi(a) - gorunur_govde_merkezi(b))) / boy) for i, a, b in ikisi]
    if len(d) < 2:
        return float("nan")
    k = int(np.argmin([m for _, m in d]))
    bas = max(0, k - YAKLASMA_ADIM)
    if k == bas:
        return float("nan")
    (i0, m0), (i1, m1) = d[bas], d[k]
    return round((m0 - m1) / ((i1 - i0) * KARE_ARASI_SN), 3)


def _ayak_hizlari(iz: Iz, boy: float) -> list[float]:
    """Temas çevresindeki karelerde ayak bileğinin KALÇA ORTASINA GÖRE hızı (gövde boyu / sn): kamera kayması
    ve oyuncunun koşu hızı çıkarılır, geriye bacağın kendi hareketi (tekme, kayarak müdahale) kalır."""
    hizlar = []
    dolu = [(i, p) for i, p in enumerate(iz) if p is not None and i in TEMAS_CEVRESI]
    for (i0, p0), (i1, p1) in zip(dolu, dolu[1:]):
        if not all(gorunur(p, k) for p in (p0, p1) for k in (23, 24)):
            continue
        k0, k1 = p0[[23, 24], :2].mean(0), p1[[23, 24], :2].mean(0)
        for ay in (27, 28):
            if gorunur(p0, ay) and gorunur(p1, ay):
                goreli = (p1[ay, :2] - k1) - (p0[ay, :2] - k0)
                hizlar.append(float(np.linalg.norm(goreli)) / boy / ((i1 - i0) * KARE_ARASI_SN))
    return hizlar


def _egim_artisi(iz: Iz, temas_i: int) -> float | None:
    """Aynı oyuncu için: temas sonrası en büyük eğim − temas öncesi ortanca eğim."""
    once = [e for p in iz[:temas_i] if p is not None and (e := egim(p)) is not None]
    sonra = [e for p in iz[temas_i:] if p is not None and (e := egim(p)) is not None]
    return max(sonra) - float(np.median(once)) if once and sonra else None


def ozellik_cikar(a_iz: Iz, b_iz: Iz) -> dict:
    temas_i = KARELER.index(TEMAS_KARESI)
    ikisi = [(i, a, b) for i, (a, b) in enumerate(zip(a_iz, b_iz)) if a is not None and b is not None]
    boylar = [x for p in a_iz + b_iz if p is not None and (x := govde_boyu(p))]
    boy = float(np.median(boylar)) if boylar else None
    o = {k: float("nan") for k in OZELLIKLER}
    o["iz_orani"] = round(len(ikisi) / len(KARELER), 3)
    if boy is None:
        return o
    # en yakın an ve temas parçası (temas çevresindeki kareler)
    yakin = [(r[0] / boy, i, NOKTA_PARCA[r[1]], NOKTA_PARCA[r[2]])
             for i, a, b in ikisi if i in TEMAS_CEVRESI and (r := _en_yakin_noktalar(a, b)) is not None]
    if yakin:
        mesafe, _, pa, pb = min(yakin)
        o["min_mesafe_boy"] = round(mesafe, 3)
        for p in PARCALAR:
            o[f"temas_{p}"] = int(p in (pa, pb))
    o["max_yaklasma_hizi"] = _yaklasma_hizi(ikisi, boy)
    # ayak yüksekliği ve diz açısı yalnız temas çevresinde (koşu adımları karışmasın)
    yakin_pozlar = [p for iz in (a_iz, b_iz) for i, p in enumerate(iz) if p is not None and i in TEMAS_CEVRESI]
    o["max_ayak_kalca"] = _maks(ayak_kalca(p, bc, boy) for p in yakin_pozlar for bc in BACAKLAR)
    o["min_diz_acisi"] = _min(diz_acisi(p, bc) for p in yakin_pozlar for bc in BACAKLAR)
    o["max_ayak_hizi"] = _maks(_ayak_hizlari(a_iz, boy) + _ayak_hizlari(b_iz, boy))
    o["max_egim"] = _maks(egim(p) for iz in (a_iz, b_iz) for p in iz[temas_i:] if p is not None)
    o["egim_artisi"] = _maks([_egim_artisi(a_iz, temas_i), _egim_artisi(b_iz, temas_i)])
    return o


# --- Aday seçimi ve pozisyon ------------------------------------------------------------
def kareleri_oku(aksiyon_id: str) -> dict[int, np.ndarray]:
    kareler = {}
    for n in KARELER:
        k = cv2.imread(str(KARE_KOK / aksiyon_id / f"kare_{n:03d}.jpg"))
        if k is not None:
            kareler[n] = k
    return kareler


def adaylari_izle(model, kareler, pozlar: list[Poz], kare_no: list[int],
                  adaylar: list[tuple[int, int]]) -> list[tuple[float, int, Iz, Iz]]:
    """Her aday için (seçim puanı, aday sırası, iz A, iz B); puanı en düşük olan seçilir."""
    sonuc = []
    for sira, (i, j) in enumerate(adaylar):
        ka, kb = iskelet_kutusu(pozlar[i]), iskelet_kutusu(pozlar[j])
        pencere = ikili_penceresi(yolo_poz.ikili_kutusu(ka, kb), *kareler[TEMAS_KARESI].shape[1::-1])
        a_iz, b_iz = iz_cikar(model, kareler, pencere, int(kare_no[i]), pozlar[i], pozlar[j])
        temas_i = KARELER.index(TEMAS_KARESI)
        egimler = [egim(p) for iz in (a_iz, b_iz) for p in iz[temas_i:] if p is not None]
        egimler = [e for e in egimler if e is not None]
        kw, kh = kareler[TEMAS_KARESI].shape[1::-1]
        puan = yolo_poz.ikili_puani(ka, kb, kw, kh) - EGIM_AGIRLIGI * min(max(egimler, default=0.0), 90) / 90
        sonuc.append((puan, sira, a_iz, b_iz))
    return sorted(sonuc, key=lambda s: s[0])


def pozisyonu_isle(model, satir: dict) -> dict | None:
    aid = satir["aksiyon_id"]
    with np.load(POZ_KOK / f"{aid}.npz") as d:
        pozlar, kare_no, adaylar = list(d["pozlar"]), [int(n) for n in d["kare_no"]], [tuple(a) for a in d["adaylar"]]
    kareler = kareleri_oku(aid)
    if TEMAS_KARESI not in kareler or not adaylar:
        return None
    izler = adaylari_izle(model, kareler, pozlar, kare_no, adaylar)
    _, sira, a_iz, b_iz = izler[0]
    return {"aksiyon_id": aid, "kume": satir["kume"], "kart": satir["kart"], "secilen_aday": sira,
            **ozellik_cikar(a_iz, b_iz)}


def ozetle(satirlar: list[dict]) -> list[dict]:
    ozet = []
    for k in ("kart_yok", "sari", "kirmizi"):
        g = [r for r in satirlar if r["kart"] == k]
        if not g:
            continue
        s = {"kart": k, "pozisyon": len(g)}
        for o in OZELLIKLER:
            x = [r[o] for r in g if not np.isnan(r[o])]
            s[o] = round(float(np.median(x)) if not o.startswith("temas_") else float(np.mean(x)), 3) if x else float("nan")
        ozet.append(s)
    return ozet


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ortak"))
from yollar import VERI_KOK  # noqa: E402  (veri klasörü tek yerde: 3_kod/ortak/yollar.py)
ARA_KAYIT_KOK = VERI_KOK / "ozellik_ara_kayit"   # NDA: OneDrive dışı


def _ara_kayit_yolu(aid: str) -> Path:
    return ARA_KAYIT_KOK / f"{aid.replace('/', '_')}.json"


def ara_kayit_oku(aid: str) -> dict | None:
    """Kesilen koşudan kalan sonuç. İskelet dosyası (npz) kayıttan yeniyse kayıt eskimiştir, kullanılmaz.
    Atlanan pozisyon {"atlandi": true} olarak saklanır."""
    yol = _ara_kayit_yolu(aid)
    if not yol.exists() or yol.stat().st_mtime < (POZ_KOK / f"{aid}.npz").stat().st_mtime:
        return None
    return json.loads(yol.read_text(encoding="utf-8"))


def ara_kayit_yaz(aid: str, r: dict | None) -> None:
    ARA_KAYIT_KOK.mkdir(parents=True, exist_ok=True)
    veri = r if r is not None else {"atlandi": True}   # numpy sayıları .item() ile Python türüne çevrilir
    _ara_kayit_yolu(aid).write_text(json.dumps(veri, default=lambda o: o.item()), encoding="utf-8")


def hepsini_calistir(model) -> None:
    """Her pozisyonun sonucu ara kayda yazılır; koşu kesilirse yeniden başlatınca kaldığı yerden sürer.
    Tablo yazılınca ara kayıtlar silinir."""
    satirlar, atlanan, hatali = [], [], []
    secim = secimi_oku()
    onceden = 0
    for n, satir in enumerate(secim, start=1):
        aid = satir["aksiyon_id"]
        r = ara_kayit_oku(aid)
        if r is not None:
            onceden += 1
            r = None if r.get("atlandi") else r
        else:
            try:
                r = pozisyonu_isle(model, satir)
            except Exception as e:   # uzun koşu tek bozuk pozisyonda durmasın
                hatali.append(f"{aid}: {type(e).__name__}: {e}")
                continue
            ara_kayit_yaz(aid, r)
        if r is None:
            atlanan.append(satir["aksiyon_id"])
        else:
            satirlar.append(r)
        print(f"\r  {n}/{len(secim)}", end="", flush=True)
    print()
    if onceden:
        print(f"Ara kayıttan alınan (önceki koşu): {onceden}")
    if atlanan:
        print(f"UYARI: {len(atlanan)} pozisyonda temas karesi ya da aday ikili yok: {', '.join(atlanan)}")
    if hatali:
        print(f"UYARI: {len(hatali)} pozisyon hata verdi:\n  " + "\n  ".join(hatali))
    if not satirlar:
        sys.exit("Özellik çıkarılan pozisyon yok.")
    csv_yaz(OZELLIK_CSV, satirlar)
    ozet = ozetle(satirlar)
    csv_yaz(OZET_CSV, ozet)
    if not hatali:   # hata veren pozisyon varsa kayıtlar kalsın, yeniden koşu yalnız onları dener
        shutil.rmtree(ARA_KAYIT_KOK, ignore_errors=True)
    print(f"{'özellik':<18}" + "".join(f"{o['kart']:>10}" for o in ozet) + "   (temas_*: oran, diğerleri: ortanca)")
    for k in OZELLIKLER:
        print(f"{k:<18}" + "".join(f"{o[k]:>10.3f}" for o in ozet))
    print(f"Seçilen aday sırası (0/1/2): {[sum(r['secilen_aday'] == i for r in satirlar) for i in range(3)]}")
    print(f"Tablolar: {OZELLIK_CSV.name}, {OZET_CSV.name}")


def dogrula(model, yolo, ayrik: bool = False) -> None:
    """Aday sıralaması izden önce (tek kare puanı) ve sonra (iz + düşme) gerçek ikiliyi buluyor mu.
    Varsayılan: 46 geliştirme karesi. ayrik=True: hiç ayar yapılmamış 58 karelik ayrık küme (yalnız faul ikilisi
    işaretli; ölçüt aynı, çünkü yalnız iki faul tıklaması kullanılıyor). Ayrık küme 3. hafta sonunda BİR KEZ."""
    etiketler = etiketleri_oku(AYRIK_ETIKET_CSV if ayrik else ETIKET_CSV)
    kartlar = kartlari_oku(AYRIK_KARE_LISTESI_CSV if ayrik else KARE_LISTESI_CSV)
    satirlar = []
    for aid, noktalar in etiketler.items():
        fi = [i for i, n in enumerate(noktalar) if n.faul]
        kareler = kareleri_oku(aid)
        if len(fi) != 2 or TEMAS_KARESI not in kareler:
            continue
        _, tum = pozisyon_iskeletleri(model, yolo, temas_kareleri(aid))
        pozlar, kare_no = [p for _, p in tum], [n for n, _ in tum]
        kw, kh = kareler[TEMAS_KARESI].shape[1::-1]
        adaylar = [a[:2] for a in aday_ikililer(pozlar, kare_no, kw, kh)]
        es = eslestir(noktalar, pozlar)
        gercek = {es[i] for i in fi} if all(i in es for i in fi) else None
        once = bool(adaylar) and set(adaylar[0]) == gercek
        sonra = False
        if adaylar:
            izler = adaylari_izle(model, kareler, pozlar, kare_no, adaylar)
            sonra = set(adaylar[izler[0][1]]) == gercek
        satirlar.append({"aksiyon_id": aid, "kart": kartlar.get(aid, "?"), "faul_ikisi_bulundu": gercek is not None,
                         "once_dogru": once, "sonra_dogru": sonra})
        print(f"\r  {len(satirlar)}", end="", flush=True)
    print()
    csv_yaz(DOGRULAMA_CSV.with_name(f"{DOGRULAMA_CSV.stem}{'_ayrik' if ayrik else ''}.csv"), satirlar)
    b = sum(r["faul_ikisi_bulundu"] for r in satirlar)
    kume = "Ayrık küme (ayar yapılmadı)" if ayrik else "Geliştirme kümesi (DİKKAT: ağırlık bu karelerde seçildi)"
    print(f"{kume}: {len(satirlar)} kare. İki iskelet bulunan {b} karede 1. aday doğru: "
          f"tek kare {sum(r['once_dogru'] for r in satirlar)} → iz + düşme {sum(r['sonra_dogru'] for r in satirlar)}")
    for k in ("kart_yok", "sari", "kirmizi"):
        g = [r for r in satirlar if r["kart"] == k]
        if g:
            print(f"  {k:<9} n={len(g):>2}  iki iskelet {sum(r['faul_ikisi_bulundu'] for r in g):>2}  "
                  f"1. aday doğru (iz + düşme) {sum(r['sonra_dogru'] for r in g):>2}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dogrula", action="store_true", help="46 etiketli karede aday seçiminin doğruluğu")
    ap.add_argument("--kume", choices=("gelistirme", "ayrik"), default="gelistirme")
    ap.add_argument("--son-olcum", action="store_true", help="ayrık kümeyi açmak için zorunlu onay")
    args = ap.parse_args()
    if args.kume == "ayrik" and not (args.dogrula and args.son_olcum):
        sys.exit("Ayrık küme ayar için kullanılmaz, yalnız --dogrula ile son ölçüm içindir: --dogrula --son-olcum ekleyin.")
    yolo = yolo_poz.model_yukle()
    model, kapat = model_hazirla("yolo", yolo)
    bas = time.perf_counter()
    try:
        if args.dogrula:
            dogrula(model, yolo, args.kume == "ayrik")
        else:
            hepsini_calistir(model)
    finally:
        kapat()
    print(f"Süre: {(time.perf_counter() - bas) / 60:.1f} dk")


if __name__ == "__main__":
    main()
