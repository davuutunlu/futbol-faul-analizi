"""Seçilen akışı 630 pozisyonun hepsinde çalıştırır ve vücut noktalarını kaydeder (3. hafta, Per 3 işi).

Akış (30 Kasım kararları): ham kare (ön işleme yok), YOLO11m-pose, kişi tespiti güveni 0,05,
pencere seçimi `yolo_ilk5_tek` (en iyi 5 ikili + 1 tek kutu adayı), komşu kare desteği (073/077/071/079).
Bu kısım faul_bolgesi_denemesi.py ile AYNI fonksiyonları kullanır; burada etiket yoktur.

Etiket olmadığı için faul ikilisi de otomatik seçilir ("faul adayı ikilisi"): bulunan iskeletlerden, kutu
merkezleri birbirine en yakın ve kare merkezine yakın iki kişi (yolo_poz.ikili_puani, kişi kutularında
kullanılan puanın aynısı; burada kutu = iskeletin görünür noktalarının çevresi). Cuma'nın özellikleri
(temas bölgesi, ayak yüksekliği, diz açısı, temas hızı) bu ikiliden çıkacak.

Ölçütler (etiketsiz):
  aday_var     : aynı karede iki kullanılabilir iskelet var mı (faul adayı ikilisi kurulabildi mi). NOT: "≥2
                 iskelet" ölçütü anlamsız çıktı (%100): 6 pencerede çevredeki oyuncular da bulunuyor. H3 hedefinin
                 (faul ikilisinin ikisi de bulundu) asıl tahmini etiketli 46 karedeki orandır (--dogrula).
  temas_adayi  : faul adayı ikilisinin gövde merkezleri arası < TEMAS_KAT × büyük iskeletin boyu mu (iki oyuncu
                 gerçekten temas mesafesinde mi; değilse aday ikili büyük olasılıkla yanlış)
`--dogrula`: aynı akış 46 etiketli geliştirme karesinde çalışır ve faul adayı ikilisinin GERÇEK faul ikilisi
olma oranını ölçer (seçim kuralı etiket kullanmaz; etiket yalnızca ölçmek için). 30 Kas: 16/46; faul
ikilisinin iki iskeleti de bulunan 26 karenin 16'sında (%62) aday doğru.

Çıktılar:
  5_sonuclar/tablolar/tum_pozisyonlar.csv (pozisyon başına), tum_pozisyonlar_ozet.csv (kart sınıfına göre)
  futbol_veri/pozlar/<kume>/action_<id>.npz (NDA, OneDrive dışı): tüm iskeletler + kare no + ilk 3 aday ikili
  futbol_veri/tum_pozisyon_ornekleri/ : gözle kontrol için ORNEK_SAYISI rastgele pozisyon (sabit tohum)

Çalıştırma (PowerShell, proje klasöründe; GPU ~12 dk, CPU ~2 saat):
  %USERPROFILE%/futbol_veri/gpu_env/Scripts/python.exe 3_kod/4_vucut_noktalari/tum_pozisyonlar.py
  %USERPROFILE%/futbol_veri/gpu_env/Scripts/python.exe 3_kod/4_vucut_noktalari/tum_pozisyonlar.py --dogrula
"""

from __future__ import annotations

import argparse
import csv
import itertools
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import yolo_poz  # noqa: E402
from faul_bolgesi_denemesi import (ETIKET_CSV, KARE_LISTESI_CSV, TABLO_KOK, TEMAS_KARESI, VERI_KOK, KOMSU_KARELER,  # noqa: E402
                                   Poz, csv_yaz, etiketleri_oku, eslestir, gorsel_ciz,
                                   jpeg_yaz, kartlari_oku, model_hazirla, pencere_karesi_sec,
                                   pencereleri_birlestir, pencereleri_sec, penceredeki_pozlar,
                                   temas_kareleri)
from nokta_denemesi import GORUNURLUK_ESIGI  # noqa: E402

YONTEM = "yolo_ilk5_tek"
SECIM_CSV = VERI_KOK / "secim.csv"
POZ_KOK = VERI_KOK / "pozlar"                          # NDA: OneDrive dışı
ORNEK_KOK = VERI_KOK / "tum_pozisyon_ornekleri"        # NDA: OneDrive dışı
POZISYON_CSV = TABLO_KOK / "tum_pozisyonlar.csv"
OZET_CSV = TABLO_KOK / "tum_pozisyonlar_ozet.csv"
DOGRULAMA_CSV = TABLO_KOK / "tum_pozisyonlar_dogrulama.csv"
ORNEK_SAYISI = 30
TOHUM = 209
MIN_GORUNUR_NOKTA = 4      # iskelet kutusu için en az bu kadar görünür nokta (yoksa ikili adayı olamaz)
MIN_GORUNUR_GOVDE = 2      # omuz/kalça 4 noktasından en az bu kadarı görünür olmalı (gövde merkezi için)
GOVDE_MP = (11, 12, 23, 24)
ADAY_SAYISI = 3            # npz'ye kaydedilen aday ikili sayısı (iyiden kötüye)
TEMAS_KAT = 1.0            # aday ikili gövde merkezleri arası < 1 × büyük iskeletin boyu → temas mesafesi
RENK_ADAY = (0, 0, 255)


@dataclass(frozen=True)
class PozisyonSonucu:
    aksiyon_id: str
    kume: str
    kart: str
    pencere: int
    iskelet: int
    kullanilabilir_iskelet: int    # iskelet_kutusu geçen (yeterli görünür nokta + gövde) iskelet
    komsu_iskelet: int
    aday_var: bool                 # aynı karede iki kullanılabilir iskelet var (faul adayı ikilisi kurulabildi)
    aday_mesafe_boy: float         # aday ikilinin gövde merkezleri arası / büyük iskeletin boyu (nan: aday yok)
    temas_adayi: bool
    sure_sn: float


# --- Faul adayı ikilisi ------------------------------------------------------------
def gorunur_govde_merkezi(p: Poz) -> np.ndarray | None:
    """Yalnız görünür omuz/kalça noktalarının ortası (görünmeyen noktaların konumu anlamsız olabilir)."""
    idx = [i for i in GOVDE_MP if p[i, 2] >= GORUNURLUK_ESIGI]
    return p[idx, :2].mean(axis=0) if len(idx) >= MIN_GORUNUR_GOVDE else None


def iskelet_kutusu(p: Poz) -> yolo_poz.KisiKutusu | None:
    """İskeletin görünür (YOLO'nun verdiği) noktalarını çevreleyen kutu. Yeterli nokta ya da görünür gövde
    yoksa None: böyle bir iskelet faul adayı olamaz (mesafesi ölçülemez)."""
    idx = [i for i in yolo_poz.COCO_MP if p[i, 2] >= GORUNURLUK_ESIGI]
    if len(idx) < MIN_GORUNUR_NOKTA or gorunur_govde_merkezi(p) is None:
        return None
    x0, y0 = p[idx, 0].min(), p[idx, 1].min()
    x1, y1 = p[idx, 0].max(), p[idx, 1].max()
    return yolo_poz.KisiKutusu(int(x0), int(y0), max(int(x1 - x0), 1), max(int(y1 - y0), 1),
                               float(p[idx, 2].mean()))


def aday_ikililer(pozlar: list[Poz], kare_no: list[int], kare_w: int, kare_h: int,
                  adet: int = ADAY_SAYISI) -> list[tuple[int, int, float]]:
    """Puanı en düşük `adet` iskelet ikilisi, iyiden kötüye: (i, j, gövde merkezleri arası / büyük boy).
    Yalnız AYNI karedeki iki iskelet ikili olur (komşu kareden gelen pozla 075'teki poz farklı anlardır).

    30 Kas, 46 geliştirme karesi: faul ikilisinin iki iskeleti de bulunan 26 karenin 16'sında 1. aday doğru.
    Denenen başka puanlar (merkez terimi yok 17, gövde merkezi 12–15, en yakın iki nokta 11–14) belirgin
    fark vermedi; hatalı 10 karenin hepsinde seçilen, faul ikilisinin yanındaki başka yakın oyuncular.
    Bu yüzden ilk ADAY_SAYISI aday saklanır: Cuma'nın hareket özellikleriyle aralarından seçim yapılabilir."""
    kutular = [(i, k) for i, p in enumerate(pozlar) if (k := iskelet_kutusu(p)) is not None]
    ikililer = [ab for ab in itertools.combinations(kutular, 2) if kare_no[ab[0][0]] == kare_no[ab[1][0]]]
    sirali = sorted(ikililer, key=lambda ab: yolo_poz.ikili_puani(ab[0][1], ab[1][1], kare_w, kare_h))
    adaylar = []
    for (i, a), (j, b) in sirali[:adet]:
        mesafe = float(np.linalg.norm(gorunur_govde_merkezi(pozlar[i]) - gorunur_govde_merkezi(pozlar[j])))
        adaylar.append((i, j, mesafe / max(1.0, a.h, b.h)))   # büyük boy: kısmen görünen oyuncu oranı şişirmesin
    return adaylar


# --- Akış ------------------------------------------------------------------------------
def pozisyon_iskeletleri(model, yolo, kareler: dict[int, np.ndarray]) -> tuple[list, list]:
    """faul_bolgesi_denemesi.pozisyonu_isle ile aynı adımlar (yalnız seçilen yöntem, etiketsiz)."""
    kare = kareler[TEMAS_KARESI]
    kh, kw = kare.shape[:2]
    kisiler = yolo_poz.kisileri_bul(yolo, kare)
    pencereler = pencereleri_sec(YONTEM, [], [], kisiler, kw, kh)
    temas_pozlari = [penceredeki_pozlar(model, kare, p) for p in pencereler]
    secimler = [pencere_karesi_sec(model, kareler, p, t) for p, t in zip(pencereler, temas_pozlari)]
    return pencereler, pencereleri_birlestir(secimler)


def pozisyonu_kaydet(aksiyon_id: str, tum: list, adaylar: list[tuple[int, int, float]]) -> None:
    """npz: pozlar (N, 33, 3) tüm karede piksel x, y, güven; kare_no (N,); adaylar (K, 2) iskelet indeksi,
    aday_mesafe (K,) merkezler arası / boy. adaylar[0] = faul adayı ikilisi; aday yoksa K = 0."""
    yol = POZ_KOK / f"{aksiyon_id}.npz"
    yol.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(yol,
                        pozlar=np.stack([p for _, p in tum]) if tum else np.zeros((0, 33, 3), np.float32),
                        kare_no=np.array([n for n, _ in tum], dtype=np.int16),
                        adaylar=np.array([a[:2] for a in adaylar], dtype=np.int16).reshape(-1, 2),
                        aday_mesafe=np.array([a[2] for a in adaylar], dtype=np.float32))


def ornek_kaydet(kare: np.ndarray, s: PozisyonSonucu, pencereler, pozlar: list[Poz],
                 aday: tuple[int, int, float] | None) -> None:
    """Gözle kontrol görseli. Not: komşu kareden gelen iskeletler de 075 karesinin üstüne çizilir."""
    baslik = f"{s.kart}: iskelet {s.iskelet}, aday {'yok' if aday is None else f'{aday[2]:.2f} boy'}"
    cizim = gorsel_ciz(kare, [], pozlar, [], baslik)
    for x0, y0, kenar in pencereler:
        cv2.rectangle(cizim, (x0, y0), (x0 + kenar, y0 + kenar), (255, 128, 0), 1)
    if aday is not None:
        for i in aday[:2]:
            k = iskelet_kutusu(pozlar[i])
            cv2.rectangle(cizim, (k.x - 3, k.y - 3), (k.x + k.w + 3, k.y + k.h + 3), RENK_ADAY, 2)
    ORNEK_KOK.mkdir(parents=True, exist_ok=True)
    jpeg_yaz(ORNEK_KOK / f"{s.aksiyon_id.replace('/', '_')}_{s.kart}.jpg", cizim)


def secimi_oku() -> list[dict]:
    with open(SECIM_CSV, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _oran(pay: int, payda: int) -> float:
    return round(pay / payda, 3) if payda else float("nan")


def ozetle(sonuclar: list[PozisyonSonucu]) -> list[dict]:
    satirlar = []
    gruplar = [("hepsi", sonuclar)] + [(k, [s for s in sonuclar if s.kart == k])
                                        for k in ("kart_yok", "sari", "kirmizi")]
    for ad, g in gruplar:
        if not g:
            continue
        mesafe = [s.aday_mesafe_boy for s in g if s.aday_var]
        satirlar.append({
            "grup": ad, "pozisyon": len(g),
            "aday_var": sum(s.aday_var for s in g), "aday_var_orani": _oran(sum(s.aday_var for s in g), len(g)),
            "temas_adayi": sum(s.temas_adayi for s in g), "temas_adayi_orani": _oran(sum(s.temas_adayi for s in g), len(g)),
            "ort_iskelet": round(float(np.mean([s.iskelet for s in g])), 2),
            "ort_kullanilabilir_iskelet": round(float(np.mean([s.kullanilabilir_iskelet for s in g])), 2),
            "ortanca_aday_mesafe_boy": round(float(np.median(mesafe)), 3) if mesafe else float("nan"),
            "pozisyon_basina_sn": round(float(np.mean([s.sure_sn for s in g])), 2),
        })
    return satirlar


def pozisyonu_isle(model, yolo, satir: dict, kareler: dict[int, np.ndarray], ornek: bool) -> PozisyonSonucu:
    bas = time.perf_counter()
    pencereler, tum = pozisyon_iskeletleri(model, yolo, kareler)
    pozlar = [p for _, p in tum]
    kh, kw = kareler[TEMAS_KARESI].shape[:2]
    adaylar = aday_ikililer(pozlar, [n for n, _ in tum], kw, kh)
    aday = adaylar[0] if adaylar else None
    s = PozisyonSonucu(satir["aksiyon_id"], satir["kume"], satir["kart"], len(pencereler), len(tum),
                       sum(iskelet_kutusu(p) is not None for p in pozlar),
                       sum(n != TEMAS_KARESI for n, _ in tum), aday is not None,
                       round(aday[2], 3) if aday else float("nan"),
                       aday is not None and aday[2] < TEMAS_KAT, round(time.perf_counter() - bas, 3))
    pozisyonu_kaydet(s.aksiyon_id, tum, adaylar)
    if ornek:
        ornek_kaydet(kareler[TEMAS_KARESI], s, pencereler, pozlar, aday)
    return s


def hepsini_calistir(model, yolo) -> None:
    secim = secimi_oku()
    ornekler = set(random.Random(TOHUM).sample(range(len(secim)), min(ORNEK_SAYISI, len(secim))))
    sonuclar, eksik, hatali, komsu_eksik = [], [], [], 0
    for sira, satir in enumerate(secim):
        aid = satir["aksiyon_id"]
        kareler = temas_kareleri(aid)
        if TEMAS_KARESI not in kareler:
            eksik.append(aid)
            continue
        komsu_eksik += len(kareler) < 1 + len(KOMSU_KARELER)
        try:
            sonuclar.append(pozisyonu_isle(model, yolo, satir, kareler, sira in ornekler))
        except Exception as e:   # uzun koşu tek bozuk pozisyonda durmasın; hata listelenir
            hatali.append(f"{aid}: {type(e).__name__}: {e}")
        print(f"\r  {sira + 1}/{len(secim)}", end="", flush=True)
    print()
    if eksik:
        print(f"UYARI: {len(eksik)} pozisyonda temas karesi okunamadı: {', '.join(eksik)}")
    if komsu_eksik:
        print(f"UYARI: {komsu_eksik} pozisyonda komşu karelerden en az biri okunamadı (destek eksik kaldı)")
    if hatali:
        print(f"UYARI: {len(hatali)} pozisyon hata verdi ve atlandı:\n  " + "\n  ".join(hatali))
    if not sonuclar:
        sys.exit("İşlenen pozisyon yok.")
    csv_yaz(POZISYON_CSV, [vars(s) for s in sonuclar])
    ozet = ozetle(sonuclar)
    csv_yaz(OZET_CSV, ozet)
    for o in ozet:
        print(f"{o['grup']:<9} n={o['pozisyon']:>3}  aday ikili {o['aday_var_orani']:.0%}  "
              f"temas adayı {o['temas_adayi_orani']:.0%}  ort. iskelet {o['ort_iskelet']} "
              f"(kullanılabilir {o['ort_kullanilabilir_iskelet']})  {o['pozisyon_basina_sn']} sn")
    print(f"Tablolar: {POZISYON_CSV.name}, {OZET_CSV.name}; iskeletler: {POZ_KOK}; örnekler: {ORNEK_KOK}")


def dogrula(model, yolo) -> None:
    """46 geliştirme karesinde: faul adayı ikilisi gerçek faul ikilisi mi?"""
    etiketler = etiketleri_oku(ETIKET_CSV)
    kartlar = kartlari_oku(KARE_LISTESI_CSV)
    satirlar = []
    for aid, noktalar in etiketler.items():
        faul_idx = [i for i, n in enumerate(noktalar) if n.faul]
        kareler = temas_kareleri(aid)
        if len(faul_idx) != 2 or TEMAS_KARESI not in kareler:
            continue
        _, tum = pozisyon_iskeletleri(model, yolo, kareler)
        pozlar = [p for _, p in tum]
        kh, kw = kareler[TEMAS_KARESI].shape[:2]
        adaylar = aday_ikililer(pozlar, [n for n, _ in tum], kw, kh)
        es = eslestir(noktalar, pozlar)
        faul_bulundu = all(i in es for i in faul_idx)
        gercek = {es[i] for i in faul_idx} if faul_bulundu else None
        sira = next((k for k, a in enumerate(adaylar) if set(a[:2]) == gercek), None)
        satirlar.append({"aksiyon_id": aid, "kart": kartlar.get(aid, "?"), "iskelet": len(pozlar),
                         "faul_ikisi_bulundu": faul_bulundu, "aday_var": bool(adaylar),
                         "aday_dogru": sira == 0, "ilk3_icinde": sira is not None,
                         "aday_mesafe_boy": round(adaylar[0][2], 3) if adaylar else float("nan")})
        print(f"\r  {len(satirlar)}", end="", flush=True)
    print()
    csv_yaz(DOGRULAMA_CSV, satirlar)
    n = len(satirlar)
    bulundu = sum(r["faul_ikisi_bulundu"] for r in satirlar)
    dogru = sum(r["aday_dogru"] for r in satirlar)
    ilk3 = sum(r["ilk3_icinde"] for r in satirlar)
    print(f"Geliştirme kareleri: {n} (DİKKAT: kural bu karelerde seçildi, sayılar iyimser). Faul ikilisinin iki "
          f"iskeleti de bulundu: {bulundu}. 1. aday = gerçek faul ikilisi: {dogru}/{n} (bulunduğunda {dogru}/{bulundu}); "
          f"ilk {ADAY_SAYISI} aday içinde: {ilk3}/{n}.")
    for k in ("kart_yok", "sari", "kirmizi"):
        g = [r for r in satirlar if r["kart"] == k]
        if g:
            print(f"  {k:<9} n={len(g):>2}  iki iskelet {sum(r['faul_ikisi_bulundu'] for r in g):>2}  "
                  f"1. aday doğru {sum(r['aday_dogru'] for r in g):>2}  ilk 3 {sum(r['ilk3_icinde'] for r in g):>2}")
    print(f"Tablo: {DOGRULAMA_CSV.name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dogrula", action="store_true", help="46 etiketli karede aday ikilinin doğruluğu")
    args = ap.parse_args()
    yolo = yolo_poz.model_yukle()
    model, kapat = model_hazirla("yolo", yolo)
    try:
        if args.dogrula:
            dogrula(model, yolo)
        else:
            hepsini_calistir(model, yolo)
    finally:
        kapat()


if __name__ == "__main__":
    main()
