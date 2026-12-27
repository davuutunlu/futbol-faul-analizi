"""Vücut noktası denemesi: Otsu oyuncu kutularını kırpıp MediaPipe'a vermek işe yarıyor mu?

Ne yapar:
  1. Elle işaretlenen 50 karede (kare_075) Otsu v2 ile oyuncu kutularını bulur.
  2. Her kutunun çevresinden kare biçiminde bir parça kırpar (kutunun KIRPMA_KAT katı, bağlam kalsın),
     KIRPMA_BOYUT'a büyütür ve MediaPipe PoseLandmarker'a verir (kutuda en fazla 2 kişi: faul ikilisi
     çoğu zaman tek kutuda). Bulunan 33 nokta tüm kareye geri taşınır. Örtüşen kırpmalarda aynı kişi
     iki kez bulunursa gövde merkezine göre teke indirilir.
  3. Yöntemler (hepsi aynı karelerde):
       parcali_full_ham : çözünürlük denemesindeki gibi kareyi 2x4 parçaya bölmek (faul yerini bilmeden)
       kutu_<model>_<ön işleme> : Otsu kutularını kırpmak; model full / heavy, ön işleme ham / CLAHE (ders 6)
  4. Eşleştirme: elle tıklanan gövde noktası, bir pozun gövde merkezine (omuzlar + kalçalar ortalaması)
     gövde boyunun ESLESME_KAT katı kadar yakınsa o kişinin noktaları BULUNDU. Bire bir eşleşir
     (en yakın çiftler önce). Eşleşmeyen poz = yanlış/tekrar poz.
     Asıl ölçüt (3. hafta hedefi): faul ikilisinin İKİSİNİN de noktaları bulundu mu (hedef ≥ %70).
  5. Tablolar: 5_sonuclar/tablolar/nokta_ozet.csv, nokta_kare_bazinda.csv
     Görseller (NDA, OneDrive dışı): futbol_veri/nokta_ornekleri/ — iskelet çizimi, mor halka = faul oyuncusu,
     sarı nokta = noktası bulunamayan kişi.

Çalıştırma (PowerShell, proje klasöründe), ~3–6 dk (heavy model yavaş):
  python 3_kod/4_vucut_noktalari/nokta_denemesi.py
  python 3_kod/4_vucut_noktalari/nokta_denemesi.py --yontem kutu_full_ham --gorsel 10
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

KOD_KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOD_KOK / "2_on_isleme"))
sys.path.insert(0, str(KOD_KOK / "3_oyuncu_tespiti"))
sys.path.insert(0, str(KOD_KOK / "4_vucut_noktalari"))
from on_isleme import clahe_uygula, saha_maskesi  # noqa: E402
from oyuncu_bolgeleri import oyuncu_bolgeleri  # noqa: E402
from dogruluk_olc import (ETIKET_CSV, KARE_KOK, KARE_LISTESI_CSV, Nokta, csv_yaz,  # noqa: E402
                          etiketleri_oku, jpeg_yaz, kartlari_oku, zaman_degisimi_oku)
from cozunurluk_denemesi import mp_parcali_bul  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ortak"))
from yollar import VERI_KOK  # noqa: E402  (veri klasörü tek yerde: 3_kod/ortak/yollar.py)
MODEL_KLASORU = VERI_KOK / "modeller"
GORSEL_KOK = VERI_KOK / "nokta_ornekleri"            # NDA: OneDrive dışı
TABLO_KOK = Path(__file__).resolve().parents[2] / "5_sonuclar" / "tablolar"
KARE_CSV = TABLO_KOK / "nokta_kare_bazinda.csv"
OZET_CSV = TABLO_KOK / "nokta_ozet.csv"

YONTEMLER = ("parcali_full_ham", "kutu_full_ham", "kutu_full_clahe", "kutu_heavy_ham", "kutu_heavy_clahe")
KIRPMA_KAT = 1.6          # kırpma kenarı = kutunun uzun kenarı × 1.6 (kol-bacak taşsa da kalsın, bağlam)
MIN_KIRPMA = 96           # px; çok küçük kutularda bile en az bu kadar bağlam
KIRPMA_BOYUT = 256        # px; kırpma bu boyuta büyütülür (MediaPipe dedektörü 224'e indirir)
KUTU_BASINA_KISI = 2      # faul ikilisi tek kutuda olabilir
PARCALI_KISI = 4          # çözünürlük denemesindeki ayar
GORUNURLUK_ESIGI = 0.5
GOVDE_NOKTALARI = (11, 12, 23, 24)   # omuzlar + kalçalar
AYNI_KISI_PX = 12         # iki pozun gövde merkezleri bundan yakınsa aynı kişi (örtüşen kırpmalar)
ESLESME_KAT = 0.75        # tıklama, gövde merkezine gövde boyunun bu katı kadar yakınsa eşleşir
MIN_ESLESME_PX = 15
VARSAYILAN_GORSEL = 8
GORSEL_YONTEMI = "kutu_full_clahe"
ISKELET = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
           (23, 25), (25, 27), (27, 31), (24, 26), (26, 28), (28, 32), (0, 11), (0, 12))
RENK_ISKELET, RENK_KACAN, RENK_FAUL, RENK_KUTU = (0, 255, 0), (0, 255, 255), (255, 0, 255), (160, 160, 160)

Poz = np.ndarray   # (33, 3): x, y tüm karede piksel; görünürlük 0–1


@dataclass(frozen=True)
class KareSonucu:
    aksiyon_id: str
    kart: str
    yontem: str
    kisi: int
    poz: int
    eslesen: int
    faul_ikisi_noktali: bool | None      # None: karede tam 2 faul noktası işaretlenmemiş
    faul_gorunur_oran: float             # eşleşen faul oyuncularında görünür nokta oranı (yoksa NaN)
    sure_sn: float


# --- MediaPipe -----------------------------------------------------------------
def landmarker_olustur(model: str, kisi: int):
    yol = MODEL_KLASORU / f"pose_landmarker_{model}.task"
    if not yol.exists():
        sys.exit(f"Model yok: {yol}")
    secenek = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(yol)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_poses=kisi,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(secenek)


def _pozlari_bul(landmarker, goruntu_bgr: np.ndarray) -> list[np.ndarray]:
    """Görüntüdeki pozlar, 0–1 normalize (33, 3) dizileri olarak."""
    rgb = np.ascontiguousarray(cv2.cvtColor(goruntu_bgr, cv2.COLOR_BGR2RGB))
    sonuc = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    return [np.array([(n.x, n.y, n.visibility or 0.0) for n in noktalar], dtype=np.float32)
            for noktalar in (sonuc.pose_landmarks or [])]


def kirpma_penceresi(x: int, y: int, w: int, h: int, kare_w: int, kare_h: int) -> tuple[int, int, int]:
    """Kutuyu ortalayan kare pencere (x0, y0, kenar); kare dışına taşarsa içeri kaydırılır."""
    kenar = min(max(int(max(w, h) * KIRPMA_KAT), MIN_KIRPMA), kare_w, kare_h)
    x0 = int(np.clip(x + w / 2 - kenar / 2, 0, kare_w - kenar))
    y0 = int(np.clip(y + h / 2 - kenar / 2, 0, kare_h - kenar))
    return x0, y0, kenar


def kutulardan_pozlar(landmarker, kare: np.ndarray, kutular) -> list[Poz]:
    kh, kw = kare.shape[:2]
    pozlar: list[Poz] = []
    for k in kutular:
        x0, y0, kenar = kirpma_penceresi(k.x, k.y, k.w, k.h, kw, kh)
        parca = cv2.resize(kare[y0:y0 + kenar, x0:x0 + kenar], (KIRPMA_BOYUT, KIRPMA_BOYUT),
                           interpolation=cv2.INTER_CUBIC)
        for p in _pozlari_bul(landmarker, parca):
            tam = p.copy()
            tam[:, 0] = x0 + p[:, 0] * kenar
            tam[:, 1] = y0 + p[:, 1] * kenar
            pozlar.append(tam)
    return tekrarlari_ayikla(pozlar)


def parcali_pozlar(landmarker, kare: np.ndarray) -> list[Poz]:
    kh, kw = kare.shape[:2]
    pozlar = []
    for kisi in mp_parcali_bul(landmarker, kare):
        p = np.array(kisi, dtype=np.float32)
        p[:, 0] *= kw
        p[:, 1] *= kh
        pozlar.append(p)
    return pozlar


# --- Poz geometrisi ------------------------------------------------------------
def govde_merkezi(p: Poz) -> np.ndarray:
    return p[list(GOVDE_NOKTALARI), :2].mean(axis=0)


def govde_boyu(p: Poz) -> float:
    omuz = p[[11, 12], :2].mean(axis=0)
    kalca = p[[23, 24], :2].mean(axis=0)
    return float(np.linalg.norm(omuz - kalca))


def gorunur_oran(p: Poz) -> float:
    return float(np.mean(p[:, 2] >= GORUNURLUK_ESIGI))


def tekrarlari_ayikla(pozlar: list[Poz]) -> list[Poz]:
    """Örtüşen kırpmalarda aynı kişi iki kez bulunursa görünürlüğü yüksek olanı tutar."""
    sirali = sorted(pozlar, key=gorunur_oran, reverse=True)
    tekil: list[Poz] = []
    for p in sirali:
        m = govde_merkezi(p)
        if all(np.linalg.norm(m - govde_merkezi(t)) >= AYNI_KISI_PX for t in tekil):
            tekil.append(p)
    return tekil


# --- Eşleştirme ----------------------------------------------------------------
def eslestir(noktalar: list[Nokta], pozlar: list[Poz]) -> dict[int, int]:
    """Kişi indeksi → poz indeksi; en yakın çiftler önce, bire bir."""
    adaylar = []
    for pi, p in enumerate(pozlar):
        m, yaricap = govde_merkezi(p), max(MIN_ESLESME_PX, ESLESME_KAT * govde_boyu(p))
        for ki, n in enumerate(noktalar):
            d = float(np.hypot(n.x - m[0], n.y - m[1]))
            if d <= yaricap:
                adaylar.append((d, ki, pi))
    eslesme: dict[int, int] = {}
    kullanilan: set[int] = set()
    for _, ki, pi in sorted(adaylar):
        if ki not in eslesme and pi not in kullanilan:
            eslesme[ki] = pi
            kullanilan.add(pi)
    return eslesme


def kare_sonucu(aksiyon_id: str, kart: str, yontem: str, noktalar: list[Nokta],
                pozlar: list[Poz], sure: float) -> KareSonucu:
    eslesme = eslestir(noktalar, pozlar)
    faul = [i for i, n in enumerate(noktalar) if n.faul]
    ikisi = all(i in eslesme for i in faul) if len(faul) == 2 else None
    oranlar = [gorunur_oran(pozlar[eslesme[i]]) for i in faul if i in eslesme]
    return KareSonucu(aksiyon_id, kart, yontem, len(noktalar), len(pozlar), len(eslesme), ikisi,
                      float(np.mean(oranlar)) if oranlar else float("nan"), round(sure, 3))


# --- Özet ----------------------------------------------------------------------
def _oran(pay: float, payda: float) -> float:
    return round(pay / payda, 3) if payda else float("nan")


def ozetle(sonuclar: list[KareSonucu], yontemler: tuple[str, ...]) -> list[dict]:
    satirlar = []
    for y in yontemler:
        g = [s for s in sonuclar if s.yontem == y]
        kisi, poz, esl = sum(s.kisi for s in g), sum(s.poz for s in g), sum(s.eslesen for s in g)
        faullu = [s for s in g if s.faul_ikisi_noktali is not None]
        gor = [s.faul_gorunur_oran for s in g if not np.isnan(s.faul_gorunur_oran)]
        satirlar.append({
            "yontem": y, "kare": len(g), "kisi": kisi, "poz": poz, "eslesen": esl,
            "duyarlilik": _oran(esl, kisi), "kesinlik": _oran(esl, poz),
            "faul_karesi": len(faullu),
            "faul_ikisi_noktali": sum(bool(s.faul_ikisi_noktali) for s in faullu),
            "faul_ikisi_orani": _oran(sum(bool(s.faul_ikisi_noktali) for s in faullu), len(faullu)),
            "faul_gorunur_oran": round(float(np.mean(gor)), 3) if gor else float("nan"),
            "kare_basina_sn": round(float(np.mean([s.sure_sn for s in g])), 2) if g else float("nan"),
        })
    return satirlar


def ozeti_yazdir(ozet: list[dict]) -> None:
    print(f"\n{'yöntem':<20}{'kişi':>6}{'poz':>6}{'eşleşen':>9}{'duyar.':>8}{'kesin.':>8}"
          f"{'faul 2/2':>10}{'oran':>7}{'görünür':>9}{'sn/kare':>9}")
    for s in ozet:
        faul = f"{s['faul_ikisi_noktali']}/{s['faul_karesi']}"
        print(f"{s['yontem']:<20}{s['kisi']:>6}{s['poz']:>6}{s['eslesen']:>9}{s['duyarlilik']:>8.2f}"
              f"{s['kesinlik']:>8.2f}{faul:>10}{s['faul_ikisi_orani']:>7.2f}"
              f"{s['faul_gorunur_oran']:>9.2f}{s['kare_basina_sn']:>9.2f}")


# --- Görsel --------------------------------------------------------------------
def gorsel_ciz(kare: np.ndarray, noktalar: list[Nokta], pozlar: list[Poz], kutular, baslik: str) -> np.ndarray:
    cizim = kare.copy()
    for k in kutular:
        cv2.rectangle(cizim, (k.x, k.y), (k.x + k.w, k.y + k.h), RENK_KUTU, 1)
    for p in pozlar:
        for a, b in ISKELET:
            if min(p[a, 2], p[b, 2]) >= GORUNURLUK_ESIGI:
                cv2.line(cizim, tuple(int(v) for v in p[a, :2]), tuple(int(v) for v in p[b, :2]),
                         RENK_ISKELET, 2, cv2.LINE_AA)
    eslesme = eslestir(noktalar, pozlar)
    for i, n in enumerate(noktalar):
        if i not in eslesme:
            cv2.circle(cizim, (n.x, n.y), 5, RENK_KACAN, -1)
        if n.faul:
            cv2.circle(cizim, (n.x, n.y), 11, RENK_FAUL, 2)
    cv2.rectangle(cizim, (0, 0), (cizim.shape[1], 34), (0, 0, 0), cv2.FILLED)
    cv2.putText(cizim, baslik, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return cizim


# --- Ana akış ------------------------------------------------------------------
def yontem_calistir(yontem: str, landmarkerlar: dict, kare: np.ndarray, kare_clahe: np.ndarray,
                    kutular) -> tuple[list[Poz], float]:
    bas = time.perf_counter()
    if yontem == "parcali_full_ham":
        pozlar = parcali_pozlar(landmarkerlar[("full", PARCALI_KISI)], kare)
    else:
        _, model, on_isleme = yontem.split("_")
        goruntu = kare_clahe if on_isleme == "clahe" else kare
        pozlar = kutulardan_pozlar(landmarkerlar[(model, KUTU_BASINA_KISI)], goruntu, kutular)
    return pozlar, time.perf_counter() - bas


def landmarkerlari_hazirla(yontemler: tuple[str, ...]) -> dict:
    gerekli = set()
    for y in yontemler:
        gerekli.add(("full", PARCALI_KISI) if y == "parcali_full_ham" else (y.split("_")[1], KUTU_BASINA_KISI))
    return {anahtar: landmarker_olustur(*anahtar) for anahtar in gerekli}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--yontem", choices=YONTEMLER, action="append",
                    help="sadece bu yöntem(ler) (birden çok kez verilebilir); verilmezse hepsi")
    ap.add_argument("--gorsel", type=int, default=VARSAYILAN_GORSEL, help="kaç kare için görsel (0 = hiç)")
    args = ap.parse_args()
    yontemler = tuple(args.yontem) if args.yontem else YONTEMLER
    gorsel_yontemi = GORSEL_YONTEMI if GORSEL_YONTEMI in yontemler else yontemler[-1]

    etiketler = etiketleri_oku(ETIKET_CSV)
    kartlar = kartlari_oku(KARE_LISTESI_CSV)
    landmarkerlar = landmarkerlari_hazirla(yontemler)
    print(f"Etiketli kare: {len(etiketler)}, yöntemler: {', '.join(yontemler)}")

    sonuclar: list[KareSonucu] = []
    eksik = []
    for sira, (aksiyon_id, noktalar) in enumerate(etiketler.items(), start=1):
        kare = cv2.imread(str(KARE_KOK / aksiyon_id / "kare_075.jpg"))
        if kare is None:
            eksik.append(aksiyon_id)
            continue
        kutular = oyuncu_bolgeleri(kare, saha_maskesi(kare), zaman_degisimi=zaman_degisimi_oku(aksiyon_id)).kutular
        kare_clahe = clahe_uygula(kare)
        for yontem in yontemler:
            pozlar, sure = yontem_calistir(yontem, landmarkerlar, kare, kare_clahe, kutular)
            sonuclar.append(kare_sonucu(aksiyon_id, kartlar.get(aksiyon_id, "?"), yontem, noktalar, pozlar, sure))
            if yontem == gorsel_yontemi and sira <= args.gorsel:
                GORSEL_KOK.mkdir(parents=True, exist_ok=True)
                s = sonuclar[-1]
                baslik = f"{yontem}: {s.eslesen}/{s.kisi} kisi, faul 2/2: {s.faul_ikisi_noktali}"
                jpeg_yaz(GORSEL_KOK / f"{aksiyon_id.replace('/', '_')}.jpg",
                         gorsel_ciz(kare, noktalar, pozlar, kutular, baslik))
        print(f"\r  {sira}/{len(etiketler)}", end="", flush=True)

    for lm in landmarkerlar.values():
        lm.close()
    if eksik:
        print(f"\nUYARI: {len(eksik)} kare okunamadı: {', '.join(eksik)}")
    if not sonuclar:
        sys.exit("Ölçülecek kare yok.")

    csv_yaz(KARE_CSV, [vars(s) for s in sonuclar])
    ozet = ozetle(sonuclar, yontemler)
    csv_yaz(OZET_CSV, ozet)
    ozeti_yazdir(ozet)
    print(f"\nTablolar: {KARE_CSV.name}, {OZET_CSV.name} (5_sonuclar/tablolar/)")
    if args.gorsel:
        print(f"Görseller ({gorsel_yontemi}): {GORSEL_KOK}")


if __name__ == "__main__":
    main()
