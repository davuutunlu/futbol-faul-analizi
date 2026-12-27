"""Çözünürlük denemesi: MVFoul kliplerinde vücut noktası ve oyuncu bulunabiliyor mu?

Ne yapar:
  1. mvfoul_etiketler.csv'den 10 pozisyon seçer (4 kart yok, 3 sarı, 3 kırmızı), sabit tohumla.
     --kume verilirse sadece o kümeden seçer (224p ile 720p'yi aynı pozisyonlarda karşılaştırmak için).
  2. Her pozisyonun clip_0'ından (canlı yayın açısı) faul anı çevresinden 7 kare alır.
  3. Her kareyi şu yöntemlerle dener:
       - MediaPipe PoseLandmarker lite ve full, tüm kareye (en fazla 4 kişi)
       - MediaPipe full, PARÇALI: kare örtüşen 2x4 parçaya bölünür, her parça ayrı verilir
         ("önce kırp, sonra MediaPipe" fikrinin faul yerini bilmeden denenmesi)
       - Haar Cascade fullbody ve upperbody (ders 12)
     224p'de ayrıca 2x büyütülmüş hali de denenir.
  4. Özet tabloyu 5_sonuclar/tablolar/cozunurluk_denemesi_<cozunurluk>[_<kume>].csv'ye yazar.
  5. Çizimli örnek kareleri futbol_veri/cozunurluk_ornekleri/ içine kaydeder (NDA: OneDrive dışı).

Çalıştırma (PowerShell, proje klasöründe):
  python 3_kod/4_vucut_noktalari/cozunurluk_denemesi.py                       # 224p, tüm kümeler
  python 3_kod/4_vucut_noktalari/cozunurluk_denemesi.py --kume valid          # 224p, valid
  python 3_kod/4_vucut_noktalari/cozunurluk_denemesi.py --cozunurluk 720      # 720p (sadece valid indirildi)
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

# --- Yollar ve ayarlar ---------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ortak"))
from yollar import VERI_KOK  # noqa: E402  (veri klasörü tek yerde: 3_kod/ortak/yollar.py)
ETIKET_CSV = VERI_KOK / "mvfoul" / "mvfoul_etiketler.csv"
VIDEO_KOKLERI = {224: VERI_KOK / "mvfoul", 720: VERI_KOK / "mvfoul_720p"}
MODEL_KLASORU = VERI_KOK / "modeller"
ORNEK_KLASORU = VERI_KOK / "cozunurluk_ornekleri"
PROJE_KOK = Path(__file__).resolve().parents[2]
TABLO_KLASORU = PROJE_KOK / "5_sonuclar" / "tablolar"

TOHUM = 42
SINIF_BASINA = {"kart_yok": 4, "sari": 3, "kirmizi": 3}
KIRMIZI_SIDDETLER = {4.0, 5.0}           # 24 Kasım kararı: şiddet 4 + 5 = kırmızı
KARE_ORANLARI = (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75)  # faul anı klibin ~ortasında
OLCEKLER = {224: (1, 2), 720: (1,)}       # 224p'de 2x büyütme de denenir
MAKS_KISI = 4
MP_MODELLER = ("lite", "full")
PARCA_SATIR, PARCA_SUTUN = 2, 4           # parçalı yöntem: 2x4 parça
PARCA_ORTUSME = 0.25                      # komşu parçalar %25 örtüşür (sınırdaki oyuncu kaybolmasın)
AYNI_KISI_ORAN = 0.04                     # farklı parçalardan iki tespitin kalça merkezleri arası < genişliğin %4'ü ise aynı kişi
HAAR_DOSYALARI = {"haar_fullbody": "haarcascade_fullbody.xml",
                  "haar_upperbody": "haarcascade_upperbody.xml"}
GORUNURLUK_ESIGI = 0.5                    # bir noktayı "bulundu" saymak için
SOL_KALCA, SAG_KALCA = 23, 24


@dataclass(frozen=True)
class Secim:
    kume: str
    action_id: str
    kart: str
    klip: Path


@dataclass(frozen=True)
class Olcum:
    yontem: str
    olcek: int
    kisi_sayisi: int
    gorunur_nokta_orani: float   # MediaPipe: bulunan kişilerde görünür nokta oranı (Haar için NaN)
    kisi_boyu_px: float          # tespit edilen kişinin orijinal karedeki boyu (piksel)


# Bir kişi: 33 nokta, her biri (x, y, gorunurluk); x, y tüm kareye göre 0–1
Kisi = list[tuple[float, float, float]]


# --- Veri seçimi ---------------------------------------------------------------
def pozisyonlari_sec(cozunurluk: int, kume_filtresi: str | None) -> list[Secim]:
    if not ETIKET_CSV.exists():
        sys.exit(f"Etiket dosyası yok: {ETIKET_CSV}")
    with ETIKET_CSV.open(encoding="utf-8-sig", newline="") as f:
        satirlar = list(csv.DictReader(f))

    rng = random.Random(TOHUM)
    secimler: list[Secim] = []
    for kart, adet in SINIF_BASINA.items():
        adaylar = []
        for s in satirlar:
            if _sinifi(s) != kart or (kume_filtresi and s["kume"] != kume_filtresi):
                continue
            klip = VIDEO_KOKLERI[cozunurluk] / s["kume"] / f"action_{s['action_id']}" / "clip_0.mp4"
            if klip.exists():
                adaylar.append(Secim(s["kume"], s["action_id"], kart, klip))
        if len(adaylar) < adet:
            sys.exit(f"'{kart}' sınıfında yeterli klip yok ({len(adaylar)}). "
                     f"{cozunurluk}p videolar indirildi mi?")
        secimler.extend(rng.sample(adaylar, adet))
    return secimler


def _sinifi(satir: dict) -> str | None:
    """24 Kasım tanımı: kart yok = Offence + şiddet 1, sarı = 3, kırmızı = 4/5."""
    if satir["faul_mu"] != "Offence":
        return None
    try:
        siddet = float(satir["siddet"])
    except (ValueError, TypeError):
        return None
    if siddet == 1.0:
        return "kart_yok"
    if siddet == 3.0:
        return "sari"
    if siddet in KIRMIZI_SIDDETLER:
        return "kirmizi"
    return None


def kareleri_oku(klip: Path) -> list[tuple[int, np.ndarray]]:
    cap = cv2.VideoCapture(str(klip))
    if not cap.isOpened():
        print(f"  UYARI: açılamadı: {klip}")
        return []
    try:
        toplam = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        kareler = []
        for oran in KARE_ORANLARI:
            no = int(toplam * oran)
            cap.set(cv2.CAP_PROP_POS_FRAMES, no)
            ok, kare = cap.read()
            if ok:
                kareler.append((no, kare))
        return kareler
    finally:
        cap.release()


# --- MediaPipe -----------------------------------------------------------------
def mp_kisileri_bul(landmarker, kare_bgr: np.ndarray) -> list[Kisi]:
    rgb = np.ascontiguousarray(cv2.cvtColor(kare_bgr, cv2.COLOR_BGR2RGB))
    sonuc = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    return [[(n.x, n.y, n.visibility or 0.0) for n in noktalar]
            for noktalar in (sonuc.pose_landmarks or [])]


def mp_parcali_bul(landmarker, kare_bgr: np.ndarray) -> list[Kisi]:
    """Kareyi örtüşen parçalara böler, her parçada arar, sonuçları tüm kareye taşır."""
    h, w = kare_bgr.shape[:2]
    ph = int(h / (PARCA_SATIR - (PARCA_SATIR - 1) * PARCA_ORTUSME))
    pw = int(w / (PARCA_SUTUN - (PARCA_SUTUN - 1) * PARCA_ORTUSME))
    adim_y = int(ph * (1 - PARCA_ORTUSME))
    adim_x = int(pw * (1 - PARCA_ORTUSME))
    bulunanlar: list[tuple[int, Kisi]] = []   # (parça no, kişi)
    for r in range(PARCA_SATIR):
        for c in range(PARCA_SUTUN):
            y0 = min(r * adim_y, h - ph)
            x0 = min(c * adim_x, w - pw)
            parca = kare_bgr[y0:y0 + ph, x0:x0 + pw]
            for kisi in mp_kisileri_bul(landmarker, parca):
                tam = [((x0 + x * pw) / w, (y0 + y * ph) / h, v) for x, y, v in kisi]
                bulunanlar.append((r * PARCA_SUTUN + c, tam))
    return _tekrarlari_ayikla(bulunanlar, w / h)


def _tekrarlari_ayikla(bulunanlar: list[tuple[int, Kisi]], en_boy: float) -> list[Kisi]:
    """Örtüşen İKİ FARKLI parçada bulunan aynı kişiyi tek sayar (kalça merkezine göre).

    Aynı parçadaki iki tespit her zaman farklı kişidir (MediaPipe birini iki kez vermez),
    bu yüzden yan yana duran faul ikilisi birleştirilmez. Mesafe genişliğe göre ölçülür
    (y, en/boy oranıyla düzeltilir) ki eşik her yönde aynı olsun.
    """
    tekil: list[tuple[int, float, float, Kisi]] = []
    for parca_no, kisi in bulunanlar:
        mx = (kisi[SOL_KALCA][0] + kisi[SAG_KALCA][0]) / 2
        my = (kisi[SOL_KALCA][1] + kisi[SAG_KALCA][1]) / 2 / en_boy
        ayni_var = any(p != parca_no and np.hypot(mx - ax, my - ay) < AYNI_KISI_ORAN
                       for p, ax, ay, _ in tekil)
        if not ayni_var:
            tekil.append((parca_no, mx, my, kisi))
    return [k for *_, k in tekil]


def mp_olcum(kisiler: list[Kisi], kare_h: int, olcek: int, ad: str) -> Olcum:
    if not kisiler:
        return Olcum(ad, olcek, 0, 0.0, float("nan"))
    oranlar, boylar = [], []
    for kisi in kisiler:
        gorunur = [n for n in kisi if n[2] >= GORUNURLUK_ESIGI]
        oranlar.append(len(gorunur) / len(kisi))
        if len(gorunur) >= 2:   # boy sadece görünür noktalardan (tahmini eklemler boyu şişirir)
            ys = [n[1] for n in gorunur]
            boylar.append((max(ys) - min(ys)) * kare_h / olcek)   # orijinal karede piksel
    boy = float(np.median(boylar)) if boylar else float("nan")
    return Olcum(ad, olcek, len(kisiler), float(np.mean(oranlar)), boy)


# --- Haar ----------------------------------------------------------------------
def haar_olc(cascade, kare_bgr: np.ndarray, olcek: int, ad: str) -> tuple[Olcum, list]:
    gri = cv2.equalizeHist(cv2.cvtColor(kare_bgr, cv2.COLOR_BGR2GRAY))
    kutular = cascade.detectMultiScale(gri, scaleFactor=1.05, minNeighbors=3)
    kutular = list(kutular) if len(kutular) else []
    boy = float(np.median([k[3] for k in kutular])) / olcek if kutular else float("nan")
    return Olcum(ad, olcek, len(kutular), float("nan"), boy), kutular


# --- Çizim ---------------------------------------------------------------------
def mp_ciz(kare: np.ndarray, kisiler: list[Kisi]) -> np.ndarray:
    cizim = kare.copy()
    h, w = cizim.shape[:2]
    r = max(2, h // 200)
    for kisi in kisiler:
        for x, y, v in kisi:
            if v >= GORUNURLUK_ESIGI:
                cv2.circle(cizim, (int(x * w), int(y * h)), r, (0, 255, 255), -1)
    return cizim


def haar_ciz(kare: np.ndarray, kutular: list) -> np.ndarray:
    cizim = kare.copy()
    for (x, y, w, h) in kutular:
        cv2.rectangle(cizim, (x, y), (x + w, y + h), (0, 0, 255), 2)
    return cizim


def landmarker_olustur(model: str):
    yol = MODEL_KLASORU / f"pose_landmarker_{model}.task"
    if not yol.exists():
        sys.exit(f"Model yok: {yol}")
    secenek = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(yol)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_poses=MAKS_KISI,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(secenek)


def haar_yukle() -> dict:
    cascadeler = {}
    for ad, dosya in HAAR_DOSYALARI.items():
        c = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / dosya))
        if c.empty():
            sys.exit(f"Haar dosyası yüklenemedi: {dosya}")
        cascadeler[ad] = c
    return cascadeler


# --- Özet ----------------------------------------------------------------------
def ozetle(olcumler: list[Olcum], cozunurluk: int) -> list[dict]:
    satirlar = []
    for yontem, olcek in sorted({(o.yontem, o.olcek) for o in olcumler}):
        grup = [o for o in olcumler if o.yontem == yontem and o.olcek == olcek]
        n = len(grup)
        boylar = [o.kisi_boyu_px for o in grup if not np.isnan(o.kisi_boyu_px)]
        oranlar = [o.gorunur_nokta_orani for o in grup
                   if o.kisi_sayisi > 0 and not np.isnan(o.gorunur_nokta_orani)]
        satirlar.append({
            "yontem": yontem,
            "cozunurluk": f"{cozunurluk * olcek}p" + (" (2x buyutme)" if olcek > 1 else ""),
            "kare_sayisi": n,
            "en_az_1_kisi_%": round(100 * sum(o.kisi_sayisi >= 1 for o in grup) / n, 1),
            "en_az_2_kisi_%": round(100 * sum(o.kisi_sayisi >= 2 for o in grup) / n, 1),
            "ort_kisi": round(float(np.mean([o.kisi_sayisi for o in grup])), 2),
            "gorunur_nokta_%": round(100 * float(np.mean(oranlar)), 1) if oranlar else "",
            "medyan_kisi_boyu_px": round(float(np.median(boylar)), 1) if boylar else "",
        })
    return satirlar


def kareyi_dene(kare: np.ndarray, olcek: int, landmarkerlar: dict, cascadeler: dict,
                olcumler: list[Olcum]) -> list[np.ndarray]:
    """Tek kareyi tüm yöntemlerle dener; ölçümleri ekler, çizimleri döndürür."""
    girdi = kare if olcek == 1 else cv2.resize(
        kare, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_CUBIC)
    h = girdi.shape[0]
    cizimler = []
    for ad, lm in landmarkerlar.items():
        kisiler = mp_kisileri_bul(lm, girdi)
        olcumler.append(mp_olcum(kisiler, h, olcek, ad))
        cizimler.append(mp_ciz(girdi, kisiler))
    kisiler = mp_parcali_bul(landmarkerlar["mediapipe_full"], girdi)
    olcumler.append(mp_olcum(kisiler, h, olcek, "mediapipe_full_parcali"))
    cizimler.append(mp_ciz(girdi, kisiler))
    for ad, c in cascadeler.items():
        olcum, kutular = haar_olc(c, girdi, olcek, ad)
        olcumler.append(olcum)
        cizimler.append(haar_ciz(girdi, kutular))
    return cizimler


def main() -> None:
    ap = argparse.ArgumentParser(description="MVFoul çözünürlük denemesi")
    ap.add_argument("--cozunurluk", type=int, choices=sorted(VIDEO_KOKLERI), default=224)
    ap.add_argument("--kume", choices=("train", "valid", "test"), default=None)
    args = ap.parse_args()
    kume = args.kume or ("valid" if args.cozunurluk == 720 else None)

    secimler = pozisyonlari_sec(args.cozunurluk, kume)
    ORNEK_KLASORU.mkdir(parents=True, exist_ok=True)
    TABLO_KLASORU.mkdir(parents=True, exist_ok=True)

    landmarkerlar = {f"mediapipe_{m}": landmarker_olustur(m) for m in MP_MODELLER}
    cascadeler = haar_yukle()
    olcumler: list[Olcum] = []

    try:
        for i, s in enumerate(secimler, 1):
            print(f"[{i}/{len(secimler)}] {s.kume}/action_{s.action_id} ({s.kart})", flush=True)
            kareler = kareleri_oku(s.klip)
            orta = kareler[len(kareler) // 2][0] if kareler else None
            for kare_no, kare in kareler:
                for olcek in OLCEKLER[args.cozunurluk]:
                    cizimler = kareyi_dene(kare, olcek, landmarkerlar, cascadeler, olcumler)
                    if kare_no == orta:   # sadece faul anına en yakın kare kaydedilir
                        ust = np.hstack(cizimler[:3])
                        alt = np.hstack(cizimler[3:] + [np.zeros_like(cizimler[0])])
                        dosya = (ORNEK_KLASORU /
                                 f"{args.cozunurluk}p_{s.kart}_{s.kume}_a{s.action_id}_x{olcek}.jpg")
                        cv2.imwrite(str(dosya), np.vstack([ust, alt]))
    finally:
        for lm in landmarkerlar.values():
            lm.close()

    if not olcumler:
        sys.exit("Hiçbir klipten kare okunamadı; tablo yazılmadı.")
    satirlar = ozetle(olcumler, args.cozunurluk)
    tablo = TABLO_KLASORU / (f"cozunurluk_denemesi_{args.cozunurluk}p"
                             + (f"_{kume}" if kume else "") + ".csv")
    with tablo.open("w", encoding="utf-8-sig", newline="") as f:
        yazici = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        yazici.writeheader()
        yazici.writerows(satirlar)

    print("\nÖZET")
    for s in satirlar:
        print("  " + " | ".join(f"{k}={v}" for k, v in s.items()))
    print(f"\nTablo: {tablo}\nÖrnek kareler: {ORNEK_KLASORU}")
    print("Örnek kare düzeni: üst = MediaPipe lite | full | full parçalı, "
          "alt = Haar fullbody | upperbody | boş")


if __name__ == "__main__":
    main()
