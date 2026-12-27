"""İyileştirme denemesi (16 Ara): faulü canlı yayın açısı yerine yakın çekim TEKRARDAN ölçmek ne kazandırır?

Yalnız EĞİTİM kümesinden 40 pozisyon (14 kart yok / 13 sarı / 13 kırmızı, tohum 209); test ve doğrulama yok.
Her pozisyonda ilk "Close-up player" klibi kullanılır. Faul anı tekrarda da 75. karedir.

Canlı akıştan farkları (1. sürümün ayarları sonuç görülmeden sabitlendi):
  - Oyuncular büyük olduğu için parçalama/pencere yok: YOLO11m-pose tüm kareye 1280 ve 640 px'te çalışır;
    aynı oyuncunun kopya iskeletleri atılır (2. sürüm: 1. sürümün görsellerine bakılarak eklendi).
  - Kare adımı = 2 × ağır çekim katsayısı: 13 kare gerçek zamanda yine 0,08 sn aralıklı, böylece hız
    özellikleri ve ozellikler.py'nin sabitleri değişmeden geçerli. Klip dışına taşan kareler boş kalır.
  - Seyirci/uzaktaki kişiler: iskelet kutusu karedeki en büyüğün %40'ından kısaysa ikili adayı olamaz.
  - İkili puanı, düşme ipucu, iz sürme eşikleri ve özellik formülleri canlı akışla aynı (ozellikler.py).

Çıktı (NDA, OneDrive dışı): futbol_veri/tekrar_ornekleri/ → deneme40.csv ve solda canlı, sağda tekrar görselleri.
Çalıştırma (PowerShell, proje klasöründe; GPU):
  %USERPROFILE%/futbol_veri/gpu_env/Scripts/python.exe 3_kod/8_iyilestirme/tekrar_kamera_denemesi.py
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

KOD_KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOD_KOK / "4_vucut_noktalari"))
import ozellikler as oz  # noqa: E402
import yolo_poz  # noqa: E402
from tum_pozisyonlar import POZ_KOK, aday_ikililer, iskelet_kutusu, gorunur_govde_merkezi, secimi_oku  # noqa: E402

VIDEO_KOK = oz.VERI_KOK / "mvfoul_720p"
CIKTI = oz.VERI_KOK / "tekrar_ornekleri"
SAYILAR = {"kart_yok": 14, "sari": 13, "kirmizi": 13}
TOHUM = 209
TEKRAR_BOYUTLAR = (1280, 640)   # 2. sürüm: 640 eklendi (çok büyük ve yerdeki oyuncular 1280'de kaçıyordu)
KOPYA_ESIGI = 0.12             # ortak noktaların ortanca uzaklığı / kutu boyu bundan küçükse aynı oyuncu
MIN_BOY_ORANI = 0.4
MIN_KLIP_BAYT = 50_000      # MVFoul'da birkaç klip bozuk (262 bayt)
TEMAS = oz.TEMAS_KARESI
RENKLER = ((0, 0, 255), (255, 80, 0))
KEMIKLER = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
            (23, 25), (25, 27), (24, 26), (26, 28), (0, 11), (0, 12))


def ornek_sec() -> list[dict]:
    aksiyonlar = json.loads((VIDEO_KOK / "train" / "annotations.json").read_text(encoding="utf-8"))["Actions"]
    rng, secilen = random.Random(TOHUM), []
    for kart, adet in SAYILAR.items():
        havuz = []
        for s in secimi_oku():
            if s["kume"] != "egitim" or s["kart"] != kart:
                continue
            for i, k in enumerate(aksiyonlar[s["action_id"]]["Clips"]):
                yol = VIDEO_KOK / s["aksiyon_id"] / f"clip_{i}.mp4"
                if i and k["Camera type"].startswith("Close-up player") and yol.stat().st_size > MIN_KLIP_BAYT:
                    havuz.append({"aksiyon_id": s["aksiyon_id"], "kart": kart, "klip": i, "hiz": float(k["Replay speed"])})
                    break
        secilen += rng.sample(sorted(havuz, key=lambda d: d["aksiyon_id"]), adet)
    return secilen


def tekrar_kareleri(aid: str, klip: int, hiz: float) -> dict[int, np.ndarray]:
    """Anahtarlar canlı akışın kare adları (63…87); içerik tekrarda aynı gerçek zaman uzaklığındaki kare."""
    istenen = {TEMAS + round((n - TEMAS) * hiz): n for n in oz.KARELER}
    v, kareler = cv2.VideoCapture(str(VIDEO_KOK / aid / f"clip_{klip}.mp4")), {}
    for i in range(max(istenen) + 1):
        ok, kare = v.read()
        if not ok:
            break
        if i in istenen:
            kareler[istenen[i]] = kare
    v.release()
    return kareler


def kopyalari_at(pozlar: list[np.ndarray]) -> list[np.ndarray]:
    """Aynı oyuncunun ikinci iskeleti atılır; nokta güveni toplamı yüksek olan kalır."""
    tutulan: list[np.ndarray] = []
    for p in sorted(pozlar, key=lambda p: -float(p[:, 2].sum())):
        if not any(_kopya_mi(p, t) for t in tutulan):
            tutulan.append(p)
    return tutulan


def _kopya_mi(p: np.ndarray, q: np.ndarray) -> bool:
    ortak = [i for i in yolo_poz.COCO_MP if oz.gorunur(p, i) and oz.gorunur(q, i)]
    if len(ortak) < 3:
        return False
    uzaklik = np.median(np.linalg.norm(p[ortak, :2] - q[ortak, :2], axis=1))
    return bool(uzaklik < KOPYA_ESIGI * max(iskelet_kutusu(p).h, iskelet_kutusu(q).h))


def kare_pozlari(yolo, kare: np.ndarray) -> list[np.ndarray]:
    kh, kw = kare.shape[:2]
    bulunan = [yolo_poz._coco_noktalari(yolo, kare, boyut) for boyut in TEKRAR_BOYUTLAR]
    pozlar = []
    for xy, g in ((xy, g) for xyn, guven in bulunan for xy, g in zip(xyn, guven)):
        p = np.zeros((yolo_poz.MP_NOKTA, 3), np.float32)
        p[list(yolo_poz.COCO_MP), :2], p[list(yolo_poz.COCO_MP), 2] = xy * (kw, kh), g
        pozlar.append(p)
    pozlar = [p for p in pozlar if gorunur_govde_merkezi(p) is not None and iskelet_kutusu(p) is not None]
    pozlar = kopyalari_at(pozlar)
    en_buyuk = max((iskelet_kutusu(p).h for p in pozlar), default=0)
    return [p for p in pozlar if iskelet_kutusu(p).h >= MIN_BOY_ORANI * en_buyuk]


def iz_sur(kare_poz: dict[int, list], a0, b0) -> tuple[list, list]:
    """ozellikler.iz_cikar ile aynı atama kuralı; pozlar pencere yerine tüm kareden."""
    boy, sira = oz._referans_boy(a0, b0), list(oz.KARELER)
    a_iz, b_iz, bas = {TEMAS: a0}, {TEMAS: b0}, sira.index(TEMAS)
    for yon in (sira[bas + 1:], sira[:bas][::-1]):
        a_son, b_son, adim_a, adim_b = a0, b0, 0, 0
        for n in yon:
            adim_a, adim_b = adim_a + 1, adim_b + 1
            a, b = oz._ortak_ata(kare_poz.get(n, []), a_son, b_son,
                                 oz.IZ_KOPMA_KAT * boy * adim_a, oz.IZ_KOPMA_KAT * boy * adim_b)
            if a is not None:
                a_iz[n], a_son, adim_a = a, a, 0
            if b is not None:
                b_iz[n], b_son, adim_b = b, b, 0
    return [a_iz.get(n) for n in sira], [b_iz.get(n) for n in sira]


def tekrar_isle(yolo, kareler: dict[int, np.ndarray]) -> tuple[dict, tuple] | None:
    if TEMAS not in kareler:
        return None
    kh, kw = kareler[TEMAS].shape[:2]
    kare_poz = {n: kare_pozlari(yolo, k) for n, k in kareler.items()}
    pozlar = kare_poz[TEMAS]
    en_iyi = None
    for i, j, _ in aday_ikililer(pozlar, [TEMAS] * len(pozlar), kw, kh):
        a_iz, b_iz = iz_sur(kare_poz, pozlar[i], pozlar[j])
        egimler = [e for iz in (a_iz, b_iz) for p in iz[oz.KARELER.index(TEMAS):]
                   if p is not None and (e := oz.egim(p)) is not None]
        puan = (yolo_poz.ikili_puani(iskelet_kutusu(pozlar[i]), iskelet_kutusu(pozlar[j]), kw, kh)
                - oz.EGIM_AGIRLIGI * min(max(egimler, default=0.0), 90) / 90)
        if en_iyi is None or puan < en_iyi[0]:
            en_iyi = (puan, a_iz, b_iz, pozlar[i], pozlar[j])
    return None if en_iyi is None else (oz.ozellik_cikar(en_iyi[1], en_iyi[2]), en_iyi[3:])


def ikili_olcusu(ikili) -> dict:
    """İkilinin gövde boyu (px) ve 17 noktanın görünür oranı: iki oyuncunun KÖTÜSÜ."""
    if ikili is None:
        return {"govde_px": np.nan, "gorunur_nokta": np.nan, "bacak_tam": 0}
    boylar = [oz.govde_boyu(p) or np.nan for p in ikili]
    gor = [sum(oz.gorunur(p, i) for i in yolo_poz.COCO_MP) / 17 for p in ikili]
    bacak = all(any(all(oz.gorunur(p, i) for i in bc) for bc in oz.BACAKLAR) for p in ikili)
    return {"govde_px": float(np.nanmean(boylar)) if not np.all(np.isnan(boylar)) else np.nan,
            "gorunur_nokta": min(gor), "bacak_tam": int(bacak)}


def ciz(kare: np.ndarray, ikili, baslik: str) -> np.ndarray:
    kare = kare.copy()
    if ikili is not None:
        for p, renk in zip(ikili, RENKLER):
            for i, j in KEMIKLER:
                if oz.gorunur(p, i) and oz.gorunur(p, j):
                    cv2.line(kare, tuple(int(v) for v in p[i, :2]), tuple(int(v) for v in p[j, :2]), renk, 2, cv2.LINE_AA)
    cv2.putText(kare, baslik, (10, 700), 0, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
    return kare


def canli(aid: str, eski: pd.DataFrame) -> tuple[tuple | None, int]:
    if aid not in eski.index:
        return None, TEMAS
    with np.load(POZ_KOK / f"{aid}.npz") as d:
        i, j = d["adaylar"][int(eski.at[aid, "secilen_aday"])]
        return (d["pozlar"][i], d["pozlar"][j]), int(d["kare_no"][i])


def main() -> None:
    CIKTI.mkdir(parents=True, exist_ok=True)
    eski = pd.read_csv(oz.OZELLIK_CSV, encoding="utf-8-sig").set_index("aksiyon_id")
    yolo, satirlar, bas = yolo_poz.model_yukle(), [], time.perf_counter()
    for n, s in enumerate(ornek_sec(), start=1):
        aid = s["aksiyon_id"]
        c_ikili, c_kare = canli(aid, eski)
        kareler = tekrar_kareleri(aid, s["klip"], s["hiz"])
        sonuc = tekrar_isle(yolo, kareler)
        t_oz, t_ikili = sonuc if sonuc else ({k: np.nan for k in oz.OZELLIKLER}, None)
        c_oz = {k: eski.at[aid, k] if aid in eski.index else np.nan for k in oz.OZELLIKLER}
        satirlar.append({**s, "tekrar_kare": len(kareler),
                         **{f"canli_{k}": v for k, v in {**ikili_olcusu(c_ikili), **c_oz}.items()},
                         **{f"tekrar_{k}": v for k, v in {**ikili_olcusu(t_ikili), **t_oz}.items()}})
        sol = cv2.imread(str(oz.KARE_KOK / aid / f"kare_{c_kare:03d}.jpg"))
        if c_ikili is not None:   # canlı: ikilinin çevresini büyüt
            m = np.mean([gorunur_govde_merkezi(p) for p in c_ikili], axis=0)
            x, y = int(np.clip(m[0] - 320, 0, 640)), int(np.clip(m[1] - 180, 0, 360))
            kaydir = [np.hstack([(p[:, :2] - (x, y)) * 2, p[:, 2:]]) for p in c_ikili]
            sol = ciz(cv2.resize(sol[y:y + 360, x:x + 640], (1280, 720), interpolation=cv2.INTER_CUBIC), kaydir, f"{n} canli")
        sag = ciz(kareler[TEMAS], t_ikili, f"{n} tekrar x{s['hiz']:.1f}") if TEMAS in kareler else np.zeros_like(sol)
        cv2.imwrite(str(CIKTI / f"cift_{n:02d}.jpg"), np.hstack([sol, sag]))
        print(f"  {n}/40 {aid} ({time.perf_counter() - bas:.0f} sn)", flush=True)
    pd.DataFrame(satirlar).to_csv(CIKTI / "deneme40.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
