"""HOG denemesi, 1. adım (18 Ara; ön kayıt HAFTA4_PLAN.md): faul görüntüsünden klasik HOG tanımlayıcıları.

Hazır ağ yok, eğitim yok, renk yok. Görüntüler 17 Ara görüntü ağı denemesiyle AYNI kırpmalar
(goruntu_ozellikleri.oku_pozisyon): ikili (canlı, seçilen ikilinin çevresi), genis (canlı, kare ortası),
tekrar (yakın çekim tekrar, kare ortası; birden çoksa ortalama). Temas çevresindeki 5 kare (DINO ile aynı sıra),
gri ton, 128 x 128, HOG (9 yön, 8 x 8 hücre, 2 x 2 blok, L2-Hys; OpenCV) -> 8.100 boyut, 5 karenin ortalaması.
Havuz: eski 492 + ek 927 eğitim pozisyonu. Kaldığı yerden sürer.

Çalıştırma (PowerShell, proje klasöründe; CPU, video okuma):
  %USERPROFILE%/futbol_veri/gpu_env/Scripts/python.exe 3_kod/8_iyilestirme/hog_ozellikleri.py
Çıktı (NDA): futbol_veri/hog_oz/<kume>_<id>.npz
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

KOD_KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOD_KOK / "8_iyilestirme"))
import goruntu_ozellikleri as go  # noqa: E402

CIKTI = go.oz.VERI_KOK / "hog_oz"
BOYUT = 128
HOG = cv2.HOGDescriptor((BOYUT, BOYUT), (16, 16), (8, 8), (8, 8), 9)
BAKISLAR = ("ikili", "genis", "tekrar")


def hog_dizisi(dizi: np.ndarray) -> np.ndarray:
    """16 karelik RGB dizisinden temas çevresindeki 5 karenin HOG ortalaması."""
    vektorler = []
    for k in go.DINO_SIRA:
        gri = cv2.resize(cv2.cvtColor(dizi[k], cv2.COLOR_RGB2GRAY), (BOYUT, BOYUT), interpolation=cv2.INTER_AREA)
        vektorler.append(HOG.compute(gri).ravel())
    return np.mean(vektorler, axis=0)


def isle(s, aksiyonlar: dict) -> tuple[str, dict[str, np.ndarray]]:
    try:
        aid, bakislar = go.oku_pozisyon(s, aksiyonlar)
    except Exception as hata:  # noqa: BLE001 - tek bozuk video işi durdurmasın; bakışsız kaydedilir, ölçümde eksik sayılır
        print(f"  HATA {s.aksiyon_id}: {hata!r}", flush=True)
        return s.aksiyon_id, {}
    toplanan: dict[str, list[np.ndarray]] = {}
    for ad, dizi in bakislar:
        toplanan.setdefault(ad, []).append(hog_dizisi(dizi))
    return aid, {ad: np.mean(v, axis=0).astype(np.float16) for ad, v in toplanan.items()}


def main() -> None:
    CIKTI.mkdir(parents=True, exist_ok=True)
    aksiyonlar = json.loads((go.VIDEO_KOK / "train" / "annotations.json").read_text(encoding="utf-8"))["Actions"]
    yol = lambda aid: CIKTI / f"{aid.replace('/', '_')}.npz"  # noqa: E731
    isler = [s for s in go.liste("egitim").itertuples() if not yol(s.aksiyon_id).exists()]
    print(f"kalan {len(isler)}", flush=True)
    bas = time.perf_counter()
    with ThreadPoolExecutor(4) as havuz:
        for n, (aid, oz) in enumerate(havuz.map(lambda s: isle(s, aksiyonlar), isler), start=1):
            np.savez_compressed(yol(aid), **oz)
            if n % 50 == 0 or n == len(isler):
                gecen = time.perf_counter() - bas
                print(f"  {n}/{len(isler)}  {gecen / n:.2f} sn/pozisyon, kalan ~{gecen / n * (len(isler) - n) / 60:.0f} dk",
                      flush=True)


if __name__ == "__main__":
    main()
