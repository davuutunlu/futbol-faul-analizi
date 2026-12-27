"""Ses ve temas sonrası yayın ön kontrolü (18 Ara; ön kayıt HAFTA4_PLAN.md).

Hazır ağ yok: ses ffmpeg ile ham örneklere açılır, 0,1 sn pencerelerde RMS (dB) alınır. Sahne kesmesi
ardışık karelerin HSV histogramı farkıyla (Bhattacharyya) aranır.

1. adım (etiketsiz): temastan sonra ilk sahne kesmesine kadar geçen süre.
2. adım (1. kapı): 4 ses ölçüsünün tek başına AUC'si (kart var / yok, kırmızı / diğer), maç bootstrap'ı.

Çalıştırma (proje klasöründe):  .../gpu_env/Scripts/python.exe 3_kod/8_iyilestirme/ses_olcum.py
Çıktı: futbol_veri/ses_kesme.jsonl (pozisyon bazında, NDA), 5_sonuclar/tablolar/iyilestirme_ses_kapi1.csv
"""

from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

KOD_KOK = Path(__file__).resolve().parents[1]
for klasor in ("5_karar", "8_iyilestirme", "ortak"):
    sys.path.insert(0, str(KOD_KOK / klasor))
import goruntu_olcum as gm  # noqa: E402
from veri_hazirla import SINIFLAR, TABLO_KOK, hazirla, oku  # noqa: E402
from yollar import VERI_KOK  # noqa: E402

VIDEO_KOK = VERI_KOK / "mvfoul_720p"
KAYIT = VERI_KOK / "ses_kesme.jsonl"
ORNEK_HIZI, PENCERE_SN = 16000, 0.1
TEMAS_SN, ONCE_BITIS_SN, KLIP_SN = 3.0, 2.5, 5.0
TEMAS_KARE, SON_KARE, FPS = 75, 124, 25
KESME_ESIKLERI = (0.3, 0.5)
ADLAR = ["ses_once", "ses_sonra", "ses_artisi", "ses_tepe"]
AUC_ESIK, KAPI_ADI = 0.58, "iyilestirme_ses_kapi1.csv"


def ses_olculeri(video: Path) -> dict:
    ham = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", str(ORNEK_HIZI), "-f", "s16le", "-"],
        capture_output=True, check=True).stdout
    ornek = np.frombuffer(ham, dtype=np.int16).astype(np.float64) / 32768.0
    boy = int(ORNEK_HIZI * PENCERE_SN)
    n = len(ornek) // boy
    if n < int(KLIP_SN / PENCERE_SN) - 2:
        raise ValueError(f"ses kısa: {len(ornek) / ORNEK_HIZI:.2f} sn")
    rms = np.sqrt((ornek[: n * boy].reshape(n, boy) ** 2).mean(1))
    db = 20 * np.log10(rms + 1e-6)
    t = (np.arange(n) + 0.5) * PENCERE_SN
    once, sonra = db[t < ONCE_BITIS_SN], db[(t >= TEMAS_SN) & (t <= KLIP_SN)]
    return {"ses_once": float(once.mean()), "ses_sonra": float(sonra.mean()),
            "ses_artisi": float(sonra.mean() - once.mean()), "ses_tepe": float(sonra.max() - np.median(once))}


def histogram(kare: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(kare, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def kesme_olculeri(video: Path) -> dict:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, TEMAS_KARE)
    farklar, onceki = [], None
    for _ in range(TEMAS_KARE, SON_KARE + 1):
        tamam, kare = cap.read()
        if not tamam:
            break
        h = histogram(kare)
        if onceki is not None:
            farklar.append(float(cv2.compareHist(onceki, h, cv2.HISTCMP_BHATTACHARYYA)))
        onceki = h
    cap.release()
    sonuc = {"kare_farki_n": len(farklar), "en_buyuk_fark": max(farklar) if farklar else None}
    for esik in KESME_ESIKLERI:
        ilk = next((i for i, f in enumerate(farklar) if f > esik), None)
        sonuc[f"kesme_sn_{esik}"] = None if ilk is None else (ilk + 1) / FPS
    return sonuc


def ses_akisi_var(video: Path) -> bool:
    cikti = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                            "-of", "csv=p=0", str(video)], capture_output=True, text=True, check=True).stdout
    return bool(cikti.strip())


def isle(kimlik: str) -> dict:
    video = VIDEO_KOK / kimlik / "clip_0.mp4"
    try:
        kesme = kesme_olculeri(video)
        if not ses_akisi_var(video):
            return {"kimlik": kimlik, **{a: None for a in ADLAR}, **kesme, "durum": "ses_yok"}
        return {"kimlik": kimlik, **ses_olculeri(video), **kesme, "durum": "tamam"}
    except (subprocess.CalledProcessError, ValueError, cv2.error) as hata:
        return {"kimlik": kimlik, "durum": f"hata: {hata}"}


def cikar(kimlikler: list[str]) -> pd.DataFrame:
    if KAYIT.exists():
        eski = pd.read_json(KAYIT, lines=True)
        if set(eski.kimlik) == set(kimlikler):
            return eski
    with ThreadPoolExecutor(6) as havuz:
        kayitlar = list(havuz.map(isle, kimlikler))
    with KAYIT.open("w", encoding="utf-8") as f:
        for k in kayitlar:
            f.write(json.dumps(k, ensure_ascii=False) + "\n")
    return pd.DataFrame(kayitlar)


def kesme_ozeti(tablo: pd.DataFrame) -> None:
    print(f"en büyük kare farkı (temas sonrası) ortanca {tablo.en_buyuk_fark.median():.3f}, "
          f"çeyrekler {tablo.en_buyuk_fark.quantile(0.25):.3f} / {tablo.en_buyuk_fark.quantile(0.75):.3f}")
    for esik in KESME_ESIKLERI:
        s = tablo[f"kesme_sn_{esik}"]
        print(f"eşik {esik}: 2 sn içinde kesme olan klip %{100 * s.notna().mean():.0f}; "
              f"1 sn içinde %{100 * (s <= 1.0).mean():.0f}; kesme olanlarda ortanca {s.median():.2f} sn")


def auc_araligi(x: np.ndarray, hedef: np.ndarray, mac: np.ndarray) -> tuple[float, float, float]:
    tum = roc_auc_score(hedef, x)
    maclar = np.unique(mac)
    indeks = {m: np.flatnonzero(mac == m) for m in maclar}
    rng = np.random.default_rng(gm.TOHUM)
    degerler = []
    for _ in range(gm.BOOTSTRAP):
        secim = np.concatenate([indeks[m] for m in rng.choice(maclar, len(maclar))])
        if hedef[secim].min() == hedef[secim].max():
            continue
        degerler.append(roc_auc_score(hedef[secim], x[secim]))
    alt, ust = np.percentile(degerler, [2.5, 97.5])
    return tum, alt, ust


def kapi1(tablo: pd.DataFrame, y: np.ndarray, mac: np.ndarray) -> pd.DataFrame:
    gorevler = {"kart_var_yok": (y != SINIFLAR.index("kart_yok")).astype(int),
                "kirmizi_diger": (y == SINIFLAR.index("kirmizi")).astype(int)}
    satirlar = []
    for ad in ADLAR:
        for gorev, hedef in gorevler.items():
            x = tablo[ad].to_numpy(float)
            var = ~np.isnan(x)
            auc, alt, ust = auc_araligi(x[var], hedef[var], mac[var])
            guclu = auc >= AUC_ESIK or auc <= 1 - AUC_ESIK
            satirlar.append({"olcu": ad, "gorev": gorev, "auc": round(auc, 4), "alt": round(alt, 4),
                             "ust": round(ust, 4), "gecti": bool(guclu and (alt > 0.5 or ust < 0.5))})
    return pd.DataFrame(satirlar)


def main() -> None:
    v = hazirla(oku())
    kimlikler = list(v.egitim.kimlik)
    tablo = cikar(kimlikler).set_index("kimlik").loc[kimlikler].reset_index()
    print("durum:", tablo.durum.value_counts().to_dict())
    tamam = tablo.durum.isin(["tamam", "ses_yok"]).to_numpy()
    if not tamam.all():
        raise SystemExit("bazı kliplerde hata var; ölçüm yapılmadı")
    kesme_ozeti(tablo)
    print("ses ortancaları:", {a: round(float(tablo[a].median()), 2) for a in ADLAR})
    m = gm.maclar()
    mac = np.array([m[k] for k in kimlikler])
    sonuc = kapi1(tablo, np.asarray(v.egitim.y), mac)
    print(sonuc.to_string(index=False))
    tuttu = bool(sonuc.gecti.any())
    sonuc.assign(kapi1_tuttu=tuttu).to_csv(TABLO_KOK / KAPI_ADI, index=False)
    print(f"1. KAPI: {'TUTTU' if tuttu else 'TUTMADI'}")


if __name__ == "__main__":
    main()
