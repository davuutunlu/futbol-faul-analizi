"""Öğrenilmiş faul ikilisi seçici, fizibilite (18 Ara gece; kart etiketi KULLANILMAZ).

Soru: kullanıcının işaretlediği 100 eğitim pozisyonunda, öğrenilmiş bir sıralayıcı doğru oyuncu çiftini bugünkü
kuraldan (ikili_puani, ilk sıra 22/100) daha sık bulabiliyor mu?
Kişiler 071, 075, 079 karelerinde sistemin kendi bulucusuyla (yolo_poz.kisileri_bul) bulunur; 075'teki her kişi
komşu karelerde en yakın kutuyla eşlenir. Aday çiftler: bugünkü puana göre ilk 20. Sıralayıcı: çift başına
ölçüler + LR; maça göre gruplu 5 katlı ÇD; değerlendirme 100 pozisyonun hepsinde (doğru çift ayrı bulunmadıysa
hiçbir seçici bulamaz, başarısız sayılır).

Çalıştırma (proje klasöründe):  .../gpu_env/Scripts/python.exe 3_kod/8_iyilestirme/ikili_secici_deneme.py
Ara kayıt: futbol_veri/ikili_secici/tespit.json (NDA)
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

KOD_KOK = Path(__file__).resolve().parents[1]
for klasor in ("4_vucut_noktalari", "5_karar", "8_iyilestirme", "ortak"):
    sys.path.insert(0, str(KOD_KOK / klasor))
import goruntu_olcum as gm  # noqa: E402
import yolo_poz as yp  # noqa: E402
from yollar import VERI_KOK  # noqa: E402

KARELER = (71, 75, 79)
ADAY_SAYISI, DOLGU, ESLEME_KAT = 20, 0.15, 1.0
KAYIT = VERI_KOK / "ikili_secici" / "tespit.json"
KUTU_OLCULERI = ["puan", "yakinlik", "merkez", "boy_orani", "boy_goreli", "ortusme", "en_boy_max", "guven_min",
                 "kalabalik"]
HAREKET_OLCULERI = ["yaklasma", "goreli_hiz", "hareket", "en_boy_degisim"]


def tespit_et(kimlikler: list[str]) -> dict:
    if KAYIT.exists():
        kayit = json.loads(KAYIT.read_text(encoding="utf-8"))
        if set(kimlikler) <= set(kayit):
            return kayit
    model, kayit = yp.model_yukle(), {}
    for aid in kimlikler:
        kayit[aid] = {}
        for n in KARELER:
            kare = cv2.imread(str(VERI_KOK / "kareler" / aid / f"kare_{n:03d}.jpg"))
            kayit[aid][str(n)] = [[k.x, k.y, k.w, k.h, k.guven] for k in yp.kisileri_bul(model, kare)]
        kayit[aid]["boyut"] = list(kare.shape[1::-1])
    KAYIT.parent.mkdir(parents=True, exist_ok=True)
    KAYIT.write_text(json.dumps(kayit), encoding="utf-8")
    return kayit


def merkez(k) -> np.ndarray:
    return np.array([k[0] + k[2] / 2, k[1] + k[3] / 2])


def esle(k, komsular) -> list | None:
    if not komsular:
        return None
    d = [np.linalg.norm(merkez(k) - merkez(q)) for q in komsular]
    i = int(np.argmin(d))
    return komsular[i] if d[i] <= ESLEME_KAT * k[3] else None


def tikla_kutu(kutular, x, y) -> int | None:
    aday = [(np.hypot(*(merkez(k) - (x, y))), i) for i, k in enumerate(kutular)
            if k[0] - DOLGU * k[3] <= x <= k[0] + k[2] + DOLGU * k[3] and k[1] - DOLGU * k[3] <= y <= k[1] + k[3] + DOLGU * k[3]]
    return min(aday)[1] if aday else None


def cift_olculeri(t: dict) -> tuple[list[tuple[int, int]], np.ndarray]:
    kw, kh = t["boyut"]
    kutular = t["75"]
    yp_kutu = [yp.KisiKutusu(int(a), int(b), int(c), int(d), float(g)) for a, b, c, d, g in kutular]
    ciftler = sorted(itertools.combinations(range(len(kutular)), 2),
                     key=lambda ij: yp.ikili_puani(yp_kutu[ij[0]], yp_kutu[ij[1]], kw, kh))[:ADAY_SAYISI]
    ortanca_boy = float(np.median([k[3] for k in kutular]))
    once, sonra = [esle(k, t["71"]) for k in kutular], [esle(k, t["79"]) for k in kutular]
    kayma = [merkez(s) - merkez(o) for o, s in zip(once, sonra) if o is not None and s is not None]
    kamera = np.median(kayma, axis=0) if kayma else np.zeros(2)
    satirlar = []
    for i, j in ciftler:
        a, b = kutular[i], kutular[j]
        h = (a[3] + b[3]) / 2
        orta = (merkez(a) + merkez(b)) / 2
        kesisim = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])) * max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
        olcu = {"puan": yp.ikili_puani(yp_kutu[i], yp_kutu[j], kw, kh),
                "yakinlik": np.linalg.norm(merkez(a) - merkez(b)) / h,
                "merkez": np.hypot(orta[0] - kw / 2, orta[1] - kh / 2) / kh,
                "boy_orani": min(a[3], b[3]) / max(a[3], b[3]), "boy_goreli": h / ortanca_boy,
                "ortusme": kesisim / max(1.0, min(a[2] * a[3], b[2] * b[3])),
                "en_boy_max": max(a[2] / a[3], b[2] / b[3]), "guven_min": min(a[4], b[4]),
                "kalabalik": sum(np.linalg.norm(merkez(k) - orta) < 2 * h for k in kutular) - 2}
        ao, bo, as_, bs = once[i], once[j], sonra[i], sonra[j]
        if None in (ao, bo, as_, bs):
            olcu.update({ad: np.nan for ad in HAREKET_OLCULERI})
        else:
            va, vb = merkez(as_) - merkez(ao), merkez(bs) - merkez(bo)
            olcu.update({"yaklasma": (np.linalg.norm(merkez(ao) - merkez(bo)) - np.linalg.norm(merkez(a) - merkez(b))) / h,
                         "goreli_hiz": np.linalg.norm(va - vb) / h,
                         "hareket": (np.linalg.norm(va - kamera) + np.linalg.norm(vb - kamera)) / h,
                         "en_boy_degisim": max(abs(as_[2] / as_[3] - ao[2] / ao[3]), abs(bs[2] / bs[3] - bo[2] / bo[3]))})
        satirlar.append([olcu[ad] for ad in KUTU_OLCULERI + HAREKET_OLCULERI])
    return ciftler, np.array(satirlar, float)


def main() -> None:
    et = pd.read_csv(VERI_KOK / "faul_rol_etiketleri/etiketler.csv")
    kayit = tespit_et(list(et.aksiyon_id))
    mac_adi = gm.maclar()
    pozisyonlar = []
    for _, r in et.iterrows():
        t = kayit[r.aksiyon_id]
        a, b = tikla_kutu(t["75"], r.yapan_x, r.yapan_y), tikla_kutu(t["75"], r.yiyen_x, r.yiyen_y)
        ciftler, F = cift_olculeri(t)
        dogru = tuple(sorted((a, b))) if a is not None and b is not None and a != b else None
        hedef = np.array([c == dogru for c in ciftler], int)
        pozisyonlar.append({"F": F, "hedef": hedef, "mac": mac_adi[r.aksiyon_id]})
    print(f"doğru çift ilk {ADAY_SAYISI} aday içinde: {sum(p['hedef'].any() for p in pozisyonlar)}/100; "
          f"bugünkü kural (ilk sıra): {sum(p['hedef'][0] for p in pozisyonlar)}/100")
    gruplar = np.array([p["mac"] for p in pozisyonlar])
    for ad, sutun in (("kutu ölçüleri", KUTU_OLCULERI), ("kutu + hareket", KUTU_OLCULERI + HAREKET_OLCULERI)):
        idx = [(KUTU_OLCULERI + HAREKET_OLCULERI).index(s) for s in sutun]
        bulunan = []
        for tekrar in range(5):
            dogru_say = 0
            maclar = np.random.default_rng(tekrar).permutation(np.unique(gruplar))
            kat_no = {m: i % 5 for i, m in enumerate(maclar)}
            kat = np.array([kat_no[g] for g in gruplar])
            for k in range(5):
                eg, ds = np.flatnonzero(kat != k), np.flatnonzero(kat == k)
                Fe = np.vstack([pozisyonlar[i]["F"][:, idx] for i in eg])
                he = np.concatenate([pozisyonlar[i]["hedef"] for i in eg])
                orta = np.nanmedian(Fe, 0)
                doldur = lambda F: np.where(np.isnan(F), orta, F)  # noqa: E731
                olcek = StandardScaler().fit(doldur(Fe))
                m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(olcek.transform(doldur(Fe)), he)
                for i in ds:
                    p = m.decision_function(olcek.transform(doldur(pozisyonlar[i]["F"][:, idx])))
                    dogru_say += int(pozisyonlar[i]["hedef"][int(np.argmax(p))])
            bulunan.append(dogru_say)
        print(f"  öğrenilmiş seçici ({ad}): doğru çift {np.mean(bulunan):.1f}/100 (5 karıştırma: {bulunan})")


if __name__ == "__main__":
    main()
