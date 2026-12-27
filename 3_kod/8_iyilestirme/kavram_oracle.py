"""Hakem kavramları, 1. adım (oracle; 18 Ara, ön kayıt HAFTA4_PLAN.md): GERÇEK kavram etiketleri karta bilgi katıyor mu?

Fizibilite kontrolü: gerçek etiket kullandığı için ana sisteme eklenmez. Katıyorsa 2. adımda kavramlar iskeletten tahmin
edilir. Alanlar (annotations.json, tek-sıcak, boş ayrı kategori): vücut bölgesi (Bodypart + Upper body part),
Try to play, Touch ball, Multiple fouls. Contact 488/492 sabit olduğu için çıkarıldı.

Düzenek cevre_poz_olcum.py / sirali_model.py ile aynı: 492 eğitim, 10 x 5 ÇD maça göre gruplu, LR C=10, ağırlık üssü
0,75, kırmızı tahmin sayısı iskeletinkine eşit. Doğrulama ve test açılmaz.

Çalıştırma (PowerShell, proje klasöründe; CPU, ~1 dk):
  %USERPROFILE%/futbol_veri/gpu_env/Scripts/python.exe 3_kod/8_iyilestirme/kavram_oracle.py
Çıktı: 5_sonuclar/tablolar/iyilestirme_kavram_oracle.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KOD_KOK = Path(__file__).resolve().parents[1]
for klasor in ("5_karar", "8_iyilestirme", "ortak"):
    sys.path.insert(0, str(KOD_KOK / klasor))
import cevre_poz_olcum as cp  # noqa: E402
import goruntu_olcum as gm  # noqa: E402
from veri_hazirla import TABLO_KOK, hazirla, oku  # noqa: E402


def vucut_bolgesi(a: dict) -> str:
    if a["Bodypart"] == "Under body":
        return "alt"
    if a["Bodypart"] == "Upper body":
        return "omuz" if a["Upper body part"].startswith("Use of shoulder") else \
            "kol" if a["Upper body part"] == "Use of arms" else "ust_bos"
    return "bos"


ALANLAR = {
    "vucut_bolgesi": vucut_bolgesi,
    "try_to_play": lambda a: a["Try to play"] or "bos",
    "touch_ball": lambda a: a["Touch ball"] or "bos",
    "multiple_fouls": lambda a: a["Multiple fouls"] or "bos",
    "(karsilastirma) faul_turu": lambda a: a["Action class"] or "bos",
}


def tek_sicak(degerler: list[str]) -> np.ndarray:
    return pd.get_dummies(pd.Series(degerler)).to_numpy(float)


def main() -> None:
    egitim = hazirla(oku().query("kume == 'egitim'")).egitim
    m = gm.maclar()
    mac = np.array([m[a] for a in egitim.kimlik])
    A = json.loads((gm.go.VIDEO_KOK / "train" / "annotations.json").read_text(encoding="utf-8"))["Actions"]
    kayit = [A[k.split("_")[-1]] for k in egitim.kimlik]
    alan = {ad: tek_sicak([f(a) for a in kayit]) for ad, f in ALANLAR.items()}
    kavram = np.hstack([alan[a] for a in ("vucut_bolgesi", "try_to_play", "touch_ball", "multiple_fouls")])
    bloklar = {"kavram (4 alan)": kavram, **{f"(teshis) {a}": B for a, B in alan.items()}}
    t = cp.ozet(cp.cd_olasiliklari(egitim.X, np.asarray(egitim.y), mac, bloklar), np.asarray(egitim.y), mac)
    print(f"ölçüm {len(egitim.y)}, maç {len(set(mac))}")
    print(t.to_string(index=False))
    t.to_csv(TABLO_KOK / "iyilestirme_kavram_oracle.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
