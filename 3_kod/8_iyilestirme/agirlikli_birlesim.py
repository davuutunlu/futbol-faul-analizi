"""İskelet + görüntü, ağırlıklı birleştirme (18 Ara; ön kayıt HAFTA4_PLAN.md). Yalnız ölçüm: sisteme eklemek hocanın iznine bağlı.

17 Ara görüntü ölçümünün kayıtlı ÇD olasılıkları (goruntu_oz/cd_olasilik.npz) kullanılır; yeni ağ çalıştırılmaz.
  birleşim = softmax((1 - w) * log p_iskelet + w * log p_goruntu),  p_goruntu = 6 görüntü bloğunun ortalaması
w, her tekrar ve her dış katta, katın EĞİTİM kısmındaki pozisyonların olasılıklarında log-kaybı en küçük yapan değer
(0; 0,1; ...; 1); ölçüm kısmına uygulanır. Bölmeler 17 Ara ile aynı (10 x 5, maça göre gruplu). Kırmızı sayısı eşit.

Çalıştırma (PowerShell, proje klasöründe; CPU, saniyeler):
  %USERPROFILE%/futbol_veri/gpu_env/Scripts/python.exe 3_kod/8_iyilestirme/agirlikli_birlesim.py
Çıktı: 5_sonuclar/tablolar/iyilestirme_agirlikli.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

KOD_KOK = Path(__file__).resolve().parents[1]
for klasor in ("5_karar", "8_iyilestirme", "ortak"):
    sys.path.insert(0, str(KOD_KOK / klasor))
import cevre_poz_olcum as cp  # noqa: E402
import goruntu_olcum as gm  # noqa: E402
from veri_hazirla import TABLO_KOK, hazirla, oku  # noqa: E402

AGIRLIKLAR = np.round(np.arange(0, 1.01, 0.1), 1)


def birlestir(ps: np.ndarray, pg: np.ndarray, w: float) -> np.ndarray:
    z = (1 - w) * np.log(ps) + w * np.log(pg)
    z = np.exp(z - z.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)


def log_kayip(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean())


def main() -> None:
    egitim = hazirla(oku().query("kume == 'egitim'")).egitim
    y = np.asarray(egitim.y)
    m = gm.maclar()
    mac = np.array([m[a] for a in egitim.kimlik])
    with np.load(gm.go.CIKTI / "cd_olasilik.npz") as d:
        if not np.array_equal(d["y"], y):
            raise SystemExit("DURDU: kayıtlı olasılıkların pozisyon sırası uyuşmuyor")
        ps = d["iskelet"]
        pg = np.mean([d[b] for b in gm.BLOKLAR], axis=0)
    secilen = np.full((gm.TEKRAR, len(y)), np.nan)
    birlesik = np.full_like(ps, np.nan)
    for r in range(gm.TEKRAR):
        for e, s in StratifiedGroupKFold(gm.KAT, shuffle=True, random_state=r).split(egitim.X, y, mac):
            w = min(AGIRLIKLAR, key=lambda a: log_kayip(birlestir(ps[r, e], pg[r, e], a), y[e]))
            birlesik[r, s] = birlestir(ps[r, s], pg[r, s], w)
            secilen[r, s] = w
    assert not np.isnan(birlesik).any(), "eksik ÇD tahmini"
    P = {"iskelet": ps, "agirlikli": birlesik, "(teshis) duz ortalama, 17 Ara": (ps + pg) / 2,
         "(teshis) yalniz goruntu": pg}
    t = cp.ozet(P, y, mac)
    degerler, sayilar = np.unique(secilen, return_counts=True)
    print(f"ölçüm {len(y)}, maç {len(set(mac))}\n{t.to_string(index=False)}")
    print("Seçilen w (pozisyon-tekrar sayısı):", dict(zip(degerler.round(1).tolist(), sayilar.tolist())))
    t.assign(w_ortalama=float(np.mean(secilen))).to_csv(TABLO_KOK / "iyilestirme_agirlikli.csv",
                                                         index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
