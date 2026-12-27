"""Hakem kavramları, 2. adım (18 Ara; ön kayıt HAFTA4_PLAN.md): kavramları iskeletten tahmin edip kart modeline vermek.

1. adımda GERÇEK kavram etiketleri kartı 0,449 -> 0,486 taşıdı. Burada kavramlar iskelet ölçülerinden tahmin edilir:
  vücut bölgesi (alt / kol / omuz), try to play (evet / hayır), touch ball (evet+belki / hayır), multiple fouls (evet / hayır).
Kavram modelleri: LR C=1, ağırlıksız, yalnız boş olmayan etiketlerle. Sızıntı yok: dış katın test pozisyonları bütün
eğitim katında eğitilen modelden, eğitim katı ise kat içi 5 katlı maça göre gruplu ÇD'den (OOF) olasılık alır.
Kart modeli: iskelet + kavram olasılıkları; düzenek cevre_poz_olcum.py ile aynı (kırmızı sayısı eşit). Test açılmaz.

Çalıştırma (PowerShell, proje klasöründe; CPU, birkaç dk):
  %USERPROFILE%/futbol_veri/gpu_env/Scripts/python.exe 3_kod/8_iyilestirme/kavram_tahmin.py
Çıktı: 5_sonuclar/tablolar/iyilestirme_kavram_tahmin.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

KOD_KOK = Path(__file__).resolve().parents[1]
for klasor in ("5_karar", "8_iyilestirme", "ortak"):
    sys.path.insert(0, str(KOD_KOK / klasor))
import cevre_poz_olcum as cp  # noqa: E402
import goruntu_olcum as gm  # noqa: E402
from kavram_oracle import vucut_bolgesi  # noqa: E402
from veri_hazirla import TABLO_KOK, hazirla, oku  # noqa: E402

IC_KAT, KAVRAM_C = 5, 1.0


def hedefler(kayit: list[dict]) -> dict[str, np.ndarray]:
    """Her kavram için tamsayı hedef; -1 = boş (kavram modeli eğitiminde kullanılmaz)."""
    vb = {"alt": 0, "kol": 1, "omuz": 2}
    evet_hayir = lambda v, evet: -1 if v == "" else int(v in evet)  # noqa: E731
    return {
        "vucut_bolgesi": np.array([vb.get(vucut_bolgesi(a), -1) for a in kayit]),
        "try_to_play": np.array([evet_hayir(a["Try to play"], {"Yes"}) for a in kayit]),
        "touch_ball": np.array([evet_hayir(a["Touch ball"], {"Yes", "Maybe"}) for a in kayit]),
        "multiple_fouls": np.array([evet_hayir(a["Multiple fouls"], {"Yes"}) for a in kayit]),
    }


def _kavram_model(X: np.ndarray, h: np.ndarray):
    var = h >= 0
    olcek = StandardScaler().fit(X[var])
    model = LogisticRegression(C=KAVRAM_C, max_iter=3000).fit(olcek.transform(X[var]), h[var])
    return lambda Z: model.predict_proba(olcek.transform(Z)) if len(model.classes_) > 2 \
        else model.predict_proba(olcek.transform(Z))[:, 1:]


def kavram_olasiliklari(X, H, mac, e, s, tohum) -> tuple[np.ndarray, np.ndarray]:
    """Eğitim katı için iç OOF, test katı için bütün eğitim katından modelle olasılıklar."""
    Pe, Ps = [], []
    for h in H.values():
        ps = _kavram_model(X[e], h[e])(X[s])
        pe = np.zeros((len(e), ps.shape[1]))
        for ie, is_ in StratifiedGroupKFold(IC_KAT, shuffle=True, random_state=tohum).split(X[e], h[e], mac[e]):
            pe[is_] = _kavram_model(X[e][ie], h[e][ie])(X[e][is_])
        Pe.append(pe)
        Ps.append(ps)
    return np.hstack(Pe), np.hstack(Ps)


def cd(X, y, mac, H) -> tuple[dict[str, np.ndarray], dict[str, list[float]]]:
    P = {a: np.full((gm.TEKRAR, len(y), 3), np.nan) for a in ("iskelet", "kavram_tahmin")}
    kavram_dogru = {k: [] for k in H}
    for r in range(gm.TEKRAR):
        for e, s in StratifiedGroupKFold(gm.KAT, shuffle=True, random_state=r).split(X, y, mac):
            w = gm.agirlik(y[e], y[e])
            P["iskelet"][r, s] = gm.lr(gm.LR_C).fit(X[e], y[e], sample_weight=w).predict_proba(X[s])
            Ke, Ks = kavram_olasiliklari(X, H, mac, e, s, r)
            o = Ke.mean(0), np.where(Ke.std(0) > 0, Ke.std(0), 1)
            Ze, Zs = np.hstack([X[e], (Ke - o[0]) / o[1]]), np.hstack([X[s], (Ks - o[0]) / o[1]])
            P["kavram_tahmin"][r, s] = gm.lr(gm.LR_C).fit(Ze, y[e], sample_weight=w).predict_proba(Zs)
            for k, h in H.items():
                var = h[s] >= 0
                pred = _kavram_model(X[e], h[e])(X[s][var])
                tah = pred.argmax(1) if pred.shape[1] > 1 else (pred[:, 0] > 0.5).astype(int)
                kavram_dogru[k].append(float((tah == h[s][var]).mean()))
    assert not any(np.isnan(p).any() for p in P.values()), "eksik ÇD tahmini"
    return P, kavram_dogru


def main() -> None:
    egitim = hazirla(oku().query("kume == 'egitim'")).egitim
    m = gm.maclar()
    mac = np.array([m[a] for a in egitim.kimlik])
    y = np.asarray(egitim.y)
    A = json.loads((gm.go.VIDEO_KOK / "train" / "annotations.json").read_text(encoding="utf-8"))["Actions"]
    H = hedefler([A[k.split("_")[-1]] for k in egitim.kimlik])
    P, kd = cd(egitim.X, y, mac, H)
    t = cp.ozet(P, y, mac)
    print(f"ölçüm {len(y)}, maç {len(set(mac))}\n{t.to_string(index=False)}")
    for k, h in H.items():
        h = h[h >= 0]
        print(f"kavram {k}: n={len(h)}, tahmin doğruluğu {np.mean(kd[k]):.3f}, en sık sınıf {np.bincount(h).max() / len(h):.3f}")
    t.assign(**{f"kavram_dogruluk_{k}": np.mean(v) for k, v in kd.items()}).to_csv(
        TABLO_KOK / "iyilestirme_kavram_tahmin.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
