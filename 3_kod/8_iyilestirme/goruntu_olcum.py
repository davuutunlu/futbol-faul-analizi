"""Görüntü ağı denemesi, 2. adım (17 Ara): görüntü öznitelikleri kart kararını iyileştiriyor mu? (ön kayıt: HAFTA4_PLAN.md)

Yalnız eğitim kümesi, 10 × 5 katlı çapraz doğrulama; ölçüm yalnız ESKİ 492 pozisyonda. Aynı MAÇTAN pozisyonlar eğitim ve
ölçüm katına birlikte düşmez (ağ stadı/formayı ezberlemesin); ek pozisyonlar yalnız eğitime girer, maçı ölçümdeyse atılır.
  iskelet  : şimdiki ölçüler, LR C=10, ağırlık üssü 0,75, eski eğitim (taban)
  goruntu  : 6 öznitelik bloğunun (2 ağ × 3 bakış) LR olasılık ortalaması, eski + ek eğitim
  birlesik : iskelet ile goruntu olasılıklarının ortalaması (ANA ADAY)
Görüntülü sistemler iskeletle aynı sayıda kırmızı söyler (esit_kirmizi): daha az kırmızı diyerek doğruluk artamaz.
Bloklar: ölçekleme + PCA 64 + LR; C iç çapraz doğrulamayla {0,001 … 1}. Sınıf toplam ağırlıkları eski eğitimdeki oranda tutulur.

Çalıştırma (PowerShell, proje klasöründe; CPU):
  %USERPROFILE%/futbol_veri/gpu_env/Scripts/python.exe 3_kod/8_iyilestirme/goruntu_olcum.py
  ... --sahte   (kod kontrolü: öznitelikler rastgele; artış ÇIKMAMALI)
Çıktı: 5_sonuclar/tablolar/iyilestirme_goruntu.csv (özet); olasılıklar futbol_veri/goruntu_oz/cd_olasilik.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

KOD_KOK = Path(__file__).resolve().parents[1]
for klasor in ("5_karar", "8_iyilestirme"):
    sys.path.insert(0, str(KOD_KOK / klasor))
import goruntu_ozellikleri as go  # noqa: E402
from veri_hazirla import SINIFLAR, TABLO_KOK, hazirla, oku  # noqa: E402

BLOKLAR = [f"{a}_{b}" for a in ("mvit", "dino") for b in ("ikili", "genis", "tekrar")]
US, LR_C, C_ADAYLARI, PCA_BOYUT = 0.75, 10, (1e-3, 1e-2, 1e-1, 1.0), 64
TEKRAR, KAT, BOOTSTRAP, TOHUM = 10, 5, 2000, 209


def maclar() -> dict[str, str]:
    A = json.loads((go.VIDEO_KOK / "train" / "annotations.json").read_text(encoding="utf-8"))["Actions"]
    return {f"train/action_{k}": a["UrlLocal"] for k, a in A.items()}


def blok_tablosu(kimlik: list[str]) -> dict[str, np.ndarray]:
    """Tekrarı olmayan pozisyonda tekrar bloğu NaN satırdır; o blok o pozisyonda oy vermez."""
    tablo = {b: np.full((len(kimlik), 768), np.nan, np.float32) for b in BLOKLAR}
    for i, aid in enumerate(kimlik):
        with np.load(go.CIKTI / f"{aid.replace('/', '_')}.npz") as d:
            for b in BLOKLAR:
                if b in d.files:
                    tablo[b][i] = d[b].mean(0)
    return tablo


def agirlik(y: np.ndarray, y_eski: np.ndarray) -> np.ndarray:
    """Sınıfların toplam ağırlığı eski eğitimdekiyle (üs 0,75) aynı oranda; ortalama 1."""
    n = np.bincount(y_eski, minlength=3)
    toplam = (len(y_eski) / (3 * n)) ** US * n
    w = (toplam / np.maximum(np.bincount(y, minlength=3), 1))[y]
    return w / w.mean()


def lr(C: float) -> LogisticRegression:
    return LogisticRegression(C=C, max_iter=3000)


def blok_olasilik(Xe, ye, ge, y_eski, Xs) -> np.ndarray:
    """Bir blok: C, eğitim içinde maça göre 3 katta log-kayıpla seçilir."""
    var_e, var_s = ~np.isnan(Xe[:, 0]), ~np.isnan(Xs[:, 0])
    Xe, ye, ge = Xe[var_e], ye[var_e], ge[var_e]
    olcek = StandardScaler().fit(Xe)
    pca = PCA(min(PCA_BOYUT, len(Xe) - 1), whiten=True, random_state=0).fit(olcek.transform(Xe))
    donustur = lambda X: pca.transform(olcek.transform(X))  # noqa: E731
    Z, w = donustur(Xe), agirlik(ye, y_eski)
    kayip = np.zeros(len(C_ADAYLARI))
    for a, b in StratifiedGroupKFold(3, shuffle=True, random_state=0).split(Z, ye, ge):
        for k, C in enumerate(C_ADAYLARI):
            p = lr(C).fit(Z[a], ye[a], sample_weight=w[a]).predict_proba(Z[b])
            kayip[k] -= (w[b] * np.log(p[np.arange(len(b)), ye[b]] + 1e-9)).sum()
    p = np.full((len(Xs), 3), np.nan)
    p[var_s] = lr(C_ADAYLARI[int(kayip.argmin())]).fit(Z, ye, sample_weight=w).predict_proba(donustur(Xs[var_s]))
    return p


def cd_olasiliklari(X, y, mac, B, y_tum, mac_tum) -> dict[str, np.ndarray]:
    n, adlar = len(y), ["iskelet", *BLOKLAR]
    P = {a: np.full((TEKRAR, n, 3), np.nan) for a in adlar}
    for r in range(TEKRAR):
        for e, s in StratifiedGroupKFold(KAT, shuffle=True, random_state=r).split(X, y, mac):
            w = agirlik(y[e], y[e])
            P["iskelet"][r, s] = lr(LR_C).fit(X[e], y[e], sample_weight=w).predict_proba(X[s])
            eg = np.flatnonzero(~np.isin(mac_tum, mac[s]))      # eski eğitim katı + maçı ölçümde olmayan ek
            for b in BLOKLAR:
                P[b][r, s] = blok_olasilik(B[b][eg], y_tum[eg], mac_tum[eg], y[e], B[b][s])
        print(f"  tekrar {r + 1}/{TEKRAR}", flush=True)
    return P


def sistemler(P: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    ort = lambda adlar: np.nanmean([P[a] for a in adlar], axis=0)  # noqa: E731
    S = {"iskelet": P["iskelet"], "goruntu": ort(BLOKLAR)}
    S["birlesik"] = (S["iskelet"] + S["goruntu"]) / 2
    S.update({"(teshis) yalniz video agi": ort(BLOKLAR[:3]), "(teshis) yalniz resim agi": ort(BLOKLAR[3:])})
    S.update({f"(teshis) {b}": np.where(np.isnan(P[b]), P["iskelet"], P[b]) for b in BLOKLAR})
    return S


def esit_kirmizi(p: np.ndarray, adetler: np.ndarray) -> np.ndarray:
    """Her karıştırmada kırmızı tahmin sayısı iskeletinkine eşitlenir (kırmızı olasılığı tek katsayıyla çarpılır; etiket
    kullanılmaz). Sahte veri kontrolü gösterdi ki ortalama almak kırmızıyı azaltıp doğruluğu yapay artırıyor."""
    t = p[..., :2].argmax(-1)
    for r, adet in enumerate(adetler):
        oran = p[r, :, 2] / p[r, :, :2].max(-1)
        t[r, np.argsort(-oran)[:adet]] = 2
    return t


def ozet(S: dict[str, np.ndarray], y: np.ndarray, mac: np.ndarray) -> pd.DataFrame:
    tah = {a: p.argmax(-1) for a, p in S.items()}
    adetler = (tah["iskelet"] == 2).sum(1)
    tah = {"iskelet": tah["iskelet"], **{a: esit_kirmizi(S[a], adetler) for a in S if a != "iskelet"},
           "birlesik (kirmizi esitlenmemis)": tah["birlesik"]}
    rng, adlar = np.random.default_rng(TOHUM), np.unique(mac)
    yerler = [np.flatnonzero(mac == m) for m in adlar]
    secimler = [np.concatenate([yerler[i] for i in rng.integers(0, len(adlar), len(adlar))]) for _ in range(BOOTSTRAP)]
    satirlar = []
    for a, t in tah.items():
        dogru, taban = (t == y).mean(0), (tah["iskelet"] == y).mean(0)
        alt, ust = np.percentile([(dogru - taban)[o].mean() for o in secimler], [2.5, 97.5])
        satirlar.append({"sistem": a, "dogruluk": dogru.mean(), "fark_alt": alt, "fark_ust": ust,
                         "makro_f1": np.mean([f1_score(y, x, average="macro") for x in t]),
                         **{f"yakalama_{s}": (t[:, y == k] == k).mean() for k, s in enumerate(SINIFLAR)},
                         "iyi_tekrar": int(((t == y).mean(1) > (tah["iskelet"] == y).mean(1)).sum())})
    return pd.DataFrame(satirlar).round(4)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sahte", action="store_true")
    args = ap.parse_args()
    egitim = hazirla(oku().query("kume == 'egitim'")).egitim
    tum = go.liste("egitim")["aksiyon_id"].tolist()
    if tum[:len(egitim.kimlik)] != egitim.kimlik:
        raise SystemExit("DURDU: pozisyon sırası uyuşmuyor")
    kart = {a: r["kart"] for a, r in go.ev.kayitlar().items()}
    y = egitim.y
    y_tum = np.concatenate([y, [SINIFLAR.index(kart[a]) for a in tum[len(y):]]])
    m = maclar()
    mac_tum = np.array([m[a] for a in tum])
    if args.sahte:
        rng = np.random.default_rng(0)
        B = {b: rng.normal(size=(len(tum), 768)).astype(np.float32) for b in BLOKLAR}
    else:
        B = blok_tablosu(tum)
    P = cd_olasiliklari(egitim.X, y, mac_tum[:len(y)], B, y_tum, mac_tum)
    t = ozet(sistemler(P), y, mac_tum[:len(y)])
    print(f"ölçüm {len(y)}, eğitim havuzu {len(tum)}, maç {len(set(mac_tum))}\n{t.to_string(index=False)}")
    if not args.sahte:
        t.to_csv(TABLO_KOK / "iyilestirme_goruntu.csv", index=False, encoding="utf-8")
        np.savez_compressed(go.CIKTI / "cd_olasilik.npz", y=y, **P)


if __name__ == "__main__":
    main()
