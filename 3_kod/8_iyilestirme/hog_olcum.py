"""HOG denemesi, 2. adım (18 Ara; ön kayıt HAFTA4_PLAN.md): HOG faul türünü / kartı iskeletten iyi taşıyor mu?

1. kapı (faul türü, --kapi 1): her bakış (ikili, genis, tekrar) için ölçekleme -> PCA 64 (beyaz) -> LR, C eğitim katı içinde
   maça göre gruplu 3 katlı ÇD ile log-kayıptan; bakış olasılıkları ortalanır. Karşılaştırma: aynı havuzda iskelet
   ölçüleriyle LR (C=1) ve en sık tür. Kural: HOG doğruluğu >= 0,49 VE HOG - iskelet farkının %95 alt sınırı > 0.
2. kapı (kart, --kapi 2; yalnız 1. kapı tutarsa): iskelet ölçüleri + HOG'dan tahmin edilen faul türü olasılıkları.
   Eğitim katının olasılıkları iç ÇD'den (maça göre gruplu, 5 kat), ölçüm katınınki bütün eğitim katından. Gerçek tür
   etiketi karta asla verilmez. Kırmızı sayısı eşit. Kural: fark %95 alt sınırı > 0 VE kırmızı iskeletin altında değil.
Havuz: eski 492 + ek 927 eğitim pozisyonu; ölçüm yalnız eski 492'de, 10 x 5 ÇD maça göre gruplu (öteki ölçümlerle aynı
bölmeler); ek pozisyon, maçı ölçüm katında değilse eğitime girer. Doğrulama ve test açılmaz.

Çalıştırma (PowerShell, proje klasöründe; CPU):
  %USERPROFILE%/futbol_veri/gpu_env/Scripts/python.exe 3_kod/8_iyilestirme/hog_olcum.py --kapi 1
Çıktı: 5_sonuclar/tablolar/iyilestirme_hog_kapi1.csv / iyilestirme_hog_kapi2.csv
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
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

KOD_KOK = Path(__file__).resolve().parents[1]
for klasor in ("5_karar", "8_iyilestirme", "4_vucut_noktalari", "ortak"):
    sys.path.insert(0, str(KOD_KOK / klasor))
import cevre_poz_olcum as cp  # noqa: E402
import goruntu_olcum as gm  # noqa: E402
import hog_ozellikleri as ho  # noqa: E402
from veri_hazirla import TABLO_KOK, TEMAS, hazirla, oku  # noqa: E402

PCA_BOYUT, C_ADAYLARI, IC_KAT, ISKELET_TUR_C = 64, (1e-3, 1e-2, 1e-1, 1.0), 5, 1.0
KAPI1_ESIK = 0.49


# ---------------------------------------------------------------- veri
def havuz() -> tuple:
    egitim_tablo = oku().query("kume == 'egitim'").reset_index(drop=True)
    egitim = hazirla(egitim_tablo).egitim
    tum = ho.go.liste("egitim")["aksiyon_id"].tolist()
    if tum[:len(egitim.kimlik)] != egitim.kimlik:
        raise SystemExit("DURDU: pozisyon sırası uyuşmuyor")
    eksik = [a for a in tum if not (ho.CIKTI / f"{a.replace('/', '_')}.npz").exists()]
    if eksik:
        raise SystemExit(f"DURDU: {len(eksik)} pozisyonun HOG'u yok; önce hog_ozellikleri.py")
    H = {b: np.full((len(tum), ho.HOG.getDescriptorSize()), np.nan, np.float32) for b in ho.BAKISLAR}
    for i, a in enumerate(tum):
        with np.load(ho.CIKTI / f"{a.replace('/', '_')}.npz") as d:
            for b in ho.BAKISLAR:
                if b in d.files:
                    H[b][i] = d[b]
    A = json.loads((ho.go.VIDEO_KOK / "train" / "annotations.json").read_text(encoding="utf-8"))["Actions"]
    tur_ad = np.array([A[a.split("_")[-1]]["Action class"] or "bos" for a in tum])
    siniflar = sorted(set(tur_ad))
    tur = np.array([siniflar.index(t) for t in tur_ad])
    m = gm.maclar()
    mac_tum = np.array([m[a] for a in tum])
    # İskelet ölçüleri: ek pozisyonlar eski eğitimin ortancası ve ölçeğiyle (ek_egitim_olcum ile aynı yol)
    ek = pd.DataFrame([r for r in ho.go.ev.kayitlar().values() if r["durum"] == "tamam"])
    ek = ek[ek[["min_mesafe_boy"] + TEMAS].notna().all(axis=1)]
    Xek = hazirla(pd.concat([egitim_tablo, ek.assign(kume="dogrulama")], ignore_index=True)).dogrulama.X
    S = np.full((len(tum), egitim.X.shape[1]), np.nan)
    S[:len(egitim.kimlik)] = egitim.X
    yer = {a: i for i, a in enumerate(tum)}
    for a, x in zip(ek["aksiyon_id"], Xek):
        S[yer[a]] = x
    print(f"havuz {len(tum)}, faul türleri {dict(zip(siniflar, np.bincount(tur).tolist()))}")
    print("eksik bakış:", {b: int(np.isnan(H[b][:, 0]).sum()) for b in H}, " iskeletsiz:", int(np.isnan(S[:, 0]).sum()))
    return egitim, H, S, tur, len(siniflar), mac_tum


# ---------------------------------------------------------------- faul türü modelleri
def _tam(model, X: np.ndarray, k: int) -> np.ndarray:
    p = np.zeros((len(X), k))
    p[:, model.classes_] = model.predict_proba(X)
    return p


def hog_tur(Xe, te, ge, Xs, k) -> np.ndarray:
    """Bir bakış: PCA 64 + LR, C iç ÇD'de log-kayıptan. Bakışı olmayan ölçüm satırı NaN döner."""
    var_e, var_s = ~np.isnan(Xe[:, 0]), ~np.isnan(Xs[:, 0])
    Xe, te, ge = Xe[var_e], te[var_e], ge[var_e]
    olcek = StandardScaler().fit(Xe)
    pca = PCA(min(PCA_BOYUT, len(Xe) - 1), whiten=True, svd_solver="randomized", random_state=0).fit(olcek.transform(Xe))
    Z = pca.transform(olcek.transform(Xe))
    kayip = np.zeros(len(C_ADAYLARI))
    for a, b in StratifiedGroupKFold(3, shuffle=True, random_state=0).split(Z, te, ge):
        for i, C in enumerate(C_ADAYLARI):
            p = _tam(LogisticRegression(C=C, max_iter=3000).fit(Z[a], te[a]), Z[b], k)
            kayip[i] -= np.log(p[np.arange(len(b)), te[b]] + 1e-9).sum()
    model = LogisticRegression(C=C_ADAYLARI[int(kayip.argmin())], max_iter=3000).fit(Z, te)
    p = np.full((len(Xs), k), np.nan)
    if var_s.any():
        p[var_s] = _tam(model, pca.transform(olcek.transform(Xs[var_s])), k)
    return p


def hog_tur_ortalama(H, egitim_yer, olcum_yer, tur, mac_tum, k) -> np.ndarray:
    P = [hog_tur(H[b][egitim_yer], tur[egitim_yer], mac_tum[egitim_yer], H[b][olcum_yer], k) for b in ho.BAKISLAR]
    p = np.nanmean(P, axis=0)
    return np.where(np.isnan(p), 1.0 / k, p)


def iskelet_tur(S, egitim_yer, olcum_yer, tur, k) -> np.ndarray:
    e = egitim_yer[~np.isnan(S[egitim_yer, 0])]
    return _tam(LogisticRegression(C=ISKELET_TUR_C, max_iter=3000).fit(S[e], tur[e]), S[olcum_yer], k)


# ---------------------------------------------------------------- kapılar
def _bolmeler(egitim, y, mac):
    for r in range(gm.TEKRAR):
        for e, s in StratifiedGroupKFold(gm.KAT, shuffle=True, random_state=r).split(egitim.X, y, mac):
            yield r, e, s


def _esli_alt_ust(dogru_a: np.ndarray, dogru_b: np.ndarray, mac: np.ndarray) -> tuple[float, float]:
    """Maç bazında bootstrap; b - a doğruluk farkı (tekrarlar üzerinden ortalama) için %95 aralık."""
    rng, adlar = np.random.default_rng(gm.TOHUM), np.unique(mac)
    yerler = [np.flatnonzero(mac == m) for m in adlar]
    fark = (dogru_b - dogru_a).mean(0)
    ornek = [fark[np.concatenate([yerler[i] for i in rng.integers(0, len(adlar), len(adlar))])].mean()
             for _ in range(gm.BOOTSTRAP)]
    return tuple(np.percentile(ornek, [2.5, 97.5]))


def kapi1(egitim, H, S, tur, k, mac_tum) -> None:
    n = len(egitim.kimlik)
    y, mac = np.asarray(egitim.y), mac_tum[:n]
    tah = {a: np.full((gm.TEKRAR, n), -1) for a in ("en_sik", "iskelet", "hog", *ho.BAKISLAR)}
    for r, e, s in _bolmeler(egitim, y, mac):
        eg = np.flatnonzero(~np.isin(mac_tum, mac[s]))
        tah["en_sik"][r, s] = np.bincount(tur[eg], minlength=k).argmax()
        tah["iskelet"][r, s] = iskelet_tur(S, eg, s, tur, k).argmax(1)
        P = {b: hog_tur(H[b][eg], tur[eg], mac_tum[eg], H[b][s], k) for b in ho.BAKISLAR}
        ort = np.nanmean(list(P.values()), axis=0)
        tah["hog"][r, s] = np.where(np.isnan(ort), 1.0 / k, ort).argmax(1)
        for b, p in P.items():
            tah[b][r, s] = np.where(np.isnan(p), 1.0 / k, p).argmax(1)
        print(f"  tekrar {r + 1}/{gm.TEKRAR}, bir kat bitti", flush=True)
    t = tur[:n]
    dogru = {a: (p == t).astype(float) for a, p in tah.items()}
    satirlar = []
    for a, d in dogru.items():
        alt, ust = _esli_alt_ust(dogru["iskelet"], d, mac)
        satirlar.append({"sistem": a if a in ("en_sik", "iskelet", "hog") else f"(teshis) hog_{a}",
                         "tur_dogruluk": d.mean(), "iskelete_fark_alt": alt, "iskelete_fark_ust": ust})
    tablo = pd.DataFrame(satirlar).round(4)
    print(tablo.to_string(index=False))
    h = tablo.set_index("sistem").loc["hog"]
    gecti = h["tur_dogruluk"] >= KAPI1_ESIK and h["iskelete_fark_alt"] > 0
    print(f"1. KAPI: {'TUTTU' if gecti else 'TUTMADI'} (doğruluk {h['tur_dogruluk']:.3f} >= {KAPI1_ESIK}, "
          f"alt sınır {h['iskelete_fark_alt']:+.4f} > 0)")
    tablo.assign(kapi1_tuttu=gecti).to_csv(TABLO_KOK / "iyilestirme_hog_kapi1.csv", index=False, encoding="utf-8")


def kapi2(egitim, H, S, tur, k, mac_tum) -> None:
    sonuc = pd.read_csv(TABLO_KOK / "iyilestirme_hog_kapi1.csv")
    if not bool(sonuc["kapi1_tuttu"].iloc[0]):
        raise SystemExit("DURDU: 1. kapı tutmadı; ön kayda göre 2. kapıya geçilmez")
    n = len(egitim.kimlik)
    y, mac = np.asarray(egitim.y), mac_tum[:n]
    P = {a: np.full((gm.TEKRAR, n, 3), np.nan) for a in ("iskelet", "hog_tur")}
    for r, e, s in _bolmeler(egitim, y, mac):
        w = gm.agirlik(y[e], y[e])
        P["iskelet"][r, s] = gm.lr(gm.LR_C).fit(egitim.X[e], y[e], sample_weight=w).predict_proba(egitim.X[s])
        eg = np.flatnonzero(~np.isin(mac_tum, mac[s]))
        Ks = hog_tur_ortalama(H, eg, s, tur, mac_tum, k)
        Ke = np.full((len(e), k), np.nan)
        konum = {p: i for i, p in enumerate(e)}
        for ia, ib in StratifiedGroupKFold(IC_KAT, shuffle=True, random_state=r).split(eg, tur[eg], mac_tum[eg]):
            hedef = np.array([p for p in eg[ib] if p in konum])
            if len(hedef):
                Ke[[konum[p] for p in hedef]] = hog_tur_ortalama(H, eg[ia], hedef, tur, mac_tum, k)
        assert not np.isnan(Ke).any(), "iç ÇD tahmini eksik"
        o, sd = Ke.mean(0), np.where(Ke.std(0) > 0, Ke.std(0), 1)
        Ze, Zs = np.hstack([egitim.X[e], (Ke - o) / sd]), np.hstack([egitim.X[s], (Ks - o) / sd])
        P["hog_tur"][r, s] = gm.lr(gm.LR_C).fit(Ze, y[e], sample_weight=w).predict_proba(Zs)
        print(f"  tekrar {r + 1}, kat tamam", flush=True)
    t = cp.ozet(P, y, mac)
    print(t.to_string(index=False))
    t.to_csv(TABLO_KOK / "iyilestirme_hog_kapi2.csv", index=False, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kapi", type=int, choices=(1, 2), required=True)
    args = ap.parse_args()
    veri = havuz()
    (kapi1 if args.kapi == 1 else kapi2)(*veri)


if __name__ == "__main__":
    main()
