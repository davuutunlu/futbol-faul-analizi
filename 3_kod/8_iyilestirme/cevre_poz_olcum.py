"""Çevre duruş ölçüleri (18 Ara; ön kayıt HAFTA4_PLAN.md): ikili SEÇMEDEN faul bölgesindeki herkesten duruş ölçüsü.

Gerekçe: sistemin seçtiği faul ikilisi, kullanıcının 100 etiketli eğitim pozisyonunun yalnız 23'ünde doğru. Kartla güçlü
ilişkili faul türü (kayarak müdahale, yüksek ayak, dirsek, itme...) vücut duruşunda görünür; ama şimdiye kadar hep seçilen
ikiliden ölçüldü. Burada 075. karede ilk 3 aday ikilideki BÜTÜN oyuncular (en çok 6 kişi) ölçülür ve en uç değer alınır:
doğru oyuncu adayların içindeyse ikiliyi doğru seçmek gerekmez. Hazır ağ yok; kayıtlı iskeletler, CPU.

8 ölçü (ön kayıtta sabitlendi): en büyük gövde eğimi (0 dik, 90 yatay), en küçük boy/en oranı (yatay vücut), en yüksek ayak
(kalçaya göre / gövde boyu), en yüksek el (omuza göre), en açık kol (yatay), en alçak kalça (ayağa göre), bir oyuncunun
el/dirseği ile başka oyuncunun burnu arasındaki en küçük uzaklık (gövde boyuyla), aday kişi sayısı.

Düzenek goruntu_olcum.py'nin aynısı: eski 492 eğitim pozisyonu, 10 × 5 ÇD maça göre gruplu, LR C=10, ağırlık üssü 0,75;
kırmızı tahmin sayısı iskeletinkine eşitlenir. Doğrulama ve test açılmaz.

Çalıştırma (PowerShell, proje klasöründe; CPU, ~1 dk):
  %USERPROFILE%/futbol_veri/gpu_env/Scripts/python.exe 3_kod/8_iyilestirme/cevre_poz_olcum.py
Çıktı: 5_sonuclar/tablolar/iyilestirme_cevre_poz.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

KOD_KOK = Path(__file__).resolve().parents[1]
for klasor in ("5_karar", "8_iyilestirme", "ortak"):
    sys.path.insert(0, str(KOD_KOK / klasor))
import goruntu_olcum as gm  # noqa: E402
from veri_hazirla import SINIFLAR, TABLO_KOK, hazirla, oku  # noqa: E402
from yollar import VERI_KOK  # noqa: E402

POZ_KOK = VERI_KOK / "pozlar"
GORUNUR = 0.3
OMUZ, KALCA, BILEK, DIRSEK, AYAK, BURUN = (11, 12), (23, 24), (15, 16), (13, 14), (27, 28), 0
ADLAR = ["max_egim", "min_boy_en", "max_ayak_ust", "max_el_ust", "max_kol_acik", "min_kalca_alcak",
         "min_el_bas", "kisi_sayisi"]
TEKRAR, KAT, BOOTSTRAP, TOHUM = gm.TEKRAR, gm.KAT, gm.BOOTSTRAP, gm.TOHUM


# ---------------------------------------------------------------- ölçüler
def _nokta(p: np.ndarray, idx) -> np.ndarray | None:
    v = [p[i, :2] for i in idx if p[i, 2] > GORUNUR]
    return np.mean(v, 0) if v else None


def _gorunen(p: np.ndarray, idx) -> list[np.ndarray]:
    return [p[i, :2] for i in idx if p[i, 2] > GORUNUR]


def kisi_olculeri(p: np.ndarray) -> dict[str, float] | None:
    omuz, kalca = _nokta(p, OMUZ), _nokta(p, KALCA)
    if omuz is None or kalca is None:
        return None
    govde = max(float(np.linalg.norm(kalca - omuz)), 1.0)
    vis = p[p[:, 2] > GORUNUR, :2]
    ayak, el = _gorunen(p, AYAK), _gorunen(p, BILEK)
    return {
        "egim": float(np.degrees(np.arctan2(abs(kalca[0] - omuz[0]), kalca[1] - omuz[1]))),
        "boy_en": float((np.ptp(vis[:, 1]) + 1) / (np.ptp(vis[:, 0]) + 1)),
        "ayak_ust": max((kalca[1] - a[1]) / govde for a in ayak) if ayak else np.nan,
        "kalca_alcak": (max(a[1] for a in ayak) - kalca[1]) / govde if ayak else np.nan,
        "el_ust": max((omuz[1] - e[1]) / govde for e in el) if el else np.nan,
        "kol_acik": max(abs(e[0] - omuz[0]) / govde for e in el) if el else np.nan,
        "govde": govde,
    }


def _el_bas(pozlar: list[np.ndarray], olc: list[dict]) -> float:
    en_kucuk = np.nan
    for i, p in enumerate(pozlar):
        uclar = _gorunen(p, BILEK + DIRSEK)
        for j, q in enumerate(pozlar):
            if i == j or q[BURUN, 2] <= GORUNUR or not uclar:
                continue
            d = min(float(np.linalg.norm(u - q[BURUN, :2])) for u in uclar) / olc[i]["govde"]
            en_kucuk = d if np.isnan(en_kucuk) else min(en_kucuk, d)
    return en_kucuk


def pozisyon_olculeri(aid: str) -> dict[str, float]:
    with np.load(POZ_KOK / f"{aid}.npz") as d:
        pozlar, adaylar = d["pozlar"], d["adaylar"]
    kisiler = sorted({int(k) for k in adaylar.ravel()})
    secili = [(pozlar[k], o) for k in kisiler if (o := kisi_olculeri(pozlar[k])) is not None]
    sonuc = {a: np.nan for a in ADLAR} | {"kisi_sayisi": float(len(kisiler))}
    if not secili:
        return sonuc
    olc = [o for _, o in secili]
    uc = lambda ad, f: float(f([o[ad] for o in olc if not np.isnan(o[ad])])) \
        if any(not np.isnan(o[ad]) for o in olc) else np.nan  # noqa: E731
    sonuc.update(max_egim=uc("egim", max), min_boy_en=uc("boy_en", min), max_ayak_ust=uc("ayak_ust", max),
                 max_el_ust=uc("el_ust", max), max_kol_acik=uc("kol_acik", max),
                 min_kalca_alcak=uc("kalca_alcak", min), min_el_bas=_el_bas([p for p, _ in secili], olc))
    return sonuc


# ---------------------------------------------------------------- ölçüm
def _blok(C: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Eğitim katının ortancasıyla doldur, eğitim katının ortalama/std'siyle ölçekle (sızıntı yok)."""
    orta = np.nanmedian(C[e], 0)
    D = np.where(np.isnan(C), orta, C)
    s = D[e].std(0)
    return (D - D[e].mean(0)) / np.where(s > 0, s, 1)


def cd_olasiliklari(X: np.ndarray, y: np.ndarray, mac: np.ndarray, bloklar: dict) -> dict[str, np.ndarray]:
    P = {a: np.full((TEKRAR, len(y), 3), np.nan) for a in ["iskelet", *bloklar]}
    for r in range(TEKRAR):
        for e, s in StratifiedGroupKFold(KAT, shuffle=True, random_state=r).split(X, y, mac):
            w = gm.agirlik(y[e], y[e])
            P["iskelet"][r, s] = gm.lr(gm.LR_C).fit(X[e], y[e], sample_weight=w).predict_proba(X[s])
            for ad, C in bloklar.items():
                Z = np.hstack([X, _blok(C, e)])
                P[ad][r, s] = gm.lr(gm.LR_C).fit(Z[e], y[e], sample_weight=w).predict_proba(Z[s])
    return P


def ozet(P: dict[str, np.ndarray], y: np.ndarray, mac: np.ndarray) -> pd.DataFrame:
    taban = P["iskelet"].argmax(-1)
    adet = (taban == 2).sum(1)
    tah = {"iskelet": taban} | {a: gm.esit_kirmizi(p, adet) for a, p in P.items() if a != "iskelet"} \
        | {f"{a} (kirmizi esitlenmemis)": p.argmax(-1) for a, p in P.items() if a != "iskelet"}
    rng, adlar = np.random.default_rng(TOHUM), np.unique(mac)
    yerler = [np.flatnonzero(mac == m) for m in adlar]
    secim = [np.concatenate([yerler[i] for i in rng.integers(0, len(adlar), len(adlar))]) for _ in range(BOOTSTRAP)]
    satirlar = []
    for a, t in tah.items():
        dogru, tb = (t == y).mean(0), (taban == y).mean(0)
        alt, ust = np.percentile([(dogru - tb)[o].mean() for o in secim], [2.5, 97.5])
        satirlar.append({"sistem": a, "dogruluk": dogru.mean(), "fark_alt": alt, "fark_ust": ust,
                         "makro_f1": np.mean([f1_score(y, x, average="macro") for x in t]),
                         **{f"yakalama_{s}": (t[:, y == k] == k).mean() for k, s in enumerate(SINIFLAR)}})
    return pd.DataFrame(satirlar).round(4)


def tur_teshisi(X: np.ndarray, C: np.ndarray, tur: np.ndarray, mac: np.ndarray) -> dict[str, float]:
    """Faul türünü (8 sınıf) tahmin doğruluğu: yalnız şimdiki ölçüler / + çevre ölçüleri. Karar değil, teşhis."""
    sonuc = {"tur_en_sik": float((tur == pd.Series(tur).mode()[0]).mean())}
    for ad, ek in (("tur_iskelet", False), ("tur_cevre", True)):
        dogru = []
        for r in range(3):
            for e, s in StratifiedGroupKFold(KAT, shuffle=True, random_state=r).split(X, tur, mac):
                Z = np.hstack([X, _blok(C, e)]) if ek else X
                m = LogisticRegression(C=1.0, max_iter=3000).fit(Z[e], tur[e])
                dogru.append((m.predict(Z[s]) == tur[s]).mean())
        sonuc[ad] = float(np.mean(dogru))
    return sonuc


def main() -> None:
    egitim = hazirla(oku().query("kume == 'egitim'")).egitim
    m = gm.maclar()
    mac = np.array([m[a] for a in egitim.kimlik])
    C = pd.DataFrame([pozisyon_olculeri(a) for a in egitim.kimlik])[ADLAR].to_numpy(float)
    print("Eksik oranı:", dict(zip(ADLAR, np.isnan(C).mean(0).round(2))))
    sahte = np.random.default_rng(0).normal(size=C.shape)
    P = cd_olasiliklari(egitim.X, egitim.y, mac, {"cevre": C, "(kontrol) sahte": sahte})
    t = ozet(P, egitim.y, mac)
    A = json.loads((gm.go.VIDEO_KOK / "train" / "annotations.json").read_text(encoding="utf-8"))["Actions"]
    tur = np.array([A[a.split("_")[-1]]["Action class"] or "bos" for a in egitim.kimlik])
    teshis = tur_teshisi(egitim.X, C, tur, mac)
    print(f"ölçüm {len(egitim.y)}, maç {len(set(mac))}\n{t.to_string(index=False)}\nFaul türü teşhisi: {teshis}")
    t.assign(**{k: v for k, v in teshis.items()}).to_csv(TABLO_KOK / "iyilestirme_cevre_poz.csv",
                                                       index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
