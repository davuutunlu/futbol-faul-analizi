"""4. hafta, 5. gün: test kümesinde BİR KEZ ölçüm.

Test kümesine bakmadan ÖNCE sabitlenen kararlar (sonuçlar görüldükten sonra değiştirilmez):
  Yöntemler (hepsi yalnız EĞİTİM kümesiyle kurulur, test hiçbir seçimde kullanılmaz):
    1. Uzman kural K+B+S (baş=sarı): eşikler önceden yazılmış, seçim yok (2. gün). Ana kural yöntemi.
    2. Uydurulan kural B+S (baş=kırmızı): 2. günde doğrulamada en iyi çıkan varyant; eşikler eğitimde aranır.
    3. Lojistik regresyon (C=10, sınıf ağırlıklı): 3. günde eğitimde ÇD ile seçilen model; eğitimde eğitilir.
       (Eğitim + doğrulama ile yeniden eğitilmez: doğrulanan model neyse test edilen de o.)
    Taban çizgileri: "hep kart yok" ve sınıf oranlı rastgele (eğitim oranları, 5000 tekrarın ortalaması).
  Ölçüler: makro F1 (ana), dengeli doğruluk (ana), düz doğruluk, sınıf F1, karışıklık matrisi.
  Belirsizlik: 5000 bootstrap (test pozisyonları yerine koyarak yeniden örneklenir), yüzdelik %95 aralık.
    LR − uzman kural farkı için EŞLİ bootstrap (aynı örneklemde iki yöntem).
  Şans testi: test etiketleri 5000 kez karıştırılır, tahminler sabit; p = karıştırılmış makro F1 ≥ gerçek.
    Seçim yok (yöntemler testten önce belirlendi), bu yüzden tek başına p.

Girdi: veri_hazirla.hazirla(), kural_karar fonksiyonları.
Çıktılar:
  5_sonuclar/tablolar/test_sonuclari.csv     (yöntem başına ölçüler, %95 aralıklar, p)
  5_sonuclar/tablolar/test_tahminleri.csv    (pozisyon başına gerçek ve tahminler: 6. gün hata analizi için)
  5_sonuclar/grafikler/test_karisiklik.png
Çalıştırma (PowerShell, proje klasöründe; ~1 dk):
  python 3_kod/5_karar/test_olc.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kural_karar import (KIRMIZI, SARI, esik_ara, kural_tahmin, makro_f1,  # noqa: E402
                         uzman_esikler)
from veri_hazirla import GRAFIK_KOK, SINIF_ADI, SINIFLAR, TABLO_KOK, hazirla  # noqa: E402

LR_C = 10.0
BOOTSTRAP_TEKRAR = 5000
PERMUTASYON_TEKRAR = 5000
RASTGELE_TEKRAR = 5000
TOHUM = 0
UZMAN = "Uzman kural K+B+S"
UYDURULAN = "Uydurulan kural B+S (baş=kırmızı)"
LR = "Lojistik regresyon (C=10)"


def olcumler(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    f1 = f1_score(y, p, average=None, labels=[0, 1, 2], zero_division=0)
    return {"makro_f1": float(f1.mean()), "dengeli_dogruluk": balanced_accuracy_score(y, p),
            "dogruluk": accuracy_score(y, p), **{f"f1_{s}": v for s, v in zip(SINIFLAR, f1)}}


def bootstrap_araliklari(y: np.ndarray, tahminler: dict[str, np.ndarray],
                         rng: np.random.Generator) -> tuple[dict[str, dict[str, tuple[float, float]]], np.ndarray]:
    """Her yöntem için makro F1 / dengeli doğruluk / doğruluk %95 aralığı + eşli LR − uzman makro F1 farkları."""
    n = len(y)
    kayit = {ad: {"makro_f1": [], "dengeli_dogruluk": [], "dogruluk": []} for ad in tahminler}
    fark = []
    for _ in range(BOOTSTRAP_TEKRAR):
        i = rng.integers(0, n, n)
        for ad, p in tahminler.items():
            kayit[ad]["makro_f1"].append(makro_f1(y[i], p[i]))
            kayit[ad]["dengeli_dogruluk"].append(_dengeli(y[i], p[i]))
            kayit[ad]["dogruluk"].append(float(np.mean(y[i] == p[i])))
        fark.append(kayit[LR]["makro_f1"][-1] - kayit[UZMAN]["makro_f1"][-1])
    aralik = {ad: {k: tuple(np.percentile(v, [2.5, 97.5])) for k, v in olc.items()} for ad, olc in kayit.items()}
    return aralik, np.array(fark)


def _dengeli(y: np.ndarray, p: np.ndarray) -> float:
    """Örneklemde bulunan sınıfların duyarlılık ortalaması (bootstrap'ta bir sınıf eksik kalabilir)."""
    return float(np.mean([np.mean(p[y == c] == c) for c in np.unique(y)]))


def permutasyon_p(y: np.ndarray, p: np.ndarray, rng: np.random.Generator) -> float:
    gercek = makro_f1(y, p)
    say = sum(makro_f1(rng.permutation(y), p) >= gercek for _ in range(PERMUTASYON_TEKRAR))
    return (say + 1) / (PERMUTASYON_TEKRAR + 1)


def rastgele_taban(y_egitim: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> dict[str, float]:
    oran = np.bincount(y_egitim, minlength=3) / len(y_egitim)
    tekrar = [olcumler(y, rng.choice(3, len(y), p=oran)) for _ in range(RASTGELE_TEKRAR)]
    tablo = pd.DataFrame(tekrar)
    return {**tablo.mean().to_dict(), "makro_f1_std": tablo["makro_f1"].std()}


def tahmin_et(veri) -> tuple[dict[str, np.ndarray], dict]:
    ham = veri.ham
    egitim, test = ham[ham["kume"] == "egitim"], ham[ham["kume"] == "test"]
    if test["aksiyon_id"].tolist() != veri.test.kimlik:
        raise ValueError("ham tablo ile hazirla() test sırası farklı")
    y_eg = egitim["kart"].map(SINIFLAR.index).to_numpy()
    uzman_esik = uzman_esikler(egitim)
    uydurulan_esik, _ = esik_ara(egitim, y_eg, frozenset({"B", "S"}), KIRMIZI)
    lr = LogisticRegression(C=LR_C, class_weight="balanced", max_iter=5000).fit(veri.egitim.X, veri.egitim.y)
    tahminler = {
        UZMAN: kural_tahmin(test, frozenset({"K", "B", "S"}), SARI, uzman_esik),
        UYDURULAN: kural_tahmin(test, frozenset({"B", "S"}), KIRMIZI, uydurulan_esik),
        LR: lr.predict(veri.test.X),
    }
    return tahminler, {"uzman": uzman_esik, "uydurulan": uydurulan_esik}


def karisiklik_grafigi(y: np.ndarray, tahminler: dict[str, np.ndarray], yol: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, eksenler = plt.subplots(1, len(tahminler), figsize=(5.2 * len(tahminler), 4.6))
    etiket = [SINIF_ADI[s] for s in SINIFLAR]
    for eksen, (ad, p) in zip(eksenler, tahminler.items()):
        km = confusion_matrix(y, p, labels=[0, 1, 2])
        eksen.imshow(km, cmap="Blues", vmin=0, vmax=max(km.max(), 1))
        for i in range(3):
            for j in range(3):
                renk = "white" if km[i, j] > km.max() * 0.6 else "#191919"
                eksen.text(j, i, km[i, j], ha="center", va="center", color=renk, fontsize=12)
        eksen.set_xticks(range(3), etiket)
        eksen.set_yticks(range(3), etiket)
        eksen.set_xlabel("Tahmin")
        eksen.set_ylabel("Uzman hakem etiketi")
        eksen.set_title(f"{ad}\nmakro F1 {makro_f1(y, p):.3f}", fontsize=10)
    fig.suptitle(f"Test kümesi (n={len(y)}, planlı ölçüm): karışıklık matrisleri", fontsize=12)
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def main() -> None:
    veri = hazirla()
    y = veri.test.y
    rng = np.random.default_rng(TOHUM)
    tahminler, esikler = tahmin_et(veri)

    aralik, fark = bootstrap_araliklari(y, tahminler, rng)
    satirlar = []
    for ad, p in tahminler.items():
        satir = {"yontem": ad, **olcumler(y, p)}
        for k, (alt, ust) in aralik[ad].items():
            satir[f"{k}_alt"], satir[f"{k}_ust"] = alt, ust
        satir["p_permutasyon"] = permutasyon_p(y, p, rng)
        satirlar.append(satir)
    satirlar.append({"yontem": "Taban: hep kart yok", **olcumler(y, np.zeros_like(y))})
    satirlar.append({"yontem": "Taban: sınıf oranlı rastgele", **rastgele_taban(veri.egitim.y, y, rng)})
    tablo = pd.DataFrame(satirlar).round(3)
    tablo.to_csv(TABLO_KOK / "test_sonuclari.csv", index=False)

    pd.DataFrame({"aksiyon_id": veri.test.kimlik, "gercek": [SINIFLAR[c] for c in y],
                  **{ad: [SINIFLAR[c] for c in p] for ad, p in tahminler.items()}}
                 ).to_csv(TABLO_KOK / "test_tahminleri.csv", index=False)
    karisiklik_grafigi(y, tahminler, GRAFIK_KOK / "test_karisiklik.png")

    gorunen = ["yontem", "makro_f1", "makro_f1_alt", "makro_f1_ust", "dengeli_dogruluk", "dogruluk",
               "f1_kart_yok", "f1_sari", "f1_kirmizi", "p_permutasyon"]
    print(f"Test: n={len(y)}, sınıflar {np.bincount(y, minlength=3).tolist()}")
    print(f"Eşikler: {esikler}")
    print(tablo.reindex(columns=gorunen).to_string(index=False))
    print(f"\nEşli bootstrap, LR - uzman makro F1: ort {fark.mean():.3f}, "
          f"%95 [{np.percentile(fark, 2.5):.3f}, {np.percentile(fark, 97.5):.3f}], "
          f"P(fark <= 0) = {np.mean(fark <= 0):.3f}")


if __name__ == "__main__":
    main()
