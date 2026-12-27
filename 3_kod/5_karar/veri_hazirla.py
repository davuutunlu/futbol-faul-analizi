"""4. hafta, 1. gün: kart kararı için veri hazırlığı ve taban çizgileri.

Girdi: 5_sonuclar/tablolar/ozellikler.csv (ozellikler.py çıktısı; `kume` sütunu MVFoul'un resmî bölmesi).

Adımlar:
  1. Bölme: egitim / dogrulama / test, resmî `kume` sütunuyla. Faul ikilisi birlikte hiç görülmeyen
     (mesafe ve temas ölçülemeyen) pozisyonlar düşer.
  2. Eksik değer: her sütun EĞİTİM kümesinin ortancasıyla doldurulur. Eğitimde eksiği olan sütunlara
     `eksik_<sütun>` bayrağı (0/1) eklenir: "bu ölçü görünmedi" bilgisi de bir ipucu olabilir.
     Eksiklik deseni aynı olan sütunlar (ayak–kalça ve diz açısı aynı noktalara bakar) tek bayrak alır.
  3. Standartlaştırma: sürekli özellikler (x - ortalama) / std, ortalama ve std YALNIZ eğitimden.
     Temas ve bayrak sütunları 0/1 kalır.
     (Doğrulama ve test istatistiklerini kullanmak, sınava önceden bakmak olurdu: veri sızıntısı.)
  4. Taban çizgileri (DOĞRULAMA kümesinde): "hep kart yok" ve "sınıf oranlı rastgele" (eğitimdeki oranlarla,
     1000 tekrarın ortalaması). Ölçüler: düz doğruluk, makro F1, dengeli doğruluk.
  5. Eğitim kümesinde özelliklerin sınıflara göre dağılımı: sürekliler için kutu grafiği, temas için oran.

Test kümesine burada hiç bakılmaz (yalnız sayısı yazılır); 5. gün BİR KEZ ölçülür.
Diğer 4. hafta script'leri `hazirla()` fonksiyonunu içe aktarır.

Çıktılar:
  5_sonuclar/tablolar/karar_veri_sayilari.csv   (küme × sınıf sayıları, eksik değerler)
  5_sonuclar/tablolar/taban_cizgileri.csv       (doğrulamada taban çizgisi ölçüleri)
  5_sonuclar/grafikler/ozellik_dagilimlari.png  (eğitim kümesi, sınıflara göre)
Çalıştırma (PowerShell, proje klasöründe; birkaç saniye):
  python 3_kod/5_karar/veri_hazirla.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

PROJE = Path(__file__).resolve().parents[2]
OZELLIK_CSV = PROJE / "5_sonuclar" / "tablolar" / "ozellikler.csv"
TABLO_KOK = PROJE / "5_sonuclar" / "tablolar"
GRAFIK_KOK = PROJE / "5_sonuclar" / "grafikler"

SINIFLAR = ["kart_yok", "sari", "kirmizi"]  # 0, 1, 2
SINIF_ADI = {"kart_yok": "Kart yok", "sari": "Sarı", "kirmizi": "Kırmızı"}
TEMAS = ["temas_bas", "temas_kol", "temas_govde", "temas_diz", "temas_ayak"]
SUREKLI = ["min_mesafe_boy", "max_ayak_kalca", "min_diz_acisi", "max_yaklasma_hizi",
           "max_ayak_hizi", "max_egim", "egim_artisi", "iz_orani"]
OZELLIKLER = SUREKLI + TEMAS
KUMELER = ["egitim", "dogrulama", "test"]

RASTGELE_TEKRAR = 1000
TOHUM = 0
# Sınıf renkleri: kategorik paletin ilk 3 yuvası (renk körlüğü kontrolünden geçti).
RENK = {"kart_yok": "#257de0", "sari": "#f47230", "kirmizi": "#00b894"}


@dataclass(frozen=True)
class Kume:
    X: np.ndarray
    y: np.ndarray
    kimlik: list[str]


@dataclass(frozen=True)
class Veri:
    egitim: Kume
    dogrulama: Kume
    test: Kume
    sutunlar: list[str]
    ham: pd.DataFrame  # doldurulmamış, ölçeklenmemiş (grafik ve kurallar için)


def oku() -> pd.DataFrame:
    tablo = pd.read_csv(OZELLIK_CSV)
    eksik_sutun = set(OZELLIKLER + ["kume", "kart"]) - set(tablo.columns)
    if eksik_sutun:
        raise ValueError(f"ozellikler.csv'de beklenen sütunlar yok: {sorted(eksik_sutun)}")
    bilinmeyen = set(tablo["kart"]) - set(SINIFLAR)
    if bilinmeyen:
        raise ValueError(f"Bilinmeyen kart etiketi: {sorted(bilinmeyen)}")
    # Mesafe ve temas en yakın andan ölçülür; yoksa faul ikilisi hiç birlikte görülmemiştir.
    ikili_yok = tablo[["min_mesafe_boy"] + TEMAS].isna().any(axis=1)
    return tablo.loc[~ikili_yok].reset_index(drop=True)


def bayrak_sutunlari(egitim: pd.DataFrame) -> list[str]:
    """Eğitimde eksiği olan sütunlar; eksiklik deseni birebir aynı olanlardan yalnız ilki."""
    secilen: list[str] = []
    for sutun in OZELLIKLER:
        desen = egitim[sutun].isna()
        if desen.any() and not any(desen.equals(egitim[s].isna()) for s in secilen):
            secilen.append(sutun)
    return secilen


def hazirla(tablo: pd.DataFrame | None = None) -> Veri:
    """Eğitim istatistikleriyle doldurulmuş ve ölçeklenmiş üç küme."""
    ham = oku() if tablo is None else tablo
    egitim = ham[ham["kume"] == "egitim"]
    ortanca = egitim[OZELLIKLER].median()
    bayrakli = bayrak_sutunlari(egitim)
    ort = egitim[SUREKLI].fillna(ortanca[SUREKLI]).mean()
    std = egitim[SUREKLI].fillna(ortanca[SUREKLI]).std().replace(0, 1)

    def donustur(parca: pd.DataFrame) -> pd.DataFrame:
        bayrak = parca[bayrakli].isna().astype(int).add_prefix("eksik_")
        dolu = parca[OZELLIKLER].fillna(ortanca)
        olcekli = dolu.assign(**{s: (dolu[s] - ort[s]) / std[s] for s in SUREKLI})
        return pd.concat([olcekli, bayrak], axis=1)

    sutunlar = OZELLIKLER + [f"eksik_{s}" for s in bayrakli]

    def kume(ad: str) -> Kume:
        parca = ham[ham["kume"] == ad]
        return Kume(X=donustur(parca)[sutunlar].to_numpy(float),
                    y=parca["kart"].map(SINIFLAR.index).to_numpy(int),
                    kimlik=parca["aksiyon_id"].tolist())

    return Veri(kume("egitim"), kume("dogrulama"), kume("test"), sutunlar, ham)


def olc(y_gercek: np.ndarray, y_tahmin: np.ndarray) -> dict[str, float]:
    return {
        "dogruluk": accuracy_score(y_gercek, y_tahmin),
        "makro_f1": f1_score(y_gercek, y_tahmin, average="macro", labels=[0, 1, 2], zero_division=0),
        "dengeli_dogruluk": balanced_accuracy_score(y_gercek, y_tahmin),
    }


def taban_cizgileri(veri: Veri) -> pd.DataFrame:
    y = veri.dogrulama.y
    hep_kart_yok = olc(y, np.zeros_like(y))
    oran = np.bincount(veri.egitim.y, minlength=3) / len(veri.egitim.y)
    rng = np.random.default_rng(TOHUM)
    tekrarlar = pd.DataFrame([olc(y, rng.choice(3, size=len(y), p=oran)) for _ in range(RASTGELE_TEKRAR)])
    satirlar = [
        {"yontem": "hep_kart_yok", **hep_kart_yok},
        {"yontem": "sinif_oranli_rastgele", **tekrarlar.mean().to_dict()},
        {"yontem": "sinif_oranli_rastgele_std", **tekrarlar.std().to_dict()},
    ]
    return pd.DataFrame(satirlar).round(3)


def sayilar(ham: pd.DataFrame) -> pd.DataFrame:
    sayi = pd.crosstab(ham["kume"], ham["kart"]).reindex(index=KUMELER, columns=SINIFLAR)
    sayi["toplam"] = sayi.sum(axis=1)
    eksik = ham.groupby("kume")[OZELLIKLER].apply(lambda p: p.isna().sum()).reindex(KUMELER)
    eksik = eksik.loc[:, eksik.sum() > 0].add_prefix("eksik_")
    return pd.concat([sayi, eksik], axis=1).rename_axis("kume").reset_index()


def dagilim_grafigi(ham: pd.DataFrame, yol: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    egitim = ham[ham["kume"] == "egitim"]
    fig, eksenler = plt.subplots(3, 3, figsize=(12, 10))
    for eksen, sutun in zip(eksenler.flat, SUREKLI):
        gruplar = [egitim.loc[egitim["kart"] == s, sutun].dropna() for s in SINIFLAR]
        kutu = eksen.boxplot(gruplar, widths=0.5, patch_artist=True, showfliers=False,
                             medianprops={"color": "#191919", "linewidth": 2})
        for parca, sinif in zip(kutu["boxes"], SINIFLAR):
            parca.set(facecolor=RENK[sinif], edgecolor="#666666", linewidth=1)
        eksen.set_xticks([1, 2, 3], [f"{SINIF_ADI[s]}\n(n={len(g)})" for s, g in zip(SINIFLAR, gruplar)])
        eksen.set_title(sutun, fontsize=10, color="#191919")
        _sade(eksen)

    eksen = eksenler.flat[len(SUREKLI)]
    genislik = 0.26
    konum = np.arange(len(TEMAS))
    for i, sinif in enumerate(SINIFLAR):
        oran = egitim.loc[egitim["kart"] == sinif, TEMAS].mean()
        eksen.bar(konum + (i - 1) * genislik, oran, width=genislik - 0.03, color=RENK[sinif],
                  label=SINIF_ADI[sinif])
    eksen.set_xticks(konum, [t.replace("temas_", "") for t in TEMAS])
    eksen.set_title("temas parçası (oran)", fontsize=10, color="#191919")
    eksen.legend(frameon=False, fontsize=8)
    _sade(eksen)

    fig.suptitle("Eğitim kümesi: özelliklerin kart sınıfına göre dağılımı (aykırı noktalar gizli)",
                 fontsize=12, color="#191919")
    fig.tight_layout()
    yol.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def _sade(eksen) -> None:
    for kenar in ("top", "right"):
        eksen.spines[kenar].set_visible(False)
    eksen.spines["left"].set_color("#999999")
    eksen.spines["bottom"].set_color("#999999")
    eksen.tick_params(colors="#666666", labelsize=8)
    eksen.yaxis.grid(True, color="#e5e5e5", linewidth=0.8)
    eksen.set_axisbelow(True)


def main() -> None:
    veri = hazirla()
    sayi = sayilar(veri.ham)
    taban = taban_cizgileri(veri)
    sayi.to_csv(TABLO_KOK / "karar_veri_sayilari.csv", index=False)
    taban.to_csv(TABLO_KOK / "taban_cizgileri.csv", index=False)
    dagilim_grafigi(veri.ham, GRAFIK_KOK / "ozellik_dagilimlari.png")

    print(f"Pozisyon: {len(veri.ham)} (ikili bulunamayan düştü)")
    print(sayi.to_string(index=False))
    print(f"\nModel girdisi: {len(veri.sutunlar)} sütun → {veri.sutunlar}")
    print(f"Boyutlar: eğitim {veri.egitim.X.shape}, doğrulama {veri.dogrulama.X.shape}, test {veri.test.X.shape}")
    print("\nTaban çizgileri (doğrulama kümesi):")
    print(taban.to_string(index=False))


if __name__ == "__main__":
    main()
