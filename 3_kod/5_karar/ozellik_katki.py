"""4. hafta, 4. gün: hangi özellik grubu ne işe yarıyor? + faul türü etiketi yan karşılaştırması.

Model: 3. günde ÇD ile seçilen lojistik regresyon (C=10, sınıf ağırlıklı), SABİT: burada yeniden ayar seçilmez.
Ölçü: eğitim kümesinde 10 kez tekrarlanan 5 katlı tabakalı ÇD'nin makro F1'i. Doğrulama skoru da verilir
(76 pozisyon, oynak).

Özellik grupları:
  temas        : min_mesafe_boy + temas_bas/kol/govde/diz/ayak
  aci_yukseklik: max_ayak_kalca, min_diz_acisi
  hiz          : max_yaklasma_hizi, max_ayak_hizi
  dusme        : max_egim, egim_artisi
  iz_kalitesi  : iz_orani
  eksiklik     : eksik_* bayrakları ("bu nokta görünmedi")

İki soru ve testleri:
  (a) KATKI: tümü − grup. Bütün denemeler AYNI 10×5 bölünmeyi kullanır; her tekrarda (tümü − grupsuz) farkı
      alınır (EŞLİ karşılaştırma). Verilenler: ortalama fark, eşli std, farkın pozitif olduğu tekrar sayısı (k/10).
      Eşli fark, iki ayrı std'yi karşılaştırmaktan çok daha duyarlıdır: bölünmenin şansı iki tarafta ortaktır.
  (b) TEK BAŞINA: yalnız grupla model. Şans düzeyi her model için AYRI ölçülür: eğitim etiketleri 200 kez
      karıştırılıp aynı model aynı ÇD ile eğitilir (az özellikli modelin şans düzeyi 18 özelliklininkinden farklı;
      tek bir ortak şans çizgisi yanıltıcı olur). p = karıştırılmış skorun gerçeğe ulaşma oranı.

Yan karşılaştırma (29 Kas kararı, ANA SİSTEMDE KULLANILMAZ): MVFoul'un faul türü etiketi (one-hot; kategoriler
eğitimden). "yalnız faul türü" ve "tümü + faul türü". Faul türü hakem/etiketleyici bilgisidir, görüntüden gelmez;
amaç: görüntü özelliklerinin bu bilgiyi ne kadar yakaladığını göstermek.
Test kümesine bakılmaz.

Girdi: veri_hazirla.hazirla() + %USERPROFILE%/futbol_veri/secim.csv (faul_turu; NDA klasörü, yalnız etiket okunur)
Çıktılar:
  5_sonuclar/tablolar/ozellik_katki.csv
  5_sonuclar/grafikler/ozellik_katki.png
Çalıştırma (PowerShell, proje klasöründe; ~3 dk):
  python 3_kod/5_karar/ozellik_katki.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kural_karar import makro_f1  # noqa: E402
from veri_hazirla import GRAFIK_KOK, TABLO_KOK, hazirla  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ortak"))
from yollar import VERI_KOK  # noqa: E402  (veri klasörü tek yerde: 3_kod/ortak/yollar.py)
SECIM_CSV = VERI_KOK / "secim.csv"
LR_C = 10.0               # 3. günde ÇD ile seçildi
KAT, TEKRAR = 5, 10
PERMUTASYON_TEKRAR = 200
TOHUM = 0
GRUPLAR = {
    "temas": ["min_mesafe_boy", "temas_bas", "temas_kol", "temas_govde", "temas_diz", "temas_ayak"],
    "aci_yukseklik": ["max_ayak_kalca", "min_diz_acisi"],
    "hiz": ["max_yaklasma_hizi", "max_ayak_hizi"],
    "dusme": ["max_egim", "egim_artisi"],
    "iz_kalitesi": ["iz_orani"],
}


def model() -> LogisticRegression:
    return LogisticRegression(C=LR_C, class_weight="balanced", max_iter=5000)


def tekrarli_cd(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Her tekrarın 5 kat ortalaması (uzunluk TEKRAR). Sabit tohum: bütün denemeler aynı bölünmeleri görür."""
    bolme = RepeatedStratifiedKFold(n_splits=KAT, n_repeats=TEKRAR, random_state=TOHUM)
    skor = [makro_f1(y[ds], model().fit(X[eg], y[eg]).predict(X[ds])) for eg, ds in bolme.split(X, y)]
    return np.array(skor).reshape(TEKRAR, KAT).mean(axis=1)


def sans_testi(X: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """Tek 5 katlı ÇD; gerçek skor ve karıştırılmış etiketlerle aynı model. Dönen: (şans ortalaması, p)."""
    bolme = list(StratifiedKFold(n_splits=KAT, shuffle=True, random_state=TOHUM).split(X, y))

    def cd(etiket: np.ndarray) -> float:
        return float(np.mean([makro_f1(etiket[ds], model().fit(X[eg], etiket[eg]).predict(X[ds]))
                              for eg, ds in bolme]))

    gercek = cd(y)
    karisik = np.array([cd(rng.permutation(y)) for _ in range(PERMUTASYON_TEKRAR)])
    return float(karisik.mean()), float(((karisik >= gercek).sum() + 1) / (PERMUTASYON_TEKRAR + 1))


def faul_turu_sutunlari(veri) -> dict[str, np.ndarray]:
    """Kümelere göre one-hot faul türü; kategoriler yalnız eğitimden (eğitimde olmayan tür = hepsi 0)."""
    secim = pd.read_csv(SECIM_CSV, encoding="utf-8-sig").set_index("aksiyon_id")["faul_turu"]
    kumeler = {"egitim": veri.egitim, "dogrulama": veri.dogrulama}
    turler = sorted(secim.loc[veri.egitim.kimlik].unique())
    sonuc = {}
    for ad, kume in kumeler.items():
        tur = secim.reindex(kume.kimlik)
        if tur.isna().any():
            raise ValueError(f"secim.csv'de faul türü bulunamayan {ad} pozisyonu var")
        sonuc[ad] = np.column_stack([(tur == t).to_numpy(float) for t in turler])
    return sonuc


def degerlendir(ad: str, tur: str, Xe: np.ndarray, Xd: np.ndarray, veri,
                rng: np.random.Generator | None = None) -> tuple[dict, np.ndarray]:
    tekrar = tekrarli_cd(Xe, veri.egitim.y)
    p = model().fit(Xe, veri.egitim.y).predict(Xd)
    satir = {"deneme": ad, "tur": tur, "sutun_sayisi": Xe.shape[1], "cd_makro_f1": tekrar.mean(),
             "cd_std": tekrar.std(), "dogrulama_makro_f1": makro_f1(veri.dogrulama.y, p)}
    if rng is not None:
        satir["sans_ortalamasi"], satir["sans_p"] = sans_testi(Xe, veri.egitim.y, rng)
    return satir, tekrar


def denemeler(veri) -> pd.DataFrame:
    sut = veri.sutunlar
    gruplar = {**GRUPLAR, "eksiklik": [s for s in sut if s.startswith("eksik_")]}
    eksik = set(sum(GRUPLAR.values(), [])) - set(sut)
    if eksik:
        raise ValueError(f"Grup tanımında bilinmeyen sütun: {sorted(eksik)}")
    rng = np.random.default_rng(TOHUM)

    def sec(sutunlar: list[str]) -> tuple[np.ndarray, np.ndarray]:
        idx = [sut.index(s) for s in sutunlar]
        return veri.egitim.X[:, idx], veri.dogrulama.X[:, idx]

    temel, temel_tekrar = degerlendir("tümü", "temel", *sec(sut), veri, rng)
    satirlar = [temel]
    for grup, sutunlar in gruplar.items():
        cikar, cikar_tekrar = degerlendir(f"tümü − {grup}", "cikar",
                                          *sec([s for s in sut if s not in sutunlar]), veri)
        fark = temel_tekrar - cikar_tekrar  # pozitif = grup çıkınca düştü = grup katkı veriyor
        satirlar.append({**cikar, "grup": grup, "katki": fark.mean(), "katki_esli_std": fark.std(),
                         "katki_pozitif_tekrar": int((fark > 0).sum())})
        yalniz, _ = degerlendir(f"yalnız {grup}", "yalniz", *sec(sutunlar), veri, rng)
        satirlar.append({**yalniz, "grup": grup})
    ft = faul_turu_sutunlari(veri)
    satirlar.append(degerlendir("yalnız faul türü", "faul_turu", ft["egitim"], ft["dogrulama"], veri, rng)[0])
    Xe, Xd = sec(sut)
    satirlar.append(degerlendir("tümü + faul türü", "faul_turu", np.hstack([Xe, ft["egitim"]]),
                                np.hstack([Xd, ft["dogrulama"]]), veri)[0])
    return pd.DataFrame(satirlar).round(3)


def grafik(tablo: pd.DataFrame, yol: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cikar = tablo[tablo["tur"] == "cikar"].sort_values("katki")
    yalniz = tablo[tablo["tur"] == "yalniz"].set_index("grup").loc[cikar["grup"]]
    fig, (e1, e2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    hata = {"ecolor": "#666666", "capsize": 3}
    e1.barh(cikar["grup"], cikar["katki"], xerr=cikar["katki_esli_std"], color="#257de0", height=0.6,
            error_kw=hata)
    for i, (k, n) in enumerate(zip(cikar["katki"], cikar["katki_pozitif_tekrar"])):
        e1.text(max(k, 0) + cikar["katki_esli_std"].iloc[i] + 0.001, i, f"{int(n)}/{TEKRAR}", va="center",
                fontsize=8, color="#666666")
    e1.axvline(0, color="#999999", linewidth=1)
    e1.set_title("Grup çıkarılınca makro F1 düşüşü (eşli)\nk/10 = düşüşün görüldüğü tekrar sayısı", fontsize=10)

    e2.barh(yalniz.index, yalniz["cd_makro_f1"], color="#f47230", height=0.6, label="gerçek etiket")
    e2.scatter(yalniz["sans_ortalamasi"], yalniz.index, marker="|", s=260, color="#191919", linewidths=2,
               zorder=3, label="o modelin şans düzeyi")
    for i, (skor, sans, p) in enumerate(zip(yalniz["cd_makro_f1"], yalniz["sans_ortalamasi"], yalniz["sans_p"])):
        e2.text(max(skor, sans) + 0.004, i, f"p={p:.2f}", va="center", fontsize=8, color="#666666")
    e2.set_xlim(0.2, max(0.45, yalniz["cd_makro_f1"].max() + 0.08))
    e2.set_title("Grup tek başına: makro F1 ve kendi şans düzeyi", fontsize=10)
    e2.legend(frameon=False, fontsize=8, loc="upper right")
    for e in (e1, e2):
        for k in ("top", "right"):
            e.spines[k].set_visible(False)
        e.tick_params(labelsize=9)
    fig.suptitle("Özellik grubu katkısı (LR, eğitimde 10×5 katlı ÇD)", fontsize=11)
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def main() -> None:
    veri = hazirla()
    tablo = denemeler(veri)
    tablo.to_csv(TABLO_KOK / "ozellik_katki.csv", index=False)
    grafik(tablo, GRAFIK_KOK / "ozellik_katki.png")
    gorunen = ["deneme", "cd_makro_f1", "cd_std", "dogrulama_makro_f1", "katki", "katki_esli_std",
               "katki_pozitif_tekrar", "sans_ortalamasi", "sans_p"]
    print(tablo[gorunen].to_string(index=False))


if __name__ == "__main__":
    main()
