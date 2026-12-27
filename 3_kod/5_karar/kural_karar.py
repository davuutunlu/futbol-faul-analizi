"""4. hafta, 2. gün: kurallara dayalı kart kararı ve karşılaştırma için sığ karar ağacı.

Kurallar (futbol kurallarından; ham, ölçeklenmemiş özellikler üzerinde):
  K  kırmızı: ayak kalça hizasına yakın (max_ayak_kalca >= e1) VE ayak hızlı (max_ayak_hizi >= e2)
              → "ciddi faul oyunu": yüksek ve sert müdahale.
  B  baş     : temas noktası baş (temas_bas = 1) → sarı ya da kırmızı (ikisi de denenir).
  S  sarı    : düşme (egim_artisi >= e3) VE diz bükük (min_diz_acisi <= e4) → sarı.
  Hiçbiri tutmazsa: kart yok. Öncelik: K > B > S (birden fazlası tutarsa en ağırı).
  Ölçüsü eksik (NaN) olan pozisyonda o kural tutmaz (görünmeyen şeye kart verilmez).

Yöntem (veri sızıntısı olmadan):
  A. UZMAN KURAL (asıl kurallara dayalı yöntem): K+B+S, eşikler etikete bakılmadan önceden yazıldı:
     ayak kalça hizasına yakın = max_ayak_kalca >= -0,5 (ayakta ≈ -1,5…-2; ayak bel hizasına kalkmış),
     ayak hızlı = max_ayak_hizi eğitimdeki üst çeyrekte (fiziksel birimi kamera açısına bağlı olduğu için
     etiketsiz dağılımdan; kart bilgisi kullanılmaz), düşme = egim_artisi >= 30°, diz bükük = min_diz_acisi <= 120°,
     baş teması = sarı (baş teması tek başına sert müdahale anlamına gelmez). Tek kural seti: seçim yapılmaz.
  B. VERİYE UYDURULAN KURALLAR (karşılaştırma): K, B, S'nin birleşimleri (B için sarı/kırmızı ayrı) = 11 varyant.
     Eşikler EĞİTİMDE makro F1 ile aranır, ama yalnız futbol anlamı olan yönde (ESIK_ARALIGI): düşme ve
     ayak yüksekliği/hızı eğitimdeki %50–%90, diz açısı %10–%50 (bükük). Böylece "1,9° eğilme = düşme" gibi
     anlamsız eşikler seçilemez. Varyant DOĞRULAMA makro F1'iyle seçilir (eşitlikte dengeli doğruluk).
  C. Karşılaştırma: derinliği 2–3 karar ağacı (sınıf ağırlıklı) = "kuralları veriden kendisi bulan" yöntem.
     Girdi: eksikleri eğitim ortancasıyla doldurulmuş ham özellikler + eksiklik bayrakları
     (ölçeklenmemiş, böylece ağacın eşikleri okunabilir; ağaç ölçeklemeden etkilenmez).
     Derinlik ve yaprak başına en az örnek DOĞRULAMADA seçilir.
  D. Şans testi (permütasyon): tahminler sabit tutulup doğrulama etiketleri 5000 kez karıştırılır;
     p = karıştırılmış etiketle en az aynı makro F1'in çıkma oranı. Doğrulamada seçilen yöntemler için
     "seçim dahil" p de verilir: her karıştırmada adayların EN İYİSİ alınır (çok aday denemenin şansı).
Test kümesine bakılmaz; 5. gün BİR KEZ ölçülür.

Çıktılar:
  5_sonuclar/tablolar/kural_karar_sonuclari.csv   (her yöntem: eşikler, eğitim/doğrulama ölçüleri, p değerleri)
  5_sonuclar/tablolar/karar_agaci_kurallari.txt   (seçilen ağacın kuralları, okunabilir eşiklerle)
  5_sonuclar/grafikler/kural_karar_karisiklik.png (doğrulamada uzman kural, en iyi uydurulan kural, en iyi ağaç)
Çalıştırma (PowerShell, proje klasöründe; ~30 sn):
  python 3_kod/5_karar/kural_karar.py
"""

from __future__ import annotations

import itertools
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.tree import DecisionTreeClassifier, export_text

sys.path.insert(0, str(Path(__file__).resolve().parent))
from veri_hazirla import (GRAFIK_KOK, OZELLIKLER, SINIF_ADI, SINIFLAR, TABLO_KOK,  # noqa: E402
                          bayrak_sutunlari, olc, oku)

KART_YOK, SARI, KIRMIZI = 0, 1, 2
# Uydurulan eşiklerin aranacağı yüzdelik aralığı (eğitim dağılımı, 10'ar adım): yalnız futbol anlamı olan yön.
ESIK_ARALIGI = {"max_ayak_kalca": (50, 90), "max_ayak_hizi": (50, 90),
                "egim_artisi": (50, 90), "min_diz_acisi": (10, 50)}
YUZDELIK_ADIM = 10
# Uzman eşikleri (etikete bakılmadan): yukarıdaki docstring A maddesi.
UZMAN_AYAK_KALCA = -0.5
UZMAN_AYAK_HIZI_YUZDELIK = 75
UZMAN_DUSME_DERECE = 30.0
UZMAN_DIZ_DERECE = 120.0
UZMAN_AD = "UZMAN K+B+S (baş=sari)"
AGAC_DERINLIK = (2, 3)
AGAC_MIN_YAPRAK = (5, 10, 20)
PERMUTASYON_TEKRAR = 5000
TOHUM = 0

# (kurallar öncelik sırasıyla değil, küme olarak; baş kuralının kartı)
VARYANTLAR: list[tuple[frozenset[str], int | None]] = [
    (frozenset(k), bas) for k in
    [{"K"}, {"S"}, {"K", "S"}, {"B"}, {"K", "B"}, {"B", "S"}, {"K", "B", "S"}]
    for bas in ((SARI, KIRMIZI) if "B" in k else (None,))
]


@dataclass(frozen=True)
class Esikler:
    ayak_kalca: float | None = None   # e1
    ayak_hizi: float | None = None    # e2
    egim_artisi: float | None = None  # e3
    diz_acisi: float | None = None    # e4


def kural_tahmin(parca: pd.DataFrame, kurallar: frozenset[str], bas_karti: int | None,
                 esik: Esikler) -> np.ndarray:
    """Kuralları uygular. Önce hafif kural yazılır, ağır kural üstüne yazar: öncelik K > B > S."""
    tahmin = np.full(len(parca), KART_YOK)
    if "S" in kurallar:  # NaN >= x ve NaN <= x False döner: eksik ölçüde kural tutmaz
        sari = (parca["egim_artisi"] >= esik.egim_artisi) & (parca["min_diz_acisi"] <= esik.diz_acisi)
        tahmin[sari.to_numpy()] = SARI
    if "B" in kurallar:
        tahmin[(parca["temas_bas"] == 1).to_numpy()] = bas_karti
    if "K" in kurallar:
        kirmizi = (parca["max_ayak_kalca"] >= esik.ayak_kalca) & (parca["max_ayak_hizi"] >= esik.ayak_hizi)
        tahmin[kirmizi.to_numpy()] = KIRMIZI
    return tahmin


def makro_f1(y: np.ndarray, p: np.ndarray) -> float:
    """sklearn ile aynı sonuç, eşik aramasında binlerce kez çağrıldığı için hızlı numpy sürümü."""
    f1 = []
    for c in (KART_YOK, SARI, KIRMIZI):
        dp = np.sum((y == c) & (p == c))
        payda = 2 * dp + np.sum((y != c) & (p == c)) + np.sum((y == c) & (p != c))
        f1.append(2 * dp / payda if payda else 0.0)
    return float(np.mean(f1))


def esik_adaylari(egitim: pd.DataFrame, sutun: str) -> np.ndarray:
    alt, ust = ESIK_ARALIGI[sutun]
    yuzdelikler = np.arange(alt, ust + 1, YUZDELIK_ADIM)
    return np.unique(np.nanpercentile(egitim[sutun], yuzdelikler).round(3))


def uzman_esikler(egitim: pd.DataFrame) -> Esikler:
    """Önceden yazılmış eşikler; yalnız ayak hızı etiketsiz eğitim dağılımından (üst çeyrek)."""
    hiz = float(np.nanpercentile(egitim["max_ayak_hizi"], UZMAN_AYAK_HIZI_YUZDELIK).round(3))
    return Esikler(UZMAN_AYAK_KALCA, hiz, UZMAN_DUSME_DERECE, UZMAN_DIZ_DERECE)


def permutasyon_p(y: np.ndarray, adaylar: list[np.ndarray], gercek: float, rng: np.random.Generator) -> float:
    """Karıştırılmış etiketlerde adayların en iyisinin en az `gercek` makro F1 alma oranı.
    Tek aday = sıradan permütasyon testi; çok aday = seçim dahil (doğrulamada seçmenin şansı)."""
    say = 0
    for _ in range(PERMUTASYON_TEKRAR):
        karisik = rng.permutation(y)
        say += max(makro_f1(karisik, p) for p in adaylar) >= gercek
    return (say + 1) / (PERMUTASYON_TEKRAR + 1)


def esik_ara(egitim: pd.DataFrame, y: np.ndarray, kurallar: frozenset[str],
             bas_karti: int | None) -> tuple[Esikler, float]:
    """Eğitimde makro F1'i en yüksek eşik birleşimi (eşitlikte ızgaradaki ilk)."""
    yok = [None]
    k = "K" in kurallar
    s = "S" in kurallar
    izgara = itertools.product(
        esik_adaylari(egitim, "max_ayak_kalca") if k else yok,
        esik_adaylari(egitim, "max_ayak_hizi") if k else yok,
        esik_adaylari(egitim, "egim_artisi") if s else yok,
        esik_adaylari(egitim, "min_diz_acisi") if s else yok,
    )
    en_iyi, en_iyi_f1 = Esikler(), -1.0
    for e1, e2, e3, e4 in izgara:
        esik = Esikler(e1, e2, e3, e4)
        f1 = makro_f1(y, kural_tahmin(egitim, kurallar, bas_karti, esik))
        if f1 > en_iyi_f1:
            en_iyi, en_iyi_f1 = esik, f1
    return en_iyi, en_iyi_f1


def varyant_adi(kurallar: frozenset[str], bas_karti: int | None) -> str:
    parcalar = [k for k in ("K", "B", "S") if k in kurallar]
    ad = "+".join(parcalar)
    return ad if bas_karti is None else f"{ad} (baş={SINIFLAR[bas_karti]})"


def kurallari_dene(egitim: pd.DataFrame, dogrulama: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    y_eg = egitim["kart"].map(SINIFLAR.index).to_numpy()
    y_dg = dogrulama["kart"].map(SINIFLAR.index).to_numpy()
    satirlar, tahminler = [], {}
    for kurallar, bas in VARYANTLAR:
        esik, _ = esik_ara(egitim, y_eg, kurallar, bas)
        ad = varyant_adi(kurallar, bas)
        p_eg = kural_tahmin(egitim, kurallar, bas, esik)
        p_dg = kural_tahmin(dogrulama, kurallar, bas, esik)
        tahminler[ad] = p_dg
        satirlar.append({"yontem": "kural", "ad": ad, **_esik_sozluk(esik),
                         **_onekli(olc(y_eg, p_eg), "egitim_"), **_onekli(olc(y_dg, p_dg), "dogrulama_"),
                         **_sinif_f1(y_dg, p_dg)})
    return pd.DataFrame(satirlar), tahminler


def uzman_dene(egitim: pd.DataFrame, dogrulama: pd.DataFrame) -> tuple[dict, np.ndarray]:
    y_eg = egitim["kart"].map(SINIFLAR.index).to_numpy()
    y_dg = dogrulama["kart"].map(SINIFLAR.index).to_numpy()
    kurallar, esik = frozenset({"K", "B", "S"}), uzman_esikler(egitim)
    p_eg = kural_tahmin(egitim, kurallar, SARI, esik)
    p_dg = kural_tahmin(dogrulama, kurallar, SARI, esik)
    satir = {"yontem": "uzman_kural", "ad": UZMAN_AD, **_esik_sozluk(esik),
             **_onekli(olc(y_eg, p_eg), "egitim_"), **_onekli(olc(y_dg, p_dg), "dogrulama_"),
             **_sinif_f1(y_dg, p_dg)}
    return satir, p_dg


def doldurulmus(ham: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Eksikleri eğitim ortancasıyla doldurur, eksiklik bayrağı ekler; ölçeklemez (ağaç eşikleri okunsun)."""
    egitim = ham[ham["kume"] == "egitim"]
    bayrakli = bayrak_sutunlari(egitim)
    bayrak = ham[bayrakli].isna().astype(int).add_prefix("eksik_")
    dolu = ham[OZELLIKLER].fillna(egitim[OZELLIKLER].median())
    tablo = pd.concat([ham[["kume", "kart"]], dolu, bayrak], axis=1)
    return tablo, OZELLIKLER + list(bayrak.columns)


def agaclari_dene(ham: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    tablo, sutunlar = doldurulmus(ham)
    eg, dg = tablo[tablo["kume"] == "egitim"], tablo[tablo["kume"] == "dogrulama"]
    y_eg, y_dg = eg["kart"].map(SINIFLAR.index).to_numpy(), dg["kart"].map(SINIFLAR.index).to_numpy()
    satirlar, tahminler, agaclar = [], {}, {}
    for derinlik, yaprak in itertools.product(AGAC_DERINLIK, AGAC_MIN_YAPRAK):
        agac = DecisionTreeClassifier(max_depth=derinlik, min_samples_leaf=yaprak,
                                      class_weight="balanced", random_state=TOHUM)
        agac.fit(eg[sutunlar], y_eg)
        ad = f"ağaç d={derinlik} yaprak>={yaprak}"
        p_dg = agac.predict(dg[sutunlar])
        tahminler[ad], agaclar[ad] = p_dg, (agac, sutunlar)
        satirlar.append({"yontem": "agac", "ad": ad,
                         **_onekli(olc(y_eg, agac.predict(eg[sutunlar])), "egitim_"),
                         **_onekli(olc(y_dg, p_dg), "dogrulama_"), **_sinif_f1(y_dg, p_dg)})
    return pd.DataFrame(satirlar), tahminler, agaclar


def en_iyi(sonuc: pd.DataFrame) -> str:
    sirali = sonuc.sort_values(["dogrulama_makro_f1", "dogrulama_dengeli_dogruluk"], ascending=False)
    return sirali.iloc[0]["ad"]


def _onekli(olcu: dict[str, float], onek: str) -> dict[str, float]:
    return {onek + k: v for k, v in olcu.items()}


def _sinif_f1(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    f1 = f1_score(y, p, average=None, labels=[0, 1, 2], zero_division=0)
    return {f"dogrulama_f1_{s}": v for s, v in zip(SINIFLAR, f1)}


def _esik_sozluk(esik: Esikler) -> dict[str, float | None]:
    return {"e1_ayak_kalca": esik.ayak_kalca, "e2_ayak_hizi": esik.ayak_hizi,
            "e3_egim_artisi": esik.egim_artisi, "e4_diz_acisi": esik.diz_acisi}


def karisiklik_grafigi(y: np.ndarray, secimler: dict[str, np.ndarray], yol: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, eksenler = plt.subplots(1, len(secimler), figsize=(5.2 * len(secimler), 4.6))
    etiket = [SINIF_ADI[s] for s in SINIFLAR]
    for eksen, (ad, p) in zip(np.atleast_1d(eksenler), secimler.items()):
        km = confusion_matrix(y, p, labels=[0, 1, 2])
        eksen.imshow(km, cmap="Blues", vmin=0, vmax=max(km.max(), 1))
        for i, j in itertools.product(range(3), range(3)):
            renk = "white" if km[i, j] > km.max() * 0.6 else "#191919"
            eksen.text(j, i, km[i, j], ha="center", va="center", color=renk, fontsize=12)
        eksen.set_xticks(range(3), etiket)
        eksen.set_yticks(range(3), etiket)
        eksen.set_xlabel("Tahmin")
        eksen.set_ylabel("Gerçek (hakem)")
        eksen.set_title(f"{ad}\nmakro F1 {makro_f1(y, p):.3f}", fontsize=10)
    fig.suptitle(f"Doğrulama kümesi (n={len(y)}): karışıklık matrisleri", fontsize=12)
    fig.tight_layout()
    yol.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def sans_testleri(y: np.ndarray, sonuc: pd.DataFrame, secilenler: dict[str, dict[str, np.ndarray]]) -> pd.DataFrame:
    """Her satıra tek başına p; doğrulamada seçilen yöntemlere seçim dahil p (adayları `secilenler` verir)."""
    rng = np.random.default_rng(TOHUM)
    tum = {ad: p for adaylar in secilenler.values() for ad, p in adaylar.items()}
    p_tek, p_secim = [], []
    for _, satir in sonuc.iterrows():
        gercek = makro_f1(y, tum[satir["ad"]])
        p_tek.append(permutasyon_p(y, [tum[satir["ad"]]], gercek, rng))
        adaylar = secilenler.get(satir["ad"])
        p_secim.append(permutasyon_p(y, list(adaylar.values()), gercek, rng) if adaylar else np.nan)
    return sonuc.assign(dogrulama_p=p_tek, dogrulama_p_secim_dahil=p_secim)


def main() -> None:
    ham = oku()
    egitim, dogrulama = ham[ham["kume"] == "egitim"], ham[ham["kume"] == "dogrulama"]
    y_dg = dogrulama["kart"].map(SINIFLAR.index).to_numpy()

    uzman_satir, uzman_tahmin = uzman_dene(egitim, dogrulama)
    kural_sonuc, kural_tahminleri = kurallari_dene(egitim, dogrulama)
    agac_sonuc, agac_tahminleri, agaclar = agaclari_dene(ham)
    kural_secim, agac_secim = en_iyi(kural_sonuc), en_iyi(agac_sonuc)

    sonuc = pd.concat([pd.DataFrame([uzman_satir]), kural_sonuc, agac_sonuc], ignore_index=True)
    sonuc = sans_testleri(y_dg, sonuc, {UZMAN_AD: {UZMAN_AD: uzman_tahmin},
                                        kural_secim: kural_tahminleri, agac_secim: agac_tahminleri})
    sonuc = sonuc.round(3)
    sonuc.to_csv(TABLO_KOK / "kural_karar_sonuclari.csv", index=False)

    agac, sutunlar = agaclar[agac_secim]
    agac_metni = export_text(agac, feature_names=sutunlar, class_names=SINIFLAR, decimals=3)
    (TABLO_KOK / "karar_agaci_kurallari.txt").write_text(f"{agac_secim}\n\n{agac_metni}", encoding="utf-8")
    karisiklik_grafigi(y_dg, {"Uzman kural K+B+S": uzman_tahmin,
                              f"Uydurulan kural: {kural_secim}": kural_tahminleri[kural_secim],
                              agac_secim.capitalize(): agac_tahminleri[agac_secim]},
                       GRAFIK_KOK / "kural_karar_karisiklik.png")
    yazdir(sonuc, egitim, kural_secim, agac_secim, agac_metni)


def yazdir(sonuc: pd.DataFrame, egitim: pd.DataFrame, kural_secim: str, agac_secim: str, agac_metni: str) -> None:
    gorunen = ["ad", "egitim_makro_f1", "dogrulama_makro_f1", "dogrulama_dengeli_dogruluk",
               "dogrulama_dogruluk", "dogrulama_p"]
    esikler = ["e1_ayak_kalca", "e2_ayak_hizi", "e3_egim_artisi", "e4_diz_acisi"]
    uzman = sonuc[sonuc["yontem"] == "uzman_kural"]
    print("Uzman kural (eşikler önceden yazıldı):")
    print(uzman[gorunen + esikler].to_string(index=False))
    tutma = ((egitim["egim_artisi"] >= UZMAN_DUSME_DERECE) & (egitim["min_diz_acisi"] <= UZMAN_DIZ_DERECE)).mean()
    print(f"  S kuralı eğitim kümesinde pozisyonların %{100 * tutma:.0f}'inde tutuyor")
    print("\nUydurulan kural varyantları (eşikler eğitimde, anlamlı aralıkta):")
    print(sonuc[sonuc["yontem"] == "kural"][gorunen + esikler].to_string(index=False))
    print("\nKarar ağaçları:")
    print(sonuc[sonuc["yontem"] == "agac"][gorunen].to_string(index=False))
    secilen = sonuc[sonuc["ad"].isin([UZMAN_AD, kural_secim, agac_secim])]
    print(f"\nKarşılaştırma (seçilen uydurulan kural: {kural_secim} | seçilen ağaç: {agac_secim}):")
    print(secilen[["ad", "dogrulama_makro_f1", "dogrulama_p", "dogrulama_p_secim_dahil"]
                  + [f"dogrulama_f1_{s}" for s in SINIFLAR]].to_string(index=False))
    print(f"\n{agac_secim}\n{agac_metni}")


if __name__ == "__main__":
    main()
