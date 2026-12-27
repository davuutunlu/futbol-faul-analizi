"""5. hafta, 1. gün: bütün aşamaların yöntem karşılaştırması tek tabloda ve tek grafikte (H5).

YENİ ÖLÇÜM YOK: önceki haftaların kayıtlı tabloları okunur, test kümesi yeniden ölçülmez.

Aşamalar ve ölçüleri (aşamalar birbiriyle kıyaslanmaz, her birinin ölçüsü ve karesi farklı):
  1. Oyuncu bulma        : F1, 50 etiketli kare (708 kişi). Otsu + morfoloji, Haar Cascade ve YOLO.
                           Son sistem oyuncuları YOLO ile bütün karede arar. Otsu yalnız sahaya baktığı için
                           onunla adil kıyas "saha içi" YOLO'dur (saha dışında bulunan fotoğrafçı, antrenör
                           gibi gerçek kişiler etiketlenmedi, yanlış alarm sayılıyor).
  2. Ön işlemenin etkisi : faul ikilisinin ikisinin de noktaları bulunan kare oranı, 46 geliştirme karesi.
  3. Poz modeli          : aynı ölçü, 46 kare; faul yeri elle verildi (160 px pencere), yani yalnız model farkı.
  4. Faul ikilisi (H3)   : aynı ölçü, ayar yapılmayan 58 kare (iki kez ölçüldü: 30 Kas temel akış,
                           1 Ara çoklu bakış). Otomatik yöntemler, hedef %70.
  5. Kart kararı (H4)    : makro F1, 56 test pozisyonu (5. gündeki planlı ölçüm, test_sonuclari.csv).

Güven aralıkları (%95): oranlar için Wilson aralığı (bu script hesaplar), kart kararı için 5. günün bootstrap
aralığı (tablodan), oyuncu bulma F1'i için kareler üzerinden bootstrap (5000 tekrar, bu script).
MediaPipe satırı kayıtlı tablodaki varsayılan ayardır (1/46); 27 Kasım tanı denemesindeki en iyi ayarı 5/46 idi
(HAFTA2_PLAN.md B bölümü; o denemenin tablosu kaydedilmedi).

Çıktılar:
  5_sonuclar/tablolar/yontem_karsilastirma.csv
  5_sonuclar/grafikler/yontem_karsilastirma.png
Çalıştırma (PowerShell, proje klasöründe; birkaç saniye):
  python 3_kod/6_karsilastirma/yontem_karsilastirma.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJE = Path(__file__).resolve().parents[2]
TABLO_KOK = PROJE / "5_sonuclar" / "tablolar"
GRAFIK_KOK = PROJE / "5_sonuclar" / "grafikler"
CIKTI_CSV = TABLO_KOK / "yontem_karsilastirma.csv"
CIKTI_PNG = GRAFIK_KOK / "yontem_karsilastirma.png"

Z_95 = 1.96
BOOTSTRAP_TEKRAR = 5000
TOHUM = 0
H3_HEDEF = 0.70
IKILI_OLCUSU = "iki oyuncunun da noktaları bulunan kare oranı"

OYUNCU, ON_ISLEME, MODEL, IKILI, KART = (
    "1. Oyuncu bulma", "2. Ön işlemenin nokta bulmaya etkisi", "3. Poz modeli (faul yeri elle verildi)",
    "4. Faul ikilisini otomatik bulma", "5. Kart kararı (test)")

# Tablodaki yöntem adı → (okunur ad, son sistemde kullanılıyor mu)
OYUNCU_ADLARI = {
    "yolo_saha": ("YOLO, saha içi", False), "yolo": ("YOLO, tüm kare", True),
    "otsu": ("Otsu + morfoloji (2. sürüm)", False), "otsu_v1": ("Otsu + morfoloji (1. sürüm)", False),
    "haar_upperbody_saha": ("Haar üst gövde, saha içi", False), "haar_upperbody": ("Haar üst gövde", False),
    "haar_fullbody_saha": ("Haar tüm gövde, saha içi", False), "haar_fullbody": ("Haar tüm gövde", False)}
ON_ISLEME_ADLARI = {
    "ham": ("Ham kare", True), "gauss_5": ("Gauss 5x5", False), "clahe": ("CLAHE", False),
    "gama_0.7": ("Gama 0,7", False), "gama_uyarlamali": ("Uyarlamalı gama", False), "gama_1.4": ("Gama 1,4", False),
    "hist_esitleme": ("Histogram eşitleme", False), "medyan_5": ("Medyan 5x5", False)}
IKILI_ADLARI = {
    "yolo_ilk5_tek": ("YOLO 5 ikili + tek kutu", False), "yolo_ilk3_tek": ("YOLO 3 ikili + tek kutu", False),
    "puanli_ilk3": ("Otsu kutuları (ilk 3)", False), "yolo_ikili": ("YOLO en iyi ikili", False)}
KART_ADLARI = {
    "Lojistik regresyon (C=10)": ("Lojistik regresyon", True), "Uzman kural K+B+S": ("Uzman kural", False),
    "Uydurulan kural B+S (baş=kırmızı)": ("Eğitime uydurulan kural", False),
    "Taban: sınıf oranlı rastgele": ("Rastgele tahmin", False), "Taban: hep kart yok": ("Hep \"kart yok\"", False)}


def oku(ad: str, **suz: str) -> pd.DataFrame:
    """Kayıtlı tabloyu okur, verilen sütun değerlerine göre süzer; boş kalırsa durur."""
    yol = TABLO_KOK / ad
    tablo = pd.read_csv(yol, encoding="utf-8-sig")
    for sutun, deger in suz.items():
        tablo = tablo[tablo[sutun] == deger]
    if tablo.empty:
        raise ValueError(f"{yol.name}: {suz} için satır yok")
    return tablo


def wilson(basari: int, n: int) -> tuple[float, float]:
    """Oran için %95 Wilson aralığı (küçük n'de ve 0'a / 1'e yakın oranlarda normal yaklaşımdan güvenilir)."""
    oran = basari / n
    payda = 1 + Z_95**2 / n
    orta = (oran + Z_95**2 / (2 * n)) / payda
    yari = Z_95 * np.sqrt(oran * (1 - oran) / n + Z_95**2 / (4 * n**2)) / payda
    return max(0.0, float(orta - yari)), min(1.0, float(orta + yari))


def oran_satiri(asama: str, ad: str, satir: pd.Series, secilen: bool, veri: str, kaynak: str) -> dict:
    alt, ust = wilson(int(satir["faul_ikisi"]), int(satir["kare"]))
    return {"asama": asama, "veri": veri, "n": int(satir["kare"]), "yontem": ad, "olcu": IKILI_OLCUSU,
            "deger": satir["faul_ikisi"] / satir["kare"], "alt_95": alt, "ust_95": ust, "secilen": secilen,
            "kaynak": kaynak}


def f1_araligi(kareler: pd.DataFrame) -> tuple[float, float]:
    """Oyuncu bulma F1'i için %95 bootstrap aralığı: kareler yerine koyarak yeniden örneklenir (aynı karedeki
    oyuncular birbirinden bağımsız değil, bu yüzden oyuncular değil kareler örneklenir)."""
    sayi = kareler.sort_values("aksiyon_id")[["isabet", "kisi", "yanlis_alarm", "kutu"]].to_numpy(float)
    secim = np.random.default_rng(TOHUM).integers(0, len(sayi), (BOOTSTRAP_TEKRAR, len(sayi)))
    isabet, kisi, yanlis, kutu = sayi[secim].sum(axis=1).T
    duyarlilik, kesinlik = isabet / kisi, (kutu - yanlis) / kutu
    alt, ust = np.percentile(2 * duyarlilik * kesinlik / (duyarlilik + kesinlik), [2.5, 97.5])
    return float(alt), float(ust)


def oyuncu_satirlari() -> list[dict]:
    kaynak = "dogruluk_ozet.csv"
    tablo = oku(kaynak).set_index("yontem")
    aralik = {y: f1_araligi(oku("dogruluk_kare_bazinda.csv", yontem=y)) for y in OYUNCU_ADLARI}
    return [{"asama": OYUNCU, "veri": "50 etiketli kare", "n": int(tablo.loc[y, "kare"]), "yontem": ad, "olcu": "F1",
             "deger": tablo.loc[y, "f1"], "alt_95": aralik[y][0], "ust_95": aralik[y][1], "secilen": secilen, "kaynak": kaynak}
            for y, (ad, secilen) in OYUNCU_ADLARI.items()]


def on_isleme_satirlari() -> list[dict]:
    kaynak = "on_isleme_nokta_etkisi.csv"
    tablo = oku(kaynak, yontem="yolo_ilk5_tek").set_index("on_isleme")
    return [oran_satiri(ON_ISLEME, ad, tablo.loc[o], secilen, "46 geliştirme karesi", kaynak)
            for o, (ad, secilen) in ON_ISLEME_ADLARI.items()]


def model_satirlari() -> list[dict]:
    kaynaklar = (("YOLO11m-pose", "faul_bolgesi_ozet_yolo.csv", True),
                 ("MediaPipe Pose (full)", "faul_bolgesi_ozet_full.csv", False))
    return [oran_satiri(MODEL, ad, oku(kaynak, yontem="kehanet_160").iloc[0], secilen, "46 geliştirme karesi", kaynak)
            for ad, kaynak, secilen in kaynaklar]


def ikili_satirlari() -> list[dict]:
    temel = "faul_bolgesi_ozet_yolo_ayrik.csv"
    coklu = "faul_bolgesi_ozet_yolo_ayrik_secim_ayna_eb384-640.csv"
    veri = "58 ayrık kare"
    tablo = oku(temel).set_index("yontem")
    ana = oran_satiri(IKILI, "YOLO 5 ikili + çoklu bakış", oku(coklu, yontem="yolo_ilk5_tek").iloc[0], True,
                      veri + " (2. ölçüm)", coklu)
    return [ana] + [oran_satiri(IKILI, ad, tablo.loc[y], secilen, veri, temel)
                    for y, (ad, secilen) in IKILI_ADLARI.items()]


def kart_satirlari() -> list[dict]:
    kaynak = "test_sonuclari.csv"
    tablo = oku(kaynak).set_index("yontem")
    n = len(oku("test_tahminleri.csv"))
    return [{"asama": KART, "veri": "test kümesi", "n": n, "yontem": ad, "olcu": "makro F1",
             "deger": tablo.loc[y, "makro_f1"], "alt_95": tablo.loc[y, "makro_f1_alt"],
             "ust_95": tablo.loc[y, "makro_f1_ust"], "secilen": secilen, "kaynak": kaynak}
            for y, (ad, secilen) in KART_ADLARI.items()]


def karsilastirma_tablosu() -> pd.DataFrame:
    satirlar = (oyuncu_satirlari() + on_isleme_satirlari() + model_satirlari() + ikili_satirlari()
                + kart_satirlari())
    sutunlar = ["asama", "veri", "n", "yontem", "olcu", "deger", "alt_95", "ust_95", "secilen", "kaynak"]
    return pd.DataFrame(satirlar).reindex(columns=sutunlar)


# --- Grafik ------------------------------------------------------------------------
RENK_SECILEN, RENK_DIGER = "#257de0", "#b9bec4"
EN_AZ_SATIR = 5
MUREKKEP, SOLUK = "#191919", "#666666"
PANEL_NOTU = {
    OYUNCU: "F1, 50 kare", ON_ISLEME: "iki oyuncu da bulundu, 46 kare",
    MODEL: "iki oyuncu da bulundu, 46 kare", IKILI: "iki oyuncu da bulundu, 58 ayrık kare; kesikli çizgi: hedef %70",
    KART: "makro F1, 56 pozisyon; kesikli çizgi: rastgele tahmin"}


def panel_ciz(eksen, parca: pd.DataFrame, asama: str) -> None:
    parca = parca.sort_values("deger", kind="stable")
    y = np.arange(len(parca))
    eksen.barh(y, parca["deger"], height=0.62, color=np.where(parca["secilen"], RENK_SECILEN, RENK_DIGER))
    aralikli = parca["alt_95"].notna().to_numpy()
    if aralikli.any():
        p = parca[aralikli]
        eksen.hlines(y[aralikli], p["alt_95"], p["ust_95"], color=MUREKKEP, linewidth=1.1, alpha=0.65)
    son = parca[["deger", "ust_95"]].max(axis=1)
    for yi, deger, x in zip(y, parca["deger"], son):
        eksen.text(x + 0.015, yi, f"{deger:.2f}".replace(".", ","), va="center", fontsize=9, color=MUREKKEP,
                   zorder=5, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    eksen.set_yticks(y, parca["yontem"], fontsize=9, color=MUREKKEP)
    eksen.set_xlim(0, 1)
    bosluk = max(0.0, EN_AZ_SATIR - len(parca))          # az çubuklu panelde çubuklar aşırı kalınlaşmasın
    eksen.set_ylim(-0.6 - bosluk, len(parca) - 0.4)
    eksen.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0,25", "0,50", "0,75", "1"], fontsize=8, color=SOLUK)
    eksen.set_title(f"{asama}\n", fontsize=11, color=MUREKKEP, loc="left", fontweight="bold")
    eksen.text(0, 1.02, PANEL_NOTU[asama], transform=eksen.transAxes, fontsize=8.5, color=SOLUK)
    for kenar in ("top", "right", "bottom"):
        eksen.spines[kenar].set_visible(False)
    eksen.spines["left"].set_color("#999999")
    eksen.tick_params(length=0)
    eksen.xaxis.grid(True, color="#ececec", linewidth=0.8)
    eksen.set_axisbelow(True)


def grafik(tablo: pd.DataFrame, yol: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, eksenler = plt.subplots(3, 2, figsize=(12.5, 10.5))
    for eksen, asama in zip(eksenler.flat, (OYUNCU, ON_ISLEME, MODEL, IKILI, KART)):
        panel_ciz(eksen, tablo[tablo["asama"] == asama], asama)
    eksenler[1, 1].axvline(H3_HEDEF, color=SOLUK, linewidth=1.2, linestyle="--")
    rastgele = tablo.loc[tablo["yontem"] == "Rastgele tahmin", "deger"].iloc[0]
    eksenler[2, 0].axvline(rastgele, color=SOLUK, linewidth=1.2, linestyle="--")

    bos = eksenler[2, 1]
    bos.axis("off")
    bos.legend(handles=[Patch(color=RENK_SECILEN, label="Son sistemde kullanılan"),
                        Patch(color=RENK_DIGER, label="Karşılaştırılan")],
               loc="upper left", frameon=False, fontsize=10)
    bos.text(0.02, 0.68, "İnce çizgi: %95 güven aralığı.\n"
             "Aşamaların ölçüleri farklı,\npanelleri birbiriyle kıyaslamayın.\n"
             "1. aşama: Otsu yalnız sahaya bakar, onunla\nkıyaslanacak olan saha içi YOLO'dur.\n"
             "2. aşama: Gauss daha yüksek ama fark\nanlamlı değil (p = 0,34).\n"
             "3. aşama: MediaPipe en iyi ayarıyla 5/46 (0,11) buldu.\n"
             "4. aşama: çoklu bakış aynı 58 karede ikinci ölçümdür.\n"
             "5. aşama: lojistik regresyonun aralığı rastgele\ntahmini (0,33) içeriyor (p = 0,054).",
             transform=bos.transAxes, va="top", fontsize=9.5, color=SOLUK, linespacing=1.6)
    fig.suptitle("Her aşamada denenen yöntemler", fontsize=14, color=MUREKKEP, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.98), h_pad=2.0, w_pad=2.5)
    yol.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def main() -> None:
    tablo = karsilastirma_tablosu()
    tablo.round(3).to_csv(CIKTI_CSV, index=False, encoding="utf-8-sig")
    grafik(tablo, CIKTI_PNG)
    for asama, parca in tablo.groupby("asama", sort=False):
        print(f"\n{asama}  ({parca['olcu'].iloc[0]}, n={parca['n'].iloc[0]})")
        print(parca[["yontem", "deger", "alt_95", "ust_95", "secilen"]].round(3).to_string(index=False))
    print(f"\n{CIKTI_CSV.name}, {CIKTI_PNG.name} yazıldı.")


if __name__ == "__main__":
    main()
