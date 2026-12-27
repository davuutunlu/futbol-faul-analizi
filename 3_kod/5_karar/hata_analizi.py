"""4. hafta, 6. gün: test kümesinde hata analizine başlangıç (5. haftaya hazırlık, H5).

YENİ ÖLÇÜM YOK. 5. günde sabitlenen yöntemlerin (uzman kural, LR) test tahminleri yalnız AÇIKLANIR:
  - LR aynı ayarlarla (C=10, yalnız eğitim) yeniden kurulur; tahminlerin 5. gündeki test_tahminleri.csv
    ile birebir aynı olduğu kontrol edilir (aynı değilse durur).
  - Her test pozisyonu için: hakem kartı, LR tahmini ve sınıf olasılıkları, kural tahmini, LR'yi o karara
    en çok iten 3 özellik (katkı = (katsayı[tahmin] − katsayıların sınıf ortalaması) × özellik değeri).
  - Otomatik etiketler (eşikler EĞİTİM kümesinden, teste göre ayarlanmaz):
      eksik ölçüm  : en az bir eksiklik bayrağı (nokta görünmedi, değer ortancayla dolduruldu)
      kısa iz      : iz_orani < eğitimin alt çeyreği (iki oyuncu 13 karenin azında birlikte izlendi)
      ikili uzak   : min_mesafe_boy > eğitimin üst %10'u (seçilen ikili temasta görünmüyor: yanlış ikili şüphesi)
      2./3. aday   : düşme ipucu en yakın ikiliyi değil 2. ya da 3. adayı seçti
      LR kararsız  : en yüksek LR olasılığı < 0,45
      iç içe ikili : seçilen ikilinin iskelet kutuları örtüşüyor (kesişim / küçük kutu > yolo_poz.AYNI_KUTU_ORANI).
                     İki anlamı olabilir: gerçekten iç içe geçmiş faul ikilisi YA DA aynı oyuncunun iki kez bulunması
                     (görsellerde görüldü). Otomatik ayrılamadı (eklem uzaklığı da ayırmadı); ayrım gözle yapılır.
  - Hata türü: komşu sınıf (kart yok↔sarı, sarı↔kırmızı) / uzak sınıf (kart yok↔kırmızı).
  - Kısayol kontrolü (3. günün uyarısı): LR'nin kırmızı dediği pozisyonlarda eksiklik bayrağı oranı.
  - Görseller: faul anı karesi (075) üzerinde bütün iskeletler gri, seçilen faul ikilisi renkli; yanda
    ikilinin büyütülmüş görüntüsü; altta kararlar ve gerekçe. Not: iskeletler tum_pozisyonlar.py'nin 075.
    karede kaydettiği aday ikililerdir (özellikler 13 kare izlenerek çıkarıldı, izler kaydedilmedi).

  - Gözle sınıflama (elle, görsellere bakılarak): 5_sonuclar/tablolar/hata_gozle_siniflama.csv
      ayni_kisi    : iki iskelet aynı oyuncunun üstünde (tek oyuncu iki kez bulunmuş)
      yanlis_ikili : farklı oyuncular ama faul ikilisi değil (ör. hakem) ya da temas görünmüyor
      belirsiz     : bulanık / temas öncesi-sonrası, karar verilemedi
      dogru_ikili  : seçilen ikili faulün iki oyuncusu
    Dosya varsa LR doğru/yanlış ile çapraz tablo ve Fisher testi yazdırılır.

Çıktılar:
  5_sonuclar/tablolar/hata_analizi.csv   (pozisyon başına; görüntü yok, OneDrive'a girebilir)
  5_sonuclar/tablolar/hata_ozet.csv      (etiket başına LR hata oranı, hata türleri)
  %USERPROFILE%\\futbol_veri\\hata_ornekleri\\*.jpg   (NDA: MVFoul karesi içerir, OneDrive dışı)
Çalıştırma (PowerShell, proje klasöründe; ~30 sn, GPU gerekmez):
  python 3_kod/5_karar/hata_analizi.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.linear_model import LogisticRegression

KOD_KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOD_KOK / "5_karar"))
sys.path.insert(0, str(KOD_KOK / "4_vucut_noktalari"))
from faul_bolgesi_denemesi import KARE_KOK, TEMAS_KARESI, VERI_KOK  # noqa: E402
from nokta_denemesi import GORUNURLUK_ESIGI, ISKELET  # noqa: E402
from test_olc import LR, LR_C, UZMAN, tahmin_et  # noqa: E402
from tum_pozisyonlar import POZ_KOK  # noqa: E402
from yolo_poz import AYNI_KUTU_ORANI  # noqa: E402
from veri_hazirla import SINIF_ADI, SINIFLAR, TABLO_KOK, TEMAS, hazirla  # noqa: E402

GORSEL_KOK = VERI_KOK / "hata_ornekleri"          # NDA: OneDrive dışı
TAHMIN_CSV = TABLO_KOK / "test_tahminleri.csv"
GOZLE_CSV = TABLO_KOK / "hata_gozle_siniflama.csv"     # elle; script yazmaz, yalnız okur
KARARSIZ_ESIK = 0.45
KISA_IZ_YUZDELIK = 25
UZAK_IKILI_YUZDELIK = 90
EN_COK_KATKI = 3
MIN_KATKI = 0.01                                  # bundan küçük katkılar gerekçe sayılmaz

TAM_GENISLIK = 960                                # tam karenin görseldeki genişliği (720p → 960x540)
YAKIN_BOY = 540                                   # büyütülmüş ikili görüntüsünün yüksekliği
YAKIN_PAY = 0.6                                   # ikili kutusunun çevresine eklenen pay (kutu boyutuna oranla)
METIN_YUKSEKLIK = 190
RENK_GRI, RENK_A, RENK_B = (150, 150, 150), (60, 60, 255), (255, 170, 40)    # BGR
KART_RENK = {"kart_yok": (90, 160, 90), "sari": (30, 200, 240), "kirmizi": (40, 40, 220)}  # BGR
FONT = "C:/Windows/Fonts/arial.ttf"
FONT_KALIN = "C:/Windows/Fonts/arialbd.ttf"


# --- Tahminler ve gerekçeler ------------------------------------------------------
def lr_kur(veri) -> LogisticRegression:
    """5. gündeki LR'nin aynısı (test_olc.tahmin_et ile aynı ayarlar, yalnız eğitim)."""
    return LogisticRegression(C=LR_C, class_weight="balanced", max_iter=5000).fit(veri.egitim.X, veri.egitim.y)


def tahminleri_dogrula(veri, tahminler: dict[str, np.ndarray]) -> None:
    """Yeniden üretilen tahminler 5. günün kaydıyla aynı olmalı: aynı değilse açıklanan model başka modeldir."""
    kayit = pd.read_csv(TAHMIN_CSV)
    if kayit["aksiyon_id"].tolist() != veri.test.kimlik:
        raise ValueError("test_tahminleri.csv sırası hazirla() ile farklı")
    for ad in (UZMAN, LR):
        yeni = [SINIFLAR[c] for c in tahminler[ad]]
        if kayit[ad].tolist() != yeni:
            raise ValueError(f"{ad}: yeniden üretilen tahminler 5. günün kaydından farklı")


def katkilar(lr: LogisticRegression, x: np.ndarray, sinif: int, sutunlar: list[str]) -> list[tuple[str, float]]:
    """Tahmin edilen sınıfa iten en büyük EN_COK_KATKI özellik (pozitif katkılar, büyükten küçüğe)."""
    goreli = lr.coef_[sinif] - lr.coef_.mean(axis=0)
    katki = goreli * x
    sira = [i for i in np.argsort(-katki) if katki[i] >= MIN_KATKI][:EN_COK_KATKI]
    return [(sutunlar[i], float(katki[i])) for i in sira]


def hata_turu(gercek: int, tahmin: int) -> str:
    if gercek == tahmin:
        return "doğru"
    return "uzak sınıf" if abs(gercek - tahmin) == 2 else "komşu sınıf"


def etiket_esikleri(ham: pd.DataFrame) -> dict[str, float]:
    egitim = ham[ham["kume"] == "egitim"]
    return {"kisa_iz": float(np.nanpercentile(egitim["iz_orani"], KISA_IZ_YUZDELIK)),
            "uzak_ikili": float(np.nanpercentile(egitim["min_mesafe_boy"], UZAK_IKILI_YUZDELIK))}


def ikili_pozlari(aid: str, secilen: int) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]] | None:
    """Seçilen faul ikilisinin iki iskeleti + 075'teki diğer iskeletler; npz yoksa None."""
    yol = POZ_KOK / f"{aid}.npz"
    if not yol.exists():
        return None
    with np.load(yol) as d:
        pozlar, kare_no, adaylar = d["pozlar"], d["kare_no"], d["adaylar"]
    i, j = (int(v) for v in adaylar[secilen])
    digerleri = [p for k, p in enumerate(pozlar) if k not in (i, j) and kare_no[k] == TEMAS_KARESI]
    return pozlar[i], pozlar[j], digerleri


def kutu_ortusmesi(a: np.ndarray, b: np.ndarray) -> float:
    """İki iskeletin görünür nokta kutuları: kesişim / küçük kutunun alanı (yolo_poz'daki aynı kişi ölçüsü)."""
    kutular = []
    for p in (a, b):
        nok = p[p[:, 2] >= GORUNURLUK_ESIGI, :2]
        if len(nok) < 2:
            return 0.0
        kutular.append((*nok.min(axis=0), *nok.max(axis=0)))
    (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = kutular
    kesisim = max(0.0, min(ax1, bx1) - max(ax0, bx0)) * max(0.0, min(ay1, by1) - max(ay0, by0))
    kucuk = min((ax1 - ax0) * (ay1 - ay0), (bx1 - bx0) * (by1 - by0))
    return float(kesisim / kucuk) if kucuk > 0 else 0.0


def etiketler(satir: pd.Series, eksik_var: bool, lr_guven: float, esik: dict[str, float],
              ortusme: float) -> list[str]:
    secim = [("iç içe ikili", ortusme > AYNI_KUTU_ORANI),
             ("eksik ölçüm", eksik_var),
             ("kısa iz", satir["iz_orani"] < esik["kisa_iz"]),
             ("ikili uzak", satir["min_mesafe_boy"] > esik["uzak_ikili"]),
             ("2./3. aday", satir["secilen_aday"] > 0),
             ("LR kararsız", lr_guven < KARARSIZ_ESIK)]
    return [ad for ad, var in secim if var]


def analiz_tablosu(veri, lr, tahminler) -> tuple[pd.DataFrame, dict[str, float]]:
    test = veri.ham[veri.ham["kume"] == "test"].reset_index(drop=True)
    olasilik = lr.predict_proba(veri.test.X)
    bayrak_i = [i for i, s in enumerate(veri.sutunlar) if s.startswith("eksik_")]
    esik = etiket_esikleri(veri.ham)
    satirlar = []
    for i, satir in test.iterrows():
        g, t = int(veri.test.y[i]), int(tahminler[LR][i])
        eksik = [veri.sutunlar[j] for j in bayrak_i if veri.test.X[i, j] == 1]
        ikili = ikili_pozlari(satir["aksiyon_id"], int(satir["secilen_aday"]))
        ortusme = kutu_ortusmesi(ikili[0], ikili[1]) if ikili else 0.0
        satirlar.append({
            "aksiyon_id": satir["aksiyon_id"], "gercek": SINIFLAR[g], "lr": SINIFLAR[t],
            "uzman_kural": SINIFLAR[int(tahminler[UZMAN][i])], "lr_hata_turu": hata_turu(g, t),
            **{f"p_{s}": round(float(olasilik[i, k]), 3) for k, s in enumerate(SINIFLAR)},
            "lr_gerekce": "; ".join(f"{a} ({v:+.2f})" for a, v in katkilar(lr, veri.test.X[i], t, veri.sutunlar)),
            "eksik_bayraklar": ", ".join(eksik),
            "ikili_ortusme": round(ortusme, 2),
            "etiketler": ", ".join(etiketler(satir, bool(eksik), float(olasilik[i].max()), esik, ortusme)),
            "secilen_aday": int(satir["secilen_aday"]),
        })
    return pd.DataFrame(satirlar), esik


# --- Özet --------------------------------------------------------------------------
ETIKETLER = ("iç içe ikili", "eksik ölçüm", "kısa iz", "ikili uzak", "2./3. aday", "LR kararsız")


def ozet_tablosu(tablo: pd.DataFrame) -> pd.DataFrame:
    """Her etiket için: kaç pozisyon, LR hata oranı (etiketli / etiketsiz)."""
    hatali = tablo["lr_hata_turu"] != "doğru"
    satirlar = [{"grup": "tümü", "n": len(tablo), "lr_hata": int(hatali.sum()),
                 "lr_hata_orani": round(hatali.mean(), 3)}]
    for et in ETIKETLER:
        var = tablo["etiketler"].str.contains(et, regex=False)
        for ad, maske in ((et, var), (f"{et} değil", ~var)):
            satirlar.append({"grup": ad, "n": int(maske.sum()), "lr_hata": int(hatali[maske].sum()),
                             "lr_hata_orani": round(hatali[maske].mean(), 3) if maske.any() else np.nan})
    for tur in ("komşu sınıf", "uzak sınıf"):
        n = int((tablo["lr_hata_turu"] == tur).sum())
        satirlar.append({"grup": f"hata türü: {tur}", "n": n, "lr_hata": n, "lr_hata_orani": np.nan})
    return pd.DataFrame(satirlar)


def kisayol_kontrolu(veri, lr) -> str:
    """LR 'kırmızı' dediğinde eksiklik bayrağı daha mı sık? Eğitimde (çok veri) ve testte."""
    satirlar = []
    for ad, kume in (("eğitim", veri.egitim), ("test", veri.test)):
        bayrak = kume.X[:, [i for i, s in enumerate(veri.sutunlar) if s.startswith("eksik_")]].max(axis=1) == 1
        kirmizi = lr.predict(kume.X) == SINIFLAR.index("kirmizi")
        satirlar.append(f"  {ad}: LR kırmızı dediğinde bayrak oranı {bayrak[kirmizi].mean():.2f} "
                        f"(n={kirmizi.sum()}), diğerlerinde {bayrak[~kirmizi].mean():.2f} (n={(~kirmizi).sum()}); "
                        f"gerçek kırmızılarda {bayrak[kume.y == 2].mean():.2f}")
    return "\n".join(satirlar)


def gozle_karsilastir(tablo: pd.DataFrame) -> str:
    """Elle yapılan ikili sınıflaması ile LR doğruluğu: yanlış ikilide LR daha mı çok yanılıyor?"""
    from scipy.stats import fisher_exact

    if not GOZLE_CSV.exists():
        return f"  ({GOZLE_CSV.name} yok: gözle sınıflama yapılmamış)"
    gozle = pd.read_csv(GOZLE_CSV)
    birlesik = tablo.merge(gozle, on="aksiyon_id", how="inner")
    if len(birlesik) != len(tablo):
        raise ValueError(f"{GOZLE_CSV.name}: {len(tablo)} pozisyonun {len(birlesik)} tanesi eşleşti")
    dogru = birlesik["lr_hata_turu"] == "doğru"
    capraz = pd.crosstab(birlesik["ikili_gozle"], dogru.map({True: "LR doğru", False: "LR yanlış"}), margins=True)
    yanlis_ikili = birlesik["ikili_gozle"].isin(["ayni_kisi", "yanlis_ikili"])
    dogru_ikili = birlesik["ikili_gozle"] == "dogru_ikili"
    dort = [[int((~dogru & yanlis_ikili).sum()), int((dogru & yanlis_ikili).sum())],
            [int((~dogru & dogru_ikili).sum()), int((dogru & dogru_ikili).sum())]]
    _, p = fisher_exact(dort)
    ic_ice = pd.crosstab(birlesik["ikili_gozle"], birlesik["etiketler"].str.contains("iç içe", regex=False))
    return (capraz.to_string() + f"\n  LR hata oranı: yanlış ikili {dort[0][0]}/{sum(dort[0])}, "
            f"doğru ikili {dort[1][0]}/{sum(dort[1])} (Fisher p = {p:.2f})\n"
            "  Otomatik 'iç içe ikili' etiketi (sütun True) ile gözle sınıflama:\n" + ic_ice.to_string())


# --- Görsel ------------------------------------------------------------------------
def iskelet_ciz(kare: np.ndarray, poz: np.ndarray, renk, kalinlik: int,
                kaydir: tuple[float, float] = (0.0, 0.0), olcek: float = 1.0) -> None:
    """İskeleti çizer; noktalar önce kaydir kadar kaydırılıp olcek ile büyütülür (kırpılmış görüntü için)."""
    xy = (poz[:, :2] - np.array(kaydir)) * olcek
    gorunur = poz[:, 2] >= GORUNURLUK_ESIGI
    for a, b in ISKELET:
        if gorunur[a] and gorunur[b]:
            cv2.line(kare, tuple(int(v) for v in xy[a]), tuple(int(v) for v in xy[b]), renk, kalinlik, cv2.LINE_AA)
    for (x, y), g in zip(xy, gorunur):
        if g:
            cv2.circle(kare, (int(x), int(y)), kalinlik + 1, renk, -1, cv2.LINE_AA)


def ikili_kutusu(pozlar: list[np.ndarray], boyut: tuple[int, int]) -> tuple[int, int, int, int]:
    """İki iskeletin görünür noktalarını içine alan, pay eklenmiş, kare sınırında kırpılmış kutu."""
    nok = np.concatenate([p[p[:, 2] >= GORUNURLUK_ESIGI, :2] for p in pozlar])
    (x0, y0), (x1, y1) = nok.min(axis=0), nok.max(axis=0)
    kenar = max(x1 - x0, y1 - y0) * (1 + YAKIN_PAY)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = boyut
    return (int(max(cx - kenar / 2, 0)), int(max(cy - kenar / 2, 0)),
            int(min(cx + kenar / 2, w)), int(min(cy + kenar / 2, h)))


def cizimli_kareler(aid: str, secilen: int) -> tuple[np.ndarray, np.ndarray] | None:
    """(tam kare, büyütülmüş ikili) BGR; kare ya da iskelet yoksa None."""
    kare = cv2.imread(str(KARE_KOK / aid / f"kare_{TEMAS_KARESI:03d}.jpg"))
    ikili = ikili_pozlari(aid, secilen)
    if kare is None or ikili is None:
        return None
    a, b, digerleri = ikili
    x0, y0, x1, y1 = ikili_kutusu([a, b], kare.shape[1::-1])
    olcek = YAKIN_BOY / (y1 - y0)
    yakin = cv2.resize(kare[y0:y1, x0:x1], (int(olcek * (x1 - x0)), YAKIN_BOY), interpolation=cv2.INTER_CUBIC)
    for hedef, kalin, kaydir, o in ((kare, 1, (0, 0), 1.0), (yakin, 2, (x0, y0), olcek)):
        for p in digerleri:
            iskelet_ciz(hedef, p, RENK_GRI, 1, kaydir, o)
        iskelet_ciz(hedef, a, RENK_A, kalin, kaydir, o)
        iskelet_ciz(hedef, b, RENK_B, kalin, kaydir, o)
    cv2.rectangle(kare, (x0, y0), (x1, y1), (255, 255, 255), 1)
    tam = cv2.resize(kare, (TAM_GENISLIK, int(TAM_GENISLIK * kare.shape[0] / kare.shape[1])),
                     interpolation=cv2.INTER_AREA)
    return tam, yakin


def metin_satirlari(s: pd.Series, olcum: pd.Series) -> list[str]:
    temas = ", ".join(t.replace("temas_", "") for t in TEMAS if olcum[t] == 1) or "yok"
    return [
        f"Olasılıklar (LR): kart yok {s['p_kart_yok']:.2f} / sarı {s['p_sari']:.2f} / kırmızı {s['p_kirmizi']:.2f}"
        f"     LR hata türü: {s['lr_hata_turu']}",
        f"LR'yi bu karara iten: {s['lr_gerekce'] or '-'}",
        f"Ölçümler: temas {temas}, mesafe {olcum['min_mesafe_boy']:.2f} boy, ayak–kalça {olcum['max_ayak_kalca']:.2f}, "
        f"diz {olcum['min_diz_acisi']:.0f}°, eğim artışı {olcum['egim_artisi']:.1f}°, iz oranı {olcum['iz_orani']:.2f}",
        f"Etiketler: {s['etiketler'] or '-'}   |   Eksik (ortancayla dolduruldu): {s['eksik_bayraklar'] or '-'}",
        f"Kırmızı ve mavi iskelet: seçilen faul ikilisi ({s['secilen_aday'] + 1}. aday), gri: diğer kişiler, kare 075",
    ]


def gorsel_olustur(s: pd.Series, olcum: pd.Series, kareler: tuple[np.ndarray, np.ndarray]) -> Image.Image:
    tam, yakin = (Image.fromarray(cv2.cvtColor(k, cv2.COLOR_BGR2RGB)) for k in kareler)
    ust_y = max(tam.height, yakin.height)
    tuval = Image.new("RGB", (tam.width + yakin.width, 44 + ust_y + METIN_YUKSEKLIK), (20, 20, 20))
    tuval.paste(tam, (0, 44))
    tuval.paste(yakin, (tam.width, 44))
    ciz = ImageDraw.Draw(tuval)
    kalin, ince = ImageFont.truetype(FONT_KALIN, 22), ImageFont.truetype(FONT, 17)
    x = 10
    for etiket, sinif in ((s["aksiyon_id"] + "   Hakem:", s["gercek"]), ("LR:", s["lr"]), ("Uzman kural:", s["uzman_kural"])):
        ciz.text((x, 10), etiket, font=kalin, fill=(235, 235, 235))
        x += int(ciz.textlength(etiket, font=kalin)) + 8
        b, g, r = KART_RENK[sinif]
        ad = SINIF_ADI[sinif]
        genislik = int(ciz.textlength(ad, font=kalin)) + 16
        ciz.rectangle((x, 6, x + genislik, 38), fill=(r, g, b))
        ciz.text((x + 8, 10), ad, font=kalin, fill=(15, 15, 15))
        x += genislik + 24
    for k, satir in enumerate(metin_satirlari(s, olcum)):
        ciz.text((10, 44 + ust_y + 10 + 34 * k), satir, font=ince, fill=(225, 225, 225))
    return tuval


def gorselleri_yaz(tablo: pd.DataFrame, ham: pd.DataFrame) -> int:
    GORSEL_KOK.mkdir(parents=True, exist_ok=True)
    for eski in GORSEL_KOK.glob("*.jpg"):
        eski.unlink()
    olcumler = ham.set_index("aksiyon_id")
    yazilan = 0
    for _, s in tablo.iterrows():
        kareler = cizimli_kareler(s["aksiyon_id"], s["secilen_aday"])
        if kareler is None:
            print(f"  uyarı: {s['aksiyon_id']} için kare ya da iskelet yok, görsel atlandı")
            continue
        durum = "dogru" if s["lr_hata_turu"] == "doğru" else "hata"
        ad = f"{durum}_hakem-{s['gercek']}_LR-{s['lr']}_{s['aksiyon_id'].split('/')[-1]}.jpg"
        gorsel_olustur(s, olcumler.loc[s["aksiyon_id"]], kareler).save(GORSEL_KOK / ad, quality=90)
        yazilan += 1
    return yazilan


# --- Ana akış ----------------------------------------------------------------------
def main() -> None:
    veri = hazirla()
    tahminler, _ = tahmin_et(veri)
    tahminleri_dogrula(veri, tahminler)
    lr = lr_kur(veri)
    if not np.array_equal(lr.predict(veri.test.X), tahminler[LR]):
        raise ValueError("lr_kur() ile tahmin_et() LR tahminleri farklı")

    tablo, esik = analiz_tablosu(veri, lr, tahminler)
    ozet = ozet_tablosu(tablo)
    tablo.to_csv(TABLO_KOK / "hata_analizi.csv", index=False, encoding="utf-8-sig")
    ozet.to_csv(TABLO_KOK / "hata_ozet.csv", index=False, encoding="utf-8-sig")
    yazilan = gorselleri_yaz(tablo, veri.ham)

    print(f"Tahminler 5. günün kaydıyla aynı (n={len(tablo)}). Etiket eşikleri (eğitimden): "
          f"kısa iz < {esik['kisa_iz']:.2f}, ikili uzak > {esik['uzak_ikili']:.2f} boy")
    print(ozet.to_string(index=False))
    print("\nKısayol kontrolü (eksiklik bayrağı):\n" + kisayol_kontrolu(veri, lr))
    print("\nGözle sınıflama:\n" + gozle_karsilastir(tablo))
    print("\nLR'nin en sık gerekçeleri (hatalı tahminlerde):")
    gerekce = tablo.loc[tablo["lr_hata_turu"] != "doğru", "lr_gerekce"].str.split("; ").explode()
    print(gerekce.str.replace(r" \(.*\)", "", regex=True).value_counts().head(8).to_string())
    print(f"\n{yazilan} görsel: {GORSEL_KOK}")


if __name__ == "__main__":
    main()
