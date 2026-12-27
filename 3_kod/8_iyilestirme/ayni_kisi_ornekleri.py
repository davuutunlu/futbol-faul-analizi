"""İyileştirme turu, 1. fikir: "aynı oyuncu" elemesi için gözle onay örnekleri (yalnız EĞİTİM + DOĞRULAMA).

Sorun: ikili puanı kutu merkezleri en yakın iki kişiyi seçiyor; aynı oyuncu iki kez bulunursa (iki pencereden iki
iskelet) bu "ikili" en iyi puanı alır. Test gözle onayında 56 pozisyonun 10'unda seçilen ikili tek oyuncuydu.
Ama gerçek faul ikilileri de iç içe: 46 geliştirme karesinde gerçek ikilinin "ortak nokta uzaklığı" 0,13'e
kadar iniyor. Eşik gözle onaydan seçilmeli; test etiketleri KULLANILMAZ.

Ölçü (iki iskelet aynı kişinin kopyası mı): ikisinde de görünen noktaların (en az 3) birbirine ortanca uzaklığı /
büyük iskelet kutusunun boyu. Kopyada ~0; ayrı iki oyuncuda büyük.

Ne yapar: eğitim + doğrulama pozisyonlarında SEÇİLEN ikilinin (ozellikler.csv secilen_aday) ölçüsünü hesaplar;
ölçüsü ALT_ESIK'ten küçük olanların hepsini + ALT_ESIK–UST_ESIK arasından KONTROL_SAYISI rastgele pozisyonu
(sabit tohum) alır ve her biri için görsel çizer: solda tam kare, sağda büyütülmüş ikili; kırmızı/mavi seçilen
ikili, gri aynı karedeki diğer kişiler. İskeletler HANGİ kareden geldiyse o kareye çizilir (075 olmayabilir).
Görselde ölçü, kart ya da kimlik yazmaz (kör onay). Liste: futbol_veri/ayni_kisi_ornekleri/liste.csv (NDA).

Sonra: python 3_kod/5_karar/gozle_onay.py --grup ayni_kisi_egitim  (cevaplar 5_sonuclar/tablolar/ayni_kisi_gozle_onay.csv)

Çalıştırma (PowerShell, proje klasöründe; GPU gerekmez, ~1 dk):
  python 3_kod/8_iyilestirme/ayni_kisi_ornekleri.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

KOD_KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOD_KOK / "5_karar"))
sys.path.insert(0, str(KOD_KOK / "4_vucut_noktalari"))
import yolo_poz  # noqa: E402
from faul_bolgesi_denemesi import KARE_KOK, TABLO_KOK, VERI_KOK  # noqa: E402
from hata_analizi import RENK_A, RENK_B, RENK_GRI, TAM_GENISLIK, YAKIN_BOY, ikili_kutusu, iskelet_ciz  # noqa: E402
from nokta_denemesi import GORUNURLUK_ESIGI  # noqa: E402
from tum_pozisyonlar import POZ_KOK, iskelet_kutusu  # noqa: E402

KUMELER = ("egitim", "dogrulama")          # test ASLA
ALT_ESIK = 0.20                            # bunun altındakilerin hepsi gösterilir
UST_ESIK = 0.45                            # kontrol örnekleri ALT_ESIK–UST_ESIK arasından
KONTROL_SAYISI = 25
MIN_ORTAK_NOKTA = 3
TOHUM = 209
ORNEK_KOK = VERI_KOK / "ayni_kisi_ornekleri"   # NDA: OneDrive dışı
LISTE_CSV = ORNEK_KOK / "liste.csv"
OZELLIK_CSV = TABLO_KOK / "ozellikler.csv"


def kopya_olcusu(a: np.ndarray, b: np.ndarray) -> float:
    """İki iskelette de görünen noktaların ortanca uzaklığı / büyük kutunun boyu; ölçülemezse NaN."""
    ka, kb = iskelet_kutusu(a), iskelet_kutusu(b)
    if ka is None or kb is None:
        return float("nan")
    ortak = [i for i in yolo_poz.COCO_MP if a[i, 2] >= GORUNURLUK_ESIGI and b[i, 2] >= GORUNURLUK_ESIGI]
    if len(ortak) < MIN_ORTAK_NOKTA:
        return float("nan")
    uzaklik = np.linalg.norm(a[ortak, :2] - b[ortak, :2], axis=1)
    return float(np.median(uzaklik)) / max(ka.h, kb.h, 1)


def secilen_ikili(aid: str, secilen: int) -> tuple[np.ndarray, np.ndarray, int, list[np.ndarray]] | None:
    """(iskelet A, iskelet B, kare no, aynı karedeki diğer iskeletler)."""
    yol = POZ_KOK / f"{aid}.npz"
    if not yol.exists():
        return None
    with np.load(yol) as d:
        pozlar, kare_no, adaylar = d["pozlar"], d["kare_no"], d["adaylar"]
    if secilen >= len(adaylar):
        return None
    i, j = (int(v) for v in adaylar[secilen])
    n = int(kare_no[i])
    digerleri = [p for k, p in enumerate(pozlar) if k not in (i, j) and int(kare_no[k]) == n]
    return pozlar[i], pozlar[j], n, digerleri


def olcumler() -> pd.DataFrame:
    oz = pd.read_csv(OZELLIK_CSV, encoding="utf-8-sig")
    oz = oz[oz["kume"].isin(KUMELER)]
    if oz["kume"].eq("test").any():
        raise SystemExit("DURDU: test pozisyonu listeye girdi")
    satirlar = []
    for aid, kume, secilen in zip(oz["aksiyon_id"], oz["kume"], oz["secilen_aday"]):
        ikili = secilen_ikili(aid, int(secilen))
        if ikili is not None:
            satirlar.append({"aksiyon_id": aid, "kume": kume, "kare": ikili[2],
                             "kopya_olcusu": kopya_olcusu(ikili[0], ikili[1])})
    return pd.DataFrame(satirlar)


def ornek_sec(tablo: pd.DataFrame) -> pd.DataFrame:
    alt = tablo[tablo["kopya_olcusu"] < ALT_ESIK].assign(grup="alt")
    aralik = tablo[(tablo["kopya_olcusu"] >= ALT_ESIK) & (tablo["kopya_olcusu"] < UST_ESIK)]
    secilen = sorted(random.Random(TOHUM).sample(list(aralik["aksiyon_id"]), min(KONTROL_SAYISI, len(aralik))))
    kontrol = aralik[aralik["aksiyon_id"].isin(secilen)].assign(grup="kontrol")
    return pd.concat([alt, kontrol]).sort_values("aksiyon_id").reset_index(drop=True)


def gorsel(aid: str, secilen: int) -> np.ndarray | None:
    ikili = secilen_ikili(aid, secilen)
    if ikili is None:
        return None
    a, b, n, digerleri = ikili
    kare = cv2.imread(str(KARE_KOK / aid / f"kare_{n:03d}.jpg"))
    if kare is None:
        return None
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
    yukseklik = max(tam.shape[0], yakin.shape[0])
    tuval = np.full((yukseklik, tam.shape[1] + yakin.shape[1], 3), 20, np.uint8)
    tuval[:tam.shape[0], :tam.shape[1]] = tam
    tuval[:yakin.shape[0], tam.shape[1]:] = yakin
    return tuval


def main() -> None:
    tablo = olcumler()
    olculen = tablo["kopya_olcusu"].notna()
    print(f"Eğitim + doğrulama: {len(tablo)} pozisyon, ölçülebilen {int(olculen.sum())}")
    for esik in (0.05, 0.10, 0.15, 0.20):
        print(f"  seçilen ikili ölçüsü < {esik:.2f}: {int((tablo['kopya_olcusu'] < esik).sum())}")
    ornek = ornek_sec(tablo)
    secilenler = pd.read_csv(OZELLIK_CSV, encoding="utf-8-sig").set_index("aksiyon_id")["secilen_aday"]
    ORNEK_KOK.mkdir(parents=True, exist_ok=True)
    for eski in ORNEK_KOK.glob("*.jpg"):
        eski.unlink()
    yazilan = []
    for aid in ornek["aksiyon_id"]:
        g = gorsel(aid, int(secilenler[aid]))
        if g is None:
            print(f"  UYARI: {aid} çizilemedi")
            continue
        cv2.imwrite(str(ORNEK_KOK / f"{aid.replace('/', '_')}.jpg"), g, [cv2.IMWRITE_JPEG_QUALITY, 92])
        yazilan.append(aid)
    ornek[ornek["aksiyon_id"].isin(yazilan)].to_csv(LISTE_CSV, index=False, encoding="utf-8")
    print(f"Örnek: {len(yazilan)} görsel ({int((ornek['grup'] == 'alt').sum())} alt + "
          f"{int((ornek['grup'] == 'kontrol').sum())} kontrol) -> {ORNEK_KOK}")


if __name__ == "__main__":
    main()
