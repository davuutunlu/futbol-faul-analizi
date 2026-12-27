"""İyileştirme turu, 1. fikir: aynı oyuncunun iki kopyasını aday ikililerden elemek ve etkisini ölçmek.

Kural (gözle onaydan, önceden sabit; `ayni_kisi_ornekleri.py` + `gozle_onay.py --grup ayni_kisi_egitim`):
  iki iskelet AYNI KİŞİ sayılır, eğer kopya ölçüsü < KOPYA_ESIK (iki iskelette de görünen noktaların ortanca
  uzaklığı / büyük kutu boyu) VE iki iskeletten biri parça (görünür nokta <= AZ_NOKTA, COCO'nun 17 noktasından).
  12 Ara, 97 eğitim + doğrulama görseli (92'si kesin cevaplı): 38 "aynı oyuncu"nun 24'ünü yakalar, 54 ayrı
  kişi ikilisinin 2'sini eler. 46 geliştirme karesindeki 29 gerçek faul ikilisinin hiçbirini elemez.
  Not: eşik aynı 92 cevapta seçildi; yarı bölme denemesinde başka yarıda yakalama ~%55, yanlış eleme ~%8.

Adımlar (yalnız --kume'deki pozisyonlar; varsayılan eğitim + doğrulama, test YOK):
  --say    (CPU) Kayıtlı iskeletlerden (pozlar/*.npz) aday ikililer yeniden kurulur, aynı-kişi ikilileri atlanır.
           Önce, kayıtlı ilk 3 adayın elemesiz yeniden kurulumla aynı çıktığı doğrulanır.
  --ozellik (GPU) Aday listesi DEĞİŞEN pozisyonlarda iz + seçim + özellikler yeniden hesaplanır (ozellikler.py'nin
           fonksiyonları); değişmeyenlerin satırı ozellikler.csv'den aynen alınır. GPU gürültüsünü görmek için
           değişmeyen GURULTU_SAYISI pozisyon da yeniden hesaplanıp eskisiyle karşılaştırılır.
           Çıktı: 5_sonuclar/tablolar/ozellikler_ayni_kisi.csv (pozisyon bazında, NDA: paylaşılmaz)
  --karsilastir (CPU) LR (C=10, dengeli; testteki modelin aynısı) eski ve yeni özelliklerle: eğitimde 5 katlı
           çapraz doğrulama (20 farklı karıştırma) ve eğitimde kurulup doğrulamada ölçülen makro F1.
           Çıktı: 5_sonuclar/tablolar/iyilestirme_ayni_kisi.csv (özet)
  (Düzenek aday_degisikligi.py'de, topa yakınlık fikriyle ortak.)
  12 Ara sonucu: ÇD makro F1 0,382 → 0,364 (20 karıştırmanın 18'inde kötü), doğrulama 0,375 → 0,360: benimsenmedi.

Çalıştırma (PowerShell, proje klasöründe):
  python 3_kod/8_iyilestirme/ayni_kisi_elemesi.py --say
  & "$env:USERPROFILE\\futbol_veri\\gpu_env\\Scripts\\python.exe" 3_kod/8_iyilestirme/ayni_kisi_elemesi.py --ozellik
  python 3_kod/8_iyilestirme/ayni_kisi_elemesi.py --karsilastir
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

KOD_KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOD_KOK / "8_iyilestirme"))
sys.path.insert(0, str(KOD_KOK / "4_vucut_noktalari"))
import aday_degisikligi as ad  # noqa: E402
import yolo_poz  # noqa: E402
from ayni_kisi_ornekleri import kopya_olcusu  # noqa: E402
from faul_bolgesi_denemesi import TABLO_KOK  # noqa: E402
from nokta_denemesi import GORUNURLUK_ESIGI  # noqa: E402
from tum_pozisyonlar import ADAY_SAYISI, aday_ikililer  # noqa: E402

KOPYA_ESIK = 0.18
AZ_NOKTA = 6
YENI_CSV = TABLO_KOK / "ozellikler_ayni_kisi.csv"
OZET_CSV = TABLO_KOK / "iyilestirme_ayni_kisi.csv"


def gorunur_nokta(p: np.ndarray) -> int:
    return int(sum(p[i, 2] >= GORUNURLUK_ESIGI for i in yolo_poz.COCO_MP))


def ayni_kisi_mi(a: np.ndarray, b: np.ndarray) -> bool:
    olcu = kopya_olcusu(a, b)
    return bool(olcu < KOPYA_ESIK) and min(gorunur_nokta(a), gorunur_nokta(b)) <= AZ_NOKTA   # NaN < x: False


def elemeli_adaylar(aid: str, pozlar, kare_no, kw: int, kh: int) -> list[tuple[int, int]]:
    """aday_ikililer'in sırası korunur; aynı-kişi ikilileri atlanıp ilk ADAY_SAYISI alınır."""
    hepsi = aday_ikililer(pozlar, kare_no, kw, kh, adet=10 ** 6)
    return [(i, j) for i, j, _ in hepsi if not ayni_kisi_mi(pozlar[i], pozlar[j])][:ADAY_SAYISI]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--say", action="store_true")
    ap.add_argument("--ozellik", action="store_true")
    ap.add_argument("--karsilastir", action="store_true")
    arg = ap.parse_args()
    if arg.say:
        ad.say(elemeli_adaylar)
    if arg.ozellik:
        ad.yeniden_hesapla(elemeli_adaylar, YENI_CSV)
    if arg.karsilastir:
        ad.karsilastir(YENI_CSV, OZET_CSV, "ayni_kisi_elemeli")


if __name__ == "__main__":
    main()
