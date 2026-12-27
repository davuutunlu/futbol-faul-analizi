"""İyileştirme turu, 3. fikir: SAHA DIŞI ELEME + TOPA YAKINLIK (B2: birleşik kural, B3: ölçüm).

B1 (saha_disi_teshis.py): saha dışı eleme doğru ama küçük (seçilen ikili saha dışı 17/569, doğrulamada 1;
gerçek faul ikilisi elenen 0/29). Bu yüzden tek başına değil, topa yakınlığın üstüne kurulur.

Sabit kural (B1'den; eğitim + doğrulamada yeni seçim yapılmadı):
  1. Bütün ikililer (aday_ikililer, sınırsız) kurulur.
  2. İki iskeletinden biri saha dışında olan ikili elenir (ayak: iskelet kutusunun alt ortası; saha_maskesi
     iskeletin kendi karesinde). Maske bulunamazsa ikili kalır. Hiç ikili kalmazsa eleme yapılmaz.
  3. Kalanlar topa yakınlık kuralıyla sıralanır (top_bulma.topa_gore_sirala; top yoksa eski sıra).
Taban: topa yakınlık (ozellikler_top.csv); GPU yalnız birleşik listenin topa yakınlık listesinden farklı
olduğu pozisyonlarda çalışır. Gürültü kontrolü topa yakınlık adaylarıyla ozellikler_top.csv'ye karşı yapılır.

Çıktılar: 5_sonuclar/tablolar/ozellikler_saha_top.csv (pozisyon bazında, NDA), iyilestirme_saha_top.csv (özet).

Çalıştırma (PowerShell, proje klasöründe):
  python 3_kod/8_iyilestirme/saha_disi_elemesi.py --say
  & "$env:USERPROFILE\\futbol_veri\\gpu_env\\Scripts\\python.exe" 3_kod/8_iyilestirme/saha_disi_elemesi.py --ozellik
  python 3_kod/8_iyilestirme/saha_disi_elemesi.py --karsilastir   (B3: eski / topa yakınlık / birleşik)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

KOD_KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOD_KOK / "8_iyilestirme"))
import aday_degisikligi as ad  # noqa: E402
import top_bulma as tb  # noqa: E402
from saha_disi_teshis import SahaOnbellegi, ikili_disarida  # noqa: E402
from tum_pozisyonlar import aday_ikililer  # noqa: E402

OLCU = "ayak"
TABAN_CSV = tb.YENI_CSV                                    # ozellikler_top.csv
YENI_CSV = tb.TABLO_KOK / "ozellikler_saha_top.csv"
OZET_CSV = tb.TABLO_KOK / "iyilestirme_saha_top.csv"


def saha_top_adaylari_fn(top_yolu: Path = tb.TOP_CSV):
    toplar = tb.kural_toplari(top_yolu)
    sahalar: dict[str, SahaOnbellegi] = {}

    def aday_fn(aid: str, pozlar, kare_no, kw: int, kh: int) -> list[tuple[int, int]]:
        saha = sahalar.setdefault(aid, SahaOnbellegi(aid))
        hepsi_ = aday_ikililer(pozlar, kare_no, kw, kh, adet=10 ** 6)
        icerde = [ab for ab in hepsi_ if ikili_disarida(ab[0], ab[1], pozlar, kare_no, saha, OLCU) is not True]
        return tb.topa_gore_sirala(icerde or hepsi_, pozlar, toplar.get(aid), kw, kh)

    return aday_fn


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--say", action="store_true")
    ap.add_argument("--ozellik", action="store_true")
    ap.add_argument("--karsilastir", action="store_true")
    arg = ap.parse_args()
    if arg.say:
        ad.say(saha_top_adaylari_fn(), tb.top_adaylari_fn(), TABAN_CSV)
    if arg.ozellik:
        ad.yeniden_hesapla(saha_top_adaylari_fn(), YENI_CSV, tb.top_adaylari_fn(), TABAN_CSV)
    if arg.karsilastir:
        ad.coklu_karsilastir([("eski", ad.ESKI_CSV), ("topa_yakinlik", TABAN_CSV),
                              ("saha_disi_ve_top", YENI_CSV)], OZET_CSV)


if __name__ == "__main__":
    main()
