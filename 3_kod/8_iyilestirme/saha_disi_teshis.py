"""İyileştirme turu, 3. fikir: SAHA DIŞI KİŞİLERİ ELEMEK. B1: teşhis (yalnız okuma, GPU yok, test yok).

Neden: oyuncu tespitinde tüm karedeki 275 yanlış alarmın 230'u saha dışı (fotoğrafçı, antrenör, güvenlik);
örnek: reklam panosundaki iskelet (pozisyon kimliği plan dosyasında). Soru: faul ikilisi seçilirken bu kişiler gerçekten
seçiliyor mu? Çok az pozisyonda seçiliyorsa fikir kart kararını değiştiremez ve B2'ye geçilmez.

Saha: on_isleme.saha_maskesi(kare).saha_bolgesi (yeşilin dışbükey zarfı; oyuncu tespitindeki "saha içi"
kıyasıyla aynı maske), iskeletin KENDİ karesinde (komşu kareden gelen iskeletler için o kare) hesaplanır.
İskeletin saha içinde olup olmadığı iki noktayla ölçülür:
  ayak  : iskelet kutusunun alt orta noktası (kişinin bastığı yer; asıl ölçü)
  merkez: kutu merkezi (oyuncu tespitindeki saha_icindekiler ile aynı)
Bir ikili "saha dışı" sayılır: iki iskeletten en az biri saha dışında.

Ölçülenler (eğitim + doğrulama):
  - iskeletlerin kaçı saha dışı; saha maskesi bulunamayan kare sayısı
  - ilk aday (adaylar[0]), seçilen aday (ozellikler.csv secilen_aday) ve ilk 3 adaydan herhangi biri saha dışı mı
  - Güvenlik: 46 elle işaretli geliştirme karesinden test olmayanlarda GERÇEK faul ikilisinin saha dışı
    sayıldığı kare var mı (varsa kural gerçek faulü eler).
Çıktılar: 5_sonuclar/tablolar/iyilestirme_saha_disi_teshis.csv (özet, kimliksiz);
          futbol_veri/saha_disi_ornekleri/ (NDA): pozisyon bazında tablo + seçilen ikilisi saha dışı olan
          ilk ORNEK_SAYISI pozisyonun görseli (yeşil çizgi: saha sınırı, kırmızı: seçilen ikili).

Çalıştırma (PowerShell, proje klasöründe; CPU):
  & "$env:USERPROFILE\\futbol_veri\\gpu_env\\Scripts\\python.exe" 3_kod/8_iyilestirme/saha_disi_teshis.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

KOD_KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOD_KOK / "2_on_isleme"))
sys.path.insert(0, str(KOD_KOK / "4_vucut_noktalari"))
from faul_bolgesi_denemesi import (ETIKET_CSV, KARE_KOK, TABLO_KOK, VERI_KOK, eslestir,  # noqa: E402
                                   etiketleri_oku)
from on_isleme import saha_maskesi  # noqa: E402
from tum_pozisyonlar import POZ_KOK, iskelet_kutusu, secimi_oku  # noqa: E402

IZINLI_KUMELER = ("egitim", "dogrulama")
OZELLIK_CSV = TABLO_KOK / "ozellikler.csv"
OZET_CSV = TABLO_KOK / "iyilestirme_saha_disi_teshis.csv"
ORNEK_KOK = VERI_KOK / "saha_disi_ornekleri"     # NDA
ORNEK_SAYISI = 12
OLCULER = ("ayak", "merkez")


class SahaOnbellegi:
    """Pozisyon başına kare -> saha bölgesi (aynı kare bir kez hesaplanır)."""

    def __init__(self, aid: str):
        self.aid, self.bolgeler = aid, {}

    def bolge(self, kare_no: int) -> np.ndarray | None:
        if kare_no not in self.bolgeler:
            kare = cv2.imread(str(KARE_KOK / self.aid / f"kare_{kare_no:03d}.jpg"))
            b = None if kare is None else saha_maskesi(kare).saha_bolgesi
            self.bolgeler[kare_no] = b if b is not None and b.any() else None
        return self.bolgeler[kare_no]


def saha_icinde(p: np.ndarray, bolge: np.ndarray | None, olcu: str) -> bool | None:
    """None: ölçülemedi (kutu yok ya da saha maskesi yok)."""
    k = iskelet_kutusu(p)
    if k is None or bolge is None:
        return None
    h, w = bolge.shape[:2]
    x = min(max(k.x + k.w // 2, 0), w - 1)
    y = k.y + k.h if olcu == "ayak" else k.y + k.h // 2
    return bool(bolge[min(max(y, 0), h - 1), x])


def ikili_disarida(i: int, j: int, pozlar, kare_no, saha: SahaOnbellegi, olcu: str) -> bool | None:
    durum = [saha_icinde(pozlar[k], saha.bolge(kare_no[k]), olcu) for k in (i, j)]
    if any(d is False for d in durum):
        return True
    return None if any(d is None for d in durum) else False


def npz_oku(aid: str):
    yol = POZ_KOK / f"{aid}.npz"
    if not yol.exists():
        return None
    with np.load(yol) as d:
        return list(d["pozlar"]), [int(n) for n in d["kare_no"]], [tuple(int(v) for v in a) for a in d["adaylar"]]


def pozisyon_satiri(s: dict, secilen: int) -> dict | None:
    p = npz_oku(s["aksiyon_id"])
    if p is None:
        return None
    pozlar, kare_no, adaylar = p
    saha = SahaOnbellegi(s["aksiyon_id"])
    satir = {"aksiyon_id": s["aksiyon_id"], "kume": s["kume"], "kart": s["kart"], "aday_sayisi": len(adaylar),
             "secilen_aday": secilen, "iskelet": len(pozlar),
             "maske_yok": int(sum(saha.bolge(n) is None for n in set(kare_no)))}
    for olcu in OLCULER:
        icerde = [saha_icinde(pp, saha.bolge(n), olcu) for pp, n in zip(pozlar, kare_no)]
        satir[f"iskelet_disarida_{olcu}"] = sum(d is False for d in icerde)
        dis = [ikili_disarida(i, j, pozlar, kare_no, saha, olcu) for i, j in adaylar]
        satir[f"ilk_aday_disarida_{olcu}"] = bool(dis and dis[0])
        satir[f"secilen_disarida_{olcu}"] = bool(0 <= secilen < len(dis) and dis[secilen])
        satir[f"herhangi_aday_disarida_{olcu}"] = any(d is True for d in dis)
        satir[f"tum_adaylar_disarida_{olcu}"] = bool(dis) and all(d is True for d in dis)
    return satir


def gorsel_kaydet(aid: str, secilen_ikili: tuple[int, int], pozlar, kare_no) -> None:
    n = kare_no[secilen_ikili[0]]
    kare = cv2.imread(str(KARE_KOK / aid / f"kare_{n:03d}.jpg"))
    bolge = saha_maskesi(kare).saha_bolgesi
    konturlar, _ = cv2.findContours(bolge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(kare, konturlar, -1, (0, 220, 0), 2)
    for i in secilen_ikili:
        k = iskelet_kutusu(pozlar[i])
        cv2.rectangle(kare, (k.x - 3, k.y - 3), (k.x + k.w + 3, k.y + k.h + 3), (60, 60, 255), 2)
        cv2.circle(kare, (k.x + k.w // 2, k.y + k.h), 4, (0, 255, 255), -1)
    cv2.putText(kare, f"kare {n:03d}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imwrite(str(ORNEK_KOK / f"{aid.replace('/', '_')}.jpg"), kare)


def gelistirme_guvenligi(kume: dict[str, str]) -> dict[str, int]:
    """Elle işaretli geliştirme karelerinde (test yok) gerçek faul ikilisi saha dışı sayılıyor mu?"""
    sonuc = {"gelistirme_kare": 0, "gercek_ikili_eslesen": 0, "maske_yok": 0}
    sonuc.update({f"gercek_disarida_{o}": 0 for o in OLCULER})
    for aid, noktalar in etiketleri_oku(ETIKET_CSV).items():
        if kume.get(aid) not in IZINLI_KUMELER or (p := npz_oku(aid)) is None:
            continue
        pozlar, kare_no, _ = p
        sonuc["gelistirme_kare"] += 1
        fi = [i for i, n in enumerate(noktalar) if n.faul]
        es = eslestir(noktalar, pozlar)
        if len(fi) != 2 or not all(i in es for i in fi) or not all(iskelet_kutusu(pozlar[es[i]]) for i in fi):
            continue
        sonuc["gercek_ikili_eslesen"] += 1
        saha = SahaOnbellegi(aid)
        a, b = es[fi[0]], es[fi[1]]
        if saha.bolge(kare_no[a]) is None or saha.bolge(kare_no[b]) is None:
            sonuc["maske_yok"] += 1
        for o in OLCULER:
            sonuc[f"gercek_disarida_{o}"] += int(ikili_disarida(a, b, pozlar, kare_no, saha, o) is True)
    return sonuc


def main() -> None:
    secim = [s for s in secimi_oku() if s["kume"] in IZINLI_KUMELER]
    ozellik = pd.read_csv(OZELLIK_CSV, encoding="utf-8-sig").set_index("aksiyon_id")
    satirlar = []
    for n, s in enumerate(secim, start=1):
        secilen = int(ozellik.at[s["aksiyon_id"], "secilen_aday"]) if s["aksiyon_id"] in ozellik.index else -1
        if (r := pozisyon_satiri(s, secilen)) is not None:
            satirlar.append(r)
        print(f"\r  {n}/{len(secim)}", end="", flush=True)
    print()
    t = pd.DataFrame(satirlar)
    if t["kume"].eq("test").any():
        raise SystemExit("DURDU: test pozisyonu girdi")
    ORNEK_KOK.mkdir(parents=True, exist_ok=True)
    t.to_csv(ORNEK_KOK / "saha_disi_pozisyonlar.csv", index=False, encoding="utf-8")   # NDA (kimlik içerir)

    ozet = []
    for kume_adi, g in [("hepsi", t), *t.groupby("kume")]:
        r = {"kume": kume_adi, "pozisyon": len(g), "secilen_var": int((g["secilen_aday"] >= 0).sum()),
             "iskelet": int(g["iskelet"].sum()), "maske_yok_kare": int(g["maske_yok"].sum())}
        for o in OLCULER:
            r[f"iskelet_disarida_{o}"] = int(g[f"iskelet_disarida_{o}"].sum())
            for ad in ("ilk_aday", "secilen", "herhangi_aday", "tum_adaylar"):
                r[f"{ad}_disarida_{o}"] = int(g[f"{ad}_disarida_{o}"].sum())
        ozet.append(r)
    guvenlik = gelistirme_guvenligi({s["aksiyon_id"]: s["kume"] for s in secimi_oku()})
    ozet_t = pd.DataFrame(ozet)
    ozet_t.assign(**{f"gelistirme_{k}": v for k, v in guvenlik.items()}).to_csv(OZET_CSV, index=False,
                                                                                encoding="utf-8")
    print(ozet_t.T.to_string(header=False))
    print("Geliştirme kareleri (test yok):", guvenlik)

    ornek = t[t["secilen_disarida_ayak"]].head(ORNEK_SAYISI)
    for _, r in ornek.iterrows():
        pozlar, kare_no, adaylar = npz_oku(r["aksiyon_id"])
        gorsel_kaydet(r["aksiyon_id"], adaylar[int(r["secilen_aday"])], pozlar, kare_no)
    print(f"{len(ornek)} görsel -> {ORNEK_KOK}")


if __name__ == "__main__":
    main()
