"""İyileştirme turu, 2. fikir: TOPA YAKINLIK. 1. adım: top bulunabiliyor mu, faul ikilisi topa yakın mı?

Neden: test gözle onayında 56 seçilen ikilinin 16'sı "yanlış ikili" (faulün yanındaki başka oyuncular);
kullanıcı gözlemi: "faul büyük ihtimalle topun olduğu yerde". 1. fikir (aynı oyuncu elemesi) işe yaramadı,
çünkü yerine gelen ikili de çoğu zaman yandaki oyunculardı.

Top bulma: YOLO11m (COCO tespit modeli, sınıf 32 "sports ball"; poz modeli topu bilmiyor). Oyuncu tespitindeki
gibi 720p kare 3x2 örtüşen parçaya bölünüp her parça TOP_BOYUT px'e büyütülür (top ~8–15 px). Her karenin en
güvenli top tespiti kaydedilir. Varsayılan kareler 075, 073, 077, 071, 079 (--top-kareleri ile değişir).

--gelistirme: 46 elle işaretli geliştirme karesinden test olmayanlar (faul ikilisi biliniyor; kayıtlı iskeletler).
   Ölçülenler: top bulunan kare oranı; topun gerçek faul ikilisine ve seçilen ikiliye uzaklığı; "topa en yakın
   ikili" ve "puan + topa uzaklık" kurallarının 1. aday doğruluğu (şimdiki puanla karşılaştırma).
   Gözle kontrol görselleri: futbol_veri/top_ornekleri/ (NDA).
   12 Ara: 075 çevresinde top çoğu zaman DOĞRU bulunuyor ama temas anında top faulden çoktan uzaklaşmış
   (pas / dokunuş sonrası faul); 071–079 topuyla kural her güven eşiğinde 1. aday doğruluğunu düşürdü.
   Temastan ÖNCE (063→069, en erken kare önce) ve güven >= 0,4: 12 karenin 7'sinde top gerçek ikiliye < 1 boy;
   "puan + 1 × topa uzaklık" 1. aday doğrusu bu karelerde 7 → 9 (29 karede 16 → 18; küçük örnek, varyant
   seçimi geliştirme karelerinde yapıldı).

Sabit kural (geliştirme karelerinde seçildi, eğitim + doğrulamada sınanır): 063, 065, 067, 069 sırasıyla
güveni >= KURAL_GUVEN olan İLK top alınır; varsa bütün ikililer "ikili puanı + KURAL_AGIRLIK × topa uzaklık"
ile sıralanıp ilk 3 aday olur; yoksa adaylar eskisi gibi.
--hepsi   (GPU, ~10 dk) eğitim + doğrulama pozisyonlarında 063–069 toplarını bulur -> futbol_veri/toplar.csv (NDA).
--say / --ozellik (GPU) / --karsilastir: aday_degisikligi.py düzeneği (aynı oyuncu fikriyle aynı ölçüm).
   Çıktılar: 5_sonuclar/tablolar/ozellikler_top.csv (pozisyon bazında, NDA), iyilestirme_top.csv (özet).

Çalıştırma (PowerShell, proje klasöründe; GPU):
  & "$env:USERPROFILE\\futbol_veri\\gpu_env\\Scripts\\python.exe" 3_kod/8_iyilestirme/top_bulma.py --gelistirme --top-kareleri 63,65,67,69
  & "$env:USERPROFILE\\futbol_veri\\gpu_env\\Scripts\\python.exe" 3_kod/8_iyilestirme/top_bulma.py --hepsi
  python 3_kod/8_iyilestirme/top_bulma.py --say
  & "$env:USERPROFILE\\futbol_veri\\gpu_env\\Scripts\\python.exe" 3_kod/8_iyilestirme/top_bulma.py --ozellik
  python 3_kod/8_iyilestirme/top_bulma.py --karsilastir
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

KOD_KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOD_KOK / "8_iyilestirme"))
sys.path.insert(0, str(KOD_KOK / "4_vucut_noktalari"))
import aday_degisikligi as ad  # noqa: E402
import yolo_poz  # noqa: E402
from faul_bolgesi_denemesi import (ETIKET_CSV, KARE_KOK, TABLO_KOK, TEMAS_KARESI, VERI_KOK, eslestir,  # noqa: E402
                                   etiketleri_oku)
from nokta_denemesi import GORUNURLUK_ESIGI  # noqa: E402
from tum_pozisyonlar import ADAY_SAYISI, POZ_KOK, aday_ikililer, iskelet_kutusu, secimi_oku  # noqa: E402

TOP_MODEL = "yolo11m.pt"
TOP_SINIF = 32
TOP_GUVEN = 0.05
TOP_BOYUT = 1280
TOP_KARELERI = (75, 73, 77, 71, 79)        # 075 önce, sonra temasa yakından uzağa
IZINLI_KUMELER = ("egitim", "dogrulama")
ORNEK_KOK = VERI_KOK / "top_ornekleri"     # NDA
TOP_CSV = VERI_KOK / "toplar.csv"          # NDA
TOP_TEST_CSV = VERI_KOK / "toplar_test.csv"  # NDA; yalnız B4 (tek test bakışı)
AGIRLIKLAR = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
KURAL_KARELERI = (63, 65, 67, 69)        # temastan önce, en erken kare önce
KURAL_GUVEN = 0.4
KURAL_AGIRLIK = 1.0
YENI_CSV = TABLO_KOK / "ozellikler_top.csv"
OZET_CSV = TABLO_KOK / "iyilestirme_top.csv"


def top_bul(model, kare: np.ndarray) -> tuple[float, float, float, float] | None:
    """(x, y, çap, güven) en güvenli top; yoksa None."""
    kh, kw = kare.shape[:2]
    en_iyi = None
    for x0, y0, pw, ph in yolo_poz._parcalar(kw, kh):
        r = model.predict(kare[y0:y0 + ph, x0:x0 + pw], imgsz=TOP_BOYUT, conf=TOP_GUVEN,
                          classes=[TOP_SINIF], verbose=False)[0]
        for (a, b, c, d), g in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            if en_iyi is None or g > en_iyi[3]:
                en_iyi = ((a + c) / 2 + x0, (b + d) / 2 + y0, max(c - a, d - b), float(g))
    return en_iyi


def pozisyon_toplari(model, aid: str, kareler=TOP_KARELERI) -> dict[int, tuple | None]:
    sonuc = {}
    for n in kareler:
        kare = cv2.imread(str(KARE_KOK / aid / f"kare_{n:03d}.jpg"))
        sonuc[n] = top_bul(model, kare) if kare is not None else None
    return sonuc


def secilen_top(toplar: dict[int, tuple | None]) -> tuple[int, tuple] | None:
    """Sıradaki ilk kare (varsayılan: 075, sonra temasa yakından uzağa)."""
    for n in toplar:
        if toplar.get(n) is not None:
            return n, toplar[n]
    return None


def oyuncu_top_uzakligi(p: np.ndarray, top_xy: np.ndarray) -> float:
    """Topun oyuncunun görünür noktalarına en küçük uzaklığı / iskelet kutusu boyu."""
    idx = [i for i in yolo_poz.COCO_MP if p[i, 2] >= GORUNURLUK_ESIGI]
    k = iskelet_kutusu(p)
    return float(np.min(np.linalg.norm(p[idx, :2] - top_xy, axis=1))) / max(k.h, 1)


def ikili_top_uzakligi(a: np.ndarray, b: np.ndarray, top_xy: np.ndarray) -> float:
    """Topa daha yakın oyuncunun uzaklığı (faulde topa en az biri yakındır)."""
    return min(oyuncu_top_uzakligi(a, top_xy), oyuncu_top_uzakligi(b, top_xy))


def gorsel_kaydet(aid: str, n: int, top, pozlar, gercek, secilen) -> None:
    kare = cv2.imread(str(KARE_KOK / aid / f"kare_{TEMAS_KARESI:03d}.jpg"))
    for idx, renk in ((gercek, (0, 220, 0)), (secilen, (60, 60, 255))):
        for i in idx or ():
            k = iskelet_kutusu(pozlar[i])
            cv2.rectangle(kare, (k.x - 3, k.y - 3), (k.x + k.w + 3, k.y + k.h + 3), renk, 2)
    if top is not None:
        x, y, cap, g = top
        cv2.circle(kare, (int(x), int(y)), int(max(cap, 8)), (0, 255, 255), 2)
        cv2.putText(kare, f"top {g:.2f} (kare {n:03d})", (int(x) + 12, int(y) - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 2)
    ORNEK_KOK.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ORNEK_KOK / f"{aid.replace('/', '_')}.jpg"), kare)


def gelistirme(model, kareler=TOP_KARELERI) -> None:
    kume = {s["aksiyon_id"]: s["kume"] for s in secimi_oku()}
    satirlar = []
    for aid, noktalar in etiketleri_oku(ETIKET_CSV).items():
        if kume.get(aid) == "test" or not (POZ_KOK / f"{aid}.npz").exists():
            continue
        with np.load(POZ_KOK / f"{aid}.npz") as d:
            pozlar, kare_no = list(d["pozlar"]), [int(n) for n in d["kare_no"]]
        kare = cv2.imread(str(KARE_KOK / aid / f"kare_{TEMAS_KARESI:03d}.jpg"))
        kw, kh = kare.shape[1], kare.shape[0]
        toplar = pozisyon_toplari(model, aid, kareler)
        st = secilen_top(toplar)
        fi = [i for i, n in enumerate(noktalar) if n.faul]
        es = eslestir(noktalar, pozlar)
        gercek = {es[i] for i in fi} if len(fi) == 2 and all(i in es for i in fi) else None
        hepsi = aday_ikililer(pozlar, kare_no, kw, kh, adet=10 ** 6)
        satir = {"aksiyon_id": aid, "top_075": toplar.get(75) is not None, "top_herhangi": st is not None,
                 "top_kare": st[0] if st else np.nan, "top_guven": st[1][3] if st else np.nan,
                 "gercek_var": gercek is not None and all(iskelet_kutusu(pozlar[i]) for i in gercek)}
        if st is not None and satir["gercek_var"] and hepsi:
            top_xy = np.array(st[1][:2])
            g = sorted(gercek)
            satir["gercek_top_uzakligi"] = ikili_top_uzakligi(pozlar[g[0]], pozlar[g[1]], top_xy)
            i, j, _ = hepsi[0]
            satir["secilen_top_uzakligi"] = ikili_top_uzakligi(pozlar[i], pozlar[j], top_xy)
            for w in AGIRLIKLAR:
                puan = [yolo_poz.ikili_puani(iskelet_kutusu(pozlar[a]), iskelet_kutusu(pozlar[b]), kw, kh)
                        + w * ikili_top_uzakligi(pozlar[a], pozlar[b], top_xy) for a, b, _ in hepsi]
                a, b, _ = hepsi[int(np.argmin(puan))]
                satir[f"dogru_w{w}"] = {a, b} == gercek
            uzak = [ikili_top_uzakligi(pozlar[a], pozlar[b], top_xy) for a, b, _ in hepsi]
            a, b, _ = hepsi[int(np.argmin(uzak))]
            satir["dogru_yalniz_top"] = {a, b} == gercek
        gorsel_kaydet(aid, st[0] if st else 0, st[1] if st else None, pozlar,
                      gercek, set(hepsi[0][:2]) if hepsi else None)
        satirlar.append(satir)
        print(f"\r  {len(satirlar)}", end="", flush=True)
    print()
    t = pd.DataFrame(satirlar)
    ek = "" if kareler == TOP_KARELERI else "_" + "-".join(f"{n:03d}" for n in kareler)
    t.to_csv(ORNEK_KOK / f"gelistirme_toplar{ek}.csv", index=False, encoding="utf-8")   # NDA (kimlik içerir)
    print(f"Geliştirme kareleri (test yok): {len(t)}. Top kareleri {kareler}: top bulunan {int(t['top_herhangi'].sum())}")
    o = t.dropna(subset=["gercek_top_uzakligi"])
    print(f"Top + gerçek ikili olan {len(o)} kare. Topa uzaklık (boy): gerçek ikili ortanca "
          f"{o['gercek_top_uzakligi'].median():.2f}, şimdiki 1. aday ortanca {o['secilen_top_uzakligi'].median():.2f}")
    print("1. aday doğru (bu karelerde):")
    for w in AGIRLIKLAR:
        print(f"  puan + {w:<4} × topa uzaklık: {int(o[f'dogru_w{w}'].sum())}/{len(o)}" + ("  (şimdiki)" if w == 0 else ""))
    print(f"  yalnız topa en yakın ikili : {int(o['dogru_yalniz_top'].sum())}/{len(o)}")
    print(f"Görseller: {ORNEK_KOK} (yeşil: gerçek ikili, kırmızı: şimdiki 1. aday, sarı daire: top)")


def hepsi(model, kumeler: tuple[str, ...] = IZINLI_KUMELER, yol: Path = TOP_CSV) -> None:
    if "test" in kumeler and yol == TOP_CSV:
        raise SystemExit("DURDU: test topları toplar.csv'ye yazılmaz")
    satirlar = []
    secim = [s for s in secimi_oku() if s["kume"] in kumeler]
    for n, s in enumerate(secim, start=1):
        toplar = pozisyon_toplari(model, s["aksiyon_id"], KURAL_KARELERI)
        for kare, top in toplar.items():
            if top is not None:
                satirlar.append({"aksiyon_id": s["aksiyon_id"], "kume": s["kume"], "kare": kare,
                                 "x": top[0], "y": top[1], "cap": top[2], "guven": top[3]})
        print(f"\r  {n}/{len(secim)}", end="", flush=True)
    print()
    t = pd.DataFrame(satirlar)
    t.to_csv(yol, index=False, encoding="utf-8")
    guvenli = t[t["guven"] >= KURAL_GUVEN]["aksiyon_id"].nunique()
    print(f"{len(secim)} pozisyon; 063–069'da güveni >= {KURAL_GUVEN} top bulunan: {guvenli} -> {yol}")


def kural_toplari(yol: Path = TOP_CSV) -> dict[str, np.ndarray]:
    """Pozisyon -> kuralın kullandığı top (x, y): KURAL_KARELERI sırasıyla güveni yeten ilk tespit.
    Varsayılan toplar.csv test içeremez; test topları yalnız B4'te ayrı dosyadan (TOP_TEST_CSV) okunur."""
    t = pd.read_csv(yol, encoding="utf-8")
    if yol == TOP_CSV and t["kume"].eq("test").any():
        raise SystemExit("DURDU: toplar.csv'de test pozisyonu var")
    t = t[t["guven"] >= KURAL_GUVEN].copy()
    t["sira"] = t["kare"].map(KURAL_KARELERI.index)
    ilk = t.sort_values("sira").groupby("aksiyon_id").first()
    return {aid: np.array([r.x, r.y]) for aid, r in ilk.iterrows()}


def topa_gore_sirala(ikililer: list, pozlar, top_xy: np.ndarray | None, kw: int, kh: int) -> list[tuple[int, int]]:
    """İlk ADAY_SAYISI aday: top yoksa verilen sıra, varsa "ikili puanı + KURAL_AGIRLIK × topa uzaklık"."""
    if top_xy is None:
        return [(i, j) for i, j, _ in ikililer[:ADAY_SAYISI]]
    puan = [yolo_poz.ikili_puani(iskelet_kutusu(pozlar[i]), iskelet_kutusu(pozlar[j]), kw, kh)
            + KURAL_AGIRLIK * ikili_top_uzakligi(pozlar[i], pozlar[j], top_xy) for i, j, _ in ikililer]
    sira = sorted(range(len(ikililer)), key=lambda k: puan[k])   # sorted kararlı: eşitlikte eski sıra
    return [ikililer[k][:2] for k in sira[:ADAY_SAYISI]]


def top_adaylari_fn(top_yolu: Path = TOP_CSV):
    toplar = kural_toplari(top_yolu)

    def aday_fn(aid: str, pozlar, kare_no, kw: int, kh: int) -> list[tuple[int, int]]:
        hepsi_ = aday_ikililer(pozlar, kare_no, kw, kh, adet=10 ** 6)
        return topa_gore_sirala(hepsi_, pozlar, toplar.get(aid), kw, kh)

    return aday_fn


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gelistirme", action="store_true")
    ap.add_argument("--hepsi", action="store_true")
    ap.add_argument("--say", action="store_true")
    ap.add_argument("--ozellik", action="store_true")
    ap.add_argument("--karsilastir", action="store_true")
    ap.add_argument("--top-kareleri", default=",".join(map(str, TOP_KARELERI)),
                    help="topun aranacağı kareler, öncelik sırasıyla (ör. 69,67,65,63: temastan önce)")
    arg = ap.parse_args()
    kareler = tuple(int(n) for n in arg.top_kareleri.split(","))
    if arg.gelistirme or arg.hepsi:
        model = yolo_poz.model_yukle(TOP_MODEL)
        if arg.gelistirme:
            gelistirme(model, kareler)
        if arg.hepsi:
            hepsi(model)
    if arg.say:
        ad.say(top_adaylari_fn())
    if arg.ozellik:
        ad.yeniden_hesapla(top_adaylari_fn(), YENI_CSV)
    if arg.karsilastir:
        ad.karsilastir(YENI_CSV, OZET_CSV, "topa_yakinlik")


if __name__ == "__main__":
    main()
