"""Final raporunun görüntü örnekleri (27 Ara): ön işleme öncesi/sonrası, klasik adımlar, iskelet çıktısı.

MVFoul kareleri sözleşme gereği rapora konamaz. Bu yüzden iki canlı yayın karesi, CC BY 4.0 lisanslı makaledeki
Şekil 4'ten kesilir: J. Held vd., arXiv:2407.12483. Yakın çekimler: J. Held vd., arXiv:2304.04617, Şekil 4 (CC BY 4.0). Kareler yalnız gösterim içindir: kart kararı verdirilmez,
hiçbir ölçüme katılmaz.

Çalıştırma (PowerShell, proje klasöründe; GPU):
  %USERPROFILE%/futbol_veri/gpu_env/Scripts/python.exe 3_kod/6_karsilastirma/rapor_goruntu_sekilleri.py <makale_sekil4.png> <yakin1.png> <yakin2.png> <yakin3.png>
Çıktı: 6_rapor_sunum/kaynak_gorseller/kare_*.png, 5_sonuclar/grafikler/rapor/{on_isleme,klasik_adimlar,iskelet_ornegi,yakin_cekim}.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJE = Path(__file__).resolve().parents[2]
for klasor in ("2_on_isleme", "3_oyuncu_tespiti", "4_vucut_noktalari"):
    sys.path.insert(0, str(PROJE / "3_kod" / klasor))
import oyuncu_bolgeleri as ob  # noqa: E402
import saha_cizgileri as sc  # noqa: E402
from on_isleme import saha_maskesi  # noqa: E402
from on_isleme_karsilastirma import ON_ISLEMELER  # noqa: E402

KAYNAK = PROJE / "6_rapor_sunum" / "kaynak_gorseller"
CIKTI = PROJE / "5_sonuclar" / "grafikler" / "rapor"
KESIM = {"sol": (26, 181, 1226, 822), "sag": (1491, 181, 2689, 822)}   # Şekil 4'teki iki "Live action" karesi (piksel)
KEMIKLER = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28))
COCO_KEMIKLER = ((5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16))
GENISLIK = 1280                                                        # akışın çalıştığı 720p genişliği
plt.rcParams.update({"font.family": "Arial", "font.size": 8})


def kareleri_kes(sekil: Path) -> dict[str, np.ndarray]:
    im = cv2.imdecode(np.fromfile(sekil, np.uint8), cv2.IMREAD_COLOR)
    kareler = {}
    for ad, (x0, y0, x1, y1) in KESIM.items():
        k = im[y0:y1, x0:x1]
        kareler[ad] = cv2.resize(k, (GENISLIK, round(k.shape[0] * GENISLIK / k.shape[1])), interpolation=cv2.INTER_CUBIC)
        cv2.imencode(".png", kareler[ad])[1].tofile(KAYNAK / f"kare_{ad}.png")
    return kareler


def panel(eksen, goruntu: np.ndarray, baslik: str) -> None:
    eksen.imshow(goruntu if goruntu.ndim == 2 else goruntu[:, :, ::-1], cmap="gray" if goruntu.ndim == 2 else None)
    eksen.set_title(baslik, fontsize=8, loc="left", pad=3)
    eksen.axis("off")


def kaydet(fig, ad: str) -> None:
    fig.savefig(CIKTI / f"{ad}.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def boya(kare: np.ndarray, maske: np.ndarray, renk: tuple[int, int, int], oran: float = 0.45) -> np.ndarray:
    kopya = kare.copy()
    kopya[maske > 0] = ((1 - oran) * kopya[maske > 0] + oran * np.array(renk)).astype(np.uint8)
    return kopya


def on_isleme_sekli(kare: np.ndarray, yakin: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = yakin
    saha = saha_maskesi(kare)
    islenmis = {ad: f(kare) for ad, f in ON_ISLEMELER.items()}
    fig, e = plt.subplots(3, 3, figsize=(6.7, 4.35), gridspec_kw={"wspace": 0.03, "hspace": 0.16})
    panel(e[0, 0], kare, "(a) Ham kare")
    panel(e[0, 1], boya(kare, saha.yesil_maske, (255, 80, 0)), "(b) HSV saha maskesi (mavi)")
    panel(e[0, 2], islenmis["gama_uyarlamali"], "(c) Uyarlamalı gama")
    panel(e[1, 0], islenmis["hist_esitleme"], "(d) Histogram eşitleme")
    panel(e[1, 1], islenmis["clahe"], "(e) CLAHE")
    panel(e[1, 2], islenmis["gauss_5"], "(f) Gauss 5×5")
    for s, (ad, b) in enumerate((("ham", "(g) Ham, yakın"), ("clahe", "(h) CLAHE, yakın"), ("medyan_5", "(i) Medyan 5×5, yakın"))):
        panel(e[2, s], cv2.resize(islenmis[ad][y0:y1, x0:x1], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC), b)
    kaydet(fig, "on_isleme")


def klasik_sekli(kare: np.ndarray) -> None:
    saha = saha_maskesi(kare)
    oy = ob.oyuncu_bolgeleri(kare, saha)
    haric = sc.oyuncu_kutu_maskesi(kare.shape[:2], oy.kutular)
    cz = sc.saha_cizgileri(kare, saha.saha_bolgesi, haric)
    kutulu, cizgili = kare.copy(), kare.copy()
    for k in oy.kutular:
        cv2.rectangle(kutulu, (k.x, k.y), (k.x + k.w, k.y + k.h), (0, 0, 255) if not k.birlesik else (0, 200, 255), 3)
    for c in cz.cizgiler:
        x1, y1, x2, y2 = (round(v) for v in c)
        cv2.line(cizgili, (x1, y1), (x2, y2), (0, 0, 255), 5)
    kenar = cv2.dilate(cz.kenarlar, np.ones((3, 3), np.uint8))
    fig, e = plt.subplots(2, 3, figsize=(6.7, 2.75), gridspec_kw={"wspace": 0.03, "hspace": 0.14})
    panel(e[0, 0], boya(kare, saha.saha_bolgesi, (255, 80, 0), 0.3), "(a) Saha bölgesi")
    panel(e[0, 1], oy.uzaklik, "(b) Yerel çim renginden uzaklık")
    panel(e[0, 2], oy.otsu_maske, "(c) Otsu eşiklemesi")
    panel(e[1, 0], kutulu, "(d) Morfoloji ve kutular")
    panel(e[1, 1], kenar, "(e) Top-hat ve Canny kenarları")
    panel(e[1, 2], cizgili, "(f) Hough çizgileri")
    kaydet(fig, "klasik_adimlar")
    print("otsu eşiği", oy.otsu_esik, "kutu", len(oy.kutular), "çizgi", len(cz.cizgiler), "ceza sahası", cz.ceza_sahasi is not None)


def iskelet_paneli(kare: np.ndarray, tp, model, yolo) -> tuple[np.ndarray, np.ndarray, list]:
    """(kutular ve pencereler çizili kare, seçilen ikilinin yakın görüntüsü, aday ikililer)."""
    kisiler = tp.yolo_poz.kisileri_bul(yolo, kare)
    pencereler, tum = tp.pozisyon_iskeletleri(model, yolo, {tp.TEMAS_KARESI: kare})
    pozlar = [p for _, p in tum]
    adaylar = tp.aday_ikililer(pozlar, [n for n, _ in tum], kare.shape[1], kare.shape[0])
    ikili = [pozlar[i] for i in adaylar[0][:2]]
    kutular = [tp.iskelet_kutusu(p) for p in ikili]
    cx, cy = np.mean([k.x + k.w / 2 for k in kutular]), np.mean([k.y + k.h / 2 for k in kutular])
    kn, olcek = int(max(100, 1.35 * max(max(k.w, k.h) for k in kutular))), 8
    en = int(1.5 * kn)
    x0, y0 = int(np.clip(cx - en / 2, 0, kare.shape[1] - en)), int(np.clip(cy - kn / 2, 0, kare.shape[0] - kn))
    sol = kare.copy()
    for k in kisiler:
        cv2.rectangle(sol, (k.x, k.y), (k.x + k.w, k.y + k.h), (0, 220, 255), 2)
    for x, y, kenar in pencereler:
        cv2.rectangle(sol, (x, y), (x + kenar, y + kenar), (255, 128, 0), 2)
    cv2.rectangle(sol, (x0, y0), (x0 + en, y0 + kn), (0, 0, 255), 5)
    yakin = cv2.resize(kare[y0:y0 + kn, x0:x0 + en], None, fx=olcek, fy=olcek, interpolation=cv2.INTER_CUBIC)
    for p, renk in zip(ikili, ((0, 80, 255), (255, 60, 0))):
        n = lambda i: (int((p[i, 0] - x0) * olcek), int((p[i, 1] - y0) * olcek))  # noqa: E731
        for i, j in KEMIKLER:
            if min(p[i, 2], p[j, 2]) >= tp.GORUNURLUK_ESIGI:
                cv2.line(yakin, n(i), n(j), renk, 6, cv2.LINE_AA)
        for i in tp.yolo_poz.COCO_MP:
            if p[i, 2] >= tp.GORUNURLUK_ESIGI:
                cv2.circle(yakin, n(i), 9, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(yakin, n(i), 9, renk, 3, cv2.LINE_AA)
    print("kişi", len(kisiler), "pencere", len(pencereler), "iskelet", len(pozlar), "aday", [(i, j, round(m, 2)) for i, j, m in adaylar])
    return sol, yakin, adaylar


def iskelet_sekli(kareler: list[np.ndarray]) -> None:
    import tum_pozisyonlar as tp
    yolo = tp.yolo_poz.model_yukle()
    model, kapat = tp.model_hazirla("yolo", yolo)
    oran = kareler[0].shape[1] / kareler[0].shape[0]
    fig, e = plt.subplots(2, 2, figsize=(6.7, 4.35), gridspec_kw={"wspace": 0.03, "hspace": 0.12, "width_ratios": (oran, 1.5)})
    for s, (kare, harf) in enumerate(zip(kareler, (("a", "b"), ("c", "d")))):
        sol, yakin, _ = iskelet_paneli(kare, tp, model, yolo)
        panel(e[s, 0], sol, f"({harf[0]}) Kişi kutuları (sarı), pencereler (mavi)")
        panel(e[s, 1], yakin, f"({harf[1]}) Seçilen ikili (kırmızı kutu)")
    kapat()
    kaydet(fig, "iskelet_ornegi")


def yakin_cekim_sekli(yollar: list[Path]) -> None:
    """Oyuncular büyük görününce aynı poz modeli: yakın çekim kareler (J. Held vd., CVPRW 2023, Şekil 4; CC BY 4.0)."""
    import tum_pozisyonlar as tp
    yolo = tp.yolo_poz.model_yukle()
    fig, e = plt.subplots(1, len(yollar), figsize=(6.7, 1.9), gridspec_kw={"wspace": 0.03})
    for eksen, yol, harf in zip(e, yollar, "abc"):
        kare = cv2.imdecode(np.fromfile(yol, np.uint8), cv2.IMREAD_COLOR)
        kare = cv2.resize(kare, (GENISLIK, round(kare.shape[0] * GENISLIK / kare.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.imencode(".png", kare)[1].tofile(KAYNAK / f"yakin_{harf}.png")
        r = yolo.predict(kare, imgsz=GENISLIK, conf=0.25, verbose=False)[0]
        for m, (xy, g) in enumerate(zip(r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy())):
            renk = ((0, 80, 255), (255, 60, 0), (0, 220, 255), (200, 0, 200), (0, 200, 0))[m % 5]
            for i, j in COCO_KEMIKLER:
                if min(g[i], g[j]) >= tp.GORUNURLUK_ESIGI:
                    cv2.line(kare, tuple(int(v) for v in xy[i]), tuple(int(v) for v in xy[j]), renk, 5, cv2.LINE_AA)
            for i in range(17):
                if g[i] >= tp.GORUNURLUK_ESIGI:
                    cv2.circle(kare, tuple(int(v) for v in xy[i]), 6, (255, 255, 255), -1, cv2.LINE_AA)
        panel(eksen, kare, f"({harf})")
    kaydet(fig, "yakin_cekim")


def main() -> None:
    CIKTI.mkdir(parents=True, exist_ok=True)
    KAYNAK.mkdir(parents=True, exist_ok=True)
    kareler = kareleri_kes(Path(sys.argv[1]))
    on_isleme_sekli(kareler["sag"], (330, 330, 530, 437))
    klasik_sekli(kareler["sol"])
    iskelet_sekli([kareler["sol"], kareler["sag"]])
    yakin_cekim_sekli([Path(y) for y in sys.argv[2:]])


if __name__ == "__main__":
    main()
