"""Oyuncu tespiti doğruluk ölçümü: elle işaretlenen noktalarla Otsu yöntemi, Haar ve YOLO'yu karşılaştırır.

Ne yapar:
  1. oyuncu_etiketleri.csv'deki her etiketli karede (kare_075) yöntemleri çalıştırır:
       otsu            : saha maskesi + çimden uzaklık + Otsu + morfoloji + Hough + watershed (bizim yöntem)
       haar_fullbody   : OpenCV Haar Cascade (ders 12), tüm kare
       haar_upperbody  : aynı, üst gövde modeli
       yolo            : YOLO11m-pose ile parçalı kişi tespiti (10 Ara eklendi). SON SİSTEMİN oyuncu bulucusu,
                         yolo_poz.kisileri_bul, ana sistemin ayarlarıyla (güven 0,05); burada ayar yapılmaz.
     Haar ve YOLO için ayrıca "saha içi" sürüm ölçülür (kutunun merkezi saha bölgesindeyse tutulur), çünkü Otsu
     zaten sadece sahaya bakıyor; adil karşılaştırma bu.
  2. Eşleştirme: bir kişinin noktası bir kutunun içindeyse (KENAR_PAYI px tolerans) kişi BULUNDU.
       isabet       : bulunan kişi sayısı
       kaçırma      : hiçbir kutuda olmayan kişi
       yanlış alarm : içinde hiç kişi noktası olmayan kutu
       birleşik     : içinde 2+ kişi olan kutu (bitişik oyuncular tek kutu olmuş)
     Duyarlılık (recall) = isabet / kişi, kesinlik (precision) = kişili kutu / kutu, F1.
     Faul ikilisi: iki faul noktası da bulundu mu, aynı kutuda mı (MediaPipe kırpması için iyi).
     bire_bir_f1: daha sıkı ölçü. Her kutu en çok bir kişiye, her kişi en çok bir kutuya sayılır (en büyük
     eşleşme): aynı oyuncuya düşen fazla kutular yanlış, birleşik kutu tek isabet olur. Çok kutu üreten
     yöntemin ana F1'de kazandığı avantajı gösterir.
     Raporda belirtilecek sınırlar (ana F1): aynı oyuncuya düşen üst üste Haar/YOLO kutularının hepsi "kişili" sayılır
     (kesinlikleri biraz şişer); 2 kişili birleşik kutu tek doğru kutu sayılır; büyük kutu kolay isabet alır.
  3. Tablolar: 5_sonuclar/tablolar/dogruluk_kare_bazinda.csv ve dogruluk_ozet.csv
  4. Görseller (NDA, OneDrive dışı): futbol_veri/dogruluk_ornekleri/ — yeşil kutu = kişili,
     kırmızı kutu = yanlış alarm, mavi nokta = bulunan kişi, sarı nokta = kaçırılan kişi.

Çalıştırma (PowerShell, proje klasöründe; YOLO için GPU ortamı, ~3 dk; düz `python` ile CPU'da ~15 dk):
  %USERPROFILE%/futbol_veri/gpu_env/Scripts/python.exe 3_kod/3_oyuncu_tespiti/dogruluk_olc.py
  (görsel yazmamak için sonuna --gorsel 0)
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_on_isleme"))
from on_isleme import saha_maskesi  # noqa: E402
from oyuncu_bolgeleri import oyuncu_bolgeleri, zamansal_degisim  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ortak"))
from yollar import VERI_KOK  # noqa: E402  (veri klasörü tek yerde: 3_kod/ortak/yollar.py)
KARE_KOK = VERI_KOK / "kareler"
GORSEL_KOK = VERI_KOK / "dogruluk_ornekleri"          # NDA: OneDrive dışı
PROJE_KOK = Path(__file__).resolve().parents[2]
TABLO_KOK = PROJE_KOK / "5_sonuclar" / "tablolar"
ETIKET_CSV = TABLO_KOK / "oyuncu_etiketleri.csv"
KARE_LISTESI_CSV = TABLO_KOK / "etiket_kareleri.csv"
KARE_CSV = TABLO_KOK / "dogruluk_kare_bazinda.csv"
OZET_CSV = TABLO_KOK / "dogruluk_ozet.csv"

ZAMAN_KARELERI = range(63, 88, 2)   # logo filtresi için pozisyonun 13 karesi
KENAR_PAYI = 6                # px; tıklama gövdenin kenarına denk gelirse diye tolerans
HAAR_OLCEK_ADIMI = 1.05        # cozunurluk_denemesi.py ile aynı ayarlar
HAAR_KOMSU = 3
HAAR_DOSYALARI = {"haar_fullbody": "haarcascade_fullbody.xml",
                  "haar_upperbody": "haarcascade_upperbody.xml"}
YONTEM_SIRASI = ("otsu_v1", "otsu", "haar_fullbody", "haar_fullbody_saha", "haar_upperbody", "haar_upperbody_saha",
                 "yolo", "yolo_saha")
VARSAYILAN_GORSEL = 6
JPEG_KALITE = 90
RENK_KISILI, RENK_YANLIS = (0, 200, 0), (0, 0, 255)          # BGR
RENK_BULUNAN, RENK_KACAN, RENK_FAUL = (255, 120, 0), (0, 255, 255), (255, 0, 255)

Kutu = tuple[int, int, int, int]   # x, y, w, h


@dataclass(frozen=True)
class Nokta:
    x: int
    y: int
    faul: bool


@dataclass(frozen=True)
class KareSonucu:
    aksiyon_id: str
    kart: str
    yontem: str
    kisi: int
    kutu: int
    isabet: int
    kacirma: int
    yanlis_alarm: int
    birlesik: int
    faul_ikisi_bulundu: bool | None    # None: karede iki faul noktası işaretlenmemiş
    faul_ayni_kutuda: bool | None
    bire_bir_isabet: int               # her kutu en çok bir kişiye, her kişi en çok bir kutuya


# --- Okuma ---------------------------------------------------------------------
def etiketleri_oku(yol: Path) -> dict[str, list[Nokta]]:
    if not yol.exists():
        sys.exit(f"Etiket dosyası yok: {yol} (önce oyunculari_isaretle.py ile işaretleme yapılmalı)")
    noktalar: dict[str, list[Nokta]] = defaultdict(list)
    with yol.open(encoding="utf-8-sig", newline="") as f:
        for s in csv.DictReader(f):
            liste = noktalar[s["aksiyon_id"]]           # boş kare de sözlükte kalsın (kutuları yanlış alarm)
            if int(s["x"]) >= 0:                        # x=-1: araç "karede kimse yok" satırı yazmış
                liste.append(Nokta(int(s["x"]), int(s["y"]), s["faul"] == "1"))
    return dict(noktalar)


def kartlari_oku(yol: Path) -> dict[str, str]:
    if not yol.exists():
        return {}
    with yol.open(encoding="utf-8-sig", newline="") as f:
        return {s["aksiyon_id"]: s["kart"] for s in csv.DictReader(f)}


# --- Yöntemler -----------------------------------------------------------------
def haar_yukle() -> dict[str, cv2.CascadeClassifier]:
    cascadeler = {}
    for ad, dosya in HAAR_DOSYALARI.items():
        c = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / dosya))
        if c.empty():
            sys.exit(f"Haar dosyası yüklenemedi: {dosya}")
        cascadeler[ad] = c
    return cascadeler


def haar_kutulari(cascade: cv2.CascadeClassifier, kare: np.ndarray) -> list[Kutu]:
    gri = cv2.equalizeHist(cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY))
    bulunan = cascade.detectMultiScale(gri, scaleFactor=HAAR_OLCEK_ADIMI, minNeighbors=HAAR_KOMSU)
    return [tuple(int(v) for v in k) for k in bulunan] if len(bulunan) else []


def yolo_yukle():
    """Son sistemin kişi bulucusu. Burada içe aktarılır: bu modülü kullanan diğer script'ler YOLO'yu yüklemesin."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "4_vucut_noktalari"))
    import yolo_poz
    model = yolo_poz.model_yukle()
    return lambda kare: [(k.x, k.y, k.w, k.h) for k in yolo_poz.kisileri_bul(model, kare)]


def saha_icindekiler(kutular: list[Kutu], saha_bolgesi: np.ndarray) -> list[Kutu]:
    h, w = saha_bolgesi.shape[:2]
    secilen = []
    for x, y, kw, kh in kutular:
        mx, my = min(x + kw // 2, w - 1), min(y + kh // 2, h - 1)
        if saha_bolgesi[my, mx]:
            secilen.append((x, y, kw, kh))
    return secilen


def zaman_degisimi_oku(aksiyon_id: str) -> np.ndarray | None:
    """Pozisyonun 13 karesinden (63–87) zamansal değişim haritası; kare eksikse None (logo filtresi kapanır)."""
    griler = [cv2.imread(str(KARE_KOK / aksiyon_id / f"kare_{n:03d}.jpg"), cv2.IMREAD_GRAYSCALE)
              for n in ZAMAN_KARELERI]
    if any(g is None for g in griler):
        return None
    return zamansal_degisim(griler)


def tum_yontemler(kare: np.ndarray, degisim: np.ndarray | None, cascadeler: dict, yolo_bul) -> dict[str, list[Kutu]]:
    saha = saha_maskesi(kare)
    sonuc: dict[str, list[Kutu]] = {}
    for ad, surum in (("otsu_v1", 1), ("otsu", 2)):
        otsu = oyuncu_bolgeleri(kare, saha, zaman_degisimi=degisim, surum=surum)
        sonuc[ad] = [(k.x, k.y, k.w, k.h) for k in otsu.kutular]
    for ad, c in cascadeler.items():
        kutular = haar_kutulari(c, kare)
        sonuc[ad] = kutular
        sonuc[f"{ad}_saha"] = saha_icindekiler(kutular, saha.saha_bolgesi)
    sonuc["yolo"] = yolo_bul(kare)
    sonuc["yolo_saha"] = saha_icindekiler(sonuc["yolo"], saha.saha_bolgesi)
    return sonuc


# --- Eşleştirme ----------------------------------------------------------------
def icinde_mi(n: Nokta, k: Kutu) -> bool:
    x, y, w, h = k
    return x - KENAR_PAYI <= n.x <= x + w + KENAR_PAYI and y - KENAR_PAYI <= n.y <= y + h + KENAR_PAYI


def bire_bir_isabet(kutu_kisileri: list[list[int]], kisi: int) -> int:
    """Kutu–kişi en büyük eşleşmesi: kaç kişi KENDİNE AİT bir kutuyla bulundu."""
    if not kisi or not kutu_kisileri:
        return 0
    iliski = np.zeros((len(kutu_kisileri), kisi), dtype=np.int8)
    for satir, kisiler in enumerate(kutu_kisileri):
        iliski[satir, kisiler] = 1
    return int((maximum_bipartite_matching(csr_matrix(iliski), perm_type="column") >= 0).sum())


def eslestir(aksiyon_id: str, kart: str, yontem: str,
             noktalar: list[Nokta], kutular: list[Kutu]) -> KareSonucu:
    # Her kutu için içindeki kişiler; her kişi için içinde olduğu kutular
    kutu_kisileri = [[i for i, n in enumerate(noktalar) if icinde_mi(n, k)] for k in kutular]
    bulunan = {i for kisiler in kutu_kisileri for i in kisiler}

    faul_idx = [i for i, n in enumerate(noktalar) if n.faul]
    ikisi_bulundu = ayni_kutuda = None
    if len(faul_idx) == 2:
        ikisi_bulundu = all(i in bulunan for i in faul_idx)
        ayni_kutuda = any(all(i in kisiler for i in faul_idx) for kisiler in kutu_kisileri)

    return KareSonucu(
        aksiyon_id=aksiyon_id, kart=kart, yontem=yontem,
        kisi=len(noktalar), kutu=len(kutular),
        isabet=len(bulunan), kacirma=len(noktalar) - len(bulunan),
        yanlis_alarm=sum(1 for kisiler in kutu_kisileri if not kisiler),
        birlesik=sum(1 for kisiler in kutu_kisileri if len(kisiler) >= 2),
        faul_ikisi_bulundu=ikisi_bulundu, faul_ayni_kutuda=ayni_kutuda,
        bire_bir_isabet=bire_bir_isabet(kutu_kisileri, len(noktalar)),
    )


# --- Özet ----------------------------------------------------------------------
def _oran(pay: float, payda: float) -> float:
    return pay / payda if payda else float("nan")


def ozetle(sonuclar: list[KareSonucu]) -> list[dict]:
    satirlar = []
    for yontem in YONTEM_SIRASI:
        grup = [s for s in sonuclar if s.yontem == yontem]
        kisi = sum(s.kisi for s in grup)
        kutu = sum(s.kutu for s in grup)
        isabet = sum(s.isabet for s in grup)
        yanlis = sum(s.yanlis_alarm for s in grup)
        duyarlilik = _oran(isabet, kisi)
        kesinlik = _oran(kutu - yanlis, kutu)
        f1 = 0.0 if duyarlilik + kesinlik == 0 else _oran(2 * duyarlilik * kesinlik, duyarlilik + kesinlik)
        faullu = [s for s in grup if s.faul_ikisi_bulundu is not None]
        faul_atlanan = sum(1 for s in grup if s.faul_ikisi_bulundu is None)
        satirlar.append({
            "yontem": yontem, "kare": len(grup), "kisi": kisi, "kutu": kutu,
            "isabet": isabet, "kacirma": kisi - isabet, "yanlis_alarm": yanlis,
            "birlesik_kutu": sum(s.birlesik for s in grup),
            "duyarlilik": round(duyarlilik, 3), "kesinlik": round(kesinlik, 3), "f1": round(f1, 3),
            "kare_basina_yanlis_alarm": round(_oran(yanlis, len(grup)), 2),
            "faul_karesi": len(faullu),
            "faul_ikilisi_isaretsiz_kare": faul_atlanan,   # 2 faul noktası olmayan kareler (sayılmadı)
            "faul_ikisi_bulundu": sum(bool(s.faul_ikisi_bulundu) for s in faullu),
            "faul_ayni_kutuda": sum(bool(s.faul_ayni_kutuda) for s in faullu),
            "bire_bir_isabet": (bire_bir := sum(s.bire_bir_isabet for s in grup)),
            "bire_bir_f1": round(_oran(2 * bire_bir, kutu + kisi), 3),
        })
    return satirlar


def csv_yaz(yol: Path, satirlar: list[dict]) -> None:
    yol.parent.mkdir(parents=True, exist_ok=True)
    with yol.open("w", encoding="utf-8-sig", newline="") as f:
        yazici = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        yazici.writeheader()
        yazici.writerows(satirlar)


def ozeti_yazdir(ozet: list[dict]) -> None:
    print(f"\n{'yöntem':<22}{'kişi':>6}{'kutu':>6}{'isabet':>8}{'kaçırma':>9}{'y.alarm':>9}"
          f"{'birleşik':>10}{'duyar.':>8}{'kesin.':>8}{'F1':>7}{'faul 2/2':>10}{'aynı kutu':>11}{'1-1 F1':>8}")
    for s in ozet:
        faul = f"{s['faul_ikisi_bulundu']}/{s['faul_karesi']}"
        ayni = f"{s['faul_ayni_kutuda']}/{s['faul_karesi']}"
        print(f"{s['yontem']:<22}{s['kisi']:>6}{s['kutu']:>6}{s['isabet']:>8}{s['kacirma']:>9}"
              f"{s['yanlis_alarm']:>9}{s['birlesik_kutu']:>10}{s['duyarlilik']:>8.2f}"
              f"{s['kesinlik']:>8.2f}{s['f1']:>7.2f}{faul:>10}{ayni:>11}{s['bire_bir_f1']:>8.2f}")
    if ozet and ozet[0]["faul_ikilisi_isaretsiz_kare"]:
        print(f"(Faul sütunları: {ozet[0]['faul_ikilisi_isaretsiz_kare']} karede tam 2 faul noktası "
              "işaretlenmediği için o kareler faul oranına katılmadı.)")


# --- Görsel --------------------------------------------------------------------
def gorsel_ciz(kare: np.ndarray, noktalar: list[Nokta], kutular: list[Kutu], baslik: str) -> np.ndarray:
    cizim = kare.copy()
    for k in kutular:
        kisili = any(icinde_mi(n, k) for n in noktalar)
        x, y, w, h = k
        cv2.rectangle(cizim, (x, y), (x + w, y + h), RENK_KISILI if kisili else RENK_YANLIS, 2)
    for n in noktalar:
        bulundu = any(icinde_mi(n, k) for k in kutular)
        cv2.circle(cizim, (n.x, n.y), 5, RENK_BULUNAN if bulundu else RENK_KACAN, -1)
        if n.faul:
            cv2.circle(cizim, (n.x, n.y), 9, RENK_FAUL, 2)
    cv2.rectangle(cizim, (0, 0), (cizim.shape[1], 34), (0, 0, 0), cv2.FILLED)
    cv2.putText(cizim, baslik, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return cizim


def jpeg_yaz(yol: Path, goruntu: np.ndarray) -> None:
    ok, veri = cv2.imencode(".jpg", goruntu, [cv2.IMWRITE_JPEG_QUALITY, JPEG_KALITE])
    if not ok:
        raise OSError(f"JPEG kodlanamadı: {yol}")
    yol.write_bytes(veri.tobytes())


def gorselleri_yaz(aksiyon_id: str, kare: np.ndarray, noktalar: list[Nokta],
                   kutular: dict[str, list[Kutu]], sonuclar: list[KareSonucu]) -> None:
    GORSEL_KOK.mkdir(parents=True, exist_ok=True)
    parcalar = []
    for yontem in ("otsu", "haar_upperbody_saha", "yolo_saha"):
        s = next(r for r in sonuclar if r.yontem == yontem)
        baslik = f"{yontem}: {s.isabet}/{s.kisi} kisi, {s.yanlis_alarm} yanlis alarm"
        parcalar.append(gorsel_ciz(kare, noktalar, kutular[yontem], baslik))
    ad = aksiyon_id.replace("/", "_")
    jpeg_yaz(GORSEL_KOK / f"{ad}.jpg", np.vstack(parcalar))


# --- Ana akış ------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gorsel", type=int, default=VARSAYILAN_GORSEL,
                    help="kaç kare için görsel yazılsın (0 = hiç)")
    args = ap.parse_args()

    etiketler = etiketleri_oku(ETIKET_CSV)
    kartlar = kartlari_oku(KARE_LISTESI_CSV)
    cascadeler = haar_yukle()
    yolo_bul = yolo_yukle()
    print(f"Etiketli kare: {len(etiketler)}, işaretli kişi: {sum(map(len, etiketler.values()))}")

    sonuclar: list[KareSonucu] = []
    eksik = []
    for sira, (aksiyon_id, noktalar) in enumerate(etiketler.items()):
        yol = KARE_KOK / aksiyon_id / "kare_075.jpg"
        kare = cv2.imread(str(yol))
        if kare is None:
            eksik.append(aksiyon_id)
            continue
        kutular = tum_yontemler(kare, zaman_degisimi_oku(aksiyon_id), cascadeler, yolo_bul)
        kare_sonuclari = [eslestir(aksiyon_id, kartlar.get(aksiyon_id, "?"), y, noktalar, kutular[y])
                          for y in YONTEM_SIRASI]
        sonuclar.extend(kare_sonuclari)
        if sira < args.gorsel:
            gorselleri_yaz(aksiyon_id, kare, noktalar, kutular, kare_sonuclari)

    if eksik:
        print(f"UYARI: {len(eksik)} kare okunamadı, atlandı: {', '.join(eksik)}")
    if not sonuclar:
        sys.exit("Ölçülecek kare yok.")

    csv_yaz(KARE_CSV, [vars(s) for s in sonuclar])
    ozet = ozetle(sonuclar)
    csv_yaz(OZET_CSV, ozet)
    ozeti_yazdir(ozet)
    print(f"\nTablolar: {KARE_CSV.name}, {OZET_CSV.name} (5_sonuclar/tablolar/)")
    if args.gorsel:
        print(f"Görseller: {GORSEL_KOK}")


if __name__ == "__main__":
    main()
