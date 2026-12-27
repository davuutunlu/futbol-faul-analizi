"""Süre + rol denemesi (17 Ara): faul ikilisi 1 sn önce – 2 sn sonra izlenebiliyor mu, kimin faul yaptığı anlaşılıyor mu?

Yalnız EĞİTİM kümesinden 40 pozisyon (tekrar_kamera_denemesi.py ile aynı 40; ikilisi doğru olanlar gözle biliniyor).
Canlı akıştan farkı: pencere sabit değil, ikiliyle birlikte kayar; kamera hareketi arka plan noktalarından (LK optik
akış + RANSAC) çıkarılır, böylece hızlar sahaya göredir. Kart etiketi hiçbir adımda kullanılmaz.

Rol: "gelen" = temastan önceki 0,5 sn'de rakibe doğru daha hızlı yaklaşan; "düşen" = temastan sonra gövdesi daha çok
eğilen. Faul yapan = gelen − düşen puanı yüksek olan; iki ipucu aynı kişiyi gösteriyorsa "uyumlu".

Geçme ölçütü (sonuç görülmeden yazıldı): (1) pozisyonların en az %70'inde iki oyuncu da temas sonrası karelerin en az
%70'inde izli; (2) gözle: izlenen kişilerin sonda da aynı kişiler olduğu pozisyon en az %70. Biri tutmazsa tam koşu önerilmez.

Çalıştırma (PowerShell, proje klasöründe; GPU):
  %USERPROFILE%/futbol_veri/gpu_env/Scripts/python.exe 3_kod/8_iyilestirme/sure_rol_denemesi.py
Çıktı (NDA, OneDrive dışı): futbol_veri/sure_rol/ → deneme40.csv, izler/*.npz, serit_XX.jpg
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

KOD_KOK = Path(__file__).resolve().parents[1]
for klasor in ("4_vucut_noktalari", "8_iyilestirme"):
    sys.path.insert(0, str(KOD_KOK / klasor))
import ozellikler as oz  # noqa: E402
import yolo_poz  # noqa: E402
from tekrar_kamera_denemesi import KEMIKLER, canli  # noqa: E402
from tum_pozisyonlar import gorunur_govde_merkezi, iskelet_kutusu  # noqa: E402

VIDEO_KOK = oz.VERI_KOK / "mvfoul_720p"
CIKTI = oz.VERI_KOK / "sure_rol"
TEMAS = oz.TEMAS_KARESI
KARELER = tuple(range(51, 124, 2))      # −0,96 sn … +1,92 sn, 0,08 sn adım (klipler 125–126 kare)
SERIT = (51, 63, 75, 87, 99, 111, 123)
KOPMA_KAT = 1.0                         # kamera hareketi çıkarıldığı için canlı akıştaki 1,5'ten dar
MAX_KOPMA_ADIM = 4                      # eşik en çok bu kadar kayıp kare için büyür (uzaktaki kişiye atlamasın)
YAKLASMA_KARE = 6                       # temas öncesi 6 adım ≈ 0,5 sn
FPS_ADIM = oz.KARE_ARASI_SN
RENKLER = ((0, 0, 255), (255, 80, 0))   # faul yapan (tahmin) kırmızı, yapılan mavi


def kareleri_oku(aid: str) -> dict[int, np.ndarray]:
    v, kareler = cv2.VideoCapture(str(VIDEO_KOK / aid / "clip_0.mp4")), {}
    for i in range(KARELER[-1] + 1):
        ok, kare = v.read()
        if not ok:
            break
        if i in KARELER or i == TEMAS:
            kareler[i] = kare
    v.release()
    return kareler


def kamera_gecisi(once: np.ndarray, sonra: np.ndarray) -> np.ndarray | None:
    """once → sonra benzerlik dönüşümü (2×3). Eşleşme zayıfsa (kamera kesmesi) None."""
    g0, g1 = (cv2.cvtColor(k, cv2.COLOR_BGR2GRAY) for k in (once, sonra))
    n0 = cv2.goodFeaturesToTrack(g0, 600, 0.01, 12)
    if n0 is None:
        return None
    n1, durum, _ = cv2.calcOpticalFlowPyrLK(g0, g1, n0, None, winSize=(25, 25), maxLevel=4)
    iyi = durum.ravel() == 1
    if iyi.sum() < 30:
        return None
    M, ic = cv2.estimateAffinePartial2D(n0[iyi], n1[iyi], method=cv2.RANSAC, ransacReprojThreshold=2.5)
    return M if M is not None and ic.mean() >= 0.35 else None


def tasi(p: np.ndarray, M: np.ndarray) -> np.ndarray:
    q = p.copy()
    q[:, :2] = p[:, :2] @ M[:, :2].T + M[:, 2]
    return q


def pencere_pozlari(model, kare: np.ndarray, a: np.ndarray, b: np.ndarray) -> list[np.ndarray]:
    """İkili tek pencereye sığıyorsa bir, ayrıldıysa iki pencere."""
    kh, kw = kare.shape[:2]
    ka, kb = iskelet_kutusu(a), iskelet_kutusu(b)
    ortak = yolo_poz.ikili_kutusu(ka, kb)
    kutular = [ortak] if max(ortak.w, ortak.h) <= 2.2 * max(ka.h, kb.h, ka.w, kb.w) else [ka, kb]
    pozlar = []
    for k in kutular:
        pozlar += oz.penceredeki_pozlar(model, kare, oz.ikili_penceresi(k, kw, kh))
    return [p for p in pozlar if gorunur_govde_merkezi(p) is not None and iskelet_kutusu(p) is not None]


def izle(model, kareler: dict, gecis: dict, bas: int, a0, b0) -> tuple[dict, dict]:
    boy = oz._referans_boy(a0, b0)
    a_iz, b_iz = {bas: a0}, {bas: b0}
    sira = [n for n in KARELER if n in kareler]
    for yon in ([n for n in sira if n > bas], [n for n in sira if n < bas][::-1]):
        a_son, b_son, ka, kb, onceki = a0, b0, 0, 0, bas
        for n in yon:
            M = gecis.get((onceki, n))
            if M is None:
                break                           # kamera kesmesi: sonrası izlenemez
            a_son, b_son, onceki = tasi(a_son, M), tasi(b_son, M), n
            ka, kb = min(ka + 1, MAX_KOPMA_ADIM), min(kb + 1, MAX_KOPMA_ADIM)
            a, b = oz._ortak_ata(pencere_pozlari(model, kareler[n], a_son, b_son), a_son, b_son,
                                 KOPMA_KAT * boy * ka, KOPMA_KAT * boy * kb)
            if a is not None:
                a_iz[n], a_son, ka = a, a, 0
            if b is not None:
                b_iz[n], b_son, kb = b, b, 0
    return a_iz, b_iz


def gecisler(kareler: dict, bas: int) -> dict:
    sira = sorted(n for n in kareler if n in KARELER)
    ciftler = list(zip(sira, sira[1:]))
    g = {}
    for x, y in ciftler:
        M = kamera_gecisi(kareler[x], kareler[y])
        if M is not None:
            g[(x, y)], g[(y, x)] = M, cv2.invertAffineTransform(M)
    return g


def saha_merkezleri(iz: dict, gecis: dict) -> dict[int, np.ndarray]:
    """Gövde merkezleri, kamera hareketi çıkarılmış olarak temas karesinin düzleminde."""
    merkez = {}
    for n, p in iz.items():
        nokta, m, adim = gorunur_govde_merkezi(p), n, 2 if n < TEMAS else -2
        while m != TEMAS and nokta is not None:
            M = gecis.get((m, m + adim))
            nokta, m = (None if M is None else M[:, :2] @ nokta + M[:, 2]), m + adim
        if nokta is not None:
            merkez[n] = nokta
    return merkez


def yaklasma(benim: dict, rakip: dict, boy: float) -> float:
    """Temastan önceki ~0,5 sn'de rakibin temas anındaki yerine doğru kendi hızı (gövde boyu / sn)."""
    once = [n for n in sorted(benim) if TEMAS - 2 * YAKLASMA_KARE <= n <= TEMAS]
    hedef = rakip.get(TEMAS, rakip[min(rakip, key=lambda n: abs(n - TEMAS))] if rakip else None)
    if len(once) < 3 or hedef is None:
        return np.nan
    d0, d1 = (np.linalg.norm(benim[n] - hedef) for n in (once[0], once[-1]))
    return float((d0 - d1) / boy / ((once[-1] - once[0]) / 2 * FPS_ADIM))


def sonrasi(iz: dict) -> dict:
    e = {n: v for n, p in iz.items() if n >= TEMAS and (v := oz.egim(p)) is not None}
    yerde = [n for n, v in e.items() if v > 50]
    return {"max_egim": max(e.values(), default=np.nan), "yerde_sn": len(yerde) * FPS_ADIM,
            "sonda_yerde": int(any(n >= KARELER[-1] - 12 for n in yerde)) if e else np.nan}


def roller(a: dict, b: dict) -> tuple[int, bool]:
    """(faul yapan 0/1, iki ipucu uyumlu mu). Ölçekler: 3 gövde boyu/sn yaklaşma ve 45° eğim farkı eşdeğer."""
    gelen = np.nan_to_num(a["yaklasma"] - b["yaklasma"]) / 3.0
    dusen = np.nan_to_num(b["max_egim"] - a["max_egim"]) / 45.0
    return int(gelen + dusen < 0), bool(gelen * dusen > 0)


def serit(kareler: dict, izler: tuple, yapan: int, baslik: str) -> np.ndarray:
    parcalar, son = [], None
    for n in SERIT:
        kare = kareler.get(n)
        if kare is None:
            parcalar.append(np.zeros((240, 240, 3), np.uint8))
            continue
        kare = kare.copy()
        for k, iz in enumerate(izler):
            if n in iz:
                for i, j in KEMIKLER:
                    if oz.gorunur(iz[n], i) and oz.gorunur(iz[n], j):
                        cv2.line(kare, tuple(int(v) for v in iz[n][i, :2]), tuple(int(v) for v in iz[n][j, :2]),
                                 RENKLER[0 if k == yapan else 1], 1, cv2.LINE_AA)
        m = [gorunur_govde_merkezi(iz[n]) for iz in izler if n in iz]
        son = np.mean(m, axis=0) if m else son
        c = son if son is not None else np.array([640, 360])
        x, y = int(np.clip(c[0] - 80, 0, 1120)), int(np.clip(c[1] - 80, 0, 560))
        p = cv2.resize(kare[y:y + 160, x:x + 160], (240, 240), interpolation=cv2.INTER_CUBIC)
        cv2.putText(p, f"{(n - TEMAS) / 25:+.1f}s {'+'.join('YM'[k != yapan] for k, iz in enumerate(izler) if n in iz)}",
                    (4, 14), 0, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        parcalar.append(p)
    satir = np.hstack(parcalar)
    cv2.putText(satir, baslik, (4, 234), 0, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return satir


def isle(model, aid: str, eski: pd.DataFrame, no: int) -> tuple[dict, np.ndarray] | None:
    ikili, kare_no = canli(aid, eski)
    if ikili is None:
        return None
    kareler = kareleri_oku(aid)
    gecis = gecisler(kareler, kare_no)
    a_iz, b_iz = izle(model, kareler, gecis, kare_no, *ikili)
    (CIKTI / "izler").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CIKTI / "izler" / f"{aid.replace('/', '_')}.npz",
                        a_kare=list(a_iz), a=np.stack(list(a_iz.values())), b_kare=list(b_iz), b=np.stack(list(b_iz.values())),
                        gecis_kare=np.array(list(gecis)).reshape(-1, 2), gecis=np.array(list(gecis.values())).reshape(-1, 2, 3))
    boy = oz._referans_boy(*ikili)
    ma, mb = saha_merkezleri(a_iz, gecis), saha_merkezleri(b_iz, gecis)
    a = {"yaklasma": yaklasma(ma, mb, boy), **sonrasi(a_iz)}
    b = {"yaklasma": yaklasma(mb, ma, boy), **sonrasi(b_iz)}
    yapan, uyumlu = roller(a, b)
    once, sonra = [n for n in KARELER if n < TEMAS], [n for n in KARELER if n > TEMAS]
    oran = lambda ks: sum(n in a_iz and n in b_iz for n in ks) / len(ks)  # noqa: E731
    r = {"no": no, "aksiyon_id": aid, "iz_once": oran(once), "iz_sonra": oran(sonra),
         "kamera_kesik": sum((x, x + 2) not in gecis for x in KARELER[:-1]), "uyumlu": int(uyumlu),
         **{f"yapan_{k}": v for k, v in (a, b)[yapan].items()}, **{f"yapilan_{k}": v for k, v in (a, b)[1 - yapan].items()}}
    return r, serit(kareler, (a_iz, b_iz), yapan, f"{no}")


def main() -> None:
    CIKTI.mkdir(parents=True, exist_ok=True)
    liste = pd.read_csv(oz.VERI_KOK / "tekrar_ornekleri" / "gozle_degerlendirme.csv")
    eski = pd.read_csv(oz.OZELLIK_CSV, encoding="utf-8-sig").set_index("aksiyon_id")
    model, _ = oz.model_hazirla("yolo", yolo_poz.model_yukle())
    satirlar, seritler, bas = [], [], time.perf_counter()
    for s in liste.itertuples():
        sonuc = isle(model, s.aksiyon_id, eski, s.no)
        if sonuc is None:
            print(f"  {s.no}: ikili yok", flush=True)
            continue
        satirlar.append({**sonuc[0], "ikili_dogru": s.canli_dogru})
        seritler.append(sonuc[1])
        print(f"  {s.no}/40 iz sonra {sonuc[0]['iz_sonra']:.2f} ({time.perf_counter() - bas:.0f} sn)", flush=True)
    for i in range(0, len(seritler), 5):
        cv2.imwrite(str(CIKTI / f"serit_{i // 5:02d}.jpg"), np.vstack(seritler[i:i + 5]))
    t = pd.DataFrame(satirlar)
    t.to_csv(CIKTI / "deneme40.csv", index=False, encoding="utf-8")
    print(f"\n{len(t)} pozisyon; iz_sonra ≥ 0,70: {(t.iz_sonra >= .7).mean():.0%}; iz_once ≥ 0,70: {(t.iz_once >= .7).mean():.0%}")
    print(t.drop(columns="aksiyon_id").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
