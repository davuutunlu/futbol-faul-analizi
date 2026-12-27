"""Görünüm tabanlı iki karşılaştırma yöntemi (27 Ara): HOG + SVM ve sıfırdan eğitilen basit CNN, kart kararı için.

Ana sistem karara vücut noktası ölçülerinden gider. Burada aynı pozisyonların GÖRÜNTÜSÜNDEN doğrudan kart kararı
verilir; böylece "iskelet ölçüleri yerine görüntünün kendisi kullanılsa ne olurdu" sorusu ölçülür.

Kural (sonuç görülmeden yazıldı):
  - Eğitim: ana sistemin 492 eğitim pozisyonu. Ölçüm: aynı 76 doğrulama pozisyonu. Test AÇILMAZ (test pozisyonu
    listeye girerse script durur).
  - Girdi iki yöntemde aynı: canlı açı (clip_0), seçilen faul ikilisinin çevresi (320 px kare; ana sistemin seçtiği
    ikili), temas çevresindeki 5 kare (goruntu_ozellikleri.py ile aynı kırpma).
  - Ayarlar yalnız eğitim kümesinde, maça göre gruplu 5 katlı çapraz doğrulamayla seçilir (makro F1).
      HOG + SVM: 128 x 128 gri, 8.100 boyut, 5 karenin ortalaması; doğrusal ve RBF çekirdek, C = 0,01…10.
      CNN: 96 x 96 RGB, 4 evrişim katmanı; kareler ayrı örnek, pozisyon kararı 5 karenin olasılık ortalaması.
           Durma turu eğitimin %20'lik (maça göre ayrılmış) iç payında seçilir. 3 tohum.
  - Doğrulama kümesi yalnız son ölçümde kullanılır. Ana sistem sonuçtan bağımsız olarak değişmez.

Çalıştırma (PowerShell, proje klasöründe; %USERPROFILE%/futbol_veri/gpu_env/Scripts/python.exe ile):
  ... 3_kod/6_karsilastirma/gorunum_taban_cizgileri.py --kirp   (video okuma, CPU)
  ... 3_kod/6_karsilastirma/gorunum_taban_cizgileri.py --hog
  ... 3_kod/6_karsilastirma/gorunum_taban_cizgileri.py --cnn
Çıktı: futbol_veri/gorunum_taban/kirpintilar.npz (NDA); 5_sonuclar/tablolar/gorunum_hog_svm.csv, gorunum_cnn.csv,
       gorunum_cnn_egri.csv (tur başına kayıp ve makro F1)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

KOD_KOK = Path(__file__).resolve().parents[1]
for klasor in ("5_karar", "8_iyilestirme", "ortak"):
    sys.path.insert(0, str(KOD_KOK / klasor))
from veri_hazirla import SINIFLAR, TABLO_KOK, oku, olc  # noqa: E402
from yollar import VERI_KOK  # noqa: E402

CIKTI = VERI_KOK / "gorunum_taban"                 # NDA: OneDrive dışı
KIRPINTI = CIKTI / "kirpintilar.npz"
RESMI = {"egitim": "train", "dogrulama": "valid"}
KAT = 5
SVM_IZGARA = [("linear", c) for c in (0.001, 0.01, 0.1, 1.0)] + [("rbf", c) for c in (0.1, 1.0, 10.0)]
CNN_BOYUT, CNN_TUR, CNN_SABIR, CNN_YIGIN, CNN_LR, CNN_L2, CNN_DROPOUT = 96, 60, 12, 64, 1e-3, 1e-4, 0.5
TOHUMLAR = (0, 1, 2)
IC_PAY_KAT = 5                                     # iç durma payı: 1/5


# --- Kırpıntılar ----------------------------------------------------------------------
def pozisyonlar() -> pd.DataFrame:
    t = oku().query("kume in ['egitim', 'dogrulama']")[["aksiyon_id", "kume", "kart", "secilen_aday"]]
    if t["aksiyon_id"].str.startswith("test/").any():
        raise SystemExit("DURDU: listede test pozisyonu var")
    return t.reset_index(drop=True)


def kirp() -> None:
    """Her pozisyon için ikilinin çevresinden 5 kare (224 px RGB); HOG ve CNN aynı kırpıntıyı kullanır."""
    import goruntu_ozellikleri as go
    CIKTI.mkdir(parents=True, exist_ok=True)
    t = pozisyonlar().assign(poz_kok=str(go.oz.POZ_KOK))

    def oku_bir(s) -> np.ndarray | None:
        cx, cy = go.ikili_merkezi(s)
        kareler = go.klip_kareleri(go.VIDEO_KOK / s.aksiyon_id / "clip_0.mp4", 1.0)
        if kareler is None:
            return None
        return np.stack([go.kirp(kareler[k], cx, cy, go.IKILI_KENAR) for k in go.DINO_SIRA])

    bas = time.perf_counter()
    with ThreadPoolExecutor(3) as havuz:
        diziler = list(havuz.map(oku_bir, t.itertuples()))
    eksik = [a for a, d in zip(t["aksiyon_id"], diziler) if d is None]
    if eksik:
        raise SystemExit(f"DURDU: {len(eksik)} pozisyonun videosu okunamadı: {eksik[:5]}")
    np.savez_compressed(KIRPINTI, kare=np.stack(diziler), aksiyon_id=t["aksiyon_id"].to_numpy(str),
                        kume=t["kume"].to_numpy(str), y=t["kart"].map(SINIFLAR.index).to_numpy(int))
    print(f"{len(t)} pozisyon, {(time.perf_counter() - bas) / 60:.1f} dk: {KIRPINTI}")


def yukle() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(kareler, y, eğitim maskesi, maç numarası)."""
    with np.load(KIRPINTI) as d:
        kare, aid, kume, y = d["kare"], d["aksiyon_id"], d["kume"], d["y"]
    mac = []
    notlar = {k: json.loads((VERI_KOK / "mvfoul_720p" / r / "annotations.json").read_text(encoding="utf-8"))["Actions"]
              for k, r in RESMI.items()}
    for a, k in zip(aid, kume):
        mac.append(notlar[k][a.split("_")[-1]]["UrlLocal"])
    return kare, y, kume == "egitim", pd.factorize(np.array(mac))[0]


def satir(ad: str, y: np.ndarray, p: np.ndarray) -> dict:
    from sklearn.metrics import f1_score, precision_score, recall_score
    ortak = dict(average="macro", labels=[0, 1, 2], zero_division=0)
    return {"yontem": ad, **{k: round(v, 3) for k, v in olc(y, p).items()},
            "makro_kesinlik": round(precision_score(y, p, **ortak), 3),
            "makro_duyarlilik": round(recall_score(y, p, **ortak), 3),
            **{f"f1_{s}": round(v, 3) for s, v in
               zip(SINIFLAR, f1_score(y, p, average=None, labels=[0, 1, 2], zero_division=0))},
            "karisiklik": json.dumps(pd.crosstab(pd.Categorical(y, [0, 1, 2]), pd.Categorical(p, [0, 1, 2]),
                                                 dropna=False).to_numpy().tolist())}


# --- HOG + SVM ------------------------------------------------------------------------
def hog_vektorleri(kare: np.ndarray) -> np.ndarray:
    import cv2
    from hog_ozellikleri import BOYUT, HOG
    def bir(k: np.ndarray) -> np.ndarray:
        return HOG.compute(cv2.resize(cv2.cvtColor(k, cv2.COLOR_RGB2GRAY), (BOYUT, BOYUT),
                                      interpolation=cv2.INTER_AREA)).ravel()
    return np.stack([np.mean([bir(k) for k in poz], axis=0) for poz in kare])


def hog_svm() -> None:
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    kare, y, eg, mac = yukle()
    X = hog_vektorleri(kare)
    kur = lambda cek, c: make_pipeline(StandardScaler(), SVC(kernel=cek, C=c, class_weight="balanced"))  # noqa: E731
    satirlar = []
    for cek, c in SVM_IZGARA:
        skor = []
        for r in range(3):
            p = np.zeros(eg.sum(), int)
            for e, s in StratifiedGroupKFold(KAT, shuffle=True, random_state=r).split(X[eg], y[eg], mac[eg]):
                p[s] = kur(cek, c).fit(X[eg][e], y[eg][e]).predict(X[eg][s])
            skor.append(olc(y[eg], p)["makro_f1"])
        satirlar.append({"cekirdek": cek, "C": c, "cd_makro_f1": round(np.mean(skor), 3), "cd_std": round(np.std(skor), 3)})
        print(satirlar[-1], flush=True)
    en_iyi = max(satirlar, key=lambda s: s["cd_makro_f1"])
    model = kur(en_iyi["cekirdek"], en_iyi["C"]).fit(X[eg], y[eg])
    sonuc = {**satir("HOG + SVM", y[~eg], model.predict(X[~eg])), "secilen": f"{en_iyi['cekirdek']}, C={en_iyi['C']}",
             "cd_makro_f1": en_iyi["cd_makro_f1"], "egitim_dogrulugu": round((model.predict(X[eg]) == y[eg]).mean(), 3)}
    pd.DataFrame([sonuc]).to_csv(TABLO_KOK / "gorunum_hog_svm.csv", index=False, encoding="utf-8")
    pd.DataFrame(satirlar).to_csv(TABLO_KOK / "gorunum_hog_svm_arama.csv", index=False, encoding="utf-8")
    print(sonuc)


# --- CNN ------------------------------------------------------------------------------
def cnn_kur():
    import torch.nn as nn
    def blok(g: int, c: int) -> list:
        return [nn.Conv2d(g, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(), nn.MaxPool2d(2)]
    return nn.Sequential(*blok(3, 16), *blok(16, 32), *blok(32, 64), *blok(64, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Dropout(CNN_DROPOUT), nn.Linear(128, 3))


def cnn_olasilik(model, x) -> np.ndarray:
    """x: (pozisyon, 5, 3, H, W). Pozisyon olasılığı = 5 karenin ortalaması."""
    import torch
    model.eval()
    with torch.inference_mode():
        cikti = [torch.softmax(model(x[i:i + 32].flatten(0, 1)), 1).view(-1, x.shape[1], 3).mean(1) for i in range(0, len(x), 32)]
    return torch.cat(cikti).numpy()


def cnn_egit(x, y: np.ndarray, ic_e: np.ndarray, ic_d: np.ndarray, tohum: int) -> tuple[object, list[dict]]:
    """İç payda (maça göre ayrılmış) makro F1 yerine kayıp izlenir: küçük payda F1 çok oynak."""
    import copy

    import torch
    torch.manual_seed(tohum)
    rng, model = np.random.default_rng(tohum), cnn_kur()
    agirlik = torch.tensor(len(ic_e) / (3 * np.bincount(y[ic_e], minlength=3)), dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=CNN_LR, weight_decay=CNN_L2)
    kayip_f, yt = torch.nn.CrossEntropyLoss(weight=agirlik), torch.from_numpy(y)
    kare_sirasi = np.array([(p, k) for p in ic_e for k in range(x.shape[1])])
    en_iyi, en_iyi_model, bekle, egri = np.inf, None, 0, []
    for tur in range(1, CNN_TUR + 1):
        model.train()
        sira, toplam = rng.permutation(len(kare_sirasi)), 0.0
        for i in range(0, len(sira), CNN_YIGIN):
            p, k = kare_sirasi[sira[i:i + CNN_YIGIN]].T
            girdi = x[p, k]
            ayna = torch.from_numpy(rng.random(len(p)) < 0.5)
            girdi = torch.where(ayna[:, None, None, None], girdi.flip(-1), girdi)
            kayma = rng.integers(-6, 7, 2)
            girdi = torch.roll(girdi, tuple(int(v) for v in kayma), (-2, -1))
            kayip = kayip_f(model(girdi), yt[p])
            opt.zero_grad()
            kayip.backward()
            opt.step()
            toplam += kayip.item() * len(p)
        ol = {ad: cnn_olasilik(model, x[i]) for ad, i in (("egitim", ic_e), ("ic", ic_d))}
        w = agirlik.numpy()
        ce = {ad: float(np.average(-np.log(ol[ad][np.arange(len(i)), y[i]] + 1e-9), weights=w[y[i]]))
              for ad, i in (("egitim", ic_e), ("ic", ic_d))}
        egri.append({"tohum": tohum, "tur": tur, "egitim_kayip": ce["egitim"], "ic_kayip": ce["ic"],
                     "egitim_makro_f1": olc(y[ic_e], ol["egitim"].argmax(1))["makro_f1"],
                     "ic_makro_f1": olc(y[ic_d], ol["ic"].argmax(1))["makro_f1"]})
        if ce["ic"] < en_iyi:
            en_iyi, en_iyi_model, bekle = ce["ic"], copy.deepcopy(model), 0
        else:
            bekle += 1
        if bekle >= CNN_SABIR:
            break
    return en_iyi_model, egri


def cnn() -> None:
    import cv2
    import torch
    from sklearn.model_selection import StratifiedGroupKFold
    torch.set_num_threads(4)
    kare, y, eg, mac = yukle()
    kucuk = np.stack([[cv2.resize(k, (CNN_BOYUT, CNN_BOYUT), interpolation=cv2.INTER_AREA) for k in p] for p in kare])
    x = torch.from_numpy(kucuk).permute(0, 1, 4, 2, 3).float() / 255
    e_idx, d_idx = np.flatnonzero(eg), np.flatnonzero(~eg)
    ort, std = x[e_idx].mean((0, 1, 3, 4)), x[e_idx].std((0, 1, 3, 4))         # yalnız eğitimden
    x = (x - ort.view(1, 1, 3, 1, 1)) / std.view(1, 1, 3, 1, 1)
    satirlar, egriler, bas = [], [], time.perf_counter()
    for t in TOHUMLAR:
        ic_e, ic_d = next(StratifiedGroupKFold(IC_PAY_KAT, shuffle=True, random_state=t).split(e_idx, y[e_idx], mac[e_idx]))
        model, egri = cnn_egit(x, y, e_idx[ic_e], e_idx[ic_d], t)
        egriler += egri
        p = cnn_olasilik(model, x[d_idx]).argmax(1)
        satirlar.append({**satir("CNN", y[d_idx], p), "tohum": t, "tur": len(egri),
                         "secilen_tur": int(np.argmin([e["ic_kayip"] for e in egri])) + 1,
                         "egitim_dogrulugu": round((cnn_olasilik(model, x[e_idx[ic_e]]).argmax(1) == y[e_idx[ic_e]]).mean(), 3)})
        print(satirlar[-1], f"{(time.perf_counter() - bas) / 60:.1f} dk", flush=True)
    pd.DataFrame(satirlar).to_csv(TABLO_KOK / "gorunum_cnn.csv", index=False, encoding="utf-8")
    pd.DataFrame(egriler).round(4).to_csv(TABLO_KOK / "gorunum_cnn_egri.csv", index=False, encoding="utf-8")
    print("parametre", sum(p.numel() for p in cnn_kur().parameters()))
    print(pd.DataFrame(satirlar)[["dogruluk", "makro_f1", "makro_kesinlik", "makro_duyarlilik"]].agg(["mean", "std"]).round(3))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for ad in ("kirp", "hog", "cnn"):
        ap.add_argument(f"--{ad}", action="store_true")
    args = ap.parse_args()
    if args.kirp:
        kirp()
    if args.hog:
        hog_svm()
    if args.cnn:
        cnn()


if __name__ == "__main__":
    main()
