"""4. hafta, 3. gün: eğitilen sınıflandırıcılarla kart kararı (ders 14: dropout, erken durdurma, L2).

Girdi: veri_hazirla.hazirla() (eksikler eğitim ortancasıyla dolu, eğitim istatistikleriyle ölçekli, 18 sütun).

Modeller (hepsi sınıf ağırlıklı: kırmızı az, ağırlık = sınıf sıklığının tersi):
  LR  : lojistik regresyon; C (L2 düzenlileştirmenin tersi) ızgarası.
  RO  : rastgele orman (300 ağaç); derinlik ve yaprak başına en az örnek ızgarası.
  MLP : PyTorch, tek gizli katman + ReLU + DROPOUT; L2 = Adam weight_decay; ERKEN DURDURMA: eğitim
        parçasının %20'si ayrılır, onun kaybı 30 tur iyileşmezse durur ve en iyi ağırlıklar geri yüklenir.
        Küçük veride tek eğitim çok oynak olduğu için 3 farklı tohumla eğitilip olasılıkları ortalanır.

Seçim (2. günün dersi: 76 pozisyonluk doğrulamada çok aday denemek şans eseri iyi sonuç verir):
  1. Her modelin hiperparametresi EĞİTİM kümesinde 5 katlı tabakalı çapraz doğrulamanın makro F1
     ortalamasıyla seçilir (492 pozisyon: doğrulamadan çok daha az gürültülü). Doğrulamaya bakılmaz.
  2. Seçilen ayar tüm eğitim kümesinde eğitilir, DOĞRULAMADA ölçülür (bağımsız kontrol).
  3. Permütasyon testi: doğrulama etiketleri 5000 kez karıştırılır. Üç model arasından doğrulamada en
     iyisini seçmenin şansı için "seçim dahil" p de verilir. LR için ayrıca ÇD permütasyonu (200 kez eğitim
     etiketleri karıştırılıp ÇD + C seçimi tekrarlanır): 492 pozisyondan geldiği için en güvenilir şans testi.
  Not: ölçekleme ve ortanca tüm eğitimden hesaplandı (etiketsiz); çapraz doğrulamada küçük bir iyimserlik
  yaratabilir, ama etiket bilgisi sızmaz.
Test kümesine bakılmaz; 5. gün BİR KEZ ölçülür.

Çıktılar:
  5_sonuclar/tablolar/siniflandirici_sonuclari.csv   (her ayar: ÇD ortalama ± std; seçilenler: doğrulama + p)
  5_sonuclar/tablolar/lr_katsayilari.csv             (seçilen LR'nin katsayıları: hangi özellik hangi karta iter)
  5_sonuclar/grafikler/siniflandirici_karisiklik.png (doğrulamada seçilen 3 model)
Çalıştırma (PowerShell, proje klasöründe; birkaç dakika, CPU yeter):
  python 3_kod/5_karar/siniflandirici.py
"""

from __future__ import annotations

import itertools
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kural_karar import karisiklik_grafigi, makro_f1, permutasyon_p  # noqa: E402
from veri_hazirla import GRAFIK_KOK, SINIFLAR, TABLO_KOK, hazirla, olc  # noqa: E402

TOHUM = 0
KAT = 5
LR_C = (0.01, 0.1, 1.0, 10.0)
RO_DERINLIK = (3, 5, None)
RO_YAPRAK = (5, 20)
RO_AGAC = 300
MLP_GIZLI = (16, 32)
MLP_DROPOUT = (0.2, 0.5)
MLP_L2 = (1e-4, 1e-2)
MLP_TOHUMLAR = (0, 1, 2)
MLP_OGRENME = 3e-3
MLP_MAX_TUR = 1000
MLP_SABIR = 30            # erken durdurma: bu kadar tur iyileşme yoksa dur
MLP_ERKEN_PAY = 0.2       # erken durdurma için ayrılan eğitim payı
CD_PERMUTASYON_TEKRAR = 200


class DropoutMLP:
    """sklearn benzeri fit/predict; tohumlar üzerinden olasılık ortalaması."""

    def __init__(self, gizli: int, dropout: float, l2: float) -> None:
        self.gizli, self.dropout, self.l2 = gizli, dropout, l2
        self.agler: list[torch.nn.Module] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DropoutMLP":
        self.agler = [self._tek_egit(X, y, t) for t in MLP_TOHUMLAR]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xt = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            olas = np.mean([torch.softmax(ag(Xt), dim=1).numpy() for ag in self.agler], axis=0)
        return olas.argmax(axis=1)

    def _tek_egit(self, X: np.ndarray, y: np.ndarray, tohum: int) -> torch.nn.Module:
        torch.manual_seed(tohum)
        X_eg, X_dur, y_eg, y_dur = train_test_split(X, y, test_size=MLP_ERKEN_PAY, stratify=y,
                                                    random_state=tohum)
        agirlik = torch.tensor(compute_class_weight("balanced", classes=np.arange(3), y=y_eg),
                               dtype=torch.float32)
        ag = torch.nn.Sequential(torch.nn.Linear(X.shape[1], self.gizli), torch.nn.ReLU(),
                                 torch.nn.Dropout(self.dropout), torch.nn.Linear(self.gizli, 3))
        opt = torch.optim.Adam(ag.parameters(), lr=MLP_OGRENME, weight_decay=self.l2)
        kayip_fn = torch.nn.CrossEntropyLoss(weight=agirlik)
        Xe, ye = torch.tensor(X_eg, dtype=torch.float32), torch.tensor(y_eg)
        Xd, yd = torch.tensor(X_dur, dtype=torch.float32), torch.tensor(y_dur)
        en_iyi, en_iyi_durum, sabir = float("inf"), None, 0
        for _ in range(MLP_MAX_TUR):
            ag.train()
            opt.zero_grad()
            kayip_fn(ag(Xe), ye).backward()
            opt.step()
            ag.eval()
            with torch.no_grad():
                kayip = kayip_fn(ag(Xd), yd).item()
            if kayip < en_iyi - 1e-4:
                en_iyi, sabir = kayip, 0
                en_iyi_durum = {k: v.clone() for k, v in ag.state_dict().items()}
            else:
                sabir += 1
                if sabir >= MLP_SABIR:
                    break
        ag.load_state_dict(en_iyi_durum)
        ag.eval()
        return ag


@dataclass(frozen=True)
class Aday:
    model: str
    ayar: str
    fabrika: Callable[[], object]


def adaylar() -> list[Aday]:
    lr = [Aday("LR", f"C={c}", lambda c=c: LogisticRegression(C=c, class_weight="balanced", max_iter=5000))
          for c in LR_C]
    ro = [Aday("RO", f"derinlik={d} yaprak>={y}",
               lambda d=d, y=y: RandomForestClassifier(n_estimators=RO_AGAC, max_depth=d, min_samples_leaf=y,
                                                       class_weight="balanced", random_state=TOHUM, n_jobs=-1))
          for d, y in itertools.product(RO_DERINLIK, RO_YAPRAK)]
    mlp = [Aday("MLP", f"gizli={g} dropout={p} L2={l}", lambda g=g, p=p, l=l: DropoutMLP(g, p, l))
           for g, p, l in itertools.product(MLP_GIZLI, MLP_DROPOUT, MLP_L2)]
    return lr + ro + mlp


def capraz_dogrulama(aday: Aday, X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    kat = StratifiedKFold(n_splits=KAT, shuffle=True, random_state=TOHUM)
    skor = []
    for eg, ds in kat.split(X, y):
        model = aday.fabrika().fit(X[eg], y[eg])
        skor.append(makro_f1(y[ds], model.predict(X[ds])))
    return float(np.mean(skor)), float(np.std(skor))


def cd_permutasyon_p(adaylar_: list[Aday], X: np.ndarray, y: np.ndarray, gercek: float) -> float:
    """Eğitim etiketleri karıştırılıp ÇD tekrarlanır; her seferinde adayların (ızgaranın) en iyisi alınır,
    yani hiperparametre seçimi de hesaba katılır. Yalnız hızlı model (LR) için: MLP'de saatler sürer."""
    rng = np.random.default_rng(TOHUM)
    say = 0
    for _ in range(CD_PERMUTASYON_TEKRAR):
        karisik = rng.permutation(y)
        say += max(capraz_dogrulama(a, X, karisik)[0] for a in adaylar_) >= gercek
    return (say + 1) / (CD_PERMUTASYON_TEKRAR + 1)


def secilenleri_olc(secilen: pd.DataFrame, aday_sozluk: dict, veri) -> tuple[pd.DataFrame, dict, dict]:
    y_dg = veri.dogrulama.y
    tahminler, modeller, satirlar = {}, {}, []
    for _, s in secilen.iterrows():
        model = aday_sozluk[(s["model"], s["ayar"])].fabrika().fit(veri.egitim.X, veri.egitim.y)
        p = model.predict(veri.dogrulama.X)
        tahminler[s["model"]], modeller[s["model"]] = p, model
        satirlar.append({**s.to_dict(), **{f"dogrulama_{k}": v for k, v in olc(y_dg, p).items()},
                         **_sinif_f1(y_dg, p)})
    tablo = pd.DataFrame(satirlar)
    rng = np.random.default_rng(TOHUM)
    tum = list(tahminler.values())
    tablo["dogrulama_p"] = [permutasyon_p(y_dg, [tahminler[m]], makro_f1(y_dg, tahminler[m]), rng)
                            for m in tablo["model"]]
    tablo["dogrulama_p_secim_dahil"] = [permutasyon_p(y_dg, tum, makro_f1(y_dg, tahminler[m]), rng)
                                        for m in tablo["model"]]
    return tablo, tahminler, modeller


def _sinif_f1(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import f1_score
    f1 = f1_score(y, p, average=None, labels=[0, 1, 2], zero_division=0)
    return {f"dogrulama_f1_{s}": v for s, v in zip(SINIFLAR, f1)}


def lr_katsayilari(model: LogisticRegression, sutunlar: list[str]) -> pd.DataFrame:
    tablo = pd.DataFrame(model.coef_.T, index=sutunlar, columns=SINIFLAR).round(3)
    return tablo.assign(buyukluk=tablo.abs().max(axis=1)).sort_values("buyukluk", ascending=False)


def main() -> None:
    torch.set_num_threads(4)
    veri = hazirla()
    liste = adaylar()
    cd = []
    for aday in liste:
        ort, std = capraz_dogrulama(aday, veri.egitim.X, veri.egitim.y)
        cd.append({"model": aday.model, "ayar": aday.ayar, "cd_makro_f1": ort, "cd_std": std})
        print(f"  {aday.model:4s} {aday.ayar:32s} ÇD makro F1 {ort:.3f} ± {std:.3f}", flush=True)
    cd_tablo = pd.DataFrame(cd)
    secilen = cd_tablo.loc[cd_tablo.groupby("model", sort=False)["cd_makro_f1"].idxmax()]

    aday_sozluk = {(a.model, a.ayar): a for a in liste}
    olcum, tahminler, modeller = secilenleri_olc(secilen, aday_sozluk, veri)
    lr_satir = olcum["model"] == "LR"
    olcum.loc[lr_satir, "cd_p_secim_dahil"] = cd_permutasyon_p(
        [a for a in liste if a.model == "LR"], veri.egitim.X, veri.egitim.y,
        float(olcum.loc[lr_satir, "cd_makro_f1"].iloc[0]))
    sonuc = cd_tablo.merge(olcum.drop(columns=["cd_makro_f1", "cd_std"]), on=["model", "ayar"], how="left")
    sonuc.round(3).to_csv(TABLO_KOK / "siniflandirici_sonuclari.csv", index=False)
    katsayi = lr_katsayilari(modeller["LR"], veri.sutunlar)
    katsayi.to_csv(TABLO_KOK / "lr_katsayilari.csv")
    karisiklik_grafigi(veri.dogrulama.y,
                       {f"{r['model']} ({r['ayar']})": tahminler[r["model"]] for _, r in olcum.iterrows()},
                       GRAFIK_KOK / "siniflandirici_karisiklik.png")

    print("\nSeçilenler (ÇD ile), doğrulamada:")
    print(olcum[["model", "ayar", "cd_makro_f1", "cd_p_secim_dahil", "dogrulama_makro_f1", "dogrulama_dengeli_dogruluk",
                 "dogrulama_dogruluk", "dogrulama_p", "dogrulama_p_secim_dahil"]].round(3).to_string(index=False))
    print(olcum[["model"] + [f"dogrulama_f1_{s}" for s in SINIFLAR]].round(3).to_string(index=False))
    print("\nLR katsayıları (en büyük 8; pozitif = o karta iter):")
    print(katsayi.head(8).to_string())


if __name__ == "__main__":
    main()
