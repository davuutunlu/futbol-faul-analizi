"""Final raporunun veri grafikleri (27 Ara). Yalnız kayıtlı tablolar okunur; test kümesinde model ÇALIŞTIRILMAZ.

Tek yeniden eğitim MLP'nin kayıp eğrisi içindir: siniflandirici.py'nin seçtiği ayar (gizli 32, dropout 0,5,
L2 1e-4) aynı tohum ve aynı iç bölmeyle yalnız EĞİTİM kümesinde eğitilir, tur başına kayıp kaydedilir.

Çalıştırma (PowerShell, proje klasöründe):
  %USERPROFILE%/futbol_veri/gpu_env/Scripts/python.exe 3_kod/6_karsilastirma/rapor_grafikleri.py
Çıktı: 5_sonuclar/grafikler/rapor/*.png, 5_sonuclar/tablolar/mlp_kayip_egrisi.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

PROJE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJE / "3_kod" / "5_karar"))
from veri_hazirla import SINIF_ADI, SINIFLAR, TABLO_KOK, hazirla  # noqa: E402

CIKTI = PROJE / "5_sonuclar" / "grafikler" / "rapor"
MAVI, TURUNCU, KOYU, GRI, IZGARA = "#257de0", "#f47230", "#1f2937", "#6b7280", "#e5e7eb"
RENK = {"kart_yok": "#2a78d6", "sari": "#eda100", "kirmizi": "#e34948"}   # kart adıyla aynı renk (okuyanı şaşırtmasın)
LR, UZMAN = "Lojistik regresyon (C=10)", "Uzman kural K+B+S"
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.edgecolor": "#9ca3af", "axes.labelcolor": KOYU,
                     "mathtext.default": "regular", "mathtext.fontset": "custom", "mathtext.rm": "Arial", "xtick.color": GRI, "ytick.color": GRI, "text.color": KOYU, "axes.titlesize": 9.5})
virgul = lambda v, h=2: f"{v:.{h}f}".replace(".", ",").replace("-", "−")  # noqa: E731


def sade(eksen, izgara: str = "y") -> None:
    for k in ("top", "right"):
        eksen.spines[k].set_visible(False)
    eksen.grid(axis=izgara, color=IZGARA, linewidth=0.8)
    eksen.set_axisbelow(True)


def kaydet(fig, ad: str) -> None:
    CIKTI.mkdir(parents=True, exist_ok=True)
    fig.savefig(CIKTI / f"{ad}.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def sinif_dagilimi() -> None:
    secim = pd.read_csv(TABLO_KOK / "secim_sinif_sayilari.csv").set_index("kume")
    ham = pd.read_csv(TABLO_KOK / "mvfoul_sinif_sayilari.csv").set_index("kart")
    fig, (e1, e2) = plt.subplots(1, 2, figsize=(6.7, 2.7), gridspec_kw={"width_ratios": (1.5, 1), "wspace": 0.25})
    for i, s in enumerate(SINIFLAR):
        x = np.arange(3) + (i - 1) * 0.27
        y = secim.loc[["egitim", "dogrulama", "test"], s].to_numpy()
        e1.bar(x, y, width=0.25, color=RENK[s], label=SINIF_ADI[s])
        for a, b in zip(x, y):
            e1.text(a, b + 3, str(b), ha="center", fontsize=8.5)
    e1.set_xticks(range(3), ["Eğitim", "Doğrulama", "Test"])
    e1.set_ylabel("Pozisyon sayısı")
    e1.set_ylim(0, 235)
    e1.set_title("(a) Seçilen 630 pozisyon", loc="left")
    e1.legend(frameon=False, fontsize=8.5)
    kirmizi = int(ham.loc[["kirmizi", "arada_sari_kirmizi"], "TOPLAM"].sum())
    # "kart yok" burada yalnız faul verilen (Offence) ve şiddeti 1 olan pozisyonlardır; test kümesi örnektir
    dogal = {"kart_yok": 153, "sari": int(ham.loc["sari", "test"]), "kirmizi": int(ham.loc[["kirmizi", "arada_sari_kirmizi"], "test"].sum())}
    top = sum(dogal.values())
    for i, s in enumerate(SINIFLAR):
        e2.bar(i, 100 * dogal[s] / top, width=0.6, color=RENK[s])
        e2.text(i, 100 * dogal[s] / top + 1.5, f"%{virgul(100 * dogal[s] / top, 1)}", ha="center", fontsize=8.5)
    e2.set_xticks(range(3), [SINIF_ADI[s] for s in SINIFLAR])
    e2.set_ylabel("Oran (%)")
    e2.set_ylim(0, 78)
    e2.set_title(f"(b) Resmî testin doğal dağılımı (n={top})", loc="left")
    for e in (e1, e2):
        sade(e)
    kaydet(fig, "sinif_dagilimi")
    print("doğal dağılım", dogal, "indirilen verideki kırmızı", kirmizi)


def karisiklik() -> None:
    t = pd.read_csv(TABLO_KOK / "test_tahminleri.csv", encoding="utf-8-sig")
    fig, eksenler = plt.subplots(1, 2, figsize=(6.7, 3.0), gridspec_kw={"wspace": 0.45})
    for e, (kolon, ad) in zip(eksenler, ((LR, "(a) Lojistik regresyon"), (UZMAN, "(b) Uzman kuralları"))):
        m = pd.crosstab(t["gercek"], t[kolon]).reindex(index=SINIFLAR, columns=SINIFLAR, fill_value=0).to_numpy()
        oran = m / m.sum(axis=1, keepdims=True)
        e.imshow(oran, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                e.text(j, i, f"{m[i, j]}\n(%{virgul(100 * oran[i, j], 1)})", ha="center", va="center", fontsize=9,
                       color="white" if oran[i, j] > 0.55 else KOYU, fontweight="bold" if i == j else "normal")
        adlar = [SINIF_ADI[s] for s in SINIFLAR]
        e.set_xticks(range(3), adlar)
        e.set_yticks(range(3), [f"{a}\n(n={n})" for a, n in zip(adlar, m.sum(axis=1))])
        e.set_xlabel("Sistemin kararı")
        e.set_ylabel("Uzman hakem etiketi")
        e.set_title(ad, loc="left")
        e.tick_params(length=0)
        for k in e.spines.values():
            k.set_visible(False)
    kaydet(fig, "karisiklik")


def mlp_egrisi() -> pd.DataFrame:
    """siniflandirici.DropoutMLP._tek_egit ile aynı adımlar; ek olarak eğitim kaybı (dropout kapalı) yazılır."""
    import torch
    from siniflandirici import MLP_ERKEN_PAY, MLP_MAX_TUR, MLP_OGRENME, MLP_SABIR, MLP_TOHUMLAR
    from sklearn.model_selection import train_test_split
    from sklearn.utils.class_weight import compute_class_weight
    veri, satirlar = hazirla(), []
    X, y = veri.egitim.X, veri.egitim.y
    for tohum in MLP_TOHUMLAR:
        torch.manual_seed(tohum)
        Xe, Xd, ye, yd = train_test_split(X, y, test_size=MLP_ERKEN_PAY, stratify=y, random_state=tohum)
        agirlik = torch.tensor(compute_class_weight("balanced", classes=np.arange(3), y=ye), dtype=torch.float32)
        ag = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 32), torch.nn.ReLU(), torch.nn.Dropout(0.5), torch.nn.Linear(32, 3))
        opt, kayip_fn = torch.optim.Adam(ag.parameters(), lr=MLP_OGRENME, weight_decay=1e-4), torch.nn.CrossEntropyLoss(weight=agirlik)
        Xe, Xd, ye, yd = (torch.tensor(v, dtype=torch.float32 if v.dtype.kind == "f" else torch.long) for v in (Xe, Xd, ye, yd))
        en_iyi, sabir = float("inf"), 0
        for tur in range(1, MLP_MAX_TUR + 1):
            ag.train()
            opt.zero_grad()
            kayip_fn(ag(Xe), ye).backward()
            opt.step()
            ag.eval()
            with torch.no_grad():
                e, d = kayip_fn(ag(Xe), ye).item(), kayip_fn(ag(Xd), yd).item()
            satirlar.append({"tohum": tohum, "tur": tur, "egitim_kayip": e, "ic_kayip": d})
            if d < en_iyi - 1e-4:
                en_iyi, sabir = d, 0
            else:
                sabir += 1
                if sabir >= MLP_SABIR:
                    break
    tablo = pd.DataFrame(satirlar).round(4)
    tablo.to_csv(TABLO_KOK / "mlp_kayip_egrisi.csv", index=False)
    print(tablo.groupby("tohum").agg(tur=("tur", "max"), en_iyi=("ic_kayip", "min"), egitim_son=("egitim_kayip", "last")))
    return tablo


def egriler() -> None:
    mlp_csv = TABLO_KOK / "mlp_kayip_egrisi.csv"        # bir kez kaydedildi; varsa yeniden eğitilmez
    paneller = [("(a) MLP (iskelet ölçüleri)", pd.read_csv(mlp_csv) if mlp_csv.exists() else mlp_egrisi())]
    cnn_csv = TABLO_KOK / "gorunum_cnn_egri.csv"
    if cnn_csv.exists():
        paneller.append(("(b) CNN (görüntü)", pd.read_csv(cnn_csv)))
    fig, eksenler = plt.subplots(1, len(paneller), figsize=(6.7, 2.7), gridspec_kw={"wspace": 0.25}, squeeze=False)
    for e, (ad, t) in zip(eksenler[0], paneller):
        for tohum, g in t.groupby("tohum"):
            ilk = tohum == t["tohum"].min()
            e.plot(g["tur"], g["egitim_kayip"], color=MAVI, linewidth=1.6, alpha=0.85, label="Eğitim" if ilk else None)
            e.plot(g["tur"], g["ic_kayip"], color=TURUNCU, linewidth=1.6, alpha=0.85, label="İç doğrulama payı" if ilk else None)
            k = g.loc[g["ic_kayip"].idxmin()]
            e.plot(k["tur"], k["ic_kayip"], "o", color=TURUNCU, markeredgecolor="white", markersize=7,
                   label="Seçilen tur" if ilk else None)
        e.axhline(np.log(3), color=GRI, linewidth=1, linestyle=(0, (4, 3)), label="Eşit olasılık (ln 3)")
        e.set_xlabel("Eğitim turu (epoch)")
        e.set_ylabel("Ağırlıklı çapraz entropi")
        e.set_title(ad, loc="left")
        e.yaxis.set_major_formatter(FuncFormatter(lambda v, _: virgul(v, 2)))
        sade(e)
    fig.legend(*eksenler[0][0].get_legend_handles_labels(), frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncols=4)
    kaydet(fig, "egitim_egrileri")


def duyarlilik() -> None:
    t = pd.read_csv(TABLO_KOK / "siniflandirici_sonuclari.csv")
    lr = t[t["model"] == "LR"].assign(C=lambda d: d["ayar"].str[2:].astype(float))
    mlp = t[t["model"] == "MLP"]
    fig, (e1, e3, e2) = plt.subplots(1, 3, figsize=(7.0, 2.7), gridspec_kw={"wspace": 0.12, "width_ratios": (1, 1.05, 1.35)}, sharey=True)
    e1.errorbar(lr["C"], lr["cd_makro_f1"], yerr=lr["cd_std"], color=MAVI, marker="o", markersize=7, linewidth=2, capsize=3)
    for c, v, s in zip(lr["C"], lr["cd_makro_f1"], lr["cd_std"]):
        e1.annotate(virgul(v, 3), (c, v + s), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8)
    e1.set_ylim(0.245, 0.415)
    e1.set_xscale("log")
    e1.set_xticks(lr["C"], [f"{c:g}".replace(".", ",") for c in lr["C"]])
    e1.set_xlim(0.0035, 30)
    e1.set_xlabel("C (düzenlileştirmenin tersi)")
    e1.set_ylabel("ÇD makro F1")
    e1.set_title("(a) Lojistik regresyon", loc="left")
    kisa = mlp["ayar"].str.extract(r"gizli=(\d+) dropout=([\d.]+) L2=([\d.]+)")
    x = np.arange(len(mlp))
    e2.errorbar(x, mlp["cd_makro_f1"], yerr=mlp["cd_std"], color=TURUNCU, marker="o", markersize=7, linestyle="none", capsize=3)
    e2.set_xticks(x, [f"{g}\n{d.replace('.', ',')}\n$10^{{{-4 if float(l) < 1e-3 else -2}}}$" for g, d, l in kisa.to_numpy()], fontsize=7)
    e2.set_xlabel("gizli birim / dropout / L2")
    e2.set_title("(c) MLP", loc="left")
    ro = t[t["model"] == "RO"]
    rk = ro["ayar"].str.extract(r"derinlik=(\w+) yaprak>=(\d+)")
    e3.errorbar(np.arange(len(ro)), ro["cd_makro_f1"], yerr=ro["cd_std"], color="#0f9d76", marker="o", markersize=7, linestyle="none", capsize=3)
    e3.set_xticks(np.arange(len(ro)), [f"{'yok' if d == 'None' else d}\n{y}" for d, y in rk.to_numpy()], fontsize=8)
    e3.set_xlabel("derinlik sınırı / yaprak")
    e3.set_title("(b) Rastgele orman", loc="left")
    e1.axhline(0.312, color=GRI, linewidth=1, linestyle=(0, (4, 3)))      # ozellik_katki.csv: etiketler karıştırılınca LR ortalaması
    e1.text(0.0042, 0.303, "etiketler karıştırılınca: 0,312", fontsize=8, color=GRI)
    e1.set_yticks((0.25, 0.30, 0.35, 0.40))
    for e in (e1, e2, e3):
        e.yaxis.set_major_formatter(FuncFormatter(lambda v, _: virgul(v)))
        sade(e)
    kaydet(fig, "duyarlilik")


def ozellik_katkisi() -> None:
    adlar = {"eksiklik": "Eksiklik bayrakları (5)", "iz_kalitesi": "İz oranı (1)", "temas": "Temas (6)",
             "aci_yukseklik": "Açı ve yükseklik (2)", "dusme": "Gövde eğimi / düşme (2)", "hiz": "Hız (2)"}
    t = pd.read_csv(TABLO_KOK / "ozellik_katki.csv").query("tur == 'cikar'").sort_values("katki")
    fig, e = plt.subplots(figsize=(6.0, 2.4))
    e.barh([adlar[g] for g in t["grup"]], t["katki"], xerr=t["katki_esli_std"], height=0.58, color=MAVI,
           error_kw={"ecolor": GRI, "capsize": 3, "elinewidth": 1})
    for i, (k, s, n) in enumerate(zip(t["katki"], t["katki_esli_std"], t["katki_pozitif_tekrar"])):
        e.text(max(k + s, 0) + 0.001, i, f"{virgul(k, 3)}  ({int(n)}/10)", va="center", fontsize=8.5)
    e.axvline(0, color="#9ca3af", linewidth=1)
    e.set_xlim(-0.017, 0.040)
    e.set_xlabel("Grup çıkarılınca makro F1 düşüşü (eğitimde 10 × 5 katlı ÇD)")
    e.xaxis.set_major_formatter(FuncFormatter(lambda v, _: virgul(v)))
    sade(e, "x")
    kaydet(fig, "ozellik_katkisi")


def _yatay(e, adlar, degerler, renkler, araliklar=None, ondalik=2) -> None:
    """Değeri yanında yazan yatay çubuklar; aralık = (alt, üst) %95 güven aralığı."""
    y = np.arange(len(adlar))[::-1]
    e.barh(y, degerler, height=0.6, color=renkler)
    ust = list(degerler)
    if araliklar is not None:
        for yi, d, (a, u) in zip(y, degerler, araliklar):
            e.plot([a, u], [yi, yi], color=GRI, linewidth=1.2, marker="|", markersize=5)
        ust = [u for _, u in araliklar]
    for yi, d, u in zip(y, degerler, ust):
        e.text(u + 0.02, yi, virgul(d, ondalik), va="center", fontsize=8.5, zorder=5, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
    e.set_yticks(y, adlar)
    e.xaxis.set_major_formatter(FuncFormatter(lambda v, _: virgul(v, 1)))
    sade(e, "x")


def on_isleme_etkisi() -> None:
    t = pd.read_csv(TABLO_KOK / "on_isleme_tespit_etkisi.csv", encoding="utf-8-sig").set_index("on_isleme")
    n = pd.read_csv(TABLO_KOK / "on_isleme_nokta_etkisi.csv", encoding="utf-8-sig").query("yontem == 'yolo_ilk5_tek'").set_index("on_isleme")
    adlar = {"ham": "Ham kare", "gama_0.7": "Gama 0,7", "gama_1.4": "Gama 1,4", "gama_uyarlamali": "Uyarlamalı gama",
             "hist_esitleme": "Histogram eşitleme", "clahe": "CLAHE", "gauss_5": "Gauss 5 × 5", "medyan_5": "Medyan 5 × 5"}
    fig, (e1, e2) = plt.subplots(1, 2, figsize=(6.7, 2.9), gridspec_kw={"wspace": 0.12}, sharey=True)
    renk = [KOYU if a == "ham" else MAVI for a in adlar]
    _yatay(e1, list(adlar.values()), t.loc[list(adlar), "f1"].tolist(), renk, ondalik=3)
    e1.set_xlim(0, 1)
    e1.set_xlabel("F1 (50 kare, 708 kişi)")
    e1.set_title("(a) Otsu ile oyuncu bölgesi bulma", loc="left")
    s = n.loc[list(adlar), "faul_ikisi"]
    _yatay(e2, list(adlar.values()), (s / 46).tolist(), renk)
    for y, v in zip(np.arange(len(s))[::-1], s):
        e2.text(0.02, y, f"{int(v)}/46", va="center", fontsize=8, color="white")
    e2.set_xlim(0, 1)
    e2.set_xlabel("İki faul oyuncusu da bulunan kare oranı")
    e2.set_title("(b) Poz modeliyle nokta bulma", loc="left")
    kaydet(fig, "on_isleme_etkisi")


def oyuncu_bulma() -> None:
    k = pd.read_csv(TABLO_KOK / "yontem_karsilastirma.csv", encoding="utf-8-sig").set_index(["asama", "yontem"])
    bir, uc, dort = "1. Oyuncu bulma", "3. Poz modeli (faul yeri elle verildi)", "4. Faul ikilisini otomatik bulma"
    sol = [("Haar, tüm gövde", "Haar tüm gövde, saha içi"), ("Haar, üst gövde", "Haar üst gövde, saha içi"),
           ("Otsu + morfoloji", "Otsu + morfoloji (2. sürüm)"), ("YOLO, saha içi", "YOLO, saha içi"),
           ("YOLO, maskesiz (ana akış)", "YOLO, tüm kare")]
    sag = [(uc, "MediaPipe, yer elle verildi", "MediaPipe Pose (full)", 46), (uc, "YOLO, yer elle verildi", "YOLO11m-pose", 46),
           (dort, "YOLO, tek bakış", "YOLO 5 ikili + tek kutu", 58), (dort, "YOLO, altı bakış", "YOLO 5 ikili + çoklu bakış", 58)]
    fig, (e1, e2) = plt.subplots(1, 2, figsize=(6.9, 2.15), gridspec_kw={"wspace": 0.95})
    s1 = [k.loc[(bir, y)] for _, y in sol]
    _yatay(e1, [a for a, _ in sol], [s.deger for s in s1], [GRI, GRI, MAVI, MAVI, MAVI], [(s.alt_95, s.ust_95) for s in s1], ondalik=3)
    e1.set_xlim(0, 1.25)
    e1.set_xticks((0, 0.5, 1))
    e1.set_xlabel("F1 (50 kare, 708 kişi)")
    e1.set_title("(a) Oyuncu bulma", loc="left")
    s2 = [k.loc[(a, y)] for a, _, y, _ in sag]
    _yatay(e2, [f"{ad} (n={n})" for _, ad, _, n in sag], [1 / 46, 26 / 46, 31 / 58, 41 / 58], [GRI, MAVI, MAVI, MAVI], [(s.alt_95, s.ust_95) for s in s2])
    e2.axvline(0.70, color=TURUNCU, linewidth=1.2, linestyle=(0, (4, 3)))
    e2.text(0.72, 3.0, "H3 hedefi: 0,70", fontsize=8, color=KOYU, va="center")
    e2.set_xlim(0, 1.15)
    e2.set_xticks((0, 0.5, 1))
    e2.set_xlabel("İki oyuncu da bulunan kare oranı")
    e2.set_title("(b) Vücut noktası bulma", loc="left")
    kaydet(fig, "oyuncu_bulma")


def _ikili_cubuk(e, adlar, dogruluk, f1, dog_ar, f1_ar) -> None:
    y = np.arange(len(adlar))[::-1].astype(float)
    for kay, deger, aralik, renk, ad in ((0.2, dogruluk, dog_ar, "#94a3b8", "Doğruluk"), (-0.2, f1, f1_ar, MAVI, "Makro F1")):
        e.barh(y + kay, deger, height=0.36, color=renk, label=ad)
        for yi, d, ar in zip(y + kay, deger, aralik):
            if ar is not None:
                e.plot(ar, [yi, yi], color=KOYU, linewidth=1.1, marker="|", markersize=4)
            e.text((ar[1] if ar is not None else d) + 0.02, yi, virgul(d, 3), va="center", fontsize=8)
    e.set_yticks(y, adlar)
    e.set_xlim(0, 0.75)
    e.xaxis.set_major_formatter(FuncFormatter(lambda v, _: virgul(v, 1)))
    sade(e, "x")


OLCULER = ("dogruluk", "makro_kesinlik", "makro_duyarlilik", "makro_f1")


def test_olculeri(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """(örneklem, pozisyon) dizilerinden doğruluk, makro kesinlik, makro duyarlılık, makro F1 (tanımsız oran = 0)."""
    m = np.stack([((y == i) & (p == j)).sum(1) for i in range(3) for j in range(3)], axis=1).reshape(-1, 3, 3).astype(float)
    dogru, tahmin, gercek = np.einsum("nii->ni", m), m.sum(1), m.sum(2)
    bol = lambda a, b: np.divide(a, b, out=np.zeros_like(a), where=b > 0)  # noqa: E731
    return np.column_stack([dogru.sum(1) / m.sum((1, 2)), bol(dogru, tahmin).mean(1), bol(dogru, gercek).mean(1), bol(2 * dogru, tahmin + gercek).mean(1)])


def yontem_karsilastirma() -> None:
    """(a) kayıtlı test tahminleri + %95 bootstrap aralığı; (b) kayıtlı doğrulama sonuçları (MLP ve CNN dışında tek değer)."""
    t = pd.read_csv(TABLO_KOK / "test_tahminleri.csv", encoding="utf-8-sig")
    y = t["gercek"].map(SINIFLAR.index).to_numpy()
    sutun = {"Hep kart yok": None, "Uzman kuralları": UZMAN, "Öğrenilen kural": [c for c in t.columns if c.startswith("Uydurulan")][0], "Lojistik regresyon": LR}
    ornekler, d, f, da, fa, satirlar = np.random.default_rng(209).integers(0, len(y), (10000, len(y))), [], [], [], [], []
    for ad, c in sutun.items():
        p = np.zeros_like(y) if c is None else t[c].map(SINIFLAR.index).to_numpy()
        nokta, dagilim = test_olculeri(y[None], p[None])[0], test_olculeri(y[ornekler], p[ornekler])
        alt, ust = np.percentile(dagilim, (2.5, 97.5), axis=0)
        satirlar.append({"yontem": ad, **{f"{o}{ek}": v for o, *uc in zip(OLCULER, nokta, alt, ust) for ek, v in zip(("", "_alt", "_ust"), uc)}})
        d.append(nokta[0])
        f.append(nokta[3])
        da.append((alt[0], ust[0]))
        fa.append((alt[3], ust[3]))
    tablo = pd.DataFrame(satirlar).round(4)
    tablo.to_csv(TABLO_KOK / "rapor_test_olculeri.csv", index=False, encoding="utf-8-sig")
    s = pd.read_csv(TABLO_KOK / "siniflandirici_sonuclari.csv").dropna(subset=["dogrulama_dogruluk"]).set_index("model")
    hog = pd.read_csv(TABLO_KOK / "gorunum_hog_svm.csv").iloc[0]
    cnn = pd.read_csv(TABLO_KOK / "gorunum_cnn.csv")
    b_ad = ["Hep kart yok", "CNN (görüntü)", "MLP (iskelet)", "Rastgele orman (iskelet)", "HOG + SVM (görüntü)", "Lojistik reg. (iskelet)"]
    bd = [0.434, cnn["dogruluk"].mean(), s.loc["MLP", "dogrulama_dogruluk"], s.loc["RO", "dogrulama_dogruluk"], hog["dogruluk"], s.loc["LR", "dogrulama_dogruluk"]]
    bf = [0.202, cnn["makro_f1"].mean(), s.loc["MLP", "dogrulama_makro_f1"], s.loc["RO", "dogrulama_makro_f1"], hog["makro_f1"], s.loc["LR", "dogrulama_makro_f1"]]
    fig, (e1, e2) = plt.subplots(1, 2, figsize=(7.0, 3.1), gridspec_kw={"wspace": 0.72})
    _ikili_cubuk(e1, list(sutun), d, f, da, fa)
    e1.set_title("(a) Test kümesi (n=56)", loc="left")
    e1.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2)
    _ikili_cubuk(e2, b_ad, bd, bf, [None] * 6, [None] * 6)
    e2.set_title("(b) Doğrulama kümesi (n=76)", loc="left")
    kaydet(fig, "yontem_karsilastirma")
    print(tablo.round(3).T.to_string(header=False))


def main() -> None:
    sinif_dagilimi()
    on_isleme_etkisi()
    oyuncu_bulma()
    yontem_karsilastirma()
    karisiklik()
    egriler()
    duyarlilik()
    ozellik_katkisi()


if __name__ == "__main__":
    main()
