"""Final raporunun akış diyagramı (27 Ara): girdiden kart kararına kadar ana akış ve karara girmeyen klasik adımlar.

Çalıştırma (PowerShell, proje klasöründe):  python 3_kod/6_karsilastirma/rapor_akis_diyagrami.py
Çıktı: 5_sonuclar/grafikler/rapor/akis_diyagrami.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

CIKTI = Path(__file__).resolve().parents[2] / "5_sonuclar" / "grafikler" / "rapor" / "akis_diyagrami.png"
plt.rcParams.update({"font.family": "Arial"})
KOYU, GRI, CIZGI = "#1f2937", "#6b7280", "#475569"
W, H, ARA = 24.0, 12.0, 3.4                       # kutu eni, boyu, iki kutu arası (çizim birimi)
SERITLER = [
    ("1. Görüntüden iskelete", "#eef2ff", "#2a78d6", [
        ("Ana kamera klibi", "720p, temas\nçevresinden 13 kare"),
        ("Kişi tespiti", "YOLO11m-pose\n3 × 2 örtüşen parça"),
        ("Faul bölgesi", "en iyi 5 ikili + 1 tek kutu\n= en çok 6 pencere"),
        ("Vücut noktaları", "YOLO11m-pose\n17 nokta, 6 bakış")]),
    ("2. İskeletten ölçüye", "#ecfdf5", "#0f9d76", [
        ("Aday ikililer", "yakınlık + kare merkezi\nilk 3 aday"),
        ("13 karede izleme", "gövde merkezi en yakın\niskeletle eşleştirme"),
        ("Faul ikilisi seçimi", "ikili puanı +\ngövde eğimi (düşme)"),
        ("13 ölçü", "temas, açı, yükseklik,\nhız, eğim, iz oranı")]),
    ("3. Ölçüden karara", "#fff7ed", "#d9730d", [
        ("Veri hazırlama", "ortancayla doldurma,\nölçekleme, 5 bayrak"),
        ("Lojistik regresyon", "18 sütun, C = 10,\ndengeli sınıf ağırlığı"),
        ("Sınıf olasılıkları", "kart yok, sarı ve\nkırmızı için ayrı ayrı"),
        ("Kart önerisi", "olasılığı en yüksek\nolan sınıf")]),
    ("Ölçülüp karşılaştırılan, karara girmeyen klasik adımlar", "#f3f4f6", "#9ca3af", [
        ("Kontrast ve filtre", "gama, hist. eşitleme,\nCLAHE, Gauss, medyan"),
        ("Saha maskesi", "HSV renk uzayı\nve morfoloji"),
        ("Oyuncu bölgesi", "Otsu, morfoloji,\nwatershed; Haar"),
        ("Saha çizgileri", "top-hat, Canny,\nHough dönüşümü")]),
]


def kutu(e, x: float, y: float, baslik: str, metin: str, renk: str, kesik: bool) -> None:
    e.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0,rounding_size=1.2", facecolor="white",
                               edgecolor=renk, linewidth=1.4, linestyle="--" if kesik else "-"))
    e.text(x + W / 2, y + H - 2.0, baslik, ha="center", va="top", fontsize=8.2, fontweight="bold", color=KOYU)
    e.text(x + W / 2, y + H - 5.4, metin, ha="center", va="top", fontsize=7.0, color=KOYU, linespacing=1.25)


def ok(e, noktalar: list[tuple[float, float]]) -> None:
    xs, ys = zip(*noktalar)
    e.plot(xs[:-1], ys[:-1], color=CIZGI, linewidth=1.4, solid_capstyle="projecting", zorder=3)
    e.add_patch(FancyArrowPatch(noktalar[-2], noktalar[-1], arrowstyle="-|>", mutation_scale=9, color=CIZGI,
                                linewidth=1.4, shrinkA=0, shrinkB=0, zorder=3))


def main() -> None:
    fig, e = plt.subplots(figsize=(6.9, 5.3))
    adim, sol = 21.0, 5.6
    en = sol + 4 * W + 3 * ARA + 2.5
    for s, (ad, zemin, renk, kutular) in enumerate(SERITLER):
        y = -s * adim - (1.0 if s == 3 else 0)
        e.add_patch(Rectangle((0, y - 1.6), en, H + 6.0, facecolor=zemin, edgecolor="none", zorder=0))
        e.text(sol, y + H + 3.4, ad, va="top", fontsize=8.4, fontweight="bold", color=renk if s < 3 else GRI)
        for k, (baslik, metin) in enumerate(kutular):
            x = sol + k * (W + ARA)
            kutu(e, x, y, baslik, metin, renk, s == 3)
            if k and s < 3:
                ok(e, [(x - ARA, y + H / 2), (x, y + H / 2)])
        if s < 2:                                   # şerit sonundan sonraki şeridin başına
            x_son, x_sol, y_orta = sol + 3 * (W + ARA) + W / 2, 2.4, y - 3.1
            ok(e, [(x_son, y), (x_son, y_orta), (x_sol, y_orta), (x_sol, y - adim + H / 2), (sol, y - adim + H / 2)])
    e.set_xlim(-0.3, en + 0.3)
    e.set_ylim(-3 * adim - 3.2, H + 5)
    e.axis("off")
    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CIKTI, dpi=300, bbox_inches="tight", pad_inches=0.03)


if __name__ == "__main__":
    main()
