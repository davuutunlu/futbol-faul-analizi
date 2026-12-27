"""MVFoul 224p train/valid/test'i bilgisayara indirir, açar ve kart sınıflarını sayar.

Videolar OneDrive DIŞINA iner: %USERPROFILE%\\futbol_veri\\mvfoul\\
(NDA: veri paylaşılmaz; OneDrive'a girerse buluta senkronlanır.)

Önce bir kez giriş:  hf auth login   (token Read tipinde)
Çalıştırma:          python mvfoul_indir_ve_say.py
Tekrar çalıştırılırsa açılmış kümeleri yeniden indirmez.
"""
import glob
import json
import os
import sys
import zipfile
from pathlib import Path

import pandas as pd
from huggingface_hub import get_token, hf_hub_download

REPO = "SoccerNet/SN-MVFouls-2025"
KUMELER = ["train", "valid", "test"]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ortak"))
from yollar import VERI_KOK  # noqa: E402  (veri klasörü tek yerde: 3_kod/ortak/yollar.py)
VERI = VERI_KOK / "mvfoul"
PROJE = Path(__file__).resolve().parents[2]
TABLO_KLASORU = PROJE / "5_sonuclar" / "tablolar"

# Severity 1 = kart yok, 3 = sarı, 5 = kırmızı; 2 ve 4 arada kalan kararlar
SIDDET_KART = {"1": "kart_yok", "2": "arada_yok_sari", "3": "sari",
               "4": "arada_sari_kirmizi", "5": "kirmizi"}


def indir_ve_ac(kume: str) -> None:
    hedef = VERI / kume
    if hedef.is_dir() and any(hedef.iterdir()):
        print(f"{kume}: zaten açılmış, atlanıyor")
        return
    print(f"{kume}: indiriliyor...")
    token = get_token()  # 'hf auth login' ile kaydedilen giriş
    if token is None:
        sys.exit("HATA: Önce PowerShell'de 'hf auth login' ile giriş yap")
    zip_yolu = hf_hub_download(REPO, f"{kume}.zip", repo_type="dataset",
                               local_dir=VERI, token=token)
    print(f"{kume}: açılıyor...")
    with zipfile.ZipFile(zip_yolu) as z:
        z.extractall(hedef)
    os.remove(zip_yolu)  # açtıktan sonra zip'i sil, yer kaplamasın
    print(f"{kume}: hazır")


def kart_sinifi(faul: str, siddet: str) -> str:
    if faul.strip().lower() == "no offence":
        return "kart_yok"
    s = siddet.strip()
    s = s[:-2] if s.endswith(".0") else s
    return SIDDET_KART.get(s, "belirsiz")


def etiketleri_topla() -> pd.DataFrame:
    satirlar = []
    for kume in KUMELER:
        dosyalar = glob.glob(str(VERI / kume / "**" / "annotations.json"),
                             recursive=True)
        if not dosyalar:
            sys.exit(f"HATA: {kume} içinde annotations.json bulunamadı")
        for dosya in dosyalar:
            klasor = os.path.dirname(dosya)
            with open(dosya, encoding="utf-8") as f:
                aksiyonlar = json.load(f)["Actions"]
            for aid, a in aksiyonlar.items():
                faul = str(a.get("Offence", ""))
                siddet = str(a.get("Severity", ""))
                satirlar.append({
                    "kume": kume,
                    "action_id": aid,
                    "klasor": os.path.join(klasor, f"action_{aid}"),
                    "faul_mu": faul,
                    "siddet": siddet,
                    "kart": kart_sinifi(faul, siddet),
                    "hareket": a.get("Action class", ""),
                    "temas": a.get("Contact", ""),
                    "vucut_bolgesi": a.get("Bodypart", ""),
                    "kamera_sayisi": len(a.get("Clips", [])),
                })
    return pd.DataFrame(satirlar)


def main() -> None:
    VERI.mkdir(parents=True, exist_ok=True)
    TABLO_KLASORU.mkdir(parents=True, exist_ok=True)
    for kume in KUMELER:
        indir_ve_ac(kume)

    df = etiketleri_topla()
    print(f"\n{len(df)} pozisyon bulundu\n")
    tablo = pd.crosstab(df["kart"], df["kume"], margins=True,
                        margins_name="TOPLAM")
    print(tablo)
    print("\nHam değerler (kontrol için):")
    print(df.groupby(["faul_mu", "siddet"]).size())

    # Etiket listesi videoların yanında (yerel yollar içerir),
    # sadece sayı tablosu proje klasörüne.
    df.to_csv(VERI / "mvfoul_etiketler.csv", index=False, encoding="utf-8-sig")
    tablo.to_csv(TABLO_KLASORU / "mvfoul_sinif_sayilari.csv",
                 encoding="utf-8-sig")
    print(f"\nKaydedildi: {VERI / 'mvfoul_etiketler.csv'}")
    print(f"Kaydedildi: {TABLO_KLASORU / 'mvfoul_sinif_sayilari.csv'}")


if __name__ == "__main__":
    main()
