"""MVFoul 720p'den tek bir kümeyi (varsayılan: valid, ~1,85 GB) bilgisayara indirir ve açar.

Videolar OneDrive DIŞINA iner: %USERPROFILE%\\futbol_veri\\mvfoul_720p\\<kume>\\
Neden: 224p'de oyuncular ~20 px, vücut noktaları bulunamadı (bkz. cozunurluk_denemesi.csv).

Önce bir kez giriş:  hf auth login
Çalıştırma:          python mvfoul_720p_indir.py [valid|test|train]
"""
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # xet motoru 24 Kasım'da 0 baytta takıldı

from huggingface_hub import get_token, hf_hub_download  # noqa: E402

REPO = "SoccerNet/SN-MVFouls-2025"
GECERLI_KUMELER = ("train", "valid", "test")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ortak"))
from yollar import VERI_KOK  # noqa: E402  (veri klasörü tek yerde: 3_kod/ortak/yollar.py)
VERI = VERI_KOK / "mvfoul_720p"


def _yeniden_adlandir(kaynak: Path, hedef: Path, deneme: int = 10, bekle_sn: int = 5) -> None:
    """Açma bitince antivirüs/dizinleme klasörü kısa süre tutabilir (WinError 5); birkaç kez dener."""
    for i in range(deneme):
        try:
            kaynak.rename(hedef)
            return
        except PermissionError:
            print(f"  klasör meşgul, {bekle_sn} sn sonra tekrar ({i + 1}/{deneme})", flush=True)
            time.sleep(bekle_sn)
    sys.exit(f"HATA: {kaynak} -> {hedef} yapılamadı. Elle yeniden adlandırabilirsin; zip silinmedi.")


def main() -> None:
    kume = sys.argv[1] if len(sys.argv) > 1 else "valid"
    if kume not in GECERLI_KUMELER:
        sys.exit(f"Küme şunlardan biri olmalı: {GECERLI_KUMELER}")
    hedef = VERI / kume
    if hedef.is_dir() and any(hedef.iterdir()):
        print(f"{kume}_720p: zaten açılmış, atlanıyor")
        return
    token = get_token()
    if token is None:
        sys.exit("HATA: Önce PowerShell'de 'hf auth login' ile giriş yap")

    print(f"{kume}_720p: indiriliyor...", flush=True)
    zip_yolu = hf_hub_download(REPO, f"{kume}_720p.zip", repo_type="dataset",
                               local_dir=VERI, token=token)
    print(f"{kume}_720p: açılıyor...", flush=True)
    # Önce geçici klasöre aç, bitince adını değiştir: yarıda kesilirse
    # bir sonraki çalıştırma "zaten açılmış" sanmaz, baştan açar.
    gecici = VERI / f"{kume}.partial"
    if gecici.exists():
        shutil.rmtree(gecici)
    with zipfile.ZipFile(zip_yolu) as z:
        z.extractall(gecici)
    _yeniden_adlandir(gecici, hedef)
    os.remove(zip_yolu)
    print(f"{kume}_720p: hazır -> {hedef}", flush=True)


if __name__ == "__main__":
    main()
