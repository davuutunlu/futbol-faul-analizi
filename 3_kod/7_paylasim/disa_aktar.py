"""Projenin paylaşılabilir kopyasını (GitHub için) ayrı bir klasöre çıkarır. Proje klasörüne YAZMAZ, yalnız okur.

Neden: MVFoul gizlilik sözleşmesi (NDA) veriyi (video, kare, pozisyon kimliği ve kart etiketi) paylaşmayı yasaklar;
kendi yazdığımız kod ve özet sonuçlar veri değildir. Bu script yalnız İZİN LİSTESİNDEKİ dosyaları kopyalar
(listede olmayan hiçbir şey gitmez), sonra kopyayı tarar; şüpheli bir şey bulursa hata verip durur.

İzin listesi:
  3_kod/**/*.py, 3_kod/README.md, 3_kod/requirements.txt, 3_kod/7_paylasim/* (bu script ve şablonları)
  4_colab/*.ipynb                  (yalnız çıktı hücresi boşsa)
  5_sonuclar/grafikler/*.png       (grafikler maç karesi içermez)
  5_sonuclar/tablolar/*.csv, *.txt (yalnız ÖZET tablolar: pozisyon kimliği / kare yolu sütunu ya da 'action_<no>'
                                    içerenler atlanır)
  Kök: README.md (kok_README.md'den), .gitignore (gitignore.txt'den)
Kopyalanmayanlar (örnek): 1_belgeler (NDA, formlar), 2_planlar, 6_rapor_sunum, 9_arsiv, CLAUDE.md, HARITA.md,
  pozisyon bazındaki tablolar, veri klasöründeki her şey.

Hedef klasör güvenliği: proje klasörünün ya da OneDrive'ın içinde olamaz. Doluysa yalnız bu script'in daha önce
bıraktığı işaret dosyası (.disa_aktarim_hedefi) varsa güncellenir: .git dışındaki her şey silinip yeniden kopyalanır.

Tarama (kopya üzerinde; biri bulunursa çıkış kodu 1): izinli olmayan uzantı, 5 MB'tan büyük dosya; metin
dosyalarında Windows kullanıcı klasörü yolu, bu bilgisayardaki kullanıcı adı, e-posta, telefon, anahtar/token
kalıbı, 'action_<no>' (pozisyon kimliği; kod ve açıklamalar dahil), örnek komutlarda pozisyon numarası.

Çalıştırma (PowerShell, proje klasöründe; saniyeler):
  python 3_kod/7_paylasim/disa_aktar.py                         (hedef: %USERPROFILE%\\dev\\futbol-faul-analizi)
  python 3_kod/7_paylasim/disa_aktar.py --hedef D:\\baska\\klasor
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from pathlib import Path

PROJE_KOK = Path(__file__).resolve().parents[2]
BU_KLASOR = Path(__file__).resolve().parent
VARSAYILAN_HEDEF = Path.home() / "dev" / "futbol-faul-analizi"
ISARET = ".disa_aktarim_hedefi"

IZINLI_UZANTI = {".py", ".md", ".txt", ".csv", ".ipynb", ".png"}
IZINLI_AD = {".gitignore", ISARET}
EN_BUYUK_BAYT = 5 * 1024 * 1024
KIMLIK_SUTUNLARI = re.compile(r"aksiyon_id|action|kare_yolu|klasor|dosya", re.IGNORECASE)
POZISYON_KIMLIGI = re.compile(r"action_\d+")
NUMARALI_KOMUT = re.compile(r"kart_onerisi\.py[^\n]{0,20}\s\d+|canli_gosterim\.py[^\n]{0,30}\s\d+|--(?:kaydet|kontrol)\s+\d+\s+\d+")
HARIC = {"on_isleme_kart_ablasyonu.py"}   # yarım bırakılan deney (27 Ara); sonucu yok, raporda gelecek çalışma
YASAK_METIN = {
    "kullanıcı klasörü yolu": re.compile(r"[A-Za-z]:[\\/]{1,2}Users[\\/]{1,2}(?!<)", re.IGNORECASE),
    "kullanıcı adı": re.compile("|".join(map(re.escape, filter(None, {Path.home().name}))), re.IGNORECASE),
    "e-posta": re.compile(r"[\w.+-]+@[\w-]+\.[a-z]{2,}(?:\.[a-z]{2,})?", re.IGNORECASE),
    "telefon": re.compile(r"\+\d{2,3}[\s-]?\d{2,3}[\s-]?\d{3}[\s-]?\d{2,4}"),
    "anahtar/token": re.compile(r"hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{20,}|sk-[A-Za-z0-9]{20,}"),
}


# --- Ne kopyalanacak ---------------------------------------------------------------------
def ozet_tablo_mu(yol: Path) -> bool:
    """Pozisyon kimliği ya da kare yolu taşımayan tablo."""
    metin = yol.read_text(encoding="utf-8-sig", errors="replace")
    if POZISYON_KIMLIGI.search(metin):
        return False
    if yol.suffix == ".csv":
        baslik = next(csv.reader([metin.splitlines()[0]]), []) if metin.strip() else []
        return not any(KIMLIK_SUTUNLARI.search(s) for s in baslik)
    return True


def defter_cikti_bos_mu(yol: Path) -> bool:
    defter = json.loads(yol.read_text(encoding="utf-8"))
    return all(not h.get("outputs") for h in defter.get("cells", []))


def kopya_listesi() -> tuple[list[tuple[Path, Path]], list[str]]:
    """(kaynak, hedefteki göreli yol) listesi ve atlanan dosyaların notları."""
    liste, atlanan = [], []
    kod = PROJE_KOK / "3_kod"
    for yol in sorted(kod.rglob("*")):
        if not yol.is_file() or "__pycache__" in yol.parts or yol.name in HARIC:
            continue
        goreli = yol.relative_to(PROJE_KOK)
        if yol.suffix == ".py" or goreli.as_posix() in ("3_kod/README.md", "3_kod/requirements.txt") \
                or yol.parent == BU_KLASOR:
            liste.append((yol, goreli))
    for yol in sorted((PROJE_KOK / "4_colab").glob("*.ipynb")):
        if defter_cikti_bos_mu(yol):
            liste.append((yol, yol.relative_to(PROJE_KOK)))
        else:
            atlanan.append(f"{yol.name}: çıktı hücresi var")
    for yol in sorted((PROJE_KOK / "5_sonuclar" / "grafikler").glob("*.png")):
        liste.append((yol, yol.relative_to(PROJE_KOK)))
    for yol in sorted((PROJE_KOK / "5_sonuclar" / "tablolar").iterdir()):
        if yol.suffix not in (".csv", ".txt"):
            continue
        if ozet_tablo_mu(yol):
            liste.append((yol, yol.relative_to(PROJE_KOK)))
        else:
            atlanan.append(f"{yol.name}: pozisyon bazında (NDA)")
    liste.append((BU_KLASOR / "kok_README.md", Path("README.md")))
    liste.append((BU_KLASOR / "gitignore.txt", Path(".gitignore")))
    return liste, atlanan


# --- Hedef klasör ------------------------------------------------------------------------
def hedefi_hazirla(hedef: Path) -> None:
    hedef = hedef.resolve()
    if hedef == PROJE_KOK or PROJE_KOK in hedef.parents or hedef in PROJE_KOK.parents:
        raise SystemExit(f"DURDU: hedef proje klasörüyle iç içe: {hedef}")
    if any(p.lower().startswith("onedrive") for p in hedef.parts):
        raise SystemExit(f"DURDU: hedef OneDrive içinde olamaz: {hedef}")
    if hedef.exists() and any(hedef.iterdir()):
        if not (hedef / ISARET).exists():
            raise SystemExit(f"DURDU: {hedef} dolu ve bu script'in klasörü değil ({ISARET} yok); dokunulmadı")
        for oge in hedef.iterdir():
            if oge.name == ".git":
                continue
            shutil.rmtree(oge) if oge.is_dir() else oge.unlink()
    hedef.mkdir(parents=True, exist_ok=True)
    (hedef / ISARET).write_text("Bu klasör 3_kod/7_paylasim/disa_aktar.py ile üretilir; elle değiştirmeyin.\n",
                                encoding="utf-8")


def kopyala(hedef: Path, liste: list[tuple[Path, Path]]) -> None:
    for kaynak, goreli in liste:
        yer = hedef / goreli
        yer.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(kaynak, yer)


# --- Tarama --------------------------------------------------------------------------------
def tara(hedef: Path) -> list[str]:
    sorunlar = []
    for yol in sorted(hedef.rglob("*")):
        if not yol.is_file() or ".git" in yol.relative_to(hedef).parts[:1]:
            continue
        goreli = yol.relative_to(hedef).as_posix()
        if yol.suffix not in IZINLI_UZANTI and yol.name not in IZINLI_AD:
            sorunlar.append(f"{goreli}: izinli olmayan dosya türü")
        if yol.stat().st_size > EN_BUYUK_BAYT:
            sorunlar.append(f"{goreli}: 5 MB'tan büyük")
        if yol.suffix == ".png":
            continue
        metin = yol.read_text(encoding="utf-8-sig", errors="replace")
        for ad, kalip in YASAK_METIN.items():
            if kalip.pattern and (m := kalip.search(metin)):
                sorunlar.append(f"{goreli}: {ad} bulundu ({m.group(0)!r})")
        for kalip in (POZISYON_KIMLIGI, NUMARALI_KOMUT):
            if m := kalip.search(metin):
                sorunlar.append(f"{goreli}: pozisyon kimliği bulundu ({m.group(0)!r})")
    return sorunlar


def main() -> None:
    ayrac = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ayrac.add_argument("--hedef", type=Path, default=VARSAYILAN_HEDEF, help="paylaşılabilir kopyanın klasörü")
    hedef = ayrac.parse_args().hedef
    liste, atlanan = kopya_listesi()
    hedefi_hazirla(hedef)
    kopyala(hedef, liste)
    sorunlar = tara(hedef)
    print(f"Kopyalanan: {len(liste)} dosya -> {hedef.resolve()}")
    print(f"Atlanan (paylaşılmaz): {len(atlanan)}")
    for a in atlanan:
        print(f"  - {a}")
    if sorunlar:
        print(f"\nTARAMA: {len(sorunlar)} SORUN. Kopya GitHub'a gönderilmemeli:")
        for s in sorunlar:
            print(f"  ! {s}")
        sys.exit(1)
    print("\nTARAMA: sorun yok (kullanıcı yolu, e-posta, telefon, token, pozisyon kimliği, dosya türü, boyut).")


if __name__ == "__main__":
    main()
