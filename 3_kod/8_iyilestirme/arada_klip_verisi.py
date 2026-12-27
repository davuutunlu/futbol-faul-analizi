"""Arada kalan klipler (18 Ara): şiddeti 2 olan (kart yok / sarı arası) eğitim kliplerinin iskelet ölçüleri.

Bu klipler 3 sınıflı görevde hiç kullanılmadı (şiddet 1 = kart yok, 3 = sarı, 4-5 = kırmızı). Ölçüm yumuşak
hedefle yapılır (arada_klip_olcum.py): her klip yalnız eğitim katına, yarı kart yok yarı sarı olarak girer.
Akış ek_egitim_verisi.py ile birebir aynı (Akis sınıfı: 13 kare, JPEG 95 → tum_pozisyonlar → ozellikler).
Yalnız resmî EĞİTİM kümesi ("Offence" + şiddet 2, videosu sağlam). Kaldığı yerden sürer.

Çalıştırma (PowerShell, proje klasöründe; GPU, ~10 sn/pozisyon):
  %USERPROFILE%/futbol_veri/gpu_env/Scripts/python.exe 3_kod/8_iyilestirme/arada_klip_verisi.py
Çıktı (NDA, OneDrive dışı): futbol_veri/arada_klip/ozellikler.jsonl
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import time
from pathlib import Path

KOD_KOK = Path(__file__).resolve().parents[1]
for klasor in ("1_veri_toplama", "4_vucut_noktalari", "8_iyilestirme"):
    sys.path.insert(0, str(KOD_KOK / klasor))
import ek_egitim_verisi as ev  # noqa: E402
import secim_olustur as so  # noqa: E402

CIKTI = ev.fk.VERI_KOK / "arada_klip"
KAYIT = CIKTI / "ozellikler.jsonl"


def liste() -> list[str]:
    kimlikler = []
    for s in sorted(so.etiketleri_oku(), key=lambda s: int(s["action_id"])):
        try:
            siddet = float(s["siddet"])
        except (ValueError, TypeError):
            continue
        if s["kume"] == "train" and s.get("faul_mu") == "Offence" and siddet == 2.0 \
                and so.video_var("train", s["action_id"]):
            kimlikler.append(f"train/action_{s['action_id']}")
    return kimlikler


def kayitlar() -> dict[str, dict]:
    biten = {}
    if KAYIT.exists():
        for satir in KAYIT.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(satir)
            except json.JSONDecodeError:
                continue
            biten[r["aksiyon_id"]] = r
    return biten


def main() -> None:
    isler, biten = liste(), kayitlar()
    kalan = [a for a in isler if a not in biten]
    print(f"{len(isler)} pozisyon, biten {len(isler) - len(kalan)}, kalan {len(kalan)}", flush=True)
    if hasattr(ctypes, "windll"):
        ctypes.windll.kernel32.SetThreadExecutionState(ev.UYANIK_KAL)
    CIKTI.mkdir(parents=True, exist_ok=True)
    akis, bas = ev.Akis(), time.perf_counter()
    with KAYIT.open("a", encoding="utf-8") as f:
        for n, aid in enumerate(kalan, start=1):
            try:
                r = akis.isle(aid, kaydet=False)
            except Exception as e:  # noqa: BLE001 - uzun koşu tek bozuk pozisyonda durmasın; hata kayda geçer
                r = {"durum": f"hata: {type(e).__name__}: {e}"}
            f.write(json.dumps({"aksiyon_id": aid, "kume": "egitim", "kart": "arada_yok_sari", **r}) + "\n")
            f.flush()
            os.fsync(f.fileno())
            if n % 25 == 0 or n == len(kalan):
                gecen = time.perf_counter() - bas
                print(f"  {n}/{len(kalan)}  {gecen / n:.1f} sn/pozisyon, kalan ~{gecen / n * (len(kalan) - n) / 60:.0f} dk",
                      flush=True)
    akis.kapat()


if __name__ == "__main__":
    main()
