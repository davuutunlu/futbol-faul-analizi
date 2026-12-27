"""Görüntü ağı denemesi, 1. adım (17 Ara): faul görüntüsünden hazır ağlarla öznitelik çıkarır (yalnız ÖLÇÜM; ana sisteme eklenmedi).

Yalnız resmî EĞİTİM kümesi: eski 492 + ek 927 pozisyon (--kume dogrulama, ancak kural yazıldıktan sonra). Üç bakış:
  ikili  : canlı açı, seçilen faul ikilisinin çevresi (320 px kare)
  genis  : canlı açı, karenin ortası (720 px kare; ikili yanlış seçilse de faul çoğu kez burada)
  tekrar : yakın çekim tekrar klipleri (karenin ortası 720 px; birden çoksa ortalama)
İki donmuş ağ (eğitilmez): MViTv2-S (Kinetics; temas çevresinde 16 kare, 0,08 sn adım) ve DINOv2-small (5 kare ortalaması + en büyüğü).
Tekrarda kare adımı ağır çekim katsayısıyla çarpılır, böylece aynı gerçek süreye bakılır.

Çalıştırma (PowerShell, proje klasöründe; GPU):
  %USERPROFILE%/futbol_veri/gpu_env/Scripts/python.exe 3_kod/8_iyilestirme/goruntu_ozellikleri.py
Çıktı (NDA): futbol_veri/goruntu_oz/<kume>_<id>.npz; yarıda kesilirse kaldığı yerden sürer.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

KOD_KOK = Path(__file__).resolve().parents[1]
for klasor in ("5_karar", "8_iyilestirme", "4_vucut_noktalari"):
    sys.path.insert(0, str(KOD_KOK / klasor))
import ek_egitim_verisi as ev  # noqa: E402
import ozellikler as oz  # noqa: E402
from tum_pozisyonlar import gorunur_govde_merkezi  # noqa: E402
from veri_hazirla import oku  # noqa: E402

VIDEO_KOK = oz.VERI_KOK / "mvfoul_720p"
CIKTI = oz.VERI_KOK / "goruntu_oz"
TEMAS, KARE_SAYISI, GIRDI = 75, 16, 224
IKILI_KENAR = 320
MIN_KLIP_BAYT = 50_000
DINO_SIRA = (3, 5, 6, 7, 9)             # 16 karelik dizide temas çevresi (6 = temas karesi)
DINO_AD = "facebook/dinov2-small"
RESMI = {"egitim": "train", "dogrulama": "valid"}


def liste(kume: str) -> pd.DataFrame:
    eski = oku().query("kume == @kume")[["aksiyon_id", "secilen_aday"]].assign(poz_kok=str(oz.POZ_KOK))
    if kume != "egitim":
        return eski
    ek = pd.DataFrame([r for r in ev.kayitlar().values() if r["durum"] == "tamam"])
    ek = ek[["aksiyon_id", "secilen_aday"]].assign(poz_kok=str(ev.CIKTI / "pozlar"))
    return pd.concat([eski, ek], ignore_index=True)


def ikili_merkezi(s) -> np.ndarray:
    with np.load(Path(s.poz_kok) / f"{s.aksiyon_id}.npz") as d:
        i, j = d["adaylar"][int(s.secilen_aday)]
        m = [gorunur_govde_merkezi(d["pozlar"][k]) for k in (i, j)]
    m = [x for x in m if x is not None]
    return np.mean(m, axis=0) if m else np.array([640.0, 360.0])


def kirp(kare: np.ndarray, cx: float, cy: float, kenar: int) -> np.ndarray:
    h, w = kare.shape[:2]
    kenar = min(kenar, h, w)
    x, y = int(np.clip(cx - kenar / 2, 0, w - kenar)), int(np.clip(cy - kenar / 2, 0, h - kenar))
    k = cv2.resize(kare[y:y + kenar, x:x + kenar], (GIRDI, GIRDI), interpolation=cv2.INTER_AREA if kenar > GIRDI else cv2.INTER_CUBIC)
    return k[:, :, ::-1]


def klip_kareleri(yol: Path, hiz: float) -> list[np.ndarray] | None:
    if not yol.exists() or yol.stat().st_size < MIN_KLIP_BAYT:
        return None
    v = cv2.VideoCapture(str(yol))
    son = max(int(v.get(cv2.CAP_PROP_FRAME_COUNT)) - 1, 0)
    istenen = [int(np.clip(TEMAS + round(2 * hiz * (i - 6)), 0, son)) for i in range(KARE_SAYISI)]
    kareler = {}
    for n in range(max(istenen) + 1):
        if not v.grab():
            break
        if n in istenen:
            ok, k = v.retrieve()
            if ok:
                kareler[n] = k
    v.release()
    if not kareler:
        return None
    return [kareler[min(kareler, key=lambda m: abs(m - n))] for n in istenen]


def oku_pozisyon(s, aksiyonlar: dict) -> tuple[str, list[tuple[str, np.ndarray]]]:
    cx, cy = ikili_merkezi(s)
    klasor, bakislar = VIDEO_KOK / s.aksiyon_id, []
    for i, k in enumerate(aksiyonlar[s.aksiyon_id.split("_")[-1]]["Clips"]):
        hiz = float(k.get("Replay speed") or 1.0)
        kareler = klip_kareleri(klasor / f"clip_{i}.mp4", hiz)
        if kareler is None:
            continue
        h, w = kareler[0].shape[:2]
        if i == 0:
            bakislar.append(("ikili", np.stack([kirp(x, cx, cy, IKILI_KENAR) for x in kareler])))
        bakislar.append(("genis" if i == 0 else "tekrar", np.stack([kirp(x, w / 2, h / 2, 720) for x in kareler])))
    return s.aksiyon_id, bakislar


class Aglar:
    def __init__(self) -> None:
        from torchvision.models.video import MViT_V2_S_Weights, mvit_v2_s
        from transformers import Dinov2Model
        self.mvit = mvit_v2_s(weights=MViT_V2_S_Weights.KINETICS400_V1)
        self.mvit.head = torch.nn.Identity()
        self.dino = Dinov2Model.from_pretrained(DINO_AD)
        self.mvit, self.dino = self.mvit.eval().half().cuda(), self.dino.eval().half().cuda()
        self.ort = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, dizi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = torch.from_numpy(dizi.copy()).permute(0, 3, 1, 2).float() / 255
        video = ((x - 0.45) / 0.225).permute(1, 0, 2, 3)[None].half().cuda()
        m = torch.cat([self.mvit(video), self.mvit(video.flip(-1))]).float().mean(0)      # ayna ortalaması
        d = self.dino(((x[list(DINO_SIRA)] - self.ort) / self.std).half().cuda()).last_hidden_state[:, 0].float()
        return m.cpu().numpy(), torch.cat([d.mean(0), d.max(0).values]).cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kume", choices=tuple(RESMI), default="egitim")
    ap.add_argument("--adet", type=int, default=0)
    args = ap.parse_args()
    CIKTI.mkdir(parents=True, exist_ok=True)
    aksiyonlar = json.loads((VIDEO_KOK / RESMI[args.kume] / "annotations.json").read_text(encoding="utf-8"))["Actions"]
    yol = lambda aid: CIKTI / f"{aid.replace('/', '_')}.npz"  # noqa: E731
    isler = [s for s in liste(args.kume).itertuples() if not yol(s.aksiyon_id).exists()]
    isler = isler[:args.adet] if args.adet else isler
    ag, bas = Aglar(), time.perf_counter()
    print(f"{args.kume}: kalan {len(isler)}", flush=True)
    with ThreadPoolExecutor(4) as havuz:
        for p in range(0, len(isler), 16):
            for aid, bakislar in havuz.map(lambda s: oku_pozisyon(s, aksiyonlar), isler[p:p + 16]):
                sonuc: dict[str, list] = {}
                for ad, dizi in bakislar:
                    m, d = ag(dizi)
                    sonuc.setdefault(f"mvit_{ad}", []).append(m)
                    sonuc.setdefault(f"dino_{ad}", []).append(d)
                np.savez_compressed(yol(aid), **{k: np.stack(v).astype(np.float32) for k, v in sonuc.items()})
            n, gecen = min(p + 16, len(isler)), time.perf_counter() - bas
            if p // 16 % 6 == 0 or n == len(isler):
                print(f"  {n}/{len(isler)}  {gecen / n:.2f} sn/pozisyon, kalan ~{gecen / n * (len(isler) - n) / 60:.0f} dk", flush=True)


if __name__ == "__main__":
    main()
