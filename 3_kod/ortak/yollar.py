"""Projenin veri klasörü: tek yer.

Veri klasörü (MVFoul videoları, kareler, iskeletler, model dosyaları; NDA, proje klasörünün dışında):
  FUTBOL_VERI ortam değişkeni verilmişse o klasör, yoksa kullanıcı klasöründeki futbol_veri
  (Windows'ta %USERPROFILE%\\futbol_veri).
Başka bir klasör için (PowerShell):  $env:FUTBOL_VERI = "D:\\baska\\klasor"
"""

import os
from pathlib import Path

VERI_KOK = Path(os.environ["FUTBOL_VERI"]) if os.environ.get("FUTBOL_VERI") else Path.home() / "futbol_veri"
