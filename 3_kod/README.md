# Futbolda Faul Analizi ve Kart Önerisi: Kod

YZM209 Sayısal Görüntü İşleme dersi projesi. Faul pozisyonunun görüntüsünde oyuncuları ve vücut noktalarını bulur,
müdahaleyi ölçer (temas yeri, ayak yüksekliği, diz açısı, yaklaşma hızı, düşme) ve **kart yok / sarı / kırmızı**
önerisini gerekçesiyle verir.

Akış: faul anı kareleri → oyuncu bulma (YOLO11-pose, karşılaştırma: Otsu + morfoloji, Haar Cascade) →
vücut noktaları (YOLO11m-pose, karşılaştırma: MediaPipe Pose) → faul ikilisi ve 13 karelik iz → özellikler →
kart kararı (lojistik regresyon, karşılaştırma: kurallara dayalı karar) → gerekçeli öneri görseli.

## Veri ve gizlilik (NDA)

- Veri: **SoccerNet-MVFoul** (Hugging Face `SoccerNet/SN-MVFouls-2025`). Erişim için SoccerNet'in gizlilik
  sözleşmesi (NDA) gerekir. **Ham video, kareler, iskelet dosyaları ve kare içeren görseller bu klasörde yoktur ve
  paylaşılmaz** (ticari kullanım yok, veri kimseyle paylaşılmaz).
- Paylaşılabilen sonuçlar: **özet tablolar** (`../5_sonuclar/tablolar/` içinde `aksiyon_id` sütunu olmayanlar) ve
  `../5_sonuclar/grafikler/*.png` (grafikler maç karesi içermez).
- **Pozisyon bazındaki tablolar paylaşılmaz:** `aksiyon_id` sütunu olan CSV'ler (12 Ara itibarıyla 95 tablonun 46'sı:
  `*_kare_bazinda*.csv`, `ozellikler*.csv`, `test_tahminleri.csv`, `hata_*.csv`, `tum_pozisyonlar*.csv`, etiket
  dosyaları vb.) MVFoul'un pozisyon kimliklerini ve kart etiketlerini içerir; NDA kapsamında sayılır.
- Veri klasörü tek yerde tanımlıdır: `3_kod/ortak/yollar.py` (`VERI_KOK`). Varsayılan `%USERPROFILE%\futbol_veri`;
  başka bir klasör için PowerShell'de `$env:FUTBOL_VERI = "D:\baska\klasor"`.

Veri klasöründe beklenenler:

| Klasör / dosya | İçerik | Üreten |
|---|---|---|
| `mvfoul\` | MVFoul 224p + `mvfoul_etiketler.csv` | `mvfoul_indir_ve_say.py` |
| `mvfoul_720p\<train,valid,test>\` | MVFoul 720p | `mvfoul_720p_indir.py` |
| `secim.csv` | Kullanılan 630 pozisyon (kart, resmî küme) | `secim_olustur.py` |
| `kareler\<küme>\action_<id>\kare_063..087.jpg` | Faul anı çevresinde 13 kare (075 = faul anı) | `faul_karelerini_cikar.py` |
| `modeller\yolo11m-pose.pt` (+ n, s, l, x) | YOLO11-pose ağırlıkları (Ultralytics) | elle / Ultralytics |
| `modeller\*.task` | MediaPipe Pose modelleri (yalnız karşılaştırma) | elle |
| `pozlar\<küme>\action_<id>.npz` | Aday faul ikililerinin iskeletleri | `tum_pozisyonlar.py` |

## Kurulum

```powershell
python -m pip install -r requirements.txt
```

**GPU (isteğe bağlı):** YOLO adımları CPU'da da çalışır, GPU ile ~11 kat hızlıdır. Bu projede CUDA'lı torch ayrı bir
sanal ortamda kuruldu (`futbol_veri\gpu_env`, `--system-site-packages`; Microsoft Store Python'unun uzun yolunda
CUDA kurulumu Windows'un 260 karakter sınırına takıldığı için). GPU gereken komutlarda `python` yerine
`& "$env:USERPROFILE\futbol_veri\gpu_env\Scripts\python.exe"` yazılır. Sonuçlar CPU ile aynıdır.

## Ana akış: çalıştırma sırası

Bütün komutlar PowerShell'de, **proje klasöründe** (`3_kod`'un bir üstü) çalıştırılır.

| # | Komut | Ne yapar | Süre |
|---|---|---|---|
| 1 | `hf auth login`, sonra `python 3_kod/1_veri_toplama/mvfoul_indir_ve_say.py` | MVFoul 224p'yi indirir, etiket tablosu, sınıf sayıları | indirme |
| 2 | `python 3_kod/1_veri_toplama/mvfoul_720p_indir.py train` (sonra `valid`, `test`) | 720p videolar (~16,6 GB) | indirme |
| 3 | `python 3_kod/1_veri_toplama/secim_olustur.py` | Bozuk videoları eler, sonra dengeli 630 pozisyonu seçer (resmî bölme) | ~1 dk |
| 4 | `python 3_kod/1_veri_toplama/faul_karelerini_cikar.py` | Her pozisyondan 13 faul anı karesi | ~3 dk |
| 5 | `<gpu python> 3_kod/4_vucut_noktalari/tum_pozisyonlar.py` | YOLO11m-pose ile kişiler ve iskeletler, ilk 3 aday faul ikilisi | GPU, süre ölçülmedi |
| 6 | `<gpu python> 3_kod/4_vucut_noktalari/ozellikler.py` | İkiliyi 13 kare izler, düşme ipucuyla seçer, karar özellikleri | GPU, pozisyon başına ~11 sn |
| 7 | `python 3_kod/5_karar/veri_hazirla.py` | Eksik doldurma ve ölçekleme (yalnız eğitimden), taban çizgileri | saniyeler |
| 8 | `python 3_kod/5_karar/kural_karar.py` | Kurallara dayalı karar (uzman kuralı + eşikleri eğitimden öğrenilen kurallar) | ~30 sn |
| 9 | `python 3_kod/5_karar/siniflandirici.py` | Lojistik regresyon, rastgele orman, MLP; seçim eğitimde ÇD ile | birkaç dk |
| 10 | `python 3_kod/5_karar/ozellik_katki.py` | Özellik gruplarının katkısı | ~3 dk |
| 11 | `python 3_kod/5_karar/test_olc.py` | **Test kümesinde planlı ölçüm** (yöntemler önceden sabit) | ~1 dk |
| 12 | `python 3_kod/5_karar/hata_analizi.py` | Test hatalarının analizi, tahminlerin 11. adımla aynı olduğu kontrolü | ~30 sn |
| 13 | `python 3_kod/5_karar/kart_onerisi.py --ornekler` (ya da `... <test no>`) | Gerekçeli kart önerisi görseli | ~10 sn |
| 14 | `python 3_kod/6_karsilastirma/yontem_karsilastirma.py` | Bütün aşamaların yöntem karşılaştırma tablosu ve grafiği | saniyeler |

**Değerlendirme kuralları:** Yöntemler eğitim kümesinde (çapraz doğrulama) ve doğrulama kümesinde seçilir. Test
kümesi (56 pozisyon) **iki kez** ölçüldü: 11. adımdaki planlı ölçüm (5 Aralık, ana sonuç) ve ayarı önceden yazılmış tek
iyileştirme (`8_iyilestirme/test_saha_top.py`, 14 Aralık; sonucu artırmadı, alınmadı). 12–13. adımlar aynı tahminleri
açıklar, yeniden ölçmez. Faul ikilisi başarısı ayrı 58 karelik bir kümede (`--kume ayrik`) iki kez ölçüldü: tek bakışlı ilk
sürüm (30 Kasım) ve altı bakışlı son sürüm (1 Aralık).

**Saha maskesi** ana akışta kullanılmaz; yalnız klasik adımlarda (Otsu, uyarlamalı gama, saha çizgisi) ve oyuncu bulmanın saha
içi ölçümünde kullanılır. YOLO'nun F1 değeri saha içinde 0,940, ana akıştaki gibi maskesiz 0,819'dur.

## Karşılaştırma denemeleri (ana akış için gerekmez)

Ders konularının (ön işleme, saha çizgileri, Otsu/morfoloji, Haar Cascade, MediaPipe) projede denenip ölçüldüğü
script'ler. Ayrıntı ve çalıştırma komutu her script'in başındaki açıklamada.

| Klasör | Script'ler |
|---|---|
| `2_on_isleme/` | `on_isleme.py` (fonksiyonlar), `on_isleme_denemesi.py`, `on_isleme_karsilastirma.py`, `saha_cizgileri.py` (fonksiyonlar), `saha_cizgileri_denemesi.py` |
| `3_oyuncu_tespiti/` | `oyuncu_bolgeleri.py` (fonksiyonlar), `oyuncu_denemesi.py`, `dogruluk_olc.py` (Otsu / Haar / YOLO, GPU) |
| `4_vucut_noktalari/` | `cozunurluk_denemesi.py`, `nokta_denemesi.py` (MediaPipe), `faul_bolgesi_denemesi.py` (faul ikilisi, ayrık küme), `yolo_poz.py` (fonksiyonlar) |
| `6_karsilastirma/` | `gorunum_taban_cizgileri.py` (HOG + SVM ve CNN, yalnız doğrulama kümesi), `rapor_*.py` (rapordaki şekiller, kayıtlı sonuçlardan) |
| `8_iyilestirme/` | Ana sistemden sonra denenen iyileştirmeler; hiçbiri ana sisteme alınmadı |
| `9_canli_gosterim/` | Bir pozisyonu ham görüntüden kart önerisine adım adım gösteren sunum programı |

## Elle girdi araçları (pencere açar)

| Script | Ne için | Çıktı |
|---|---|---|
| `3_oyuncu_tespiti/oyunculari_isaretle.py` | 50 karede kişilerin, ayrık 60 karede faul ikilisinin elle işaretlenmesi (doğruluk ölçümü için) | `oyuncu_etiketleri.csv`, `faul_ikilisi_etiketleri_ayrik.csv` |
| `5_karar/gozle_onay.py` | Test hata görsellerinde seçilen ikilinin kör gözle sınıflanması | `hata_gozle_onay*.csv` |

## Paylaşılabilir kopya

`7_paylasim/disa_aktar.py`: projenin yalnız paylaşılabilir dosyalarını (kod, özet tablolar, grafikler) ayrı bir
klasöre kopyalar ve kopyayı NDA açısından tarar (pozisyon kimliği, kullanıcı yolu, e-posta, token). Proje
klasörüne yazmaz.

## Çıktılar

- `../5_sonuclar/tablolar/`: bütün ölçüm tabloları (CSV).
- `../5_sonuclar/grafikler/`: karışıklık matrisleri, özellik katkısı, yöntem karşılaştırması (PNG).
- Kare içeren görseller (örnekler, hata görselleri, kart önerisi) yalnız veri klasöründe durur (NDA).
