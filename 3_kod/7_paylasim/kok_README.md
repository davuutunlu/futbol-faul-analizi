# Futbolda Faul Analizi ve Kart Önerisi

Sayısal Görüntü İşleme dersi için 5 haftalık bireysel proje. Faul pozisyonunun görüntüsünde oyuncuları ve vücut
noktalarını bulur, müdahaleyi ölçer (temas yeri, ayak yüksekliği, diz açısı, yaklaşma hızı, düşme) ve
**kart yok / sarı / kırmızı** önerisini gerekçesiyle verir.

```
faul anı kareleri → oyuncu bulma → vücut noktaları → faul ikilisi + 13 karelik iz → özellikler → kart kararı → gerekçeli öneri
```

## Sonuçlar (özet)

| Aşama | Veri | Seçilen yöntem | Sonuç [%95 aralık] | Karşılaştırma |
|---|---|---|---|---|
| Oyuncu bulma, saha içi | 50 elle işaretli kare | YOLO11m-pose | F1 0,94 [0,91–0,96] | Otsu + morfoloji 0,76; Haar üst gövde 0,35 |
| Oyuncu bulma, maskesiz (ana akış) | aynı 50 kare | YOLO11m-pose | F1 0,82 [0,76–0,87] | – |
| Vücut noktaları (faul yeri verildiğinde) | 46 kare | YOLO11m-pose | %57 [42–70] | MediaPipe Pose %2 |
| Faul ikilisini otomatik bulma | Ayrı 58 kare, ikinci ölçüm | YOLO, 5 aday ikili + çoklu bakış | %71 [58–81] | İlk ölçüm (tek bakış) %53; Otsu kutuları %45 |
| Kart kararı | Test kümesi, 56 pozisyon | Lojistik regresyon | Makro F1 0,41 [0,28–0,53]; doğruluk %42,9 | Uzman kuralları 0,26; rastgele 0,33; hep "kart yok" 0,20 (doğruluğu da %42,9) |

**Dürüst notlar:**
- Hedeflenen %50 doğruluğa ulaşılamadı. Her pozisyona "kart yok" demek de aynı doğruluğu verir; fark makro F1'dedir.
- Kart etiketleri maçın hakeminin kararı değil, veri kümesindeki uzman hakem etiketidir.
- Test kümesi küçük. Lojistik regresyonun aralığı rastgele tahmini (0,33) içeriyor; kart kararı şansa göre
  kesin olarak iyi değil.
- Seçilen ikili, gözle incelemede (tek kişi) 56 test pozisyonunun 30'unda doğruydu; hataların yarısında ikili
  yanlıştı, yarısında ikili doğruyken karar yanlıştı. Elle işaretli 58 karede otomatik ölçülen oran 22/58'dir.
- Yöntemler eğitim ve doğrulama kümelerinde seçildi. Test kümesi iki kez ölçüldü: ana sonuç ve ayarı önceden yazılmış
  tek bir iyileştirme (sonucu artırmadı, alınmadı).
- Ön işlemenin kart kararına etkisi ayrıca ölçülmedi.

## Klasörler

| Klasör | İçerik |
|---|---|
| `3_kod/` | Bütün kod. **Kurulum ve çalıştırma sırası: [`3_kod/README.md`](3_kod/README.md)** |
| `4_colab/` | Veriyi Colab'da indirme defteri |
| `5_sonuclar/tablolar/` | Özet sonuç tabloları (CSV) |
| `5_sonuclar/grafikler/` | Karışıklık matrisleri, özellik katkısı, yöntem karşılaştırması |

## Veri ve gizlilik

Veri: **SoccerNet-MVFoul** (Hugging Face `SoccerNet/SN-MVFouls-2025`), SoccerNet'in gizlilik sözleşmesiyle (NDA)
erişilir. Sözleşme gereği bu depoda **video, kare, iskelet dosyası, pozisyon kimliği ya da kart etiketi yoktur**;
yalnız kendi yazdığımız kod ve özet sonuçlar vardır. Kodu çalıştırmak için veriye SoccerNet'ten ayrıca erişim
alınmalıdır.
