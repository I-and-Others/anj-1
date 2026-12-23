# ANJ-1 — Faz 1 Kapanış Raporu ve Risk Analizi

Tarih: 2026-12-23
Durum: Faz 1 tamamlandı. Faz 2 başlamadı.

---

## 1. Risk Analizi

### Repo
- `.gitignore` içindeki `data/` deseni `src/anj/data/` klasörünü de yok sayıyordu; ilk commit'te `etl.py`, `tokenizer.py`, `dataset.py` repo'ya hiç girmemişti. `.gitignore` `/data/`, `/checkpoints/`, `/logs/` olarak daraltıldı; dosyalar `c31261f` commit'i ile eklendi.

### ETL / veri
- Dedup sadece paragraf düzeyinde ve birebir hash; yakın kopyalar ve şablon tekrarları kalıyor.
- Dedup hash seti RAM'e tamamen yükleniyor (~7M hash, yüzlerce MB). 1B token için uygun; daha büyük korpusta sınır olur.
- `--resume`, kaynak ofsetlerini "ilk N dokümanı atla" diye uyguluyor. Doğru çalışıyor ama uzun resume'da yavaş; HF kaynağı yeniden sıralanırsa ofset kayar. Gerçek kesintide değil, sentetik testte doğrulandı.
- Val bölmesi doküman bazlı hash ile yapılıyor. Genel oran tam (%2.01), ama kaynak başına val oranı ayrıca hedeflenmedi.
- Kaynakta benchmark (TR-Eval/HakemBench) sızıntısını engelleyen özel bir filtre yok.
- `finepdfs-edu` içinde parçalı, OCR kokan kısa metinler var (örnek decode'da görüldü).
- Toplam 1.000.000.018 token; hedefin 18 üstünde (doküman sınırı yüzünden).

### Tokenizer
- Tokenizer eski, hatalı ETL zamanında eğitildi. Eğitim örneği büyük olasılıkla sadece FineWeb2-HQ kaynağından geldi. Şu anki korpusun tüm kaynaklarını temsil etmiyor. Değiştirmek tüm shard'ların yeniden üretilmesini gerektirir; şimdilik not edildi.

### Faz 2–4 (ileride)
- 50M ± 2M parametre eşitliği: `complex_phase` ve `tucker_3d` katmanları değişince parametre sayısı kayar; testle kilitlenmeli.
- `block_mdlm` maske uygulaması (bloklar arası nedensel, blok içi çift yönlü) ve kaybın sadece maskeli token'larda hesaplanması hata riski taşır.
- WFC geri izlemede sonsuz döngü riski (maksimum geri izleme sınırı gerekli) ve token yeniden maskelenince KV cache'in geçersizleşmesi.
- 16 GB VRAM'de 200M token PoC süresi ve Colab A100'de 1B koşusu için Drive/shard yönetimi riski.
- Windows: HF akışı kapanırken soket uyarısı veriyor (zararsız); bazı log satırları karışık kodlamalı yazılıyor.

---

## 2. Yapılan Düzeltmeler

- `src/anj/data/etl.py`
  - `SourceMixer`: ağırlıklı kota ve göreli açık seçimi. Hedef oranlar: %60 FineWeb2-HQ, %25 finepdfs-edu, %15 Wikipedia. Kaynak tükenirse kalan kota aktif kaynaklara ağırlıkları oranında dağıtılır; tükenen kaynak başa sarılmaz, tekrar edilmez.
  - `DiskHashSet`: kalıcı paragraf dedup'ı (`data/shards/dedup_hashes.bin`).
  - `etl_state.json`: kaynak bazlı ofset ve token sayacı. `--resume` kaynak ofsetinden devam eder, `val.bin` dosyasına ekler, mevcut shard'ları ezmez.
  - `val.bin` eklemeli yazılır; hedef %2 doğrulama oranı korunur.
- `scripts/run_etl.py`: ağırlıklı `SourceMixer` kullanır; `--resume` durumu `write_shards` üzerinden yönetilir.
- `scripts/verify_shards.py`: tüm shard'lar ve `val.bin` için bütünlük testi + rastgele decode örnekleri.
- `tests/test_etl.py`: 8 testten 9 test. Yeni testler: kaynak tükenince kota dağıtımı, ağırlıklı oran (doküman ve token modu), kalıcı dedup, resume'da tekrar üretmeme ve `val.bin` ekleme.

---

## 3. Temiz Yeniden Üretim (`logs/etl.log`)

- Eski shard'lar, `val.bin`, `stats.json`, `etl_state.json`, `dedup_hashes.bin` silindi; ETL sıfırdan çalıştırıldı.
- Çıkış kodu: `0` (`ETL_EXIT=0`).
- Süre: 3415.02 sn (~292k tok/s).
- Dokümanlar: 1.758.206 işlendi, 1.642.260 tutuldu, 115.946 atıldı.
- Tokenlar: train 979.917.217 + val 20.082.801 = 1.000.000.018.
- Doğrulama oranı: %2.01 (`val_ratio_actual=0.0201`).
- Kaynak dağılımı (üretilen token):
  - `epfml/FineWeb2-HQ` (`tur_Latn`, hedef %60): 599.999.781
  - `HuggingFaceFW/finepdfs-edu` (`tur_Latn`, hedef %25): 250.000.106
  - `wikimedia/wikipedia` (`20231101.tr`, hedef %15): 150.000.131
- Shard'lar: `data/shards/train_0000.bin`–`train_0019.bin` (0–18: 50.000.000 token; 19: 29.917.217 token) + `data/shards/val.bin` (20.082.801 token).
- Kalıcı durum: `data/shards/dedup_hashes.bin`, `data/shards/etl_state.json`, `data/shards/stats.json`.

---

## 4. Bütünlük Testi (`logs/verify_shards.json`)

- Hata listesi boş: dosya eksik/boş değil, hepsi çift byte (uint16), token ID'leri 1–16.383 (< 16.384).
- 20 train shard + `val.bin` yüklendi ve tarandı.
- Toplamlar `stats.json` ile aynı: train 979.917.217, val 20.082.801, toplam 1.000.000.018, val oranı 0.0201.

---

## 5. Türkçe Decode Örnekleri

### Train örneği 1 (`train_0003.bin`, token 1.678.443)
> ya takılmıştı. Trump söz konusu mahkeme kararlarını ‘kötü kararlar’ olarak değerlendirdi, ‘Kararname kötü değil, mahkemeler kötü’ dedi. Kararnamenin ‘kötü insanların’ ABD’ye girişini önlemeye yönelik olduğunu savunan Trump, önümüzdeki hafta yeni bir kararname çıkarılacağını yineledi. GAZETECİLERİN RASTGELE SORU SORMASINA İMKAN VERDİ Amerika'nın Sesi'nin haberine göre Trump'ın düzenlediği basın toplantısı Beyaz Saray'da uzun yıllardır

### Train örneği 2 (`train_0008.bin`, token 16.434.414)
> yerinde, Adnan Bey, iki bacağınız taşır geniş kalçalarınızı, iki bacağınızla çıkarsınız huzuruna Eisenhower'in, ve bütün kaygınız iki bacağınızın arkadan birleştiği yeri halkın tekmesinden korumaktır. Elleriniz itti beni ölüme, vıcık vıcık terli, tombul elleriniz. Gözleriniz şöyle bir baktı arkamdan ve ben al kan içinde ölürken çığlığımı duymamanız için kaçırdı bacaklarınız sizi arabanıza Ama ben peşinizdeyim, Adnan Bey, ölüler otomobilden hızlı

### Val örneği 1 (`val.bin`, token 4.682.115)
> yargılanacaktı. - Osmanlı Devleti Müttefik Devletlere kaldırdığı kapitülasyonları yeniden tanıyacaktı. - Türk Devletinin borçları silinecek fakat maliyesi müttefiklerce denetlenecekti. - Osmanlı Devletinin ticari faaliyetlerinin tümü müttefik devletlerce yönetilecekti. Sevr Antlaşması 10 Ağustos 1920 tarihinde Osmanlı Devleti heyeti ve İtilaf Devletleri arasında imzalanmıştır.\<|eos|\>\<|bos|\>2 RENKİnsan tarafından renklerin algılanması, ışığa, ışığın cisimler tarafından yansıtılışına ve öznenin g

### Val örneği 2 (`val.bin`, token 18.299.464)
> adet döngünüzü etkileyerek adet sürenizde dengesizliğe neden olabilir veya daha uzun, daha acı verici hale getirebilir. Bazen premenstrüel sendrom (PMS) olarak adlandırılan sürenizden önceki hafta, kramp, şişkinlik ve ruh hali değişikliklerini daha da kötüleştirebilir. Anksiyete hamile kalmanızı da zorlaştırabilir. Kaynak: webmd/Physical Symptoms of Anxiety\<|eos|\>\<|bos|\>Ergek — Batı Sayan'daki Ergek sırtının ayrılmaz bir parçası olan bir dağ silsilesidir. Er

---

## 6. Testler ve Uyum

- `.venv/Scripts/python.exe -m pytest -q`: `9 passed`.
- Spec (`anj_1_master_specification.md`): kaynaklar 60/25/15, ağırlıklı karıştırma, kalıcı dedup, resume davranışı, %2 val, `verify_shards.py` adımları güncellendi.
- `configs/data_etl.yaml`: 60/25/15 ağırlıklar, `target_tokens: 1000000000`, `shard_size_tokens: 50000000`, `val_ratio: 0.02`.
- `PROGRESS.md`: Faz 1 metrikleri, doğrulama, decode örnekleri ve commit hash'i güncel.
- Commit'ler: `c31261f` (ETL düzeltmesi), `d0f7d53` (PROGRESS). AI/Claude imzası yok.

## 7. Sonraki Adım

- Faz 2 (kod ve eğitim) kullanıcı talebiyle beklemede. Bilinen açık konu: tokenizer'ın eski korpus örneğiyle eğitilmiş olması.
