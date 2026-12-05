<div align="center">

<img src="web/assets/logo256.png" width="110" alt="TurkishSign logo">

# TurkishSign

226 işaretlik AUTSL sözlüğü için iskelet tabanlı Türk İşaret Dili tanıma,
üzerinde değerlendirildiği tarayıcı uygulamasıyla birlikte.

[![Makale](https://img.shields.io/badge/Sensors-10.3390%2Fs26248034-b31b1b?style=flat-square)](https://www.mdpi.com/1424-8220/26/24/8034)
[![AUTSL Top-1](https://img.shields.io/badge/AUTSL_Top--1-%2586.50-informational?style=flat-square)](docs/results.md)
[![Saha](https://img.shields.io/badge/saha_do%C4%9Fruluk-%2586.62-informational?style=flat-square)](docs/results.md)
[![Model](https://img.shields.io/badge/model-3.7_MB-informational?style=flat-square)](docs/architecture.md)
[![Lisans](https://img.shields.io/badge/lisans-MIT-lightgrey?style=flat-square)](LICENSE)

[Hızlı başlangıç](#hızlı-başlangıç) ·
[Nasıl çalışır](#nasıl-çalışır) ·
[Sonuçlar](#sonuçlar) ·
[Veri seti](#saha-çalışması-verisi) ·
[Dokümanlar](#dokümantasyon) ·
[English](README.md)

</div>

---

Literatürdeki işaret dili tanıyıcılarının çoğu ya küçük sözlüklerle çalışıyor,
ya eğitimde görülmemiş işaretçilere genellemiyor, ya da laboratuvar dışında hiç
denenmemiş. Bu depoda dağıtılmış bir model var: ağ, servis, arayüz ve
turkishsign.com üzerinde gerçek kullanımdan toplanan 1.233 kullanıcı-doğrulamalı
tahmin. O dağıtım kapatıldı; ürettiği verinin tamamı burada yayımlanıyor.

Nokta çıkarımı tarayıcıda çalışıyor. MediaPipe Holistic her kareyi cihazdan
ayrılmadan önce 75 noktaya indiriyor; sunucuya video değil yaklaşık 500 KB
koordinat gidiyor, sistemin tamamı tek bir CPU konteynerine sığıyor ve kamera
görüntüsü kullanıcının makinesinden çıkmıyor.

## Hızlı başlangıç

```bash
git clone https://github.com/seyfcover/turkishsign.git
cd turkishsign
make up
```

<http://localhost:8080> adresini açın, kamera iznini verin ve işaret yapın.

| | |
|---|---|
| Arayüz | <http://localhost:8080> |
| API dokümanı (Swagger) | <http://localhost:8080/api/docs> |
| İstatistik panosu | <http://localhost:8080/stats> |
| Sağlık kontrolü | <http://localhost:8080/api/health> |
| Veritabanı arayüzü (`make tools`) | <http://localhost:8081> |

`make up` API imajını kurup yanında PostgreSQL başlatır. Dört model
checkpoint'i depoda izlendiği için tahmin hemen çalışır.

Veritabanı boş başlar, yani istatistik sayfasında yayımlanan saha verisi
yüklenene kadar gösterilecek bir şey olmaz:

```bash
make seed
```

Arayüz her işaret için bir örnek video oynatabiliyor; işaret dili bilmeyen bir
kullanıcının ne yapacağını bilmesi için bu gerekli. Videolar depo içeriği değil,
yaklaşık 36 MB'lık bir sürüm eki:

```bash
make samples
```

<details>
<summary>Docker'sız çalıştırma, port değiştirme, testler</summary>

```bash
make venv          # .venv + CPU torch + geliştirme bağımlılıkları
make dev           # Docker'da Postgres, host üzerinde autoreload ile uvicorn
```

Elle:

```bash
docker compose --project-directory deploy -f deploy/docker-compose.yml up -d postgres

cd serve
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
DATABASE_URL=postgresql+asyncpg://autsl_user:autsl_password@localhost:5432/autsl_db \
FORCE_CPU=1 uvicorn app.main:app --reload --port 8080
```

Portlar doluysa:

```bash
cp deploy/.env.example deploy/.env
# API_PORT / POSTGRES_PORT / ADMINER_PORT değerlerini düzenleyin
make up
```

Kontroller:

```bash
make smoke                      # uçtan uca bir sentetik dizi gönderir
make test                       # 51 test, GPU ve veritabanı gerekmez
curl -s localhost:8080/api/health | jq '{status, models_loaded, device}'
```
</details>

## Nasıl çalışır

```mermaid
flowchart LR
    A["Kamera<br/>~2 sn"] --> B["MediaPipe Holistic<br/>tarayıcıda"]
    B --> C["75 nokta x T kare"]
    C -->|"POST /api/predict<br/>~500 KB JSON"| D["Normalize + yeniden örnekle<br/>(50, 300)"]
    D --> E["4 x CNN-FPM-BiLSTM-Att"]
    E --> F["softmax ortalama"]
    F --> G["Top-5, model oyları,<br/>güven"]
    G --> H["kullanıcı geri bildirimi<br/>PostgreSQL"]
```

**Model.** 960.098 parametre, fp32'de 3,7 MB, 50 karelik dizi başına yaklaşık
42 M çarpma-toplama. Bir 1-B CNN, ardından dört paralel genişletilmiş
evrişimden (oran 1, 2, 4, 8) oluşan Öznitelik Piramidi Modülü, ardından BiLSTM,
ardından toplamsal zamansal dikkat, ardından 226 sınıflı sınıflandırıcı. Bu
bileşenlerden kontrollü ablasyonu yalnızca dikkat modülü geçiyor;
[Sonuçlar](#sonuçlar) bölümüne bakın.

**Topluluk.** Dört checkpoint'ten üçü ölçütte yarım puan içinde (%86,05 –
%86,50), dördüncüsü %82,82; ama sahada aralarında yedi puana yakın fark
açılıyor (%76,2 – %83,1). Softmax çıktılarının ortalaması saha verisinde her
üyeyi geçiyor. Dört
modelden kaçının anlaştığı da kullanılabilir bir güven sinyali.

Katman şemaları ve istek akışı: [docs/architecture.md](docs/architecture.md).

## Sonuçlar

### AUTSL işaretçi-bağımsız test kümesi (n = 3.742)

| Model | Top-1 | Top-5 | &lt;%60 sınıf | &lt;%80 sınıf |
|---|---:|---:|---:|---:|
| Run2 | %82,82 | %97,62 | 26 | 84 |
| Optimized | %86,45 | %97,33 | 16 | 58 |
| V2 Augmented | %86,05 | %97,54 | 17 | 54 |
| **V3 Augmented (dağıtılan)** | **%86,50** | **%98,10** | **15** | 56 |
| V4 Sınıf-Uyarlamalı | %85,57 | %97,57 | 20 | 62 |
| Dört modelli topluluk | %89,23 | %98,72 | — | — |

Dağıtılan dört checkpoint'in hepsi CNN-FPM-BiLSTM-Attention mimarisini
paylaşıyor; aralarındaki fark eğitim konfigürasyonunda
([docs/training.md](docs/training.md)). Daha eski bir temel koşu tablodan
çıkarıldı: checkpoint'i kayıtlı olduğu mimariye uymuyor ve eğitim kaydı yok.
İddia doğrulanabilsin diye `ml/checkpoints/autsl_t50_full_run1/` altında
duruyor; V4 de `ml/checkpoints/autsl_v4/` altında. İkisi de dağıtılmıyor, bu
yüzden `serve/models/` içinde değiller.

### Kontrollü ablasyon, konfigürasyon başına altı tohum

Her satır V3 konfigürasyonundan tek bir bileşeni çıkarıyor; veri, artırma,
kayıp, optimizer ve epoch bütçesi aynı tutuluyor. `p`, tam modele karşı Welch
t-testi.

| Konfigürasyon | Parametre | Top-1 | Δ | p |
|---|---:|---:|---:|---:|
| Tam model (V3) | 960.098 | %85,15 ± 1,04 | — | — |
| dikkat yok | 894.050 | %82,37 ± 1,20 | −2,79 | **0,002** |
| FPM → kapasitesi eşit tek ölçek | 960.098 | %84,42 ± 1,17 | −0,73 | 0,28 |
| sınıf-uyarlamalı artırma yok | 960.098 | %85,36 ± 0,62 | +0,21 | 0,68 |
| algılama maskesi yok | 912.098 | %85,45 ± 0,51 | +0,30 | 0,55 |
| ağırlıklı kayıp yok | 960.098 | %86,08 ± 0,59 | +0,92 | 0,10 |
| FPM yok | 696.034 | %86,09 ± 0,60 | +0,94 | 0,09 |

Çıkarılması ölçülebilir zarar veren tek bileşen dikkat. FPM'yi çıkarmak zarar
vermiyor: nokta tahmini yükseliyor ve kapasitesi eşitlenmiş tek ölçekli varyant
daha iyi değil, yani FPM için öne sürülen çok ölçeklilik gerekçesi bu model
boyutunda tutmuyor. FPM dağıtılan konfigürasyonda kalıyor, çünkü yayımlanan
checkpoint'ler onunla eğitildi.

Tek koşuların fazla yorumlanması kolay olduğu için iki not. Dağıtılan V3
checkpoint'i %86,50 alıyor ama tek bir koşu, ve zayıf sınıf listesi test
doğruluğundan türetilmiş, dolayısıyla yukarıdaki ortalamalarla karşılaştırılamaz.
Run2 ile V3 arasındaki 3,7 puanlık fark da bir FPM etkisi değil, eğitim
konfigürasyonu etkisi: ikisinin mimarisi aynı.

Top-5, validation doğruluğu ve %70 validation'a kaçıncı epoch'ta ulaşıldığı
dahil tam tablo: [`ml/results/revision/SUMMARY.md`](ml/results/revision/SUMMARY.md).

### Saha çalışması, 1.233 kullanıcı-doğrulamalı tahmin

| Model | AUTSL Top-1 | Saha | Düşüş |
|---|---:|---:|---:|
| V3 Augmented | %86,50 | %83,13 | −3,37 |
| Optimized | %86,45 | %79,89 | −6,56 |
| V2 Augmented | %86,05 | %77,94 | −8,11 |
| Run2 | %82,82 | %76,16 | −6,66 |
| **Dört modelli topluluk** | %89,23 | **%86,62** | −2,61 |

Topluluk dahil her model laboratuvar dışında doğruluk kaybediyor. Topluluğun
yaptığı şey, saha verisinde en iyi üyesini üç buçuk puan geçmek: %86,62'ye
karşı %83,13.

Topluluk güveni, kullanıcıya gösterilmeye değecek kadar doğrulukla birlikte
gidiyor:

| Topluluk güveni | Tahmin | Doğruluk |
|---|---:|---:|
| 0,8 – 1,0 | 491 | %98,57 |
| 0,6 – 0,8 | 303 | %94,39 |
| 0,4 – 0,6 | 244 | %78,69 |
| 0,2 – 0,4 | 178 | %57,87 |
| 0,0 – 0,2 | 17 | %17,65 |

Dört model arasındaki anlaşma da öyle:

| Anlaşan model | Pay | Doğruluk |
|---|---:|---:|
| 4 / 4 | %58,2 | %97,91 |
| 3 / 4 | %22,6 | %83,51 |
| 2 / 4 | %16,6 | %60,98 |
| 1 / 4 | %2,5 | %22,58 |

Sunucu tarafı çıkarım, bir i5-11400H çekirdeğinde tek model için 4,0 ms,
topluluk için 17,7 ms (95. yüzdelikler 5,1 ve 21,9 ms). Tarayıcı tarafı nokta
çıkarımı kare başına 32,5 ms, yani 25 fps yakalama döngüsünün 40 ms bütçesi
içinde.

Hata analizi, karışan çiftler ve işaret başına doğruluk:
[docs/results.md](docs/results.md).

## Saha çalışması verisi

`data/field-study/` dizini dağıtılan servisin kaydettiklerini düz CSV olarak
tutuyor. Çalışma **17 Mart – 2 Mayıs 2026** arasında dokuz güne yayıldı;
dosyalarda ayrıca, çalışma bittikten sonra yazarların kendi denemelerinden gelen
38 istek var ve bunlar `in_study_window` kolonuyla işaretli.

| Dosya | Satır | Çalışma penceresinde | Nedir |
|---|---:|---:|---|
| `predictions.csv` | 2.017 | 1.979 | Her istek: topluluk top-5, kare sayısı, nokta kayıp oranı |
| `model_predictions.csv` | 8.068 | 7.916 | Her isteğin arkasındaki model başına top-5 |
| `feedback.csv` | 1.235 | 1.233 | Kullanıcı kararı, yanlışsa doğru işaret |
| `model_feedback.csv` | 4.940 | 4.932 | Model başına kararlar |
| `summary_*.csv` | — | — | Altı özet: model doğruluğu, kalibrasyon, uzlaşma, kare kalitesi, işaret başına doğruluk, karışan çiftler |

Özet tablolar işaretlerin Türkçe ve İngilizce adlarını taşıyor, yani birleştirme
yapmadan okunuyor. İstek kaynağı (IP, oturum, user agent) dışa aktarılmıyor;
`client_id` tarayıcı başına takma bir numara.

Çalışan bir örnekten yeniden üretmek için:

```bash
make export-data      # serve/scripts/export_field_study.py
```

Şema ve AUTSL indirmesi: [data/README.md](data/README.md).

## Depo yapısı

```
turkishsign/
├── ml/                  Eğitim: kütüphane, pipeline betikleri, sonuç dosyaları
│   ├── src/tsl/           model, öznitelik, veri kümesi, artırma, ablasyon
│   ├── scripts/           önbellek -> eğitim -> değerlendirme -> canlı demo
│   └── results/           eğriler, karışıklık matrisleri, sınıf başına doğruluk
├── serve/               API
│   ├── app/               api/ ml/ db/ core/
│   ├── models/            dağıtılan dört checkpoint (izleniyor)
│   ├── tests/             51 test
│   └── Dockerfile
├── web/                 Arayüz: tanıyıcı ve istatistik panosu, derleme adımı yok
│   ├── index.html         kayıt ve tanıma
│   ├── stats.html         /api/stats/* üzerinde pano
│   └── js/ css/ assets/   modüller, stiller, logo
├── deploy/              docker compose (geliştirme ve üretim), nginx, Cloudflare Tunnel
├── data/field-study/    Dağıtımdan yayımlanan CSV'ler
└── docs/                Mimari, API, eğitim, dağıtım, sonuçlar, şekiller
```

## Eğitim

AUTSL burada yeniden dağıtılmıyor.
[Resmî sayfasından](https://cvml.ankara.edu.tr/datasets/) edinin, sonra:

```bash
pip install -r ml/requirements.txt

python ml/scripts/build_holistic_cache.py      # bir kez ve yavaş: her video için MediaPipe
python ml/scripts/train_v3_augmented.py        # dağıtılan model
python ml/scripts/evaluate.py                  # Top-1/Top-5, karışıklık matrisi
python ml/scripts/evaluate_ensemble.py         # dört modelli topluluk
```

Bölünme işaretçi-bağımsız: 28.142 eğitim / 4.418 doğrulama / 3.742 test videosu.

Yukarıdaki ablasyon tablosunu yeniden üretmek için:

```bash
python ml/scripts/revision/run_all.py --seeds 1 2 3 4 5 6
```

Eğitilmiş bir modeli sunucu olmadan kendi web kameranızda denemek için:

```bash
python ml/scripts/realtime_demo.py --ckpt serve/models/autsl_v3_augmented/best_model_v3.pt
```

Pipeline ve hiperparametreler: [docs/training.md](docs/training.md).

## Dağıtım

Üretim bir Cloudflare Tunnel arkasında çalışıyor; sunucu hiçbir port
yayımlamıyor, gelen trafiğe güvenlik duvarı kuralı gerekmiyor ve sertifika
tutmuyor, TLS Cloudflare kenarında sonlanıyor.

```mermaid
flowchart LR
    U["kullanıcı"] -->|HTTPS| CF["Cloudflare kenarı<br/>TLS, WAF, önbellek"]
    CF -.->|"giden tünel<br/>açık port yok"| CD["cloudflared"]
    CD --> N["nginx<br/>statik + /api proxy"]
    N --> A["FastAPI :8080"]
    A --> P[("PostgreSQL")]
```

```bash
cp deploy/.env.example deploy/.env    # POSTGRES_PASSWORD ve TUNNEL_TOKEN ayarlayın
make image
make prod-up
```

Tünel kurulumu, yedekleme ve yükseltme: [docs/deployment.md](docs/deployment.md).

## Dokümantasyon

| Doküman | İçerik |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Sistem ve model şemaları, istek akışı, yeni model ekleme |
| [docs/api.md](docs/api.md) | Tüm uç noktalar, gövdeler, hata kodları |
| [docs/training.md](docs/training.md) | Veri pipeline'ı, eğitim koşuları, hiperparametreler |
| [docs/deployment.md](docs/deployment.md) | Localhost, Cloudflare Tunnel, operasyon |
| [docs/results.md](docs/results.md) | Ölçüt ve saha sonuçları, hata analizi |
| [docs/realtime-demo.md](docs/realtime-demo.md) | Docker'sız web kamerası betikleri |
| [data/README.md](data/README.md) | Veri seti şeması ve kaynağı |

## Sınırlılıklar

- **Yalnızca izole işaretler.** Kayıt başına bir işaret. İşaretlerin birbirine
  karıştığı sürekli işaretleme daha zor bir problem ve burada ele alınmıyor.
- **226 işaret.** Bir gösterim için yeterli, dilin tamamından uzak.
- **Saha çalışmasında Sağır işaretçi yok.** Dokuz katılımcının işaret dili
  eğitimi yoktu; dolayısıyla saha sayıları pipeline'ın dayanıklılık ve
  kullanılabilirlik testi, hedef kitle için bir doğruluk tahmini değil.
- **Dilbilgisi kapsam dışı.** Yüz ifadesi ve beden dilbilgisi Türk İşaret
  Dili'nde gerçek anlam taşıyor; bu model elleri ve üst bedeni görüyor.
- **Ölçüt modelleri kayırıyor.** Sahada AUTSL test kümesine göre 3 ile 8 puan
  arası düşük bekleyin.
- **Geri bildirim isteğe bağlıydı.** İsteklerin %62,3'ü değerlendirildi ve
  değerlendirilenlerin ortalama güveni atlananlardan yüksekti (0,68'e karşı
  0,41), dolayısıyla yukarıdaki saha doğruluğu büyük olasılıkla iyimser.

## Lisans ve teşekkür

Bu depo şu makalenin dayandığı çalışmadır:

> Harman, G.; Taş, S. A Lightweight Skeleton-Based Recognizer for Turkish Sign
> Language and Its In-the-Wild Web Deployment for Accessibility. *Sensors*
> **2026**, *26*(24), 8034.
> [doi:10.3390/s26248034](https://www.mdpi.com/1424-8220/26/24/8034)

Lütfen depoya değil makaleye atıf verin; [CITATION.cff](CITATION.cff) zaten
makaleye yönlendirir. Kod [MIT Lisansı](LICENSE) altında. Veri seti ve onunla
eğitilmiş ağırlıklar değil: [NOTICE](NOTICE) dosyasına bakın.

- **AUTSL veri seti** — Sincan & Keles, *IEEE Access*, 2020. Kendi lisansı
  geçerli; yazarlarından indirin, buradan değil.
- **MediaPipe** — Google, Apache-2.0.
- **PyTorch**, **FastAPI**, **SQLAlchemy** — kendi lisansları.

Çalışma Yalova Üniversitesi Bilgisayar Mühendisliği Bölümü'nde yürütüldü.

İşaret adları, örnek videolar ve saha verisi Türk İşaret Dili'ni topluluğunun
kullandığı biçimde anlatıyor. Bu sistemi yardımcı bir gösterim olarak görün,
nitelikli bir insan çevirmenin yerine koymayın.
