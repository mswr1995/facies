# Karbonat petrografisinde görüntü analizi

İlk on kayıt, UBMK bildirisinde veya IEEE Access makalesinin gözden geçirilmiş sürümünde atıf yapılan çalışmaları kapsar. 11–15. kayıtlar, tane sınırları, görüntünün kırpılması ve ölçek üzerine yapılan taramada seçildi. 16–23. kayıtlar hiyerarşik sınıflandırma ve hata yayılımı, 24–37. kayıtlar sınıf dengesizliği ve seyrek sınıfların tanınması, 38–45. kayıtlar ise değerlendirme yöntemleri, veri sızıntısı ve genelleme üzerine. Amaç, 3. bölümde hangi bulgunun hangi soruya yanıt verebileceğini belirlemektir. Başlığın altında atıf anahtarı verilen çalışmalar [tez kaynakçasında](kaynaklar.bib) yer alıyor. Diğerleri kaynak önerisidir. Bölüm numaraları öneridir.

## Hangi çalışmalar birlikte okunmalı?

| Tezde ele alınacak soru | Öncelikli kaynaklar | Karşılaştırma yapılırken |
|---|---|---|
| 3.1 · Görüntüde hangi birime etiket veriliyor? | Koeshidayatullah, Liu ve Song, Wang, Dong | Kesitteki bir nesnenin yerini bulmakla, sınırları bilinen bir tanenin türünü belirlemek ayrı görevlerdir. |
| 3.1 ve 3.2 · Görüntünün ne kadarı karara katılıyor? | Liu ve Song, Huang, Carlsson, Marchant | Tek bir taneyi içeren görüntü, mikrograftan alınan bir bölge ve kesitin bütünü farklı bilgiler taşır. |
| 3.3 · Kararlar arasında nasıl bir ilişki kuruluyor? | Silla ve Freitas, Ho, Xin Liu, Stock, Wan | Birden çok düzeyde etiket üretmek, her aşamada bir dal seçmek ve tüm yolların olasılıklarını karşılaştırmak farklı işlemlerdir. |
| 3.3 · İlk kararın yanlış olması sonucu nasıl etkiliyor? | Şen ve Keleş, Yan, Wan | Hatanın hangi aşamada ortaya çıktığı ile o aşama kusursuz çalışsaydı kaç hatanın önleneceği ayrı sorulardır. |
| 3.4 · Seyrek sınıfları tanımak neden güç? | Hsiang, Thiam, Xiaokang Liu (2023) | Bir sınıfın veri kümesindeki payı, farklı örnek sayısı ve biçim çeşitliliği ayrı ayrı değerlendirilmeli. |
| 3.4 · Sınıf ağırlıkları ile yeniden örnekleme neyi değiştiriyor? | Koeshidayatullah, Buda, Kim, Panaïotis | Hangi örneklerin daha sık gösterildiğine, eğitim adımı sayısına ve seyrek sınıflardaki yanlış pozitiflere bakılmalı. |
| 3.5 · Eğitim ve test kümeleri hangi düzeyde ayrılıyor? | Chacón, Scharf, Roberts | Sınıflandırılan birim tane olsa da aynı kesitten gelen taneler bir arada tutulabilir. |
| 3.5 · Model seçimi ve başarım tahmini nasıl ayrılıyor? | Cawley ve Talbot, Nadeau ve Bengio | Yeni veri ayrımları oluşturmakla yeni kayaç örnekleri toplamak farklı belirsizlikleri ele alır. |
| 3.5 · Başarım hangi koşullarda korunuyor? | Basso, Faria, Pires de Lima | Görüntüleri rastgele ayırmakla bir kuyunun bütün örneklerini değerlendirme için ayırmak farklı soruları yanıtlar. |

**Okuma anahtarı.** Tam metin, ilgili yöntem ve sonuçların makale içinden denetlendiğini gösterir. Yazar sürümlerinde sayfa ve tablo numaraları bağlantıdaki dosyaya aittir. Kısmi erişimde yalnızca görülebilen bölümler kullanıldı. “Doğrulanamadı” ifadesi, bilginin makalede bulunmadığı anlamına gelmez. Her kaydın son paragrafı tez açısından değerlendirmedir.

Kaynakları izlemek için [UBMK metni](../ubmk-paper/ubmk.tex) ile [IEEE Access sürümü](../MusawerIeeeAccess_R1/RevisedSubmission.pdf) kullanıldı. İlk on kayıtta köşeli ayraçlar IEEE sürümündeki kaynak numaralarını gösterir.

## Tane ve bileşenlerin tanınması

### 1. Koeshidayatullah ve ark. (2020) · İki ayrı görev

[**Fully automated carbonate petrography using deep convolutional neural networks**](https://doi.org/10.1016/j.marpetgeo.2020.104687) · Marine and Petroleum Geology 122, 104687 · `koeshidayatullah2020` · UBMK ve IEEE [3]

**Tam metin, yazar sürümü.** [Ferrara Üniversitesi, §2, §3.2, §4.1–4.2 ve Tablo 3–4](https://sfera.unife.it/bitstream/11392/2426540/5/carbonate-machine-learning_mpg_PREPRINT.pdf) ve [yayımlanan çalışmanın özeti](https://digitalcommons.trinity.edu/geo_faculty/54/).

Yaklaşık 4.000 petrografi görüntüsünden iki farklı veri kümesi hazırlanmış. Sınıflandırmada görüntü parçaları altı bileşen grubuna ayrılmış. Bu grupların payı %7 ile %29 arasında değişiyor. Nesne tespitinde ise dokuz sınıftan 13.000'i aşkın nesne kutularla işaretlenmiş. Ooidler ve peloidler tespit verisinin sırasıyla %37 ve %9'unu oluşturuyor. Yazarlar beş farklı veri ayrımında görüntülerin %85'ini eğitim, %15'ini test için kullanmış. Sınıf ağırlıkları, yeniden örnekleme ve veri artırma üzerinde durmuşlar.

Inception-ResNet v2 ile altı sınıfın ortalama F1 değeri 0,92. Faster R-CNN ile dokuz sınıfta mAP 0,84, yalnızca ooidler için AP 0,95. Tespitte örtüşme eşiği (IoU) 0,50. Yazarlar en yüksek mAP değerine ulaşan modelin aynı zamanda en yavaş model olduğunu belirtiyor.

**Sınıf dengesizliği.** [§3.2, §4.1 ve §5.3, Şekil 6A ve 6C](https://sfera.unife.it/bitstream/11392/2426540/5/carbonate-machine-learning_mpg_PREPRINT.pdf#page=25). Yazarlar altı sınıflı görüntü sınıflandırmasında sınıf ağırlıklarıyla, sentetik örnek üretimini komşuluk bilgisine göre örnek eleme işlemiyle birleştiren SMOTEENN'i karşılaştırmış. Kendi deneylerinde sınıf ağırlıklarıyla daha iyi sonuç aldıklarını bildiriyorlar. Inception-ResNet v2 için ağırlıklandırmayla doğrulama kaybı 0,41'den 0,19'a düşmüş. Bunlar doğrulama kaybı değerleri. Tezdeki oversampling mevcut tanelerin örneklenme sıklığını değiştiriyor. Ayrı bir deneyde uygulanan SMOTE ise öznitelik vektörleri üzerinde çalışıyor. Bu nedenle bulguyu tezin iki yönteminden birinin doğrudan tekrarı sayamayız.

**Tezde kullanımı.** 3.1.3 ve 3.4 için başlangıç kaynağı. 13.000 sayısı etiketli nesneleri, 0,92 ise başka bir deneyde sınıflandırılan görüntü parçalarının başarımını gösteriyor. Bu F1 değerinden peloidlerin ne ölçüde tanındığı çıkarılamaz. 2. ve 5. bölümlerdeki görev ayrımı kaynakla uyumlu.

### 2. Xiaokang Liu ve Song (2020) · Tek tek ayrılan fosil ve taneler

[**Automatic identification of fossils and abiotic grains during carbonate microfacies analysis using deep convolutional neural networks**](https://doi.org/10.1016/j.sedgeo.2020.105790) · Sedimentary Geology 410, 105790 · `liu2020` · UBMK ve IEEE [5]

**Tam metin, yazar sürümü.** [arXiv, §2, §4.4, §5, Tablo 1–2 ve Şekil 8](https://arxiv.org/pdf/2009.11429).

Yazarlar 1.133 yayından 21.839 görüntü derlemiş, Güney Çin'deki örneklerinden 8.976 görüntü eklemiş. Yayınlardaki fosil ve taneleri ayrı ayrı kırpmışlar. Toplam 30.815 görüntü 22 sınıfa dağılmış. Sınıf başına 1.227–1.646 görüntü var. Ooid sınıfındaki 1.460 görüntünün 73'ü testte. Rastgele ayrılan eğitim, doğrulama ve test kümelerinde sırasıyla 24.661, 4.624 ve 1.530 görüntü bulunuyor.

Inception-ResNet v2 testte ilk tahminde %95, ilk üç tahminde %99 doğruluğa ulaşmış. §4.4'te doğrulama ve test sonuçları anlatılırken en düşük precision değeri ostrakodlar için 0,88 olarak veriliyor. Yazarlar benzer biçimlerin karıştırıldığını ve kırpma sırasında ayırt edici yapıların kaybolabileceğini tartışıyor.

**Kırpma deneyi.** Yazarlar tek tek ayırdıkları tanelerin görüntülerini eğitim sırasında ayrıca rastgele kırpmış. [§3.3, Tablo 2 açıklaması ve 21–22. satırlar](https://arxiv.org/pdf/2009.11429#page=52) birlikte okunduğunda Inception-ResNet v2 için diğer kayıtlı ayarların aynı olduğu görülüyor. Tablodaki veri artırma işlemi sayısı dört olduğunda rastgele kırpma yok, beş olduğunda var. İlk tahminin en yüksek test doğruluğu sırasıyla %94 ve %93. İlk üç tahminde her iki değer de %99.

Bu karşılaştırmada esas alınacak fark 1 yüzde puan. %95'e ulaşılan 19. deneyde batch boyutu ve eğitilen katmanlar da değişiyor. Sonuçlar tekrarların ortalaması olarak verilmemiş. Rastgele kırpmanın hangi örneklerde tane sınırını kestiği bilinmiyor.

**Tezde kullanımı.** 3.1.3, 3.2 ve 3.5.3 için en yakın örneklerden biri. Ooidler tek sınıfta toplanmış. Görüntüleri kaynağa göre ayırdıkları doğrulanamadı. 0,88 belirli bir sınıfa ait. Benzer sınıf çiftlerinin ortak precision değeri ya da daha çok veriyle aşılamayacak bir sınır olarak yorumlanamaz.

### 3. Wang ve ark. (2023) · Aynı görüntüde birden çok ooidin tespiti

[**Multitarget intelligent recognition of petrographic thin section images based on Faster RCNN**](https://doi.org/10.3390/min13070872) · Minerals 13(7), 872 · `wang2023fasterrcnn` · UBMK ve IEEE [6]

**Tam metin.** [Yayınevi, §2.2, §3 ve Şekil 6–14](https://www.mdpi.com/2075-163x/13/7/872).

103 görüntü içinden tek nikolde çekilen 56 mikrograf seçilmiş. Ooidler kutularla işaretlenmiş. Görüntüler rastgele %81 eğitim, %9 doğrulama ve %10 test için ayrılmış. Eğitimde veri artırmayla 315 görüntüye ulaşılmış. Aynı görüntüde birden çok ooid bulunabildiğinden hedef sayısı ile sınıf sayısı farklı.

IoU eşiği 0,50 iken Faster R-CNN'in test AP değeri VGG16 ile %87,83, ResNet50 ile %92,25. Yazarlar özellikle ooidlerin çevresinden güçlükle ayırt edildiği görüntülerdeki hataları örnekliyor.

**Tezde kullanımı.** 3.1.3 ve 3.2.1. Çevrenin tane sınırını seçmedeki rolünü tartışmaya yardımcı olur. Çalışmadan, maskenin sınıflandırmaya ne kadar katkı sağlayacağı ya da kırık ooidlerin hangi oranda tanınacağı çıkarılamaz.

### 4. Y. Dong ve ark. (2025) · Farklı boyutlardaki bileşenlerin tespiti

[**Intelligent identification of carbonate components based on deep learning**](https://doi.org/10.1007/s10347-024-00694-x) · Facies 71, 6 · `dong2025carbonate` · IEEE [16]

**Yayınevi özeti.** [Springer, Abstract](https://link.springer.com/article/10.1007/s10347-024-00694-x).

1.000 karbonat görüntüsünde dokuz sınıfa ait 6.800'den fazla nesne etiketlenmiş. Farklı ölçeklerdeki öznitelikleri birleştiren YOLOv5 modeli için precision %99,0, recall %98,4 ve mAP %91,6 olarak verilmiş. Veri ayrımı, sınıf sıklıkları, küçük nesnelere özgü sonuçlar ve mAP hesabındaki IoU eşikleri doğrulanamadı.

**Tezde kullanımı.** 3.1.3'te Wang ile birlikte kısa bir örnek yeterli. Ölçek konusu 3.2.2'de ele alınabilir. mAP değeriyle Wang'ın tek sınıf için verdiği AP üzerinden yöntem sıralaması yapılamaz. Kaynakçada benzer anahtarlı `dong2025` ile karıştırılmamalı.

## Hiyerarşik kararlar ve sınıfa özgü modeller

### 5. Ho ve ark. (2023) · Aynı tanenin farklı taksonomik düzeylerde tanınması

[**Hierarchical multi-label taxonomic classification of carbonate skeletal grains with deep learning**](https://doi.org/10.1016/j.sedgeo.2022.106298) · Sedimentary Geology 443, 106298 · `ho2023` · IEEE [20]

**Kısmi metin.** [Yayınevi, özet ve veri kümesinin tanıtıldığı bölüm](https://www.sciencedirect.com/science/article/abs/pii/S0037073822002196).

Araştırmacılar kendi örneklerinden, kitaplardan ve CarbonateWorld'den derledikleri 1.000 etiketli görüntüyü 224 × 224 piksele getirmiş. TaxonNet, bir iskelet tanesi için birden çok taksonomik düzeyde tahminde bulunuyor. Çalışmada genelden özele, özelden genele, paralel ve karma olmak üzere dört karar düzeni karşılaştırılmış.

Özete göre ilk iki düzen en başarılı sonuçları vermiş. Algler, yumuşakçalar ve mercanları içeren uygulamada iki taksonomik düzey için yaklaşık %95 doğruluk bildiriliyor. Yazarlar az ve dengesiz veriye dikkat çekiyor. Her düzeydeki sınıf sayıları, ayrı başarı değerleri, örnekleme ve test ayrıntıları doğrulanamadı.

**Tezde kullanımı.** 3.3.2'nin ana kaynağı. TaxonNet'te aynı örneğe birden çok geçerli taksonomik etiket verilebilir. Tezde önceki karar, sonraki aşamada hangi ayrımın yapılacağını belirliyor ve her taneye tek etiket veriliyor. Yaklaşık %95'i üç sınıflı tek bir deneyin doğruluğu olarak aktarmak bu farkı örter. Erişilebilen bölümlerden, ilk düzeydeki hataların kaçının son karara yansıdığı belirlenemiyor. Hata yayılımının deneysel karşılığı için 19. kayda bakılmalı.

### 6. Xin Liu ve ark. (2023) · Doku ve çökelme fasiyesi

[**Using deep-learning to predict Dunham textures and depositional facies of carbonate rocks from thin sections**](https://doi.org/10.1016/j.geoen.2023.211906) · Geoenergy Science and Engineering 227, 211906 · `liudunham2023` · IEEE [25]

**Kısmi metin.** [Yayınevi, özet, giriş ve iki sınıflandırma şemasının tanımları](https://www.sciencedirect.com/science/article/pii/S2949891023004931).

Üst Jura yaşlı Hanifa Formasyonu'ndan 1.038 ince kesit üzerinde iki ayrı problem incelenmiş. Her ikisinde de beş sınıf var. Eğitim ve test ayrımı, sınıf dağılımı ve her deneyde kullanılan kesin görüntü sayısı doğrulanamadı.

| Hedef | Yöntem | Doğruluk | Yazarların öne çıkardığı hata |
|---|---|---|---|
| Dunham dokusu | DenseNet121, dört temel dokuya ek olarak stromatoporoidli grup | %89 | Özellikle çamur destekli packstone örneklerinin wackestone olarak tanınması |
| Çökelme fasiyesi | İlk ayrımda VGG, tane ağırlıklı grupta onkoidleri belirlemek için U-Net, kalan örneklerde peloid bakımından zengin fasiyesi ayırmak için ikinci VGG | %86 | Onkoidlerin belirlenmesindeki hatalar |

**Tezde kullanımı.** 3.1.2'de doku sınıflandırması, 3.3.2'de aşamalı fasiyes kararı ele alınabilir. İkinci görev, önceki kararın sonraki ayrımı belirlemesi bakımından teze yakın. Peloid bakımından zengin bir fasiyesin tanınması, tek tek peloidlerin sınıflandırılmasından farklıdır. Aşamalı yöntemin %86 doğruluğu ile doku sınıflandırmasının %89 doğruluğu arasındaki farktan hata yayılımının boyutu hesaplanamaz.

### 7. Faria ve ark. (2025) · Her litoloji için ayrı model

[**Automatic classification of Carbonatic thin sections by computer vision techniques and one-vs-all models**](https://doi.org/10.1016/j.aiig.2025.100117) · Artificial Intelligence in Geosciences 6, 100117 · `faria2025carbonatic` · UBMK ve IEEE [7]

**Yayınevi özeti.** [ScienceDirect, Abstract](https://www.sciencedirect.com/science/article/pii/S2666544125000139).

Brezilya'nın tuz altı rezervuarlarına ait ince kesit görüntülerinde dört litoloji incelenmiş. Her sınıfı diğerlerinden ayıran modellerin hiperparametreleri AutoKeras ile seçilmiş. Yazarlar, model geliştirilirken kullanılmayan kuyulardan gelen görüntülerde doğruluğun %70'i aştığını ve sınıfa özgü modellerin çok sınıflı modellerden daha başarılı olduğunu bildiriyor. Görüntü ve kuyu sayıları, sınıf dağılımı, kırpma biçimi, çıktıların nasıl birleştirildiği ve başarım farkının büyüklüğü doğrulanamadı.

**Tezde kullanımı.** 3.5.2'de kuyu düzeyinde değerlendirmeye ikinci örnek. 3.3'te gerekirse tek cümleyle değinilebilir. Sınıf başına bir model eğitmek tek başına kararların hiyerarşik biçimde verildiğini göstermez.

## Veri kaynağı, sınıf dağılımı ve genelleme

### 8. Pires de Lima ve ark. (2020) · Farklı kaynaklardan gelen kesitler

[**Petrographic microfacies classification with deep convolutional neural networks**](https://doi.org/10.1016/j.cageo.2020.104481) · Computers & Geosciences 142, 104481 · `pireslima2020` · UBMK ve IEEE [4]

**Kısmi metin ve ayrı bir birincil kaynak.** [Makalenin özeti ve veri açıklaması](https://www.sciencedirect.com/science/article/pii/S0098300419307629), [sonuç bölümü](https://www.sciencedirect.com/science/article/abs/pii/S0098300419307629) ve [ilk yazarın 2019 tarihli doktora tezi, PDF s. 35–45, Tablo 2–5 ve Şekil 9](https://mcee.ou.edu/aaspi/AASPI_Theses/2019_AASPI_Theses/Rafael_PiresDeLima_Thesis_Fall_2019_OU.pdf).

Makale, benzer koşullarda hazırlanan Sycamore Formasyonu örneklerinde tüm modeller için %90'ın üzerinde doğruluk bildiriyor. Dış değerlendirmede hem Sycamore hem de Meramec formasyonlarından, farklı laboratuvarlarda işlem görmüş kesitler kullanılmış. Özette aynı veri kümesi için hata oranı %5'in altında veriliyor. Diğer veri kümeleri için geçen “<40%” ifadesini %40 doğruluk olarak okumak güvenilir değil. Dış değerlendirmedeki kesin doğruluk değeri makalenin sonuç tablosundan doğrulanamadı.

**Doktora tezindeki deney.** Beş mikrofasiyese ait 98 kesitten 294 fotoğraf alınmış. Fotoğraflar örtüşen 644 × 644 piksellik parçalara ayrılmış. ResNet50 ile parça başına doğruluk %91, parçaların oylarıyla fotoğraf başına doğruluk %96. Dış kümede eğitimde yer almayan litofasiyeslerden de örnekler var. Yazar, boyama farklarını ve fotoğrafın kesitin bütününü ne ölçüde temsil ettiğini tartışıyor. Bu sayılar doktora tezindeki tablolara ait.

**Tezde kullanımı.** 3.2.2 ve 3.5.2. Bir fotoğrafı temsil eden bölgelerin seçimi ile dış veri üzerinde sınama farklı sorunları açıklıyor. Jeolojik birim ve hazırlama koşulları birlikte değiştiğinden başarım farkını yalnızca laboratuvara ya da model mimarisine bağlamayalım.

### 9. Basso ve ark. (2025) · Fasiyes ayrıntısı ve bağımsız kuyu

[**Petrographic image classification of complex carbonate rocks from the Brazilian pre-salt using convolutional neural networks**](https://doi.org/10.1038/s41598-025-10006-0) · Scientific Reports 15, 30700 · `basso2025presalt` · IEEE [13]

**Tam metin.** [PMC, Dataset, Computational model analysis, Independent blind testing, Tablo 1, 4–5 ve Şekil 10](https://pmc.ncbi.nlm.nih.gov/articles/PMC12371023/).

Brezilya'daki Santos Havzası'nın Barra Velha Formasyonu'ndan, üç sahadaki altı kuyuyu temsil eden 800 ince kesit incelenmiş. Aynı kesitin tek ve çift nikoldeki görüntüleri birlikte kullanılmış. Böylece 1.600 görüntü elde edilmiş. YOLOv8 ile kaya örneğinin bulunduğu bölge seçilmiş. En ayrıntılı fasiyes sınıflamasında dokuz sınıfın her birinin payı en fazla %1.

Yazarlar iç değerlendirmede %70 ve %30 oranında bir ayrım bildirmiş. Tablo 4'te sonuçları doğrulama kümesi için veriyorlar. SB-E3 kuyusundan 200 kesit (400 görüntü) ise eğitim, doğrulama ve hiperparametre seçiminde kullanılmadan ayrıca sınanmış. Aşağıda her satırda aynı modelin iki kümede elde ettiği makro F1 değerleri yer alıyor. [Yayınevi PDF’sinde](https://www.nature.com/articles/s41598-025-10006-0.pdf) sınıf başına F1 değerlerinin eşit ağırlıkla ortalandığı (s. 7), kuyunun hangi işlemlerin dışında tutulduğu (s. 12) ve iki tablodaki değerler (s. 9 ve 15) yeniden denetlendi.

| Fasiyes sayısı | Model | İç doğrulama, Tablo 4 | Bağımsız kuyu, Tablo 5 |
|---|---|---|---|
| 5 | MobileNet V3 Large | 0,795 | 0,615 |
| 9 | RegNet X 400MF | 0,768 | 0,507 |
| 23 | RegNet Y 400MF | 0,528 | 0,209 |

**Tezde kullanımı.** 3.4 ve 3.5.2 için özellikle yararlı. Sütunlar arasındaki fark, aynı sınıflandırma şemasının yeni bir kuyuda nasıl sonuç verdiğini gösteriyor. Satırlar arasında hem model hem de sınıf tanımları değişiyor. Dokuz sınıflı modelin adı özette 800MF, sonuç metninde ve Tablo 4'te 400MF olarak geçiyor. Burada iki tablonun eşleşen satırları kullanıldı. Yazarlar sınıf dengesizliğini açıkça tartışıyor. Tez verisiyle dağılımları karşılaştırırken hangi fasiyes şemasının esas alındığı belirtilmeli.

### 10. Li ve ark. (2026) · DeepCarbonate

[**A dataset and benchmark of carbonate thin-section images for deep learning**](https://doi.org/10.1038/s41597-026-06633-5) · Scientific Data 13, 340 · `li2026deepcarbonate` · UBMK ve IEEE [8]

**Tam metin.** [PMC, veri hazırlama ve teknik doğrulama bölümleri, Şekil 1–3 ve Tablo 5–6](https://pmc.ncbi.nlm.nih.gov/articles/PMC12966470/).

Çin'deki Sichuan Havzası ile Birleşik Arap Emirlikleri'ndeki Mishrif Formasyonu'ndan alınan kesitlerden 55.786 görüntü derlenmiş. Etiketler 22 litolojiye ait. Aynı kesitte birden fazla alan ve büyütme kullanılmış. Tek nikol, çift nikol ve yansıyan ışık görüntüleri ayrı alt kümelerde düzenlenmiş. Eğitim, doğrulama ve test oranları yaklaşık %70, %20 ve %10. Aynı kesitten gelen görüntülerin tümünün aynı kümede tutulduğu doğrulanamadı.

Yazarlar seyrek sınıflardaki başarım kaybını tartışıyor ve en sık görülen dokuz sınıftan dengeli bir alt küme oluşturuyor. ResNet-18 için F1 değeri 22 sınıflı deneyde 0,63, dokuz sınıflı deneyde 0,83. Tablolarda accuracy ve top-1 accuracy ayrı sütunlarda farklı değerler aldığı için bunları birbirinin yerine kullanmamak gerekir.

**Tezde kullanımı.** 3.4 ve 3.5.1. Örnek sayısı, bağımsız kesit sayısı ve görüntü sayısı arasındaki farkı açıklamak için uygun. Dokuz sınıfa geçilirken sınıf dağılımıyla birlikte tanınması gereken litolojiler de değişiyor. İki F1 değeri arasındaki farktan tek başına dengelemenin etkisi çıkarılamaz. Görüntülerin optik koşullara göre düzenlenmesi de hiyerarşik karar verildiğini göstermez.

## İlk on çalışmanın birlikte değerlendirilmesi

**Tezde kurulabilecek bağlantı.** Bu çalışmalar arasında Liu ve Song'un tek tek ayırdığı taneler, sınıflandırılan birim bakımından tezdeki örneklere en yakın olanlar arasında. Ho ve arkadaşları kararların taksonomik ilişkilerden nasıl yararlanabileceğini, Xin Liu ve arkadaşları ise bir ilk ayrımın ardından hangi alt grupta yeni bir karar gerektiğini gösteriyor. Basso ve arkadaşlarının kuyu deneyi, sonuçların hangi örneklere genellenebileceği sorusunu somutlaştırıyor. [Tezin ana deneylerinde](bolumler/malzeme_yontem.tex) aynı mikrograftaki farklı taneler eğitim ve test kümelerine girebiliyor. Bu yüzden sonuçların yeni kuyulardaki ya da yeni kesitlerdeki başarımı ne ölçüde yansıttığı açık kalıyor.

**Mevcut makalelerden aktarırken.** [IEEE tartışmasındaki karşılaştırma tablosu](../MusawerIeeeAccess_R1/_dis.tex) tez için doğrudan kullanılmamalı. Pires de Lima'nın dış değerlendirmesi, Ho'nun taksonomik düzeyleri ve Xin Liu'nun iki ayrı modeli için yukarıdaki ayrımlar önemli. Tüm çalışmalarda sınıf sayıları ve sıklıkları aynı ayrıntıyla bilinmediği için en yüksek dengesizlik oranının bu tezde olduğu da kesinleştirilemez. [IEEE literatür özetindeki](../MusawerIeeeAccess_R1/_background.tex) 0,88 değeri için 2. kayda bakılmalı.

**İlk taramada açık kalan sorular**

1. Uzmanların çizdiği tane sınırlarını kullanan çalışmalarda, tanenin çevresini maskelemenin ve dış sınırını bütünüyle korumanın etkileri ayrı ayrı sınanmış mı? Bu soruya ilişkin bulgular aşağıda.
2. Seyrek görülen bir alt türü ayırırken ilk aşamanın hataları sonraki kararları nasıl etkiliyor? Aynı veri üzerinde düz ve hiyerarşik modeller hangi koşullarda karşılaştırılmış? 16–23. kayıtlar bu sorularla ilgili.
3. Örnekler aynı kesit veya mikrograftan geldiğinde veri ayrımının etkisini doğrudan ölçen çalışmalar var mı? Sınıf ağırlıkları ile oversampling karşılaştırılırken hangi sınıf ölçütleri kullanılmış?

Bu on kaynağın incelenebilen bölümleri, söz konusu soruların literatürde ilk kez bu tezde ele alındığı sonucunu desteklemiyor. Öncelikle Ho ve Pires de Lima'nın sonuç tablolarına erişmek yararlı olur. Diğer kısmi kayıtlarda ayrıntılı sayısal karşılaştırma gerekirse Xin Liu, Dong ve Faria'nın yöntem ve test bölümleri denetlenmeli.

## 3.2 için ek tarama · Tane sınırları, kırpma ve ölçek

Bir ooidin dış kenarı görüntünün dışında kalırsa korteksin bir bölümünü de göremeyiz. Pencereyi genişleterek tanenin tamamını görüntüye alabiliriz. Ancak bu kez aynı sayıda piksele daha geniş bir alan sığdırmak gerekir. İnce korteks katmanlarının görüntüde kaç pikselle temsil edildiği de değişebilir. Bu nedenle literatürü okurken üç soruyu ayrı ayrı ele almak yararlı.

| Soru | İlgili deney veya veri kümesi | Tezde karşılığı |
|---|---|---|
| Tanenin dışındaki hangi yapılar görüntüde kalıyor? | Huang'ın örnek sınırları, Carlsson'un arta kalan parçacıkları temizlemesi, Hayat'ın iki farklı zemini | İki yöntemde de uzman poligonunun dışında kalan pikseller sıfırlanıyor. |
| Seçilen alan tanenin ne kadarını içeriyor? | Liu ve Song'un rastgele kırpması, Marchant'ın örneğin boyutuna göre belirlediği pencere | Sabit pencere bazı taneleri kesiyor. Diğer yöntem tanenin dış sınırını koruyor. |
| Tanenin ayrıntıları kaç pikselle gösteriliyor? | Marchant'ın girdi boyutu deneyi, Huang'ın büyütme kayıtları | İki girdi de 96 × 96 piksel. Tanenin bu alanda kapladığı yer ve yeniden boyutlandırma oranı değişiyor. |

**Taramanın kapsamı.** Önce karbonat ince kesitlerinde tek tek taneleri ele alan çalışmalar arandı. Ardından benzer görüntü hazırlama işlemlerinin sınandığı foraminifer ve radyolarya çalışmalarına bakıldı. Aramada *carbonate grain classification*, *thin section*, *microfossil*, *foraminifera* ve *radiolaria* terimleri *cropping*, *background removal*, *masking*, *patch size*, *resizing* ve *scale* ile birlikte kullanıldı. Kaynakların yöntem ve sonuç bölümleri ile ilgili tablolar tarandı. Bu seçki sistematik derleme kapsamı taşımaz.

Tane sınırını, çevreyi veya ölçeği nasıl ele aldığı belirlenebilen çalışmalara öncelik verildi. Yalnızca nesne tespiti yapan çalışmalara 1, 3 ve 4. kayıtlarda yer verilmişti. Bir görüntünün model içinde küçük parçalara ayrılmasıyla, ince kesitten hangi alanın alınacağına karar verilmesi ayrı işlemler olduğundan yalnızca Transformer'ın patch boyutunu inceleyen deneyler dışarıda bırakıldı.

### 11. Huang ve ark. (2024) · Fosilin sınırı ve büyütme bilgisi

[**An image dataset of fusulinid foraminifera generated with the aid of deep learning**](https://doi.org/10.1002/gdj3.215) · Geoscience Data Journal 11, 46–56 · Veri makalesi

**Yayınevinin tam metninden erişilen bölümler.** [Wiley, §2.2, §2.3.1–2.3.4, Şekil 4 ve §3](https://rmets.onlinelibrary.wiley.com/doi/10.1002/gdj3.215). Özellikle görüntü ölçeği için §2.3.2.

Araştırmacılar ince kesitlerdeki fusulinidleri tek tek ayırmak için 310 görüntüyü elle işaretleyerek BlendMask modelini eğitmiş. Eksik ya da hatalı ayrılan örnekleri elemişler. Son veri kümesinde 16 cinsten 150'şer örnek var. Bu 2.400 görüntünün 295'i araştırmacıların kendi mikrograflarından, 2.105'i yayımlanmış kaynaklardan geliyor.

Fosilin dış sınırı PNG dosyasının saydamlık kanalında saklanıyor. Yazarlar, segmentasyon modelinin ölçek çubuğunu ya da şekil açıklamasındaki büyütme bilgisini kendiliğinden okuyamadığını belirtiyor. Görüntülerin özgün piksel boyutlarını korumuş ve büyütme bilgilerini ayrı bir dosyaya kaydetmişler.

**Tezde kullanımı.** 3.2.1 için güçlü bir örnek. Fosilin nerede bittiğini bilmek, gerçek boyutunu belirlemeye yetmiyor. Çalışmada maskeli ve maskesiz görüntülerle sınıflandırma başarımı karşılaştırılmamış. Hatalı ayrılan örnekler de elendiği için veri kümesinin niteliğinden segmentasyonun başarı oranı çıkarılamaz.

### 12. Carlsson ve ark. (2022) · Görüntüdeki boşluk ve komşu parçacıklar

[**Artificial intelligence applied to the classification of eight middle Eocene species of the genus Podocyrtis (polycystine radiolaria)**](https://doi.org/10.5194/jm-41-165-2022) · Journal of Micropalaeontology 41, 165–182

**Tam metin.** [Görüntü hazırlama ve Şekil 3, §4.3 ve §5.2](https://jm.copernicus.org/articles/41/165/2022/), [Tablo 4, s. 177](https://jm.copernicus.org/articles/41/165/2022/jm-41-165-2022.pdf#page=13).

Sekiz radyolarya türüne ait örnekler mikroskop görüntülerinden ayrılmış, uzun eksenleri aynı doğrultuya getirilmiş ve görüntüler 256 × 256 piksele dönüştürülmüş. Araştırmacılar MobileNet'i üç farklı örnek grubuyla eğitmiş. Her grupta görüntülerin %85'i eğitim, %15'i doğrulama için ayrılmış. Ardından Hint Okyanusu ve Kuzey Atlantik'ten gelen aynı 22 örnek üzerinde, otomatik ayırmadan sonra yapılan elle düzeltmelerin sonuçlarını incelemişler.

| Eğitim grubu | Elle düzeltme yok | Fazla boşluk kırpılmış | Kalan parçacıklar elle temizlenmiş |
|---|---:|---:|---:|
| S · Kırık ve bütün örnekler bir arada | 13/22 | 15/22 | 17/22 |
| SC · Yalnızca bütün örnekler | 10/22 | 11/22 | 12/22 |
| SCUB · Bütün ve net görünen örnekler | 9/22 | 9/22 | 9/22 |

Tablodaki sayılar türü doğru belirlenen örneklere ait. §4.3'te %68 ve %77 için model adı bir cümlede SC olarak yazılmış. Bu oranlar Tablo 4'teki S satırıyla ve §5.2'deki yorumla uyuşuyor. Bu nedenle sayılar doğrudan tablodan alındı.

**Tezde kullanımı.** 3.2.1 ve 3.2.2'yi birbirine bağlayan en yararlı deney. Yazarlar, çevresindeki boşluk azaltılınca daha büyük görünen bir örnekte gözeneklerin daha kolay seçilmiş olabileceğini tartışıyor. Burada kırpılan kısım örneğin çevresindeki boşluk. Tezdeki sabit pencere ise tanenin bir bölümünü dışarıda bırakabiliyor. Düzeltmeler gerektiğinde elle yapılmış, her sütunda aynı 22 örnek değerlendirilmiş. İki işlemin birbirinden bağımsız katkısı bu sayılardan hesaplanamaz.

### 13. Marchant ve ark. (2020) · Örneğe göre pencere seçimi ve girdi boyutu

[**Automated analysis of foraminifera fossil records by image classification using a convolutional neural network**](https://doi.org/10.5194/jm-39-183-2020) · Journal of Micropalaeontology 39, 183–202

**Tam metin.** [Şekil 2, görüntü ön işleme, §3.1 ve §3.1.2](https://jm.copernicus.org/articles/39/183/2020/), [Tablo 3, s. 192](https://jm.copernicus.org/articles/39/183/2020/jm-39-183-2020.pdf#page=10).

**Pencerenin seçimi.** Araştırmacılar kendi mikroskop düzeneklerinde foraminifer kavkısını eşikleme yoluyla ayırmış. Ağırlık merkezinden dış sınıra olan en uzun uzaklığı bulup bu uzaklığın yaklaşık 2,2 katını karenin kenar uzunluğu olarak almışlar. Kareyi ağırlık merkezine yerleştirmişler. Böylece pencerenin merkezi aynı kuralla belirlenirken genişliği örnekten örneğe değişiyor.

**Girdi boyutu deneyi.** Yazarlar ayrı bir deneyde Endless Forams veri kümesindeki fotoğraflardan bilgi şeridini ve siyah çerçeveyi kaldırmış, görüntüleri kenarlarına dolgu ekleyerek kareye tamamlamış. Veri kümesindeki 35 türün beşi, 40'tan az görüntüyle temsil edildiği için değerlendirme dışında bırakılmış. Gri tonlu görüntülerle eğitilen ResNet-18'in doğrulama kümesindeki doğruluğu 64 × 64 pikselde %84,9, 128 × 128 pikselde %88,5. Aynı satırlarda sınıflar üzerinden ortalama recall %71,8 ve %77,8.

**Tezde kullanımı.** 3.2.2'nin ana kaynağı. Ağırlık merkezini esas alan bir pencere de tanenin tamamını içerebilir. Burada belirleyici olan kenar uzunluğunun nasıl seçildiği. Tablo 3'te girdinin piksel boyutları değişiyor. Tablodaki artış, ilk paragraftaki pencere seçim yönteminin etkisini ölçmüyor.

### 14. Hayat ve ark. (2026) · Görüntüleme zemini

[**Automated identification of fossil benthic foraminifera from the Peruvian margin using convolutional neural networks**](https://doi.org/10.5194/jm-45-95-2026) · Journal of Micropalaeontology 45, 95–116

**Tam metin.** [§2.5, Tablo 1 ve §3.3](https://jm.copernicus.org/articles/45/95/2026/).

Peru açıklarından alınan bentik foraminiferler görüntüden ayrıldıktan sonra ResNet50 ile sınıflandırılmış. Eğitim ve doğrulama için görüntülerin sırasıyla %80'i ve %20'si kullanılmış. Araştırmacılar elle seçilmiş örnekleri siyah kâğıt üzerinde, ham çökel örneklerini ise daha koyu, ışığı yansıtmayan bir levha üzerinde görüntülemiş.

Elle ve otomatik sayımlar karşılaştırıldığında ortalama bağıl bolluk hataları %2,2 ve %2,5 (p = 0,40), ortalama mutlak sayım hataları 15,1 ve 17,6 örnek (p = 0,32). Bu iki zemin arasında istatistiksel olarak anlamlı bir fark saptanmamış.

**Tezde kullanımı.** Yardımcı kaynak. Zeminle birlikte örnek hazırlama biçimi de değişiyor. Her iki zemin koyu renkli ve sonuçlar sayım hatası üzerinden verilmiş. Buradan bir ince kesitte matriksin ya da komşu tanelerin maskelenmesinin etkisi çıkarılamaz. 3.2'de bu ayrım ayrıca tartışılmayacaksa kaydın envanterde kalması yeterli.

### 15. Roder ve ark. (2024) · Kesitten alınan alanın genişliği

[**Convolutional neural networks and image patches for lithological classification of Brazilian pre-salt rocks**](https://doi.org/10.5220/0012429100003660) · VISAPP 2024, s. 648–655

**Tam metin.** [Bildiri, §3.1, §3.3–4 ve Tablo 1–4](https://www.scitepress.org/Papers/2024/124291/124291.pdf).

Brezilya'daki iki kuyudan alınan karbonat ince kesitlerinin QEMSCAN görüntüleri yedi litolojiye ayrılmış. Her görüntüden birbiriyle örtüşen kareler alınmış. Kenar uzunluğu 250, 200 ve 150 piksel seçildiğinde pencere sırasıyla 200, 150 ve 100 piksel kaydırılmış. Bu parçalar ağa verilmeden önce 224 × 224 piksele getirilmiş. Verinin %15'i test, geri kalanın %15'i doğrulama için ayrılmış. On tekrarda MobileNetV3 Large için ortalama doğruluk aynı sırayla %68,89, %71,25 ve %72,37.

**Kaynakta açık kalan nokta.** §3.1'de 62 görüntüden söz ediliyor, Tablo 1'de sınıf sayıları toplamı 59. Aradaki farkın nedeni ve aynı kesitten alınan parçaların ayrı kümelere geçip geçmediği doğrulanamadı.

**Tezde kullanımı.** İkincil kaynak. Burada pencere küçüldükçe hem görülen alan hem de eğitim örneği sayısı değişiyor. Litolojiyi tanımaya yetecek bir bölge, tek bir tanenin biçimini göstermeye yetmeyebilir. Sonuçlar tezin 96 × 96 piksel seçimine gerekçe oluşturmaz.

## 3.2 için yazım kararı

**Önerilen sıra.** Huang ile tane sınırının nasıl kaydedildiğini, Carlsson ile görüntüde kalan çevrenin tanenin görünümünü nasıl değiştirebildiğini anlatmak yeterli. Ardından Marchant'ın örnek boyutuna göre pencere seçimi ile Liu ve Song'un eğitim sırasında yaptığı rastgele kırpma birlikte ele alınabilir. Hayat ve Roder bu dört kaynağın yanına ancak görüntüleme zemini veya litoloji ölçeği ayrıca tartışılacaksa eklenmeli.

**Bölümler arasındaki bağlantı.** [4. bölümdeki yöntem](bolumler/malzeme_yontem.tex) her iki girdide de aynı poligonun dışını maskeliyor. Pencerenin merkezi, kapsadığı alan ve yeniden boyutlandırma birlikte değişiyor. Aynı mikrograf içinde sabit pencere piksel ölçeğini koruyor. Uzamsal çözünürlüğü farklı mikrograflarda aynı piksel sayısı her zaman aynı fiziksel uzunluğu göstermiyor. [5. bölümde](bolumler/bulgular_tartisma.tex) sabit pencereye bütünüyle sığdığı hâlde tahmini değişen ooid örneği bu ayrımı somutlaştırıyor. Bu örneği ve sayısal sonuçları 3. bölümde yinelemeye gerek yok.

**Açık kalan soru.** İncelenen kaynaklarda uzmanların sınırlarını çizdiği aynı karbonat taneleri üzerinde çevreyi maskelemenin, tanenin tamamını görüntüye almanın ve ölçeği değiştirmenin etkilerini ayrı ayrı ölçen bir deney bulunamadı. Bu sonuç taranan kaynaklarla sınırlı. Tezdeki karşılaştırma da iki görüntü hazırlama yönteminin toplam etkisini gösteriyor.

## 3.3 için ek tarama · Hiyerarşik sınıflandırma ve hata yayılımı

Bir intraklast ilk aşamada peloid olarak sınıflandırılırsa ikinci aşamanın çıktısı ne olursa olsun karar değişmez. Buna karşılık taneyi doğru biçimde peloid grubunun dışında tutmak, intraklast olarak tanınmasını henüz güvence altına almaz. İkinci aşamada da doğru karar verilmesi gerekir. Bir hatanın ilk kez nerede ortaya çıktığı ile bu karar düzeltilseydi sonucun nasıl değişeceği arasındaki fark buradan kaynaklanır.

**Taramanın kapsamı.** Önce karbonat petrografisi, fosil tanıma ve kayaç sınıflandırması üzerine çalışmalar tarandı. Aynı görüntüler üzerinde farklı karar kurallarını sınayan veya üst grubu doğru kabul ederek ikinci aşamayı ayrıca değerlendiren deneyler için arama diğer görüntü sınıflandırma çalışmalarına genişletildi. Başlıca arama terimleri *hierarchical classification*, *local classifier per parent node*, *error propagation*, *hard routing*, *conditional probabilities*, *flat vs. hierarchical* ve *ground truth routing* oldu. Ho ve Xin Liu'nun çalışmaları yeniden incelendi. Bu iki makale için erişim sınırları 5. ve 6. kayıtlarda belirtilmiştir.

| İncelenen düzen | Bir sonraki kararı ne belirliyor? | Örnek |
|---|---|---|
| Her aşamada tek dal seçimi | Bir önceki karar sonraki seçenekleri daraltıyor. | Tezdeki sınıf ataması, Şen ve Keleş'in 1. deneyi |
| Her sınıfa giden yolun değerlendirilmesi | Yol boyunca koşullu olasılıklar çarpılıyor. En yüksek olasılığı alan sınıf seçiliyor. | Stock, Wan'ın NBDT-S modeli |
| Birden fazla sınıflandırıcının sonuçlarını birleştirme | Üst gruplara verilen ağırlıklar alt sınıflandırıcıların sonuca katkısını belirliyor. | Yan'ın HD-CNN modeli |
| Birden çok düzeyde tahmin | Aynı örnek için hem üst grup hem de alt sınıf tahmin ediliyor. | Ho'nun TaxonNet ve Zhang'ın SHN modelleri |

Son satır, modelin hangi çıktıları ürettiğini anlatıyor. Bu çıktılar arasındaki ilişkiyi ayrıca incelemek gerekir. Birden çok çıktı bulunması, ilk kararın diğer seçenekleri elediğini tek başına göstermez.

### 16. Silla Jr. ve Freitas (2011) · Karar ağacında sınıflandırıcıların yeri

[**A survey of hierarchical classification across different application domains**](https://doi.org/10.1007/s10618-010-0175-9) · Data Mining and Knowledge Discovery 22, 31–72 · Derleme

**Tam metin.** [§4, özellikle s. 38, §4.2 ve Şekil 5, §4.4](https://i2pc.es/coss/Docencia/SignalProcessingReviews/Silla2011.pdf#page=8).

Yazarlar her iç düğümde o düğümün altındaki seçenekleri ayıran bir sınıflandırıcı kullanılmasını ayrı bir yaklaşım olarak tanımlıyor. Eğitimde hangi sınıfların birlikte ele alındığıyla tahmin sırasında hangi yolun izlendiğini birbirinden ayırıyorlar. Her kararda tek bir dal seçilirse yanlış seçimden sonra doğru sınıfa giden yol kapanabiliyor.

**Tezde kullanımı.** 3.3.1'in kavramsal dayanağı. Tezde üç ikili sınıflandırıcı ortak bir öznitelik çıkarıcı kullanıyor. Her iç düğümde iki seçenek bulunuyor ve sonuç mutlaka dört sınıftan biri oluyor. Bir üst grupta durulabilen sistemlerdeki *blocking* sorunu, burada incelenen yanlış dal seçimiyle karıştırılmamalı.

### 17. Yan ve ark. (2015) · Üst grupların örtüşmesi

[**HD-CNN: Hierarchical Deep Convolutional Neural Networks for Large Scale Visual Recognition**](https://doi.org/10.1109/ICCV.2015.314) · ICCV 2015 · `yan2015hdcnn`

**Tam metin, yazar sürümü.** [Şekil 1, Overlapping Coarse Categories ve Tablo 1](https://arxiv.org/pdf/1410.0736), [ICCV bildirisi, Tablo 1](https://openaccess.thecvf.com/content_iccv_2015/papers/Yan_HD-CNN_Hierarchical_Deep_ICCV_2015_paper.pdf#page=6).

HD-CNN'de bir alt sınıf birden fazla üst grupta yer alabiliyor. Böylece doğru sınıfın yalnızca tek bir üst grup üzerinden seçilebilmesine bağlı risk azalıyor. Alt sınıflandırıcıların tahminleri, üst grup olasılıklarına göre ağırlıklandırılarak birleştiriliyor.

CIFAR-100'de 50.000 eğitim ve 10.000 test görüntüsü kullanılmış. Her görüntünün on farklı görünümü üzerinden yapılan değerlendirmede temel NIN modelinin hata oranı %35,27, son eğitim adımı da uygulanan HD-CNN'in hata oranı %32,62. Aradaki 2,65 yüzde puanlık fark iki modelin toplam farkı. Örtüşmenin tek başına etkisi bu karşılaştırmadan çıkarılamaz.

**Tezde kullanımı.** 3.3.1'de erken kararın etkisini azaltmak için geliştirilmiş bir yöntem olarak anılabilir. [IEEE literatür özetinde](../MusawerIeeeAccess_R1/_background.tex) bu çalışmaya atfedilen ikili karar ağacı tanımı HD-CNN'in özgün yöntemini yansıtmıyor.

### 18. Wan ve ark. (2021) · Tek bir dalı seçmek ve bütün yolları karşılaştırmak

[**NBDT: Neural-Backed Decision Tree**](https://openreview.net/pdf/9083652f9da499bb55946d63a399c08093258e1c.pdf) · ICLR 2021

**Tam metin.** [Şekil 1, §3.1, Denklem 1–2, Ek C.2 ve Tablo 7](https://arxiv.org/pdf/2004.00221#page=17).

Yazarlar, önceden eğitilmiş ağın son katmanındaki ağırlıklardan bir sınıf ağacı oluşturuyor. İlk karar kuralında (*hard inference*) her düğümde en yüksek olasılığa sahip dal izleniyor. Diğerinde (*soft inference*) her sınıfa giden yolun olasılığı hesaplanıyor ve en yüksek olasılıklı sınıf seçiliyor. Bir üst grubun olasılığı yüksek olsa bile bu olasılık çok sayıda alt sınıfa dağıldığında iki kural farklı sonuç verebiliyor.

CIFAR-100'de ResNet-18 ile elde edilen doğruluk, standart ağda %75,92, tek dal seçildiğinde %74,29, tüm yollar karşılaştırıldığında %77,09. Aynı tabloda CIFAR-10 ve WideResNet28×10 için iki karar kuralının doğruluğu da %97,55. Dolayısıyla farkın büyüklüğü veri kümesine ve kullanılan ağa göre değişiyor.

**Tezde kullanımı.** 3.3.1 için özellikle yararlı. Tezde her sınıfın olasılığı precision–recall eğrileri için hesaplanıyor. Tahmin edilen sınıf ise aşamalardaki eşiklerle belirleniyor. Bu iki işlem farklı amaçlara hizmet ediyor. NBDT'nin sınıf ağacı da tezdeki petrografik ayrımlardan farklı biçimde kurulmuş.

### 19. Şen ve Keleş (2022) · İlk aşama doğru olsaydı ne değişirdi?

[**A Hierarchical Approach to Remote Sensing Scene Classification**](https://doi.org/10.1007/s41064-022-00193-0) · PFG 90, 161–175 · `sen2022hierarchical`

**Tam metin, yazar sürümü.** [§4.2, Deney 1–3, Tablo 3–4 ve tartışma](https://arxiv.org/pdf/2103.15463#page=10). [Yayınevi özeti](https://link.springer.com/article/10.1007/s41064-022-00193-0) temel yorumu destekliyor. Aşağıdaki sayılar yazar sürümündeki Tablo 4'e ait.

NWPU-RESISC45 veri kümesinde her birinde 700 görüntü bulunan 45 sahne sınıfı beş üst grupta toplanmış. Beş katlı çapraz doğrulamada her sınıftan 448 görüntü eğitim, 112 görüntü doğrulama ve 140 görüntü test için kullanılmış. D121-Full ile elde edilen ortalama genel doğruluklar şöyle.

| Karar düzeni | Doğruluk |
|---|---:|
| Üst grubu ilk sınıflandırıcı seçiyor, ilgili sınıflandırıcı alt sınıfı belirliyor. | %94,10 |
| Üst grup gerçek etiketten alınıyor, alt sınıfı yine ilgili sınıflandırıcı belirliyor. | %96,73 |
| Model önce 45 sınıftan birini seçiyor, tahminin ait olduğu grup içinde yeniden karar veriliyor. | %95,49 |
| Tek sınıflandırıcı 45 sınıf arasından seçim yapıyor (flat). | %95,40 |

Üst grubun doğru verilmesiyle genel doğruluk 2,63 yüzde puan artmış. Bu deney, üst grubu seçme hatalarının sonuç üzerindeki etkisini aynı alt sınıflandırıcılarla inceleme olanağı sağlıyor. Gerçek etikete dayanan ikinci satır, yeni bir görüntüde beklenebilecek başarımı göstermiyor.

**Tezde kullanımı.** Hata yayılımı için en doğrudan deneysel kaynak. Flat modelin doğruluğu, ilk satırdaki sıralı karar düzeninden 1,30 yüzde puan yüksek. Üçüncü satırdaki farklı karar düzeni ise sayısal olarak flat modele çok yakın. Makaleyi aktarırken hangi düzenin karşılaştırıldığı belirtilmeli. Bu çalışmada genel doğruluk, tezdeki ana karşılaştırmada ise BA kullanılıyor.

### 20. Bertinetto ve ark. (2020) · Hatanın hangi aşamada yapıldığı ve ne kadar önemli olduğu

[**Making Better Mistakes: Leveraging Class Hierarchies With Deep Networks**](https://doi.org/10.1109/CVPR42600.2020.01252) · CVPR 2020 · `bertinetto2020mistakes`

**Tam metin, yazar sürümü.** [§3.1, değerlendirme ölçütleri, Şekil 3 ve Tablo 1](https://arxiv.org/pdf/1912.09393#page=8).

Yazarlar, yanlış sınıflandırılan örneklerde gerçek ve tahmin edilen sınıfların ağaçta birleştiği en yakın ortak düğümün yüksekliğini kullanarak hatanın büyüklüğünü ölçüyor. Bu ölçüt, birbirine yakın iki sınıfın karıştırılmasıyla farklı üst gruplara ait sınıfların karıştırılmasını ayırt ediyor.

608 sınıflı tieredImageNet-H üzerinde ResNet-18 ile standart çapraz entropi kullanıldığında ilk tahmindeki hata oranı %31,58, yanlış tahminlerde ortalama hiyerarşik uzaklık 6,97. Hiyerarşik çapraz entropinin α = 0,5 ayarında aynı değerler %37,24 ve 6,58. Bu örnekte yanlış tahmin sayısı artarken yanlış seçilen sınıflar gerçek sınıfa ortalama olarak daha yakın.

**Tezde kullanımı.** Bir hatanın erken aşamada yapılması, petrografik yorum açısından daha ciddi sonuçlar doğurduğunu kendiliğinden göstermez. Tezde ilk yanlış kararın yeri belirleniyor. Hatalara jeolojik önemlerine göre bir ağırlık verilmediği için bu makale ancak iki değerlendirme biçimini ayırmak gerekirse kullanılmalı.

### 21. Stock ve ark. (2021) · Benzer biçimlere sahip örneklerin koşullu olasılıklarla tanınması

[**Otolith identification using a deep hierarchical classification model**](https://doi.org/10.1016/j.compag.2020.105883) · Computers and Electronics in Agriculture 180, 105883

**Tam metin.** [§2.4–2.5, Şekil 3, Tablo 2 ve sonuçlar](https://www.vliz.be/imisdocs/publications/ocrd/356157.pdf#page=4).

Balıkların iç kulağındaki otolitlerin görüntülerinden altı tür ayırt edilmiş. Her biri üç tür içeren iki grup tanımlanmış. ResNet-18 önce üst grubun, ardından o gruptaki türlerin koşullu olasılıklarını üretiyor. Bir türe ait olasılık bu iki değerin çarpımından elde ediliyor. Son kararda altı türün olasılıkları karşılaştırılıyor.

Sınıf oranları korunarak 931 görüntü eğitime, 109 görüntü teste ayrılmış. Aynı eğitim düzeninde standart softmax ile macro-F1 0,88, hiyerarşik softmax ile 0,98. Hiyerarşik modelde üst grup doğruluğu %100, tür doğruluğu %99,08. Bu değerler tek test kümesine ait.

**Tezde kullanımı.** Aynı öznitelik çıkarıcıyla yapılan karşılaştırmaya ve olasılıkların çarpımına iyi bir örnek. Tezde ise tüm sınıfların olasılıkları arasından en büyüğü seçilmiyor. Otolitler ince kesit tanelerinden farklı bir malzeme olduğundan sayısal sonuçlar doğrudan karşılaştırılamaz. Üst grupta hata görülmediği için bu deney erken bir hatanın maliyetini de ölçmüyor.

### 22. Zhang ve ark. (2024) · Kayaçların iki düzeyde sınıflandırılması

[**SHN: Rock image classification and feature visualization using multiple granularity spatial disorder hierarchical residual network**](https://doi.org/10.3389/feart.2024.1364209) · Frontiers in Earth Science 12, 1364209 · `zhang2024shn`

**Tam metin.** [§3, Şekil 1, §4.1–4.4 ve Tablo 1–2](https://www.frontiersin.org/journals/earth-science/articles/10.3389/feart.2024.1364209/full).

Müze ve dijital arşivlerden derlenen 4.227 kayaç görüntüsü üç ana gruba ve 13 alt sınıfa ayrılmış. Fotoğrafların yarısı eğitim, yarısı test için kullanılmış. ResNet-50 tabanlı SHN, üst ve alt gruplara ilişkin öznitelikleri birlikte işliyor. Başarım hesaplanırken her düzey için en yüksek değeri alan etiket seçiliyor.

Tablo 2'deki karşılaştırma modeli HRN de hiyerarşik. Örneğin kırıntılı kayaçlarda (AB) üç deneyin ortalama recall değeri HRN için 0,714, SHN için 0,916. Makale metninde AB için birbiriyle çelişen iki ifade bulunduğundan değerler doğrudan tablo başlıkları ve AB satırından alındı.

**Tezde kullanımı.** 3.3.2'de kayaç sınıflandırmasına örnek olabilir. [IEEE literatür özetindeki](../MusawerIeeeAccess_R1/_background.tex) flat ResNet karşılaştırması bu tablodan çıkarılamaz. ResNet-50 burada öznitelik çıkarıcı olarak kullanılıyor. SHN'de ilk tahminin ikinci düzeydeki seçenekleri kesin olarak elediği de gösterilmiyor.

### 23. Lang Liu ve ark. (2025) · Mostra verisinde aşamalı karar

[**MC-H-Geo: A Multi-Scale Contextual Hierarchical Framework for Fine-Grained Lithology Classification**](https://doi.org/10.3390/s25226859) · Sensors 25(22), 6859

**Tam metin.** [§2.2.3, §3.3, Şekil 7, §4.3 ve Tablo 5](https://www.mdpi.com/1424-8220/25/22/6859).

Yersel lazer taramasıyla elde edilen nokta bulutunda 26.910 nokta etiketlenmiş. İlk aşamada bitki örtüsü ile kayaç ayrılmış. Kayaç olarak değerlendirilen noktalar ikinci aşamada çamurtaşı, kumtaşı ve silttaşı olarak sınıflandırılmış. Bu yapı, bir grubun ilk kararla ayrılması ve yalnızca geri kalan örnekler için daha ayrıntılı bir karar gerekmesi bakımından teze benziyor.

Tablo 5'teki karşılaştırmada sınıf oranları korunarak beş katlı rastgele çapraz doğrulama yapılmış. Birden çok ölçekte çıkarılan öznitelikleri kullanan Random Forest modelinde (II) macro-F1 0,761. Aşamalı sınıflandırmaya geçilip her aşamada öznitelikler ayrıca seçildiğinde ve ikinci aşamada birden fazla modelin sonuçları birleştirildiğinde (III) macro-F1 0,821. Jeolojik bilgilere dayalı düzeltmeleri de içeren son yöntemde (IV) bu değer 0,945.

**Tezde kullanımı.** Yardımcı kaynak. İki aşamaya geçilirken öznitelik seçimi ve sınıflandırıcılar da değişiyor. Son yöntemde ayrıca komşu noktalar arasındaki ilişkilerden yararlanılıyor. Bu nedenle başarım artışı yalnızca kararların sırasına bağlanamaz. Tablo 5'teki sonuçlar makalenin ayrı olarak verdiği mekânsal bloklarla doğrulama sonuçlarıyla karıştırılmamalı.

## 3.3 için yazım kararı

**3.3.1 · Hiyerarşik sınıflandırma ve hata yayılımı.** İlk paragrafta bir üst grubun seçilmesiyle hangi seçeneklerin elendiğini açıklamak için Silla ve Freitas yeterli. Ardından Wan'ın iki karar kuralı ve Şen ile Keleş'in gerçek üst grubu kullanarak yaptığı deney birlikte ele alınabilir. Böylece hatanın neden düzeltilemediği ve bu hatanın sonuca etkisinin nasıl ölçülebileceği aynı örnek akışı içinde açıklanabilir. HD-CNN'e, alternatif bir yaklaşımı göstermek gerekirse tek cümleyle değinilebilir.

**3.3.2 · Petrografide aşamalı kararlar.** Ho ve arkadaşlarının aynı fosile farklı taksonomik düzeylerde etiket vermesiyle Xin Liu ve arkadaşlarının ilk ayrıma göre farklı fasiyes ölçütlerine başvurması karşılaştırılabilir. Tezin karar düzeni açısından ikinci örnek özellikle açıklayıcı. Stock'un otolit çalışması, koşullu olasılıkların kullanımına ayrıca örnek gerekiyorsa 3.3.1'e alınabilir. Kayaç ve mostra çalışmalarını sırf yer bilimlerine ait oldukları için ayrı ayrı anlatmak gerekmiyor.

**4. ve 5. bölümlerle bağlantı.** [4. bölümdeki karar kuralında](bolumler/malzeme_yontem.tex) her tane için üç çıktı da hesaplanıyor. Önceki karar, sonraki sınıflandırıcının ürettiği değerin son kararda kullanılıp kullanılmayacağını belirliyor. [5. bölümdeki hata dağılımını](bolumler/bulgular_tartisma.tex) okurken üç ayrımı korumak gerekiyor.

- **Hataların dağılımı.** İlk yanlış karar 586 hatalı tahminin 514'ünde ilk aşamada verilmiş. %87,7'nin paydası bütün yanlış tahminler. Her aşamanın kendi hata oranı için o karara kadar doğru ilerleyen örnek sayısı gerekir.
- **Sınıfın etkisi.** Bu 514 hatanın 487'si gerçek sınıfı peloid olan tanelere ait. Peloid kararı ilk aşamada verildiği için bu hataların tamamı orada sayılıyor. Kırık ooidlerde ise 24 hatanın 20'si son aşamada ortaya çıkmış. On test kümesinin toplamları tahmin sayılarını gösteriyor. Aynı tane birden çok test kümesinde yer alabilir.
- **Düzeltilebilecek hata sayısı.** İlk karar düzeltilirse yanlışlıkla başka gruba gönderilen 487 peloid doğru sınıfa atanır. Yanlışlıkla peloid sayılan diğer 27 tahminde ise sonraki kararların da doğru olması gerekir. Mevcut sayımlar bu 27 tahminin kaçının düzeleceğini göstermiyor. Bunun için aynı modelin çıktılarıyla ilk kararda gerçek etiket kullanılarak tahminlerin yeniden değerlendirilmesi gerekir. Bu düşünce deneyi, tezde yapılmış bir deney gibi aktarılmamalı.

Bu ayrıntılar 5. bölümdeki yorumu denetlemek için kaydedildi. Tezin sayısal bulgularını 3. bölümde tekrarlamaya gerek yok. İncelenen kaynaklar, belirli bir karar sırasının her veri kümesinde flat modelden daha başarılı olacağı veya en çok hatanın görüldüğü aşamanın iyileştirilmesinin BA'yı en fazla artıracağı yönünde genel bir sonuç vermiyor.

## 3.4 için ek tarama · Sınıf dengesizliği ve seyrek sınıfların tanınması

Bir eğitim kümesindeki her kırık ooidi daha sık göstermek, modelin bu tanelerle daha çok karşılaşmasını sağlar. Ancak kırığın konumu, korteksin korunma derecesi ya da kesit yönü bakımından örnekler birbirine benziyorsa aynı taneleri tekrarlamak eksik kalan çeşitliliği karşılamaz. Bu yüzden bir sınıfın ne sıklıkla örneklendiğiyle kaç farklı taneyle temsil edildiğini ayrı ayrı incelemek gerekir.

**Taramanın kapsamı.** Önce karbonat petrografisi, fosil ve foraminifer tanıma çalışmaları tarandı. Aynı görüntülerle ağırlıklı ve ağırlıksız modelleri karşılaştıran plankton çalışmaları ile eğitim adımı sayısını denetleyen genel görüntü sınıflandırma deneyleri de incelendi. Aramalarda *carbonate petrography*, *thin section*, *microfossil*, *foraminifera* ve *plankton* terimleri *rare taxa*, *class imbalance*, *class weights*, *oversampling*, *training iterations*, *focal loss* ve *minority recall* ile birlikte kullanıldı. Konuyla doğrudan ilgili eski kayıtlar 1, 9 ve 10. Özellikle 1. kayda SMOTEENN karşılaştırması eklendi.

| Ayrım | Kaynakta aranacak bilgi | İlgili kayıtlar |
|---|---|---|
| Bir sınıfın seyrek olması ve bütün sınıfların az örnekle öğrenilmesi | Eğitimde her sınıfa kaç farklı örnek düşüyor? | 24–27 |
| Sınıf ağırlıkları ve yeniden örnekleme | Kayıptaki katkı mı, örneklerin seçilme olasılığı mı değişiyor? Eğitim adımı sayısı sabit mi? | 1, 28–30 |
| Zor örnek ve seyrek sınıf | Ağırlık modelin o örnek için verdiği olasılığa mı, sınıf sıklığına mı bağlı? | 31–32 |
| Örnek tekrarı ve sentetik örnek üretimi | Yeni veri hangi uzayda üretiliyor? Sınıflandırıcı da değişiyor mu? | 1, 30, 33 |
| Bir türü bulmak ve bolluğunu kestirmek | Kaç gerçek örnek bulunuyor? Başka sınıflardan kaç örnek bu sınıfa atanıyor? | 24, 26, 28 |

### 24. Hsiang ve ark. (2019) · Az örneği bulunan türler hangi türlerle karışıyor?

[**Endless Forams: >34,000 Modern Planktonic Foraminiferal Images for Taxonomic Training and Automated Species Recognition Using Convolutional Neural Networks**](https://doi.org/10.1029/2019PA003612) · Paleoceanography and Paleoclimatology 34, 1157–1177

**Tam metin.** [Yazarın yayımladığı makale, Tablo 1, 23. deney, Şekil 5 ve sınıf dengesizliği tartışması](https://ahsiang.github.io/pdfs/Hsiang-etal-2019-EndlessForams.pdf#page=10).

Çalışmada 35 planktonik foraminifer türü ve bu gruba girmeyen örnekler için ek bir kategori var. Toplam 34.640 görüntünün 27.737'si eğitim için ayrılmış. Yöntemde kalan 6.903 görüntü için test, model ayarları ve sonuçlar anlatılırken doğrulama terimi kullanılıyor. VGG16'nın en yüksek doğrulama doğruluğu %87,41. Yazarların türlerin doğru tanınma oranlarını eşit ağırlıkla ortalayarak bulduğu değer ise %70,0.

Eğitim kümesinde *Globorotalia ungulata* için 25, *G. menardii* için 1.090 görüntü bulunuyor. Model, doğrulamada *G. ungulata* örneklerinin %33'ünü doğru tanımış, %67'sini *G. menardii* olarak sınıflandırmış. Uzmanlar da bu iki türü karıştırmış. Yazarlar örnek sayıları arasındaki farkın modelin yanılmasına katkıda bulunmuş olabileceğini belirtiyor.

**Tezde kullanımı.** 3.4'ün girişine uygun. Az örneği bulunan bir sınıfın hangi sınıfa karıştığını bilmek, genel doğruluğun örttüğü bir sorunu görünür kılıyor. Bu gözlemden, örnek sayısı eşitlenseydi karışıklığın ortadan kalkacağı sonucu çıkmaz. 13. kayıtta aynı görüntü arşivinden beş seyrek türün çıkarıldığına dikkat edilmeli.

### 25. Xiaokang Liu ve ark. (2023) · Sınıflardaki örnek sayılarını eşitlerken hangi örnekler kaybediliyor?

[**Automatic taxonomic identification based on the Fossil Image Dataset (>415,000 images) and deep convolutional neural networks**](https://doi.org/10.1017/pab.2022.14) · Paleobiology 49(1), 1–22

**Tam metin.** [Yayınevi, Training, Tablo 2–3, Şekil 5 ve Performance Analysis](https://www.cambridge.org/core/journals/paleobiology/article/automatic-taxonomic-identification-based-on-the-fossil-image-dataset-415000-images-and-deep-convolutional-neural-networks/4863E2FDE20D6115415EE5FE232B9DCD).

Fossil Image Dataset (FID) 50 fosil grubuna ait 415.339 görüntü içeriyor. Yazarlar eğitim kümesindeki her grubu 1.200 görüntüyle temsil eden ikinci bir küme hazırlamış. Çoğu grupta rastgele örnek elemiş, yalnızca yılan fosillerinde örnekleri tekrarlamışlar. Inception-ResNet-v2'yi 10. deneydeki ayarlarla eğitmiş ve iki modeli aynı test kümesinde sınamışlar.

Tam veriyle ilk tahminin doğruluğu %90, sınıfların recall ortalaması 0,88. Küçültülmüş veriyle bu değerler %83 ve 0,83. Bununla birlikte küçültülmüş kümede bryozoaların doğru tanınma oranı 4, süngerlerinki 6 yüzde puan daha yüksek. Kemik parçalarında ise tam veriyle elde edilen oran 20 yüzde puan daha yüksek.

**Tezde kullanımı.** Aynı işlem bazı seyrek gruplarda yarar sağlarken sınıfların ortalaması düşebiliyor. Toplam eğitim verisi de azaldığından farkın tamamını sınıfların dengelenmesine bağlamak mümkün değil. Bu makale, 2. kayıttaki Liu ve Song (2020) ile 6. kayıttaki Xin Liu ve arkadaşlarının (2023) çalışmalarından ayrılmalı.

### 26. Thiam, Chaabane ve de Garidel-Thoron (2026) · Örnek sayısı ve biçim çeşitliliği

[**Automated recognition of Meso-Cenozoic foraminifera from Senegalese sedimentary deposits using convolutional neural networks**](https://doi.org/10.7717/peerj.21437) · PeerJ 14, e21437

**Kısmi erişim.** [Yayımlanan özet](https://pubmed.ncbi.nlm.nih.gov/42376048/) ve [PMC'de erişilebilen yöntem, eğitim kümesi büyüklüğüne ilişkin bulgular ve tartışma](https://pmc.ncbi.nlm.nih.gov/articles/PMC13312969/). Ek Şekil S5'e ilişkin değerler ana metinden alındı.

Araştırmacılar fosil ve parçacık ayrımı, cins tanıma ve tür tanıma için ayrı ResNet-50 modelleri eğitmiş. Her sınıftaki görüntülerin %80'i eğitime, %20'si doğrulamaya ayrılmış. Bağımsız bir test kümesi yok. Cins düzeyinde doğruluk %72,4, tür düzeyinde %50,2.

Tür düzeyinde sırasıyla 19 ve 16 görüntüyle temsil edilen *Archaeglobigerina cretacea* ve *Buliminella quadrilobata* için recall sıfıra yakın. Buna karşılık 34 görüntüyle temsil edilen *Gaudryina pyramidata* için %85,7. Yazarlar biçimsel ayırt ediciliği, kabuğun korunma durumunu ve görüntüleme yönünü tartışıyor. *Gavelinella* için bulgularda 41 görüntü ve %13, tartışmada 48 görüntü ve %12 veriliyor. Sayıların hangi alt kümelere ait olduğu kesinleştirilemediğinden bu cins için sayısal karşılaştırma yapılmamalı.

**Tezde kullanımı.** Kırık ooidlerde farklı örneklerin neden önemli olabileceğini açıklamaya yardımcı olur. Bir türün az görüntüyle tanınabilmiş olması, başka türler için gerekli en az örnek sayısını belirlemez. Doğrulamadaki örnek sayıları küçük olduğundan oranlar tek tek tahminlere duyarlı.

### 27. Wang ve ark. (2023) · Her sınıftan az sayıda görüntüyle eğitim

[**Recognition of Rare Microfossils Using Transfer Learning and Deep Residual Networks**](https://doi.org/10.3390/biology12010016) · Biology 12(1), 16

**Tam metin.** [§2.2–2.3, Tablo 1, §4.2, Şekil 6 ve sonuç bölümü](https://www.mdpi.com/2079-7737/12/1/16).

Kambriyen yaşlı kireçtaşından ayrılan mikrofosiller ile düzensiz parçacıklardan oluşan dokuz sınıf incelenmiş. Önceden eğitilmiş ResNet-34'ün belirli katmanları yeniden eğitilmiş. Her sınıftan eşit sayıda görüntü seçilmiş, eğitim büyüklüğü sınıf başına 1 ile 200 görüntü arasında değiştirilmiş. Yazarlar on eğitim grubunun sonuçlarını ortalamış. Sınıf başına üç eğitim görüntüsüyle ortalama doğruluğu 0,85 olarak bildiriyorlar.

**Yönteme ilişkin belirsizlik.** Tablo 1'de *Qinscolex* için 56, *Hyolithellus* için 83 özgün görüntü var. §4'te veri artırma sonrasında her sınıftan 100 görüntünün teste seçildiği yazıyor. Aynı örnekten türetilen görüntülerin eğitim ve test kümelerine birlikte girmesinin engellenip engellenmediği açıklığa kavuşmuyor.

**Tezde kullanımı.** Az örnekle öğrenme ile sınıf dengesizliğini ayırmak için yardımcı kaynak. Sınıfların eşit sayıda görüntüyle temsil edildiği bu deney, bol peloid arasından seyrek kırık ooidleri ayırmanın üç örnekle öğrenilebileceğini göstermiyor.

### 28. Panaïotis ve ark. (2026) · Sınıf ağırlıklarıyla artan recall ve düşen precision

[**Benchmark of plankton images classification: emphasizing features extraction over classifier complexity**](https://doi.org/10.5194/essd-18-945-2026) · Earth System Science Data 18, 945–967

**Tam metin.** [Tablo 3, §2.2.4, Denklem 1 ve Şekil 2](https://essd.copernicus.org/articles/18/945/2026/).

Altı plankton görüntü kümesinde her sınıfın %70'i eğitim, %15'i doğrulama ve %15'i test için bir kez ayrılmış. Aynı ayrım üzerinde MobileNetV2 tabanlı model ve Random Forest ağırlıklı ve ağırlıksız olarak eğitilmiş. Ağırlık, en sık sınıftaki örnek sayısının ilgili sınıftaki örnek sayısına oranının dördüncü köküyle hesaplanmış. Böylece seyrek sınıflara daha yüksek ağırlık veriliyor. Sınıflar arasındaki ağırlık farkı, tezde kullanılan ters sıklık yöntemine göre daha küçük.

Sınıf ağırlıklarıyla her iki yöntemde de BA yükselirken genel doğruluk bir miktar düşmüş. Plankton sınıfları için örnek sayısına göre ağırlıklandırılan ortalama precision her iki modelde altı kümenin tamamında azalmış. Aynı biçimde hesaplanan recall, FlowCam üzerindeki MobileNet dışında artmış. BA ise canlı olmayan parçacıklar da dâhil olmak üzere bütün sınıfların recall değerlerinin aritmetik ortalaması.

**Tezde kullanımı.** Bir sınıfın gerçek örneklerinden daha fazlasını tanıyan bir model, başka sınıflardaki örnekleri de o sınıfa daha sık atayabilir. Bu bulgu intraklast tahminlerini tartışırken yararlı. Çalışmadaki plankton ortalamalarıyla tezde tek bir tane sınıfı için hesaplanan değerlerin kapsamı farklı.

### 29. Buda, Maki ve Mazurowski (2018) · Tekrar sayısı ve eğitim süresi

[**A systematic study of the class imbalance problem in convolutional neural networks**](https://doi.org/10.1016/j.neunet.2018.07.011) · Neural Networks 106, 249–259 · `buda2018imbalance`

**Tam metin, yazar sürümü.** [§3.1–3.4, §4.1–4.3, §4.5–4.6, Tablo 4 ve Şekil 8](https://arxiv.org/pdf/1710.05381).

MNIST, CIFAR-10 ve ImageNet eğitim kümelerinde sınıf başına örnek sayıları farklı oranlarda azaltılmış. Test dağılımı buna göre değiştirilmemiş. Araştırmacılar aynı veri kümesindeki modellerin ağırlıklarını eşit sayıda güncellemiş. Bu nedenle eğitimde kullanılan epoch sayısı örnekleme düzenine göre değişmiş.

Çok sınıflı ROC AUC bakımından oversampling çoğu deneyde daha iyi sonuç vermiş. Ancak ImageNet'te dengesizliğin çok yüksek olduğu bazı koşullarda sonuçlar özgün dağılımla eğitilen modelin biraz altında kalmış. Yazarlar bu farkı yorumlarken eğitimler arasındaki değişkenliğe dikkat çekiyor. İnceledikleri koşullarda oversampling uygulandığında eğitim ve test doğrulukları arasındaki farkın giderek açıldığını gözlemlememişler.

**Tezde kullanımı.** Kırık ooidlerin tekrar sayısı artırılırken neden ikinci bir deney dizisinde eğitim adımı sayısının sabit tutulduğunu açıklayan en uygun yöntem kaynağı. Bulgular, oversampling uygulanan her ağın aşırı öğrenmeye karşı korunduğu ya da en yüksek BA'nın mutlaka sınıflar eşitlendiğinde elde edileceği anlamına gelmiyor.

### 30. Kim, Jeong ve Shin (2020) · Aynı dengesizlik oranında farklı sonuçlar

[**M2m: Imbalanced Classification via Major-to-Minor Translation**](https://doi.org/10.1109/CVPR42600.2020.01391) · CVPR 2020

**Tam metin, yazar sürümü.** [§3.1–3.2 ve Tablo 1](https://arxiv.org/pdf/2004.00431), [CVPR bildirisi](https://openaccess.thecvf.com/content_CVPR_2020/papers/Kim_M2m_Imbalanced_Classification_via_Major-to-Minor_Translation_CVPR_2020_paper.pdf).

Makalenin önerdiği M2m yöntemi, bol örnekli sınıflardaki görüntüleri dönüştürerek seyrek sınıflar için örnek üretiyor. Tez açısından asıl yararlı karşılaştırma, bu çalışmada aynı deney düzeninde sınanan temel yöntemler arasında yapılabilir. En sık ve en seyrek sınıfın eğitim örneği sayıları arasındaki oran iki veri kümesinde de 100'e ayarlanmış. ResNet-32, 200 epoch boyunca eğitilmiş. Test kümeleri dengeli bırakılmış.

| Yöntem | CIFAR-LT-10, BA | CIFAR-LT-100, BA |
|---|---:|---:|
| Standart çapraz entropi | %68,7 | %37,2 |
| Yeniden örnekleme (RS) | %70,4 | %31,6 |
| Kayıp ağırlıklandırması (RW) | %72,8 | %30,1 |
| Focal loss | %68,3 | %37,7 |
| M2m ve çapraz entropi | %78,3 | %42,9 |

**Tezde kullanımı.** Tablodaki değerler üç çalıştırmanın ortalaması. Standart çapraz entropiye göre ağırlıklandırma ilk veri kümesinde BA'yı 4,1 yüzde puan artırmış, ikincisinde 7,1 yüzde puan düşürmüş. İki kümede sınıf sayısı, sınıf başına görüntü sayısı ve görüntülerin içeriği de değişiyor. Yalnızca en sık ve en seyrek sınıfın oranına bakarak hangi yöntemin üstün olacağı öngörülemez.

### 31. Lin ve ark. (2017, dergi sürümü 2020) · Zor örnekler ve seyrek sınıflar

[**Focal Loss for Dense Object Detection**](https://doi.org/10.1109/TPAMI.2018.2858826) · IEEE Transactions on Pattern Analysis and Machine Intelligence 42(2), 318–327 · `lin2017focal`

**Tam metin, yazar sürümü.** [§3.1–3.2, §5.1 ve Tablo 1a–b](https://arxiv.org/pdf/1708.02002#page=6). Tez kaynakçası dergi sürümünü gösteriyor. Aşağıdaki deney ve tablo numarası bağlantıdaki sürüme ait.

RetinaNet'in eğitimi sırasında kolayca ayırt edilen çok sayıdaki arka plan örneğinin kayba hâkim olmasını önlemek amaçlanmış. COCO üzerinde ResNet-50-FPN ile ağırlıklı çapraz entropide en iyi AP 31,1 (α = 0,75), focal loss ile 34,0 (γ = 2 ve α = 0,25). İki sonuçta α da farklı. Buradaki AP nesne tespiti için hesaplanmış.

**Tezde kullanımı.** Modelin kolay tanıdığı bir kırık ooidin kayba katkısı azalabilirken, ayırt etmekte zorlandığı bir peloidin katkısı görece yüksek kalabilir. Focal loss'un örnek güçlüğüne göre yaptığı ayarlama ile sınıf sıklığına göre ağırlık verme bu yüzden ayrı ele alınmalı. Formül ve tezde kullanılan α değerleri 4. bölümde kalabilir.

### 32. Cui ve ark. (2019) · Aynı sınıfa yeni bir örnek eklemenin katkısı

[**Class-Balanced Loss Based on Effective Number of Samples**](https://doi.org/10.1109/CVPR.2019.00949) · CVPR 2019 · `cui2019classbalanced`

**Tam metin, yazar sürümü.** [§3–4, Şekil 3 ve Denklem 6](https://arxiv.org/pdf/1901.05555), [CVPR bildirisi, Tablo 2](https://openaccess.thecvf.com/content_CVPR_2019/papers/Cui_Class-Balanced_Loss_Based_on_Effective_Number_of_Samples_CVPR_2019_paper.pdf#page=6).

Yazarlar, örneklerin temsil ettiği bölgeler örtüştükçe yeni bir örneğin sağlayacağı ek bilginin azalabileceğini varsayıyor. Sınıf ağırlığını bu varsayımla hesapladıkları etkin örnek sayısına göre belirliyorlar. β sıfır olduğunda tüm sınıflar eşit ağırlık alıyor. β bire yaklaştıkça ağırlıklar sınıf sıklığının tersiyle orantılı hâle geliyor.

Dengesizlik oranı 100 olan CIFAR-10 deneyinde ResNet-32 ve γ = 1 ile focal loss için hata oranı %29,62. Aynı γ ile etkin örnek sayısına dayalı ağırlıklandırma eklendiğinde (β = 0,9999) hata oranı %25,43. Test kümesinin dağılımı değiştirilmemiş. Yazarlar ağırlıklandırılmış sonuçları çapraz doğrulamada seçilen ayarlarla vermiş.

**Tezde kullanımı.** Etkin örnek sayısı burada bir model varsayımına dayanıyor. Araştırmacılar her görüntünün diğerlerine ne ölçüde benzediğini tek tek ölçmüyor. Tezde ağırlıklar doğrudan sınıf sıklığından hesaplanıyor. Bu kaynak kırık ooidlerin gerçek biçim çeşitliliğini ölçtüğümüz anlamına gelmez.

### 33. Chawla ve ark. (2002) · Sentetik örneklerin üretildiği uzay

[**SMOTE: Synthetic Minority Over-sampling Technique**](https://doi.org/10.1613/jair.953) · Journal of Artificial Intelligence Research 16, 321–357 · `chawla2002smote`

**Tam metin.** [§4–5, Tablo 1, Şekil 6 ve §7](https://arxiv.org/pdf/1106.1813).

SMOTE, seyrek sınıftan bir örneğin öznitelik vektörüyle aynı sınıftaki komşu vektörlerden biri arasındaki doğru parçası üzerinde yeni bir vektör üretiyor. Özgün çalışmada dokuz veri kümesinde C4.5, Ripper ve Naive Bayes kullanılmış. Yazarlar on katlı çapraz doğrulamayla ROC eğrilerini incelemiş. Pek çok durumda SMOTE ile çoğunluk sınıfından örnek elemenin birlikte uygulanması, yalnızca örnek elemekten daha iyi sonuç vermiş. Can veri kümesinde iki yaklaşımın ROC eğrileri örtüşmüş.

**Tezde kullanımı.** Tezde 512 boyutlu öznitelik vektörleri arasında interpolasyon yapılıyor. Yeni bir tane görüntüsü üretilmiyor. Son sınıflandırıcı da lojistik regresyon olduğu için bu modelle uçtan uca eğitilen CNN arasındaki fark yalnızca SMOTE'a yüklenemez. Karbonat petrografisindeki SMOTEENN uygulaması için 1. kayda bakılmalı.

### 34. Zhang ve ark. (2023) · Sınıf dengesizliğini ele alan yaklaşımlar

[**Deep Long-Tailed Learning: A Survey**](https://doi.org/10.1109/TPAMI.2023.3268118) · IEEE Transactions on Pattern Analysis and Machine Intelligence 45(9), 10795–10816 · `zhang2023longtail`

**Tam metin, yazar sürümü.** [Şekil 2, değerlendirme ölçütleri ve sınıfları dengelemeye ilişkin bölümler](https://arxiv.org/pdf/2110.04596).

Derlemede sınıfların eğitimdeki etkisini dengeleyen yöntemler, eldeki bilgiyi artırmaya yönelik yöntemler ve model bileşenlerinde yapılan değişiklikler ayrı gruplarda inceleniyor. Yazarlar, test kümesinin dağılımının ölçüt seçimini etkilediğine dikkat çekiyor. Her sınıftan aynı sayıda test örneği varsa genel doğruluk ve sınıf başına recall değerlerinin aritmetik ortalaması eşit. Sınıf sayıları farklıysa iki ölçüt farklı sonuç verebilir.

**Tezde kullanımı.** Gerekirse 3.4'e genel bir çerçeve sağlar. Çok sayıda seyrek sınıf içeren veri kümelerindeki bütün yöntemleri dört tane sınıfı için tek tek aktarmaya gerek yok. Özellikle dengeli test kümelerinde bildirilen genel doğrulukla tezdeki genel doğruluğu karşılaştırırken dağılım farkı gözetilmeli.

### 35. Cao ve ark. (2019) · Ağırlıklandırmaya ne zaman başlanıyor?

[**Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss**](https://proceedings.neurips.cc/paper/2019/hash/621461af90cadfdaf0e8d4cc25129f91-Abstract.html) · NeurIPS 2019 · `cao2019ldam`

**Tam metin, yazar sürümü.** [§3, Algoritma 1, §4.2 ve Tablo 2](https://arxiv.org/pdf/1906.07413#page=8).

LDAM, seyrek sınıflar için daha büyük bir karar marjı öngörüyor. DRW ise sınıf ağırlıklarını eğitimin ileri bir evresinde uyguluyor. Dengesizlik oranı 100 olan ve sınıf büyüklüklerinin üstel olarak azaldığı CIFAR-10 deneyinde ResNet-32'nin ilk tahmindeki doğrulama hatası LDAM ile %26,65, LDAM ve DRW birlikte kullanıldığında %22,97. Doğrulama kümesi dengeli bırakılmış.

**Tezde kullanımı.** Ağırlıklandırmanın başlangıç zamanı ayrıca tartışılacaksa kullanılabilir. Tezdeki dört evreli eğitim planında hangi katmanların ve sınıflandırıcıların eğitime katıldığı değişiyor. Bu iki planın etkileri doğrudan karşılaştırılamaz.

### 36. Kang ve ark. (2020) · Öznitelik çıkarıcı ve son sınıflandırıcı

[**Decoupling Representation and Classifier for Long-Tailed Recognition**](https://openreview.net/forum?id=r1gRTCVFvB) · ICLR 2020 · `kang2020decoupling`

**Tam metin.** [Classifier Re-training, değerlendirme protokolü ve Tablo 4](https://arxiv.org/pdf/1910.09217#page=9).

Yazarlar, özgün dağılımla eğitilen ağın öznitelik çıkarıcısını sabit tutup son sınıflandırıcıyı dengeli örneklemeyle yeniden eğitmişler (cRT). Places-LT'nin 365 sınıfı üzerinde ResNet-152 ile eğitimde 20'den az görüntüsü olan sınıflarda doğruluk, birlikte eğitimde %8,2, cRT ile %24,9. Eğitimde 100'den fazla görüntüsü olan sınıflarda ise aynı sırayla %45,7 ve %42,0. Dengeli değerlendirme kümesinde tüm sınıflar için doğruluk %30,2'den %36,7'ye yükselmiş.

**Tezde kullanımı.** Seyrek ve bol örnekli sınıflardaki değişimin farklı yönlerde olabileceğini gösteriyor. Öznitelik uzayında yapılan bir deneyde son sınıflandırıcının yeniden eğitilmesi de sonucu değiştirebilir. Burada SMOTE uygulanmamış.

### 37. Menon ve ark. (2021) · Sınıf sıklığına göre kararın değiştirilmesi

[**Long-Tail Learning via Logit Adjustment**](https://openreview.net/forum?id=37nvvqkCo5) · ICLR 2021 · `menon2021logit`

**Tam metin.** [Denklem 2, §4–5 ve Tablo 3](https://arxiv.org/pdf/2007.07314#page=9).

Yazarlar sınıf sıklığından yararlanarak eğitimden sonra logit değerlerini düzeltmeyi ve düzeltmeyi doğrudan kayıp fonksiyonuna katmayı ayrı ayrı sınamış. CIFAR-10-LT'de dengesizlik oranı 100 iken ResNet-32 ile beş denemenin ortalama dengeli hata oranı standart eğitimde %27,16. τ = 1 için eğitim sonrası düzeltmede %22,60, kayıp fonksiyonu değiştirildiğinde %22,33. Dengeli hata oranı sınıf başına hata oranlarının aritmetik ortalaması ve dolayısıyla 1 − BA.

**Tezde kullanımı.** Sınıf sıklığından yararlanmakla doğrulama verisinde karar eşiği aramak arasındaki farkı açıklamak için başvurulabilir. Tezde hiyerarşik modelin üç karar eşiği doğrulama kümesindeki BA'ya göre birlikte aranmış. Sıklığa dayalı logit düzeltmesi uygulanmamış.

## 3.4 için yazım kararı

**3.4.1 · Seyrek sınıfları tanımak neden güç?** Bölüme Hsiang ve arkadaşlarının çalışmasındaki iki foraminifer türüyle başlanabilir. Model, eğitim kümesinde yalnızca 25 görüntüsü bulunan *G. ungulata* örneklerinin çoğunu doğrulama sırasında *G. menardii* olarak sınıflandırmış. Uzmanların da bu iki türü karıştırması, örnek sayısının yanı sıra türleri birbirinden ayıran özelliklerin görüntüde ne kadar belirgin olduğu sorusunu gündeme getiriyor. Buradan kırık ooidlere geçerken iki soruyu ayırmak gerekir. Eğitim sırasında model ne sıklıkla kırık ooidle karşılaşıyor? Eğitim kümesindeki taneler farklı kırık biçimlerini ne ölçüde temsil ediyor? Aynı taneleri daha sık göstermek yalnızca ilkini değiştirir.

**3.4.2 · Sınıf ağırlıkları ve yeniden örnekleme.** Önce Koeshidayatullah ve arkadaşlarının karbonat kesitlerinde sınıf ağırlıkları ile SMOTEENN'i karşılaştırdığı çalışmaya yer verilebilir. Ardından Buda ve arkadaşlarının eğitim adımı sayısını neden sabit tuttukları açıklanabilir. Bölümü Panaïotis ve arkadaşlarının bulgusuyla bitirmek, değerlendirme ölçütlerine geçişi kolaylaştırır. Seyrek bir sınıftan daha çok örnek doğru tanındığında, diğer sınıflardan kaç örneğin yanlışlıkla bu sınıfa atandığına da bakmak gerekir.

Bu dört çalışma ana metin için yeterli. Focal loss ele alınacaksa zor örneklerle seyrek sınıflar arasındaki ayrım Lin ve arkadaşlarına dayanarak tek cümlede açıklanabilir. Kayıp fonksiyonlarının tanımları ve örnekleme düzeni 4. bölümde kalmalı. 34–37. kayıtlar, tezde uygulanmayan yöntemleri ayrı ayrı tanıtmaya gerek kalmadan ilgili kavramları denetlemek için kullanılabilir.

**4. ve 5. bölümlerle bağlantı.** Aşağıdaki notlar geliştirme deneylerinin yorumunu denetlemek içindir. Sayısal sonuçlar 3. bölüme taşınmamalı.

- **Sınıf ağırlıkları.** [Centroid patch ile eğitilen flat modellerde](tablolar/b_baselines.tex) standart CE yerine ağırlıklı CE kullanıldığında on veri ayrımının ortalamasında BA %73,8'den %80,5'e yükselmiş, macro-F1 %74,7'den %66,8'e düşmüş. İntraklast recall değeri %55,7'den %80,0'a çıkarken [test kümesi başına intraklast olarak sınıflandırılan ortalama peloid sayısı](bolumler/bulgular_tartisma.tex) da 3,7'den 30,3'e yükselmiş. Bu örnek iki ölçütün neden farklı yönlerde değişebildiğini gösteriyor. Macro-F1'deki düşüşün ne kadarının bu hatalardan kaynaklandığını belirlemek için diğer sınıfların sonuçlarını da incelemek gerekir.
- **Kırık ooidlerin tekrarı.** [Örnekleme düzeninde](bolumler/malzeme_yontem.tex) K = 1 iken de her batch için 16 peloid, 8 intraklast ve ooid grubundan 8 tane seçiliyor. K, her kırık ooidin örnekleme havuzunda kaç kez yer aldığını gösteriyor. Eğitimde aynı tanenin tam K kez görüldüğü anlamına gelmiyor. [Epoch başına 27 batch kullanılan deneylerde](tablolar/b_oversampling.tex) en yüksek ortalama kırık ooid recall değeri K = 20'de, en yüksek ortalama BA ise K = 30'da elde edilmiş. Her test kümesinde yalnızca altı kırık ooid bulunduğundan tek bir tahminin değişmesi o kümedeki kırık ooid recall değerini 16,7 yüzde puan değiştiriyor. Bu sonuçlardan bütün ölçütler için geçerli tek bir tekrar sayısı önerilemez.

## 3.5 için ek tarama · Değerlendirme yöntemleri, veri sızıntısı ve genelleme

Bir ince kesitteki bazı taneleri eğitim için ayırıp kalanları sınıflandırmakla, daha önce hiç görüntüsü kullanılmamış bir kesitteki taneleri sınıflandırmak farklı sorulara yanıt verir. Her iki durumda da model tek bir taneye etiket verir. Aradaki fark, eğitim sırasında modelin aynı kesitin başka bölgelerini görüp görmediğidir.

**Taramanın kapsamı.** Petrografide tane, kesit, kayaç örneği ve kuyu düzeyinde ayrım yapan çalışmalar arandı. *Thin section*, *petrography*, *mineral grain*, *microfacies* ve *foraminifera* terimleriyle birlikte *specimen-level split*, *data leakage*, *grouped cross-validation*, *unseen well*, *blind testing* ve *external validation* kullanıldı. Ayrıca aynı verinin farklı biçimlerde ayrıldığı bir görüntüleme deneyi ile model seçimini ve tekrarlı değerlendirmeyi inceleyen yöntem çalışmalarına bakıldı. Önceki kayıtlardan 7–10 bu bölümle doğrudan ilgili.

| Sınanmak istenen durum | Eğitimden ve model seçiminden ayrı tutulacak birim | Yorum sınırı |
|---|---|---|
| Aynı görüntü koleksiyonunda başka bir tane | Tane ve ondan türetilen tüm görüntüler | Aynı mikrograftaki başka taneler eğitimde bulunabilir. |
| Yeni bir mikrograf | Mikrografın tamamı | Aynı kesitin başka bir alanı eğitimde bulunabilir. Örtüşen alanlarda aynı tanenin yeniden görüntülenip görüntülenmediği denetlenmeli. |
| Yeni bir ince kesit | Kesit ve bu kesitten alınan bütün görüntüler | Aynı kayaç örneğinden hazırlanmış başka kesitler varsa örnek düzeyinde bağımsızlık sağlanmaz. |
| Yeni bir kayaç örneği | Örneğe ait bütün kesitler | Aynı jeolojik birimdeki başka örnekler eğitimde bulunabilir. |
| Yeni bir kuyu veya formasyon | Hedefe göre kuyunun ya da formasyonun tamamı | Bir kuyuyu ayırmak, o kuyunun temsil ettiği formasyonu da eğitim dışında bırakmak anlamına gelmez. |

### 38. Chacón ve ark. (2025) · Tane sınıflandırmasında kesit düzeyinde ayrım

[**Towards Automated Petrography**](https://proceedings.neurips.cc/paper_files/paper/2025/file/a28e6b629b8c1c724dfec21441ecb49b-Paper-Datasets_and_Benchmarks_Track.pdf) · NeurIPS 38, Datasets and Benchmarks

**Tam metin.** Bildiri kitabı, §3.1–3.2, Şekil 3–4 ve Tablo 2–3, s. 5–8.

LITHOS veri kümesinde 580 ince kesitten 105.802 tane etiketlenmiş. Her tanenin uzun ve kısa eksenlerinin kesiştiği nokta merkez alınarak tek ve çift nikol görüntülerinden 256 × 256 piksellik birer patch çıkarılmış. Böylece aynı tanelere ait toplam 211.604 patch elde edilmiş. Araştırmacılar iki katlı çapraz doğrulamada her kesiti yalnızca bir gruba atamış. Bu sayede aynı kesitteki bütün taneler ve bunların iki farklı optik koşuldaki görüntüleri birlikte tutulmuş.

Her iki görüntüyü kullanan modelin kuvarsı diğer tanelerden ayırma görevinde F1 değeri 0,861. Aynı çalışmadaki 25 sınıflı görevde doğruluk %62,3, makro F1 ise 0,432. Tane düzeyinde rastgele ayrım yapıldığında bu değerlerin ne kadar değişeceği sınanmamış.

**Tezde kullanımı.** 3.5.1 için en yakın örnek. Etiketin taneye verilmesi, verilerin de tane düzeyinde ayrılmasını gerektirmiyor. Ayrıca 3.2'de sabit boyutlu patch kullanımına örnek verilebilir. Eksenlerin kesişim noktasıyla alan ağırlık merkezi her tanede çakışmayabilir.

### 39. Karakaya, Ucar ve Kocer (2026) · Aynı kayaç örneğinin farklı görünümleri

[**Rock Identification with Convolutional Neural Networks: A Case Study**](https://doi.org/10.13168/AGG.2026.0021) · Acta Geodynamica et Geomaterialia 23, 325–335

**Tam metin.** [Yayınevi PDF'si, §2.2, Şekil 2 ve iki deneyin sonuçları](https://www.irsm.cas.cz/materialy/acta_content/2026_doi/Karakaya_AGG_2026_0021.pdf).

Tüf, bazalt ve granit örnekleri farklı açılardan fotoğraflanmış. Her fiziksel örneğin bütün fotoğrafları kırpma ve veri artırma işlemlerinden önce aynı kümeye atanmış. İlk deneyde örtüşen 224 × 224 piksellik parçalar, ikincisinde ise kayaç örneğinin tamamını gösteren görüntüler kullanılmış. Yazarların bildirdiği makro F1 değerleri sırasıyla 0,914 ve 0,928. İki deneyde de örnek düzeyinde ayrım yapılmış.

**Tezde kullanımı.** Aynı örnekten türetilen görüntülerin nasıl bir arada tutulabileceğini gösteriyor. Çalışma el örneklerine ait. Yazarlar doğrulama ve test kümelerinde de ayrı ayrı veri artırma uyguladıklarını belirtiyor. Sonuçlar üzerinden örnek düzeyinde ayrımın etkisi hesaplanamaz.

### 40. Scharf, Daggitt ve Kirkland (2026) · Jeolojik örnek sayısı ile ölçüm sayısı

[**Hierarchically structured data can undermine machine learning results in geoscience**](https://doi.org/10.1016/j.epsl.2026.120250) · Earth and Planetary Science Letters 692, 120250

**Kısmi erişim.** Yayınevinin sunduğu özet, giriş ve literatür taraması ile tartışmanın erişilebilen bölümleri. Benzetimlerin ve örnek uygulamaların sonuç tabloları doğrulanamadı.

Yazarlar aynı kayaç örneğinden alınan çok sayıda mineral ölçümünü ele alıyor. Amaç yeni bir kayaç örneği için tahminde bulunmaksa, aynı kayaca ait ölçümlerin eğitim ve test kümelerine dağılması modelin o örneğe özgü özelliklerden yararlanmasına olanak tanıyor. Bu nedenle toplam ölçüm sayısıyla birlikte ölçümlerin kaç ayrı jeolojik örnekten geldiğinin de bildirilmesini öneriyorlar.

**Tezde kullanımı.** Tane, mikrograf ve kayaç örneği sayılarının neden birlikte verilmesi gerektiğini açıklıyor. Buradaki hiyerarşi gözlemlerin ortak kaynağından doğuyor. 3.3'teki hiyerarşi ise sınıflar arasındaki ilişkiye dayanıyor. Özette geçen başarım farkı petrografik görüntülere aktarılmamalı.

### 41. Roberts ve ark. (2017) · Grupların tahmin amacına göre belirlenmesi

[**Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure**](https://doi.org/10.1111/ecog.02881) · Ecography 40, 913–929

**Tam metin.** [Tablo 1, Kutu 2 ve gruplama ile ekstrapolasyonun ilişkisini ele alan bölüm](https://uni-freiburg.de/enr-biometry/wp-content/uploads/sites/386/Roberts_et_al-2017-Ecography.pdf).

Aynı hayvanın farklı zamanlardaki hareketlerinden yararlanarak yaşam alanı tercihlerini inceleyen örnekte araştırmacılar, yeni bireylere ilişkin tahminleri sınamak için bir bireyin bütün gözlemlerini birlikte ayırıyor. Gruplar arasında çevresel koşullar da değişiyorsa model eğitimde karşılaşmadığı koşullarda tahmin yapmak zorunda kalabiliyor. Böyle bir sınamanın uygunluğu modelin nerede kullanılacağına bağlı.

**Tezde kullanımı.** Bir kesiti dışarıda bırakınca sınıf dağılımı, doku veya görüntü çözünürlüğü de değişebilir. Başarımdaki olası bir düşüşü yalnızca eğitim ve test örnekleri arasındaki benzerliğin azalmasına bağlamamak gerekir.

### 42. Kapoor ve Narayanan (2023) · Veri sızıntısı ve araştırma sorusu

[**Leakage and the reproducibility crisis in machine-learning-based science**](https://doi.org/10.1016/j.patter.2023.100804) · Patterns 4, 100804

**Tam metin, yazar sürümü.** [Veri sızıntısı türleri, özellikle L1 ve L3.2, s. 5–6](https://arxiv.org/pdf/2207.07048#page=5).

Yazarlar test verisindeki bilgilerin eğitimde kullanılmasını ve eğitim ile test gözlemleri arasındaki bağımlılığı ayrı başlıklarda ele alıyor. İkinci durumda, gözlemler arasındaki ilişkinin modelin kullanılacağı koşullarda da bulunup bulunmadığı önem taşıyor.

**Tezde kullanımı.** Aynı mikrograftan gelen farklı tanelerin iki kümeye dağılması, aynı tanenin hem eğitimde hem testte kullanıldığını göstermez. Ancak amaç yeni kesitlerdeki başarımı kestirmekse ortak görüntü kaynağı nedeniyle sonuçlar iyimser olabilir. Bu etkinin büyüklüğü tezde ölçülmedi.

### 43. Tampu, Eklund ve Haj-Hosseini (2022) · Aynı görüntü koleksiyonunda iki ayrım yöntemi

[**Inflation of test accuracy due to data leakage in deep learning-based classification of OCT images**](https://pmc.ncbi.nlm.nih.gov/articles/PMC9500039/) · Scientific Data 9, 580

**Tam metin.** Veri ayırma yöntemleri, Tablo 2 ve Srinivasan veri kümesinin açıklaması.

Optik koherens tomografisinde aynı hacmin ardışık kesitleri birbirine çok benzeyebilir. Araştırmacılar üç veri kümesinde görüntüleri tek tek ayırmakla aynı hacme veya kişiye ait görüntüleri birlikte tutmanın sonuçlarını karşılaştırmış. On kez tekrarlanan beş katlı çapraz doğrulamada LightOCT modelinin Srinivasan veri kümesindeki ortalama doğruluğu görüntü düzeyinde ayrımda %89,9, grup düzeyinde ayrımda %60,3. AIIMS veri kümesinde aynı iki değer %97,8 ve %93,5.

**Tezde kullanımı.** İki ayrım yönteminin aynı veri üzerinde karşılaştırıldığı bir deney gerektiğinde başvurulabilir. Ardışık tomografi kesitleriyle bir mikrograftaki ayrı taneler arasında aynı ölçüde benzerlik varsayılamaz. Bu sayılar tezde beklenebilecek bir başarım kaybına dayanak oluşturmaz.

### 44. Cawley ve Talbot (2010) · Model seçimi sırasında aşırı öğrenme

[**On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation**](https://www.jmlr.org/papers/volume11/cawley10a/cawley10a.pdf) · Journal of Machine Learning Research 11, 2079–2107

**Tam metin.** Özellikle Şekil 2 ve açıklaması, s. 2085–2086.

Araştırmacılar veri üretme sürecini bildikleri bir benzetimde her biri 64 gözlemden oluşan 1.000 veri kümesi üretmiş. Hiperparametreler dört katlı çapraz doğrulamada ortalama karesel hatayı azaltacak biçimde seçilmiş. Arama ilerledikçe çapraz doğrulama hatası azalırken beklenen test hatası önce azalmış, yaklaşık 30–40 adımdan sonra yeniden artmaya başlamış. Böylece model seçiminin de eldeki örnekleme özgü rastlantısal farklılıklardan etkilenebildiğini göstermişler.

**Tezde kullanımı.** Bir kümenin değerlendirmedeki rolünü, o kümedeki sonuçlara bakılarak hangi kararların alındığı belirler. Geliştirme deneylerinde tercih edilen yöntemlerin başarımını yorumlarken bu sonuçların seçimi de yönlendirdiği belirtilmeli. Benzetimdeki adım sayısı başka çalışmalar için bir sınır oluşturmaz.

### 45. Nadeau ve Bengio (2003) · Aynı veriyi yeniden ayırarak yapılan karşılaştırmalar

[**Inference for the Generalization Error**](https://doi.org/10.1023/A:1024068626366) · Machine Learning 52, 239–281 · `nadeau2003inference`

**Tam metin, yazar sürümü.** [Tekrarlı eğitim ve test ayrımlarında varyansın incelendiği bölümler ve sonuç](https://www.iro.umontreal.ca/~lisa/pointeurs/nadeau_MLJ1597.pdf).

Aynı veri kümesi defalarca rastgele ayrıldığında farklı denemelerin eğitim ve test kümeleri kısmen örtüşebilir. Yazarlar iki yöntemin hata farkını incelerken eğitim örneklerinin seçimiyle ortaya çıkan değişkenliği de hesaba katıyor. Denemeler arasındaki ilişki göz ardı edildiğinde ortalama hata farkının varyansı olduğundan küçük kestirilebiliyor.

**Tezde kullanımı.** Aynı veri ayrımında iki modeli karşılaştırmak, her iki modelin de aynı taneler üzerinde sınanmasını sağlar. Bu eşleştirme farklı ayrımlardan elde edilen farkları birbirinden bağımsız kılmaz. Makalede ele alınan düzeltilmiş t testi, tezde kullanılan Wilcoxon işaretli sıralar testinden farklıdır. Çalışma, tezdeki p değerleri için sayısal bir düzeltme vermiyor.

## 3.5 için yazım kararı

**3.5.1 · Eğitim ve test kümelerinin ayrılması.** Chacón ve arkadaşlarının çalışmasıyla başlanabilir. Aynı tanenin iki görüntüsü, bir kesitteki farklı taneler ve farklı kesitlerdeki taneler arasındaki ilişki bu tek örnek üzerinden anlatılabilir. Ardından Roberts ve arkadaşlarına dayanarak hangi gözlemlerin bir arada tutulacağı, modelin kullanım amacıyla ilişkilendirilebilir. Veri sızıntısını tanımlamak gerekirse Kapoor ve Narayanan yeterli. Model seçiminde kullanılan sonuçların neden ayrıca değerlendirilmesi gerektiğine Cawley ve Talbot üzerinden kısaca değinilebilir.

**3.5.2 · Farklı kuyularda ve görüntüleme koşullarında başarım.** Basso ve arkadaşlarının aynı modeli önce iç doğrulamada, sonra başka bir kuyuda sınaması ana örnek olmalı. Beş fasiyesli sınıflamada MobileNet V3 Large için makro F1'in 0,795'ten 0,615'e düşmesi, aynı formasyon içinde bile başarımın değişebildiğini gösteriyor. Pires de Lima ve arkadaşlarının çalışmasıyla jeolojik birimin yanı sıra kesit hazırlama koşullarının da değişebildiği açıklanabilir. Faria'nın özetindeki doğruluk oranını veya başka alanlardan sayısal sonuçları eklemeye gerek yok.

**4. ve 5. bölümlerle bağlantı.** [Yöntemdeki veri ayrımları](bolumler/malzeme_yontem.tex) ile [bulgular ve sınırlılıklar](bolumler/bulgular_tartisma.tex) birlikte okunduğunda üç nokta öne çıkıyor.

- **Bir ayrım içinde.** 2.642 tane, aynı jeolojik birimden alınan dokuz karbonat örneğine ait 18 mikrograftan geliyor. Her tane yalnızca bir kümeye atanıyor. Aynı mikrografın başka taneleri eğitimde bulunabildiğinden sonuçlar bu görüntü koleksiyonu içinde eğitim dışında kalan tanelerin tanınmasına ilişkin. Yeni bir kesitteki başarım veya ortak görüntü kaynağının etkisi ayrıca ölçülmemiş.
- **Model seçimi sırasında.** Geliştirme aşamasındaki on ayrımın test sonuçları yöntem seçimini yönlendirmiş. Nihai on ayrım bu seçimde kullanılmamış. Ancak iki aşamada da aynı 2.642 tane yeniden ayrılmış. Dolayısıyla nihai değerlendirme için yeni ayrımlar oluşturulmuş olsa da geliştirme boyunca hiç kullanılmamış ayrı bir örnek koleksiyonu yok.
- **Ayrımlar arasında.** Nihai değerlendirmede kırık ooidlere ait 60 tahmin 26 farklı taneden geliyor. Bu sayılar, aynı tanenin farklı eğitimlerden sonra nasıl sınıflandırıldığını incelemeye olanak veriyor. On ayrımın sonuçları on bağımsız saha çalışması gibi yorumlanamaz. Ayrımlar arasındaki standart sapma, yeni kesitlerde beklenen değişkenliği göstermiyor. İstatistiksel ayrıntılar 4. ve 5. bölümlerde kalabilir.

3. bölümde bu sayıları yeniden vermeye gerek yok. Okurun bölüm sonunda bir çalışmadaki başarımın hangi örnekler için geçerli olduğunu ve başka bir çalışmadaki değerle hangi koşullarda karşılaştırılabileceğini anlayabilmesi yeterli.
