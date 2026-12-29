# Karbonat tanelerinin sınıflandırılması — tez planı

**Durum.** Bölüm 4, Bölüm 5.3–5.4 ve Ek-B ilk taslak aşamasında. Diğer bölümlerde çoğunlukla başlıklar var. Aşağıdaki plan bir sonraki düzenlemeye yön verir. Mevcut TeX dosyalarının başlıkları ve kapsamı henüz bu plana uyarlanmadı.

**Danışmanlar** Alev Mutlu ve Arnaud Gallois. UBMK bildirisi yayımlandı (`muradi2026ubmk`). IEEE Access R1 değerlendirmede. Ön çalışma yayımlanmadı.

## Araştırmanın kapsamı

Ana çalışmada, uzman tarafından sınırları çizilmiş karbonat tanelerinin görüntüleri sınıflandırılır. Veri seti dokuz örneğe ait 18 mikrograftan ve dört sınıfa ayrılmış 2.642 taneden oluşur. Ana deneylerde tanelerin otomatik olarak bulunması veya ince kesitteki tane sayısının tahmin edilmesi değerlendirilmez.

1. Peloid, ooid, intraklast ve kırık ooidler ne ölçüde doğru tanınabiliyor? Özellikle seyrek sınıflara atanan tahminler ne kadar güvenilir?
2. Tane görüntüsünün hazırlanması, eğitim yöntemi ve sınıflandırıcının yapısı sonuçları nasıl etkiliyor?
3. Hangi tane türleri birbiriyle karıştırılıyor? Hatalar hangi karar aşamalarında ortaya çıkıyor ve görüntü özellikleriyle nasıl bir ilişki gösteriyor?

## Bölümlerin işlevi

**1. Giriş.** Petrografide tane tanımlamanın önemini ve bu çalışmanın ele aldığı güçlüğü açıkla. Amacı, kapsamı, araştırma sorularını ve bulguların desteklediği katkıları belirt.

**2. Genel Bilgiler.** Tane türlerini, iç yapıyı ve diyajenezin görünüme etkisini örneklerle açıkla. Yöntemi ve sonuçları anlamak için gereken makine öğrenmesi kavramlarını tanıt. Ayrıntı düzeyini ana çalışmadaki kullanıma göre belirle.

**3. Literatür Taraması.** Otomatik petrografi çalışmalarını sınıflandırılan birim, veri kaynağı, sınıf dağılımı ve değerlendirme biçimi bakımından karşılaştır. Hiyerarşik sınıflandırma ve sınıf dengesizliği literatürünü bu bağlamda değerlendir. Araştırma boşluğunu incelenen çalışmalara dayandır.

**4. Malzeme ve Yöntem.** Örneklerden model girdisine, ardından sınıflandırma ve değerlendirmeye geç. Aşağıdaki gruplar içeriği gösterir. Her madde için ayrı başlık açmak gerekmez.

- Jeolojik konum, mikrograflar, uzman etiketleri, sınıf dağılımı ve maskeleme. Sabit pencereyle alınan centroid patch ile tanenin tamamını içeren whole-grain patch arasındaki fark.
- Kısa ön çalışma ve ana deneylerden ayrılan yönleri. CNN deneylerinde verinin nasıl ayrıldığı, model seçimi ve nihai değerlendirme.
- Ortak ResNet-18 öznitelik çıkarıcısı, flat model ve üç aşamalı hiyerarşik model. Karar sırasının petrografik gerekçesi, eğitimde gerçek etiketlerin kayıp hesabındaki rolü ve tahmin sırasında kararların nasıl verildiği.
- Sınıf ağırlıkları, focal loss, oversampling, curriculum ve birlikte eğitim. Karar eşikleri, TTA ve karşılaştırma için gerekli uygulama ayrıntıları. SMOTE için tabloda yer alan karşılaştırmayı açıklayacak kadar bilgi.
- Başarım ölçütleri, istatistiksel karşılaştırmalar ve hata analizi. Grad-CAM kullanılırsa incelenen görüntüleri ve yöntemin yorum sınırlarını belirt.

**5. Bulgular ve Tartışma.** Karşılaştırmaların ne gösterdiğini ve hangi soruları açık bıraktığını ele al.

| Mevcut bölüm | Odak |
|---|---|
| 5.1 Ön çalışma | SAM ve XGBoost ile karşılaşılan güçlükler. Farklı değerlendirme birimleri nedeniyle CNN sonuçlarıyla doğrudan sıralama yapılmaz. |
| 5.2 İlk CNN deneyleri | Seçilmiş UBMK karşılaştırmaları ve test kümesinde yalnızca altı kırık ooid bulunmasının sonuçların yorumuna etkisi. |
| 5.3 Yöntemlerin karşılaştırılması | Aynı koşullardaki modelleri karşılaştır. Sınıf ağırlıklarını, örneklemeyi, eğitim planını, eşikleri ve patch seçimini nihai yapılandırmayla ilişkilendir. |
| 5.4 Nihai değerlendirme | Önceden belirlenen ana karşılaştırma, diğer referans modeller, sınıf bazında recall ve precision, kırık ooid sonuçlarının değişkenliği. |
| 5.5 Hata analizi | Peloid–intraklast karışıklığı, karar aşamaları, çözünürlük ve tane boyutu. Toplam hata dağılımı ile seyrek sınıflardaki hata örüntülerini ayrı incele. |
| 5.6 Tartışma | Araştırma sorularını bulgular ve literatür ışığında yanıtla. Hiyerarşinin sınıflandırma başarımına ve hataların incelenmesine katkılarını ayrı değerlendir. |
| 5.7 Sınırlılıklar | Tek formasyon, tek uzman, hazır tane sınırları, 29 kırık ooid, görüntüleme koşulları ve aynı mikrograftan gelen tanelerin farklı kümelerde yer alabilmesi. |

**6. Sonuçlar ve Öneriler.** Araştırma sorularına kısa yanıtlar ver. Önerileri çalışmada saptanan sınırlılıklardan hareketle geliştir.

## İçerik seçimi

- İlk deneylerden yalnızca ana karşılaştırmaların anlaşılmasına katkı sağlayanları seç. EfficientNet, güçlü veri artırma, elle belirlenen ağırlıklar, SupCon, meta-ensemble ve yedi sınıflı genişletme mevcut planın dışında. Bu kayıtlar depoda korunur.
- Karar aşamalarındaki hatalar doğrudan karışıklık matrisinden açıklanabiliyorsa hybrid gate deneyine gerek yok. Ayrı bir soruyu yanıtlamak için kullanılırsa ilk gözlemle birlikte 010–019 numaralı split'lerdeki tekrarın sonucunu da ver.
- Eklerde gerekli hiperparametrelere, ayrıntılı sonuçlara ve yararlı görsel örneklere yer verilebilir. Yan deneyler için zorunlu bir ek veya sayfa hedefi yok.

## Kaynaklar ve kontrol noktaları

- [Deney envanteri](DENEY_ENVANTERI.md) kayıtları bulmaya yarar. Ön çalışmada `../faciesnet/` içindeki kayıtları kontrol et. Eşiklerin seçildiği doğrulama kümesi ile başarımın ölçüldüğü test kümesini ayır. %80,9 değerinin hangi modele ve değerlendirmeye ait olduğu doğrulanmadan kesin sayı verme.
- Seed-42 üzerindeki ilk deneyler için `../ubmk-paper/ubmk.tex` ve `../results/thesis/phase_b_seed42.json` dosyalarına bak. UBMK ayrıca tekrarlı sonuçlar içerir. Bildirideki yedi sınıftan alınmış macro-F1 değerlerini ve 546 tanelik matrisi dört sınıflı deneyde kullanma.
- Geliştirme ve nihai sonuçlar için `../results/r1/` ve `../MusawerIeeeAccess_R1/` kaynaklarını karşılaştır. Seed 000–009 ile oluşturulan on development split'i yöntem seçimi, 020–029 ile oluşturulan on final split ise nihai değerlendirme içindir. Aynı veri seti yeniden bölündüğünden test kümeleri örtüşebilir. Bunlar bağımsız dış doğrulama verileri değildir.
- Geliştirme karşılaştırmalarında çoklu test düzeltmesi yapılmadı. Nihai değerlendirmede ana karşılaştırma seçilen model ile UBMK yapılandırması arasındadır. İki flat modelle karşılaştırmalar ikincildir. Ayrıntılar [deney ön kaydında](../results/r1/e9/PREREGISTRATION.md) yer alır.

## Çalışma sırası

Önce 4. bölüm ve yazılmış bulgular gözden geçirilecek. Ardından 5. bölüm tamamlanacak. Genel bilgiler ve literatür taramasından sonra giriş ve sonuçlar yazılacak. Türkçe başlık, özetler, ön ve son kısımlar, ekler, kaynakça, görsel kullanım izinleri ve KOÜ biçim kontrolü son aşamada ele alınacak.
