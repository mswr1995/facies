# Tez üzerinde çalışırken

Bu dizin Kocaeli Üniversitesi Fen Bilimleri Enstitüsü yüksek lisans tezine aittir. Yazım ilkeleri bu dosyada, kapsam ve açık kararlar [tez planında](TEZ_PLANI.md), deney kayıtlarının konumları [envanterde](DENEY_ENVANTERI.md) yer alır. Eski makale talimatları, asistan bellekleri ve taslaklar bu dosyaların yerini tutmaz. Kullanıcının güncel kararlarını esas al.

## Yazım

- Doğrudan Türkçe yaz. Önce bölümün ne anlatacağını kendi sözcüklerinle belirle. Makalelerden gerekli olguları, kaynakları ve sayıları kontrol et. İngilizce cümleleri veya paragraf sırasını izleme. İngilizce örnek taslağı çeviri metni olarak kullanma.
- Okurun petrografi ve makine öğrenmesinin ikisinde birden uzman olduğunu varsayma. Bir yöntemi anlatırken önce neyi ayırt ettiğini ve neden seçildiğini açıkla. Denklemi ve uygulama ayrıntılarını bu açıklamayla ilişkilendir.
- Her paragraf bir düşünceyi geliştirsin. İçindekiler listesini yineleyen girişleri, deney günlüğü anlatımını ve art arda gelen “elde edilmiştir”, “sunulmaktadır” kalıplarını ayıkla. Akademik üslubu koru.
- Yerleşik Türkçe ifadeleri kullan. Öznitelik çıkarıcı, sınıflandırıcı, ikili sınıflandırma, tek nikol (PPL), etiketleme, eşik ve sınıf dengesizliği bu metinde anlaşılır karşılıklardır. Karar için “aşama”, eğitim planı için “evre” kullan.
- Anlamı daha açık olan yerleşik İngilizce terimleri koru. Patch, batch, epoch, focal loss, oversampling, recall, precision ve balanced accuracy (BA) bunlara örnektir. Gerekli terimi ilk kullanımda açıkla. Aynı kavramı metinde, şekilde ve tabloda aynı adla an. Toplu sözcük değişimiyle yetinme, Türkçe ekleri ve cümle yapısını kontrol et.

## Kapsam ve kanıt

- Bir deneyin metne girmesi için hangi karşılaştırmayı, yöntem seçimini veya hata yorumunu açıklığa kavuşturduğunu belirle. Katkısı yoksa kayıtları depoda kalabilir. Ekler de seçicidir. Ana iddiayı sınırlayan veya onunla çelişen bulguları koru.
- Tablodaki her satırı anlatma. Önemli farkı, hangi koşullarda ve hangi modele göre gözlendiğini açıkla. Birden fazla bileşen değiştiyse farkı tek bileşene bağlama. Anlamlı fark bulunmaması eşdeğerlik göstermez.
- Bir sayı uyuşmuyorsa veri kümesini, split'i, model ayarlarını, TTA kullanımını ve ölçütü karşılaştır. Yayın tarihine göre seçim yapma. Betik varsayımlarını gerçekleşmiş eğitim ayarları gibi sunma. Doğrulanamayan sonucu kesinleştirme.
- Türkçe metinde ondalık virgül ve %80,3 biçimini kullan. İki oran arasındaki mutlak farkı yüzde puanla ver. Tek eğitim sonucunu, split ortalamasını ve birleştirilmiş tahmin sayılarını ayırt et.

## Düzenleme

İstenen kapsamda çalış. İnceleme istendiğinde bulguları bildir. Düzenlemeden önce güncel dosyayı ve komşu bölümleri oku, yazarın düzeltmelerini koru. Tez önce yerel Git deposunda hazırlanır.

Değişiklikten sonra bölümü baştan sona oku. Başlıkları, şekil ve tablo açıklamalarını, atıfları ve ekleri metinle karşılaştır. Üretilen tablolarda kalıcı düzeltmeyi ilgili üretim betiğine de uygula (Bölüm 5 için `../scripts/thesis_ch5.py`). TeX değiştiğinde `Thesis/` içinde `tectonic -C --keep-logs tez.tex` ile derle ve etkilenen sayfaları kontrol et.
