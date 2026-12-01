# KOÜ FBE Yüksek Lisans Tezi – LaTeX Şablonu (örnek tezle birlikte)

Kocaeli Üniversitesi Fen Bilimleri Enstitüsü **Tez Yazım Kılavuzu** kurallarına göre hazırlanmış
LaTeX şablonudur. Şablon, tamamlanmış bir yüksek lisans tezi üzerinde gösterilmektedir:

> (Sample thesis removed; skeleton only.)

Derlenmiş çıktı `ornek_cikti_tez.pdf` dosyasındadır. Kendi tezinizi yazmak için bölüm dosyalarının
içeriğini silip kendi metninizi yazmanız yeterlidir; biçim kuralları `kouftez.cls` içinde
tanımlıdır ve değiştirilmesi gerekmez.

## Gereksinimler

- **XeLaTeX** (TeX Live, MiKTeX veya Overleaf) ve **biber**. pdfLaTeX ile derlenmez.
- Alternatif olarak tek dosyalık [Tectonic](https://tectonic-typesetting.github.io) derleyicisi
  (paketleri kendisi indirir).

## Derleme

**Overleaf:** Klasörün tamamını ZIP olarak *New Project → Upload Project* ile yükleyin.
*Menu → Compiler → XeLaTeX* seçili olmalıdır (`latexmkrc` dosyası bunu otomatik ayarlar).
Ana dosya `tez.tex`'tir.

**Bilgisayarda:**

```
latexmk -xelatex tez.tex        # TeX Live / MiKTeX
tectonic -X compile tez.tex     # Tectonic
```

## Yazı tipleri

Kılavuz Times New Roman yazı tipini istemektedir. Bu yazı tipi lisanslı olduğu için pakete
**eklenmemiştir**. Şablon sırasıyla şunları dener:

1. `fonts/` klasöründeki `times.ttf`, `timesbd.ttf`, `timesi.ttf`, `timesbi.ttf` dosyaları
   (Windows'ta `C:\Windows\Fonts` klasöründen kopyalanabilir; Overleaf'te bu klasöre yükleyin),
2. bilgisayarda kurulu Times New Roman,
3. ikisi de yoksa aynı ölçülere sahip TeX Gyre Termes (sayfa düzeni değişmez).

Denklemler için isteğe bağlı olarak `cambria.ttc` dosyası da `fonts/` klasörüne konulabilir.
Ayrıntılar `fonts/OKUBENI.txt` dosyasındadır.

## Dosya yapısı

| Dosya / klasör | İçerik |
|---|---|
| `tez.tex` | Tez bilgileri (başlık, yazar, anabilim dalı, yıl), jüri, bölüm sırası |
| `kouftez.cls` | Kılavuzdaki tüm biçim kuralları (kenar boşlukları, başlıklar, dizinler, kaynakça) |
| `onkisim/` | Önsöz ve teşekkür, simgeler ve kısaltmalar, özet, abstract |
| `bolumler/` | Giriş, Genel Bilgiler, Literatür Taraması, …, Sonuçlar ve Öneriler |
| `ekler/` | Ekler (Ek-A …) |
| `sonkisim/` | Özgeçmiş |
| `kaynaklar.bib` | Kaynaklar; kılavuzdaki kaynak türlerine örnek girdiler de içerir (atıf yapılmayan girdiler listede görünmez) |
| `sekiller/` | Şekil dosyaları (PDF/PNG/JPG) ve TikZ ile çizilen şekiller (`.tex`) |
| `ornek_cikti_tez.pdf` | Bu dosyalardan elde edilen PDF |

## Sık kullanılan komutlar

| Ne | Nasıl |
|---|---|
| Birinci derece başlık | `\chapter{GİRİŞ}` → "1. GİRİŞ", yeni sayfada başlar |
| Alt başlıklar | `\section{}`, `\subsection{}`, `\subsubsection{}` (kılavuza göre en fazla 4. derece) |
| Şekil | `\begin{figure}` … `\includegraphics{}` … `\caption{Açıklama}` (açıklamanın sonuna nokta konmaz) |
| Tablo | `\begin{table}` `\caption{}` + `tabular` ile `\toprule`, `\midrule`, `\bottomrule` |
| Tablo notu | `\vspace{4bp}\raggedright\tablonotu{...}` (tablonun altında, 4 punto küçük) |
| Denklem | `\begin{equation} … \label{eq:x}\end{equation}`; atıf: `\denklemref{eq:x}` → "Denklem (2.1)" |
| Atıf | `\parencite{x}` → (Öztürk, 2003); `\textcite{x}` → Öztürk (2003) |
| Simge / kısaltma | `\simge{$d$}{Açıklama}`; kısaltmalar başlığı: `\kisaltmalar` |
| Ek | `\ekbasligi{Başlık}` → "Ek-A Başlık" (şekiller A.1, A.2 …) |
| Etik beyan kutuları | `\etikbeyan{1}{}{}` (0 = işaretsiz, 1 = destek yok, 2 = destek var: `\etikbeyan{2}{Kurum}{Proje no}`) |
| Yayımlama kutuları | `\yayimlamahaklari{3}` (1 = 2 yıl erteleme, 2 = 6 ay erteleme, 3 = gizlilik kararı yok) |
| Jüri | `\juri{Unvan Ad SOYAD}{Görevi, Kurumu}` (her üye için bir satır; 3 veya 5 jüri) |
| Kişisel yayınlar | `\kisiselkaynaklar{anahtar1,anahtar2}` ve `\bibyazarsoyadi{Soyadınız}` |

## Enstitü kapak ve onay formları

Enstitünün Adobe Reader ile doldurulan kapak ve onay formları kullanılacaksa, doldurulan formları
PDF olarak yazdırıp `onkisim/enstitu_kapak.pdf` ve `onkisim/enstitu_onay.pdf` adıyla kaydedin.
Bu dosyalar varsa tez bunları kullanır; yoksa `tez.tex`'teki bilgilerle aynı düzende kapak ve
onay sayfası üretir.

## Notlar

- Kaynaklar listesinde yalnızca metinde atıf yapılan kaynaklar yer alır.
- Heceleme (satır sonunda tire ile bölme) kılavuz gereği kapalıdır.
- Tez başlığı ve özetler YÖK Ulusal Tez Merkezi'ne yükleneceği için bu alanlarda formül, italik
  ve özel simge kullanılmamalıdır.
- İtalik yazı yalnızca teknik terimler ve yabancı sözcükler için kullanılmalıdır (Kılavuz 3.2).
