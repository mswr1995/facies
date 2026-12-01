%% =====================================================================
%%  kouftez.cls
%%  Kocaeli Universitesi Fen Bilimleri Enstitusu - Yuksek Lisans Tez Sinifi
%%  Kaynak: FBE Tez Yazim Kilavuzu (2024 revize, tykrevize1)
%%  Word sablonu (template.docx) ile ayni olculere gore hazirlanmistir.
%%
%%  DERLEYICI: XeLaTeX (Overleaf: Menu > Compiler > XeLaTeX)
%%  KAYNAKCA : biblatex + biber (Overleaf'te otomatik calisir)
%%
%%  Bu dosyayi degistirmeniz gerekmez; tez bilgileri tez.tex icinde girilir.
%% =====================================================================
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{kouftez}[2026/11/09 v1.0 KOU FBE tez sinifi (2024 revize kilavuz)]

\LoadClass[12pt,a4paper,oneside,openany]{report}

\RequirePackage{iftex}
\RequirePackage{etoolbox}
\ifPDFTeX
  \ClassError{kouftez}{Bu sinif XeLaTeX ile derlenmelidir}%
    {Overleaf: Menu > Compiler > XeLaTeX secin.}
\fi

%% ---------------------------------------------------------------------
%%  Sayfa duzeni: A4, tum kenarlar 3 cm (Kilavuz 3.1)
%% ---------------------------------------------------------------------
\RequirePackage[a4paper,top=3cm,bottom=3cm,left=3cm,right=3cm,
  headheight=0bp,headsep=0bp,footskip=39.95bp]{geometry}
% Sayfa numarasi taban cizgisi alt kenardan 45,1 nk (Word sablonu ile ayni)
\setlength{\topskip}{11.22bp}   % ilk satir taban cizgisi: metin alani ustu + 0,935 x 12 nk
\raggedbottom                    % satir/paragraf araliklari esnetilmez (Word gibi)

%% ---------------------------------------------------------------------
%%  Yazi tipi: Times New Roman 12 punto, siyah (Kilavuz 3.2)
%%  Arama sirasi: fonts/ klasoru -> sistemde kurulu -> TeX Gyre Termes (yedek)
%% ---------------------------------------------------------------------
\RequirePackage[fleqn]{amsmath}
\RequirePackage{fontspec}
\RequirePackage{unicode-math}
% Word varsayilaninda harf cifti araligi (kerning) ve bitisik harf (fi, fl) yoktur
\defaultfontfeatures{Ligatures=TeX, RawFeature={-kern}}
\IfFileExists{fonts/times.ttf}{%
  \setmainfont{Times New Roman}[Path=fonts/, UprightFont=times.ttf,
    BoldFont=timesbd.ttf, ItalicFont=timesi.ttf, BoldItalicFont=timesbi.ttf]%
}{%
  \IfFontExistsTF{Times New Roman}{%
    \setmainfont{Times New Roman}%
  }{%
    \setmainfont{texgyretermes}[Extension=.otf, UprightFont=*-regular,
      BoldFont=*-bold, ItalicFont=*-italic, BoldItalicFont=*-bolditalic]%
    \ClassWarningNoLine{kouftez}{Times New Roman bulunamadi; benzeri TeX Gyre
      Termes kullaniliyor. Kilavuza tam uyum icin times.ttf, timesbd.ttf,
      timesi.ttf, timesbi.ttf dosyalarini fonts/ klasorune yukleyin}%
  }%
}
% Denklemler: Cambria Math (varsa) ya da Times benzeri matematik yazi tipi (Kilavuz 3.7)
\IfFileExists{fonts/cambria.ttc}{%
  \setmathfont{cambria.ttc}[Path=fonts/, FontIndex=1]%
}{%
  \IfFontExistsTF{Cambria Math}{\setmathfont{Cambria Math}}{\setmathfont{texgyretermes-math.otf}}%
}
\setlength{\mathindent}{0bp}    % denklemler solda, girintisiz

%% ---------------------------------------------------------------------
%%  Dil: Turkce; heceleme (tire ile bolme) kapali (Kilavuz 3.1)
%% ---------------------------------------------------------------------
\RequirePackage[english,turkish,shorthands=off]{babel}
\AtBeginDocument{%
  \hyphenpenalty=10000 \exhyphenpenalty=10000 \uchyph=0
  \tolerance=2000 \emergencystretch=2.5em}

%% ---------------------------------------------------------------------
%%  Punto ve satir araliklari
%%  Word'de TNR 12: tek satir 13,8 nk, 1,5 satir 20,7 nk (Kilavuz 3.3)
%% ---------------------------------------------------------------------
\newlength{\kou@bls}  \setlength{\kou@bls}{20.7bp}
\renewcommand{\normalsize}{\@setfontsize\normalsize{12bp}{\kou@bls}%
  \abovedisplayskip 12.33bp \abovedisplayshortskip 12.33bp
  \belowdisplayskip 12.18bp \belowdisplayshortskip 12.18bp}
\renewcommand{\small}{\@setfontsize\small{10bp}{11.5bp}}
\renewcommand{\footnotesize}{\@setfontsize\footnotesize{10bp}{11.5bp}%
  \setbox\strutbox\hbox{\vrule\@height9.35bp\@depth2.07bp\@width\z@}}
\renewcommand{\scriptsize}{\@setfontsize\scriptsize{8bp}{9.2bp}}
\renewcommand{\large}{\@setfontsize\large{14bp}{16.1bp}}
\newcommand{\tekaralik}{\setlength{\kou@bls}{13.8bp}\normalsize}
\newcommand{\bucukaralik}{\setlength{\kou@bls}{20.7bp}\normalsize}
\newcommand{\bossatir}{\par\vspace{13.8bp}}   % "1 satir bosluk" (tek aralikli)
\normalsize

\setlength{\parindent}{0bp}     % paragraf girintisi yok (Kilavuz 3.3)
\setlength{\parskip}{12bp}      % metin kisminda paragraftan sonra 12 nk
\clubpenalty=10000 \widowpenalty=10000 \displaywidowpenalty=10000
\hbadness=10000  % hecelemesiz iki yana yaslamada (Word gibi) genisleyen satirlar icin uyari verme
\brokenpenalty=10000

%% ---------------------------------------------------------------------
%%  Sayfa numarasi: alt orta, TNR 12, ayracsiz (Kilavuz 3.5)
%% ---------------------------------------------------------------------
\def\ps@plain{\let\@mkboth\@gobbletwo
  \def\@oddhead{}\def\@evenhead{}%
  \def\@oddfoot{\hfil{\fontsize{12bp}{13.8bp}\selectfont\thepage}\hfil}%
  \let\@evenfoot\@oddfoot}
\pagestyle{plain}

%% ---------------------------------------------------------------------
%%  Basliklar (Kilavuz 3.4): kalin, 12 punto, girintisiz, numara + "." + bosluk
%%  Birinci derece yeni sayfadan baslar; 4. dereceden alt baslik yok
%% ---------------------------------------------------------------------
\RequirePackage[explicit]{titlesec}
\setcounter{secnumdepth}{3}
\setcounter{tocdepth}{3}
\renewcommand{\thesection}{\thechapter.\arabic{section}}
\titleformat{\section}[block]{\bucukaralik\bfseries}{}{0bp}{\thesection.\ #1}
\titleformat{\subsection}[block]{\bucukaralik\bfseries}{}{0bp}{\thesubsection.\ #1}
\titleformat{\subsubsection}[block]{\bucukaralik\bfseries}{}{0bp}{\thesubsubsection.\ #1}
\titlespacing*{\section}{0bp}{0bp}{0bp}
\titlespacing*{\subsection}{0bp}{0bp}{0bp}
\titlespacing*{\subsubsection}{0bp}{0bp}{0bp}

%% ---------------------------------------------------------------------
%%  Numarasiz birinci derece basliklar (on / tamamlayici kisim)
%%  Tek satir aralikli; ardindan gelen metin tek aralikli, paragraflar
%%  arasinda 1 satir bosluk (Word'deki "0/0 nk + bos satir" ile ayni gorunum)
%% ---------------------------------------------------------------------
\newcommand{\kou@onbaslik}[2][\raggedright]{%
  \clearpage
  \phantomsection
  \addcontentsline{toc}{chapter}{#2}%
  {\tekaralik\bfseries #1#2\par}%
  \tekaralik\setlength{\parskip}{13.8bp}}
\newcommand{\numarasizbaslik}[1]{\kou@onbaslik{#1}}
% Birinci derece numarali baslik: yeni sayfanin ilk satiri, 1,5 satir, sonra 12 nk.
% \chapter*{...} numarasiz bas lik verir (icindekilerde yer alir).
\renewcommand{\chapter}{\clearpage\thispagestyle{plain}\global\@topnum\z@
  \@ifstar{\kou@onbaslik}{\kou@chapter}}
\newcommand{\kou@chapter}[2][]{%
  \refstepcounter{chapter}%
  \addcontentsline{toc}{chapter}{\protect\numberline{\thechapter}\if\relax\detokenize{#1}\relax#2\else#1\fi}%
  {\bucukaralik\bfseries\noindent\thechapter.\ #2\par}%
  \nobreak\@afterheading}

%% ---------------------------------------------------------------------
%%  Icindekiler / Sekiller ve Tablolar Dizini (Ek-5, Ek-6, Ek-7)
%%  tek satir, 0/0 nk; sagdan 1,5 cm girinti; noktali; sayfa no saga dayali
%% ---------------------------------------------------------------------
\newcommand{\kou@dots}{\leaders\hbox{.}\hfill}
% #1 sol girinti, #2 metin, #3 sayfa
\newcommand{\kou@tocline}[3]{%
  \par\begingroup
  \tekaralik\setlength{\parskip}{0bp}%
  \leftskip=#1\relax \rightskip=1.5cm plus 1fil\relax
  \parfillskip=-\rightskip \interlinepenalty=10000
  \noindent{#2}\nobreak\hskip3bp\kou@dots\nobreak\hbox{#3}\par
  \endgroup}
\newcommand{\kou@tocnumber}[1]{#1.\ }
\renewcommand{\l@chapter}[2]{{\let\numberline\kou@tocnumber\kou@tocline{0bp}{#1}{#2}}}
\renewcommand{\l@section}[2]{{\let\numberline\kou@tocnumber\kou@tocline{14.2bp}{#1}{#2}}}
\renewcommand{\l@subsection}[2]{{\let\numberline\kou@tocnumber\kou@tocline{36.85bp}{#1}{#2}}}
\renewcommand{\l@subsubsection}[2]{{\let\numberline\kou@tocnumber\kou@tocline{68.05bp}{#1}{#2}}}
% Sekil/Tablo dizini: "Sekil 2.1." 2,5 cm'lik sutunda, aciklama ayni hizada
\newcommand{\kou@lofprefix}{}
\newcommand{\kou@lofnumber}[1]{\hskip-2.5cm\hbox to 2.5cm{\kou@lofprefix #1.\hfil}}
\renewcommand{\l@figure}[2]{{\renewcommand{\kou@lofprefix}{\figurename~}%
  \let\numberline\kou@lofnumber\kou@tocline{2.5cm}{#1}{#2}}}
\renewcommand{\l@table}[2]{{\renewcommand{\kou@lofprefix}{\tablename~}%
  \let\numberline\kou@lofnumber\kou@tocline{2.5cm}{#1}{#2}}}

\newcommand{\icindekiler}{\kou@onbaslik{İÇİNDEKİLER}\vspace{13.8bp}\@starttoc{toc}}
\newcommand{\sekillerdizini}{\kou@onbaslik{ŞEKİLLER DİZİNİ}\vspace{13.8bp}\@starttoc{lof}}
\newcommand{\tablolardizini}{\kou@onbaslik{TABLOLAR DİZİNİ}\vspace{13.8bp}\@starttoc{lot}}

%% ---------------------------------------------------------------------
%%  Sekil ve tablo aciklamalari (Kilavuz 3.6)
%%  "Sekil 2.1. Aciklama": tek satir ise ortali, fazlaysa iki yana yasli,
%%  tek satir aralikli; tablo aciklamasi ustte, sekil aciklamasi altta
%% ---------------------------------------------------------------------
\RequirePackage{graphicx}
\RequirePackage{float}
\RequirePackage{caption}
\RequirePackage{booktabs}
\RequirePackage{array}
\DeclareCaptionLabelFormat{kou}{#1~#2.}
\DeclareCaptionFont{kou}{\fontsize{12bp}{13.8bp}\selectfont
  \setbox\strutbox\hbox{\vrule\@height11.22bp\@depth2.58bp\@width\z@}}
% Aciklama satirlari Word'deki tek aralikli satir kutusuyla ayni: taban ustu 11,22 / alti 2,58 bp
\newcommand{\kou@capstrut}{\rule[-2.58bp]{0bp}{13.8bp}}
\DeclareCaptionTextFormat{kou}{\kou@capstrut#1\kou@capstrut}
\captionsetup{labelformat=kou, labelsep=space, font=kou, textformat=kou,
  justification=justified, singlelinecheck=true, margin=0bp, format=plain}
\captionsetup[figure]{position=bottom, skip=6.85bp}   % sekil alti -> aciklama tabani 18,07 bp (Word sablonu)
\captionsetup[table]{position=top, skip=13.8bp}       % aciklama ile tablo arasi 1 satir
\addto\captionsturkish{\renewcommand{\figurename}{Şekil}\renewcommand{\tablename}{Tablo}}
\floatplacement{figure}{H}      % sekil/tablo metinde ilk anildigi yerde (Word gibi)
\floatplacement{table}{H}
% [H] yerlesimi Word'deki gibi: onceki paragraftan 12 nk sonra baslar,
% sekil aciklamasi / tablodan sonraki paragrafa 1 satir bosluk birakilir.
\renewcommand\float@endH{\@endfloatbox
  \if@flstyle\setbox\@currbox\float@makebox\columnwidth\fi
  \par
  \ifdim\prevdepth>-1000\p@ \vskip\dimexpr21.48bp-\prevdepth\relax\fi
  \nointerlineskip\box\@currbox
  \prevdepth\z@ \vskip-7.68bp\relax}
\setlength{\heavyrulewidth}{0.75bp}  % tum tablo cizgileri esit kalinlikta
\setlength{\lightrulewidth}{0.75bp}
\setlength{\cmidrulewidth}{0.75bp}
\setlength{\aboverulesep}{0bp}  \setlength{\belowrulesep}{0bp}
\setlength{\abovetopsep}{0bp}   \setlength{\belowbottomsep}{0bp}
% Tablo satirlari: 10 punto, hucre ust/alt payi Word ile ayni (satir araligi 14,3 bp)
\renewcommand{\arraystretch}{1.0348}
\setlength{\extrarowheight}{2.38bp}
\setlength{\tabcolsep}{4.25bp}
\renewcommand{\midrule}{\specialrule{\lightrulewidth}{-0.375bp}{-0.375bp}}
\apptocmd{\@floatboxreset}{\lineskip\z@\lineskiplimit\z@\ifdefstring{\@captype}{table}{\small}{}}{}{}
% Tablo alti not (metinden 4 punto kucuk)
\newcommand{\tablonotu}[1]{\par{\fontsize{8bp}{9.2bp}\selectfont #1\par}}

%% ---------------------------------------------------------------------
%%  Denklemler (Kilavuz 3.7): solda girintisiz, numara (2.1) en sagda,
%%  once/sonra 12 nk; metinde "Denklem (2.1)" seklinde atif
%% ---------------------------------------------------------------------
\newcommand{\denklemref}[1]{Denklem~\eqref{#1}}

%% ---------------------------------------------------------------------
%%  Alinti (Kilavuz 3.8): 10 punto, tek satir, sag/sol 1,5 cm,
%%  onceki paragraftan 12 nk, sonraki paragrafa 18 nk
%% ---------------------------------------------------------------------
\newenvironment{alinti}{%
  \par\vspace{19.33bp}\begingroup
  \small\setlength{\parskip}{0bp}\leftskip=1.5cm \rightskip=1.5cm\relax
  \noindent\ignorespaces}{%
  \par\endgroup\vspace{-1.33bp}}

%% ---------------------------------------------------------------------
%%  Dipnot (Kilavuz 3.9): 10 punto, tek satir, iki yana yasli,
%%  her sayfada 1'den baslar, kaynak gostermede kullanilmaz
%% ---------------------------------------------------------------------
\RequirePackage[perpage,bottom]{footmisc}
% Dipnot isareti: metinde 8 punto (3,96 bp yukarida), dipnotta 6,5 punto (3,48 bp yukarida)
\renewcommand{\@makefnmark}{\hbox{\raisebox{3.96bp}{\fontsize{8bp}{8bp}\selectfont\@thefnmark}}}
\renewcommand{\@makefntext}[1]{\noindent
  \hbox{\raisebox{3.48bp}{\fontsize{6.5bp}{6.5bp}\selectfont\@thefnmark}}\ #1}
\setlength{\footnotesep}{9.2bp}
\setlength{\skip\footins}{24bp plus 0bp}
\setlength{\maxdepth}{0bp}  % son dipnot satiri Word'deki gibi alt sinirin 2,07 bp ustunde

%% ---------------------------------------------------------------------
%%  Maddeleme (Ek-11f): girintisiz "- ", maddeler arasi bosluk yok
%% ---------------------------------------------------------------------
\RequirePackage{enumitem}
\setlist{nosep}
\setlist[itemize,1]{label={-}, leftmargin=0bp, labelindent=0bp, labelwidth=4bp,
  labelsep=3bp, itemindent=*, align=left, topsep=0bp, partopsep=0bp}
\setlist[enumerate,1]{leftmargin=0bp, labelindent=0bp, itemindent=*, labelsep=3bp,
  align=left, topsep=0bp, partopsep=0bp}

%% ---------------------------------------------------------------------
%%  Simgeler ve kisaltmalar (Ek-8): aciklama simgeden en fazla 2 cm
%% ---------------------------------------------------------------------
\newenvironment{simgeler}{\par\vspace{13.8bp}\begingroup\tekaralik\setlength{\parskip}{0bp}\raggedright}%
  {\par\endgroup}
\newcommand{\simge}[2]{\par\noindent\hangindent=63bp\hangafter=1
  \makebox[2cm][l]{#1}:\ #2\par}
\newcommand{\kisaltmalar}{\par\vspace{24bp}{\bfseries Kısaltmalar\par}\vspace{12bp}}

%% ---------------------------------------------------------------------
%%  Tez bilgileri (tez.tex icinde doldurulur)
%% ---------------------------------------------------------------------
\newcommand{\anabilimdali}[1]{\gdef\kou@abd{#1}}       \anabilimdali{ANABİLİM DALI ADI}
\newcommand{\tezturu}[1]{\gdef\kou@tur{#1}}            \tezturu{YÜKSEK LİSANS TEZİ}
\newcommand{\tezbasligi}[1]{\gdef\kou@baslik{#1}}      \tezbasligi{TEZ BAŞLIĞI}
\newcommand{\onaybasligi}[1]{\gdef\kou@onaybaslik{#1}} \let\kou@onaybaslik\relax
\newcommand{\tezbasligien}[1]{\gdef\kou@baslikEN{#1}}  \tezbasligien{THESIS TITLE}
\newcommand{\yazar}[1]{\gdef\kou@yazar{#1}}            \yazar{TEZ YAZARI ADI SOYADI}
\newcommand{\yazarimza}[1]{\gdef\kou@yazarimza{#1}}    \yazarimza{}
\newcommand{\tezyili}[1]{\gdef\kou@yil{#1}}            \tezyili{20XX}
\newcommand{\savunmatarihi}[1]{\gdef\kou@savunma{#1}}  \savunmatarihi{GG.AA.YYYY}
\newcommand{\onsoztarihi}[1]{\gdef\kou@onsoztarih{#1}} \onsoztarihi{Ay – Yıl}
\newcommand{\onsozimza}[1]{\gdef\kou@onsozimza{#1}}    \onsozimza{Ad SOYAD}
% Juri: \juri{Unvan Adi SOYADI}{Gorevi, Kurumu}   (yuksek lisans: en az 3)
\newcount\kou@jurisay \kou@jurisay=0
\newcommand{\juri}[2]{\global\advance\kou@jurisay by 1
  \expandafter\gdef\csname kou@juriA\the\kou@jurisay\endcsname{#1}%
  \expandafter\gdef\csname kou@juriB\the\kou@jurisay\endcsname{#2}}

%% ---------------------------------------------------------------------
%%  Dis kapak (Ek-1a) ve Onay sayfasi (Ek-1b): satirlar sabit konumda
%%  (taban cizgileri Word sablonundakiyle ayni, nk = sayfa ustunden)
%% ---------------------------------------------------------------------
\RequirePackage{eso-pic}
\newcommand{\kou@kapakfont}{\fontsize{14bp}{16.1bp}\selectfont\bfseries}
% \kou@putbp{x}{y}{icerik}: x, y sayfa sol-ust kosesinden bp (PDF birimi); y = taban cizgisi
\newdimen\kou@px \newdimen\kou@py
\newcommand{\kou@putbp}[3]{\kou@px=#1bp\relax\kou@py=#2bp\relax
  \edef\kou@pxs{\strip@pt\kou@px}\edef\kou@pys{\strip@pt\kou@py}%
  \put(\kou@pxs,-\kou@pys){#3}}
\newcommand{\kou@ortala}[2]{\kou@putbp{85.04}{#1}{\parbox[t]{425.2bp}{\centering\kou@kapakfont #2}}}
\newcommand{\diskapak}{%
  \begingroup\pagenumbering{Alph}%
  \thispagestyle{empty}%
  \AddToShipoutPictureFG*{\AtPageUpperLeft{\setlength{\unitlength}{1pt}%
    \kou@ortala{98.18}{KOCAELİ ÜNİVERSİTESİ\\FEN BİLİMLERİ ENSTİTÜSÜ}%
    \kou@ortala{197.30}{\kou@abd}%       metin alani ustunden 3,5 cm
    \kou@ortala{296.57}{\kou@tur}%       7 cm
    \kou@ortala{409.97}{\kou@baslik}%    11 cm
    \kou@ortala{580.15}{\kou@yazar}%     17 cm
    \kou@ortala{750.94}{KOCAELİ \kou@yil}}}% alt kenardan 3 cm
  \null\clearpage\endgroup}
\newcommand{\kou@addy}[1]{\@tempdima=\kou@y pt\advance\@tempdima by #1pt
  \edef\kou@y{\strip@pt\@tempdima}}
\newcommand{\onaysayfasi}{%
  \begingroup\thispagestyle{empty}%
  \AddToShipoutPictureFG*{\AtPageUpperLeft{\setlength{\unitlength}{1pt}%
    \kou@ortala{98.18}{KOCAELİ ÜNİVERSİTESİ\\FEN BİLİMLERİ ENSTİTÜSÜ}%
    \kou@ortala{146.42}{\kou@abd}%
    \kou@ortala{210.86}{\kou@tur}%
    \kou@ortala{275.33}{\ifx\kou@onaybaslik\relax\kou@baslik\else\kou@onaybaslik\fi}%
    \kou@ortala{371.93}{\kou@yazar}%
    \@tempcnta=0 \def\kou@y{466.51}%
    \loop\ifnum\@tempcnta<\kou@jurisay \advance\@tempcnta by 1
      \kou@putbp{134.66}{\kou@y}{\fontsize{12bp}{13.8bp}\selectfont\bfseries
        \csname kou@juriA\the\@tempcnta\endcsname}%
      \kou@addy{13.8}%
      \kou@putbp{134.66}{\kou@y}{\fontsize{12bp}{13.8bp}\selectfont\bfseries
        \csname kou@juriB\the\@tempcnta\endcsname}%
      \kou@putbp{510.24}{\kou@y}{\llap{\raisebox{-0.48bp}{%
        \fontsize{10bp}{11.5bp}\selectfont\bfseries ........................................}}}%
      \kou@addy{22.8}%
    \repeat
    \kou@addy{23.16}%
    \kou@putbp{85.04}{\kou@y}{\parbox[t]{425.2bp}{\centering
      \fontsize{12bp}{13.8bp}\selectfont\bfseries Tezin Savunulduğu Tarih: \kou@savunma}}}}%
  \null\clearpage\endgroup}

%% ---------------------------------------------------------------------
%%  On kisim / metin kismi (Kilavuz 3.5): Romen rakami i'den, Latin rakami 1'den
%% ---------------------------------------------------------------------
\newcommand{\onkisim}{\clearpage\pagenumbering{roman}\tekaralik\setlength{\parskip}{13.8bp}}
\newcommand{\metinkismi}{\clearpage\pagenumbering{arabic}\bucukaralik\setlength{\parskip}{12bp}}

% Isaretlenebilir kutu: \kutu (bos □), \isaretlikutu (isaretli ■) - Times New Roman, Word sablonuyla ayni
\newcommand{\kutu}{□}
\newcommand{\isaretlikutu}{■}
\newcommand{\kou@kutusec}[2]{\ifnum#1=#2\relax\isaretlikutu\else\kutu\fi}
% Imza blogu: metinden sonra 3 satir bosluk, sag yarida ortali
\newcommand{\kou@imza}{%
  \par\vspace{41.4bp}%
  \begingroup\setlength{\parskip}{0bp}\centering
  \leftskip=255.15bp plus 1fil\relax \rightskip=0bp plus 1fil\relax \parfillskip=0bp\relax
  ...........................\par (İmza)\par
  .......................................\par
  \ifx\kou@yazarimza\@empty(Öğrencinin Adı Soyadı)\else\kou@yazarimza\fi\par
  \endgroup}

% Ek-2: \etikbeyan{secim}{kurum}{proje no}   secim: 0=bos, 1=destek yok, 2=destek var
\newcommand{\etikbeyan}[3]{%
  \kou@onbaslik[\centering]{ETİK BEYAN VE ARAŞTIRMA FONU DESTEĞİ}%
  \vspace{13.8bp}\begingroup\setlength{\parskip}{0bp}%
  Kocaeli Üniversitesi Fen Bilimleri Enstitüsü tez yazım kurallarına uygun olarak
  hazırladığım bu tez/proje çalışmasında,\par
  \vspace{13.8bp}%
  \begin{itemize}[label={-}, leftmargin=36bp, labelindent=18bp, labelwidth=18bp,
      labelsep=0bp, align=left, itemindent=0bp, nosep]
    \item Bu tezin/projenin bana ait, özgün bir çalışma olduğunu,
    \item Çalışmamın hazırlık, veri toplama, analiz ve bilgilerin sunumu olmak üzere tüm
      aşamalarında bilimsel etik ilke ve kurallara uygun davrandığımı,
    \item Bu çalışma kapsamında elde edilen tüm veri ve bilgiler için kaynak gösterdiğimi
      ve bu kaynaklara kaynakçada yer verdiğimi,
    \item Bu çalışmanın Kocaeli Üniversitesi’nin abone olduğu intihal yazılım programı
      kullanılarak Fen Bilimleri Enstitüsü\textquotesingle{}nün belirlemiş olduğu ölçütlere uygun olduğunu,
    \item Kullanılan verilerde herhangi bir tahrifat yapmadığımı,
    \item Tezin/Projenin herhangi bir bölümünü bu üniversite veya başka bir üniversitede
      başka bir tez/proje çalışması olarak sunmadığımı,
  \end{itemize}
  \vspace{13.8bp}%
  beyan ederim.\par\vspace{13.8bp}%
  \kou@kutusec{#1}{1}\ Bu tez/proje çalışmasının herhangi bir aşaması hiçbir
  kurum/kuruluş tarafından maddi/alt yapı desteği ile desteklenmemiştir.\par
  \vspace{13.8bp}%
  \kou@kutusec{#1}{2}\ Bu tez/proje çalışması kapsamında üretilen veri ve bilgiler
  \if\relax\detokenize{#2}\relax ............................................\else #2\fi\
  tarafından \if\relax\detokenize{#3}\relax .........................................\else #3\fi\
  no’lu proje kapsamında maddi/alt yapı desteği alınarak gerçekleştirilmiştir.\par
  \vspace{27.6bp}%
  Herhangi bir zamanda, çalışmamla ilgili yaptığım bu beyana aykırı bir durumun
  saptanması durumunda, ortaya çıkacak tüm ahlaki ve hukuki sonuçları kabul ettiğimi
  bildiririm.\par
  \kou@imza
  \endgroup}

% Ek-3: \yayimlamahaklari{secim}   0=bos, 1=2 yil erteleme, 2=6 ay erteleme, 3=gizlilik karari yok
\newcommand{\yayimlamahaklari}[1]{%
  \kou@onbaslik[\centering]{YAYIMLAMA VE FİKRİ MÜLKİYET HAKLARI}%
  \vspace{13.8bp}\begingroup\setlength{\parskip}{0bp}%
  Fen Bilimleri Enstitüsü tarafından onaylanan lisansüstü tezimin/projemin tamamını veya
  herhangi bir kısmını, basılı ve elektronik formatta arşivleme ve aşağıda belirtilen
  koşullarla kullanıma açma izninin Kocaeli Üniversitesi’ne verdiğimi beyan ederim. Bu
  izinle Üniversiteye verilen kullanım hakları dışındaki tüm fikri mülkiyet haklarım bende
  kalacak, tezimin/projemin tamamının ya da bir bölümünün gelecekteki çalışmalarda
  (makale, kitap, lisans ve patent vb.) kullanımı bana ait olacaktır.\par
  Tezin/projenin kendi özgün çalışmam olduğunu, başkalarının haklarını ihlal etmediğimi
  ve tezimin/projenin tek yetkili sahibi olduğumu beyan ve taahhüt ederim. Tezimde yer
  alan telif hakkı bulunan ve sahiplerinden yazılı izin alınarak kullanılması zorunlu
  metinlerin yazılı izin alarak kullandığımı ve istenildiğinde suretlerini Üniversiteye
  teslim etmeyi taahhüt ederim.\par
  Yükseköğretim kurulu tarafından yayınlanan \textbf{\textit{“Lisansüstü Tezlerin Elektronik
  Ortamda Toplanması, Düzenlenmesi ve Erişime Açılmasına İlişkin Yönerge”}} kapsamında
  tezim aşağıda belirtilen koşullar haricinde YÖK Ulusal Tez Merkezi/ Kocaeli Üniversitesi
  Kütüphaneleri Açık Erişim Sisteminde erişime açılır.\par
  \vspace{13.8bp}%
  \kou@kutusec{#1}{1}\ \ \ Enstitü yönetim kurulu kararı ile tezimin/projemin erişime
  açılması mezuniyet tarihinden itibaren 2 yıl ertelenmiştir.\par
  \kou@kutusec{#1}{2}\ \ \ Enstitü yönetim kurulu gerekçeli kararı ile tezimin/projemin
  erişime açılması mezuniyet tarihinden itibaren 6 ay ertelenmiştir.\par
  \kou@kutusec{#1}{3}\ \ \ Tezim/projem ile ilgili gizlilik kararı verilmemiştir.\par
  \kou@imza
  \endgroup}

% Ek-4: Onsoz ve Tesekkur
\newenvironment{onsoz}{\kou@onbaslik{ÖNSÖZ VE TEŞEKKÜR}}{%
  \par\noindent\kou@onsoztarih\hfill\kou@onsozimza\par}

% Ek-9 / Ek-10: Ozet ve Abstract (once tez basligi, sonra OZET basligi)
\newcommand{\kou@ozetbaslik}[2]{\clearpage
  \tekaralik\setlength{\parskip}{13.8bp}%
  {\bfseries\raggedright #1\par}%
  \phantomsection\addcontentsline{toc}{chapter}{#2}%
  {\bfseries #2\par}}
\newenvironment{ozet}[1]{\def\kou@anahtar{#1}%
  \kou@ozetbaslik{\kou@baslik}{ÖZET}}{%
  \par\noindent\textbf{Anahtar Kelimeler:} \kou@anahtar\par}
\let\abstract\relax \let\endabstract\relax   % report sinifinin abstract tanimi kaldirilir
\newenvironment{abstract}[1]{\def\kou@anahtar{#1}\begin{otherlanguage}{english}%
  \kou@ozetbaslik{\kou@baslikEN}{ABSTRACT}}{%
  \par\noindent\textbf{Keywords:} \kou@anahtar\par\end{otherlanguage}}

% Simgeler ve kisaltmalar dizini sayfasi
\newcommand{\simgelerdizini}{\kou@onbaslik{SİMGELER VE KISALTMALAR DİZİNİ}}

%% ---------------------------------------------------------------------
%%  Ekler (Kilavuz 3.10, Ek-13): ortada 14 punto kalin "EKLER" sayfasi,
%%  ardindan yeni sayfada Ek-A, Ek-B... (12 punto kalin, sola dayali)
%% ---------------------------------------------------------------------
\newcounter{kouek}
\newcommand{\ekler}{%
  \clearpage\phantomsection\addcontentsline{toc}{chapter}{EKLER}%
  \thispagestyle{plain}%
  % Word'deki dikey ortalama ile ayni konum (taban cizgisi sayfa ustunden 426,05 bp)
  \AddToShipoutPictureFG*{\AtPageUpperLeft{\setlength{\unitlength}{1pt}%
    \kou@ortala{426.05}{EKLER}}}%
  \null\clearpage
  \setcounter{kouek}{0}%
  \renewcommand{\thefigure}{\Alph{kouek}.\arabic{figure}}%
  \renewcommand{\thetable}{\Alph{kouek}.\arabic{table}}%
  \renewcommand{\theequation}{\Alph{kouek}.\arabic{equation}}%
  \captionsetup{list=no}}           % eklerdeki sekil/tablolar dizinlerde gosterilmez
\newcommand{\ekbasligi}[1]{%
  \clearpage\refstepcounter{kouek}%
  \setcounter{figure}{0}\setcounter{table}{0}\setcounter{equation}{0}%
  {\tekaralik\bfseries Ek-\Alph{kouek} #1\par}%
  \tekaralik\setlength{\parskip}{13.8bp}}   % Kilavuz 3.3: Ekler 1 satir aralikli

%% ---------------------------------------------------------------------
%%  Kaynaklar (Kilavuz 3.11, Ek-12) - biblatex + biber
%%  Metin ici: (Ozturk, 2003), (Ozturk ve Karabay, 2005), (Ozturk ve dig., 1998)
%%  Liste   : soyadina gore alfabetik, tek satir, 1 cm asili girinti, aralarinda 1 satir
%% ---------------------------------------------------------------------
\RequirePackage{csquotes}
\DeclareQuoteAlias{english}{turkish}   % Turkce tirnak: “...”
\RequirePackage[backend=biber, style=authoryear, sorting=nyt, sortlocale=tr_TR,
  maxcitenames=2, mincitenames=1, maxbibnames=99, minbibnames=99,
  giveninits=true, uniquename=false, uniquelist=false, dashed=false,
  date=year, urldate=long, labeldate=year, dateabbrev=false, isbn=false, eprint=false,
  doi=true, url=true]{biblatex}
\RequirePackage{xurl}
\urlstyle{same}                  % URL'ler de Times New Roman ile
\DefineBibliographyStrings{turkish}{%
  andothers = {ve\addabbrvspace diğ\adddot},
  and       = {ve},
  urlseen   = {Ziyaret tarihi:},
}
\DeclareNameAlias{sortname}{kou:family-given}
\DeclareNameAlias{default}{kou:family-given}
\DeclareNameAlias{author}{kou:family-given}
\DeclareNameAlias{editor}{kou:family-given}
\renewcommand*{\bibinitdelim}{}
\renewcommand*{\bibrangedash}{-}
\DefineBibliographyExtras{turkish}{\renewcommand*{\bibrangedash}{-}}  % 3111-3123 (kisa tire)
\DefineBibliographyExtras{english}{\renewcommand*{\bibrangedash}{-}}
\DeclareDelimFormat[bib]{multinamedelim}{\addcomma\space}
\DeclareDelimFormat[bib]{finalnamedelim}{\addcomma\space}
\DeclareDelimFormat{nameyeardelim}{\addcomma\space}
% Kisisel yayinlar listesinde tez yazarinin adi kalin
\newtoggle{kou@kisisel}
\newcommand{\bibyazarsoyadi}[1]{\gdef\kou@bibsoyad{#1}}  \bibyazarsoyadi{}
\newcommand{\kou@ifyazar}[2]{\iftoggle{kou@kisisel}{%
  \ifdefstrequal{\namepartfamily}{\kou@bibsoyad}{#1}{#2}}{#2}}
\DeclareNameFormat{kou:family-given}{%
  \kou@ifyazar{\mkbibbold}{\@firstofone}{%
    \usebibmacro{name:family-given}{\namepartfamily}{\namepartgiveni}%
      {\namepartprefix}{\namepartsuffixi}}%
  \usebibmacro{name:andothers}}
\DeclareFieldFormat{pages}{\mkcomprange{#1}}
\setcounter{mincomprange}{100000}
\DeclareFieldFormat{edition}{\mkbibparens{#1}}
\DeclareFieldFormat{doi}{DOI:\space#1}
\DeclareFieldFormat{url}{\url{#1}}
\DeclareFieldFormat{urldate}{\mkbibparens{\bibstring{urlseen}\space#1}}
\DeclareFieldFormat*{title}{#1}
\DeclareFieldFormat[book]{title}{\mkbibemph{#1}}
\DeclareFieldFormat*{booktitle}{\mkbibemph{#1}}
\DeclareFieldFormat{number}{#1\isdot}
\DeclareFieldFormat{journaltitle}{#1}
% Yazar (Yil). blogu
\newbibmacro*{kou:yazaryil}{%
  \ifnameundef{author}
    {\ifnameundef{editor}{\printfield{title}\clearfield{title}}{\printnames{editor}}}
    {\printnames{author}}%
  \ifentrytype{standard}{\setunit{\addperiod\space}}{\setunit{\addspace}}%
  \printtext[parens]{\printdateextra}%
  \setunit{\addperiod\space}}
\newbibmacro*{kou:yerevi}{%
  \printlist{location}\setunit{\addcolon\space}\printlist{publisher}}
\newbibmacro*{kou:son}{%
  \setunit{\addperiod\space}\printfield{doi}%
  \iffieldundef{url}{}{\setunit{\addcomma\space}\printfield{url}%
    \setunit{\addcomma\space}\printurldate}%
  \finentry}
% a-b) Makale: Soyadi, A. (Yil). Baslik. Dergi, Cilt(Sayi), Sayfa. [DOI: ...]
\DeclareBibliographyDriver{article}{%
  \usebibmacro{bibindex}\usebibmacro{begentry}\usebibmacro{kou:yazaryil}%
  \printfield{title}\setunit{\addperiod\space}%
  \printtext{\mkbibemph{\printfield{journaltitle}\iffieldundef{volume}{}{, \printfield{volume}}}%
    \iffieldundef{number}{}{(\printfield{number})}}%
  \setunit{\addcomma\space}\printfield{pages}%
  \setunit{\addcomma\space}\printfield{addendum}%   yayın durumu (örn. Under Review)
  \usebibmacro{kou:son}}
% c) Kitap: Soyadi, A. (Yil). Kitap adi (Basim). Yer: Yayinevi.
\DeclareBibliographyDriver{book}{%
  \usebibmacro{bibindex}\usebibmacro{begentry}\usebibmacro{kou:yazaryil}%
  \printfield{title}\setunit{\addspace}\printfield{edition}\setunit{\addperiod\space}%
  \usebibmacro{kou:yerevi}\usebibmacro{kou:son}}
% d) Kitapta bolum: ... Bolum adi. Editor, C. (Ed.), Kitap adi (Basim) (Sayfa). Yer: Yayinevi.
\DeclareBibliographyDriver{incollection}{%
  \usebibmacro{bibindex}\usebibmacro{begentry}\usebibmacro{kou:yazaryil}%
  \printfield{title}\setunit{\addperiod\space}%
  \printnames{editor}\setunit{\addspace}\printtext{(Ed.),}\setunit{\addspace}%
  \printfield{booktitle}\setunit{\addspace}\printfield{edition}%
  \setunit{\addspace}\printtext[parens]{\printfield{pages}}\setunit{\addperiod\space}%
  \usebibmacro{kou:yerevi}\usebibmacro{kou:son}}
\DeclareBibliographyAlias{inbook}{incollection}
% e) Bildiri: ... Bildiri adi. Sempozyum adi, Yer, Tarih.
\DeclareBibliographyDriver{inproceedings}{%
  \usebibmacro{bibindex}\usebibmacro{begentry}\usebibmacro{kou:yazaryil}%
  \printfield{title}\setunit{\addperiod\space}\printfield{booktitle}%
  \setunit{\addcomma\space}\printlist{location}\setunit{\addcomma\space}\printfield{note}%
  \usebibmacro{kou:son}}
% f) Tez: ... Tez adi. Tez turu, Universite, Enstitu, Sehir, YOK ref. no.
\DeclareBibliographyDriver{thesis}{%
  \usebibmacro{bibindex}\usebibmacro{begentry}\usebibmacro{kou:yazaryil}%
  \printfield{title}\setunit{\addperiod\space}\printfield{type}%
  \setunit{\addcomma\space}\printlist{institution}\setunit{\addcomma\space}\printlist{organization}%
  \setunit{\addcomma\space}\printlist{location}\setunit{\addcomma\space}\printfield{number}%
  \usebibmacro{kou:son}}
% g) Rapor: ... Rapor basligi. Kurum, Rapor no, Sayfa.
\DeclareBibliographyDriver{report}{%
  \usebibmacro{bibindex}\usebibmacro{begentry}\usebibmacro{kou:yazaryil}%
  \printfield{title}\setunit{\addperiod\space}\printlist{institution}%
  \setunit{\addcomma\space}\printfield{number}\setunit{\addcomma\space}\printfield{pages}%
  \usebibmacro{kou:son}}
% h) Web: Soyadi, A. (Yil). Yayin adi. Yer, URL, (Ziyaret tarihi: ...).
%    Yazari belirsiz: URL-1: Web adresi, (Ziyaret tarihi: ...).   [shorthand = {URL-1}]
\DeclareBibliographyDriver{online}{%
  \usebibmacro{bibindex}\usebibmacro{begentry}%
  \ifboolexpr{test {\ifnameundef{author}} and not test {\iffieldundef{shorthand}}}
    {\printfield{shorthand}\setunit{\addcolon\space}}
    {\usebibmacro{kou:yazaryil}\printfield{title}\setunit{\addperiod\space}%
     \printfield{note}\setunit{\addcomma\space}\printlist{organization}%
     \setunit{\addcomma\space}}%
  \printfield{url}\setunit{\addcomma\space}\printurldate\finentry}
% i) Patent: Soyadi, A. (Yil). Bulus adi. Patent no, Patent yeri.
\DeclareBibliographyDriver{patent}{%
  \usebibmacro{bibindex}\usebibmacro{begentry}\usebibmacro{kou:yazaryil}%
  \printfield{title}\setunit{\addperiod\space}\printfield{number}%
  \setunit{\addcomma\space}\printtext{\mkbibemph{\printlist{location}}}\usebibmacro{kou:son}}
% j) Standart, k) Kanun/Yonetmelik ve digerleri: Baslik (No). Aciklama. Sehir.
\DeclareBibliographyDriver{misc}{%
  \usebibmacro{bibindex}\usebibmacro{begentry}\usebibmacro{kou:yazaryil}%
  \printfield{title}\iffieldundef{number}{}{\setunit{\addspace}\printtext[parens]{\printfield{number}}}%
  \setunit{\addperiod\space}\printfield{howpublished}\setunit{\addperiod\space}%
  \printfield{note}\setunit{\addperiod\space}\printlist{location}\usebibmacro{kou:son}}
\DeclareBibliographyAlias{standard}{misc}
\DeclareBibliographyAlias{legislation}{misc}
% Kaynak listesi bicimi
\setlength{\bibhang}{1cm}
\setlength{\bibitemsep}{13.8bp}
\setlength{\bibparsep}{0bp}
\renewcommand*{\bibfont}{\tekaralik}
\AtBeginBibliography{\interlinepenalty=10000\relax}
% Liste: ust bosluk yok (basliktan sonra 1 satir), girdiler arasi 1 satir, 1 cm asili girinti
\defbibenvironment{bibliography}
  {\list{}{\setlength{\leftmargin}{\bibhang}\setlength{\itemindent}{-\leftmargin}%
     \setlength{\itemsep}{\bibitemsep}\setlength{\parsep}{\bibparsep}%
     \setlength{\topsep}{0bp}\setlength{\partopsep}{0bp}}%
   \renewcommand*{\makelabel}[1]{\hss##1}}
  {\endlist}
  {\item}
% KAYNAKLAR: metinde atif yapilan (veya \nocite ile eklenen) tum kaynaklar;
% kisisel yayinlar yalnizca metinde atif yapilmissa KAYNAKLAR'da da yer alir.
\DeclareBibliographyCategory{atifli}
\DeclareBibliographyCategory{kisisel}
\AtEveryCitekey{\addtocategory{atifli}{\thefield{entrykey}}}
% Preamble'da: \kisiselkaynaklar{anahtar1,anahtar2}
\newcommand{\kisiselkaynaklar}[1]{\addtocategory{kisisel}{#1}\AtBeginDocument{\nocite{#1}}}
\defbibcheck{kou@kaynak}{%
  \ifboolexpr{test {\ifcategory{atifli}} or not test {\ifcategory{kisisel}}}{}{\skipentry}}
\defbibheading{kou}[KAYNAKLAR]{\kou@onbaslik{#1}}
\newcommand{\kaynaklar}{%
  \printbibliography[heading=kou, check=kou@kaynak]}
\newcommand{\kisiselyayinlar}{%
  \toggletrue{kou@kisisel}%
  \printbibliography[heading=kou, title={KİŞİSEL YAYIN VE ESERLER}, category=kisisel]%
  \togglefalse{kou@kisisel}}
\newenvironment{ozgecmis}{\kou@onbaslik{ÖZGEÇMİŞ}}{\par}

%% ---------------------------------------------------------------------
%%  PDF baglantilari ve yer imleri
%% ---------------------------------------------------------------------
\RequirePackage[hidelinks, unicode, bookmarksnumbered, pdfencoding=auto]{hyperref}
\AtBeginDocument{\hypersetup{pdftitle={\kou@baslik}, pdfauthor={\kou@yazar},
  pdflang={tr-TR}}}

\endinput
