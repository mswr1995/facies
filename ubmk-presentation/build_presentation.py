"""Generate an editable UBMK deck and matching vector PDF from one layout.
Run: python build_presentation.py (requires python-pptx, reportlab, Pillow).
"""
from pathlib import Path
import json, random, shutil
from PIL import Image
from pptx import Presentation
from pptx.util import Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import MSO_ANCHOR
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
ASSETS = OUT / 'assets'
W, H = 960, 540
NAVY, TEAL, GOLD, RED = '142D43', '087F8C', 'BC813F', 'AC5365'
MUTED, LIGHT, WHITE, LINE = '536779', 'F0F5F7', 'FFFFFF', 'DCE5EA'
COLORS = [NAVY, GOLD, RED, TEAL]
font_root = Path('/System/Library/Fonts/Supplemental')
pdfmetrics.registerFont(TTFont('Arial', str(font_root/'Arial.ttf')))
pdfmetrics.registerFont(TTFont('Arial-Bold', str(font_root/'Arial Bold.ttf')))

prs = Presentation(OUT/'UBMK-2026-official-template.pptx')
for sid in list(prs.slides._sldIdLst):
    prs.part.drop_rel(sid.rId)
    prs.slides._sldIdLst.remove(sid)
prs.slide_width, prs.slide_height = Pt(W), Pt(H)
prs.core_properties.title = 'Hierarchical Deep Learning for Carbonate Grain Classification in Thin-Section Images'
prs.core_properties.author = 'Musawer Muradi; Arnaud Gallois; Alev Mutlu'
prs.core_properties.subject = 'UBMK 2026 conference presentation'
DECK_NAME = '3289 - Hierarchical Deep Learning for Carbonate Grain Classification in Thin-Section Images'   # conference submission id + paper title
pdf = canvas.Canvas(str(OUT/(DECK_NAME+'.pdf')), pagesize=(W,H))
pdf.setTitle(prs.core_properties.title)
pdf.setAuthor(prs.core_properties.author)
notes, layout_checks = [], []

def rgb(c): return RGBColor.from_string(c)
def fill_pdf(c): pdf.setFillColor('#'+c)
def wrap(s, width, size, bold=False):
    font = 'Arial-Bold' if bold else 'Arial'
    lines=[]
    for para in s.split('\n'):
        line=''
        for word in para.split():
            candidate=(line+' '+word).strip()
            if line and pdfmetrics.stringWidth(candidate,font,size)>width:
                lines.append(line); line=word
            else: line=candidate
        lines.append(line)
    return lines

class Slide:
    def __init__(self, title, section, seconds=0, script='', cue='', source=''):
        self.i=len(prs.slides)+1
        self.s=prs.slides.add_slide(prs.slide_layouts[6])
        self.s.background.fill.solid(); self.s.background.fill.fore_color.rgb=rgb(WHITE)
        # Cover inherited legacy art; retain the exact current UBMK footer artwork.
        self.rect(0,0,W,H,WHITE)
        self.pic(ASSETS/'ubmk-footer.png',0,479.13,960,60.87)
        self.text(section.upper(),40,25,820,14,11,TEAL,True)
        self.text(f'{self.i:02}',882,25,38,16,11,MUTED)
        if title:self.text(title,40,55,880,66,29,NAVY,True)
        self.rect(40,118,40,3,TEAL)
        self.title=title
        self.text(source,40,457,875,17,9,MUTED)
        note=f'TARGET: {seconds} seconds\n\n{script}\n\nDELIVERY: {cue}'
        self.s.notes_slide.notes_text_frame.text=note
        notes.append({'slide':self.i,'title':title,'seconds':seconds,'script':script,'cue':cue,'source':source})
    def rect(self,x,y,w,h,color,radius=False):
        sh=self.s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,Pt(x),Pt(y),Pt(w),Pt(h))
        sh.fill.solid();sh.fill.fore_color.rgb=rgb(color);sh.line.fill.background()
        if radius:sh.adjustments[0]=0.12
        fill_pdf(color)
        if radius:pdf.roundRect(x,H-y-h,w,h,8,stroke=0,fill=1)
        else:pdf.rect(x,H-y-h,w,h,stroke=0,fill=1)
        return sh
    def text(self,s,x,y,w,h,size=20,color=NAVY,bold=False):
        if not s:return
        lines=wrap(s,w,size,bold)
        leading=size*1.18
        assert len(lines)*leading<=h+4, (self.i,s,len(lines)*leading,h)
        assert x>=0 and x+w<=W+1 and y>=0 and y+h<=H+1
        box=self.s.shapes.add_textbox(Pt(x),Pt(y),Pt(w),Pt(h))
        tf=box.text_frame;tf.clear();tf.word_wrap=False
        tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
        tf.vertical_anchor=MSO_ANCHOR.TOP
        for k,line in enumerate(lines):
            p=tf.paragraphs[0] if k==0 else tf.add_paragraph()
            p.text=line;p.font.name='Arial';p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=rgb(color)
            p.space_before=Pt(0);p.space_after=Pt(0);p.line_spacing=Pt(leading)
        fill_pdf(color);pdf.setFont('Arial-Bold' if bold else 'Arial',size)
        for k,line in enumerate(lines):pdf.drawString(x,H-y-size*.93-k*leading,line)
        layout_checks.append({'slide':self.i,'text':s,'lines':len(lines),'height':h})
    def pic(self,path,x,y,w,h):
        self.s.shapes.add_picture(str(path),Pt(x),Pt(y),width=Pt(w),height=Pt(h))
        pdf.drawImage(str(path),x,H-y-h,w,h,mask='auto')
    def line(self,x1,y1,x2,y2,color=LINE,width=2):
        sh=self.s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Pt(x1),Pt(y1),Pt(x2),Pt(y2))
        sh.line.color.rgb=rgb(color);sh.line.width=Pt(width)
        pdf.setStrokeColor('#'+color);pdf.setLineWidth(width);pdf.line(x1,H-y1,x2,H-y2)
    def arrow(self,x,y,w=32,color=TEAL):
        sh=self.s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW,Pt(x),Pt(y),Pt(w),Pt(16));sh.fill.solid();sh.fill.fore_color.rgb=rgb(color);sh.line.fill.background()
        fill_pdf(color);p=pdf.beginPath();p.moveTo(x,H-y-5);p.lineTo(x+w-10,H-y-5);p.lineTo(x+w-10,H-y);p.lineTo(x+w,H-y-8);p.lineTo(x+w-10,H-y-16);p.lineTo(x+w-10,H-y-11);p.lineTo(x,H-y-11);p.close();pdf.drawPath(p,fill=1,stroke=0)
    def card(self,x,y,w,h,label,body,color=TEAL):
        self.rect(x,y,w,h,LIGHT,True);self.rect(x,y,4,h,color)
        self.text(label,x+18,y+16,w-36,38,22,color,True)
        self.text(body,x+18,y+61,w-36,h-70,17,MUTED)
    def end(self):pdf.showPage()

# Use authentic training patches selected by the manuscript's seed and class order.
grains=json.loads((ROOT/'data/processed/train_split.json').read_text())['grains']
classes=['Peloid','Ooid','Broken ooid','Intraclast']
rng=random.Random(42); chosen={};manifest=[]
for cls in classes:
    samples=rng.sample([g for g in grains if g['label']==cls],3)
    chosen[cls]=[]
    for j,g in enumerate(samples):
        dst=ASSETS/f'{cls.lower().replace(" ","_")}_{j}.png'
        shutil.copyfile(ROOT/'data/processed/patches'/g['patch_filename'],dst)
        chosen[cls].append(dst);manifest.append({'asset':dst.name,**g})
(OUT/'image-provenance.json').write_text(json.dumps(manifest,indent=2))

s=Slide('', 'UBMK 2026 · Kocaeli University',28,
    'Good morning. I am presenting our work on hierarchical deep learning for carbonate grain classification, carried out at Kocaeli University with Arnaud Gallois, a geologist in Geological Engineering, and Alev Mutlu in Computer Engineering. Our question is how to recognize rare grain types when most examples belong to one class. We combine a geological decision structure with learning strategies for severe class imbalance.',
    'Introduce yourself naturally. Point to the grain images as you name the application.')
s.text('Hierarchical Deep Learning',40,146,580,55,32,NAVY,True)
s.text('for Carbonate Grain Classification\nin Thin-Section Images',40,209,580,91,27,NAVY)
s.text('Musawer Muradi¹ · Arnaud Gallois² · Alev Mutlu¹',40,333,560,28,17,NAVY,True)
s.text('¹ Department of Computer Engineering\n² Department of Geological Engineering\nKocaeli University, Türkiye',40,371,600,60,15,MUTED)
for i,c in enumerate(classes):s.pic(chosen[c][0],674+(i%2)*114,145+(i//2)*114,106,106)
s.end()

s=Slide('Tiny grains carry geological information','01 / Motivation',44,
    'A thin section is a very thin slice of rock examined under a microscope. Sedimentologists identify individual grains using their shape, internal texture, and boundaries. These observations help characterize carbonate rocks and interpret their geological history. The difficulty is that the useful visual evidence can be subtle. Micritisation can obscure the original internal structure, so different grain types may look similar. We study the classification step after an expert has marked the grain boundaries. This is a collaboration between computer engineering and sedimentology.',
    'Explain thin sections before using geological terminology. Spend a moment on each visual cue.',
    'Source: manuscript Introduction and Dataset; Flügel (2010).')
for i,c in enumerate(['Ooid','Broken ooid','Intraclast']):
 x=40+i*294;s.pic(chosen[c][0],x,144,150,150)
 s.text(['Internal texture','Grain boundary','Micritic appearance'][i],x,309,272,35,21,NAVY,True)
 s.text(['A cortex may be faint.','Breakage changes shape.','Original fabric may be obscured.'][i],x,356,265,61,18,MUTED)
s.end()

s=Slide('Four classes, subtle visual differences','02 / The recognition task',42,
    'These are real masked patches from our dataset. Peloids are commonly rounded grains with micritic interiors. Ooids can show a coated or concentric internal structure. Broken ooids retain only part of an ooid, while intraclasts are fragments of carbonate sediment. These descriptions guide interpretation, but no single cue reliably separates every example. Alteration and the sectioning plane can hide the expected appearance. The network receives a 96 by 96 RGB image and must assign one of these four labels.',
    'Point across the four classes. The displayed patches are examples, not a diagnostic rulebook.',
    'Source: manuscript Fig. 1 and training patches. Equal display size; physical scales vary.')
for i,c in enumerate(classes):
 x=40+i*222;s.pic(chosen[c][0],x,144,204,204)
 s.rect(x,350,204,4,COLORS[i]);s.text(c,x,367,208,35,23,COLORS[i],True)
 s.text(['Micritic grain','Coated grain','Fragment of an ooid','Sediment fragment'][i],x,406,210,30,16,MUTED)
s.end()

s=Slide('A high accuracy can hide rare-class failure','03 / Class imbalance',46,
    'The dataset contains 2,642 annotated grains from 18 micrographs. Peloids account for 87.1 percent, while there are only 29 broken ooids in the entire dataset. This means that a classifier predicting peloid for every grain would already obtain about 87 percent overall accuracy. Yet it would recover none of the three minority classes. That is why we focus on balanced accuracy, which gives each class equal importance through its recall. The objective is useful recovery of every grain class, not simply a high percentage of correct majority predictions.',
    'Pause after the 87.1% majority-only example. Explain why this motivates balanced accuracy.',
    'Source: manuscript Table I; counts 2,300 / 210 / 29 / 103.')
for i,(c,n) in enumerate(zip(classes,[2300,210,29,103])):
 y=152+i*62
 s.text(c,40,y,155,30,18,NAVY,True);s.rect(202,y+3,400,21,LIGHT);s.rect(202,y+3,400*n/2300,21,COLORS[i]);s.text(f'{n:,}',616,y, 75,30,18,COLORS[i],True)
s.rect(727,147,193,268,NAVY,True)
s.text('87.1%',744,169,164, 62,43,WHITE,True)
s.text('accuracy by always\npredicting peloid',744,238,160,   70,18,WHITE)
s.text('0% recall for each\nminority class',744,335,160,60,18,'92D9DF',True)
s.end()

s=Slide('From expert annotations to grain predictions','04 / Workflow',69,
    'The first panel is a real plane-polarised-light micrograph from the Mupe Member in Dorset, southern Britain. Pause on it: the grains touch each other and many boundaries are genuinely ambiguous, which is why an expert has to draw them. The second panel is the same field with the expert LabelMe polygons, coloured by class. One ooid is ringed in white. The third panel is that same ooid after processing: a 96 by 96 crop centred on the annotation, with every pixel outside the polygon set to zero. That black surround is the mask, and it is what keeps the network on the grain rather than the surrounding cement. Only then does the classifier see anything. Say plainly that a human draws the outline first, so the scope of the contribution is clear.',
    'Point at the first panel and let them look. Then follow the ringed ooid into panel three. Make the expert-mask input explicit.',
    'Source: manuscript Dataset; Gallois (2016); Gallois, Bosence & Burgess (2018).')
# Panels 1-3 are one continuous chain from a single micrograph: see
# build_workflow_assets.py and workflow-provenance.json.
steps=[('01','Micrograph','Plane-polarised light',ASSETS/'wf_micrograph.png'),
       ('02','Expert polygon','LabelMe annotation',ASSETS/'wf_annotated.png'),
       ('03','Masked patch','96 × 96 RGB pixels',ASSETS/'wf_patch.png'),
       ('04','Classifier','One of four classes',None)]
for i,(n,label,body,img) in enumerate(steps):
 x=40+i*224
 if img is not None:
  s.rect(x,166,204,136,LIGHT)
  if n=='03': s.pic(img,x+38,166,128,136)
  else:       s.pic(img,x,166,204,136)
 else:
  s.rect(x,166,204,136,LIGHT,True)
  for j,(cl,co) in enumerate([('Peloid',NAVY),('Ooid',GOLD),('Broken ooid',RED),('Intraclast',TEAL)]):
   s.rect(x+18,180+j*30,168,24,co,True);s.text(cl,x+28,185+j*30,150,18,14,WHITE,True)
 s.text(n,x,312,204,28,20,TEAL,True)
 s.text(label,x,336,204,26,19,NAVY,True)
 s.text(body,x,360,204,22,15,MUTED)
 if i<3:s.arrow(x+207,226,14)
s.rect(40,396,880,52,NAVY,True);s.text('Geological knowledge enters through labels, masks, and the decision hierarchy.',58,409,843,26,19,WHITE)
s.end()

s=Slide('Replace one four-way choice with three decisions','05 / Geological hierarchy',80,
    'Read this as a decision tree. Every grain enters at the top. The first decision asks whether it is a peloid: if yes it leaves the tree immediately, and roughly seven grains in eight do exactly that. If no, it moves right to the second decision, which separates ooid-like grains from intraclasts. Ooid-like grains move right again to the third decision, which separates intact from broken ooids. Each head compares its output against a 0.5 threshold, and a grain stops at the first terminal class it reaches. The point of the shape is the bottom-right corner: the rarest class gets its own dedicated decision instead of competing against peloids in a single four-way choice. During training the later heads see only their own branch. Because the decisions chain, an error high in the tree changes the final class, which is why we evaluate the whole pipeline together rather than head by head.',
    'Trace one broken-ooid example down the right edge of the tree through all three decisions. Then trace a peloid, which stops at the first.',
    'Source: manuscript Method and Fig. 2. Diagram shows inference routing.')
# Drawn as a top-down binary decision tree: each internal node splits into a
# terminal class on the left and the next decision on the right.
DEC=[(120,132,'1  Peloid?','All grains · 2,642'),
     (310,216,'2  Ooid-like?','Non-peloid branch'),
     (500,300,'3  Intact ooid?','Ooid-like branch')]
for x,y,title,detail in DEC:
 s.rect(x,y,190,50,LIGHT,True);s.text(title,x+14,y+7,168,26,19,NAVY,True);s.text(detail,x+14,y+30,168,16,13,MUTED)
LEAF=[(40,216,150,'Peloid',NAVY),(230,300,150,'Intraclast',TEAL),
      (420,384,150,'Ooid',GOLD),(690,384,190,'Broken ooid',RED)]
for x,y,w,label,col in LEAF:
 s.rect(x,y,w,40,col,True);s.text(label,x+14,y+10,w-24,24,18,WHITE,True)
# edges: (from-node-centre-bottom) -> (to-node-top-centre), with the branch answer
EDGE=[(215,182,115,216,'Yes',NAVY,72,190),(215,182,405,216,'No',MUTED,330,190),
      (405,266,305,300,'No',TEAL,262,274),(405,266,595,300,'Yes',MUTED,520,274),
      (595,350,495,384,'Yes',GOLD,452,358),(595,350,785,384,'No',RED,710,358)]
for x1,y1,x2,y2,lab,col,lx,ly in EDGE:
 s.line(x1,y1,x2,y2,col,2);s.text(lab,lx,ly,46,20,14,col if col!=MUTED else MUTED,True)
s.text('Routing uses a 0.5 threshold at each head; a grain stops at the first terminal class it reaches.',40,434,880,18,14,MUTED)
s.end()

s=Slide('Each head learns only from its relevant grain labels','06 / Training supervision',75,
    'A shared ResNet-18 produces one 512-dimensional feature vector per patch, and each head is a small classifier on top of it: 512 to 128 to 1, with dropout 0.3. This table shows the actual training targets. Head 1 receives every grain: peloid is one and all other classes are zero. Head 2 receives only non-peloids: ooid-like grains are one and intraclasts are zero. Head 3 receives only ooid-like grains: intact ooid is one and broken ooid is zero. A dash means the example is excluded from that head’s loss. Eligibility is determined by the expert label, not by an upstream prediction. This matters because an early prediction error does not remove a correctly labeled training example from a later head. Active head losses are averaged over their eligible examples and summed; their gradients reach the shared backbone when its parameters are trainable.',
    'Trace the broken-ooid row: zero, one, zero. Then trace a peloid: Head 1 only. Zero is a valid target, not an exclusion.',
    'Source: scripts/exp_combined.py, train_epoch; src/data/dataset_new.py, hierarchical labels.')
s.text('Shared ResNet-18 features (512-D) → three heads, each 512 → 128 → 1, dropout 0.3',40,141,880,30,20,TEAL,True)
for x,t in [(302,'Head 1\nPeloid?'),(498,'Head 2\nOoid-like?'),(694,'Head 3\nIntact ooid?')]:s.text(t,x,183,188,44,17,NAVY,True)
targets=[[1,None,None],[0,1,1],[0,1,0],[0,0,None]]
for i,(cls,row) in enumerate(zip(classes,targets)):
 y=234+i*47;s.pic(chosen[cls][0],40,y,40,40);s.text(cls,96,y+8,180,29,19,COLORS[i],True)
 for j,value in enumerate(row):
  x=292+j*196;s.rect(x,y,178,40,LIGHT if value is None else NAVY,True)
  s.text('—' if value is None else str(value),x+75,y+6,90,31,24,MUTED if value is None else WHITE,True)
s.text('0 / 1 = binary target    — = excluded from this head’s loss',40,431,880,24,17,MUTED)
s.end()

s=Slide('Rebuild the batch so rare grains are seen repeatedly','07 / Training batches',60,
    'The natural training split has 1,380 peloids, 126 ooids, 17 broken ooids, and 62 intraclasts. The sampler does more than repeat one class. Every 32-grain batch contains 16 peloids, eight intraclasts, and eight ooid-like grains. Within the ooid-like pool, each of the 17 broken-ooid indices is repeated 15 times, alongside the 126 intact ooid indices. That changes the probability of drawing a broken ooid. The right-hand grid is an illustrative batch with three ooids and five broken ooids; that final mix varies by draw. The expected number of broken ooids is about 5.35 per batch. Augmentations change the view of the repeated real patches. The same batch construction is used in all four phases.',
    'Point to the three fixed groups: 16, 8, and 8. Make clear that 15× describes repetition within the ooid-like pool.',
    'Source: src/data/samplers.py, StageWiseBatchSampler; original training split; batch grid is schematic.')
s.text('Natural training split',40,145,420,32,22,NAVY,True)
s.text('Example 32-grain batch',508,145,412,32,22,TEAL,True)
for i,(cls,n) in enumerate(zip(classes,[1380,126,17,62])):
 y=202+i*43;s.text(cls,40,y,140,28,17,COLORS[i],True);s.rect(185,y+2,180,20,LIGHT);s.rect(185,y+2,180*n/1380,20,COLORS[i]);s.text(str(n),380,y,75,28,18,NAVY,True)
example=[NAVY]*16+[TEAL]*8+[GOLD]*3+[RED]*5
for i,c in enumerate(example):s.rect(508+(i%8)*40,195+(i//8)*38,32,30,c,True)
s.text('16 peloids · 8 intraclasts · 8 ooid-like',508,359,412,48,18,NAVY,True)
s.rect(40,408,880,39,LIGHT,True)
s.text('Ooid-like pool: 126 ooids + (17 broken ooids × 15) = 381 entries',54,418,852,27,18,NAVY,True)
s.end()

s=Slide('Focal loss reduces the influence of easy examples','08 / Training objective',76,
    'For each eligible example, focal loss multiplies the usual negative log probability by two weights. Here q is the probability assigned to the correct binary label. Alpha is the class weight, and we set it per head: 0.25 at Head 1, 0.50 at Head 2, 0.75 at Head 3. The modulation factor, one minus q squared, reduces the influence of easy examples. Squared because gamma is two. A prediction assigning 0.9 to the correct label is scaled by 0.01, while one assigning only 0.2 is scaled by 0.64, so the hard example counts sixty-four times more than the easy one. These are the modulation factors alone, not the full losses. We average each active head’s loss over its eligible grains and add the head means. Class weighting and sampling are separate mechanisms; alpha is not automatically a weight for whichever grain class is rare.',
    'Explain q first, then alpha, then the modulation term. Say q out loud, not p-t: q is what is on the slide. Compare the two example values. Use Backup G for exact class-weight conventions.',
    'Source: src/models/focal_loss.py; scripts/exp_combined.py. Focal loss: Lin et al. (2020).')
s.rect(40,144,880,81,LIGHT,True)
s.text('FL(q) = −α(y) (1 − q)² log(q)',72,164,820,49,34,NAVY,True)
for x,title,body,color in [(40,'q','Probability of the correct binary label',NAVY),(340,'α(y)','Class weight per head: 0.25, 0.50, 0.75',GOLD),(640,'(1 − q)²','Modulation: suppress easy examples',TEAL)]:
 s.text(title,x,249,270,41,27,color,True);s.text(body,x,297,270,64,18,MUTED)
s.text('Easy: q = 0.9 → factor 0.01',40,378,440,30,21,NAVY,True)
s.text('Hard: q = 0.2 → factor 0.64',500,378,420,30,21,TEAL,True)
s.text('Total training loss = sum of active heads’ mean focal losses',40,430,880,25,18,MUTED)
s.end()

s=Slide('Four phases control which parameters are updated','09 / Training schedule',79,
    'The table shows which learnable parameters each phase updates. Throughout, the optimizer is AdamW with weight decay 0.0001 and a batch size of 32; only the learning rate and the frozen set change between phases. In the first ten epochs, backbone parameters are frozen and all three heads learn. In the next fifteen epochs, the backbone and Head 1 are updated using only the first loss. During the third phase, Head 1 is frozen while the backbone and Heads 2 and 3 are updated from the later losses. The backbone is not frozen in this phase. Finally, all parameters are fine-tuned jointly with a smaller learning rate. Sampling is the same across phases. The best checkpoint is selected by validation balanced accuracy across the entire run, rather than automatically choosing the final epoch. In this implementation, frozen refers to parameter gradients; BatchNorm running statistics can still change in training mode.',
    'Walk down the backbone row, then Head 1. Explain why Phase 3 can still change shared features.',
    'Source: scripts/exp_combined.py; src/models/hierarchical_model.py. Updated/frozen refer to learnable parameters.')
cols=[252,420,588,756]
for x,title,epochs,lr in zip(cols,['Phase 1','Phase 2','Phase 3','Phase 4'],['1–10','11–25','26–40','41–50'],['0.001','0.0001','0.0001','0.00001']):
 s.text(title,x,143,163,29,20,NAVY,True);s.text('Epochs '+epochs,x,177,163,24,16,MUTED);s.text('LR '+lr,x,204,163,24,16,TEAL)
updates=[[False,True,True,True],[True,True,False,True],[True,False,True,True],[True,False,True,True]]
for i,(name,row) in enumerate(zip(['Backbone','Head 1','Head 2','Head 3'],updates)):
 y=247+i*43;s.text(name,40,y+6,198,29,21,NAVY,True)
 for x,on in zip(cols,row):
  s.rect(x-4,y,151,36,TEAL if on else LIGHT,True);s.text('Updated' if on else 'Frozen',x+12,y+6,128,25,18,WHITE if on else MUTED,True)
s.text('AdamW · weight decay 0.0001 · batch 32 · same sampler throughout · checkpoint by validation BA',40,430,880,24,17,NAVY,True)
s.end()

s=Slide('Evaluate the classes equally','10 / Experimental setup',48,
    'We use a stratified 60, 20, 20 percent split for training, validation, and testing. The original test set has 529 grains, including six broken ooids. Balanced accuracy is the average of the four class recalls. Overall accuracy measures the fraction of all grains classified correctly, so it is strongly influenced by peloids. At inference, we also use six geometric views: the original patch, two flips, and rotations of 90, 180, and 270 degrees. We compare configurations on the same split and report repeated-split results to examine sensitivity to the particular split.',
    'Define recall as how many true members of a class are recovered.',
    'Source: manuscript Dataset and Method; Brodersen et al. (2010); Shanmugam et al. (2021).')
for x,w,label,pct,color in [(40,408,'Train','60%',NAVY),(448,136,'Validation','20%',TEAL),(584,136,'Test','20%',GOLD)]:
 s.rect(x,151,w,83,color);s.text(pct,x+15,161,w-25,38,27,WHITE,True);s.text(label,x+15,204,w-25,22,16,WHITE)
s.text('529',762,151,157,65,45,NAVY,True);s.text('test grains',762,212,157,30,17,MUTED)
s.card(40,274,425,151,'Balanced accuracy','Average recall across the four classes.',TEAL)
s.card(490,274,430,151,'Six inference views','Original + flips + right-angle rotations.',GOLD)
s.end()

s=Slide('Minority recovery improves across the pipeline','11 / Ablation results',51,
    'This chart shows balanced accuracy for the four hierarchical configurations in the paper. Without oversampling, balanced accuracy is 63.3 percent and the model recovers one of the six broken ooids. Adding oversampling raises balanced accuracy to 77.7 percent and recovers four. Test-time augmentation brings balanced accuracy to 80 percent. The full staged configuration reaches 83.5 percent and recovers five of the six broken ooids. Its overall accuracy is 92.1 percent. The main message is improved minority recovery within the hierarchy. There is also a tradeoff: the full configuration does not have the highest overall accuracy of the ablations.',
    'Read the trend, not every number. Point out that 83.3% broken-ooid recall means five of six.',
    'Source: manuscript Table II. BA = balanced accuracy; TTA = test-time augmentation.')
rows=[('Hierarchy',63.3,'1 / 6'),('+ Oversampling',77.7,'4 / 6'),('+ TTA',80.0,'4 / 6'),('+ Staged training',83.5,'5 / 6')]
s.text('Balanced accuracy (%)',279,141,355,25,15,MUTED,True);s.text('Broken ooids\nrecovered',771,134,148,43,15,MUTED,True)
for i,(label,value,count) in enumerate(rows):
 y=192+i*52;s.text(label,40,y,233,30,19,NAVY,i==3);s.rect(280,y+2,395,23,LIGHT);s.rect(280,y+2,395*value/100,23,TEAL if i==3 else '7A9EAD');s.text(f'{value:.1f}',690,y,73,30,20,TEAL if i==3 else NAVY,True);s.text(count,800,y,100,30,21,RED,i==3)
s.rect(40,412,880,33,LIGHT);s.text('Full model: 83.5% balanced accuracy · 92.1% overall accuracy',54,417,850,26,18,NAVY,True)
s.end()

s=Slide('A modest BA gain comes with lower overall accuracy','12 / Baseline comparison',61,
    'The comparison shows a tradeoff. Across ten paired stratified splits, the hierarchy has a mean balanced accuracy of 75.51 percent compared with 72.83 percent for the flat model. However, its overall accuracy falls from 93.33 to 88.79 percent. These are means and standard deviations across the same ten splits. The balanced-accuracy gain is not statistically significant in the paired t-test or Wilcoxon test. The overall-accuracy decrease has a nominal paired t-test p-value of 0.0098. Because the repeated splits overlap, those tests are exploratory rather than definitive evidence of generalization. On the original split, the flat model also has higher balanced accuracy. The hierarchy should therefore be presented as a particular recall tradeoff, not an across-the-board improvement.',
    'Show both metrics. Say clearly that BA superiority is not established; Backup C gives the tests.',
    'Source: saved ten-split results; means ± sample SD. Original-split BA: manuscript Results.')
s.text('Same ten splits · mean ± standard deviation',40,143,880,30,18,MUTED)
xs=[56,355,630];widths=[280,240,270]
s.rect(40,188,880,42,NAVY)
for t,x,w in zip(['Model','Balanced accuracy','Overall accuracy'],xs,widths):s.text(t,x,198,w,27,18,WHITE,True)
for i,row in enumerate([['Flat ResNet-18','72.83 ± 7.96%','93.33 ± 1.53%'],['Hierarchy + TTA','75.51 ± 6.00%','88.79 ± 3.55%']]):
 y=230+i*56;s.rect(40,y,880,56,LIGHT if i==0 else WHITE)
 for t,x,w in zip(row,xs,widths):s.text(t,x,y+16,w,32,22,NAVY if i==0 else TEAL,True)
s.text('BA: +2.68 points; superiority not established.',40,360,880,31,21,TEAL,True)
s.text('OA: −4.54 points; lower in 9 splits, tied in 1.',40,398,880,31,21,RED,True)
s.text('Original BA: flat 86.9% / hierarchy 83.5%. Tests: Backup C; split plot: Backup E.',40,434,880,22,16,MUTED)
s.end()

# Independently verified original-model predictions, never illustrative labels.
verified=json.loads((OUT/'verified-error-analysis.json').read_text())
cm=verified['confusion_matrix']
assert cm == [[431,11,0,18],[3,36,3,0],[0,0,5,1],[3,2,1,15]]
assert sum(map(sum,cm)) == 529
errors={}
for actual,predicted in [('Peloid','Intraclast'),('Intraclast','Peloid')]:
 records=[r for r in verified['records'] if r['label']==actual and r['predicted']==predicted][:2]
 errors[actual]=[]
 for j,r in enumerate(records):
  dst=ASSETS/f'error_{actual.lower()}_{j}.png'
  shutil.copyfile(ROOT/'data/processed/patches'/r['patch_filename'],dst)
  errors[actual].append(dst)
s=Slide('Half the errors cross the peloid–intraclast boundary','13 / Verified error analysis',55,
    'This is the confusion matrix reproduced from the full-model checkpoint on the 529-grain test set, using the same six-view inference procedure. Rows show the true class and columns the prediction. The diagonal contains correct predictions. The largest error direction is 18 peloids predicted as intraclasts; three intraclasts are predicted as peloids. Together these account for 21 of the 42 errors. On the right are actual misclassified test patches from those two directions, not illustrative training images. Similar micritic appearance is one plausible explanation, although this matrix does not by itself establish why each error occurred. The model still recovers five of six broken ooids.',
    'Orient the audience to rows and columns. Point to 18 and 3, then to the corresponding error examples.',
    'Source: verified original checkpoint + 529-grain test split; full model with six-view TTA. Cell values are counts.')
s.text('True class ↓ / Predicted class →',40,144,515,27,16,MUTED)
for j,label in enumerate(['Peloid','Ooid','Broken\nooid','Intraclast']):
 s.text(label,182+j*88,176,86,41,16,NAVY,True)
for i,label in enumerate(classes):
 y=220+i*50;s.text(label,40,y+14,137,30,16,NAVY,True)
 for j,count in enumerate(cm[i]):
  x=178+j*88;color=TEAL if i==j else (RED if (i,j) in [(0,3),(3,0)] else LIGHT)
  s.rect(x,y,83,45,color,True);s.text(str(count),x+20,y+9,63,34,25,WHITE if color!=LIGHT else MUTED,True)
s.text('21 / 42 errors between these two classes',40,431,520,26,20,NAVY,True)
s.line(560,146,560,446,LINE,1)
s.text('Actual model errors',584,144,336, 30,22,NAVY,True)
for i,(actual,predicted) in enumerate([('Peloid','Intraclast'),('Intraclast','Peloid')]):
 y=185+i*132;s.text(actual+' → '+predicted,584,y,336,26,18,RED,True)
 for j,path in enumerate(errors[actual]):s.pic(path,584+j*110,y+30,92,92)
s.end()

s=Slide('A focused benchmark, with a clear next step','14 / Scope and future work',45,
    'This study is a focused proof of concept on a small geological dataset. The test set contains only six broken ooids, and all material comes from one carbonate succession. The workflow also assumes that expert grain masks are available. These boundaries matter when interpreting the results. The next priority is independent evaluation on other formations and imaging conditions. We also want to examine validation-calibrated routing thresholds and a more complete workflow for assisting petrographic analysis. The broader aim is a reliable tool that supports expert interpretation.',
    'Keep this constructive. Explain what the current study establishes and what comes next.',
    'Source: manuscript Dataset and Conclusion.')
s.text('Current scope',40,151,410,40,24,NAVY,True);s.text('Next steps',500,151,410,40,24,TEAL,True)
for i,(left,right) in enumerate([('One carbonate succession','Independent geological datasets'),('Six broken ooids in the test set','More minority-class examples'),('Expert-provided grain masks','A broader assisted workflow')]):
 y=214+i*72;s.rect(40,y,408,55,LIGHT,True);s.text(left,54,y+13,380,30,19,NAVY);s.arrow(457,y+19, 30);s.rect(500,y,420,55,LIGHT,True);s.text(right,514,y+13,390,30,19,TEAL)
s.end()

s=Slide('Geological structure + attention to rare grains','15 / Conclusions',41,
    'To conclude, our study combines a geological hierarchy with imbalance-aware learning. First, three binary decisions organize the task around meaningful grain groups. Second, targeted sampling and staged training improve minority recovery within that hierarchy. Third, repeated evaluation is essential because rare-class results can change substantially with the split. The full model reports 83.5 percent balanced accuracy and recovers five of the six broken ooids on the original test set. Thank you for your attention. I welcome your questions.',
    'Finish on the three messages. Pause and invite questions; keep this slide visible.',
    'Source: manuscript Table II and Conclusion.')
for i,(n,t) in enumerate([('01','Use the geological decision structure.'),('02','Make minority grains visible during training.'),('03','Evaluate beyond a single favourable split.')]):
 y=153+i*72;s.text(n,40,y,60, 50, 30,TEAL,True);s.text(t,118,y+3,795, 50,25,NAVY,True)
s.rect(40,382,880,  60,NAVY,True);s.text('Thank you · Questions',58,397,500,36,25,WHITE,True);s.text('musavir.muradi@gmail.com',620,405,282,25,16,WHITE)
s.end()

s=Slide('Selected references','References',0,
    'References supporting the slides. Keep this available after the conclusion; it does not need to be read during the talk.',
    'Use short source citations in the slide footers; the full bibliography remains in the paper.')
refs=[
 'Flügel, E. (2010). Microfacies of Carbonate Rocks (2nd ed.). Springer.',
 'Gallois, A., Bosence, D., & Burgess, P. (2018). Brackish to hypersaline facies in lacustrine carbonates. Facies, 64, Article 12.',
 'He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. CVPR, 770–778.',
 'Lin, T.-Y., et al. (2020). Focal loss for dense object detection. IEEE TPAMI, 42(2), 318–327.',
 'Brodersen, K. H., et al. (2010). The balanced accuracy and its posterior distribution. ICPR, 3121–3124.',
 'Shanmugam, D., et al. (2021). Better aggregation in test-time augmentation. ICCV, 1214–1223.'
]
for i,t in enumerate(refs):s.text(t,40,145+i*49,880,46,15,NAVY)
s.end()

s=Slide('Full ablation results','Backup A / Quantitative detail',0,
    'Use this slide if asked about the per-class tradeoffs. The values reproduce Table II of the paper. Balanced accuracy is the mean of the four recalls. The staged configuration improves broken-ooid and intraclast recall relative to the preceding row, while reducing peloid and ooid recall.',
    'Do not present routinely. Use only to answer a relevant question.',
    'Source: manuscript Table II. All entries are percentages.')
headers=['Configuration','Peloid','Ooid','Broken','Intraclast','BA','OA'];xs=[52,332,430,518,616,733,829];widths=[267,92,82, 90,105,90,80]
s.rect(40,152,880,46,NAVY)
for h,x,w in zip(headers,xs,widths):s.text(h,x,163,w, 30,16,WHITE,True)
tab=[['Hierarchy','96.1','78.6','16.7','61.9','63.3','92.4'],['+ Oversampling','98.7','83.3','66.7','61.9','77.7','95.7'],['+ Oversampling + TTA','98.7','88.1','66.7','66.7','80.0','96.2'],['Full staged model','93.7','85.7','83.3','71.4','83.5','92.1']]
for i,row in enumerate(tab):
 y=198+i*52;s.rect(40,y,880,52,LIGHT if i%2==0 else WHITE)
 for t,x,w in zip(row,xs,widths):s.text(t,x,y+15,w,30,16,TEAL if i==3 else NAVY,i==3)
s.end()

s=Slide('Training and inference at a glance','Backup B / Reproducibility',0,
    'The paper uses a shared ImageNet-initialized ResNet-18, three 512-to-128-to-1 heads, dropout of 0.3, and AdamW with weight decay of 0.0001. Four phases use 10, 15, 15, and 10 epochs. The learning rates are 0.001, 0.0001, 0.0001, and 0.00001. Broken ooids are repeated 15 times in the ooid-like sampling pool. Routing thresholds are fixed at 0.5. Focal-loss balancing parameters are defined per head. The implementation averages head logits across the six inference transformations before routing.',
    'Use this slide for specific implementation questions. The details need not be memorised.',
    'Source: manuscript Method; scripts/exp_combined.py; src/models/focal_loss.py.')
items=[('Input','Masked 96 × 96 RGB patches'),('Backbone / heads','ResNet-18 / 512 → 128 → 1'),('Optimizer','AdamW · weight decay 0.0001'),('Batch / dropout','32 / 0.3'),('Oversampling','15× broken-ooid repetition in the ooid-like pool'),('Focal loss','γ = 2; α = 0.25 / 0.50 / 0.75'),('Epochs / thresholds','10 + 15 + 15 + 10 / 0.5 at each head')]
for i,(a,b) in enumerate(items):
 y=145+i*43;s.text(a,40,y,238, 30,18,TEAL,True);s.text(b,292,y,620, 30,18,NAVY);s.line(40,y+36,920,y+36,LINE,1)
s.end()

s=Slide('Paired results: the gain is metric-dependent','Backup C / Statistical comparison',0,
    'For balanced accuracy, the two-sided paired t-test gives p = 0.0868 and the two-sided Wilcoxon signed-rank test gives p = 0.1309. The hierarchy wins seven of ten splits. These results do not establish a BA advantage at the conventional 0.05 level. For overall accuracy, the paired t-test gives p = 0.0098 and the Wilcoxon test gives p = 0.0039; the hierarchy loses nine splits and ties one. Thus the nominal tests indicate an OA decrease. These are exploratory, uncorrected paired tests on overlapping stratified splits. Pairing matches the methods within each split, but it does not make the splits independent. We should not treat these p-values as definitive population-level evidence.',
    'If asked whether the model is better, answer: higher mean BA here, lower OA, and no established BA superiority.',
    'Source: results/repeated_comparison/summary.json; recomputed two-sided paired tests.')
s.rect(40,146,880,42,NAVY)
for t,x,w in [('Metric',55,250),('Paired t p',332,180),('Wilcoxon p',525,185),('Hierarchy wins',730,177)]:s.text(t,x,156,w,26,17,WHITE,True)
for i,row in enumerate([['Balanced accuracy','0.0868','0.1309','7 / 10'],['Overall accuracy','0.0098','0.0039','0 / 10; 1 tie']]):
 y=188+i*55;s.rect(40,y,880,55,LIGHT if i==0 else WHITE)
 for t,x,w in zip(row,[55,332,525,730],[250,180,185,177]):s.text(t,x,y+15,w, 30,19,NAVY,True)
s.text('BA gain: not significant at 0.05 in either test.',40,317,880,32,22,TEAL,True)
s.text('OA decrease: nominally significant in both tests.',40,354,880,32,22,RED,True)
s.rect(40,399,880, 46,LIGHT,True)
s.text('Exploratory, uncorrected tests: repeated splits overlap and are not independent.',53,411,854,25,17,MUTED)
s.end()

s=Slide('Questions we expect','Backup D / Discussion',0,
    'Why a hierarchy? It provides a geological organization of the task and a dedicated intact-versus-broken decision. Why ResNet-18? It gives a compact pretrained backbone for a small dataset; we do not claim it is the optimal architecture. Does the hierarchy always beat a flat model? No. The original split favours the flat model on balanced accuracy, while the repeated comparison gives the hierarchy a modestly higher mean. Can it run on a new thin section automatically? The evaluated workflow uses expert masks and requires further independent evaluation. Did a larger backbone or an ensemble help? No. On the original split an EfficientNet variant reached 59.0 per cent balanced accuracy and a five-model ensemble reached 73.5 per cent, both below the hierarchical model at 83.5 per cent, so capacity was not the limiting factor.',
    'Answer directly in one or two sentences, then add detail if requested.')
qas=[('Why hierarchical?','Dedicated decisions aligned with geological groups.'),('Why ResNet-18?','A compact backbone with pretrained visual features.'),('Bigger backbone or an ensemble?','No: EfficientNet 59.0% BA, five-model ensemble 73.5% BA, against 83.5% here.'),('Always better than flat?','No; performance depends on the split and metric.'),('Ready for unseen thin sections?','Independent evaluation is the next step.')]
for i,(q,a) in enumerate(qas):
 y=140+i*62;s.text(q,40,y,880,28,21,TEAL,True);s.text(a,40,y+31,880,26,17,NAVY)
s.end()

s=Slide('The tradeoff is visible on individual paired splits','Backup E / Split-by-split changes',0,
    'Each point is hierarchy minus flat performance on one matched split, in percentage points. Positive values favour the hierarchy. The left panel shows balanced accuracy: seven gains and three losses. The right panel shows overall accuracy: nine losses and one tie. The vertical zero line makes the direction clear. This is a descriptive view of the same ten comparisons behind the summary table and tests; it is not an additional independent experiment.',
    'Use with Backup C when asked whether the mean hides variability.',
    'Source: results/repeated_comparison/summary.json. Deltas are percentage points; positive favours hierarchy.')
summary=json.loads((ROOT/'results/repeated_comparison/summary.json').read_text())
for left,metric,title,color in [(95,'ba','Balanced accuracy',TEAL),(570,'oa','Overall accuracy',RED)]:
 s.text(title,left,145,335,30,22,color,True)
 s.text('Seed',left-50,177,52,22,16,MUTED)
 for val in [-20,-10,0,10,20]:
  x=left+(val+20)*8;s.line(x,193,x,403,NAVY if val==0 else LINE,2 if val==0 else 1)
  s.text(str(val),x-10,410,42,23,16,MUTED)
 for i,row in enumerate(summary['rows']):
  y=204+i*20;delta=(row['hier_'+metric+'_tta']-row['flat_'+metric])*100
  s.text(str(row['seed']),left-40,y-9,35,22,16,MUTED)
  s.line(left+160,y,left+(delta+20)*8,y,color,2)
  s.rect(left+(delta+20)*8-4,y-4,8,8,color)
 s.text('Hierarchy − flat (percentage points)',left,435,350,22,16,MUTED)
s.end()

s=Slide('Validation selects the checkpoint across all four phases','Backup F / Observed training progression',0,
    'This is the recorded validation balanced accuracy from the original combined-model training history. The coloured regions mark the four scheduled phases. The best validation score is approximately 82.7 percent at global epoch 28, during Phase 3. The evaluation therefore uses the best-validation checkpoint, rather than the epoch-50 state. This curve describes the observed run. It does not by itself prove the benefit of staged training; the ablation comparison is the relevant comparative evidence. The checkpoint used for the verified test matrix was independently re-evaluated.',
    'Explain the vertical marker before discussing the phase changes. Do not call this a test-set curve.',
    'Source: checkpoints/exp_combined/training_history.json; global epoch = position in the 50-epoch history.')
history=json.loads((ROOT/'checkpoints/exp_combined/training_history.json').read_text())['history']
values=[r['val_ba']*100 for r in history];best=max(range(len(values)),key=values.__getitem__)
x0,y0,plotw,ploth=105,190,780,210
for start,end,title,color in [(1,10,'1 · Heads','EEF4F7'),(11,25,'2 · Head 1','E3F2F1'),(26,40,'3 · Heads 2+3','F9F0E4'),(41,50,'4 · Joint','F3E8EC')]:
 left=x0+(start-1)/50*plotw;wid=(end-start+1)/50*plotw
 s.rect(left,y0,wid,ploth,color);s.text(title,left+8,151,wid-12,30,16,NAVY,True)
for val in [55,65,75,85]:
 y=y0+ploth-(val-55)/30*ploth;s.line(x0,y,x0+plotw,y,LINE,1);s.text(str(val)+'%',45,y-10,56,23,16,MUTED)
for ep in [1,10,20,30,40,50]:
 x=x0+(ep-.5)/50*plotw;s.text(str(ep),x-6,408,40,23,16,MUTED)
for i in range(1,len(values)):
 s.line(x0+(i-.5)/50*plotw,y0+ploth-(values[i-1]-55)/30*ploth,x0+(i+.5)/50*plotw,y0+ploth-(values[i]-55)/30*ploth,NAVY,2)
bx=x0+(best+.5)/50*plotw;by=y0+ploth-(values[best]-55)/30*ploth
s.line(bx,by,bx,y0+ploth,TEAL,1);s.rect(bx-5,by-5,10,10,TEAL)
s.text(f'Best: {values[best]:.1f}% · epoch {best+1}',580,225,290,29,19,TEAL,True)
s.text('Validation balanced accuracy',40,123,700,25,16,MUTED)
s.text('Epoch',435,433,150,23,16,MUTED)
s.end()

s=Slide('Class weights and loss reduction are explicit','Backup G / Exact training conventions',0,
    'The binary focal implementation assigns alpha to label one and one minus alpha to label zero. Head 1 weights peloids by 0.25 and non-peloids by 0.75. Head 2 uses equal weights. Head 3 weights intact ooids by 0.75 and broken ooids by 0.25. Therefore the Stage 3 alpha setting does not itself favour broken ooids; their sampling exposure is increased separately. Gamma equals two for all heads. Each head’s loss is averaged over its eligible examples in the batch, and the active head means are added with equal coefficients. Only Head 1 is active in Phase 2, and only Heads 2 and 3 in Phase 3. The backbone stays trainable in Phase 3. Freezing parameters does not stop BatchNorm running-statistic updates under model.train().',
    'Use for questions about the target convention, loss weighting, masked gradients, or frozen parameters.',
    'Source: src/models/focal_loss.py; src/data/dataset_new.py; scripts/exp_combined.py.')
s.rect(40,145,880,43,NAVY)
for x,t,w in [(54,'Head',95),(177,'Target 1 / weight α',328),(544,'Target 0 / weight 1 − α',365)]:s.text(t,x,156,w,28,18,WHITE,True)
for i,row in enumerate([['1','Peloid / 0.25','Non-peloid / 0.75'],['2','Ooid-like / 0.50','Intraclast / 0.50'],['3','Intact ooid / 0.75','Broken ooid / 0.25']]):
 y=188+i*47;s.rect(40,y,880,47,LIGHT if i%2==0 else WHITE)
 for t,x,w in zip(row,[54,177,544],[95,328,365]):s.text(t,x,y+12,w,29,20,NAVY,True)
s.text('Per head: mean focal loss over eligible examples.',40,351,880,32,22,TEAL,True)
s.text('Total: sum the active head means. All heads use γ = 2.',40,391,880,32,22,NAVY,True)
s.text('Phase 3 updates the backbone; frozen parameters do not freeze BatchNorm statistics.',40,432,880,24,16,MUTED)
s.end()

s=Slide('The shared feature vector feeds three independent heads','Backup H / Architecture detail',0,
    'A 96 by 96 RGB patch enters an ImageNet-initialized ResNet-18 with its original classifier removed. The 512-dimensional feature vector feeds three independent multilayer perceptrons. Each head has a 128-unit hidden layer, ReLU, dropout of 0.3, and a single logit. Training masks determine which examples contribute to each loss. At inference, sigmoid outputs are routed through the geological tree. The heads do not pass their outputs as inputs to one another.',
    'Use this diagram to distinguish shared features, masked training supervision, and inference routing.',
    'Source: src/models/hierarchical_model.py; manuscript Method.')
s.pic(chosen['Ooid'][1],40,236,105,105);s.text('96 × 96 RGB',40,354,140,28,16,MUTED)
s.arrow(155,278,35);s.rect(200,220,212,132,NAVY,True);s.text('ResNet-18',218,242,180,40,27,WHITE,True);s.text('ImageNet weights',218,304,178,30,16,WHITE)
s.arrow(425,278,35);s.rect(471,231,133,110,LIGHT,True);s.text('512-D',488,251,103,40,27,TEAL,True);s.text('features',488,300,106,30,17,MUTED)
s.line(615,286,638,286,TEAL);s.line(638,183,638,389,TEAL)
for i,t in enumerate(['Peloid / non-peloid','Ooid-like / intraclast','Intact / broken ooid']):
 y=155+i*103;s.line(638,y+30,665,y+30,TEAL);s.rect(665,y,255,62,LIGHT,True);s.text(t,680,y+10,228,26,18,NAVY,True);s.text('512 → 128 → 1',680,y+38,224,20,16,MUTED)
s.end()

pdf.save()
# Keep references visible; hide only the optional backup material.
for slide in list(prs.slides)[17:]:
    slide._element.set('show', '0')
prs.save(OUT/(DECK_NAME+'.pptx'))
(OUT/'slide-manifest.json').write_text(json.dumps(notes,indent=2,ensure_ascii=False))
md=['# Speaker notes — UBMK 2026','',
    '16 main slides · 15-minute target · 5 minutes reserved for questions. Slide 17 is visible references; slides 18–25 are optional hidden backup.',
    '', 'The timings include pauses and pointing to figures. Rehearse aloud rather than reading the notes word for word.']
elapsed=0
for n in notes:
    sec=n['seconds']; end=elapsed+sec
    timing=f'{elapsed//60}:{elapsed%60:02}–{end//60}:{end%60:02}' if sec else 'Backup / not timed'
    md+=['',f"## {n['slide']:02}. {n['title'] or prs.core_properties.title}",'',f'**Timing: {timing}**','',n['script'],'',f"**Delivery:** {n['cue']}"]
    elapsed=end
(OUT/'speaker-notes.md').write_text('\n'.join(md))
# A printable rehearsal companion with the same notes embedded in PowerPoint.
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from xml.sax.saxutils import escape
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='TalkTitle',fontName='Arial-Bold',fontSize=18,leading=23,textColor='#'+NAVY,spaceAfter=14))
styles.add(ParagraphStyle(name='TalkBody',fontName='Arial',fontSize=11,leading=17,spaceAfter=10))
styles.add(ParagraphStyle(name='TalkSmall',fontName='Arial',fontSize=10,leading=15,textColor='#'+MUTED,spaceAfter=8))
story=[Paragraph('UBMK 2026 · Speaker notes',styles['TalkTitle']),Paragraph('16 main slides · 15-minute target · 5 minutes for questions. Visible references and eight hidden backup slides follow the timed talk.',styles['TalkBody'])]
elapsed=0
for n in notes:
    sec=n['seconds'];end=elapsed+sec
    timing=f'{elapsed//60}:{elapsed%60:02}–{end//60}:{end%60:02}' if sec else 'Optional backup'
    story.extend([Spacer(1,12),Paragraph(escape(f"{n['slide']:02}. {n['title'] or prs.core_properties.title}"),styles['TalkTitle']),Paragraph(timing,styles['TalkSmall']),Paragraph(escape(n['script']),styles['TalkBody']),Paragraph(escape('Delivery: '+n['cue']),styles['TalkSmall'])])
    elapsed=end
SimpleDocTemplate(str(OUT/'speaker-notes.pdf'),pagesize=(595,842),leftMargin=48,rightMargin=48,topMargin=44,bottomMargin=44).build(story)
(OUT/'layout-checks.json').write_text(json.dumps({'slide_count':len(notes),'talk_seconds':elapsed,'text_boxes_checked':len(layout_checks)},indent=2))
print(f'Created {len(notes)} slides; main talk target {elapsed} seconds; checked {len(layout_checks)} text boxes.')
