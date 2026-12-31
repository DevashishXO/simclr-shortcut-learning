"""Build the 12-slide PowerPoint with editable text and charts drawn from saved scores."""
from io import BytesIO
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
from PIL import Image
import torch
from pptx import Presentation
from pptx.util import Pt
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.dml.color import RGBColor

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root/'03_Code/src'))
from palette import recover

data = root / '04_Results'
source = data/'figures/three_seeds'
scores = pd.read_csv(source/'scores.csv')
runs = pd.read_csv(source/'final_runs.csv')
palette = pd.read_csv(data/'EDA/palette.csv').sort_values('color')
rgb = palette[['R','G','B']].to_numpy(dtype=np.float32)/255
archive = torch.load(root/'colored_mnist_data.pt', weights_only=True, map_location='cpu', mmap=True)
deck = Presentation()
deck.slide_width, deck.slide_height = Pt(960), Pt(540)
deck.core_properties.author = 'Devashish Nagpal'
deck.core_properties.title = 'When Contrastive Encoders Take the Shortcut: Diagnosing Color Bias in SimCLR on Colored MNIST'
ink, teal, rust, slate = '202934', '006963', 'A2401A', '465461'
gray='E5E9EB'


def rect(x,y,w,h,c):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,Pt(x),Pt(y),Pt(w),Pt(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb=RGBColor.from_string(c)
    shape.line.fill.background()
    shape.shadow.inherit=False


def text(x,y,w,h,value,size=17,c=ink,bold=False,align='left',font='Calibri'):
    box=slide.shapes.add_textbox(Pt(x),Pt(y),Pt(w),Pt(h))
    frame=box.text_frame
    frame.word_wrap=True
    frame.auto_size=None
    frame.vertical_anchor=MSO_ANCHOR.MIDDLE
    frame.margin_top=frame.margin_left=frame.margin_bottom=frame.margin_right=0
    frame.text=value
    for p in frame.paragraphs:
        p.alignment={'left':PP_ALIGN.LEFT,'center':PP_ALIGN.CENTER,'right':PP_ALIGN.RIGHT}[align]
        p.line_spacing=1.01
        p.space_before=p.space_after=Pt(0)
        p.font.name=font
        p.font.size=Pt(size)
        p.font.bold=bold
        p.font.color.rgb=RGBColor.from_string(c)
    return box


def sample(index, x, y, size, color=None, split='val'):
    pixels=(archive[split]['images'][index].numpy()+1)/2
    if color is not None:
        a,err=recover(pixels[None],rgb[[3]])
        assert err[0]<1e-6
        pixels=a[0,None]/255*rgb[color,:,None,None]
    image=Image.fromarray(np.rint(pixels.transpose(1,2,0)*255).astype('uint8'))
    buf=BytesIO()
    image.resize((384,384),Image.Resampling.NEAREST).save(buf,format='PNG')
    buf.seek(0)
    slide.shapes.add_picture(buf,Pt(x),Pt(y),Pt(size),Pt(size))


def score(view,tau,key):
    return scores.loc[(scores.view_label==view)&(scores.tau==tau),key+'_pct'].item()


scores=scores.rename(columns={'view':'view_label'})

def page(title=''):
    global slide
    slide=deck.slides.add_slide(deck.slide_layouts[6])
    if title:
        text(34,14,897,54,title,30,font='Georgia')
    text(894,502,36,26,str(len(deck.slides)),15,slate,False,'right')


def center(x,y,w,h,value,size=20,c=ink,bold=False):
    text(x,y,w,h,value,size,c,bold,'center')


def table(x,y,widths,rows,height,colors=None,size=19,emphasis=None):
    for i,row in enumerate(rows):
        assert len(row)==len(widths)
        left=x
        top=y+i*height
        if i==emphasis:
            rect(left,top,sum(widths),height,'EEF4F3')
        for j,(w,v) in enumerate(zip(widths,row)):
            c=colors[j] if colors and i else ink
            text(left+5,top,w-10,height,v,size if i else size-1,c,
                 i==0 or i==emphasis or j==0,'center' if j else 'left')
            left+=w
        if i==0 or i==len(rows)-1:
            rect(x,top+height,sum(widths),1,slate)


def paragraph(y,label,body,h=83):
    text(36,y,885,33,label,22,ink,True)
    text(36,y+34,880,h,body,20)


page()
text(20,34,920,65,'When Contrastive Encoders Take the Shortcut:',36,ink,False,'center','Georgia')
text(20,98,920,52,'Diagnosing Color Bias in SimCLR on Colored MNIST',29,ink,False,'center','Georgia')
sample(4758,292,178,178)
sample(4758,490,178,178,7)
center(22,388,916,42,'Devashish Nagpal (SM26MTECH14001)',23,ink,True)
center(22,433,916,36,'Indian Institute of Technology Hyderabad',21)
center(22,473,916,30,'December 2026',17,slate)

page('Would a classifier call this red 3 a 7?')
text(36,75,882,62,'In the training set, every 3 was purple and every 7 was red. A classifier could get both right by looking at color alone.',22)
d=pd.read_csv(data/'figures/seed42/prediction_examples.csv')
for x,label,col in [(453,'Original 3',None),(707,'Same 3 in red',7)]:
    center(x-45,147,244,32,label,20,ink,True)
    sample(4758,x,184,154,col)
text(36,155,362,44,'A controlled test',23,ink,True)
text(36,204,355,127,'I changed only the foreground of held-out image 4758 and kept both classifiers fixed. Each used a SimCLR encoder trained at τ = 0.2 with seed 42.',19)
for i,(key,label) in enumerate([('preserved','Color preserved in training'),('randomized','Color randomized in training')]):
    y=346+i*38
    text(36,y,368,38,label,20,ink,True)
    for x,condition in [(453,'Original'),(707,'Red')]:
        pred=d.loc[(d.digit==3)&(d.condition==condition),key].item()
        center(x-45,y,244,38,f'Predicts {pred}',21,teal if pred==3 else rust,True)
rect(36,431,883,1,gray)
text(36,440,855,70,'Research question: How does temperature (τ) affect the digit and color information SimCLR retains? When does a classifier rely on color?',20,ink,True)

page('Validation and test share the same handwriting')
text(36,72,886,62,'The supplied dataset contains 80,000 images but only 70,000 distinct strokes. The validation and test digits match at every one of the 10,000 positions.',21)
for j,index in enumerate(palette.sort_values('digit').val_test_index):
    x=166+j*76
    sample(index,x,153,71)
    sample(index,x,230,71,split='test')
text(36,153,126,71,'Validation',20,ink,True)
text(36,230,126,71,'Test',20,ink,True)
text(36,315,424,37,'How I recovered color',22,ink,True)
text(486,315,440,37,'How I kept the splits separate',22,ink,True)
text(36,357,416,139,'The file colored_mnist_data.pt has no color labels. RGB peaks revealed ten colors, one per digit. Removing each color recovered the stroke, which I could then render in all ten colors.',19)
text(486,357,432,139,'I held out validation and test together. From the 60,000 training strokes, I used 54,000 for fitting and 6,000 for development. Every version of a stroke stayed in the same split.',19)

page('Which cues do the two views share?')
text(36,73,890,65,'SimCLR learns to match two views of the same image among other images in a batch. It never sees the digit labels (Chen et al., 2020).',21)
for y,label,body,col in [(155,'Color preserved','Both views keep the original foreground color. Matching colors can help identify a pair.',None),
                         (279,'Color randomized','Each view independently receives a random palette color (80% probability) or gray (20%).',7)]:
    sample(4758,36,y,106)
    center(141,y,43,106,'+',24,slate)
    sample(4758,184,y,106,col)
    text(322,y,591,38,label,23,rust if col is None else teal,True)
    text(322,y+39,597,65,body,20)
text(36,392,888,36,'The examples isolate color. Both settings also rotate, shift and resize the strokes.',18,slate)
text(36,434,855,78,'In the NT-Xent loss, lowering temperature gives more weight to similar competing images (Wang & Liu, 2021). I tested whether the effect depends on shared color.',20)

page('How I measured digit and color information')
text(36,73,889,41,'3 temperatures (0.05, 0.2, 1.0)  ×  2 color settings  ×  3 seeds  =  18 SimCLR runs',22,ink,True)
text(36,124,890,87,'I trained each ResNet-18 with a 3 × 3 input convolution for three epochs using AdamW, 128 images per batch and 1,263 updates. I then removed the projection head and froze the encoder.',20)
text(36,215,882,58,'Each linear probe predicts a class using a weighted sum of the 512 frozen features plus a bias. I fitted three probes per encoder.',20)
rect(36,289,884,1,gray)
text(36,302,420,35,'What can the probes recover?',21,ink,True)
text(490,302,430,35,'Does the classifier rely on color?',21,ink,True)
text(36,342,415,100,'I recolored 2,000 training strokes in ten colors each and fitted two probes. One predicted the digit. The other predicted the palette entry.',19)
text(490,342,427,100,'A third probe learned digits from the original 2,000 images. I kept it fixed and tested each stroke in its original color, nine conflicting colors and gray.',19)
text(36,450,845,61,'Every model saw the same 2,000 held-out strokes at evaluation. The nine alternative colors per stroke produced 18,000 synthetic conflicts.',19,slate)


def bars(keys,metric):
    for x,label,v,c in [(36,'Color preserved','preserve',rust),(493,'Color randomized','invariant',teal)]:
        text(x,155,423,42,label,23,c,True)
        for i,(name,t,k) in enumerate(keys):
            y=219+62*i
            text(x,y-9,114,39,name,19)
            val=score(v,t,k)
            rect(x+114,y,226,23,gray)
            rect(x+114,y,226*val/100,23,c)
            text(x+347,y-9,83,39,f'{val:.1f}%',19,c,True)
        if metric:
            text(x,384,425,45,metric[v],21,c,True)


page('Temperature mattered most with shared color')
text(36,75,885,66,'Each stroke appeared in all ten colors during probe training and testing. Color alone could no longer predict the digit. Bars show means over three seeds.',20)
bars([(f'τ = {t}',t,'digit') for t in [.05,.2,1.]],{'preserve':'Change of −33.45 percentage points','invariant':'Change of +1.26 percentage points'})
text(36,443,853,67,'From τ = 0.05 to 1.0, accuracy fell with preserved color and rose slightly with randomized color. All three seeds (42, 137 and 271) showed this pattern.',20)

page('Familiar colors hid a large drop in accuracy')
text(36,72,890,69,'At τ = 0.2, I tested each fixed digit probe trained on the original colors. Only the foreground changed across tests. Bars show mean digit accuracy over three seeds.',20)
bars([(name,.2,k) for name,k in [('Original','aligned'),('Conflicting','conflict'),('Grayscale','gray')]],None)
text(36,389,882,36,'Which digit did the classifier choose after recoloring?',22,ink,True)
text(36,430,855,80,'With preserved color, 96.92% of predictions on conflicting images matched the digit associated with the new color. With randomized color, only 0.64% did.',21)

page('Decoding color and relying on it are different')
text(36,76,884,85,'With preserved colors, palette accuracy stayed near 100%. After randomization, could a probe still identify color? Would a digit classifier trained on original colors follow it?',21)
table(36,176,[168,211,234,273],[['Temperature','Preserved: color','Randomized: color','Randomized: follows color']]+[
    [f'τ = {t}',f"{score('preserve',t,'palette'):.2f}%",f"{score('invariant',t,'palette'):.2f}%",f"{score('invariant',t,'follows_color'):.2f}%"] for t in [.05,.2,1.]],49,[ink,rust,teal,ink],20,1)
text(36,381,888,59,'The middle columns give palette accuracy. The last shows how often the digit probe followed the substituted color on conflicts. All values are three-seed means.',18,slate)
text(36,445,851,65,'After randomization at τ = 0.05, palette accuracy was 73.21% (chance is 10%). Only 1.07% of conflicting predictions followed the color.',20,ink,True)

page('Even random features reveal the palette')
text(36,74,889,68,'I used the same probe protocol for each encoder. The two reference models use seed 42. SimCLR rows show three-seed means at τ = 0.2. All scores are percentages.',20)
rows=[['Encoder','Digit','Palette','Original','Conflict','Gray']]
for name,v in [('Random weights','random'),('Supervised (1 epoch)','supervised'),('SimCLR, preserved','preserve'),('SimCLR, randomized','invariant')]:
    row=scores[(scores.view_label==v)&((scores.tau==.2)|scores.tau.isna())].iloc[0]
    rows.append([name]+[str(Decimal(str(round(row[k+'_pct'],10))).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP)) for k in ['digit','palette','aligned','conflict','gray']])
table(36,150,[265,115,128,132,130,116],rows,45,size=19)
text(36,384,889,55,'Digit and palette probes saw all colors during fitting. The last three columns use the digit probe fitted on the original pairings.',18,slate)
text(36,445,855,66,'Random features gave 99.77% palette accuracy. A high palette score alone tells me little about whether a digit classifier relies on color.',20,ink,True)

page('The temperature pattern held across three seeds')
text(36,75,885,64,'For each training seed, I subtracted digit accuracy at τ = 0.05 from accuracy at τ = 1.0. Negative values represent a drop in percentage points.',21)
table(36,161,[149,175,185],[['Seed','Preserved','Randomized'],['42','−33.07','+0.79'],['137','−33.18','+1.59'],['271','−34.10','+1.40'],['Mean ± SD','−33.45 ± 0.57','+1.26 ± 0.42']],48,[ink,rust,teal],19,4)
text(575,154,350,40,'What changed?',21,ink,True)
text(575,196,350,75,'Initial weights, image order and random views varied across runs.',19)
text(575,273,350,40,'What stayed fixed?',21,ink,True)
text(575,314,355,90,'The split, probe examples, training budget and all six experimental conditions stayed the same.',19)
text(36,420,854,93,'I added seeds 137 and 271 after evaluating seed 42 on the held-out sample. The sample standard deviation (SD) measures training variation on the same 2,000 strokes.',20)

page('Why might shared color change the result?')
paragraph(77,'Shared color narrows the choices',
          'A purple image can rule out many candidates by color. Several other purple digits still compete for the match, so handwriting may help distinguish them.',63)
paragraph(193,'Lower temperature gives similar competitors more weight',
          'For two competitors 0.1 apart in similarity, the ratio of their weights is exp(0.1 / τ). It is 7.39 at τ = 0.05 and 1.11 at τ = 1.0. A lower temperature may encourage finer distinctions within a color group.',89)
paragraph(333,'Independent colors make the stroke a more reliable cue',
          'The two views still share handwriting even when their colors differ. This could explain why digit accuracy remained high across temperatures.',65)
text(36,445,855,67,'This explanation draws on Robinson et al. (2021) and Xue et al. (2023). I measured predictions and feature accessibility. The learning mechanism remains a hypothesis.',17,slate)

page('What I learned and what I would test next')
text(36,74,887,67,'Raising temperature reduced digit decoding by 33.45 percentage points when views shared color. With randomized colors, accuracy stayed above 95%.',21,ink,True)
text(36,153,424,36,'What I learned from the data',21,ink,True)
text(488,153,434,36,'Limits and future work',21,ink,True)
text(36,192,419,166,'The split audit exposed repeated handwriting. I kept those pairs together and used them to test predictions on the same stroke. Recoloring showed when a classifier followed color, even when the encoder retained digit information.',19)
text(488,192,435,166,'Three epochs and three seeds cover early learning on one synthetic palette. The colors differ in brightness as well as hue. I would vary how often digits appear in other colors during training and repeat the same paired tests.',19)
rect(36,377,886,1,gray)
text(36,383,881,29,'Selected references',17,ink,True)
text(36,418,425,96,'Chen et al. (2020). A Simple Framework for Contrastive Learning of Visual Representations. ICML.\nWang & Liu (2021). Understanding the Behaviour of Contrastive Loss. CVPR.',15,slate)
text(488,418,405,96,'Robinson et al. (2021). Can Contrastive Learning Avoid Shortcut Solutions? NeurIPS.\nXue et al. (2023). Which Features Are Learnt by Contrastive Learning? ICML.',15,slate)

assert len(deck.slides)==12
blue = RGBColor.from_string('20577E')


def find(n, prefix):
    return next(s for s in deck.slides[n-1].shapes if s.has_text_frame and s.text.startswith(prefix))


def label(n, title, x, y, width, right=False):
    frame = deck.slides[n-1].shapes.add_textbox(Pt(x), Pt(y), Pt(width), Pt(24)).text_frame
    frame.margin_top = frame.margin_bottom = frame.margin_left = frame.margin_right = 0
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = frame.paragraphs[0]
    p.text = title
    p.alignment = PP_ALIGN.RIGHT if right else PP_ALIGN.LEFT
    p.font.name, p.font.size, p.font.bold = 'Calibri', Pt(15 if right else 17), True
    p.font.color.rgb = blue


def top(n, prefix, y):
    s = find(n, prefix)
    s.top = Pt(y)
    s.text_frame.vertical_anchor = MSO_ANCHOR.TOP
    return s


def replace(s, old, new):
    r = s.text_frame.paragraphs[0].runs[0]
    assert old in r.text
    r.text = r.text.replace(old, new)


for n in range(3, 12):
    topic = {3:'Dataset', 4:'Methodology', 5:'Methodology', 11:'Discussion'}.get(n, 'Results')
    label(n, topic, 744, 503, 154, True)

# On the two mixed-topic slides, keep labels next to their own paragraphs.
label(2,'Motivation',36,62,200)
top(2,'In the training',86)
find(2,'A controlled').top = Pt(151)
replace(top(2,'I changed',192),'image 4758','image #4758')
label(2,'Problem statement',36,435,280)
replace(top(2,'Research question',461),'Research question: ','')
replace(top(3,'The supplied',73),'The supplied dataset','The Colored MNIST dataset')
replace(top(3,'The file',351),'The file colored_mnist_data.pt','The Colored MNIST dataset from my source')
top(3,'I held out',351)
for prefix,y in [('Both views',192),('Each view',316)]:
    top(4,prefix,y)
for prefix in ['I recolored','A third probe']:
    top(5,prefix,337)
top(7,'With preserved color,',426)
top(10,'Initial weights',193)
top(10,'The split,',313)
for prefix,y in [('A purple',110),('For two competitors',226),('The two views',366)]:
    top(11,prefix,y)
for prefix in ['What I learned from','Limits and future']:
    find(12,prefix).text_frame.paragraphs[0].font.color.rgb = blue
for prefix in ['The split audit','Three epochs']:
    top(12,prefix,189)
top(12,'Chen et al.',412)
top(12,'Robinson et al.',412)

# Use emphasis only on experimental settings, leaving result colors intact.
params = re.compile(r'τ = 0\.05 to 1\.0|τ = (?:0\.05|0\.2|1\.0)|seed 42|seeds 137 and 271|42, 137 and 271|80% probability|20%|three epochs|128 images per batch|1,263 updates|0\.05, 0\.2, 1\.0')
for n, slide in enumerate(deck.slides,1):
    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        for p in shape.text_frame.paragraphs:
            value = p.text
            if not params.search(value) or n == 12:
                continue
            p.clear()
            pos = 0
            for m in params.finditer(value):
                if m.start() > pos:
                    p.add_run().text = value[pos:m.start()]
                r = p.add_run()
                r.text = m.group()
                r.font.bold = True
                r.font.color.rgb = blue
                pos = m.end()
            if pos < len(value):
                p.add_run().text = value[pos:]

deck.save(root/'06_Slides/FOML.pptx')
