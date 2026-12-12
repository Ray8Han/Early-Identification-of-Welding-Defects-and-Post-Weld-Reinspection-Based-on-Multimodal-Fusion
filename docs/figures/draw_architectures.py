"""Paper-style vector diagrams matching the current V1/V2 implementation.
Run: python docs/figures/draw_architectures.py
Only figure files in this directory are written; no model or data is loaded.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle

OUT = Path(__file__).resolve().parent
plt.rcParams.update({'font.family': 'Arial', 'font.size': 10,
                     'svg.fonttype': 'none', 'pdf.fonttype': 42,
                     'mathtext.fontset': 'dejavusans', 'axes.unicode_minus': False})
INK = '#233248'
MUTED = '#697789'
LINE = '#617186'
SENSOR = ('#EDF4FF', '#5684BF')
AUDIO = ('#EAF7F2', '#479988')
VISUAL = ('#F1EEFA', '#8A75B5')
PHOTO = ('#FFF3E5', '#C48C4D')
FUSION = ('#EAF1F8', '#5C7FA5')
OUTPUT = ('#FBEFF2', '#BC7185')
FIXED = ('#F5F7FA', '#A4AEBA')


def text(ax, x, y, value, size=10, weight='normal', color=INK, ha='center', va='center', **kw):
    return ax.text(x, y, value, fontsize=size, fontweight=weight, color=color,
                   ha=ha, va=va, linespacing=1.4, zorder=5, **kw)


def box(ax, x, y, w, h, title='', sub='', palette=FIXED, frozen=False, size=10.5):
    patch = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.015,rounding_size=0.08',
                          facecolor=palette[0], edgecolor=palette[1], linewidth=1.15,
                          linestyle=(0, (4, 2.5)) if frozen else 'solid', zorder=2)
    ax.add_patch(patch)
    if sub:
        text(ax, x+w/2, y+h*.67, title, size, 'bold')
        text(ax, x+w/2, y+h*.29, sub, size-1.3, color=MUTED)
    elif title:
        text(ax, x+w/2, y+h/2, title, size, 'bold')
    return patch


def panel(ax, x, y, w, h, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle='round,pad=0.0,rounding_size=0.12',
                 facecolor='#FCFDFE', edgecolor='#D8DFE8', linewidth=1, zorder=0))
    text(ax, x+.22, y+h-.26, title, 10, 'bold', color=MUTED, ha='left')


def arrow(ax, points, dashed=False, color=LINE, width=1.2, head=9):
    if len(points)>2:
        ax.plot(*zip(*points[:-1]), color=color, linewidth=width,
                linestyle=(0,(4,3)) if dashed else '-', zorder=1,
                solid_joinstyle='round')
    a = FancyArrowPatch(points[-2], points[-1], arrowstyle='-|>',
                        mutation_scale=head, linewidth=width, color=color,
                        linestyle=(0,(4,3)) if dashed else '-',
                        shrinkA=0, shrinkB=1, zorder=1)
    ax.add_patch(a)


def link(ax, a, b, **kw):
    arrow(ax, [a,b], **kw)


def dot(ax, x, y, color=LINE):
    ax.add_patch(Circle((x,y), .035, facecolor=color, edgecolor='none', zorder=3))


def legend(ax, y):
    x=.62
    for label, pal, frozen in [('Fixed transform', FIXED, False),
                              ('Modality / fusion module', FUSION, False),
                              ('Frozen ImageNet backbone', VISUAL, True)]:
        box(ax,x,y-.085,.36,.17,palette=pal,frozen=frozen)
        text(ax,x+.48,y,label,8.8,ha='left',color=MUTED)
        x += {'Fixed transform':3.0,'Modality / fusion module':4.1,
              'Frozen ImageNet backbone':4.0}[label]


def glyph(ax, x, y, kind, color):
    if kind=='sensor':
        t=np.linspace(0,1,100)
        v=.13*np.sin(2*np.pi*2.4*t)+.035*np.sin(2*np.pi*13*t)
        ax.plot(x+.65*t,y+v,color=color,lw=1.2,zorder=4)
        ax.plot(x+.65*t,y-.27+.09*np.sin(2*np.pi*2.4*t+.5),color=color,lw=.8,alpha=.7,zorder=4)
    elif kind=='audio':
        for i in range(12):
            v=.06+.16*abs(np.sin(i*.8))
            ax.plot([x+i*.055]*2,[y-v,y+v],color=color,lw=1.2,zorder=4)
    elif kind in ('video','photo'):
        for k in [2,1,0]:
            ax.add_patch(Rectangle((x+k*.045,y-.23+k*.045),.53,.39,
                          facecolor='white',edgecolor=color,lw=.8,zorder=4))
        if kind=='video':
            ax.plot([x+.21,x+.34,x+.21,x+.21], [y-.12,y-.03,y+.06,y-.12],color=color,lw=1,zorder=5)
        else:
            ax.plot([x+.06,x+.2,x+.3,x+.42], [y-.14,y+.01,y-.1,y+.03],color=color,lw=.9,zorder=5)


def input_box(ax,x,y,w,h,title,sub,kind,pal):
    box(ax,x,y,w,h,palette=pal)
    glyph(ax,x+.15,y+h*.52,kind,pal[1])
    text(ax,x+.88,y+h*.67,title,10,'bold',ha='left')
    text(ax,x+.88,y+h*.28,sub,8.6,color=MUTED,ha='left')


def token_stack(ax,x,y,label,pal,n=4):
    for i in range(n):
        box(ax,x+i*.20,y,.14,.50,palette=pal)
    text(ax,x+.37,y-.22,label,9,color=MUTED)


def mean_node(ax,x,y,caption):
    ax.add_patch(Circle((x,y),.36,facecolor=FUSION[0],edgecolor=FUSION[1],lw=1.2,zorder=3))
    text(ax,x,y,'mean',9,'bold')
    text(ax,x,y-.62,caption,9.5)


def canvas(height):
    fig,ax=plt.subplots(figsize=(20,height),facecolor='white')
    fig.subplots_adjust(left=0,right=1,bottom=0,top=1)
    ax.set(xlim=(0,20),ylim=(0,height))
    ax.set_aspect('equal')
    ax.axis('off')
    return fig,ax


def save(fig,name):
    for ext in ('svg','pdf','png'):
        file=OUT/f'{name}.{ext}'
        fig.savefig(file,dpi=200,facecolor='white',metadata={'Creator':'Welding multimodal project'})
        assert file.stat().st_size > 1000, file
    plt.close(fig)


def draw_v1():
    fig,ax=canvas(10.5)
    text(ax,.55,10.02,'(a) V1  |  Independent branches with decision-level fusion',21,'bold',ha='left')
    text(ax,.57,9.56,'Handcrafted signal features + frozen visual representations + classical classifiers',11,color=MUTED,ha='left')
    legend(ax,9.17)
    box(ax,.55,8.43,18.9,.45,palette=FIXED)
    text(ax,10,8.655,r'Observation $t=\tau=1$ s (early) or $t=T$ (full)  |  Separate classifier sets are fitted for the two stages',10)
    panel(ax,.55,3.50,15.05,4.63,'PROCESS BRANCHES')
    for x,label in [(1.95,'Observed data'),(5.65,'Feature extraction'),(9.3,'Branch classifier'),(11.83,'Probability')]:
        text(ax,x,7.57,label,9,color=MUTED)
    rows=[(6.71,'Electrical','current + voltage','sensor',SENSOR),
          (5.39,'Audio','mono waveform','audio',AUDIO),
          (4.07,'Video','sampled RGB frames','video',VISUAL)]
    for cy,title,sub,kind,pal in rows:
        input_box(ax,.86,cy-.44,2.25,.88,title,sub,kind,pal)
        link(ax,(3.125,cy),(3.66,cy))
        link(ax,(7.45,cy),(8.02,cy))
        link(ax,(10.65,cy),(11.29,cy))
        box(ax,11.31,cy-.31,1.04,.62,title={'sensor':r'$s_E(t)$','audio':r'$s_A(t)$','video':r'$s_V(t)$'}[kind],palette=pal)
    box(ax,3.68,6.27,3.75,.88,'Statistical descriptors','2 channels x 5 statistics = 10-D',SENSOR)
    box(ax,3.68,4.95,3.75,.88,'MFCC mean + standard deviation','20 coefficients x 2 = 40-D',AUDIO)
    box(ax,3.68,3.63,2.16,.88,'ResNet-18','per frame: 512-D',VISUAL,True)
    box(ax,6.17,3.63,1.26,.88,'Mean pool','512-D',FIXED,size=9.5)
    link(ax,(5.86,4.07),(6.15,4.07),head=7)
    box(ax,8.04,6.27,2.59,.88,'Random Forest','200 trees',SENSOR)
    box(ax,8.04,4.95,2.59,.88,'Scaler + Logistic Reg.','independently fitted',AUDIO,size=10)
    box(ax,8.04,3.63,2.59,.88,'Scaler + Logistic Reg.','independently fitted',VISUAL,size=10)
    # Three probability streams enter an equal-weight decision fusion.
    arrow(ax,[(12.37,6.71),(13.08,6.71),(13.08,5.39),(13.68,5.39)])
    link(ax,(12.37,5.39),(13.68,5.39))
    arrow(ax,[(12.37,4.07),(13.08,4.07),(13.08,5.39),(13.68,5.39)])
    dot(ax,13.08,5.39)
    mean_node(ax,14.06,5.39,r'$(s_E+s_A+s_V)/3$')
    link(ax,(14.44,5.39),(16.25,5.39))
    box(ax,16.27,4.86,3.15,1.06,'Process prediction',r'$s_{\mathrm{proc}}(t)$  :  early / full',OUTPUT,size=11)
    text(ax,17.85,6.23,'EARLY / FULL IDENTIFICATION',9,'bold',color=OUTPUT[1])
    # Post-weld branch and second decision fusion.
    panel(ax,.55,1.57,15.05,1.82,'POST-WELD PHOTO BRANCH')
    cy=2.26
    input_box(ax,.86,cy-.43,2.25,.86,'Photos','up to 5 RGB images','photo',PHOTO)
    box(ax,3.68,cy-.43,2.16,.86,'ResNet-18','per image: 512-D',VISUAL,True)
    box(ax,6.17,cy-.43,1.26,.86,'Mean pool','512-D',FIXED,size=9.5)
    box(ax,8.04,cy-.43,2.59,.86,'Scaler + Logistic Reg.','photo branch',PHOTO,size=10)
    box(ax,11.31,cy-.31,1.04,.62,r'$s_I$',palette=PHOTO)
    for a,b in [((3.125,cy),(3.66,cy)),((5.86,cy),(6.15,cy)),((7.45,cy),(8.02,cy)),((10.65,cy),(11.29,cy)),((12.37,cy),(13.68,cy))]: link(ax,a,b)
    mean_node(ax,14.06,cy,r'$(s_{\mathrm{proc}}(T)+s_I)/2$')
    arrow(ax,[(17.85,4.84),(17.85,3.46),(14.06,3.46),(14.06,2.64)])
    text(ax,16.0,3.70,r'Full process only: $s_{\mathrm{proc}}(T)$',9,color=LINE)
    link(ax,(14.44,cy),(16.25,cy))
    box(ax,16.27,cy-.53,3.15,1.06,'Post-weld reinspection',r'$s_{\mathrm{review}}$',OUTPUT,size=11)
    text(ax,17.85,3.08,'FINAL QUALITY ASSESSMENT',9,'bold',color=OUTPUT[1])
    box(ax,.55,.38,18.9,.85,palette=FIXED)
    text(ax,.80,.93,'TRAINING & DECISION RULE',9,'bold',color=MUTED,ha='left')
    text(ax,.80,.64,'Weld-level labels supervise each classifier independently. Fusion has no learned parameters; ResNet-18 stays frozen.',9.5,ha='left')
    text(ax,19.17,.64,'Validation selects one threshold per stage.',9.1,color=MUTED,ha='right')
    save(fig,'v1_architecture')


def draw_v2():
    fig,ax=canvas(12.8)
    text(ax,.55,12.33,'(b) V2  |  Trainable multimodal process fusion and photo cross-attention',20,'bold',ha='left')
    text(ax,.57,11.89,'Neural signal encoders + projected visual tokens + a shared process Transformer + joint stage supervision',10.7,color=MUTED,ha='left')
    legend(ax,11.48)
    link(ax,(12.00,11.48),(12.48,11.48),dashed=True,color=OUTPUT[1])
    text(ax,12.63,11.48,'Training supervision',8.8,ha='left',color=MUTED)
    panel(ax,.55,6.08,18.9,5.12,r'PROCESS NETWORK  $f_\theta(X_{\leq t})$')
    text(ax,19.17,10.92,r'Two passes with shared $\theta$:  $t=\tau=1$ s and $t=T$  |  Each pass receives only its observed prefix',9,color=MUTED,ha='right')
    for cy,title,sub,kind,pal in [(10.03,'Electrical','0.4 s windows; 2 x 4','sensor',SENSOR),
                                (8.58,'Log-Mel','segments: 1 x 64 x 32','audio',AUDIO),
                                (7.13,'Video','RGB frames at 4 fps','video',VISUAL)]:
        input_box(ax,.86,cy-.45,2.3,.90,title,sub,kind,pal)
        link(ax,(3.18,cy),(3.65,cy))
        link(ax,(6.87,cy),(7.36,cy))
        token_stack(ax,7.41,cy-.17,{'sensor':r'$N_E\!\times\!128$','audio':r'$N_A\!\times\!128$','video':r'$N_V\!\times\!128$'}[kind],pal)
        link(ax,(8.35,cy),(9.03,cy))
    box(ax,3.67,9.58,3.18,.9,'1D-CNN encoder','Conv 2 -> 32 -> 64; GN + GELU\nGlobal avg. pool; FC 64 -> 128',SENSOR,size=10)
    box(ax,3.67,8.13,3.18,.9,'2D-CNN encoder','Conv 1 -> 16 -> 32; GN + GELU\nPool (4,1); FC 128 -> 128',AUDIO,size=10)
    box(ax,3.67,6.68,1.79,.9,'ResNet-18','512-D / frame',VISUAL,True,size=10)
    box(ax,5.76,6.68,1.09,.9,'Linear','512 -> 128',VISUAL,size=9)
    link(ax,(5.48,7.13),(5.74,7.13),head=7)
    # Token sequence assembly with actual timestamps, not frame-index positions.
    box(ax,9.05,6.60,2.75,3.98,palette=FUSION)
    text(ax,10.425,10.22,'Token assembly',11,'bold')
    text(ax,10.425,9.66,'+ modality embedding',9.2)
    text(ax,10.425,9.29,'+ actual-time encoding',9.2)
    text(ax,10.425,8.77,'Concatenate all streams',9.2)
    for j,pal in enumerate((SENSOR,AUDIO,VISUAL)):
        for k in range(3): box(ax,9.38+(j*3+k)*.22,8.18,.15,.36,palette=pal)
    box(ax,9.40,7.53,2.05,.37,'Prepend [PROC]',palette=FIXED,size=9)
    text(ax,10.425,7.06,'Padding mask',9.2,color=MUTED)
    text(ax,10.425,6.79,r'$(1+N_E+N_A+N_V)\times128$',8.5,color=MUTED)
    link(ax,(11.82,8.58),(12.35,8.58))
    # Transformer is drawn as a repeated attention / FFN block.
    box(ax,12.37,6.83,3.15,3.52,palette=FUSION)
    text(ax,13.945,10.02,'Process Transformer',11,'bold')
    text(ax,13.945,9.66,'2 layers | 4 heads | d = 128',9.2,color=MUTED)
    box(ax,12.69,8.90,2.51,.48,'Multi-head self-attention',palette=('white',FUSION[1]),size=9)
    box(ax,12.69,8.33,2.51,.37,'Add & LayerNorm',palette=FIXED,size=8.8)
    box(ax,12.69,7.72,2.51,.43,'FFN 128 -> 256 -> 128',palette=('white',FUSION[1]),size=9)
    box(ax,12.69,7.15,2.51,.37,'Add & LayerNorm',palette=FIXED,size=8.8)
    for a,b in [((13.945,8.88),(13.945,8.72)),((13.945,8.31),(13.945,8.17)),((13.945,7.70),(13.945,7.54))]:link(ax,a,b,head=5,width=.8)
    text(ax,15.23,10.20,'x2',9,'bold',color=FUSION[1])
    arrow(ax,[(15.54,8.58),(16.01,8.58),(16.01,9.58),(16.53,9.58)])
    box(ax,16.55,9.13,2.40,.9,'[PROC] + final LN',r'$h_{\mathrm{proc}}(t)\in\mathbb{R}^{128}$',FUSION,size=10)
    link(ax,(17.75,9.11),(17.75,8.39))
    box(ax,16.55,7.42,2.40,.95,'Shared Linear 128 -> 1',r'$z_{\mathrm{early}}$  /  $z_{\mathrm{full}}$',OUTPUT,size=9.5)
    text(ax,17.75,6.97,'Sigmoid at inference',9,color=MUTED)
    text(ax,17.75,6.60,'Early / full anomaly score',9,color=OUTPUT[1])
    # The full representation branches to both attention query and residual path.
    arrow(ax,[(18.97,9.58),(19.21,9.58),(19.21,5.78),(11.77,5.78),(11.77,4.69)])
    text(ax,15.2,5.93,r'$Q=h_{\mathrm{proc}}(T)$  |  Full process only',9.3,color=LINE)
    # Post-weld review.
    panel(ax,.55,2.76,18.9,2.72,'POST-WELD REINSPECTION')
    cy=4.12
    input_box(ax,.86,cy-.46,2.3,.92,'Photos','K <= 5 RGB images','photo',PHOTO)
    box(ax,3.67,cy-.46,1.79,.92,'ResNet-18','512-D / image',VISUAL,True,size=10)
    box(ax,5.96,cy-.46,1.39,.92,'Linear','512 -> 128',PHOTO,size=9.5)
    token_stack(ax,8.00,cy-.17,r'$P\in\mathbb{R}^{K\times128}$',PHOTO)
    for a,b in [((3.18,cy),(3.65,cy)),((5.48,cy),(5.94,cy)),((7.37,cy),(7.93,cy)),((8.95,cy),(10.19,cy))]:link(ax,a,b)
    text(ax,9.57,4.43,'K, V',9,'bold',color=PHOTO[1])
    box(ax,10.21,3.57,3.12,1.10,'Cross-attention','4 heads | d = 128',FUSION,size=11)
    text(ax,11.57,4.95,'Q',9,'bold',color=FUSION[1])
    box(ax,13.95,3.67,1.56,.90,'Add & LN',palette=FUSION,size=10)
    link(ax,(13.35,cy),(13.93,cy))
    arrow(ax,[(14.73,5.78),(14.73,4.59)])
    dot(ax,14.73,5.78)
    text(ax,14.96,5.03,'residual',8.5,color=MUTED,ha='left')
    box(ax,16.11,3.61,2.84,1.02,'Linear 128 -> 1',r'$z_{\mathrm{review}}$ (logit)',OUTPUT,size=10.5)
    link(ax,(15.53,cy),(16.09,cy))
    text(ax,11.77,3.12,r'$h_{\mathrm{rev}}=\mathrm{LN}\,[h_T+\mathrm{Attn}(h_T,P,P)]$',9.7)
    text(ax,17.53,3.07,'Sigmoid -> final anomaly score',9,color=OUTPUT[1])
    # All three logits supervise the trainable encoders, fusion, and heads jointly.
    panel(ax,.55,.61,18.9,1.74,'JOINT TRAINING  |  WELD-LEVEL BINARY SUPERVISION')
    box(ax,.88,1.12,2.30,.68,'Label y: normal / anomaly',palette=FIXED,size=9)
    link(ax,(3.20,1.46),(3.71,1.46),dashed=True)
    box(ax,3.75,1.10,15.18,.84,palette=('#FFF9FA','#E6CED5'))
    text(ax,11.13,1.56,r'$\mathcal{L}=\frac{1}{|\mathcal{B}_{+}|}\sum_{i\in\mathcal{B}_{+}}\frac{\sum_{s\in\{\tau,T,r\}}m_{i,s}\,\mathrm{BCEWithLogits}(z_{i,s},y_i)}{\sum_s m_{i,s}}$',15)
    text(ax,11.13,.98,r'$m_{i,s}$: valid-stage mask; $\mathcal{B}_{+}$: welds with a valid stage; $r$: review. Average stages per weld, then average welds.',9,color=MUTED)
    arrow(ax,[(18.97,7.90),(19.70,7.90),(19.70,1.55),(18.89,1.55)],dashed=True,color=OUTPUT[1],width=1)
    link(ax,(18.97,4.12),(19.70,4.12),dashed=True,color=OUTPUT[1],width=1,head=6)
    dot(ax,19.70,4.12,OUTPUT[1])
    text(ax,.57,.27,'Signal encoders, projections, fusion and heads are jointly optimized. Frozen visual features are cached; video and photos share backbone weights with separate projections.',8.8,color=MUTED,ha='left')
    save(fig,'v2_architecture')


if __name__ == '__main__':
    draw_v1()
    draw_v2()
    print('Saved V1 and V2 architecture diagrams as SVG, PDF and PNG in', OUT)
