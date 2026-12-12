"""Standalone vector architecture figures. Writes only its own output directory."""
from pathlib import Path
import math,zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Rectangle,Circle
from PIL import Image
OUT=Path('C:/Ray_Code/Intel/outputs/network_architecture_20261212')
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':13,'axes.unicode_minus':False,'svg.fonttype':'none','pdf.fonttype':42,'mathtext.fontset':'dejavusans'})
INK='#233044';GRAY='#647387';LINE='#657589'
S=('#e8f2fd','#4780b7');A=('#e3f4ef','#459a85');V=('#eee9f8','#8b72b0');P=('#fff0dc','#c29142');F=('#e8edf5','#69809d');O=('#fce9ed','#b9667b');FIX=('#f6f7f9','#9aa4b0')
TEXTS=[]
def text(ax,x,y,t,size=13,bold=False,color=INK,ha='center',va='center',rot=0):
 ob=ax.text(x,y,t,fontsize=size,fontweight='bold' if bold else 'normal',color=color,ha=ha,va=va,linespacing=1.45,rotation=rot,zorder=9);TEXTS.append(ob);return ob

def box(ax,x,y,w,h,t='',sub='',pal=F,fs=14,dashed=False):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.01,rounding_size=0.12',facecolor=pal[0],edgecolor=pal[1],lw=1.5,linestyle=(0,(5,3)) if dashed else '-',zorder=3))
 if sub:text(ax,x+w/2,y+h*.67,t,fs,True);text(ax,x+w/2,y+h*.29,sub,fs-1,color=GRAY)
 elif t:text(ax,x+w/2,y+h/2,t,fs,True)

def panel(ax,x,y,w,h,t):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.01,rounding_size=0.25',facecolor='#fcfdff',edgecolor='#a9b4c1',lw=1.4,linestyle=(0,(6,4)),zorder=0))
 text(ax,x+.3,y+h-.33,t,14,True,color=GRAY,ha='left')

def arrow(ax,pts,color=LINE,dash=False,lw=1.6):
 if len(pts)>2:ax.plot(*zip(*pts[:-1]),color=color,lw=lw,ls=(0,(5,3)) if dash else '-',zorder=6)
 ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',mutation_scale=15,color=color,lw=lw,linestyle=(0,(5,3)) if dash else '-',shrinkA=0,shrinkB=1,zorder=6))

def link(ax,a,b,**kw):arrow(ax,[a,b],**kw)
def dot(ax,x,y,c=LINE):ax.add_patch(Circle((x,y),.055,color=c,zorder=5))
def tokens(ax,x,y,pal,n=4,h=.85,w=.23,gap=.09):
 for i in range(n):
  xx=x+i*(w+gap);ax.add_patch(Rectangle((xx,y),w,h,facecolor=pal[0],edgecolor=pal[1],lw=1.2,zorder=4))
  for j in range(1,5):ax.plot([xx,xx+w],[y+h*j/5]*2,color=pal[1],lw=.45,alpha=.45,zorder=5)

def waveform(ax,x,y,w,h,kind='sensor'):
 tt=np.linspace(0,1,240)
 if kind=='sensor':
  for k,phase in enumerate([0,.7]):
   yy=y+h*(.72-k*.43)+h*.12*np.sin(tt*16+phase)+h*.035*np.sin(tt*93+phase)
   ax.plot(x+tt*w,yy,color=S[1],lw=1.6 if k==0 else 1.1,zorder=5)
 else:
  yy=y+h/2+h*.42*np.sin(tt*110)*(0.2+0.8*np.sin(tt*14)**2);ax.plot(x+tt*w,yy,color=A[1],lw=1.2,zorder=5)

def photos(ax,x,y,w,h,kind):
 for j in range(3):
  fn=OUT/'assets'/f'{"slide18" if kind=="video" else "slide19"}_{j}.jpeg'
  assert fn.exists(),fn
  ww=w/3-.06;im=Image.open(fn);ax.imshow(im,extent=[x+j*w/3,x+j*w/3+ww,y,y+h],aspect='auto',zorder=4)
  ax.add_patch(Rectangle((x+j*w/3,y),ww,h,fill=False,ec=V[1] if kind=='video' else P[1],lw=1,zorder=5))

def input_(ax,y,kind):
 pal={'sensor':S,'audio':A,'video':V,'photo':P}[kind]
 title={'sensor':'电流 / 电压','audio':'焊接声音','video':'过程视频','photo':'焊后照片'}[kind]
 text(ax,2.05,y+.95,title,15,True,color=pal[1]);
 if kind in ['sensor','audio']:waveform(ax,.8,y-.1,2.5,.8,kind)
 else:photos(ax,.8,y-.1,2.5,.8,kind)
 sub={'sensor':'两通道测量序列','audio':'单声道波形','video':'真实 PTS，目标 4 fps','photo':'同一焊缝 K 张有效图片'}[kind]
 text(ax,2.05,y-.53,sub,11,color=GRAY)

def canvas(title,sub,H=19):
 fig,ax=plt.subplots(figsize=(32,H),facecolor='white');fig.subplots_adjust(left=0,right=1,bottom=0,top=1);ax.set(xlim=(0,32),ylim=(0,H));ax.axis('off')
 text(ax,.65,H-.55,title,25,True,ha='left');text(ax,.67,H-1.12,sub,13,color=GRAY,ha='left')
 return fig,ax

def save(fig,stem):
 fig.canvas.draw();renderer=fig.canvas.get_renderer();bounds=fig.bbox
 for obj in TEXTS:
  if obj.figure is fig:
   bb=obj.get_window_extent(renderer);assert bb.x0>=-2 and bb.y0>=-2 and bb.x1<=bounds.x1+2 and bb.y1<=bounds.y1+2,(stem,obj.get_text())
 for ext in ['svg','pdf','png']:
  fig.savefig(OUT/f'{stem}.{ext}',dpi=220,facecolor='white',metadata={'Creator':'Welding project architecture redraw'})
  assert (OUT/f'{stem}.{ext}').stat().st_size>1000
 fig.savefig(OUT/f'{stem}_preview.png',dpi=75,facecolor='white');plt.close(fig)

# V1: no trainable cross-modal attention, seven independent classifiers.
fig,ax=canvas('(a) V1：独立分支与决策级融合','按项目实际实现绘制；early 与 full 分别拟合分类器，视觉骨干冻结')
panel(ax,.5,6.7,31,10.4,'过程识别：观察截止点 t = 1 s（early）或 t = T（full）')
for x,t in [(2, '原始输入'),(6.5,'特征提取'),(11.5,'独立分类器'),(16.1,'分支异常分数'),(21.4,'等权融合'),(28,'阶段输出')]:text(ax,x,15.93,t,12,True,color=GRAY)
ys=[14.35,11.6,8.85]
for y,k in zip(ys,['sensor','audio','video']):input_(ax,y,k);link(ax,(3.4,y+.25),(4.15,y+.25));link(ax,(8.65,y+.25),(9.45,y+.25));link(ax,(13.6,y+.25),(14.9,y+.25))
box(ax,4.2,13.75,4.4,1.7,'每通道 5 项统计量','均值 / 标准差 / P10 / P90\n平均绝对相邻差，共 10 维',S,13)
box(ax,9.5,13.75,4.05,1.7,'随机森林','200 棵树，输出异常类分数',S,14)
box(ax,4.2,11,4.4,1.7,'MFCC 统计特征','20 个系数的均值和标准差\n拼接为 40 维特征',A,14)
box(ax,9.5,11,4.05,1.7,'标准化 + 逻辑回归','标准化参数仅在训练集拟合',A,14)
box(ax,4.2,8.25,2.25,1.7,'ResNet-18','逐帧 512 维',V,13,True);box(ax,6.85,8.25,1.75,1.7,'帧均值','512 维',V,12);link(ax,(6.48,9.1),(6.82,9.1))
box(ax,9.5,8.25,4.05,1.7,'标准化 + 逻辑回归','early / full 独立拟合',V,14)
for y,t,pal in zip(ys,[r'$s_E(t)$',r'$s_A(t)$',r'$s_V(t)$'],[S,A,V]):
 box(ax,14.95,y-.25,2.25,1.0,t,pal=pal,fs=20)
 arrow(ax,[(17.23,y+.25),(18.6,y+.25),(18.6,11.85),(20,11.85)])
dot(ax,18.6,11.85);ax.add_patch(Circle((21,11.85),.95,facecolor=F[0],edgecolor=F[1],lw=1.6,zorder=4));text(ax,21,11.85,'Mean',16,True)
text(ax,21,10.35,r'$s_{\mathrm{proc}}(t)=(s_E+s_A+s_V)/3$',16)
link(ax,(21.98,11.85),(24.7,11.85));box(ax,24.75,10.9,6,1.9,'过程异常分数','early：仅前 1 秒\nfull：完整有效过程',O,16)
text(ax,27.75,9.95,'分别应用各阶段验证阈值',12,color=GRAY)
panel(ax,.5,2.5,31,3.9,'焊后复检：仅使用完整过程分数与照片分数')
y=4.25;input_(ax,y,'photo');box(ax,4.2,3.65,2.25,1.7,'ResNet-18','逐图 512 维',V,13,True);box(ax,6.85,3.65,1.75,1.7,'照片均值','512 维',P,12);box(ax,9.5,3.65,4.05,1.7,'标准化 + 逻辑回归','独立的照片分类器',P,14);box(ax,14.95,4,2.25,1,r'$s_I$',pal=P,fs=20)
for a,b in [((3.4,4.5),(4.15,4.5)),((6.48,4.5),(6.82,4.5)),((8.65,4.5),(9.45,4.5)),((13.6,4.5),(14.9,4.5)),((17.23,4.5),(20,4.5))]:link(ax,a,b)
ax.add_patch(Circle((21,4.5),.95,facecolor=F[0],edgecolor=F[1],lw=1.6,zorder=4));text(ax,21,4.5,'Mean',16,True)
arrow(ax,[(27.75,10.85),(27.75,7.05),(21,7.05),(21,5.48)]);text(ax,25,7.34,'只传递 full 分数',12,color=LINE)
link(ax,(21.98,4.5),(24.7,4.5));box(ax,24.75,3.65,6,1.7,'焊后复检分数',r'$s_{\mathrm{post}}=(s_{\mathrm{full}}+s_I)/2$',O,16)
text(ax,21,2.93,'照片与完整过程各占 1/2 权重',12,color=GRAY)
box(ax,.65,.75,30.7,1.25,'训练与判定规则','7 个分类器分别接受焊缝标签监督；融合权重固定。任一路过程输入无效时不输出有效融合分数。',FIX,14)
text(ax,.7,.25,'依据：welding/v1.py、sensor.py、audio.py、vision.py、review.py 与 experiment.local5060.json；波形为输入示意，焊接图片来自项目 PPT 中的真实样本。',10,color=GRAY,ha='left')
save(fig,'v1_detailed_architecture')

# V2: token-level mixing plus explicit post-weld Q/K/V and joint BCE.
fig,ax=canvas('(b) V2：多模态过程 Transformer 与照片交叉注意力','统一 128 维 token；early / full 共享过程参数；焊后复检只接收完整过程表示')
panel(ax,.5,8.3,31,8.8,'共享过程网络：对 X≤1s 与 X≤T 分别前向；每次只使用该观察范围内的信息')
ys=[15.2,12.85,10.5]
for y,k,pal,label in zip(ys,['sensor','audio','video'],[S,A,V],[r'$N_E\times128$',r'$N_A\times128$',r'$N_V\times128$']):
 input_(ax,y,k);link(ax,(3.4,y+.2),(4.1,y+.2));link(ax,(8.7,y+.2),(9.15,y+.2));tokens(ax,9.25,y-.2,pal,n=5,h=.9,w=.22,gap=.08);text(ax,10.1,y-.62,label,13,color=pal[1]);link(ax,(10.85,y+.2),(11.5,y+.2))
box(ax,4.15,14.6,4.5,1.65,'电信号 1D-CNN','Conv1d 2→32→64，k=3\nGroupNorm + GELU；AvgPool；64→128',S,13)
text(ax,6.4,14.1,'0.4 s / 片段，每通道重采样 4 点',11,color=GRAY)
box(ax,4.15,12.25,4.5,1.65,'声音 2D-CNN','Conv2d 1→16→32，k=3，stride=2\nGroupNorm + GELU；Pool(4,1)；FC',A,12.5)
text(ax,6.4,11.75,'log-Mel：1×64×32，窗 25 ms / 步 10 ms',11,color=GRAY)
box(ax,4.15,9.9,2.4,1.65,'ResNet-18','冻结，512 维 / 帧',V,12,True);box(ax,7,9.9,1.65,1.65,'Linear','512→128',V,12);link(ax,(6.58,10.725),(6.96,10.725))
box(ax,11.55,9.85,3.4,6.4,pal=F)
text(ax,13.25,15.85,'特征序列组装',15,True)
text(ax,13.25,15.05,'每个 token 加入',12,color=GRAY)
box(ax,11.85,13.9,2.8,.65,'模态嵌入',pal=('#dce8f6','#7897b6'),fs=13)
box(ax,11.85,12.8,2.8,.8,'真实时间正弦编码',pal=('#dff0ee','#75a9a1'),fs=12)
text(ax,13.25,12.18,'按模态拼接序列',12)
box(ax,11.85,11.1,2.8,.65,'加入可学习 [PROC]',pal=('#fff5d8','#c5aa58'),fs=12)
text(ax,13.25,10.35,'保留 padding mask',12,color=GRAY)
# Explicit sequence with modality-colored tokens.
link(ax,(14.99,13.1),(15.75,13.1))
for j,pal in enumerate([('#fff5d8','#c5aa58'),S,S,S,A,A,A,V,V,V]):
 yy=16-j*.56;box(ax,15.85,yy-.2,.9,.42,'P' if j==0 else '',pal=pal,fs=10)
text(ax,16.3,10.2,'序列',11,color=GRAY)
text(ax,16.3,9.7,r'$(1+N_E+N_A+N_V)$',10,color=GRAY)
arrow(ax,[(16.8,13.1),(17.18,13.1),(17.18,15.65),(20.1,15.65),(20.1,15.42)])
# A repeated, post-norm Transformer Encoder layer.
box(ax,17.63,10.2,5.2,6.25,pal=('#fff','#bdc8d6'))
box(ax,17.5,10.05,5.2,6.25,pal=F)
text(ax,20.1,15.88,'Transformer Encoder × 2',15,True)
box(ax,17.85,14.27,4.5,1.12,'多头自注意力','4 heads；d_model=128；每头 32 维',('#fff5d8','#c5aa58'),13)
box(ax,17.85,13.35,4.5,.6,'残差相加 + LayerNorm',pal=FIX,fs=12)
box(ax,17.85,11.95,4.5,1.05,'前馈网络 FFN','Linear 128→256；GELU；256→128',('#e3eefb','#83a0c4'),13)
box(ax,17.85,10.95,4.5,.6,'残差相加 + LayerNorm',pal=FIX,fs=12)
for a,b in [((20.1,14.24),(20.1,13.98)),((20.1,13.32),(20.1,13.04)),((20.1,11.92),(20.1,11.58))]:link(ax,a,b,lw=1.1)
arrow(ax,[(17.68,15.65),(17.68,13.65),(17.83,13.65)],lw=1);dot(ax,17.68,15.65)
arrow(ax,[(20.1,13.2),(22.55,13.2),(22.55,11.25),(22.37,11.25)],lw=1);dot(ax,20.1,13.2)
text(ax,20.1,10.48,'dropout=0.1；无效位置由 mask 屏蔽',10,color=GRAY)
arrow(ax,[(20.1,10.92),(20.1,10.6),(23.35,10.6),(23.35,15.15),(24.45,15.15)])
box(ax,24.5,14.3,3.0,1.7,'取 [PROC] + LN',r'$h_{\mathrm{proc}}(t)\in\mathbb{R}^{128}$',F,13)
link(ax,(26,14.26),(26,13.35));box(ax,24.5,12.05,3,1.25,'共享分类头','Linear 128→1',O,13)
link(ax,(27.54,12.675),(28.02,12.675));box(ax,28.07,11.65,2.9,2.05,'过程预测',r'$z_{\mathrm{early}}$ / $z_{\mathrm{full}}$'+'\n推理时取 sigmoid',O,13)
# Full representation branches to review, staying outside the output boxes.
arrow(ax,[(27.55,15.15),(31.25,15.15),(31.25,8.75),(15.7,8.75),(15.7,7.05)])
text(ax,24,9.08,r'仅 $h_{\mathrm{proc}}(T)$ 进入复检：Q 与残差支路',12,color=LINE)
panel(ax,.5,3.9,31,4.12,'焊后照片复检：early 分支不接收照片')
y=5.65;input_(ax,y,'photo');box(ax,4.15,5.05,2.4,1.65,'ResNet-18','冻结，512 维 / 图',V,12,True);box(ax,7,5.05,1.65,1.65,'独立投影','512→128',P,11.5)
link(ax,(3.4,5.85),(4.1,5.85));link(ax,(6.58,5.85),(6.96,5.85));link(ax,(8.69,5.85),(9.15,5.85));tokens(ax,9.25,5.4,P,n=5,h=.9,w=.22,gap=.08);text(ax,10.0,4.9,r'$P\in\mathbb{R}^{K\times128}$',13,color=P[1])
link(ax,(10.85,5.85),(13.02,5.85));text(ax,11.93,6.22,'K、V',12,True,color=P[1])
box(ax,13.07,5.0,5.2,2.0,'照片交叉注意力','Q：完整过程表示\nK、V：照片 token；4 头，128 维',F,14)
text(ax,16.02,7.4,'Q',12,True,color=F[1]);link(ax,(18.31,5.85),(19.65,5.85))
box(ax,19.7,5.0,3.3,1.7,'残差 + LN',r'$h_T+\mathrm{Attn}(h_T,P,P)$',F,12)
arrow(ax,[(21.35,8.75),(21.35,6.74)]);dot(ax,21.35,8.75);text(ax,22.03,7.45,'残差',11,color=GRAY)
box(ax,24.0,5.15,3.1,1.4,'复检分类头','Linear 128→1',O,13);link(ax,(23.04,5.85),(23.96,5.85));link(ax,(27.14,5.85),(28.02,5.85));box(ax,28.07,4.85,2.9,2.0,'复检预测',r'$z_{\mathrm{post}}$'+'\n推理时取 sigmoid',O,13)
text(ax,6.4,4.4,'视频 / 照片共用冻结视觉骨干，使用不同的可训练投影',11,color=GRAY)
# Three stage logits receive label supervision; this is not distillation.
panel(ax,.5,.75,31,2.6,'联合训练：真实焊缝标签 y 同时监督三个有效阶段；虚线为损失连接')
box(ax,.95,1.3,3.8,1.05,'焊缝级标签 y','正常 0 / 异常 1',FIX,13)
box(ax,5.6,1.24,24.9,1.14,pal=('#fff4f6','#c98799'))
text(ax,18.1,1.85,r'$\mathcal{L}=\frac{1}{|\mathcal{B}_{+}|}\sum_{i\in\mathcal{B}_{+}}\frac{\sum_{s\in\{early,full,post\}}m_{i,s}\,\mathrm{BCEWithLogits}(z_{i,s},y_i)}{\sum_s m_{i,s}}$',20)
link(ax,(4.79,1.82),(5.56,1.82),dash=True,color=O[1]);arrow(ax,[(31.01,12.675),(31.77,12.675),(31.77,1.8),(30.55,1.8)],dash=True,color=O[1]);link(ax,(31.01,5.85),(31.77,5.85),dash=True,color=O[1]);dot(ax,31.77,5.85,O[1])
text(ax,18.1,.98,'先平均每条焊缝的有效阶段损失，再平均焊缝；无有效阶段则跳过。视觉骨干不参与更新。',11,color=GRAY)
text(ax,.65,.25,'依据：welding/v2.py、sensor.py、audio.py、vision.py、review.py 与 experiment.local5060.json。token 数量为示意，省略 batch 维；K 可变，补齐位置使用掩码。',10,color=GRAY,ha='left')
save(fig,'v2_detailed_architecture')
# Deliver the six final image files together, without preview/build intermediates.
with zipfile.ZipFile(OUT/'welding_network_architectures.zip','w',zipfile.ZIP_DEFLATED) as z:
 for stem in ['v1_detailed_architecture','v2_detailed_architecture']:
  for ext in ['svg','pdf','png']:z.write(OUT/f'{stem}.{ext}',f'{stem}.{ext}')
print('Created V1 and V2 as PNG/SVG/PDF plus ZIP:',OUT)
