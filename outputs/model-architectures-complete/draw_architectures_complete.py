from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch

OUT=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'axes.unicode_minus':False,'svg.fonttype':'path','pdf.fonttype':42})
INK='#203047';MUT='#5C6D81';LINE='#6C7C90'
S=('#EDF4FF','#6088BE');A=('#EAF7F2','#4F9984');V=('#F2EFFB','#8B79B5');P=('#FFF3E6','#C28D50');F=('#EAF1F8','#547CA4');O=('#FCEFF2','#B96D86');N=('#F6F8FB','#A0ADBD')
def text(ax,x,y,t,size=11,bold=False,color=INK,ha='center',va='center'):
 return ax.text(x,y,t,fontsize=size,fontweight='bold' if bold else 'normal',color=color,ha=ha,va=va,linespacing=1.45,zorder=5)
def box(ax,x,y,w,h,title,sub='',pal=N,size=11,frozen=False):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.08',fc=pal[0],ec=pal[1],lw=1.25,linestyle=(0,(4,3)) if frozen else '-',zorder=2))
 if sub:
  text(ax,x+w/2,y+h*.67,title,size,True);text(ax,x+w/2,y+h*.28,sub,size-1,color=MUT)
 else:text(ax,x+w/2,y+h/2,title,size)
 return (x,y,w,h)
def panel(ax,x,y,w,h,title):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.0,rounding_size=0.12',fc='#FCFDFE',ec='#D7E0EA',lw=1,zorder=0))
 text(ax,x+.18,y+h-.25,title,11,True,color=MUT,ha='left')
def arrow(ax,pts,dash=False,color=LINE):
 if len(pts)>2:ax.plot(*zip(*pts[:-1]),color=color,lw=1.3,ls=(0,(4,3)) if dash else '-',zorder=1)
 ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',mutation_scale=12,lw=1.3,color=color,linestyle=(0,(4,3)) if dash else '-',shrinkA=0,shrinkB=1,zorder=1))
def line(ax,pts,dash=False,color=LINE):ax.plot(*zip(*pts),color=color,lw=1.3,ls=(0,(4,3)) if dash else '-',zorder=1)
def canvas(h):
 fig,ax=plt.subplots(figsize=(20,h),facecolor='white');fig.subplots_adjust(left=.01,right=.99,bottom=.01,top=.99);ax.set(xlim=(0,20),ylim=(0,h));ax.set_aspect('equal');ax.axis('off');return fig,ax
def save(fig,name):
 for ext in ['png','svg','pdf']:
  fig.savefig(OUT/f'{name}.{ext}',dpi=190,facecolor='white',bbox_inches='tight',pad_inches=.12)
 plt.close(fig)

def v1():
 fig,ax=canvas(13.6)
 text(ax,.45,13.14,'V1 完整模型架构：独立分支分类与决策级融合',22,True,ha='left')
 text(ax,.47,12.62,'早期与完整过程分别训练，分类器参数不共享；共 6 个过程分类器 + 1 个照片分类器',12,color=MUT,ha='left')
 box(ax,.45,11.72,19.1,.53,'同一焊缝的配对数据：按会话划分训练 / 验证 / 测试；过程模态先对齐起弧时刻，再按观察条件截取',pal=N,size=11)
 panel(ax,.45,8.45,19.1,2.96,'阶段 1  早期识别：仅使用起弧后 0–1 s 的过程观测')
 panel(ax,.45,4.76,19.1,3.38,'阶段 2  完整过程识别：使用起弧至收弧的有效过程观测')
 panel(ax,.45,2.00,19.1,2.44,'阶段 3  焊后复检：完整过程分数与照片分数各占一半')
 feats=[('电信号','双通道电流 / 电压','5 项统计量 / 通道','均值、标准差、P10、P90、相邻差',S),('声音','单通道音频','20 MFCC 均值 + 标准差','40 维统计特征',A),('视频','当前可见视频帧','冻结 ResNet-18 + 帧特征平均','512 维视觉特征',V)]
 for stage,ys in [('early',[10.45,9.73,9.01]),('full',[7.12,6.31,5.50])]:
  for i,(lab,raw,ft,detail,pal) in enumerate(feats):
   y=ys[i]; box(ax,.72,y-.29,2.30,.59,lab+'（'+('前 1 s' if stage=='early' else '全过程')+'）',pal=pal,size=10.7)
   box(ax,3.47,y-.30,3.58,.60,ft,'均值 / 标准差 / P10 / P90 / 平均绝对相邻差' if i==0 else detail,pal=pal,size=10.2,frozen=i==2)
   name=('E' if i==0 else 'A' if i==1 else 'V')+'_'+stage
   box(ax,7.53,y-.30,3.20,.60,'随机森林（200 棵）' if i==0 else '标准化 + 逻辑回归',name+' 独立拟合',pal=pal,size=10.2)
   arrow(ax,[(3.02,y),(3.47,y)]);arrow(ax,[(7.05,y),(7.53,y)])
   line(ax,[(10.73,y),(11.19,y)])
  cy=ys[1];line(ax,[(11.19,ys[0]),(11.19,ys[2])]);arrow(ax,[(11.19,cy),(11.63,cy)])
  score='s_early' if stage=='early' else 's_full'
  box(ax,11.63,cy-.57,2.45,1.14,'三路分数等权平均',score+' = (s_E+s_A+s_V)/3',pal=F,size=10.3)
  box(ax,15.08,cy-.57,4.16,1.14,'早期异常分数与判定' if stage=='early' else '完整过程异常分数与判定',score+' ≥ 对应验证阈值 τ_'+stage,pal=O,size=11)
  arrow(ax,[(14.08,cy),(15.08,cy)])
 # Visual input and review classifier are independent of the six process classifiers.
 py=3.07
 box(ax,.72,py-.40,2.30,.80,'有效焊后照片','同一焊缝的 K 张图片',pal=P,size=10.5)
 box(ax,3.47,py-.40,3.58,.80,'冻结 ResNet-18 + 照片平均','每张 512 维，再按焊缝平均',pal=P,size=10.3,frozen=True)
 box(ax,7.53,py-.40,3.20,.80,'标准化 + 逻辑回归','照片分类器 P，独立拟合',pal=P,size=10.4)
 arrow(ax,[(3.02,py),(3.47,py)]);arrow(ax,[(7.05,py),(7.53,py)]);arrow(ax,[(10.73,py),(11.63,py)])
 text(ax,11.16,py-.27,'s_photo',9,color=MUT)
 box(ax,11.63,py-.48,2.45,.96,'复检分数平均','s_post=(s_full+s_photo)/2',pal=F,size=10.1)
 box(ax,15.08,py-.48,4.16,.96,'焊后复检异常分数与判定','s_post ≥ 验证阈值 τ_post',pal=O,size=11)
 arrow(ax,[(14.08,py),(15.08,py)])
 arrow(ax,[(14.08,6.31),(14.52,6.31),(14.52,4.56),(11.22,4.56),(11.22,3.39),(11.63,3.39)])
 text(ax,12.86,4.64,'传入完整过程分数 s_full',9.2,color=MUT)
 box(ax,.45,.57,19.1,1.08,'训练：7 个分类器只用训练集标签分别拟合；标准化参数仅从各自训练数据学习。\n推理：三路过程均有效才融合；复检还要求照片有效。early / full / post 阈值分别由验证集选择。',pal=N,size=11.2)
 text(ax,.48,.19,'图中实线为数据流；虚线边框为冻结视觉骨干。焊后照片仅进入复检，不参与早期输入。依据：welding/v1.py、sensor.py、audio.py、vision.py、review.py',9.2,color=MUT,ha='left')
 save(fig,'V1_complete_architecture')

def v2():
 fig,ax=canvas(16.4)
 text(ax,.45,15.94,'V2 完整模型架构：共享过程网络与三阶段联合训练',22,True,ha='left')
 text(ax,.47,15.43,'左右为同一套过程网络的两次前向：输入不同，编码器、Transformer 与过程分类头参数共享',12,color=MUT,ha='left')
 box(ax,.55,14.51,18.90,.57,'同一条训练焊缝：过程数据对齐起弧时间；构建 early 前缀与 full 全过程；标签 y 为整条焊缝的正常 / 异常标签',size=10.8)
 panel(ax,.55,5.00,8.85,9.18,'early：起弧后前 1 秒，片段结束时间 ≤ 1 s')
 panel(ax,10.60,5.00,8.85,9.18,'full：起弧至收弧的完整有效过程')
 for origin,stage in [(.78,'early'),(10.83,'full')]:
  cols=[origin,origin+2.91,origin+5.82]
  raw=[('电信号片段','0.4 s / 段，每通道 4 点',S),('log-Mel 频谱','64 Mel，32 帧 / 片段\n25 ms 窗，10 ms 帧移',A),('过程视频帧','4 fps，保留实际时间戳',V)]
  enc=[('波形编码器 θ_E','Conv1d 2→32→64\nGroupNorm + GELU + 池化\nLinear 64→128',S),('音频编码器 θ_A','Conv2d 1→16→32\nGroupNorm + GELU + 池化\nLinear 128→128',A),('视频编码器 θ_V','冻结 ResNet-18：512 维\n可训练 Linear 512→128\n与照片分支共用视觉骨干',V)]
  for j,x in enumerate(cols):
   title,sub,pal=raw[j];box(ax,x,12.45,2.55,1.02,title,sub,pal=pal,size=10.5)
   title,sub,pal=enc[j];box(ax,x,10.41,2.55,1.52,title,sub,pal=pal,size=10.1)
   arrow(ax,[(x+1.275,12.45),(x+1.275,11.93)])
   text(ax,x+1.275,10.10,'[B, N_'+('E' if j==0 else 'A' if j==1 else 'V')+', 128]',9.2,color=MUT)
   line(ax,[(x+1.275,10.41),(x+1.275,9.73)])
  line(ax,[(cols[0]+1.275,9.73),(cols[2]+1.275,9.73)])
  center=origin+4.185;arrow(ax,[(center,9.73),(center,9.43)])
  box(ax,origin,8.53,8.37,.90,'128 维 token + 模态嵌入 + 实际时间正弦编码','拼接三路序列，加入可学习 [PROC]；padding mask 屏蔽补齐位置',pal=F,size=10.6)
  box(ax,origin,7.01,8.37,1.03,'共享过程 Transformer θ_F','2 层 Encoder，4 头注意力，d_model=128，FFN=256，dropout=0.1',pal=F,size=11)
  arrow(ax,[(center,8.53),(center,8.04)])
  box(ax,origin,6.07,8.37,.55,'[PROC] 汇总 + LayerNorm：h_'+stage+' ∈ R^128',pal=F,size=11)
  arrow(ax,[(center,7.01),(center,6.62)])
  box(ax,origin,5.09,4.03,.64,'共享过程分类头 θ_C','Linear 128→1',pal=F,size=10.4)
  box(ax,origin+4.88,5.09,3.49,.64,'z_'+stage+' → sigmoid','s_'+stage+'；s ≥ τ_'+stage+' 判异常',pal=O,size=10.2)
  arrow(ax,[(center,6.07),(center,5.88),(origin+2.015,5.88),(origin+2.015,5.73)])
  arrow(ax,[(origin+4.03,5.41),(origin+4.88,5.41)])
 # Photo stream enters only after full-process fusion.
 text(ax,.75,4.47,'post_weld：完整过程表示查询有效照片，复检分支不进入 early 前向',11.3,True,color=MUT,ha='left')
 box(ax,.78,2.99,2.55,1.05,'有效焊后照片','[B, K, image]',pal=P,size=10.8)
 box(ax,3.81,2.99,2.78,1.05,'冻结 ResNet-18','[B, K, 512]',pal=P,size=10.8,frozen=True)
 box(ax,7.07,2.99,2.55,1.05,'独立照片投影 θ_P','Linear 512→128\n照片 mask 屏蔽无效位置',pal=P,size=10.5)
 box(ax,10.83,2.84,4.03,1.36,'照片交叉注意力 θ_R','Q=h_full，K/V=照片 token\n4 头注意力 + h_full 残差\nLayerNorm',pal=P,size=10.5)
 box(ax,15.71,2.84,3.49,1.36,'复检分类头','Linear 128→1\nz_post → sigmoid → s_post\ns_post ≥ τ_post 判为异常',pal=O,size=10.4)
 arrow(ax,[(3.33,3.51),(3.81,3.51)]);arrow(ax,[(6.59,3.51),(7.07,3.51)]);arrow(ax,[(9.62,3.31),(10.83,3.31)]);text(ax,10.15,3.08,'K / V',9.4,color=MUT)
 arrow(ax,[(10.83,6.345),(10.10,6.345),(10.10,3.84),(10.83,3.84)]);text(ax,10.30,4.12,'Q',10,color=MUT)
 arrow(ax,[(14.86,3.51),(15.71,3.51)])
 text(ax,10,2.43,'推理阈值 τ_early、τ_full、τ_post 分别由验证集选择（正常误报率上限 10%）',10,color=MUT)
 # Training losses use logits, before sigmoid. Dotted routes indicate supervision.
 box(ax,.55,.65,18.90,1.45,'联合训练：L_early=BCE(z_early,y)，L_full=BCE(z_full,y)，L_post=BCE(z_post,y)\n每条焊缝先平均其有效阶段损失，再对有效焊缝求均值；统一反向传播更新共享网络与复检分支。\n无照片时跳过复检损失；三路过程任一路无效时，该过程阶段不可用；视觉骨干始终冻结。',pal=N,size=11.5)
 arrow(ax,[(7.405,5.09),(7.405,4.77),(.23,4.77),(.23,1.41),(.55,1.41)],dash=True,color='#A16D83')
 arrow(ax,[(19.20,5.41),(19.77,5.41),(19.77,1.41),(19.45,1.41)],dash=True,color='#A16D83')
 arrow(ax,[(17.455,2.84),(17.455,2.10)],dash=True,color='#A16D83')
 text(ax,.58,.22,'实线：前向数据流；粉色虚线：logit 的训练监督；虚线边框：冻结骨干。实际实现依据：welding/v2.py、sensor.py、audio.py、vision.py、review.py',9.2,color=MUT,ha='left')
 save(fig,'V2_complete_architecture')

if __name__=='__main__':
 v1();v2()
 for f in sorted(OUT.glob('*architecture.*')):print(f.name,f.stat().st_size)
