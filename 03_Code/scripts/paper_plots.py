"""Column-sized figures for IEEEtran, using the archived evaluation sample."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / '03_Code/src'))
from palette import recover

out = root/'05_Report/figures'
results = root/'04_Results'
plt.rcParams.update({'font.size': 7.5, 'pdf.fonttype': 42, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.titleweight':'bold'})
colors = ['#ad4514','#006d72']


def save(fig, stem):
    fig.savefig(out/(stem+'.pdf'), bbox_inches='tight', pad_inches=.015, dpi=300)
    plt.close(fig)


def images():
    d = torch.load(root/'colored_mnist_data.pt', map_location='cpu', mmap=True, weights_only=True)
    palette = pd.read_csv(results/'EDA/palette.csv').sort_values('color')
    p = palette[['R','G','B']].to_numpy(dtype=np.float32)/255
    ids = palette.val_test_index.to_numpy()
    rgb = (d['val']['images'][ids].numpy()+1)/2
    gray = (d['test']['images'][ids].numpy()+1)/2
    stroke, err = recover(rgb,p)
    assert err.max()<1e-6
    fig, axes = plt.subplots(5,10,figsize=(3.5,1.6),gridspec_kw={'wspace':.055,'hspace':.06})
    for j in range(10):
        a = stroke[j,:,:,None]/255
        panels = [np.broadcast_to(p[j],(32,32,3)),rgb[j].transpose(1,2,0),
                  gray[j].transpose(1,2,0), a*np.ones(3), a*p[(j+1)%10]]
        for i, img in enumerate(panels):
            ax=axes[i,j]
            ax.imshow(img,interpolation='nearest')
            ax.set_axis_off()
        axes[0,j].set_title('C'+str(j),fontsize=6.7,pad=2)
    for ax,label in zip(axes[:,0],['Palette','Original','Gray','Stroke','Conflict']):
        ax.text(-.15,.5,label,transform=ax.transAxes,ha='right',va='center')
    save(fig,'palette_pairs')

    frame=pd.read_csv(results/'figures/seed42/prediction_examples.csv')
    frame=frame[frame.digit==3]
    index=frame.held_index.iloc[0]
    x=(d['val']['images'][index].numpy()+1)/2
    a,_=recover(x[None],p[[3]])
    fig=plt.figure(figsize=(3.45,1.28))
    for col, img in enumerate([x.transpose(1,2,0),a[0,:,:,None]/255*p[7]]):
        center=.54+.31*col
        ax=fig.add_axes([center-.082,.395,.164,.445])
        ax.imshow(img,interpolation='nearest')
        ax.set_axis_off()
        fig.text(center,.885,['Original 3','Same 3 in red'][col],ha='center',weight='bold',fontsize=8)
        for height,key in zip([.235,.055],['preserved','randomized']):
            pred=frame.iloc[col][key]
            fig.text(center,height,f'Predicts {pred}',ha='center',weight='bold',color=colors[int(pred==3)])
    for row,label in zip([.45,.235,.055],['Pretraining','Color preserved','Color randomized']):
        fig.text(.01,row,label,weight='bold' if row>.4 else 'normal')
    save(fig,'red_three')


def sweep():
    df=pd.read_csv(results/'figures/three_seeds/final_runs.csv')
    fig, axs=plt.subplots(2,2,figsize=(3.44,2.35),sharex=True,sharey=True)
    fig.subplots_adjust(left=.12,right=.97,bottom=.16,top=.805,wspace=.18,hspace=.38)
    for ax,key,title in zip(axs.flat,['digit','palette','conflict','gray'],
                            ['Digit decoding','Palette decoding','Conflicts','Grayscale']):
        for j,view in enumerate(['preserve','invariant']):
            data=df[df['view']==view].pivot(index='seed',columns='tau',values=key)*100
            ax.plot(range(3),data.to_numpy().T,lw=.5,alpha=.5,color=colors[j])
            ax.plot(range(3),data.mean(),lw=1.4,ms=3,marker=['o','s'][j],
                    color=colors[j],label=['Color preserved','Color randomized'][j])
        ax.set_title(title,fontsize=7.5,pad=3)
        ax.set(ylim=(-6,106),xlim=(-.12,2.12),yticks=[0,50,100])
        ax.set_xticks(range(3),['0.05','0.2','1.0'])
        ax.tick_params(length=2,pad=2,labelsize=7)
        ax.grid(axis='y',alpha=.23)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',ncol=2,
               frameon=False,fontsize=7.3,borderaxespad=0)
    fig.text(.54,0,'Temperature',ha='center')
    fig.text(-.04,.48,'Accuracy (%)',rotation=90,va='center')
    save(fig,'temperature')


if __name__=='__main__':
    images()
    sweep()
