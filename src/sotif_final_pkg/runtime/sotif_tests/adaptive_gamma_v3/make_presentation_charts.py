#!/usr/bin/env python3
"""Optional presentation PNGs from real compare_arms.py output (no fabricated metrics)."""
import argparse,csv
from pathlib import Path

def readrows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--report',type=Path,required=True,help='Directory containing presentation_summary.csv')
    a=p.parse_args()
    summary=readrows(a.report/'presentation_summary.csv')
    if len(summary)!=4:p.error('Expected exactly four arms')
    env=readrows(a.report/'presentation_by_environment.csv')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        p.error('matplotlib/numpy missing; install in separate venv. Core simulation does NOT require plotting.')
    names={'filter_only':'A Baseline','fixed_gamma_clahe':'B Fixed Gamma',
           'adaptive_gamma_clahe':'C Adaptive Gamma',
           'adaptive_gamma_lane_v3':'D Adaptive + Lane Tracking'}
    keys=[r['arm'] for r in summary]
    x=np.arange(len(keys));width=0.35
    fig,ax=plt.subplots(figsize=(11,5))
    a1=[float(r['first_attempt_rate_pct'] or 0) for r in summary]
    a3=[float(r['success_rate_within_3_pct'] or 0) for r in summary]
    ax.bar(x-width/2,a1,width,label='First attempt: 2 laps')
    ax.bar(x+width/2,a3,width,label='2 laps within 3 attempts')
    ax.set_xticks(x,names.values());ax.set_ylim(0,105);ax.set_ylabel('Success rate (%)')
    ax.set_title('SOTIF: matched 2-lap / 3-attempt protocol')
    ax.legend();ax.grid(axis='y',alpha=.15)
    for i,(v1,v3) in enumerate(zip(a1,a3)):
        ax.text(i-width/2,v1+1,f'{v1:.1f}%',ha='center',fontsize=8)
        ax.text(i+width/2,v3+1,f'{v3:.1f}%',ha='center',fontsize=8)
    fig.tight_layout();fig.savefig(a.report/'chart_overall_success.png',dpi=180);plt.close(fig)
    colors=['white','yellow','cool_white']
    fig,ax=plt.subplots(figsize=(10.5,5))
    vals={(r['group_value'],r['arm']):float(r['success_rate_within_3_pct']) for r in env if r['group_type']=='color'}
    for idx,arm in enumerate(keys):
        z=np.arange(len(colors))+(idx-1.5)*.2
        ax.bar(z,[vals.get((c,arm),0) for c in colors],.2,label=names[arm])
    ax.set_xticks(range(len(colors)),['White','Yellow','Cool White']);ax.set_ylim(0,105)
    ax.set_ylabel('2-lap success within 3 attempts (%)');ax.set_title('SOTIF: by color condition')
    ax.legend(fontsize=8);ax.grid(axis='y',alpha=.15)
    fig.tight_layout();fig.savefig(a.report/'chart_by_color.png',dpi=180);plt.close(fig)
    bright=sorted({r['group_value'] for r in env if r['group_type']=='brightness_pct'},key=int)
    fig,ax=plt.subplots(figsize=(11,5))
    for arm in keys:
        by={(r['group_value'],r['arm']):float(r['success_rate_within_3_pct']) for r in env if r['group_type']=='brightness_pct'}
        ax.plot([int(i) for i in bright],[by.get((i,arm),0) for i in bright],marker='o',label=names[arm])
    ax.set_xlabel('Brightness (%)');ax.set_ylabel('2-lap success within 3 attempts (%)');ax.set_ylim(0,105)
    ax.set_title('SOTIF: brightness sensitivity');ax.grid(alpha=.15);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(a.report/'chart_by_brightness.png',dpi=180);plt.close(fig)
    print('Saved 3 PNG charts to',a.report)
if __name__=='__main__':main()
