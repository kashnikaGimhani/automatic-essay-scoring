#!/usr/bin/env python3
"""Plot per-k test prediction behaviour aggregated across repeated runs.

Usage:
 python plot_kshot_prediction_analysis.py --results_dir single_trait_scorer_v9/results_org/heldout_2 --trait organization
 python plot_kshot_prediction_analysis.py --results_dir .../heldout_2 --trait organization --include_zero_shot

Produces four PNG views per k, aggregate CSV files, and a multi-k comparison.
Requires pandas, numpy, matplotlib; seaborn is NOT required.
"""
import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results_dir', required=True, type=Path, help='Directory containing run_*/k_*/final_test_predictions.csv')
    p.add_argument('--trait', default='organization', help='Trait column (e.g. organization, content)')
    p.add_argument('--output_dir', type=Path, default=None)
    p.add_argument('--include_zero_shot', action='store_true')
    p.add_argument('--dpi', type=int, default=180)
    return p.parse_args()


def read_predictions(path, trait):
    """Read either target_<trait> (v9) or <trait> (older) as the gold label."""
    df = pd.read_csv(path, low_memory=False)
    target_col = next((c for c in (f'target_{trait}', trait, f'gold_{trait}', f'true_{trait}')
                       if c in df.columns), None)
    prediction_col = f'pred_{trait}'
    raw_col = f'raw_pred_{trait}' if f'raw_pred_{trait}' in df.columns else prediction_col
    needed = ['essay_id', prediction_col, raw_col]
    missing = [c for c in needed if c not in df.columns]
    if target_col is None:
        missing.append(f'target_{trait} (or {trait})')
    if missing:
        raise ValueError(f'{path}: missing columns {missing}. Found: {list(df.columns)}')
    out = pd.DataFrame({
        'essay_id': df['essay_id'],
        'actual': df[target_col],
        'pred_rounded': df[prediction_col],
        'pred_raw': df[raw_col],
    })
    for col in ['actual', 'pred_rounded', 'pred_raw']:
        out[col] = pd.to_numeric(out[col], errors='coerce')
    before = len(out)
    out = out.dropna(subset=['essay_id', 'actual', 'pred_rounded', 'pred_raw'])
    if len(out) < before:
        print(f'WARNING {path}: dropped {before-len(out)} rows with missing scores/IDs')
    if out['essay_id'].duplicated().any():
        raise ValueError(f'{path}: duplicate essay_id values')
    return out


def collect(root, trait, include_zero_shot=False):
    batches = {}
    files = sorted(root.glob('run_*/k_*/final_test_predictions.csv'),
                   key=lambda p: (p.parent.name, p.parent.parent.name))
    if include_zero_shot:
        files += sorted(root.glob('run_*/zero_shot_test_predictions.csv'))
    if not files:
        raise FileNotFoundError(f'No predictions found under {root}. Expected run_*/k_*/final_test_predictions.csv')
    for path in files:
        k_name = path.parent.name if path.name == 'final_test_predictions.csv' else 'k_0'
        run_name = path.parent.parent.name if path.name == 'final_test_predictions.csv' else path.parent.name
        if not re.fullmatch(r'k_\d+', k_name):
            continue
        data = read_predictions(path, trait)
        data['run'] = run_name
        data['k'] = int(k_name[2:])
        batches.setdefault(int(k_name[2:]), []).append(data)
    return batches


def prepare(frames, k):
    full = pd.concat(frames, ignore_index=True)
    expected = full.groupby('essay_id')['actual'].nunique()
    if (expected > 1).any():
        raise ValueError(f'k={k}: conflicting gold labels for the same essay_id')
    n_runs = full.run.nunique()
    per_essay = (full.groupby(['essay_id','actual'], as_index=False)
                 .agg(pred_raw_mean=('pred_raw','mean'), pred_rounded_mean=('pred_rounded','mean'),
                      n_runs=('run','nunique')))
    if (per_essay.n_runs != n_runs).any():
        print(f'WARNING k={k}: some essays are not represented in all {n_runs} runs; see essay_means.csv')
    score_levels = np.sort(per_essay.actual.unique())
    runlevel = (full.groupby(['run','actual'],as_index=False)
                .agg(pred_raw_mean=('pred_raw','mean'), pred_rounded_mean=('pred_rounded','mean'), count=('essay_id','nunique')))
    grouped = (per_essay.groupby('actual', as_index=False)
               .agg(n_essays=('essay_id','nunique'), avg_prediction=('pred_raw_mean','mean'),
                    avg_rounded_prediction=('pred_rounded_mean','mean')))
    variation = (runlevel.groupby('actual').agg(run_sd=('pred_raw_mean','std'), n_runs=('run','nunique')))
    grouped = grouped.join(variation, on='actual')
    grouped['run_sd'] = grouped.run_sd.fillna(0)
    grouped['signed_error'] = grouped.avg_prediction - grouped.actual
    grouped['absolute_mean_error'] = grouped.signed_error.abs()
    # Average across runs of P(predicted score | true score), not pooled essay counts.
    conf = []
    dist = []
    pred_levels = np.sort(np.unique(np.concatenate([full.pred_rounded.unique(), score_levels])))
    for run, rdata in full.groupby('run'):
        for actual in score_levels:
            subset = rdata[rdata.actual == actual]
            if subset.empty: continue
            frequencies = subset.pred_rounded.value_counts(normalize=True)
            for pred in pred_levels:
                conf.append({'run':run,'actual':actual,'predicted':pred,'percent':100*frequencies.get(pred,0)})
        frequencies = rdata.pred_rounded.value_counts(normalize=True)
        for score in pred_levels:
            dist.append({'run':run,'score':score,'percent':100*frequencies.get(score,0)})
    confusion = pd.DataFrame(conf).groupby(['actual','predicted'],as_index=False).percent.mean()
    distribution = pd.DataFrame(dist).groupby('score',as_index=False).percent.mean()
    true_dist = (per_essay.actual.value_counts(normalize=True)*100)
    distribution['actual_percent'] = distribution.score.map(true_dist).fillna(0)
    distribution = distribution.rename(columns={'percent':'predicted_percent'})
    full['signed_error'] = full.pred_raw - full.actual
    full['abs_error'] = full.signed_error.abs()
    print(f'k={k}: {n_runs} run(s), {len(per_essay)} unique test essays; MAE(raw)={full.abs_error.mean():.3f}')
    return grouped, per_essay, runlevel, confusion, distribution, full


def style(ax, xlabel='Actual score', ylabel='Predicted score'):
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.grid(axis='y', alpha=.20)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def plot_mean_and_count(grouped, k, trait, out, dpi, n_runs):
    x = grouped.actual.to_numpy(float)
    y = grouped.avg_prediction.to_numpy(float)
    sd = grouped.run_sd.to_numpy(float)
    counts = grouped.n_essays.to_numpy(int)
    fig, ax = plt.subplots(figsize=(9,5.5))
    countax = ax.twinx()
    countax.bar(x, counts, width=.64, color='lightgray', alpha=.58, zorder=1, label='Number of essays')
    countax.set_ylabel('Number of test essays')
    countax.set_ylim(0, max(counts)*1.35)
    countax.yaxis.set_major_locator(MaxNLocator(integer=True))
    lo = min(np.min(x), np.min(y))-.2
    hi = max(np.max(x), np.max(y))+.2
    ax.plot([lo, hi], [lo, hi], '--', color='gray', label='Ideal: predicted = actual', zorder=3)
    ax.errorbar(x,y,yerr=sd if n_runs>1 else None,fmt='o-', capsize=4,linewidth=2.2,
                color='tab:blue',label='Mean raw prediction ± run SD',zorder=4)
    for xi, yi, ni in zip(x,y,counts):
        ax.annotate(f'{yi:.2f}',(xi,yi),xytext=(0,9),textcoords='offset points',ha='center',fontsize=9)
        countax.annotate(f'n={ni}',(xi,ni),xytext=(0,4),textcoords='offset points',ha='center',fontsize=8,color='dimgray')
    ax.set_xlim(lo,hi);ax.set_ylim(lo,hi);ax.set_xticks(x)
    style(ax)
    fig.suptitle(f'{trait.title()} — k={k}: Mean prediction by true score ({n_runs} runs)')
    h1,l1=ax.get_legend_handles_labels();h2,l2=countax.get_legend_handles_labels()
    fig.legend(h1+h2,l1+l2,loc='lower center',ncol=2,bbox_to_anchor=(.5,-.015),frameon=False)
    fig.tight_layout(rect=(0,.06,1,.96));fig.savefig(out,dpi=dpi,bbox_inches='tight');plt.close(fig)


def plot_bias(grouped,k,trait,out,dpi):
    x=grouped.actual.to_numpy(float); y=grouped.signed_error.to_numpy(float)
    fig,ax=plt.subplots(figsize=(9,5))
    ax.bar(x,y,width=.65,color=['tab:orange' if v<0 else 'tab:green' for v in y],alpha=.8)
    ax.axhline(0,color='black',lw=1)
    offset=max(.035,max(abs(y))*.1)
    for xi, yi, cnt in zip(x,y,grouped.n_essays):
        ax.text(xi,yi+(offset if yi>=0 else -offset),f'{yi:+.2f}\nn={cnt}',ha='center',
                va='bottom' if yi>=0 else 'top',fontsize=9)
    ax.set_xticks(x)
    ax.set_ylim(min(0,y.min())-3*offset,max(0,y.max())+3*offset)
    style(ax,ylabel='Mean raw prediction − actual score')
    ax.set_title(f'{trait.title()} — k={k}: Bias by actual score')
    fig.tight_layout();fig.savefig(out,dpi=dpi,bbox_inches='tight');plt.close(fig)


def plot_heatmap(conf,k,trait,out,dpi):
    matrix=conf.pivot(index='actual',columns='predicted',values='percent').fillna(0)
    fig,ax=plt.subplots(figsize=(max(6,1.05*len(matrix.columns)+2),max(5,.85*len(matrix)+2)))
    im=ax.imshow(matrix.to_numpy(),cmap='Blues',vmin=0,vmax=100,aspect='auto')
    ax.set_xticks(np.arange(len(matrix.columns)),[f'{v:g}' for v in matrix.columns]);ax.set_yticks(np.arange(len(matrix.index)),[f'{v:g}' for v in matrix.index])
    for i in range(len(matrix.index)):
        for j in range(len(matrix.columns)):
            v=matrix.iloc[i,j]
            ax.text(j,i,f'{v:.0f}%',ha='center',va='center',fontsize=9,color='white' if v>55 else 'black')
    ax.set_xlabel('Predicted rounded score');ax.set_ylabel('Actual score')
    ax.set_title(f'{trait.title()} — k={k}: Prediction confusion (% per actual score)')
    fig.colorbar(im,ax=ax,label='Mean % across runs')
    fig.tight_layout();fig.savefig(out,dpi=dpi,bbox_inches='tight');plt.close(fig)


def plot_distribution(dist,k,trait,out,dpi):
    x=np.arange(len(dist));width=.4
    fig,ax=plt.subplots(figsize=(9,5))
    a=ax.bar(x-width/2,dist.actual_percent,width,label='Actual',color='tab:blue')
    b=ax.bar(x+width/2,dist.predicted_percent,width,label='Predicted (mean across runs)',color='tab:orange')
    ax.bar_label(a,fmt='%.1f%%',padding=3,fontsize=8)
    ax.bar_label(b,fmt='%.1f%%',padding=3,fontsize=8)
    ax.set_xticks(x,[f'{v:g}' for v in dist.score]);ax.set_ylim(0,max(dist.actual_percent.max(),dist.predicted_percent.max())*1.25+1)
    style(ax,xlabel='Score level',ylabel='Percentage of test essays')
    ax.set_title(f'{trait.title()} — k={k}: Actual vs predicted score distribution')
    ax.legend(frameon=False);fig.tight_layout();fig.savefig(out,dpi=dpi,bbox_inches='tight');plt.close(fig)


def multi_k_plot(all_groups,out,trait,dpi):
    fig,ax=plt.subplots(figsize=(9,5.5))
    levels=sorted(set(np.concatenate([g.actual.to_numpy() for g in all_groups.values()])))
    ax.plot(levels,levels,'k--',label='Ideal prediction',lw=1.5)
    for k, g in sorted(all_groups.items()):
        ax.plot(g.actual,g.avg_prediction,marker='o',label=f'k={k}')
    ax.set_xticks(levels);style(ax)
    ax.set_title(f'{trait.title()} — mean raw prediction by actual score, across k')
    ax.legend(frameon=False);fig.tight_layout();fig.savefig(out,dpi=dpi,bbox_inches='tight');plt.close(fig)


def main():
    args=arguments();root=args.results_dir.expanduser().resolve()
    out=args.output_dir or root / 'prediction_analysis'
    out.mkdir(parents=True,exist_ok=True)
    batches=collect(root,args.trait,args.include_zero_shot)
    all_groups={}
    for k,frames in sorted(batches.items()):
        path=out / f'k_{k}';path.mkdir(exist_ok=True)
        g,essays,runlevel,conf,dist,full=prepare(frames,k)
        g.to_csv(path/'score_level_summary.csv',index=False)
        essays.to_csv(path/'essay_means.csv',index=False)
        runlevel.to_csv(path/'run_level_means.csv',index=False)
        conf.to_csv(path/'confusion_percentages.csv',index=False)
        dist.to_csv(path/'score_distributions.csv',index=False)
        plot_mean_and_count(g,k,args.trait,path/'view1_mean_vs_true_with_counts.png',args.dpi,full.run.nunique())
        plot_bias(g,k,args.trait,path/'view2_prediction_bias.png',args.dpi)
        plot_heatmap(conf,k,args.trait,path/'view3_confusion_heatmap.png',args.dpi)
        plot_distribution(dist,k,args.trait,path/'view4_score_distribution.png',args.dpi)
        all_groups[k]=g
    multi_k_plot(all_groups,out/'all_k_mean_vs_true.png',args.trait,args.dpi)
    print(f'Plots and CSV summaries saved under: {out}')


if __name__=='__main__':main()

# python3 pred_analysis.py \
#   --results_dir heldout_2 \
#   --trait organization
