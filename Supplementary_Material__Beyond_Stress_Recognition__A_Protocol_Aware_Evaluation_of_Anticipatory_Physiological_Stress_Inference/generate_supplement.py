import pandas as pd, zipfile, pathlib, shutil
P=pathlib.Path('/mnt/data'); O=P/'TAC_Supplement'; out=[]
def add(s):out.append(s)
def read(f,n):return pd.read_csv(zipfile.ZipFile(P/f).open(n))
def csv(n):return pd.read_csv(P/'TAC_Figures/source_data'/f'{n}.csv')
def esc(s):return str(s).replace('_',r'\_').replace('%',r'\%').replace('&',r'\&')
def table(d,cap,label,fmt=4):
 add(r'\begin{table*}[!t]\centering\caption{'+cap+r'}\label{tab:supp_'+label+r'}\scriptsize\setlength{\tabcolsep}{4pt}\begin{tabular}{'+ 'l'+'r'*(len(d.columns)-1)+r'}\toprule'+'\n'+' & '.join(map(esc,d.columns))+r'\\\midrule'+'\n'+'\n'.join(' & '.join('--' if pd.isna(v) else f'{v:.{fmt}f}' if isinstance(v,float) else esc(v) for v in row)+r'\\' for row in d.itertuples(index=False,name=None))+ '\n'+r'\bottomrule\end{tabular}\end{table*}')
add(r'''\section{Extended experimental setup}
This supplement reports additional analyses of scheduled experimental transitions, not independently verified physiological stress onset. WESAD contains 15 participants and chest signals sampled at 700 Hz. SWELL-KW contains 25 participants and minute-level HR, RMSSD and SCL records. The landmark task distinguishes time pressure from interruption; the replay task predicts proximity to scheduled task transitions. These targets are not interchangeable.

\subsection{Temporal features and validation}
WESAD decisions occur every 5 s after a 160-s warm-up. Recent and reference windows span 30 and 120 s, separated by 10 s. The primary target is the interval $[30,60)$ s before the first scheduled stress transition. Additional intervals are $[15,30)$ and $[60,90)$ s. Restricted cohorts use retrospective eligibility, whereas full-timeline replay removes this restriction. EDA features include level change, slope, slope change and CUSUM. Acceleration is a behavioral control. Extended chest features include ECG-derived HR and RMSSD, respiratory rate and amplitude, temperature level and slope, and EMG amplitude summaries. Short-window RMSSD is exploratory. The extended feature pipeline uses causal filtering within windows; invalid windows are represented as missing.

SWELL-KW landmarks use the first three, five or six minute positions of preceding rest periods. Physiological features include means, variability, slopes and changes; missingness controls use availability information. Replay uses trailing three-minute observations, with assumed availability lags of one or two minutes. The original aggregation intervals are not independently verified. All real-data predictors use participant-disjoint outer validation. Regularized logistic regression uses training-only median imputation, removal of all-missing features where implemented, and scaling. Extended replay uses three grouped inner folds for out-of-fold predictions, Platt calibration and threshold selection. Calibration and threshold selection reuse the same inner predictions in the transfer design. WESAD also examines disjoint fitting, calibration and threshold subsets (6/4/4 training participants).

\section{Controlled synthetic validation}
The generator uses $C\sim\mathrm{Bernoulli}(0.5)$ and $Y=C$ with probability $q$, otherwise an independent Bernoulli target. The observation is $X_i(t)=Cr(t)+aYr(t)+b_i+\epsilon_i(t)$, with participant offset and autocorrelated noise. The temporal ramp is $r(t)=\min(1,\max(0,(t-30)/90))$. The temporal benchmark uses 20 episodes per participant, 120-s episodes, a 5-s grid, grouped five-fold outer and three-fold inner validation, and 20 seeds. Table~\ref{tab:supp_synthetic} reports the one-factor sensitivity configurations. Positive $\Delta$BS favors physiological augmentation; support is the empirical protocol overlap fraction.
''')
d=read('Phase2B_full_results.zip','results_full/summary.csv');table(d[['n','q','a','rho','noise','h','auc_c','auc_x','auc_cx','delta','support']], 'Temporal synthetic sensitivity (means across 20 seeds).','synthetic')
add(r'''\section{Architecture-independent validation}
Six architectures are evaluated at six protocol-dependence settings and two target-related signal strengths, using 20 seeds per setting (1,440 replicates). The comparison uses matched causal input histories. Table~\ref{tab:supp_arch} reports mean discrimination and incremental Brier improvement. This benchmark tests the specified generator, not universal architectural limitations.''')
d=read('Phase2C_full_results.zip','results_full/summary.csv');
for i,(m,g) in enumerate(d.groupby('model')):table(g[['q','a','auc_c','auc_x','auc_cx','delta','positive','unsupported']],f'Architecture sensitivity: {esc(m)}. Positive and unsupported are archived replicate fractions.', 'arch' if i==0 else 'arch'+str(i))
add(r'''\section{Calibration and threshold-selection sensitivity}
The synthetic calibration benchmark contains 640 replicates across four architectures, four protocol settings, two signal strengths and 20 seeds. Fixed participant-disjoint and grouped out-of-fold transfer designs are evaluated with raw and Platt-calibrated probabilities. Table~\ref{tab:supp_cal} summarizes mean incremental Brier differences across the archived configurations. This is a descriptive aggregation, not a paired significance test. Independent reconstruction of the complete calibration pipeline remains outstanding.''')
d=read('Phase2D_summary_results.zip','results_full/delta.csv');table(d.groupby(['model','method']).delta.agg(['mean','std','count']).reset_index(),'Synthetic calibration sensitivity aggregated across protocol and signal settings.','cal',6)
add(r'''\section{Extended WESAD evaluation}
The full timeline contains 16,902 decisions and 15 scheduled events. Participant-macro discrimination and Brier scores are reported separately for raw and calibrated predictions. Tables~\ref{tab:supp_w0}--\ref{tab:supp_w2} provide all modality results across the three intervals. The restricted cohort and pseudo-event analyses are diagnostic: pseudo-events are sampled within eligible pre-transition periods and are not independent or exchangeable replications. Fine-grained common support is limited; relaxed tolerances increase support at the cost of contextual comparability.''')
d=read('Phase3A_Extension3_full_results.zip','results_full/summary.csv');
for i,((lo,hi),g) in enumerate(d.groupby(['lo','hi'])):table(g[['method','arm','auc','ap','brier']],f'WESAD full-timeline results, {lo}--{hi} s.','w'+str(i),6)
table(csv('wesad_common_support'),'Empirical common support under alternative matching requirements.','support')
add(r'''\section{Extended SWELL-KW evaluation}
The first-task landmark avoids the deterministic complementary condition rule of the second task. The complete cohort is retained through training-only missing-value handling. Complete-case restrictions change participant composition and are sensitivity analyses, not independent replications. Tables~\ref{tab:supp_l0}--\ref{tab:supp_l2} report landmark performance for the first task. The HR representation analysis compares absolute and relative features; its two alignment-specific permutation p-values are 0.038 and 0.042 (Holm-adjusted 0.076 each). Neither establishes significance after correction.''')
d=read('Phase3B_Extension2_final_results.zip','results_full/metrics.csv');
for i,(k,g) in enumerate(d[(d.scope=='block2')&(d.arm.isin(['fixed_half','hr','scl','rmssd','multi','missingness','cardiac']))].groupby('landmark')):table(g[['cohort','arm','participants','auc','ap','ba','brier']],f'SWELL-KW first-task landmark sensitivity, {k} minute positions.','l'+str(i))
d=read('Phase3B_Extension2B_full_results.zip','results_full/metrics.csv');g=d[(d['mode']=='annotation')&(d.landmark==6)&(d.cohort=='ALL')];print(g.method.unique());table(g.groupby(['method','arm'])[['auc','ap','brier']].mean().reset_index(),'Six-position HR representation sensitivity; means across available repetitions.','hr')
add(r'''\section{Incremental physiological utility}
Paired Brier differences are averaged with equal participant weights. Marginal 95\% bootstrap intervals use fixed out-of-fold predictions; Wilcoxon signed-rank tests and Holm correction apply to the original comparison families. These intervals do not include full model-refitting uncertainty. WESAD improvements are relative to clock plus acceleration; SWELL-KW replay improvements are relative to clock alone. A positive effect is not evidence of physiological specificity. The experiments were developed sequentially, so within-family correction does not cover the full historical search.''')
d=csv('wesad_incremental_utility');table(d[['augmented','delta','lower','upper','p','holm_p']],'WESAD primary calibrated incremental effects.','wi',8)
d=csv('swell_incremental_utility');table(d,'SWELL-KW replay incremental effects.','si',8)
add(r'''\section{Early-warning utility and alarm reliability}
Thresholds are selected on training participants under nominal budgets of 0.5, 1, 2 and 4 non-target alarms per exposure hour. The extended WESAD replay uses a 60-s refractory period and counts all non-target alarms; SWELL-KW uses 120 s with block resets. The historical restricted WESAD evaluation instead counts eligible early false alarms and is not directly comparable. SWELL-KW exposure is the number of available decisions divided by 60, not verified continuous monitoring time. Lag1 H1 is not estimable because only one participant contributes a positive decision. Overall sensitivity uses all 73 scheduled replay events; conditional sensitivity uses only eligible events. Descriptive maxima across models are not independently selected performance estimates.''')
table(csv('swell_coverage'),'SWELL-KW temporal opportunity coverage.','coverage')
d=csv('wesad_alarm_utility');table(d[['arm','budget','detected','bad','far','sensitivity']],'WESAD primary calibrated alarm operating points.','wa')
d=csv('swell_alarm_utility');
for i,((l,h),g) in enumerate(d.groupby(['lag','horizon'])):table(g[['arm','budget','detected','bad','bad_per_opportunity_hour','overall','conditional']].rename(columns={'bad_per_opportunity_hour':'Rate','overall':'Overall','conditional':'Conditional'}),f'SWELL-KW replay alarm operating points, lag {l}, horizon {h} min.','sa'+str(i))
add(r'''\section{Statistical inference and reproducibility}
The numerical audit reconstructed 10,290 WESAD and 6,246 SWELL-KW prediction metric configurations, 2,540 synthetic replicate summaries, 957 historical bootstrap comparisons and 456 historical Wilcoxon/Holm comparisons. Held-out alarm replay covered 27,140 configurations, including 960 historical restricted-cohort configurations. In the extended replay, 392/17,280 and 243/5,400 WESAD configurations violated their held-out nominal budgets; the corresponding SWELL-KW counts were 113/1,400 and 186/2,100. These repeated configurations are descriptive, not independent trials. Saved WESAD validation counts satisfied the budgets, but validation scores and threshold optimization were not independently reconstructed. SWELL-KW validation counts were not available in the audited alarm tables. The audit verifies archived predictions and calculations, not complete raw-data retraining or prospective stress-onset validity.
\section{Additional figures}
The following individual figures complement the consolidated figures in the main manuscript. Marginal intervals are not simultaneous confidence intervals. Alarm operating points are discrete; connecting segments are visual guides. The SWELL-KW alarm summary uses descriptive maxima across models.''')
add((P/'TAC_Figures/individual_figures.tex').read_text().replace('label{fig:','label{fig:supp_'))
(O/'supplementary.tex').write_text('\n\n'.join(out))
(O/'main.tex').write_text(r'''\documentclass[journal]{IEEEtran}
\usepackage{amsmath,amssymb,booktabs,graphicx}
\renewcommand{\thesection}{S\arabic{section}}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\thefigure}{S\arabic{figure}}
\begin{document}
\title{Supplementary Material: Beyond Stress Recognition: A Protocol-Aware Evaluation of Anticipatory Physiological Stress Inference}
\maketitle
\input{supplementary}
\end{document}
''')
