"""Offline analyses on per-frame trust/danger scores (no datasets needed).

Run from the repository root:  python research_notes/2026-11-07_offline_analyses/offline_analyses.py
Outputs go to ./outputs next to this script. See README.md for findings and interpretation."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / 'src_core'))
from paper_stats import group_of, ece  # reuse the paper's cluster definition and ECE

OUT = sys.argv[1] if len(sys.argv) > 1 else str(HERE / 'outputs')
Path(OUT).mkdir(exist_ok=True)
rng = np.random.default_rng(0)
B = 1000

d = pd.read_csv(ROOT / 'results' / 'core' / 'trust' / 'trust_scores.csv')
d['fail'] = d['fail'].astype(bool); d['fail_person'] = d['fail_person'].astype(bool)
d['group'] = [group_of(f, s) for f, s in zip(d['frame_id'], d['source'])]
d['gap'] = d['danger_true'] - d['danger_est']
d['under'] = d['gap'] > 0.1
d['p'] = 1 - d['trust']
held = d[d.stratum != 'bdd_train_clear'].copy()
fit = held[held.stratum == 'bdd_val_clear']            # used only to fit policy parameters
test20 = held[held.stratum != 'bdd_val_clear']
real11 = test20[~test20.stratum.str.startswith('syn_')]

def dom(s):
    if s.startswith('syn_'): return 'Synthetic'
    if s.startswith('cs_'): return 'Cityscapes'
    if s.startswith('acdc_'): return 'ACDC'
    return 'BDD clear' if s == 'bdd_val_clear' else 'BDD weather'
held['domain'] = held.stratum.map(dom)

def auc(y, s):
    y = np.asarray(y, bool); return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan

# ---------------- A. decoupled vs fused alert policies ----------------
lr = LogisticRegression().fit(np.c_[fit.trust, fit.danger_est, fit.trust * fit.danger_est], fit.under)
def scores(x):
    return {
        'Trust only (1-T)': 1 - x.trust,
        'Confidence only (1-conf)': 1 - x.c_mean,
        'Danger only (low R_est)': 1 - x.danger_est,
        'Fused risk 0.5R+0.5(1-T)': 0.5 * x.danger_est + 0.5 * (1 - x.trust),
        'Two-axis (1-T)(1-R_est)': (1 - x.trust) * (1 - x.danger_est),
        'Learned fusion (LR on T,R,TR)': lr.predict_proba(np.c_[x.trust, x.danger_est, x.trust * x.danger_est])[:, 1],
    }

def recall_at(y, s, budget):
    k = max(1, int(round(budget * len(s))))
    idx = np.argsort(-np.asarray(s), kind='stable')[:k]
    y = np.asarray(y, bool)
    return y[idx].sum() / max(y.sum(), 1), y[idx].mean()

rows = []
for pool_name, x in (('20 test strata', test20), ('11 real test strata', real11)):
    sc = scores(x)
    for target in ('under', 'fail', 'fail_person'):
        for name, s in sc.items():
            r = {'pool': pool_name, 'target': target, 'policy': name, 'AUROC': auc(x[target], s)}
            for b in (0.05, 0.10, 0.20):
                rec, prec = recall_at(x[target], s, b)
                r[f'recall@{int(b*100)}%'] = rec; r[f'prec@{int(b*100)}%'] = prec
            rows.append(r)
pol = pd.DataFrame(rows)
pol.to_csv(OUT + '/policy_comparison.csv', index=False)

# paired cluster bootstrap for key differences on target 'under', 10% budget, 20 test strata
def boot_diff(x, target, a, b, budget=0.10):
    g = x.group.to_numpy(); u, inv = np.unique(g, return_inverse=True)
    idx_by = [np.where(inv == i)[0] for i in range(len(u))]
    out = []
    for _ in range(B):
        pick = np.concatenate([idx_by[i] for i in rng.integers(0, len(u), len(u))])
        xx = x.iloc[pick]; sc = scores(xx)
        ra = recall_at(xx[target], sc[a], budget)[0]; rb = recall_at(xx[target], sc[b], budget)[0]
        aa = auc(xx[target], sc[a]); ab = auc(xx[target], sc[b])
        out.append((ra - rb, aa - ab))
    o = np.array(out)
    return np.percentile(o, [2.5, 97.5], axis=0)

diffs = []
for pool_name, x in (('20 test strata', test20), ('11 real test strata', real11)):
    sc = scores(x)
    for target in ('under', 'fail_person'):
        for a, b in (('Two-axis (1-T)(1-R_est)', 'Danger only (low R_est)'),
                     ('Two-axis (1-T)(1-R_est)', 'Fused risk 0.5R+0.5(1-T)'),
                     ('Learned fusion (LR on T,R,TR)', 'Danger only (low R_est)')):
            ci = boot_diff(x, target, a, b)
            diffs.append({'pool': pool_name, 'target': target, 'A': a, 'B': b,
                          'recall@10% A-B': recall_at(x[target], sc[a], .1)[0] - recall_at(x[target], sc[b], .1)[0],
                          'CI recall': f'[{ci[0,0]:+.3f}, {ci[1,0]:+.3f}]',
                          'AUROC A-B': auc(x[target], sc[a]) - auc(x[target], sc[b]),
                          'CI AUROC': f'[{ci[0,1]:+.3f}, {ci[1,1]:+.3f}]'})
pd.DataFrame(diffs).to_csv(OUT + '/policy_diffs.csv', index=False)

# paper quadrant vs danger-only at the same number of flags (all 21 held-out, as in Table 7)
q = (held.trust < 0.5) & (held.danger_est < 0.4)
k = int(q.sum())
lowR = held.danger_est.rank(method='first') <= k
lowRT = (held.danger_est < 0.4) & ~q   # low danger, high trust
quad = pd.DataFrame([
    {'flag': 'Paper quadrant T<0.5 & R<0.4', 'n': k, 'under_prec': held.under[q].mean(), 'under_recall': held.under[q].sum() / held.under.sum(),
     'fail_prec': held.fail[q].mean(), 'missped_prec': held.fail_person[q].mean()},
    {'flag': f'Lowest-R_est {k} frames (danger only)', 'n': k, 'under_prec': held.under[lowR].mean(), 'under_recall': held.under[lowR].sum() / held.under.sum(),
     'fail_prec': held.fail[lowR].mean(), 'missped_prec': held.fail_person[lowR].mean()},
    {'flag': 'All R<0.4 (any trust)', 'n': int((held.danger_est < 0.4).sum()), 'under_prec': held.under[held.danger_est < 0.4].mean(),
     'under_recall': held.under[held.danger_est < 0.4].sum() / held.under.sum(), 'fail_prec': held.fail[held.danger_est < 0.4].mean(),
     'missped_prec': held.fail_person[held.danger_est < 0.4].mean()},
])
quad.to_csv(OUT + '/quadrant_vs_danger_only.csv', index=False)

# ---------------- B. macro / per-domain AUROC, condition-only score ----------------
per = held.groupby('stratum').apply(lambda x: pd.Series({'trust': auc(x.fail, -x.trust), 'conf': auc(x.fail, -x.c_mean), 'domain': dom(x.name)}))
macro = {'macro trust (21)': per.trust.mean(), 'macro conf (21)': per.conf.mean(),
         'macro trust (real 12)': per[per.domain != 'Synthetic'].trust.mean(), 'macro conf (real 12)': per[per.domain != 'Synthetic'].conf.mean()}
domrows = []
for g, x in held.groupby('domain'):
    domrows.append({'domain': g, 'frames': len(x), 'fail_rate': x.fail.mean(), 'AUROC trust (pooled in domain)': auc(x.fail, -x.trust),
                    'AUROC conf': auc(x.fail, -x.c_mean), 'macro trust': per[per.domain == g].trust.mean()})
domdf = pd.DataFrame(domrows)
# how much could come from ranking conditions? score = stratum mean of trust; and within-stratum centred trust
held['T_stratmean'] = held.groupby('stratum').trust.transform('mean')
held['T_centred'] = held.trust - held.T_stratmean
cond = {'pooled trust': auc(held.fail, -held.trust), 'condition-only (stratum-mean trust)': auc(held.fail, -held.T_stratmean),
        'within-stratum centred trust': auc(held.fail, -held.T_centred), 'pooled conf': auc(held.fail, -held.c_mean)}
# balanced pool: 200 random frames per stratum
bal = held.groupby('stratum', group_keys=False).apply(lambda x: x.sample(n=min(200, len(x)), random_state=0))
cond['balanced pool trust (200/stratum)'] = auc(bal.fail, -bal.trust); cond['balanced pool conf'] = auc(bal.fail, -bal.c_mean)
per.to_csv(OUT + '/auroc_per_stratum.csv'); domdf.to_csv(OUT + '/auroc_per_domain.csv', index=False)

# ---------------- C. per-domain calibration (raw p = 1-T) ----------------
cal = []
for g, x in list(held.groupby('domain')) + list(held.groupby('stratum')):
    cal.append({'group': g, 'n': len(x), 'fail_rate': x.fail.mean(), 'mean_p': x.p.mean(), 'ECE': ece(x.p.to_numpy(), x.fail.to_numpy().astype(float)),
                'Brier': ((x.p - x.fail) ** 2).mean()})
caldf = pd.DataFrame(cal); caldf.to_csv(OUT + '/calibration_per_domain.csv', index=False)

pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print('=== A. policies (AUROC, recall/precision at budgets)')
print(pol.round(3).to_string(index=False))
print('\n=== A. paired differences (cluster bootstrap, B=%d)' % B)
print(pd.DataFrame(diffs).round(3).to_string(index=False))
print('\n=== A. paper quadrant vs danger-only at same count (21 held-out)')
print(quad.round(3).to_string(index=False))
print('\n=== B. macro', {k: round(v, 3) for k, v in macro.items()})
print(domdf.round(3).to_string(index=False))
print({k: round(v, 3) for k, v in cond.items()})
print('\n=== C. calibration')
print(caldf.round(3).to_string(index=False))
