"""Change in mean TP / FP confidence and precision when enhancement is switched on (YOLO26m, identical frames).

Run from the repository root:  python research_notes/2026-11-07_offline_analyses/enhancement_confidence.py
"""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
off = pd.read_csv(ROOT / 'results' / 'core' / 'metrics_yolo26m_off.csv').set_index('stratum')
on = pd.read_csv(ROOT / 'results' / 'core' / 'metrics_yolo26m_on.csv').set_index('stratum')
s = [x for x in on.index if x in off.index]
out = pd.DataFrame({
    'mean_conf_tp_off': off.loc[s, 'mean_conf_tp'],
    'delta_conf_tp': on.loc[s, 'mean_conf_tp'] - off.loc[s, 'mean_conf_tp'],
    'mean_conf_fp_off': off.loc[s, 'mean_conf_fp'],
    'delta_conf_fp': on.loc[s, 'mean_conf_fp'] - off.loc[s, 'mean_conf_fp'],
    'delta_precision': on.loc[s, 'precision'] - off.loc[s, 'precision'],
})
(HERE / 'outputs').mkdir(exist_ok=True)
out.to_csv(HERE / 'outputs' / 'enhancement_confidence.csv')
print(out.round(4).to_string())
