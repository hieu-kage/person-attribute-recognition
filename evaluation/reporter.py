import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
class ReportGenerator:
    @staticmethod
    def generate(results: dict, attributes=None, output_dir='eval_reports', model_name='model'):
        print(f"\n=> Đang xuất báo cáo ra thư mục '{output_dir}'...")
        os.makedirs(output_dir, exist_ok=True)
        charts_dir = os.path.join(output_dir, 'charts')
        os.makedirs(charts_dir, exist_ok=True)
        sns.set_theme(style="whitegrid", palette="muted")
        summary_row = {'model': model_name}
        if 'Scenario 1 (Baseline)' in results:
            b = results['Scenario 1 (Baseline)']
            for key in ['mA', 'Macro F1', 'Instance F1', 'Instance Acc',
                        'Instance Prec', 'Instance Rec',
                        'GFLOPs', 'Parameters (M)', 'Model Size (MB)']:
                summary_row[f'baseline_{key}'] = b.get(key, np.nan)
        subset_map = {
            'Scenario 2 (Resolution)': 'res',
            'Scenario 3 (Blur)':       'blur',
            'Scenario 4 (Occlusion)':  'occ',
        }
        for scenario_key, prefix in subset_map.items():
            if scenario_key not in results:
                continue
            for full_key, metrics in results[scenario_key].items():
                label = full_key.split(': ')[-1]   
                group = label.split('_', 1)[-1]     
                if isinstance(metrics, dict):
                    summary_row[f'{prefix}_{group}_mA']       = metrics.get('mA', np.nan)
                    summary_row[f'{prefix}_{group}_MacroF1']  = metrics.get('Macro F1', np.nan)
        if 'Scenario 5 (Ablation - removed classifier)' in results:
            a = results['Scenario 5 (Ablation - removed classifier)']
            summary_row['ablation_GFLOPs']  = a.get('GFLOPs', np.nan)
            summary_row['ablation_Params_M'] = a.get('Parameters (M)', np.nan)
        summary_path = os.path.join(output_dir, 'summary.csv')
        pd.DataFrame([summary_row]).to_csv(summary_path, index=False)
        print(f"   [+] summary.csv: {summary_path}")
        if attributes is not None and 'Scenario 1 (Baseline)' in results:
            b = results['Scenario 1 (Baseline)']
            if 'per_attribute' in b:
                pa = b['per_attribute']
                df_attr = pd.DataFrame({
                    'Attribute':    attributes,
                    'Precision':    pa.get('Precision', []),
                    'Recall':       pa.get('Recall', []),
                    'F1':           pa.get('F1-Score', []),
                    'mA':           pa.get('mA', []),
                })
                _save_csv_and_sheet(df_attr, output_dir, 'per_attribute_baseline.csv')
                print(f"   [+] per_attribute_baseline.csv")
        _per_attr_subset(results, 'Scenario 2 (Resolution)', attributes,
                         output_dir, 'per_attribute_resolution.csv')
        _per_attr_subset(results, 'Scenario 3 (Blur)',       attributes,
                         output_dir, 'per_attribute_blur.csv')
        _per_attr_subset(results, 'Scenario 4 (Occlusion)',  attributes,
                         output_dir, 'per_attribute_occlusion.csv')
        _plot_subset_bars(results, 'Scenario 2 (Resolution)',
                          'Resolution', charts_dir, 'chart_resolution.png')
        _plot_subset_bars(results, 'Scenario 3 (Blur)',
                          'Blur', charts_dir, 'chart_blur.png')
        _plot_subset_bars(results, 'Scenario 4 (Occlusion)',
                          'Occlusion', charts_dir, 'chart_occlusion.png')
        excel_path = os.path.join(output_dir, 'report.xlsx')
        csv_files = {
            'Summary':           'summary.csv',
            'Baseline Per-Attr': 'per_attribute_baseline.csv',
            'Resolution Per-Attr':'per_attribute_resolution.csv',
            'Blur Per-Attr':     'per_attribute_blur.csv',
            'Occlusion Per-Attr':'per_attribute_occlusion.csv',
        }
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            for sheet_name, fname in csv_files.items():
                fpath = os.path.join(output_dir, fname)
                if os.path.exists(fpath):
                    pd.read_csv(fpath).to_excel(writer, sheet_name=sheet_name, index=False)
        print(f"   [+] report.xlsx: {excel_path}")
        print(f"\n[+] Hoàn thành xuất báo cáo!")
def _save_csv_and_sheet(df: pd.DataFrame, output_dir: str, filename: str):
    df.to_csv(os.path.join(output_dir, filename), index=False)
def _per_attr_subset(results: dict, scenario_key: str, attributes,
                     output_dir: str, filename: str):
    if scenario_key not in results or attributes is None:
        return
    data = results[scenario_key]
    n_attrs = len(attributes)
    df_out = pd.DataFrame({'Attribute': attributes})
    for full_key, metrics in data.items():
        if not isinstance(metrics, dict):
            continue
        label = full_key.split(': ')[-1]   
        group = label.split('_', 1)[-1]    
        per_attr = metrics.get('per_attribute', {})
        if per_attr:
            f1_vals  = per_attr.get('F1-Score', [np.nan] * n_attrs)
            mA_vals  = per_attr.get('mA',       [np.nan] * n_attrs)
        else:
            f1_vals  = [metrics.get('Macro F1', np.nan)] * n_attrs
            mA_vals  = [metrics.get('mA',        np.nan)] * n_attrs
        df_out[f'{group}_F1'] = f1_vals
        df_out[f'{group}_mA'] = mA_vals
    _save_csv_and_sheet(df_out, output_dir, filename)
    print(f"   [+] {filename}")
def _plot_subset_bars(results: dict, scenario_key: str, title_prefix: str,
                      charts_dir: str, filename: str):
    if scenario_key not in results:
        return
    data = results[scenario_key]
    groups, ma_vals, f1_vals = [], [], []
    for full_key, metrics in data.items():
        if not isinstance(metrics, dict):
            continue
        label = full_key.split(': ')[-1].split('_', 1)[-1]
        groups.append(label)
        ma_vals.append(metrics.get('mA', 0))
        f1_vals.append(metrics.get('Macro F1', 0))
    if not groups:
        return
    x = np.arange(len(groups))
    w = 0.35
    fig, ax = plt.subplots(figsize=(max(6, len(groups) * 2), 5))
    ax.bar(x - w/2, ma_vals, w, label='mA',       color='steelblue')
    ax.bar(x + w/2, f1_vals, w, label='Macro F1', color='coral')
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Score')
    ax.set_title(f'{title_prefix}: mA vs Macro F1 per Subset')
    ax.legend()
    plt.tight_layout()
    path = os.path.join(charts_dir, filename)
    plt.savefig(path, dpi=200)
    plt.close()
    print(f"   [+] chart: {path}")