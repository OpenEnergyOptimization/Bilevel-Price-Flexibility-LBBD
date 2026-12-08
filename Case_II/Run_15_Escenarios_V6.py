"""Run 15 EC combinations for Exact and McK (30 independent runs).

Each inactive EC location keeps its conventional MV bus demand; only the
selected ECs replace the native active-power load and join the bilevel model.
Run: python Run_15_Escenarios_V6.py
Options: --dry-run, --alg Exacto, --alg McK, --retry-failed
"""
import argparse
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zipfile import BadZipFile
import pandas as pd

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / 'Resultados_15_Escenarios'
LIMIT_SECONDS = 3 * 60 * 60
SCRIPTS = {'Exacto': 'EC_MV_4EC_SOC_15escenarios.py',
           'McK': 'EC_MV_4EC_McK_15escenarios.py'}
CANDIDATES = ('EC1', 'EC2', 'EC3', 'EC4')
# Change the order below to choose which scenarios run first.
# You may also remove entries to run only selected combinations.
# SCENARIO_ORDER = (
#     'EC1', 'EC3', 'EC4',
#     'EC12', 'EC13', 'EC14', 'EC23', 'EC24', 'EC34',
#     'EC123', 'EC124', 'EC134', 'EC234',
#     'EC1234', 'EC2'
# )
SCENARIO_ORDER = (
    'EC2', #'EC12', 'EC123', 'EC124', 'EC1234'
)
PLACEMENT = {'EC1': 7, 'EC2': 32, 'EC3': 23, 'EC4': 14}
INPUT_FILES = {
    'MV_Input_33_MW_units.xlsx': 'MV_Input_33_MW_units(3).xlsx',
    'EC1_LVDN.xlsx': 'EC1_LVDN(3).xlsx',
    'EC2_LVDN.xlsx': 'EC2_LVDN(6).xlsx',
    'CIGRE_EC3.xlsx': 'CIGRE_EC3.xlsx',
    'CIGRE_EC4.xlsx': 'CIGRE_EC4.xlsx',
}


def prepare_inputs():
    for dest, original in INPUT_FILES.items():
        target = BASE / dest
        if not target.exists():
            source = BASE / original
            if not source.exists():
                raise FileNotFoundError(f'Missing input: {source}')
            shutil.copy2(source, target)


def scenarios():
    for count in range(1, 5):
        for active in itertools.combinations(CANDIDATES, count):
            yield active



def ordered_scenarios():
    valid = {'EC' + ''.join(e[-1] for e in active): active for active in scenarios()}
    if len(SCENARIO_ORDER) != len(set(SCENARIO_ORDER)):
        raise ValueError('SCENARIO_ORDER contains duplicate scenarios')
    unknown = set(SCENARIO_ORDER) - set(valid)
    if unknown:
        raise ValueError(f'Invalid scenarios in SCENARIO_ORDER: {sorted(unknown)}')
    return [valid[sid] for sid in SCENARIO_ORDER]


def read_excel_safe(path, sheet):
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_excel(path, sheet_name=sheet)
    except (ValueError, OSError, KeyError, BadZipFile, EOFError):
        return pd.DataFrame()


def load_case(alg, active, status):
    sid = 'EC' + ''.join(e[-1] for e in active)
    folder = OUTPUT / alg / sid
    record = {'Algorithm': alg, 'Scenario': sid,
              'N_ECs': len(active), 'Active_ECs': ', '.join(active),
              'Traditional_buses': ', '.join(str(PLACEMENT[e]) for e in CANDIDATES if e not in active),
              'Execution_Status': status.get('Status', 'NOT_STARTED'),
              'Elapsed_s': status.get('Elapsed_s'),
              'Line_loading_HPR': 0.80}
    details = []
    final_files = sorted(folder.glob('Results_Final_Summary_Bilevel*.xlsx'))
    if final_files:
        objectives = read_excel_safe(final_files[0], 'Final_Objectives')
        for _, row in objectives.iterrows():
            if str(row.get('System', '')) == 'MV':
                record['FO_MV_EUR'] = row.get('Final_Objective [EUR]')
            else:
                record[f'FO_{row["System"]}_Phi_EUR'] = row.get('Final_Objective [EUR]')
    large_files = sorted(folder.glob('Results_Bilevel_Coordination*.xlsx'))
    if large_files:
        filepath = large_files[0]
        exchange = read_excel_safe(filepath, 'EC_HPR_vs_Follower')
        history = read_excel_safe(filepath, 'Algorithm_History')
        if not history.empty:
            record['Iterations'] = int(history['Iteration'].max())
            last = history[history['Iteration'] == record['Iterations']]
            record['Converged'] = bool(last['Status'].astype(str).str.endswith('CONVERGED').all())
            record['HPR_Solver_Time_s'] = (history.drop_duplicates('Iteration')
                                          ['HPR_Wall_Time [s]'].sum())
            record['Followers_Solver_Time_s'] = history['Follower_Wall_Time [s]'].sum()
        if not exchange.empty:
            for _, row in exchange.iterrows():
                details.append({
                    'Algorithm': alg, 'Scenario': sid, 'N_ECs': len(active),
                    'EC': row['EC'], 'MV_Bus': row['MV_Bus'],
                    'Hour': row['Hour'], 'Price_EUR_MWh': row['Lambda_Flex [EUR/MWh]'],
                    'Y_neg': row['Y_neg [-]'], 'Y_pos': row['Y_pos [-]'],
                    'Flex_neg_kW': row['Follower_Fx_Neg [kW]'],
                    'Flex_pos_kW': row['Follower_Fx_Pos [kW]'],
                    'Flex_total_kW': row['Follower_Fx_Total [kW]'],
                    'Requested_neg_kW': row.get('Requested_Fx_Neg_Stage2 [kW]'),
                    'Requested_pos_kW': row.get('Requested_Fx_Pos_Stage2 [kW]'),
                    'Result': 'FINAL',
                })
    else:
        chk = read_excel_safe(folder / 'Checkpoint_Stage3.xlsx', 0)
        if not chk.empty:
            record['Iterations'] = int(chk['Iteration'].iloc[0])
            record['FO_MV_EUR'] = chk['FO_MV_HPR_EUR'].iloc[0]
            for e, g in chk.groupby('EC'):
                record[f'FO_{e}_Phi_EUR'] = g['FO_EC_Phi_EUR'].iloc[0]
            for _, row in chk.iterrows():
                details.append({
                    'Algorithm': alg, 'Scenario': sid, 'N_ECs': len(active),
                    'EC': row['EC'], 'MV_Bus': row['MV_Bus'], 'Hour': row['Hour'],
                    'Price_EUR_MWh': row['Lambda_EUR_MWh'],
                    'Y_neg': row['Y_neg'], 'Y_pos': row['Y_pos'],
                    'Flex_neg_kW': row['Flex_neg_kW'],
                    'Flex_pos_kW': row['Flex_pos_kW'],
                    'Flex_total_kW': row['Flex_neg_kW'] + row['Flex_pos_kW'],
                    'Result': 'CHECKPOINT_NOT_FINAL',
                })
    # Persist Stage-2 activations even if Stage 3 never completes.
    mv = folder / 'Results_MV_Activation.xlsx'
    neg, pos = read_excel_safe(mv, 'EC_Y_neg'), read_excel_safe(mv, 'EC_Y_pos')
    if not neg.empty and not pos.empty:
        for e in active:
            bus = PLACEMENT[e]
            n = neg[neg['MV_Bus'] == bus]
            p = pos[pos['MV_Bus'] == bus]
            if len(n) and len(p):
                cols_n = [c for c in n if str(c).startswith('t=')]
                cols_p = [c for c in p if str(c).startswith('t=')]
                record[f'{e}_Y_neg_count'] = int(round(n.iloc[0][cols_n].sum()))
                record[f'{e}_Y_pos_count'] = int(round(p.iloc[0][cols_p].sum()))
    for e in active:
        d = [x for x in details if x['EC'] == e]
        if d:
            record[f'{e}_Flex_total_kWh'] = sum(x['Flex_total_kW'] for x in d)  # 1h intervals
            record[f'{e}_Flex_neg_kWh'] = sum(x['Flex_neg_kW'] for x in d)
            record[f'{e}_Flex_pos_kWh'] = sum(x['Flex_pos_kW'] for x in d)
            record[f'{e}_Price_active_mean_EUR_MWh'] = (
                sum(x['Price_EUR_MWh'] for x in d if x['Y_neg'] + x['Y_pos'] > 0) /
                max(1, sum(x['Y_neg'] + x['Y_pos'] > 0 for x in d)))
    return record, details



def show_activations(folder, active):
    """Print Stage-2 activation hours as soon as its Excel is available."""
    file = folder / 'Results_MV_Activation.xlsx'
    if not file.exists():
        return False
    try:
        neg = pd.read_excel(file, sheet_name='EC_Y_neg')
        pos = pd.read_excel(file, sheet_name='EC_Y_pos')
    except (OSError, ValueError, KeyError, PermissionError, EOFError, BadZipFile):
        return False  # Excel may still be in the process of being written.
    print('  Stage 2 - activaciones:', flush=True)
    total = 0
    for ec in active:
        bus = PLACEMENT[ec]
        n = neg.loc[neg['MV_Bus'] == bus]
        q = pos.loc[pos['MV_Bus'] == bus]
        if n.empty or q.empty:
            print(f'    {ec} (bus {bus}): sin datos de activacion', flush=True)
            continue
        hours_neg = [int(str(c).split('=')[1].split(' ')[0])
                     for c in n.columns if str(c).startswith('t=')
                     and pd.to_numeric(n.iloc[0][c], errors='coerce') > 0.5]
        hours_pos = [int(str(c).split('=')[1].split(' ')[0])
                     for c in q.columns if str(c).startswith('t=')
                     and pd.to_numeric(q.iloc[0][c], errors='coerce') > 0.5]
        total += len(hours_neg) + len(hours_pos)
        print(f'    {ec} (bus {bus}): Y_neg={hours_neg or "ninguna"}; '
              f'Y_pos={hours_pos or "ninguna"}', flush=True)
    print(f'  TOTAL: {total} activaciones' if total else
          '  SIN ACTIVACIONES: ninguna EC tiene Y_neg/Y_pos.', flush=True)
    return True


def consolidate():
    summary, hourly = [], []
    for alg in SCRIPTS:
        for active in scenarios():
            sid = 'EC' + ''.join(e[-1] for e in active)
            p = OUTPUT / alg / sid / 'execution_status.json'
            status = json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}
            row, rows = load_case(alg, active, status)
            summary.append(row)
            hourly.extend(rows)
    dest = OUTPUT / 'Consolidado_30_Ejecuciones.xlsx'
    temp = OUTPUT / 'Consolidado_30_Ejecuciones_tmp.xlsx'
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(temp, engine='openpyxl') as writer:
        pd.DataFrame(summary).to_excel(writer, sheet_name='Summary', index=False)
        pd.DataFrame(hourly, columns=['Algorithm', 'Scenario', 'N_ECs', 'EC', 'MV_Bus', 'Hour',
                    'Price_EUR_MWh', 'Y_neg', 'Y_pos', 'Flex_neg_kW', 'Flex_pos_kW',
                    'Flex_total_kW', 'Requested_neg_kW', 'Requested_pos_kW', 'Result']
                     ).to_excel(writer, sheet_name='Prices_Flex_Activations', index=False)
        for ws in writer.book.worksheets:
            ws.freeze_panes = 'A2'
            ws.auto_filter.ref = ws.dimensions
            from openpyxl.styles import Font, PatternFill
            for cell in ws[1]:
                cell.font = Font(bold=True, color='FFFFFF')
                cell.fill = PatternFill('solid', fgColor='214E73')
            for col in ws.columns:
                letter = col[0].column_letter
                ws.column_dimensions[letter].width = min(35, max(13, len(str(col[0].value)) + 2))
    os.replace(temp, dest)
    print(f'Consolidated: {dest}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--alg', choices=tuple(SCRIPTS), help='Run one algorithm only')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    prepare_inputs()
    if args.dry_run:
        for alg in ([args.alg] if args.alg else SCRIPTS):
            for active in ordered_scenarios():
                print(f'{alg:7} {",".join(active):20} | Traditional: '
                      f'{",".join(e for e in CANDIDATES if e not in active)}')
        return
    try:
        for alg in ([args.alg] if args.alg else SCRIPTS):
            for active in ordered_scenarios():
                sid = 'EC' + ''.join(e[-1] for e in active)
                folder = OUTPUT / alg / sid
                folder.mkdir(parents=True, exist_ok=True)
                status_file = folder / 'execution_status.json'
                if status_file.exists():
                    try:
                        old = json.loads(status_file.read_text(encoding='utf-8'))
                    except (ValueError, OSError):
                        old = {}
                    # A previous runner could mark a completed optimization as ERROR
                    # when it read an Excel during its creation (BadZipFile).
                    final = list(folder.glob('Results_Final_Summary_Bilevel*.xlsx'))
                    bilevel = list(folder.glob('Results_Bilevel_Coordination*.xlsx'))
                    if old.get('Status') == 'ERROR' and final and bilevel:
                        from zipfile import is_zipfile
                        if all(is_zipfile(f) for f in (final[0], bilevel[0])):
                            old['Status'] = 'FINISHED'
                            old['Recovered_from_outputs'] = True
                            old.pop('Error', None)
                            status_file.write_text(json.dumps(old, indent=2), encoding='utf-8')
                            print(f'Recovered completed run: {alg}/{sid}', flush=True)
                    if old.get('Status') == 'FINISHED' or not args.retry_failed:
                        print(f'Skipping existing run: {alg}/{sid}', flush=True)
                        continue
                script = BASE / SCRIPTS[alg]
                env = os.environ.copy()
                env['EC_ACTIVE'] = ','.join(active)
                print(f'Running {alg}/{sid} [{env["EC_ACTIVE"]}]', flush=True)
                started = time.monotonic()
                status = {'Status': 'RUNNING', 'Active_ECs': list(active),
                          'Traditional_ECs': [e for e in CANDIDATES if e not in active]}
                status_file.write_text(json.dumps(status, indent=2), encoding='utf-8')
                try:
                    log_path = folder / 'execution.log'
                    with log_path.open('w', encoding='utf-8') as log:
                        with subprocess.Popen([sys.executable, '-u', str(script)], cwd=folder,
                                              env=env, stdout=log, stderr=subprocess.STDOUT) as proc:
                            activations_shown = False
                            timed_out = False

                            with log_path.open('r', encoding='utf-8', errors='replace') as live_log:
                                while True:

                                    chunk = live_log.read()
                                    if chunk:
                                        print(chunk, end='', flush=True)
                                    if not activations_shown:
                                        activations_shown = show_activations(folder, active)
                                    if proc.poll() is not None:
                                        break
                                    now = time.monotonic()
                                    if now - started >= LIMIT_SECONDS:
                                        proc.kill()
                                        proc.wait()
                                        timed_out = True
                                        break
                                    time.sleep(1)

                                chunk = live_log.read()
                                if chunk:
                                    print(chunk, end='', flush=True)
                            if not activations_shown:
                                show_activations(folder, active)
                            status['Status'] = ('TIME_LIMIT_3H' if timed_out else
                                                'FINISHED' if proc.returncode == 0 else 'ERROR')
                            status['Return_Code'] = proc.returncode
                except Exception as exc:
                    status['Status'] = 'ERROR'
                    status['Error'] = repr(exc)
                finally:
                    status['Elapsed_s'] = round(time.monotonic() - started, 3)
                    status_file.write_text(json.dumps(status, indent=2), encoding='utf-8')
                    print(f'{alg}/{sid}: {status["Status"]}, {status["Elapsed_s"]:.1f}s', flush=True)
                    consolidate()  
    except KeyboardInterrupt:
        print('Interrupted. Completed scenarios and current checkpoints remain on disk.', flush=True)
        consolidate()
        raise
    consolidate()


if __name__ == '__main__':
    main()
