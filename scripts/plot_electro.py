#!/usr/bin/env python3
import os
import requests
import pandas as pd
import argparse
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

DATA_DIR = "data"
OUT_DIR = "outputs"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

ELECTRO_URL = "https://www.indec.gob.ar/ftp/cuadros/economia/sh_electro_05_26.xls"
IPC_URL = "https://www.indec.gob.ar/ftp/cuadros/economia/sh_ipc_05_26.xls"

def download(url, path):
    if os.path.exists(path):
        print(f"Using existing {path}")
        return
    print(f"Downloading {url} -> {path}")
    r = requests.get(url)
    r.raise_for_status()
    with open(path, "wb") as f:
        f.write(r.content)

def find_table_from_raw(df_raw, cuadro_number):
    # locate a cell that contains 'CUADRO' and the number
    target = f"CUADRO {cuadro_number}"
    target_lower = target.lower()
    for i in range(len(df_raw)):
        for j in range(len(df_raw.columns)):
            val = str(df_raw.iat[i, j]) if pd.notna(df_raw.iat[i, j]) else ""
            if target_lower in val.lower():
                # assume table header is a few rows below: search for a row with month names or 'Periodo'
                for header_row in range(i+1, min(i+10, len(df_raw))):
                    rowvals = df_raw.iloc[header_row].astype(str).str.lower().tolist()
                    if any(x.strip() in ['periodo','periodo/','mes','meses','período','periodo:'] for x in rowvals):
                        return header_row
                    # look for month abbreviations
                    months = ['ene','feb','mar','abr','may','jun','jul','ago','sep','oct','nov','dic']
                    if any(any(m in c for m in months) for c in rowvals if c != 'nan'):
                        return header_row
                # fallback: next row
                return i+1
    return None

def parse_table_from_file(path, cuadro_number):
    xls = pd.read_excel(path, sheet_name=None, header=None)
    tables = {}
    target_sheet = f"cuadro {cuadro_number}"
    for sheet_name, df_raw in xls.items():
        # prefer sheets whose name matches 'Cuadro X'
        if target_sheet in str(sheet_name).lower():
            header_row = find_table_from_raw(df_raw, cuadro_number)
        else:
            # skip other sheets to avoid false positives (like Índice)
            continue
        if header_row is None:
            continue
        df = df_raw.copy()
        df.columns = df.iloc[header_row].fillna(method='ffill')
        df = df.iloc[header_row+1:]
        df = df.dropna(how='all')
        # leave original column names (first column may be 'Período')
        tables[sheet_name] = df
    return tables

def long_from_wide(df):
    # df: first column is Categoria, other columns are periods (strings)
    df2 = df.copy()
    # coerce column names to plain strings (handles multiindex/tuple headers)
    df2.columns = [" ".join(map(str, c)) if isinstance(c, (list, tuple)) else str(c) for c in df2.columns]
    idcol = df2.columns[0]
    # handle INDEC style where first columns are Year and Month (Período in header)
    if idcol and 'per' in idcol.lower():
        # assume first column: year, second: month name, rest: categories
        # forward-fill year column: INDEC sheets typically put year only on January rows
        years = df2.iloc[:, 0].fillna(method='ffill').astype(str).str.strip()
        months = df2.iloc[:, 1].astype(str).str.strip()
        # map Spanish month names to numbers
        month_map = {
            'enero':1,'febrero':2,'marzo':3,'abril':4,'mayo':5,'junio':6,
            'julio':7,'agosto':8,'septiembre':9,'octubre':10,'noviembre':11,'diciembre':12,
            'ene':1,'feb':2,'mar':3,'abr':4,'may':5,'jun':6,'jul':7,'ago':8,'sep':9,'oct':10,'nov':11,'dic':12
        }
        periodo = []
        for y, m in zip(years, months):
            try:
                yy = int(y)
            except Exception:
                periodo.append(pd.NaT)
                continue
            mlow = str(m).lower()
            month_num = None
            # if month is numeric
            try:
                month_num = int(mlow)
            except Exception:
                for k in month_map:
                    if k in mlow:
                        month_num = month_map[k]
                        break
            if month_num is None:
                periodo.append(pd.NaT)
            else:
                periodo.append(pd.Timestamp(year=yy, month=month_num, day=1))
        df2 = df2.copy()
        df2['Periodo_dt'] = periodo
        # melt across category columns (from column index 2 onwards)
        cat_cols = list(df2.columns[2:-1]) if df2.shape[1] > 3 else list(df2.columns[2:])
        rows = []
        for _, r in df2.iterrows():
            pd_dt = r['Periodo_dt']
            for col in cat_cols:
                rows.append({'Periodo_dt': pd_dt, 'Categoria': col, 'Valor': r[col]})
        dfm = pd.DataFrame(rows)
        dfm = dfm.dropna(subset=['Periodo_dt', 'Valor'])
        dfm['Valor'] = pd.to_numeric(dfm['Valor'].astype(str).str.replace(',','.'), errors='coerce')
        return dfm

    # manual melt to avoid potential multi-dim column issues
    rows = []
    if len(df2.columns) < 2:
        return pd.DataFrame(columns=[idcol, 'Periodo', 'Valor'])
    for _, r in df2.iterrows():
        cat = r[idcol]
        for col in df2.columns[1:]:
            val = r.get(col)
            rows.append({idcol: cat, 'Periodo': col, 'Valor': val})
    dfm = pd.DataFrame(rows)
    if 'Valor' in dfm.columns:
        dfm = dfm.dropna(subset=['Valor'])
    else:
        return pd.DataFrame(columns=[idcol, 'Periodo', 'Valor'])
    dfm['Periodo'] = dfm['Periodo'].astype(str).str.replace('\n',' ').str.strip()
    # try parsing Periodo to datetime
    def parse_period(s):
        for fmt in ["%Y-%m", "%Y-%b", "%Y %b", "%b %Y", "%Y/%m/%d", "%d/%m/%Y", "%m/%Y", "%Y"]:
            try:
                return pd.to_datetime(s, errors='coerce')
            except Exception:
                continue
        return pd.to_datetime(s, errors='coerce')
    dfm['Periodo_dt'] = pd.to_datetime(dfm['Periodo'], errors='coerce')
    # some Periodo values may be like '2004M01' -> handle that
    mask = dfm['Periodo_dt'].isna()
    if mask.any():
        dfm.loc[mask, 'Periodo_dt'] = dfm.loc[mask, 'Periodo'].str.extract(r'(\d{4})\D?(\d{2})')[0].fillna('') + '-' + dfm.loc[mask, 'Periodo'].str.extract(r'(\d{4})\D?(\d{2})')[1].fillna('')
        try:
            dfm.loc[mask, 'Periodo_dt'] = pd.to_datetime(dfm.loc[mask, 'Periodo_dt'], format='%Y-%m', errors='coerce')
        except Exception:
            pass
    dfm = dfm.dropna(subset=['Periodo_dt'])
    dfm['Valor'] = pd.to_numeric(dfm['Valor'].astype(str).str.replace(',','.'), errors='coerce')
    return dfm.rename(columns={dfm.columns[0]: 'Categoria'})

def build_series_from_tables(tables):
    # combine sheets and pick rows where Categoria is 'Total' for Cuadro 1
    combined = pd.DataFrame()
    for sheet, df in tables.items():
        long = long_from_wide(df)
        combined = pd.concat([combined, long], ignore_index=True)
    return combined

def extract_cpi(ipc_path):
    # specialized parsing for 'Índices IPC Cobertura Nacional' sheet
    xls = pd.read_excel(ipc_path, sheet_name=None, header=None)
    for sheet_name, df_raw in xls.items():
        if 'índices ipc cobertura nacional' in str(sheet_name).lower():
            df = df_raw
            # find header row that contains datetimes (dates across columns)
            header_row = None
            for i in range(min(10, len(df))):
                # if row contains any datetime objects, pick it
                if any(isinstance(x, (pd.Timestamp, datetime)) for x in df.iloc[i].tolist()):
                    header_row = i
                    break
            if header_row is None:
                # fallback: search for 'Total nacional' row
                for i in range(len(df)):
                    if df.iloc[i].astype(str).str.contains('total nacional', case=False, na=False).any():
                        header_row = i
                        break
            if header_row is None:
                continue
            # find the exact 'Nivel general' row index (values)
            value_row = None
            for i in range(header_row+1, min(len(df), header_row+40)):
                rowvals = df.iloc[i].astype(str).str.strip().str.lower()
                if any((rv == 'nivel general') for rv in rowvals):
                    value_row = i
                    break
            if value_row is None:
                continue
            # columns are the header_row entries (from col 1 onward), values in value_row from col 1 onward
            cols = df.iloc[header_row].tolist()[1:]
            vals = df.iloc[value_row].tolist()[1:]
            # coerce cols to datetimes
            cols_dt = []
            for c in cols:
                try:
                    cols_dt.append(pd.to_datetime(c))
                except Exception:
                    cols_dt.append(pd.NaT)
            ser = pd.Series(vals, index=pd.DatetimeIndex(cols_dt))
            ser = ser.dropna()
            ser = pd.to_numeric(ser, errors='coerce')
            ser = ser.sort_index()
            return ser
    # fallback: try first sheet
    first = list(xls.values())[0]
    first.columns = first.iloc[0]
    df = first.iloc[1:]
    # try to find a column with numeric values
    for col in df.columns[1:]:
        ser = pd.to_numeric(df[col], errors='coerce')
        if ser.notna().sum() > 10:
            # attempt to parse index from first column
            idx = pd.to_datetime(df.iloc[:,0], errors='coerce')
            ser.index = idx
            ser = ser.dropna()
            return ser
    raise RuntimeError('Could not parse IPC file')

def main():
    download(ELECTRO_URL, os.path.join(DATA_DIR, 'sh_electro_05_26.xls'))
    download(IPC_URL, os.path.join(DATA_DIR, 'sh_ipc_05_26.xls'))

    electro_tables_1 = parse_table_from_file(os.path.join(DATA_DIR, 'sh_electro_05_26.xls'), 1)
    electro_tables_2 = parse_table_from_file(os.path.join(DATA_DIR, 'sh_electro_05_26.xls'), 2)

    if not electro_tables_1:
        print('Warning: Cuadro 1 not found automatically. Trying all sheets...')
        electro_tables_1 = parse_table_from_file(os.path.join(DATA_DIR, 'sh_electro_05_26.xls'), 1)
    if not electro_tables_2:
        print('Warning: Cuadro 2 not found automatically. Trying all sheets...')
        electro_tables_2 = parse_table_from_file(os.path.join(DATA_DIR, 'sh_electro_05_26.xls'), 2)

    df1 = build_series_from_tables(electro_tables_1)
    df2 = build_series_from_tables(electro_tables_2)

    # extract CPI
    ipc = extract_cpi(os.path.join(DATA_DIR, 'sh_ipc_05_26.xls'))
    ipc = ipc.sort_index()

    # pick last available month from electro data
    last_date = max(df1['Periodo_dt'].max(), df2['Periodo_dt'].max())
    print('Last date in electro data:', last_date)
    # get CPI value for last_date (or nearest prior)
    ipc_last = ipc.asof(last_date)
    print('CPI at last date (used as base):', ipc_last)

    # pivot Cuadro 1 to series for Total
    df1_pivot = df1.pivot_table(index='Periodo_dt', columns='Categoria', values='Valor')
    df2_pivot = df2.pivot_table(index='Periodo_dt', columns='Categoria', values='Valor')

    # deflate: real = nominal * (ipc_last / ipc_t)
    def deflate_table(pivot):
        pivot = pivot.sort_index()
        # align with ipc
        aligned_ipc = ipc.reindex(pivot.index, method='ffill')
        factor = ipc_last / aligned_ipc
        real = pivot.multiply(factor, axis=0)
        return real

    real1 = deflate_table(df1_pivot)
    real2 = deflate_table(df2_pivot)

    # Save Total series and categories
    total = real1.get('Total') if 'Total' in real1.columns else real1.iloc[:,0]
    total.name = 'Total'
    
    # Plot Televisores, video y fotografía only (values in millones de pesos)
    scale = 1e3
    tele_name = 'Televisores, video y fotografía'
    plt.figure(figsize=(8,6))
    plotted = False
    if tele_name in real2.columns:
        plt.plot(real2.index, real2[tele_name] / scale, label='_nolegend_', linewidth=2, color='C0')
        plotted = True
    elif tele_name in real1.columns:
        plt.plot(real1.index, real1[tele_name] / scale, label='_nolegend_', linewidth=2, color='C0')
        plotted = True
    else:
        print(f'Warning: "{tele_name}" not found in Cuadro 2 or Cuadro 1 columns')

    # highlight 2022 World Cup (Nov 2022 -> Dec 2022)
    start_wc_2022 = pd.Timestamp('2022-11-01')
    end_wc_2022 = pd.Timestamp('2022-12-31')
    plt.axvspan(start_wc_2022, end_wc_2022, color='orange', alpha=0.12)
    # highlight 2026 World Cup (June 2026)
    start_wc_2026 = pd.Timestamp('2026-06-01')
    end_wc_2026 = pd.Timestamp('2026-06-30')
    plt.axvspan(start_wc_2026, end_wc_2026, color='green', alpha=0.10)

    # extend xlim to at least June 2026 so future highlight is visible
    xmin = min(real2.index.min(), real1.index.min())
    xmax = max(real2.index.max(), real1.index.max())
    if xmax < pd.Timestamp('2026-06-30'):
        plt.xlim(xmin, pd.Timestamp('2026-06-30'))

    # Labels, title and subtitle
    plt.ylabel('Ventas (miles de millones de pesos)')
    main_title = 'Ventas de Televisores y relacionados - Argentina'
    subtitle = f'A precios constantes de {last_date.strftime("%m-%Y")}'
    ax = plt.gca()
    ax.set_title(subtitle, fontsize=9, y=1.01)
    plt.suptitle(main_title, fontsize=12, y=0.965)
    ax.yaxis.set_label_position('left')
    ax.yaxis.tick_left()
    ax.yaxis.tick_right()
    ax.tick_params(axis='y', which='both', left=True, right=False, labelleft=True, labelright=True, length=6, direction='in')
    ax.grid(axis='y', color='lightgrey', linestyle='--', linewidth=0.6, alpha=0.7)

    # ensure World Cup start months appear in legend (show only the start month)
    ax.axvline(start_wc_2022, color='orange', linewidth=1.2, linestyle='-', label='Copa Mundial 2022')
    dec_2023 = pd.Timestamp('2023-12-01')
    ax.axvline(dec_2023, color='purple', linewidth=1.5, linestyle='--', label='Asume Milei')
    ax.axvline(start_wc_2026, color='green', linewidth=1.2, linestyle='-', label='Copa Mundial 2026')

    # Build legend with specific order and without the Televisores series
    handles, labels = ax.get_legend_handles_labels()
    desired = ['Copa Mundial 2022', 'Asume Milei', 'Copa Mundial 2026']
    ordered = []
    ordered_labels = []
    for d in desired:
        if d in labels:
            idx = labels.index(d)
            ordered.append(handles[idx])
            ordered_labels.append(labels[idx])
    if ordered:
        ax.legend(ordered, ordered_labels, loc='upper left')
    if plotted:
        plt.legend()

    # add a small footnote with data sources and repository link
    try:
        repo_url = os.popen('git -C "' + os.path.abspath('.') + '" config --get remote.origin.url').read().strip()
    except Exception:
        repo_url = ''
    if not repo_url:
        repo_url = f'Local repo: {os.path.abspath(os.path.curdir)}'

    foot_line1 = 'Fuentes de datos: INDEC (ventas de electrodomésticos: sh_electro_05_26.xls; inflación: sh_ipc_05_26.xls).'
    foot_line2 = 'Ver código en github.com/rquiroga7/electrodomesticos_ARG'
    foot = foot_line1 + '\n' + foot_line2
    plt.figtext(0.01, 0.03, foot, ha='left', va='bottom', fontsize=7)

    ax.set_ylim(bottom=0)
    plt.tight_layout(rect=[0,0.06,1,0.99])
    path_focus = os.path.join(OUT_DIR, 'electro_total_televisores.png')
    plt.savefig(path_focus, dpi=150)
    print('Saved', path_focus)


def generate_smoothed():
    download(ELECTRO_URL, os.path.join(DATA_DIR, 'sh_electro_05_26.xls'))
    download(IPC_URL, os.path.join(DATA_DIR, 'sh_ipc_05_26.xls'))
    electro_tables_1 = parse_table_from_file(os.path.join(DATA_DIR, 'sh_electro_05_26.xls'), 1)
    electro_tables_2 = parse_table_from_file(os.path.join(DATA_DIR, 'sh_electro_05_26.xls'), 2)
    df1 = build_series_from_tables(electro_tables_1)
    df2 = build_series_from_tables(electro_tables_2)
    ipc = extract_cpi(os.path.join(DATA_DIR, 'sh_ipc_05_26.xls'))
    ipc = ipc.sort_index()
    last_date = max(df1['Periodo_dt'].max(), df2['Periodo_dt'].max())
    ipc_last = ipc.asof(last_date)
    # pivot
    df1_pivot = df1.pivot_table(index='Periodo_dt', columns='Categoria', values='Valor')
    df2_pivot = df2.pivot_table(index='Periodo_dt', columns='Categoria', values='Valor')
    # deflate
    aligned_ipc = ipc.reindex(df2_pivot.index, method='ffill')
    factor = ipc_last / aligned_ipc
    real2 = df2_pivot.multiply(factor, axis=0)
    tele_name = 'Televisores, video y fotografía'
    if tele_name in real2.columns:
        series = real2[tele_name].sort_index()
    else:
        # try cuadro1
        series = df1_pivot.get(tele_name)
        series = series.sort_index()
    # scale as in main plot
    scale = 1e3
    series = series / scale
    # smoothing: lagging (non-centered) rolling mean (5 months)
    smooth = series.rolling(window=5, center=False, min_periods=1).mean()

    plt.figure(figsize=(8,6))
    # original monthly series (light grey) - include in legend
    plt.plot(series.index, series.values, color='#d3d3d3', alpha=0.9, linewidth=1, label='Ventas mensuales')
    # smoothed line (black) - include in legend
    plt.plot(smooth.index, smooth.values, color='black', linewidth=2.5, label='Ventas suavizadas')
    # annotations and styling copied from main plot
    plt.ylabel('Ventas (miles de millones de pesos)')
    main_title = 'Ventas de Televisores y relacionados - Argentina'
    plt.suptitle(main_title, fontsize=12, y=0.965)
    ax = plt.gca()
    ax.set_title(f'A precios constantes de {last_date.strftime("%m-%Y")}', fontsize=9, y=1.01)
    ax.yaxis.set_label_position('left')
    ax.yaxis.tick_left()
    # remove tick marks on right side but keep labels on both sides
    ax.yaxis.tick_right()
    ax.tick_params(axis='y', which='both', left=True, right=False, labelleft=True, labelright=True, length=6, direction='in')
    ax.grid(axis='y', color='lightgrey', linestyle='--', linewidth=0.6, alpha=0.7)

    # add vlines matching non-smooth plot and include them in legend
    start_wc_2022 = pd.Timestamp('2022-11-01')
    start_wc_2026 = pd.Timestamp('2026-06-01')
    dec_2023 = pd.Timestamp('2023-12-01')
    ax.axvline(start_wc_2022, color='orange', linewidth=1.2, linestyle='-', label='Copa Mundial 2022')
    ax.axvline(dec_2023, color='purple', linewidth=1.5, linestyle='--', label='Asume Milei')
    ax.axvline(start_wc_2026, color='green', linewidth=1.2, linestyle='-', label='Copa Mundial 2026')

    # Build legend with specific order: monthly, smoothed, then event vlines
    handles, labels = ax.get_legend_handles_labels()
    desired = ['Ventas mensuales', 'Ventas suavizadas', 'Copa Mundial 2022', 'Asume Milei', 'Copa Mundial 2026']
    ordered = []
    ordered_labels = []
    for d in desired:
        if d in labels:
            idx = labels.index(d)
            ordered.append(handles[idx])
            ordered_labels.append(labels[idx])
    if ordered:
        ax.legend(ordered, ordered_labels, loc='upper left')

    # footnote (two lines)
    foot_line1 = 'Fuentes de datos: INDEC (ventas de electrodomésticos: sh_electro_05_26.xls; inflación: sh_ipc_05_26.xls). Serie mensual en gris claro.'
    foot_line2 = 'Suavizado: media móvil no centrada (retardada) de 5 meses (línea negra). Ver código en github.com/rquiroga7/electrodomesticos_ARG'
    foot = foot_line1 + '\n' + foot_line2
    plt.figtext(0.01, 0.03, foot, ha='left', va='bottom', fontsize=7)

    ax.set_ylim(bottom=0)
    out = os.path.join(OUT_DIR, 'electro_total_televisores_smooth.png')
    plt.tight_layout(rect=[0,0.06,1,0.99])
    plt.savefig(out, dpi=150)
    print('Saved', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smooth', action='store_true', help='Create a smoothed Televisores plot')
    args = parser.parse_args()
    # Run the full pipeline and also generate the smoothed plot so all images are produced
    main()
    generate_smoothed()

    
