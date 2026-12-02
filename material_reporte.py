"""Material para el artículo y las diapositivas, generado desde los resultados de los pasos 2 y 3:
- resultados/paso2/fig_ejemplo_senal.png: una señal real antes/después del preprocesamiento y su espectro (en inglés).
- resultados/tablas/{es,en}/*.tex: filas de tablas LaTeX leídas de los CSV (ningún número se copia a mano).
  'es' usa coma decimal (diapositivas) y 'en' punto decimal (artículo).

Uso (Windows): .venv\\Scripts\\python -X utf8 -I material_reporte.py   (después de los pasos 2 y 3)
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.signal import periodogram

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paso2_features as p2   # noqa: E402  (mismo preprocesamiento y misma paleta que el paso 2)

TABLAS = p2.BASE / 'resultados' / 'tablas'
P3 = p2.BASE / 'resultados' / 'paso3'
CORTO = {'es': {'TEPT (Rahmani)': 'TEPT', 'Alzheimer (ds004504)': 'Alzheimer', 'Depresión (Mumtaz)': 'Depresión'},
         'en': {'TEPT (Rahmani)': 'PTSD', 'Alzheimer (ds004504)': "Alzheimer's", 'Depresión (Mumtaz)': 'Depression'}}
GRUPO = {'es': {1: 'Pacientes', 0: 'Controles'}, 'en': {1: 'Patients', 0: 'Controls'}}
FAMILIAS = {'es': {'abs': 'Potencia absoluta', 'rel': 'Potencia relativa', 'ent_espectral': 'Entropía espectral',
                   'ent_permutacion': 'Entropía de permutación', 'ent_muestral': 'Entropía muestral',
                   'todas': r'\textbf{Las 247}'},
            'en': {'abs': 'Absolute power', 'rel': 'Relative power', 'ent_espectral': 'Spectral entropy',
                   'ent_permutacion': 'Permutation entropy', 'ent_muestral': 'Sample entropy',
                   'todas': r'\textbf{All 247}'}}
CONJ = {'es': {'todas': 'Todas', 'sin_abs': 'Sin pot. absoluta'}, 'en': {'todas': 'All', 'sin_abs': 'No abs. power'}}


def num(v, d=2, lang='en'):
    if pd.isna(v):
        return '--'
    t = f'{v:.{d}f}'
    return t.replace('.', '{,}') if lang == 'es' else t


def rango(c, d=2, lang='en'):
    lo, hi = num(min(c), d, lang), num(max(c), d, lang)
    return lo if lo == hi else f'{lo}--{hi}'


def pct(lang):
    return r'\%'


def figura_ejemplo():
    """Control 'típico' de ds004504: el de alfa relativa mediana en O1 (ventanas de 4 s, sin solapamiento)."""
    d = np.load(p2.SALIDA / 'features' / 'alzheimer_v4s_s0.npz')
    col = list(d['nombres']).index('rel_alpha_O1')
    medias = {s: d['X'][d['sujeto'] == s, col].mean() for s in np.unique(d['sujeto'][d['grupo'] == 0])}
    sujeto = sorted(medias, key=medias.get)[len(medias) // 2]
    ruta = p2.DATOS / 'ds004504' / sujeto / 'eeg' / f'{sujeto}_task-eyesclosed_eeg.set'
    crudo, fs = p2.cargar_mne(mne.io.read_raw_eeglab(ruta, preload=True, verbose='error'))
    x, malo = p2.preprocesar(crudo, fs)
    o1 = p2.CANALES.index('O1')

    fig = plt.figure(figsize=(12, 4.8), constrained_layout=True)
    rejilla = fig.add_gridspec(2, 2, width_ratios=[1.3, 1])
    a1, a2, b = fig.add_subplot(rejilla[0, 0]), fig.add_subplot(rejilla[1, 0]), fig.add_subplot(rejilla[:, 1])
    t0, t1 = 60, 64
    tc, tp = np.arange(crudo.shape[1]) / fs, p2.INICIO + np.arange(x.shape[1]) / p2.FS
    c, q = (tc >= t0) & (tc < t1), (tp >= t0) & (tp < t1)
    a1.plot(tc[c], crudo[o1, c] - crudo[o1, c].mean(), color=p2.TENUE, lw=1)
    a1.set_title('A. Raw channel O1: 500 Hz, original reference (4 s)', loc='left', fontsize=10)
    a2.plot(tp[q], x[o1, q], color=p2.SERIES[0], lw=1.6)
    a2.set_title('Same segment preprocessed: 256 Hz, 1–40 Hz, average reference', loc='left', fontsize=10)
    a1.set(ylabel='µV')
    a2.set(ylabel='µV', xlabel='Time (s)')
    a1.sharex(a2)
    a1.tick_params(labelbottom=False)

    ini, X, _ = p2.ventanear(x, malo, 4, 0)
    f, P = periodogram(X[o1], fs=p2.FS, window='hann', axis=-1)   # (ventanas, frecuencias)
    m, media = (f >= 1) & (f < 40), P.mean(0)
    for i, (banda, (lo, hi)) in enumerate(p2.BANDAS.items()):
        if i % 2 == 0:
            b.axvspan(lo, hi, color='#f0efec', lw=0)
        rel = media[(f >= lo) & (f < hi)].sum() / media[m].sum()
        b.text((lo + hi) / 2, 1.01, f'{p2.GRIEGO[banda]}\n{100 * rel:.0f} %', transform=b.get_xaxis_transform(),
               ha='center', va='bottom', fontsize=8.5, color=p2.TINTA2, linespacing=1.1)
    b.semilogy(f[m], P[len(P) // 2, m], color=p2.TENUE, lw=1, label='One 4 s window')
    b.semilogy(f[m], media[m], color=p2.SERIES[0], lw=2, label=f'Average of the {len(ini)} clean windows')
    b.set(xlabel='Frequency (Hz)', ylabel='Power spectral density (µV²/Hz)', xlim=(1, 40))
    b.set_title('B. Spectrum of the same channel and relative band power', loc='left', fontsize=10, pad=30)
    b.legend(frameon=False, fontsize=8, loc='lower left')
    for ax in (a1, a2, b):
        p2.estilo(ax, rejilla='both')
    fig.savefig(p2.SALIDA / 'fig_ejemplo_senal.png', dpi=150)
    plt.close(fig)
    return sujeto


def escribir(lang, nombre, filas):
    (TABLAS / lang).mkdir(parents=True, exist_ok=True)
    (TABLAS / lang / nombre).write_text('\n'.join(filas) + '\n', encoding='utf-8')


def tablas(lang):
    S = p2.SALIDA
    res = pd.read_csv(S / 'resumen.csv').set_index(['dataset', 'ventana_s', 'solape_pct'])
    rv = pd.read_csv(S / 'resumen_ventanas.csv').set_index(['dataset', 'ventana_s', 'solape_pct'])
    suj = pd.read_csv(S / 'sujetos.csv')
    tiempos = pd.read_csv(S / 'tiempos.csv')
    icc = pd.concat([pd.read_csv(S / 'estabilidad_icc.csv'), pd.read_csv(S / 'estabilidad_icc_sampen.csv')])
    icc['familia'] = np.where(icc.tipo.str.startswith('ent'), icc.tipo, icc.tipo.str[:3])
    var = pd.read_csv(S / 'variabilidad.csv')
    var['familia'] = np.where(var.tipo.str.startswith('ent'), var.tipo, var.tipo.str[:3])
    perd = pd.read_csv(S / 'perdida_grupos.csv').set_index(['dataset', 'ventana_s', 'solape_pct', 'grupo'])
    est = pd.read_csv(S / 'estacionariedad.csv').set_index(['dataset', 'ventana_s', 'solape_pct', 'grupo'])
    tse = pd.read_csv(S / 'tiempos_senal_config.csv')
    C = CORTO[lang]

    # Muestra
    filas = []
    for ds in p2.DATASETS:
        for g in (1, 0):
            x = suj[(suj.dataset == ds) & (suj.grupo == g)]
            filas.append(f'{C[ds] if g == 1 else ""} & {GRUPO[lang][g]} & {len(x)} & {int(x.incluido.sum())} & '
                         f'{num(x.pct_segundos_malos.median(), 1, lang)} \\\\')
    escribir(lang, 'muestra.tex', filas)

    # ICC por familia: rango (mín.–máx.) del ICC mediano en las 16 configuraciones
    g = ['dataset', 'ventana_s', 'solape_pct']
    m = icc.groupby(g + ['familia']).icc.median().unstack()
    m['todas'] = icc.groupby(g).icc.median()
    filas = [FAMILIAS[lang][f] + ' & ' + ' & '.join(rango(m.loc[ds, f], 2, lang) for ds in p2.DATASETS) + r' \\'
             for f in FAMILIAS[lang]]
    filas.insert(5, r'\midrule')
    escribir(lang, 'estabilidad_familias.tex', filas)

    # Costo por configuración (medianas de los 132 sujetos)
    med = tiempos.groupby(['ventana_s', 'solape_pct'])[['n_ventanas', 't_extraccion_s']].median()
    mse = tse.groupby(['ventana_s', 'solape_pct']).t_sampen_s.median()
    filas = [f'{v} s & {s} {pct(lang)} & {med.loc[(v, s)].n_ventanas:.0f} & {1000 * med.loc[(v, s)].t_extraccion_s:.0f} & '
             f'{num(mse.loc[(v, s)], 2, lang)} & '
             + ' & '.join(num(res.loc[(ds, v, s)].pct_descartadas, 1, lang) for ds in p2.DATASETS) + r' \\'
             for v, s in p2.CONFIGS]
    escribir(lang, 'costo.tex', filas)

    # Diapositivas: tiempo por sujeto según solapamiento
    filas = [f'{v} s & ' + ' & '.join(f'{1000 * med.loc[(v, s)].t_extraccion_s:.0f}' for s in p2.SOLAPES) + ' & '
             + ' & '.join(num(mse.loc[(v, s)], 1, lang) for s in p2.SOLAPES) + r' \\' for v in p2.VENTANAS]
    escribir(lang, 'costo_diapositivas.tex', filas)

    # Variabilidad entre ventanas: rho1 y ventanas efectivas por configuración
    filas = []
    for v, s in p2.CONFIGS:
        filas.append(f'{v} s & {s} {pct(lang)} & ' + ' & '.join(
            f'{num(rv.loc[(ds, v, s)].rho1_mediana, 2, lang)} & {rv.loc[(ds, v, s)].ventanas_efectivas:.0f}'
            for ds in p2.DATASETS) + r' \\')
        if s == 75 and v != p2.VENTANAS[-1]:
            filas.append(r'\midrule')
    escribir(lang, 'autocorrelacion.tex', filas)

    # CV entre ventanas por familia y longitud de ventana (sin solapamiento)
    cvf = var[var.solape_pct == 0].groupby(['familia', 'dataset', 'ventana_s']).cv.median()
    filas = [FAMILIAS[lang][f] + ' & ' + ' & '.join(num(cvf[(f, ds, v)], 2 if f in ('abs', 'rel') else 3, lang)
                                                    for ds in p2.DATASETS for v in p2.VENTANAS) + r' \\'
             for f in list(FAMILIAS[lang])[:5]]
    escribir(lang, 'cv_familias.tex', filas)

    # Pérdida de ventanas por grupo (0 % de solapamiento)
    filas = []
    for ds in p2.DATASETS:
        for gr in (1, 0):
            filas.append(f'{C[ds] if gr == 1 else ""} & {GRUPO[lang][gr]} & ' + ' & '.join(
                num(perd.loc[(ds, v, 0, gr)].pct_perdida, 1, lang) for v in p2.VENTANAS) + ' & '
                + f'{perd.loc[(ds, 8, 0, gr)].ventanas_min_sujeto:.0f}' + r' \\')
    escribir(lang, 'perdida_grupos.tex', filas)

    # Estacionariedad: % de ventana-canal estacionarias por KPSS, % con cociente de varianzas > 2 y SampEn indefinida
    filas = []
    for ds in p2.DATASETS:
        for gr in (1, 0):
            filas.append(f'{C[ds] if gr == 1 else ""} & {GRUPO[lang][gr]} & ' + ' & '.join(
                num(est.loc[(ds, v, 0, gr)].pct_kpss_estacionaria, 1, lang) for v in p2.VENTANAS) + ' & '
                + ' & '.join(num(est.loc[(ds, v, 0, gr)].pct_var_ratio_gt2, 1, lang) for v in p2.VENTANAS) + r' \\')
    escribir(lang, 'estacionariedad.tex', filas)
    filas = [f'{C[ds] if gr == 1 else ""} & {GRUPO[lang][gr]} & ' + ' & '.join(
        num(est.loc[(ds, v, 0, gr)].pct_kpss_estacionaria, 1, lang) for v in p2.VENTANAS) + r' \\'
        for ds in p2.DATASETS for gr in (1, 0)]
    escribir(lang, 'kpss.tex', filas)
    filas = [f'{C[ds]} & ' + ' & '.join(num(est.loc[(ds, v, 0)].pct_sampen_indefinida.mean(), 2, lang)
                                       for v in p2.VENTANAS) + r' \\' for ds in p2.DATASETS]
    escribir(lang, 'sampen_indefinida.tex', filas)

    # Clasificador: AUC por sujeto y por ventana, rango y mediana en las 16 configuraciones
    if (P3 / 'metricas.csv').exists():
        mt = pd.read_csv(P3 / 'metricas.csv')
        filas = []
        for ds in p2.DATASETS:
            for i, cj in enumerate(('todas', 'sin_abs')):
                x = mt[(mt.dataset == ds) & (mt.conjunto == cj)]
                mejor = x.loc[x.auc_sujeto.idxmax()]
                filas.append(f'{C[ds] if i == 0 else ""} & {CONJ[lang][cj]} & {rango(x.auc_ventana, 2, lang)} & '
                             f'{rango(x.auc_sujeto, 2, lang)} & {num(x.auc_sujeto.median(), 2, lang)} & '
                             f'{rango(x.bacc_sujeto, 2, lang)} & {mejor.ventana_s:.0f} s, {mejor.solape_pct:.0f} {pct(lang)} \\\\')
        escribir(lang, 'clasificador.tex', filas)
        # AUC por sujeto en cada configuración (todas las features)
        filas = []
        for v, s in p2.CONFIGS:
            filas.append(f'{v} s & {s} {pct(lang)} & ' + ' & '.join(
                num(mt[(mt.dataset == ds) & (mt.conjunto == cj) & (mt.ventana_s == v) & (mt.solape_pct == s)].auc_sujeto.iloc[0], 2, lang)
                for ds in p2.DATASETS for cj in ('todas', 'sin_abs')) + r' \\')
            if s == 75 and v != p2.VENTANAS[-1]:
                filas.append(r'\midrule')
        escribir(lang, 'auc_configs.tex', filas)
        sp = pd.read_csv(P3 / 'shap_spearman.csv').query("conjunto == 'todas'")
        sp = sp[(sp.ventana_a != sp.ventana_b) | (sp.solape_a != sp.solape_b)]
        mismo_v = sp[sp.ventana_a == sp.ventana_b]
        otro_v = sp[sp.ventana_a != sp.ventana_b]
        filas = [f'{C[ds]} & {num(mismo_v[mismo_v.dataset == ds].spearman.median(), 2, lang)} & '
                 f'{num(otro_v[otro_v.dataset == ds].spearman.median(), 2, lang)} & '
                 f'{num(otro_v[otro_v.dataset == ds].spearman.min(), 2, lang)} & '
                 f'{num(mismo_v[mismo_v.dataset == ds].top10_comunes.median(), 0, lang)} & '
                 f'{num(otro_v[otro_v.dataset == ds].top10_comunes.median(), 0, lang)} \\\\' for ds in p2.DATASETS]
        escribir(lang, 'shap_spearman.tex', filas)


if __name__ == '__main__':
    print('sujeto del ejemplo:', figura_ejemplo())
    for lang in ('es', 'en'):
        tablas(lang)
    for f in sorted((TABLAS / 'en').glob('*.tex')):
        print(f'--- {f.name}\n{f.read_text(encoding="utf-8")}')
