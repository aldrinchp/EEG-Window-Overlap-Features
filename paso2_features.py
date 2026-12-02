"""Paso 2: el mismo preprocesamiento para los 3 datasets, 16 configuraciones de ventana
(1/2/4/8 s × 0/25/50/75 % de solapamiento), potencia por bandas + entropías, y las métricas por
configuración: estabilidad entre mitades (ICC), variabilidad entre ventanas (CV y autocorrelación
de lag 1), estacionariedad (KPSS), pérdida de ventanas por grupo y tiempo de cómputo.

Etapas (por defecto, todas en orden):
  base      lee los datos, 228 features por ventana (.npz), ICC y tiempos
  senal     entropía muestral y KPSS sobre la grilla de 75 % (las demás son subconjuntos)
  ventanas  CV, autocorrelación de lag 1, ventanas efectivas, pérdida por grupo, KPSS y SampEn por configuración
  figuras   todas las figuras (en inglés), leídas de los CSV

Uso (Windows):  .venv\\Scripts\\python -X utf8 -I paso2_features.py [etapa ...]
Salida: resultados/paso2/  (features por ventana en .npz para el paso 3, CSV y figuras)
"""
import hashlib
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from numba import njit, prange
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, periodogram, resample_poly, sosfiltfilt

BASE = Path(__file__).resolve().parent
DATOS, SALIDA = BASE / 'datos', BASE / 'resultados' / 'paso2'

FS = 256                    # Hz común: con 256 todos los pasos de ventana son enteros (250 × 0,25 = 62,5)
INICIO, DURACION = 1, 240   # s: se descarta el 1.er segundo (borde del filtro) y todos aportan 240 s
UMBRAL_PTP = 150            # µV: un segundo es "malo" si algún canal supera este pico a pico
MIN_VENTANAS_MITAD = 5      # ventanas limpias mínimas por mitad, en todas las configuraciones, para el ICC
CANALES = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'T3', 'C3', 'Cz', 'C4',
           'T4', 'T5', 'P3', 'Pz', 'P4', 'T6', 'O1', 'O2']
BANDAS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30), 'gamma': (30, 40)}
TIPOS = [f'abs_{b}' for b in BANDAS] + [f'rel_{b}' for b in BANDAS] + ['ent_espectral', 'ent_permutacion']
NOMBRES = [f'{t}_{c}' for t in TIPOS for c in CANALES]          # 12 tipos × 19 canales = 228
VENTANAS, SOLAPES = (1, 2, 4, 8), (0, 25, 50, 75)
CONFIGS = [(v, s) for v in VENTANAS for s in SOLAPES]           # (ventana en s, solapamiento en %): 16
SOS = butter(4, [1, 40], btype='bandpass', fs=FS, output='sos')
SAMPEN_M, SAMPEN_R = 2, 0.2   # entropía muestral: longitud de plantilla y tolerancia (× desviación estándar)
KPSS_CRIT_5 = 0.463           # valor crítico al 5 % de KPSS con constante (Kwiatkowski et al., 1992)
TIPOS_TODOS = TIPOS + ['ent_muestral']                           # 13 tipos: 228 + 19 = 247 features
NOMBRES_TODOS = NOMBRES + [f'ent_muestral_{c}' for c in CANALES]


# ---------- lectura: cada cargador entrega (sujeto, grupo 1=paciente/0=control, x (19, n) en µV, fs) ----------
def cargar_rahmani():
    for f in sorted((DATOS / 'rahmani').glob('Origin_*.txt')):
        df = pd.read_csv(f, sep=r'\s+').rename(columns={'T7': 'T3', 'T8': 'T4', 'P7': 'T5', 'P8': 'T6'})
        sujeto = f.stem.split('_')[1]                        # P1..P6 = TEPT, H1..H6 = controles
        yield sujeto, int(sujeto[0] == 'P'), df[CANALES].to_numpy().T, 250   # 250 Hz según el artículo


def cargar_mne(raw):
    return raw.get_data()[[raw.ch_names.index(c) for c in CANALES]] * 1e6, raw.info['sfreq']


def cargar_ds004504():
    part = pd.read_csv(DATOS / 'ds004504' / 'participants.tsv', sep='\t')
    for s, g in part.loc[part.Group.isin(['A', 'C']), ['participant_id', 'Group']].itertuples(index=False):
        ruta = DATOS / 'ds004504' / s / 'eeg' / f'{s}_task-eyesclosed_eeg.set'
        yield s, int(g == 'A'), *cargar_mne(mne.io.read_raw_eeglab(ruta, preload=True, verbose='error'))


def cargar_mumtaz():
    for f in sorted((DATOS / 'mumtaz').glob('*_EC.edf')):
        raw = mne.io.read_raw_edf(f, preload=True, verbose='error')
        raw.rename_channels(lambda c: c.removeprefix('EEG ').removesuffix('-LE'))
        yield f.stem.removesuffix('_EC'), int(f.name.startswith('MDD')), *cargar_mne(raw)


DATASETS = {'TEPT (Rahmani)': cargar_rahmani,
            'Alzheimer (ds004504)': cargar_ds004504,
            'Depresión (Mumtaz)': cargar_mumtaz}
CLAVE = {'TEPT (Rahmani)': 'tept', 'Alzheimer (ds004504)': 'alzheimer', 'Depresión (Mumtaz)': 'depresion'}


# ---------- preprocesamiento común ----------
def preprocesar(x, fs):
    """250/256/500 Hz -> 256 Hz, pasa-banda 1-40 Hz (Butterworth 4, fase cero), referencia promedio,
    recorte [INICIO, INICIO+DURACION) s y máscara de segundos con artefactos. (None, None) si es corto."""
    x = resample_poly(x, FS, int(fs), axis=1) if fs != FS else x
    x = sosfiltfilt(SOS, x, axis=1)
    x = (x - x.mean(0))[:, INICIO * FS:(INICIO + DURACION) * FS]
    if x.shape[1] < DURACION * FS:
        return None, None
    ptp = np.ptp(x.reshape(len(x), DURACION, FS), axis=2)       # (canales, segundos)
    return x, (ptp > UMBRAL_PTP).any(0)


def ventanear(x, malo_seg, v, s):
    """Ventanas de v s con s % de solapamiento; descarta las que tocan un segundo malo."""
    n = v * FS
    inicios = np.arange(0, x.shape[1] - n + 1, n * (100 - s) // 100)
    malo = np.concatenate([[0], np.cumsum(np.repeat(malo_seg, FS))])
    total = len(inicios)
    inicios = inicios[malo[inicios + n] == malo[inicios]]
    return inicios, sliding_window_view(x, n, axis=1)[:, inicios], total


# ---------- features ----------
def ent_permutacion(X):
    """Entropía de permutación normalizada, orden 3 y retardo 1 (Bandt y Pompe, 2002)."""
    a, b, c = X[..., :-2], X[..., 1:-1], X[..., 2:]
    codigo = ((a < b).astype(np.uint8) << 2) | ((b < c).astype(np.uint8) << 1) | (a < c)
    p = np.stack([(codigo == k).sum(-1) for k in range(8)], -1) / codigo.shape[-1]
    return -(p * np.log(p + 1e-30)).sum(-1) / np.log(6)


def extraer(X):
    """X: (canales, ventanas, muestras) -> (12 tipos, canales, ventanas)."""
    f, P = periodogram(X, fs=FS, window='hann', axis=-1)          # quita la media de cada ventana
    df, rango = f[1] - f[0], (f >= 1) & (f < 40)
    total = P[..., rango].sum(-1) * df
    pot = [P[..., (f >= lo) & (f < hi)].sum(-1) * df for lo, hi in BANDAS.values()]
    p = P[..., rango] / P[..., rango].sum(-1, keepdims=True)
    ent_esp = -(p * np.log(p + 1e-30)).sum(-1) / np.log(rango.sum())
    return np.stack([np.log10(b) for b in pot] + [b / total for b in pot] + [ent_esp, ent_permutacion(X)])


@njit(parallel=True)
def sampen_lote(X, m, rf):
    """Entropía muestral (Richman y Moorman, 2000) de cada fila de X: -ln(A/B), con N-m plantillas,
    distancia de Chebyshev, r = rf × desviación estándar de la fila y sin autocomparaciones.
    NaN si A = 0 (indefinida)."""
    k, n = X.shape
    out = np.empty(k)
    for q in prange(k):
        x = X[q]
        r = rf * x.std()
        nt = n - m
        a = 0
        b = 0
        for i in range(nt - 1):
            for j in range(i + 1, nt):
                ok = True
                for d in range(m):
                    if abs(x[i + d] - x[j + d]) > r:
                        ok = False
                        break
                if ok:
                    b += 1
                    if abs(x[i + m] - x[j + m]) <= r:
                        a += 1
        out[q] = -np.log(a / b) if a > 0 else np.nan
    return out


@njit(parallel=True)
def kpss_lote(X):
    """Estadístico KPSS de estacionariedad en nivel de cada fila de X, idéntico a
    statsmodels.tsa.stattools.kpss(x, regression='c', nlags='auto'): varianza de largo plazo de
    Newey-West (Bartlett) con el retardo automático de Hobijn et al. (1998).
    También devuelve ln(var 2.ª mitad / var 1.ª mitad) de la ventana."""
    k, n = X.shape
    stat, lvr = np.empty(k), np.empty(k)
    covlags = int(n ** (2.0 / 9.0))
    for q in prange(k):
        e = X[q] - X[q].mean()
        s, eta, ss = 0.0, 0.0, 0.0
        for t in range(n):
            s += e[t]
            eta += s * s
            ss += e[t] * e[t]
        eta /= n * n
        s0, s1 = ss / n, 0.0
        for i in range(1, covlags + 1):
            p = 0.0
            for t in range(i, n):
                p += e[t] * e[t - i]
            p /= n / 2.0
            s0 += p
            s1 += i * p
        sh = s1 / s0
        lags = min(int(1.1447 * (sh * sh) ** (1.0 / 3.0) * n ** (1.0 / 3.0)), n - 1)
        sig = ss
        for i in range(1, lags + 1):
            p = 0.0
            for t in range(i, n):
                p += e[t] * e[t - i]
            sig += 2 * p * (1.0 - i / (lags + 1.0))
        stat[q] = eta / (sig / n)
        h = n // 2
        lvr[q] = np.log(e[h:].var() / e[:h].var())
    return stat, lvr


def sampen_ingenua(x, m=SAMPEN_M, rf=SAMPEN_R):
    """Versión directa y lenta, solo para validar sampen_lote."""
    r, nt = rf * x.std(), len(x) - m
    P = np.array([x[i:i + m + 1] for i in range(nt)])
    D_m = np.abs(P[:, None, :m] - P[None, :, :m]).max(-1)
    D_m1 = np.abs(P[:, None, :] - P[None, :, :]).max(-1)
    iu = np.triu_indices(nt, 1)
    b, a = (D_m[iu] <= r).sum(), (D_m1[iu] <= r).sum()
    return -np.log(a / b) if a > 0 else np.nan


def kpss_statsmodels(x):
    from statsmodels.tsa.stattools import kpss
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return kpss(x, regression='c', nlags='auto', result_object=True).statistic


def icc_a1(Y):
    """ICC(A,1) de McGraw y Wong (1996): acuerdo absoluto, una medida. Y: (sujetos, k mediciones, ...)."""
    n, k = Y.shape[:2]
    gm = Y.mean((0, 1))
    msr = k * ((Y.mean(1) - gm) ** 2).sum(0) / (n - 1)
    msc = n * ((Y.mean(0) - gm) ** 2).sum(0) / (k - 1)
    mse = ((Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm) ** 2).sum((0, 1)) / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def autotest():
    sf = np.array([[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]], float)
    assert abs(icc_a1(sf) - 0.29) < 0.01                         # ICC(2,1) de Shrout y Fleiss (1979)
    t = np.arange(4 * FS) / FS
    F = extraer(np.stack([np.sin(2 * np.pi * 10 * t), np.random.default_rng(0).standard_normal(t.size), t])[:, None])[..., 0]
    seno, ruido, rampa = 0, 1, 2
    assert F[TIPOS.index('rel_alpha'), seno] > 0.95              # un seno de 10 Hz cae entero en alfa
    assert F[TIPOS.index('ent_espectral'), seno] < 0.3 and F[TIPOS.index('ent_espectral'), ruido] > 0.85
    assert F[TIPOS.index('ent_permutacion'), rampa] < 1e-9 and F[TIPOS.index('ent_permutacion'), ruido] > 0.98
    malo = np.zeros(DURACION, bool)
    malo[10] = True                                              # artefacto en el segundo 10
    ini, _, total = ventanear(np.zeros((1, DURACION * FS)), malo, 4, 75)
    assert total == 237 and not ((ini < 11 * FS) & (ini + 4 * FS > 10 * FS)).any()
    # Avances enteros a 256 Hz y, para cada ventana, las ventanas de cada solapamiento son un
    # subconjunto de las de 75 % (todos los avances son múltiplos de n/4)
    for v, s in CONFIGS:
        assert (v * FS * (100 - s)) % 100 == 0
        a, _, _ = ventanear(np.zeros((1, DURACION * FS)), malo, v, s)
        b, _, _ = ventanear(np.zeros((1, DURACION * FS)), malo, v, 75)
        assert np.isin(a, b).all()
    # Entropía muestral y KPSS vectorizados = implementaciones de referencia
    rng = np.random.default_rng(1)
    ruido, ar = rng.standard_normal(300), np.zeros(300)
    for i in range(1, 300):
        ar[i] = 0.9 * ar[i - 1] + ruido[i]
    series = np.stack([ruido, ar, np.cumsum(ruido), np.sin(2 * np.pi * np.arange(300) / 25) + 0.1 * ruido])
    assert np.allclose(sampen_lote(series, SAMPEN_M, SAMPEN_R), [sampen_ingenua(s) for s in series], equal_nan=True)
    assert np.allclose(kpss_lote(series)[0], [kpss_statsmodels(s) for s in series], rtol=1e-9)
    se = sampen_lote(series, SAMPEN_M, SAMPEN_R)
    assert se[0] > 2 and se[3] < se[0]                           # ruido blanco: alta; seno: baja
    k = kpss_lote(series)[0]
    assert k[0] < KPSS_CRIT_5 < k[2]                             # ruido estacionario; paseo aleatorio no


# ---------- figuras (paleta de referencia: rampa azul secuencial y 3 primeros colores categóricos) ----------
AZUL = ['#cde2fb', '#b7d3f6', '#9ec5f4', '#86b6ef', '#6da7ec', '#5598e7', '#3987e5',
        '#2a78d6', '#256abf', '#1c5cab', '#184f95', '#104281', '#0d366b']
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#f2a600']
TINTA, TINTA2, TENUE, REJILLA, EJE, FONDO = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
GRIEGO = {'delta': 'δ', 'theta': 'θ', 'alpha': 'α', 'beta': 'β', 'gamma': 'γ'}
ETIQUETAS_EN = {**{f'abs_{b}': f'Abs. power {g}' for b, g in GRIEGO.items()},
                **{f'rel_{b}': f'Rel. power {g}' for b, g in GRIEGO.items()},
                'ent_espectral': 'Spectral entropy', 'ent_permutacion': 'Permutation entropy',
                'ent_muestral': 'Sample entropy'}
DS_EN = {'TEPT (Rahmani)': 'PTSD (Rahmani)', 'Alzheimer (ds004504)': "Alzheimer's (ds004504)",
         'Depresión (Mumtaz)': 'Depression (Mumtaz)'}
GRUPO_EN = {1: 'Patients', 0: 'Controls'}
plt.rcParams.update({'font.family': 'sans-serif', 'text.color': TINTA, 'axes.labelcolor': TINTA2,
                     'xtick.color': TENUE, 'ytick.color': TENUE, 'axes.edgecolor': EJE,
                     'figure.facecolor': FONDO, 'axes.facecolor': FONDO, 'savefig.facecolor': FONDO,
                     'axes.formatter.use_locale': False})


def estilo(ax, rejilla='y'):
    if rejilla:
        ax.grid(axis=rejilla, color=REJILLA, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for lado in ('top', 'right', 'left'):
        ax.spines[lado].set_visible(False)


def mapa_configs(valores, tipos, titulo_fig, etiqueta_barra, archivo, norm=None, vmin=None, vmax=None,
                 titulos=None, fmt=None, etiquetas=None, salida=None, bordes=(4.5, 9.5)):
    """Mapa de calor tipo × configuración, un panel por conjunto. valores: DataFrame con dataset, tipo,
    ventana_s, solape_pct y la columna 'valor' (ya resumida)."""
    nv, ns = len(VENTANAS), len(SOLAPES)
    fig, axes = plt.subplots(1, 3, figsize=(18, 0.42 * len(tipos) + 1.6), sharey=True, constrained_layout=True)
    for ax, ds in zip(axes, DATASETS):
        m = valores[valores.dataset == ds].set_index(['tipo', 'ventana_s', 'solape_pct']).valor.unstack(['ventana_s', 'solape_pct'])
        im = ax.imshow(m.reindex(index=tipos, columns=CONFIGS).to_numpy(float),
                       cmap=LinearSegmentedColormap.from_list('azul', AZUL), norm=norm, vmin=vmin, vmax=vmax, aspect='auto')
        for i in range(1, nv):
            ax.axvline(ns * i - 0.5, color=FONDO, lw=4)
        for borde in bordes:
            if borde < len(tipos):
                ax.axhline(borde, color=FONDO, lw=4)
        ax.set_xticks(range(len(CONFIGS)), [f'{s}' for _, s in CONFIGS], fontsize=7)
        for i, v in enumerate(VENTANAS):
            ax.text(ns * i + (ns - 1) / 2, -0.85, f'{v} s window', ha='center', va='bottom', fontsize=9, color=TINTA2)
        ax.set_title((titulos or DS_EN)[ds], fontsize=11, pad=30, loc='left')
        ax.set_xlabel('Overlap (%)')
        ax.tick_params(length=0)
        for lado in ax.spines.values():
            lado.set_visible(False)
    axes[0].set_yticks(range(len(tipos)), [(etiquetas or ETIQUETAS_EN)[t] for t in tipos], fontsize=9)
    barra = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.01)
    barra.set_label(etiqueta_barra)
    if fmt:
        barra.formatter = fmt
    if titulo_fig:
        fig.suptitle(titulo_fig, x=0.01, ha='left', fontsize=12)
    fig.savefig((salida or SALIDA) / archivo, dpi=150)
    plt.close(fig)


def figura_icc():
    icc = pd.read_csv(SALIDA / 'estabilidad_icc.csv')
    tipos = list(TIPOS)
    if (SALIDA / 'estabilidad_icc_sampen.csv').exists():
        icc = pd.concat([icc, pd.read_csv(SALIDA / 'estabilidad_icc_sampen.csv')])
        tipos += ['ent_muestral']
    val = icc.groupby(['dataset', 'tipo', 'ventana_s', 'solape_pct']).icc.median().rename('valor').reset_index()
    n = {ds: len(sujetos_en_icc(ds)) for ds in DATASETS}
    mapa_configs(val, tipos, None, 'ICC(A,1) between halves (median over 19 channels)', 'fig_estabilidad_icc.png',
                 vmin=0, vmax=1, titulos={ds: f'{DS_EN[ds]}  (n = {n[ds]})' for ds in DATASETS})


def figura_variabilidad():
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import FuncFormatter
    var = pd.read_csv(SALIDA / 'variabilidad.csv')
    g = ['dataset', 'tipo', 'ventana_s', 'solape_pct']
    cv = var.groupby(g).cv.median().rename('valor').reset_index()
    mapa_configs(cv, TIPOS_TODOS, None, 'Between-window CV (median over channels and subjects, log scale)',
                 'fig_cv_ventanas.png', norm=LogNorm(vmin=0.005, vmax=1),
                 fmt=FuncFormatter(lambda x, _: f'{x:g}'))
    rho = var.groupby(g).rho1.median().rename('valor').reset_index()
    mapa_configs(rho, TIPOS_TODOS, None, 'Lag-1 autocorrelation between consecutive windows (median)',
                 'fig_autocorr_ventanas.png', vmin=0, vmax=1)


def figura_efectivas():
    """Ventanas nominales frente a efectivas por sujeto: el solapamiento agrega ventanas, no información."""
    res = pd.read_csv(SALIDA / 'resumen.csv').set_index(['dataset', 'ventana_s', 'solape_pct'])
    rv = pd.read_csv(SALIDA / 'resumen_ventanas.csv').set_index(['dataset', 'ventana_s', 'solape_pct'])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True, constrained_layout=True)
    for ax, ds in zip(axes, DATASETS):
        for j, v in enumerate(VENTANAS):
            nom = [res.loc[(ds, v, s), 'ventanas_por_sujeto'] for s in SOLAPES]
            efe = [rv.loc[(ds, v, s), 'ventanas_efectivas'] for s in SOLAPES]
            ax.plot(SOLAPES, nom, color=SERIES[j], lw=2, ls=(0, (4, 3)), marker='o', ms=4, alpha=0.7)
            ax.plot(SOLAPES, efe, color=SERIES[j], lw=2, marker='o', ms=6, label=f'{v} s')
            ax.annotate(f'{v} s', (75, efe[-1]), xytext=(6, 0), textcoords='offset points', va='center',
                        fontsize=8, color=TINTA2)
        ax.set_yscale('log')
        ax.set_xticks(SOLAPES, [f'{s}' for s in SOLAPES])
        ax.set_xlabel('Overlap (%)')
        ax.set_title(DS_EN[ds], fontsize=11, loc='left')
        estilo(ax)
    axes[0].set_ylabel('Windows per subject (median, log scale)')
    from matplotlib.lines import Line2D
    extra = [Line2D([], [], color=TINTA2, lw=2, ls=(0, (4, 3))), Line2D([], [], color=TINTA2, lw=2)]
    h, l = axes[0].get_legend_handles_labels()
    axes[0].legend(h + extra, l + ['Nominal (dashed)', 'Effective (solid)'], title='Window', frameon=False,
                   fontsize=8, title_fontsize=8, loc='upper left')
    fig.savefig(SALIDA / 'fig_ventanas_efectivas.png', dpi=150)
    plt.close(fig)


def figura_grupos(archivo, csv, col, ylab, titulo=None):
    """Una métrica por grupo (pacientes/controles) según la longitud de ventana; línea fina por solapamiento."""
    d = pd.read_csv(SALIDA / csv)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True, constrained_layout=True)
    for ax, ds in zip(axes, DATASETS):
        for g, color in ((0, SERIES[0]), (1, SERIES[1])):
            x = d[(d.dataset == ds) & (d.grupo == g)]
            for s in SOLAPES[1:]:
                y = x[x.solape_pct == s].set_index('ventana_s')[col].reindex(VENTANAS)
                ax.plot(range(len(VENTANAS)), y, color=color, lw=1, alpha=0.35)
            y = x[x.solape_pct == 0].set_index('ventana_s')[col].reindex(VENTANAS)
            ax.plot(range(len(VENTANAS)), y, color=color, lw=2, marker='o', ms=6, label=GRUPO_EN[g])
            ax.annotate(f'{y.iloc[-1]:.1f}', (len(VENTANAS) - 1, y.iloc[-1]), xytext=(6, 0),
                        textcoords='offset points', va='center', fontsize=8, color=TINTA2)
        ax.set_xticks(range(len(VENTANAS)), [f'{v} s' for v in VENTANAS])
        ax.set_xlabel('Window length')
        ax.set_title(DS_EN[ds], fontsize=11, loc='left')
        ax.set_xlim(-0.3, len(VENTANAS) - 0.4)
        estilo(ax)
    axes[0].set_ylabel(ylab)
    axes[-1].legend(frameon=False, fontsize=8, loc='best', title='Thick: 0 % overlap; thin: 25-75 %',
                    title_fontsize=7)
    if titulo:
        fig.suptitle(titulo, x=0.01, ha='left', fontsize=12)
    fig.savefig(SALIDA / archivo, dpi=150)
    plt.close(fig)


def figura_costo():
    tiempos = pd.read_csv(SALIDA / 'tiempos.csv')
    med = tiempos.groupby(['ventana_s', 'solape_pct'])[['n_ventanas', 't_extraccion_s']].median()
    med['t_ms'] = med.t_extraccion_s * 1000
    paneles = [('n_ventanas', 'Clean windows per subject (median)', '{:.0f}'),
               ('t_ms', 'Extraction time per subject, 228 features (ms, median)', '{:.0f}')]
    if (SALIDA / 'tiempos_senal_config.csv').exists():
        ts = pd.read_csv(SALIDA / 'tiempos_senal_config.csv').groupby(['ventana_s', 'solape_pct']).t_sampen_s.median()
        med['t_se'] = ts
        paneles.append(('t_se', 'Sample entropy time per subject (s, median, 12 threads)', '{:.2f}'))
    fig, axes = plt.subplots(1, len(paneles), figsize=(7 * len(paneles), 4.6), constrained_layout=True)
    ancho = 0.8 / len(SOLAPES)
    for ax, (col, titulo, fmt) in zip(axes, paneles):
        for j, s in enumerate(SOLAPES):
            y = [med.loc[(v, s), col] for v in VENTANAS]
            barras = ax.bar(np.arange(len(VENTANAS)) + (j - (len(SOLAPES) - 1) / 2) * ancho, y, width=ancho - 0.02,
                            color=SERIES[j], label=f'{s} %')
            ax.bar_label(barras, [fmt.format(val) for val in y], padding=2, fontsize=7, color=TINTA2)
        ax.set_xticks(range(len(VENTANAS)), [f'{v} s' for v in VENTANAS])
        ax.set_xlabel('Window length')
        ax.set_title(titulo, fontsize=11, loc='left')
        estilo(ax)
    axes[0].legend(title='Overlap', frameon=False, fontsize=8, title_fontsize=8)
    fig.savefig(SALIDA / 'fig_ventanas_tiempo.png', dpi=150)
    plt.close(fig)


def figuras():
    figura_icc()
    figura_costo()
    if (SALIDA / 'variabilidad.csv').exists():
        figura_variabilidad()
        figura_efectivas()
        figura_grupos('fig_perdida_grupos.png', 'perdida_grupos.csv', 'pct_perdida',
                      'Windows lost to artifacts (%)')
        figura_grupos('fig_kpss.png', 'estacionariedad.csv', 'pct_kpss_estacionaria',
                      'Window-channels stationary by KPSS (%)')
        figura_grupos('fig_var_ratio.png', 'estacionariedad.csv', 'pct_var_ratio_gt2',
                      'Windows with half-to-half variance ratio > 2 (%)')


# ---------- etapa base: features por ventana, ICC y tiempos ----------
def etapa_base():
    (SALIDA / 'features').mkdir(parents=True, exist_ok=True)
    sujetos, tiempos, iccs, n_icc = [], [], [], {}
    for ds, cargar in DATASETS.items():
        acum, vistos = {cfg: [] for cfg in CONFIGS}, {}
        for sujeto, grupo, x, fs in cargar():
            duracion, huella = x.shape[1] / fs, hashlib.md5(x.tobytes()).hexdigest()
            t0 = time.perf_counter()
            x, malo = (None, None) if huella in vistos else preprocesar(x, fs)
            motivo = (f'duplicado de {vistos[huella]}' if huella in vistos else
                      f'dura {duracion:.0f} s' if x is None else '')
            vistos.setdefault(huella, sujeto)
            sujetos.append(dict(dataset=ds, sujeto=sujeto, grupo=grupo, duracion_s=duracion,
                                t_preproc_s=time.perf_counter() - t0, incluido=not motivo, excluido_por=motivo,
                                pct_segundos_malos=np.nan if motivo else 100 * malo.mean()))
            if motivo:
                print(f'{ds:22s} {sujeto:8s} EXCLUIDO: {motivo}', flush=True)
                continue
            for v, s in CONFIGS:
                t0 = time.perf_counter()
                inicios, X, total = ventanear(x, malo, v, s)
                F = extraer(X).transpose(2, 0, 1).reshape(len(inicios), len(NOMBRES))
                tiempos.append(dict(dataset=ds, sujeto=sujeto, ventana_s=v, solape_pct=s, n_total=total,
                                    n_ventanas=len(inicios), t_extraccion_s=time.perf_counter() - t0))
                mitad = np.select([inicios + v * FS <= DURACION * FS // 2, inicios >= DURACION * FS // 2], [0, 1], -1)
                acum[(v, s)].append((F.astype(np.float32), np.full(len(inicios), sujeto),
                                     np.full(len(inicios), grupo), inicios / FS, mitad))
            print(f'{ds:22s} {sujeto:8s} grupo={grupo} segundos malos={100 * malo.mean():5.1f} %', flush=True)

        datos = {}
        for (v, s), partes in acum.items():
            X, suj, grp, ini, mit = (np.concatenate(c) for c in zip(*partes))
            np.savez(SALIDA / 'features' / f'{CLAVE[ds]}_v{v}s_s{s}.npz', X=X, sujeto=suj, grupo=grp,
                     inicio_s=ini, mitad=mit, nombres=np.array(NOMBRES))
            datos[(v, s)] = (X, suj, mit)
        # Mismo conjunto de sujetos en las 16 configuraciones: así el ICC solo cambia por la configuración
        incluidos = [f['sujeto'] for f in sujetos if f['dataset'] == ds and f['incluido']]
        ok = [u for u in incluidos if all(((suj == u) & (mit == h)).sum() >= MIN_VENTANAS_MITAD
                                          for _, suj, mit in datos.values() for h in (0, 1))]
        n_icc[ds] = len(ok)
        for (v, s), (X, suj, mit) in datos.items():
            Y = np.stack([[X[(suj == u) & (mit == h)].mean(0) for h in (0, 1)] for u in ok])
            iccs += [dict(dataset=ds, ventana_s=v, solape_pct=s, feature=nf, tipo=nf.rsplit('_', 1)[0], icc=i)
                     for nf, i in zip(NOMBRES, icc_a1(Y.astype(np.float64)))]

    sujetos, tiempos, iccs = pd.DataFrame(sujetos), pd.DataFrame(tiempos), pd.DataFrame(iccs)
    sujetos.to_csv(SALIDA / 'sujetos.csv', index=False)
    tiempos.to_csv(SALIDA / 'tiempos.csv', index=False)
    iccs.to_csv(SALIDA / 'estabilidad_icc.csv', index=False)

    g = ['dataset', 'ventana_s', 'solape_pct']
    iccs['familia'] = np.where(iccs.tipo.str.startswith('ent'), iccs.tipo, iccs.tipo.str[:3])   # abs / rel / ent_*
    tot = tiempos.groupby(g)[['n_ventanas', 'n_total']].sum()
    resumen = pd.DataFrame({
        'ventanas_por_sujeto': tiempos.groupby(g).n_ventanas.median(),
        'pct_descartadas': 100 * (1 - tot.n_ventanas / tot.n_total),
        't_ms_por_sujeto': 1000 * tiempos.groupby(g).t_extraccion_s.median(),
        'icc_mediana': iccs.groupby(g).icc.median(),
        'pct_icc_ge_075': 100 * iccs.assign(b=iccs.icc >= 0.75).groupby(g).b.mean(),
    }).join(iccs.pivot_table(index=g, columns='familia', values='icc', aggfunc='median').add_prefix('icc_'))
    resumen.round(3).to_csv(SALIDA / 'resumen.csv')

    pd.set_option('display.width', 200)
    print(sujetos.groupby(['dataset', 'grupo']).agg(n=('sujeto', 'size'), incluidos=('incluido', 'sum'),
                                                    pct_seg_malos_mediana=('pct_segundos_malos', 'median'),
                                                    t_preproc_s=('t_preproc_s', 'median')).round(2))
    print('sujetos en el ICC:', n_icc)
    print(resumen.round(3).to_string())


# ---------- etapa senal: entropía muestral y KPSS sobre la grilla de 75 % ----------
def senales_incluidas():
    """Recorre los sujetos incluidos en la etapa base (sin duplicados ni registros cortos), ya preprocesados."""
    incl = pd.read_csv(SALIDA / 'sujetos.csv').query('incluido')
    for ds, cargar in DATASETS.items():
        ok = set(incl.loc[incl.dataset == ds, 'sujeto'].astype(str))
        for sujeto, grupo, x, fs in cargar():
            if sujeto in ok:
                ok.discard(sujeto)                   # el 2.º de un par duplicado tiene el mismo nombre de archivo
                yield ds, sujeto, grupo, *preprocesar(x, fs)


def etapa_senal():
    """Para cada ventana limpia de la grilla de 75 % (las de 0, 25 y 50 % son un subconjunto exacto) y cada
    canal: entropía muestral, estadístico KPSS y ln del cociente de varianzas entre mitades. Mide el tiempo
    de la entropía muestral y de KPSS por separado. Piloto: compara KPSS con statsmodels en ventanas reales."""
    acum = {(ds, v): [] for ds in DATASETS for v in VENTANAS}
    tiempos, piloto, rng = [], [], np.random.default_rng(0)
    sampen_lote(np.zeros((1, 64)), SAMPEN_M, SAMPEN_R), kpss_lote(np.ones((1, 64)))  # compilar antes de medir
    for ds, sujeto, grupo, x, malo in senales_incluidas():
        for v in VENTANAS:
            inicios, X, _ = ventanear(x, malo, v, 75)
            Xp = np.ascontiguousarray(X.reshape(-1, v * FS), dtype=np.float64)   # (canales × ventanas, muestras)
            t0 = time.perf_counter()
            se = sampen_lote(Xp, SAMPEN_M, SAMPEN_R)
            t1 = time.perf_counter()
            kp, lvr = kpss_lote(Xp)
            t2 = time.perf_counter()
            forma = (len(CANALES), len(inicios))
            acum[(ds, v)].append((np.full(len(inicios), sujeto), np.full(len(inicios), grupo), inicios / FS,
                                  *(a.reshape(forma).T.astype(np.float32) for a in (se, kp, lvr))))
            tiempos.append(dict(dataset=ds, sujeto=sujeto, grupo=grupo, ventana_s=v, n_ventanas_75=len(inicios),
                                t_sampen_s=t1 - t0, t_kpss_s=t2 - t1))
            if len(piloto) < 40 * len(DATASETS) * len(VENTANAS) and len(Xp):   # 40 ventanas × canal por (ds, v)
                if sum(p['dataset'] == ds and p['ventana_s'] == v for p in piloto) < 40:
                    for q in rng.choice(len(Xp), min(10, len(Xp)), replace=False):
                        ref = kpss_statsmodels(Xp[q])
                        piloto.append(dict(dataset=ds, ventana_s=v, kpss_statsmodels=ref, kpss_vectorizado=kp[q],
                                           pasa_statsmodels=ref < KPSS_CRIT_5, pasa_vectorizado=kp[q] < KPSS_CRIT_5))
        print(f'{ds:22s} {sujeto:8s} SampEn+KPSS listo', flush=True)
    for (ds, v), partes in acum.items():
        suj, grp, ini, se, kp, lvr = (np.concatenate(c) for c in zip(*partes))
        np.savez(SALIDA / 'features' / f'{CLAVE[ds]}_v{v}s_senal.npz', sujeto=suj, grupo=grp, inicio_s=ini,
                 ent_muestral=se, kpss=kp, log_var_ratio=lvr, canales=np.array(CANALES))
    pd.DataFrame(tiempos).to_csv(SALIDA / 'tiempos_senal.csv', index=False)
    piloto = pd.DataFrame(piloto)
    piloto.to_csv(SALIDA / 'kpss_validacion.csv', index=False)
    rel = (piloto.kpss_vectorizado / piloto.kpss_statsmodels - 1).abs().max()
    print(f'KPSS piloto: {len(piloto)} ventanas, error relativo máx. {rel:.2e}, '
          f'acuerdo en la decisión {100 * (piloto.pasa_statsmodels == piloto.pasa_vectorizado).mean():.1f} %')


# ---------- lectura conjunta para las etapas siguientes y el paso 3 ----------
def paso_muestras(v, s):
    return v * FS * (100 - s) // 100


def cargar_config(ds, v, s, con_sampen=True):
    """Features de la configuración (v, s): X (ventanas, 247 o 228), sujeto, grupo, inicio_s, nombres.
    Si con_sampen, añade la entropía muestral tomando de la grilla de 75 % las ventanas de este solapamiento."""
    d = np.load(SALIDA / 'features' / f'{CLAVE[ds]}_v{v}s_s{s}.npz')
    X, suj, grp, ini = d['X'], d['sujeto'], d['grupo'], d['inicio_s']
    if not con_sampen:
        return X, suj, grp, ini, list(NOMBRES)
    e = np.load(SALIDA / 'features' / f'{CLAVE[ds]}_v{v}s_senal.npz')
    sel = np.round(e['inicio_s'] * FS).astype(int) % paso_muestras(v, s) == 0
    assert (e['sujeto'][sel] == suj).all() and np.allclose(e['inicio_s'][sel], ini)
    return np.hstack([X, e['ent_muestral'][sel]]), suj, grp, ini, list(NOMBRES_TODOS)


def cargar_senal(ds, v, s):
    e = np.load(SALIDA / 'features' / f'{CLAVE[ds]}_v{v}s_senal.npz')
    sel = np.round(e['inicio_s'] * FS).astype(int) % paso_muestras(v, s) == 0
    return {k: e[k][sel] for k in ('sujeto', 'grupo', 'inicio_s', 'ent_muestral', 'kpss', 'log_var_ratio')}


# ---------- etapa ventanas: variabilidad entre ventanas, estacionariedad y pérdida por grupo ----------
def variabilidad_sujeto(Xu, ini, paso_s):
    """CV entre ventanas y autocorrelación de lag 1 entre ventanas consecutivas (separadas por un avance)
    de un sujeto. Xu: (ventanas, features) en la escala del paso 3 (potencia absoluta en log10)."""
    lineal = Xu.astype(np.float64).copy()
    abs_cols = slice(0, 5 * len(CANALES))                         # potencia absoluta: CV sobre la potencia lineal
    lineal[:, abs_cols] = 10 ** lineal[:, abs_cols]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        cv = np.nanstd(lineal, 0, ddof=1) / np.nanmean(lineal, 0)
        par = np.isclose(np.diff(ini), paso_s)
        a, b = Xu[:-1][par].astype(np.float64), Xu[1:][par].astype(np.float64)
        ok = ~(np.isnan(a) | np.isnan(b))
        a, b = np.where(ok, a, np.nan), np.where(ok, b, np.nan)
        a, b = a - np.nanmean(a, 0), b - np.nanmean(b, 0)
        rho = np.nansum(a * b, 0) / np.sqrt(np.nansum(a * a, 0) * np.nansum(b * b, 0))
    return cv, np.where(ok.sum(0) >= 5, rho, np.nan)


def sujetos_en_icc(ds):
    """Sujetos con al menos MIN_VENTANAS_MITAD ventanas limpias en cada mitad en las 16 configuraciones."""
    ok = None
    for v, s in CONFIGS:
        d = np.load(SALIDA / 'features' / f'{CLAVE[ds]}_v{v}s_s{s}.npz')
        suj, mit = d['sujeto'], d['mitad']
        aqui = {u for u in np.unique(suj) if all(((suj == u) & (mit == h)).sum() >= MIN_VENTANAS_MITAD for h in (0, 1))}
        ok = aqui if ok is None else ok & aqui
    return sorted(ok)


def etapa_ventanas():
    var, filas, icc_se = [], [], []
    for ds in DATASETS:
        en_icc = sujetos_en_icc(ds)
        for v, s in CONFIGS:
            X, suj, grp, ini, nombres = cargar_config(ds, v, s)
            sen = cargar_senal(ds, v, s)
            d = np.load(SALIDA / 'features' / f'{CLAVE[ds]}_v{v}s_s{s}.npz')
            mit = d['mitad']
            cvs, rhos, neff, nvent = [], [], [], []
            for u in np.unique(suj):
                m = suj == u
                cv, rho = variabilidad_sujeto(X[m], ini[m], paso_muestras(v, s) / FS)
                cvs.append(cv), rhos.append(rho), nvent.append(m.sum())
                neff.append(m.sum() * (1 - np.clip(rho, -0.99, 0.99)) / (1 + np.clip(rho, -0.99, 0.99)))
            cvs, rhos, neff = np.array(cvs), np.array(rhos), np.array(neff)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                var += [dict(dataset=ds, ventana_s=v, solape_pct=s, feature=nf, tipo=nf.rsplit('_', 1)[0],
                             cv=c, rho1=r, n_efectivas=ne)
                        for nf, c, r, ne in zip(nombres, np.nanmedian(cvs, 0), np.nanmedian(rhos, 0), np.nanmedian(neff, 0))]
            # ICC de la entropía muestral, con los mismos sujetos que el ICC de las otras 228
            se = X[:, -len(CANALES):]
            Y = np.stack([[np.nanmean(se[(suj == u) & (mit == h)], 0) for h in (0, 1)] for u in en_icc])
            icc_se += [dict(dataset=ds, ventana_s=v, solape_pct=s, feature=nf, tipo='ent_muestral', icc=i)
                       for nf, i in zip(nombres[-len(CANALES):], icc_a1(Y.astype(np.float64)))]
            for g in (1, 0):
                m = sen['grupo'] == g
                filas.append(dict(dataset=ds, ventana_s=v, solape_pct=s, grupo=g,
                                  pct_kpss_estacionaria=100 * (sen['kpss'][m] < KPSS_CRIT_5).mean(),
                                  kpss_mediana=np.median(sen['kpss'][m]),
                                  abs_log_var_ratio_mediana=np.median(np.abs(sen['log_var_ratio'][m])),
                                  pct_var_ratio_gt2=100 * (np.abs(sen['log_var_ratio'][m]) > np.log(2)).mean(),
                                  pct_sampen_indefinida=100 * np.isnan(sen['ent_muestral'][m]).mean()))
            print(f'{ds:22s} {v} s {s:2d} %: variabilidad lista', flush=True)
    var = pd.DataFrame(var)
    var.to_csv(SALIDA / 'variabilidad.csv', index=False)
    pd.DataFrame(icc_se).to_csv(SALIDA / 'estabilidad_icc_sampen.csv', index=False)
    est = pd.DataFrame(filas)
    est.to_csv(SALIDA / 'estacionariedad.csv', index=False)

    # Pérdida de ventanas por grupo y configuración
    t = pd.read_csv(SALIDA / 'tiempos.csv').merge(pd.read_csv(SALIDA / 'sujetos.csv')[['dataset', 'sujeto', 'grupo']])
    t['pct_perdida'] = 100 * (1 - t.n_ventanas / t.n_total)
    g = ['dataset', 'ventana_s', 'solape_pct', 'grupo']
    tot = t.groupby(g)[['n_ventanas', 'n_total']].sum()
    perd = pd.DataFrame({'n_sujetos': t.groupby(g).size(), 'pct_perdida': 100 * (1 - tot.n_ventanas / tot.n_total),
                         'pct_perdida_mediana_sujeto': t.groupby(g).pct_perdida.median(),
                         'ventanas_min_sujeto': t.groupby(g).n_ventanas.min(),
                         'ventanas_mediana_sujeto': t.groupby(g).n_ventanas.median()})
    perd.round(3).to_csv(SALIDA / 'perdida_grupos.csv')

    # Tiempo de SampEn y KPSS por configuración: medido en la grilla de 75 % y prorrateado por ventana
    ts = pd.read_csv(SALIDA / 'tiempos_senal.csv')
    filas = []
    for (ds, u, v), r in ts.set_index(['dataset', 'sujeto', 'ventana_s']).iterrows():
        for s in SOLAPES:
            n = ((t.dataset == ds) & (t.sujeto.astype(str) == str(u)) & (t.ventana_s == v) & (t.solape_pct == s))
            n = t.loc[n, 'n_ventanas'].iloc[0]
            f = n / max(r.n_ventanas_75, 1)
            filas.append(dict(dataset=ds, sujeto=u, ventana_s=v, solape_pct=s, n_ventanas=n,
                              t_sampen_s=r.t_sampen_s * f, t_kpss_s=r.t_kpss_s * f))
    pd.DataFrame(filas).to_csv(SALIDA / 'tiempos_senal_config.csv', index=False)

    gc = ['dataset', 'ventana_s', 'solape_pct']
    var['familia'] = np.where(var.tipo.str.startswith('ent'), var.tipo, var.tipo.str[:3])
    res = pd.concat([
        var.pivot_table(index=gc, columns='familia', values='cv', aggfunc='median').add_prefix('cv_'),
        var.pivot_table(index=gc, columns='familia', values='rho1', aggfunc='median').add_prefix('rho1_'),
        var.groupby(gc).rho1.median().rename('rho1_mediana'),
        var.groupby(gc).n_efectivas.median().rename('ventanas_efectivas'),
        est.groupby(gc).pct_kpss_estacionaria.mean().rename('pct_kpss_estacionaria'),
        est.pivot_table(index=gc, columns='grupo', values='pct_sampen_indefinida').rename(
            columns={1: 'pct_sampen_indef_pacientes', 0: 'pct_sampen_indef_controles'}),
        perd.reset_index().pivot_table(index=gc, columns='grupo', values='pct_perdida').rename(
            columns={1: 'pct_perdida_pacientes', 0: 'pct_perdida_controles'}),
        pd.read_csv(SALIDA / 'tiempos_senal_config.csv').groupby(gc)[['t_sampen_s', 't_kpss_s']].median().mul(1000)
          .rename(columns={'t_sampen_s': 't_sampen_ms_por_sujeto', 't_kpss_s': 't_kpss_ms_por_sujeto'}),
    ], axis=1)
    res.round(4).to_csv(SALIDA / 'resumen_ventanas.csv')
    pd.set_option('display.width', 250)
    print(res.round(3).to_string())


# ---------- flujo principal ----------
ETAPAS = {'base': etapa_base, 'senal': etapa_senal, 'ventanas': etapa_ventanas, 'figuras': lambda: figuras()}


def main(etapas):
    autotest()
    for e in etapas or ETAPAS:
        t0 = time.perf_counter()
        ETAPAS[e]()
        print(f'--- etapa {e}: {time.perf_counter() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
