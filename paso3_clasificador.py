"""Paso 3: un clasificador paciente/control por conjunto de datos y por configuración de ventana, con
validación cruzada por sujeto, métricas por ventana y por sujeto, e interpretación con SHAP.

- Regresión logística L2 sobre las features por ventana del paso 2 (228 + entropía muestral = 247).
- Validación por sujeto: dejando un sujeto fuera en TEPT (12 sujetos); 5 particiones estratificadas
  por sujeto en Alzheimer y depresión. Las mismas particiones en las 16 configuraciones.
- Imputación (mediana) y estandarización ajustadas solo con las ventanas de entrenamiento.
- Cada sujeto pesa lo mismo en el ajuste (peso 1/n.º de ventanas): así más solapamiento no da más
  peso a nadie y las configuraciones son comparables.
- Puntaje del sujeto = media de las probabilidades de sus ventanas.
- SHAP exacto de un modelo lineal con features independientes (Lundberg y Lee, 2017):
  phi_ij = w_j (z_ij - media de entrenamiento de z_j) en log-odds; con z estandarizada, la media es 0.
- Dos conjuntos de features: todas, y sin potencia absoluta (confusor de amplitud).

Uso (Windows):  .venv\\Scripts\\python -X utf8 -I paso3_clasificador.py   (después de paso2_features.py)
Salida: resultados/paso3/
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import LeaveOneOut, StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paso2_features as p2   # noqa: E402  (datos, nombres y paleta del paso 2)

SALIDA = p2.BASE / 'resultados' / 'paso3'
C_L2 = 0.1                     # regularización fija (sin búsqueda: evita una validación anidada con 12 sujetos)
SEMILLA = 0
CONJUNTOS = {'todas': lambda n: True, 'sin_abs': lambda n: not n.startswith('abs_')}


def particiones(sujetos, etiquetas, ds):
    """Listas de sujetos de prueba; fijas por conjunto de datos (idénticas en todas las configuraciones)."""
    if ds.startswith('TEPT'):
        cv = LeaveOneOut()
    else:
        cv = StratifiedKFold(5, shuffle=True, random_state=SEMILLA)
    return [sujetos[te] for _, te in cv.split(sujetos, etiquetas)]


def evaluar(ds, v, s, conjunto):
    X, suj, grp, _, nombres = p2.cargar_config(ds, v, s)
    cols = [i for i, n in enumerate(nombres) if CONJUNTOS[conjunto](n)]
    X, nombres = X[:, cols].astype(np.float64), [nombres[i] for i in cols]
    unicos = np.unique(suj)
    etiqueta = np.array([grp[suj == u][0] for u in unicos])
    n_por_suj = pd.Series(suj).map(pd.Series(suj).value_counts()).to_numpy()
    prob, shap_suj = np.empty(len(X)), []
    for prueba in particiones(unicos, etiqueta, ds):
        te = np.isin(suj, prueba)
        imp = SimpleImputer(strategy='median').fit(X[~te])
        esc = StandardScaler().fit(imp.transform(X[~te]))
        Ztr, Zte = esc.transform(imp.transform(X[~te])), esc.transform(imp.transform(X[te]))
        modelo = LogisticRegression(C=C_L2, class_weight='balanced', max_iter=2000)
        modelo.fit(Ztr, grp[~te], sample_weight=1 / n_por_suj[~te])
        prob[te] = modelo.predict_proba(Zte)[:, 1]
        phi = np.abs(Zte * modelo.coef_[0])                     # |SHAP| por ventana (log-odds)
        for u in prueba:                                         # media por sujeto: cada sujeto pesa igual
            shap_suj.append(phi[suj[te] == u].mean(0))
    puntaje = np.array([prob[suj == u].mean() for u in unicos])
    pv = mannwhitneyu(puntaje[etiqueta == 1], puntaje[etiqueta == 0], alternative='greater').pvalue
    metricas = dict(dataset=ds, ventana_s=v, solape_pct=s, conjunto=conjunto, n_features=len(nombres),
                    n_sujetos=len(unicos), n_ventanas=len(X),
                    auc_ventana=roc_auc_score(grp, prob), bacc_ventana=balanced_accuracy_score(grp, prob > 0.5),
                    auc_sujeto=roc_auc_score(etiqueta, puntaje),
                    bacc_sujeto=balanced_accuracy_score(etiqueta, puntaje > 0.5), p_mannwhitney_sujeto=pv)
    imp = np.mean(shap_suj, 0)
    shap = pd.DataFrame(dict(dataset=ds, ventana_s=v, solape_pct=s, conjunto=conjunto, feature=nombres,
                             shap_abs=imp, shap_pct=100 * imp / imp.sum()))
    pred = pd.DataFrame(dict(dataset=ds, ventana_s=v, solape_pct=s, conjunto=conjunto, sujeto=unicos,
                             grupo=etiqueta, puntaje=puntaje, n_ventanas=[(suj == u).sum() for u in unicos]))
    return metricas, shap, pred


def comparar_shap(shap):
    """Spearman entre los vectores de importancia de cada par de configuraciones (mismo conjunto de datos)."""
    filas = []
    for (ds, conj), d in shap.groupby(['dataset', 'conjunto']):
        m = d.pivot_table(index='feature', columns=['ventana_s', 'solape_pct'], values='shap_pct')
        for a in m.columns:
            for b in m.columns:
                filas.append(dict(dataset=ds, conjunto=conj, ventana_a=a[0], solape_a=a[1], ventana_b=b[0],
                                  solape_b=b[1], spearman=spearmanr(m[a], m[b]).statistic,
                                  top10_comunes=len(set(m[a].nlargest(10).index) & set(m[b].nlargest(10).index))))
    return pd.DataFrame(filas)


def agregar_shap(shap):
    """Importancia (% del total de |SHAP|) por tipo de feature, por banda y por canal."""
    s = shap.copy()
    s['tipo'] = s.feature.str.rsplit('_', n=1).str[0]
    s['canal'] = s.feature.str.rsplit('_', n=1).str[1]
    s['banda'] = np.where(s.tipo.str[:4].isin(['abs_', 'rel_']), s.tipo.str[4:], 'entropy')
    g = ['dataset', 'ventana_s', 'solape_pct', 'conjunto']
    return {k: s.groupby(g + [k]).shap_pct.sum().reset_index() for k in ('tipo', 'banda', 'canal')}


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    tareas = [(ds, v, s, c) for ds in p2.DATASETS for v, s in p2.CONFIGS for c in CONJUNTOS]
    res = Parallel(n_jobs=6, verbose=5)(delayed(evaluar)(*t) for t in tareas)
    metricas = pd.DataFrame([r[0] for r in res])
    shap = pd.concat([r[1] for r in res])
    pred = pd.concat([r[2] for r in res])
    metricas.round(4).to_csv(SALIDA / 'metricas.csv', index=False)
    shap.to_csv(SALIDA / 'shap_features.csv', index=False)
    pred.to_csv(SALIDA / 'predicciones_sujeto.csv', index=False)
    comparar_shap(shap).round(4).to_csv(SALIDA / 'shap_spearman.csv', index=False)
    for k, d in agregar_shap(shap).items():
        d.round(4).to_csv(SALIDA / f'shap_{k}.csv', index=False)
    pd.set_option('display.width', 200)
    print(metricas.drop(columns=['n_features']).round(3).to_string(index=False))
    print(f'--- paso 3: {time.perf_counter() - t0:.0f} s')
    figuras()


# ---------- figuras (en inglés; misma paleta y mapas que el paso 2) ----------
CONJ_EN = {'todas': 'All 247 features', 'sin_abs': 'Without absolute power (152 features)'}
BANDAS_EN = {**{b: f'{b.capitalize()} ({g})' for b, g in p2.GRIEGO.items()}, 'entropy': 'Entropies (3 types)'}


def figura_auc(metricas):
    plt = p2.plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6), sharey=True, sharex=True, constrained_layout=True)
    for fila, conj in enumerate(CONJUNTOS):
        for ax, ds in zip(axes[fila], p2.DATASETS):
            m = metricas[(metricas.dataset == ds) & (metricas.conjunto == conj)]
            ax.axhline(0.5, color=p2.TENUE, lw=1, ls=(0, (2, 2)))
            for j, s in enumerate(p2.SOLAPES):
                y = m[m.solape_pct == s].set_index('ventana_s').auc_sujeto.reindex(p2.VENTANAS)
                ax.plot(range(len(p2.VENTANAS)), y, color=p2.SERIES[j], lw=2, marker='o', ms=6, label=f'{s} %')
            ax.set_xticks(range(len(p2.VENTANAS)), [f'{v} s' for v in p2.VENTANAS])
            ax.set_ylim(0.3, 1.02)
            ax.set_title(f'{p2.DS_EN[ds]} · {CONJ_EN[conj]}', fontsize=10, loc='left')
            p2.estilo(ax)
        axes[fila, 0].set_ylabel('Subject-level AUC (cross-validated)')
    for ax in axes[1]:
        ax.set_xlabel('Window length')
    axes[0, 0].legend(title='Overlap', frameon=False, fontsize=8, title_fontsize=8, loc='lower left')
    fig.savefig(SALIDA / 'fig_auc_sujeto.png', dpi=150)
    plt.close(fig)


def figura_spearman(sp, conj='todas'):
    plt = p2.plt
    from matplotlib.colors import LinearSegmentedColormap
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.6), constrained_layout=True)
    ns = len(p2.SOLAPES)
    for ax, ds in zip(axes, p2.DATASETS):
        d = sp[(sp.dataset == ds) & (sp.conjunto == conj)]
        m = d.pivot_table(index=['ventana_a', 'solape_a'], columns=['ventana_b', 'solape_b'], values='spearman')
        im = ax.imshow(m.loc[p2.CONFIGS, p2.CONFIGS].to_numpy(), vmin=0.5, vmax=1, aspect='equal',
                       cmap=LinearSegmentedColormap.from_list('azul', p2.AZUL))
        etiq = [f'{v} s · {s}' for v, s in p2.CONFIGS]
        ax.set_xticks(range(16), etiq, fontsize=6, rotation=90)
        ax.set_yticks(range(16), etiq, fontsize=6)
        for i in range(1, len(p2.VENTANAS)):
            ax.axvline(ns * i - 0.5, color=p2.FONDO, lw=3)
            ax.axhline(ns * i - 0.5, color=p2.FONDO, lw=3)
        ax.set_title(p2.DS_EN[ds], fontsize=11, loc='left', pad=8)
        ax.tick_params(length=0)
        for lado in ax.spines.values():
            lado.set_visible(False)
    fig.colorbar(im, ax=axes, shrink=0.8, pad=0.01).set_label('Spearman correlation of feature importance (|SHAP|)')
    fig.savefig(SALIDA / 'fig_shap_spearman.png', dpi=150)
    plt.close(fig)


def figuras():
    metricas = pd.read_csv(SALIDA / 'metricas.csv')
    figura_auc(metricas)
    figura_spearman(pd.read_csv(SALIDA / 'shap_spearman.csv'))
    tipo = pd.read_csv(SALIDA / 'shap_tipo.csv').query("conjunto == 'todas'").rename(columns={'shap_pct': 'valor'})
    p2.mapa_configs(tipo, p2.TIPOS_TODOS, None, 'Share of total |SHAP| (%), sum over 19 channels',
                    'fig_shap_tipos.png', vmin=0, salida=SALIDA)
    banda = pd.read_csv(SALIDA / 'shap_banda.csv').query("conjunto == 'todas'")
    banda = banda.rename(columns={'banda': 'tipo', 'shap_pct': 'valor'})
    p2.mapa_configs(banda, list(BANDAS_EN), None, 'Share of total |SHAP| (%), absolute + relative power',
                    'fig_shap_bandas.png', vmin=0, etiquetas=BANDAS_EN, salida=SALIDA, bordes=(4.5,))
    canal = pd.read_csv(SALIDA / 'shap_canal.csv').query("conjunto == 'todas'")
    canal = canal.rename(columns={'canal': 'tipo', 'shap_pct': 'valor'})
    p2.mapa_configs(canal, p2.CANALES, None, 'Share of total |SHAP| (%), sum over 13 feature types',
                    'fig_shap_canales.png', vmin=0, etiquetas={c: c for c in p2.CANALES}, salida=SALIDA, bordes=())


if __name__ == '__main__':
    figuras() if sys.argv[1:] == ['figuras'] else main()
