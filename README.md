# Efecto de la ventana y el solapamiento en características EEG

Análisis exploratorio (no clínico) de cómo la longitud de ventana (1, 2, 4 y 8 s) y el solapamiento (0, 25, 50 y 75 %) afectan a la **estabilidad**, la **estacionariedad**, el **costo** y la **relevancia (SHAP)** de características EEG en tres enfermedades: trastorno de estrés postraumático (TEPT), enfermedad de Alzheimer y depresión mayor. Parte del artículo OnTEPT (Salazar-Castro et al., 2026), que integra características EEG sin documentar con qué parámetros se calcularon.

**Autores:** Jhony Alfonso Peñaherrera Loor, Aldrin Josue Chavez Piguave, Marck Anthony Chiza Segovia y Fernando Chalanero Chantera Matango. Procesos Estocásticos, Prof. Diego H. Peluffo-Ordóñez.

## Estado

| Paso | Contenido | Estado |
|---|---|---|
| 1 | Selección de tres conjuntos de datos públicos | Hecho |
| 2 | Mismo preprocesamiento, 16 configuraciones de ventana, 247 características, estabilidad (ICC, CV, autocorrelación), estacionariedad (KPSS), pérdida por grupo y costo | Hecho |
| 3 | Regresión logística por conjunto y configuración, validación por sujeto e interpretación con SHAP | Hecho |

## Documentos

- Artículo (inglés, IEEEtran): [`Report/reporte.pdf`](Report/reporte.pdf)
- Diapositivas finales (Beamer): [`Slides/Final/diapositivas.pdf`](Slides/Final/diapositivas.pdf)
- Presentación de avances (26-11-2026): [`Slides/Presentacion_Avances/Avances_2026-11-26.pptx`](Slides/Presentacion_Avances/Avances_2026-11-26.pptx)

## Datos (no incluidos en el repositorio)

| Conjunto | Pacientes / controles | Fuente | Licencia |
|---|---|---|---|
| TEPT (Rahmani et al., 2018) | 6 / 6 | figshare, doi:10.6084/m9.figshare.5393338 | CC BY 4.0 |
| Alzheimer (Miltiadous et al., 2023) | 36 / 29 | OpenNeuro ds004504 | CC0 |
| Depresión mayor (Mumtaz et al., 2017) | 28 / 27 utilizables (de 34 / 30) | figshare, doi:10.6084/m9.figshare.4244171 | CC BY 4.0 |

Los conjuntos de datos nunca se mezclan en un mismo modelo: cada uno se registró con un equipo distinto.

## Reproducir en Windows

Requiere Python 3.11 y, para los documentos, MiKTeX y Strawberry Perl (`latexmk` necesita Perl). En VS Code, la extensión LaTeX Workshop compila con `latexmk` al guardar.

```powershell
winget install MiKTeX.MiKTeX StrawberryPerl.StrawberryPerl   # solo la primera vez
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt

.venv\Scripts\python -X utf8 -I descargar_datos.py        # ~3 GB en datos/
.venv\Scripts\python -X utf8 -I paso2_features.py         # todas las etapas (unas 2 h; la entropía muestral es lo más lento)
.venv\Scripts\python -X utf8 -I paso3_clasificador.py     # clasificadores y SHAP (unos minutos)
.venv\Scripts\python -X utf8 -I material_reporte.py       # figura de ejemplo y tablas en español e inglés

cd Report;       latexmk -pdf reporte.tex;      cd ..
cd Slides\Final; latexmk -pdf diapositivas.tex; cd ..\..
```

- `-X utf8` evita errores de codificación al imprimir "Depresión" con la salida redirigida; `-I` aísla el intérprete de variables de entorno.
- `paso2_features.py` acepta etapas sueltas: `base`, `senal`, `ventanas` y `figuras` (por ejemplo, `paso2_features.py figuras` solo redibuja). `paso3_clasificador.py figuras` hace lo mismo para el paso 3.
- En Linux o macOS, los mismos comandos con `.venv/bin/python`.

## Estructura

| Ruta | Contenido |
|---|---|
| `descargar_datos.py` | Descarga y verifica los datos (tamaño y MD5); se puede reanudar |
| `paso2_features.py` | Armonización, ventanas, 247 características, ICC, CV y autocorrelación entre ventanas, KPSS, entropía muestral, pérdida por grupo, tiempos y figuras |
| `paso3_clasificador.py` | Regresión logística L2 por conjunto y configuración, validación por sujeto, métricas por ventana y sujeto, SHAP y figuras |
| `material_reporte.py` | Figura de ejemplo y filas de las tablas LaTeX (español e inglés), leídas de los CSV |
| `resultados/paso2/`, `resultados/paso3/` | CSV de resultados y figuras (las características por ventana en `features/` se regeneran) |
| `resultados/tablas/{es,en}/` | Filas de tablas para las diapositivas (`es`) y el artículo (`en`) |
| `Report/` | Artículo en LaTeX (IEEEtran) y su PDF |
| `Slides/Final/` | Diapositivas finales en LaTeX (Beamer) y su PDF |
| `Fundamental_papers/` | OnTEPT y la revisión de alcance de IEEE OJEMB 2025 |
