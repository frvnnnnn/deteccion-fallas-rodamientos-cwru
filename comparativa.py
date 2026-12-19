import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from utility import (
    calcular_frecuencias_teoricas,
    cargar_mat,
    extraer_señal_y_rpm,
    seleccionar_banda_optima,
    detectar_pico_falla,
    entropia_espectral,
)

from shannon_probabilistico import seleccionar_banda_shannon, entropia_shannon_probabilistica


ARCHIVOS_MAT = {
    'IR007_2'    : 'BPFI',
    'B007_2'     : 'BSF',
    'OR007@6_2'  : 'BPFO',
    'OR007@3_2'  : 'BPFO',
    'OR007@12_2' : 'BPFO',
}

RENAME_MAT = {
    'OR007@6_2' : 'OR007@6_2',
    'OR007@3_2' : 'OR007@3_2',
    'OR007@12_2': 'OR007@12_2',
}

FS         = 12000.0
J          = 4
TOLERANCIA = 0.02


def _ruta(archivo):
    fname = RENAME_MAT.get(archivo, archivo)
    return f'{fname}.mat'


def _detectar(señal_opt, fs, rpm):
    res = detectar_pico_falla(señal_opt, fs, rpm, tolerancia=TOLERANCIA)
    return res['falla_detectada'], res['frecuencia_pico'], res['estado_deteccion'], res['armonicos']


def _error_pct(f_med, f_teo):
    if f_teo == 0:
        return None
    return abs(f_med - f_teo) / f_teo * 100.0


def _kurtosis(x):
    mu = np.mean(x)
    s  = np.std(x)
    if s == 0:
        return 0.0
    return float(np.mean(((x - mu) / s) ** 4))


def _snr_db(señal_opt, señal_raw):
    pot_s = np.mean(señal_opt ** 2)
    pot_n = np.mean((señal_raw - señal_opt) ** 2)
    if pot_n == 0:
        return np.inf
    return 10 * np.log10(pot_s / pot_n)


def procesar(archivo, gt):
    ruta = _ruta(archivo)
    variables           = cargar_mat(ruta)
    nombre_var, x_raw, rpm = extraer_señal_y_rpm(variables)
    frec_teo            = calcular_frecuencias_teoricas(rpm)

    banda_esp  = seleccionar_banda_optima(x_raw, FS, J)
    banda_prob = seleccionar_banda_shannon(x_raw, FS, J)

    opt_esp  = banda_esp['señal_optima']
    opt_prob = banda_prob['señal_optima']

    fd_esp,  fp_esp,  est_esp,  arm_esp  = _detectar(opt_esp,  FS, rpm)
    fd_prob, fp_prob, est_prob, arm_prob = _detectar(opt_prob, FS, rpm)

    err_esp  = _error_pct(fp_esp,  frec_teo.get(fd_esp,  0)) if fd_esp  else None
    err_prob = _error_pct(fp_prob, frec_teo.get(fd_prob, 0)) if fd_prob else None

    ent_esp_vals  = banda_esp['entropias']
    ent_prob_vals = banda_prob['entropias_prob']

    idx_e = banda_esp['idx_optimo']
    idx_p = banda_prob['idx_optimo']

    kurt_esp  = _kurtosis(opt_esp)
    kurt_prob = _kurtosis(opt_prob)
    snr_esp   = _snr_db(opt_esp,  x_raw)
    snr_prob  = _snr_db(opt_prob, x_raw)

    return {
        'Archivo'              : archivo,
        'Falla_Real'           : gt,
        'Canal_Espectral'      : idx_e + 1,
        'Canal_Prob'           : idx_p + 1,
        'Mismo_Canal'          : idx_e == idx_p,
        'EntrMin_Espectral'    : round(min(ent_esp_vals),  4),
        'EntrMin_Prob'         : round(min(ent_prob_vals), 4),
        'Pred_Espectral'       : fd_esp  or '—',
        'Pred_Prob'            : fd_prob or '—',
        'OK_Espectral'         : fd_esp  == gt,
        'OK_Prob'              : fd_prob == gt,
        'Pico_Espectral_Hz'    : round(fp_esp,  4),
        'Pico_Prob_Hz'         : round(fp_prob, 4),
        'Error_Espectral_pct'  : round(err_esp,  4) if err_esp  is not None else 'N/A',
        'Error_Prob_pct'       : round(err_prob, 4) if err_prob is not None else 'N/A',
        'Estado_Espectral'     : est_esp,
        'Estado_Prob'          : est_prob,
        'N_Armonicos_Esp'      : len(arm_esp),
        'N_Armonicos_Prob'     : len(arm_prob),
        'Kurtosis_Esp'         : round(kurt_esp,  4),
        'Kurtosis_Prob'        : round(kurt_prob, 4),
        'SNR_dB_Esp'           : round(snr_esp,   4),
        'SNR_dB_Prob'          : round(snr_prob,  4),
        'RPM'                  : round(rpm, 1),
    }


def graficar_comparativa(filas, ruta_png='comparativa_metodos.png'):
    n = len(filas)
    archivos = [f['Archivo'].replace('OR007@', 'OR@') for f in filas]
    x = np.arange(n)
    w = 0.35

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle('Comparativa: Entropía Espectral vs Entropía Probabilística',
                 fontsize=13, fontweight='bold')

    ent_e = [f['EntrMin_Espectral'] for f in filas]
    ent_p = [f['EntrMin_Prob']      for f in filas]
    ax = axes[0, 0]
    ax.bar(x - w/2, ent_e, w, label='Espectral', color='#1e88e5')
    ax.bar(x + w/2, ent_p, w, label='Prob.',     color='#e53935')
    ax.set_title('Entropía Mínima (banda óptima)')
    ax.set_xticks(x); ax.set_xticklabels(archivos, fontsize=8)
    ax.legend(); ax.grid(axis='y', alpha=0.3)

    kurt_e = [f['Kurtosis_Esp']  for f in filas]
    kurt_p = [f['Kurtosis_Prob'] for f in filas]
    ax = axes[0, 1]
    ax.bar(x - w/2, kurt_e, w, label='Espectral', color='#1e88e5')
    ax.bar(x + w/2, kurt_p, w, label='Prob.',     color='#e53935')
    ax.set_title('Kurtosis de la Sub-banda Óptima')
    ax.set_xticks(x); ax.set_xticklabels(archivos, fontsize=8)
    ax.legend(); ax.grid(axis='y', alpha=0.3)

    err_e_vals = []
    err_p_vals = []
    for f in filas:
        err_e_vals.append(f['Error_Espectral_pct'] if f['Error_Espectral_pct'] != 'N/A' else np.nan)
        err_p_vals.append(f['Error_Prob_pct']      if f['Error_Prob_pct']      != 'N/A' else np.nan)
    ax = axes[1, 0]
    ax.bar(x - w/2, err_e_vals, w, label='Espectral', color='#1e88e5')
    ax.bar(x + w/2, err_p_vals, w, label='Prob.',     color='#e53935')
    ax.axhline(2.0, color='k', linestyle='--', lw=1, label='Tol. 2%')
    ax.set_title('Error % vs Frecuencia Teórica')
    ax.set_xticks(x); ax.set_xticklabels(archivos, fontsize=8)
    ax.legend(); ax.grid(axis='y', alpha=0.3)

    canales_e = [f['Canal_Espectral'] for f in filas]
    canales_p = [f['Canal_Prob']      for f in filas]
    ax = axes[1, 1]
    ax.plot(archivos, canales_e, 'o-', label='Espectral', color='#1e88e5')
    ax.plot(archivos, canales_p, 's--', label='Prob.',    color='#e53935')
    ax.set_title('Canal Óptimo Seleccionado (1-16)')
    ax.set_ylabel('Canal'); ax.legend(); ax.grid(alpha=0.3)
    ax.tick_params(axis='x', labelsize=8)

    plt.tight_layout()
    fig.savefig(ruta_png, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Gráfica guardada: {ruta_png}')


def main():
    print('='*65)
    print('  COMPARATIVA: Entropía Espectral vs Entropía Probabilística')
    print('='*65)

    filas = []
    for archivo, gt in ARCHIVOS_MAT.items():
        print(f'\n  Procesando {archivo}...')
        try:
            fila = procesar(archivo, gt)
            filas.append(fila)
            print(f'    Espectral → canal {fila["Canal_Espectral"]} | pred={fila["Pred_Espectral"]} | '
                  f'OK={fila["OK_Espectral"]} | err={fila["Error_Espectral_pct"]}%')
            print(f'    Prob.     → canal {fila["Canal_Prob"]}      | pred={fila["Pred_Prob"]}      | '
                  f'OK={fila["OK_Prob"]}      | err={fila["Error_Prob_pct"]}%')
        except Exception as exc:
            print(f'    [ERROR] {exc}')

    if not filas:
        print('\n[ERROR] No se procesó ningún archivo.')
        return

    df = pd.DataFrame(filas)
    df.to_csv('comparativa_resultados.csv', index=False)
    print(f'\n  CSV exportado: comparativa_resultados.csv')

    print('\n' + '='*65)
    print('  MÉTRICAS GLOBALES')
    print('='*65)
    n = len(filas)
    ok_e  = sum(f['OK_Espectral'] for f in filas)
    ok_p  = sum(f['OK_Prob']      for f in filas)
    print(f'  Precisión Espectral : {ok_e}/{n} ({ok_e/n*100:.0f}%)')
    print(f'  Precisión Prob.     : {ok_p}/{n} ({ok_p/n*100:.0f}%)')
    mismo = sum(f['Mismo_Canal'] for f in filas)
    print(f'  Mismo canal elegido : {mismo}/{n}')

    errs_e = [f['Error_Espectral_pct'] for f in filas if f['Error_Espectral_pct'] != 'N/A']
    errs_p = [f['Error_Prob_pct']      for f in filas if f['Error_Prob_pct']      != 'N/A']
    if errs_e:
        print(f'  Error medio Esp.    : {np.mean(errs_e):.4f}%')
    if errs_p:
        print(f'  Error medio Prob.   : {np.mean(errs_p):.4f}%')

    graficar_comparativa(filas, 'comparativa_metodos.png')
    print('='*65)


if __name__ == '__main__':
    main()