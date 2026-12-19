

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')          
import matplotlib.pyplot as plt



def calcular_frecuencias_teoricas(rpm):
    
    fr = rpm / 60.0
    return {
        'BPFO': 3.585 * fr,
        'BPFI': 5.415 * fr,
        'BSF' : 2.357 * fr,
    }



def filtro_pasabajo_fft(x, fs, fc):
    
    N  = len(x)
    X  = np.fft.fft(x)
    f  = np.fft.fftfreq(N, d=1.0 / fs)
    W  = (np.abs(f) <= fc).astype(float)
    return np.real(np.fft.ifft(X * W))


def filtro_fourier_iterativo(x, fs, J):
    
    if not (2 <= J <= 6):
        raise ValueError("J debe cumplir 2 <= J <= 6")

    n_bandas  = 2 ** J
    nyquist   = fs / 2.0
    x_residuo = x.copy()
    sub_bandas, cortes = [], []

    for j in range(1, n_bandas + 1):
        fc_j = j * (nyquist / n_bandas)
        cortes.append(fc_j)
        x_j        = filtro_pasabajo_fft(x_residuo, fs, fc_j)
        x_residuo  = x_residuo - x_j
        sub_bandas.append(x_j)

    return {'sub_bandas': sub_bandas, 'cortes': cortes, 'n_bandas': n_bandas}



def hilbert_numpy(x):
    
    N = len(x)
    X = np.fft.fft(x)
    h = np.zeros(N)
    if N % 2 == 0:
        h[0]       = 1.0
        h[N // 2]  = 1.0
        h[1:N // 2] = 2.0
    else:
        h[0]           = 1.0
        h[1:(N+1)//2]  = 2.0
    return np.fft.ifft(X * h)


def envolvente_hilbert(x):
    
    return np.abs(hilbert_numpy(x))



def entropia_espectral(señal, fs):
    
    eps = 1e-12
    z   = envolvente_hilbert(señal)
    a   = np.abs(np.fft.fft(z - np.mean(z)))
    N   = len(a)
    mitad        = N // 2
    espectro_env = a[:mitad]
    freqs_env    = np.fft.fftfreq(N, d=1.0 / fs)[:mitad]
    suma = np.sum(espectro_env) + eps
    p    = espectro_env / suma
    E    = -np.sum(p * np.log(p + eps))
    return E, z, espectro_env, freqs_env


def seleccionar_banda_optima(x, fs, J):
    
    res        = filtro_fourier_iterativo(x, fs, J)
    sub_bandas = res['sub_bandas']
    entropias  = []
    for x_j in sub_bandas:
        E, _, _, _ = entropia_espectral(x_j, fs)
        entropias.append(E)
    idx_optimo = int(np.argmin(entropias))
    return {
        'idx_optimo'  : idx_optimo,
        'señal_optima': sub_bandas[idx_optimo],
        'entropias'   : entropias,
        'cortes'      : res['cortes'],
        'sub_bandas'  : sub_bandas,
        'n_bandas'    : res['n_bandas'],
    }



def detectar_pico_falla(señal_optima, fs, rpm, tolerancia=0.02,
                         f_min_busqueda=30, f_max_busqueda=500):
    
    frecuencias_teoricas = calcular_frecuencias_teoricas(rpm)

    _, _, espectro_env, freqs_env = entropia_espectral(señal_optima, fs)

    mascara = (freqs_env >= f_min_busqueda) & (freqs_env <= f_max_busqueda)
    f_rango = freqs_env[mascara]
    a_rango = espectro_env[mascara]

    
    _base = {
        'falla_detectada'    : None,
        'frecuencia_pico'    : 0.0,
        'amplitud_pico'      : 0.0,
        'armonicos'          : [],
        'estado_deteccion'   : 'No det.',
        'espectro_env'       : espectro_env,
        'frecuencias_env'    : freqs_env,
        'frecuencias_teoricas': frecuencias_teoricas,
        'picos_locales'      : [],
    }
    if len(f_rango) < 3:
        return _base

    
    d      = np.diff(a_rango)
    signo  = np.sign(d)
    cambio = np.diff(signo)
    idx_picos = np.where(cambio < 0)[0] + 1

    if len(idx_picos) == 0:
        idx_picos = np.array([int(np.argmax(a_rango))])

    f_picos = f_rango[idx_picos]
    a_picos = a_rango[idx_picos]

    idx_max = int(np.argmax(a_picos))
    f_pico  = float(f_picos[idx_max])
    a_pico  = float(a_picos[idx_max])


    falla_detectada = None
    amplitud_match  = -1.0
    for f_p, a_p in zip(f_picos, a_picos):
        for nombre, f_teo in frecuencias_teoricas.items():
            if abs(f_p - f_teo) <= tolerancia * f_teo:
                if a_p > amplitud_match:
                    falla_detectada = nombre
                    amplitud_match  = float(a_p)
                    f_pico          = float(f_p)
                    a_pico          = float(a_p)

    
    armonicos = []
    if falla_detectada:
        f_teo_base = frecuencias_teoricas[falla_detectada]
        for k in range(2, 6):
            f_arm_teo   = k * f_teo_base
            if f_arm_teo > f_max_busqueda:
                break
            idx_c = int(np.argmin(np.abs(f_rango - f_arm_teo)))
            if abs(f_rango[idx_c] - f_arm_teo) <= tolerancia * f_arm_teo:
                armonicos.append({
                    'orden'    : k,
                    'frecuencia': float(f_rango[idx_c]),
                    'amplitud'  : float(a_rango[idx_c]),
                })

    
    if falla_detectada is None:
        estado = 'No det.'
    elif len(armonicos) == 0:
        estado = 'P. det.'
    else:
        estado = 'Det.'

    return {
        'falla_detectada'    : falla_detectada,
        'frecuencia_pico'    : f_pico,
        'amplitud_pico'      : a_pico,
        'armonicos'          : armonicos,
        'estado_deteccion'   : estado,
        'espectro_env'       : espectro_env,
        'frecuencias_env'    : freqs_env,
        'frecuencias_teoricas': frecuencias_teoricas,
        'picos_locales'      : [{'frecuencia': float(f), 'amplitud': float(a)}
                                for f, a in zip(f_picos, a_picos)],
    }



def cargar_mat(ruta):
    
    with open(ruta, 'rb') as f:
        data = f.read()

    endian_flag = data[126:128]
    byte_order  = '<' if endian_flag == b'IM' else '>'
    pos = 128
    n   = len(data)
    variables = {}

    def leer_tag(p):
        dtype      = np.frombuffer(data, dtype=byte_order + 'u4', count=1, offset=p)[0]
        size_field = np.frombuffer(data, dtype=byte_order + 'u4', count=1, offset=p + 4)[0]
        if (dtype >> 16) != 0:
            return dtype & 0xFFFF, dtype >> 16, p + 4, True
        return dtype, size_field, p + 8, False

    while pos < n:
        tipo, tam, data_pos, es_sde = leer_tag(pos)
        if tipo == 14:                       
            bloque = data[data_pos:data_pos + tam]
            nombre, arr = _parsear_matriz(bloque, byte_order)
            if nombre is not None:
                variables[nombre] = arr
            pos = data_pos + tam
        else:
            avance = tam if not es_sde else 4
            pos    = data_pos + avance
        if pos % 8 != 0:
            pos += 8 - (pos % 8)

    return variables


def _parsear_matriz(bloque, byte_order):
    
    MI_NUM = {
        1: ('i1', 1), 2: ('u1', 1), 3: ('i2', 2), 4: ('u2', 2),
        5: ('i4', 4), 6: ('u4', 4), 7: ('f4', 4), 9: ('f8', 8),
        12: ('i8', 8), 13: ('u8', 8),
    }

    def leer_elemento(p):
        dt  = np.frombuffer(bloque, dtype=byte_order + 'u4', count=1, offset=p)[0]
        sf  = np.frombuffer(bloque, dtype=byte_order + 'u4', count=1, offset=p + 4)[0]
        if (dt >> 16) != 0:
            tipo, tam, cp = dt & 0xFFFF, dt >> 16, p + 4
            sig = cp + 4
        else:
            tipo, tam, cp = dt, sf, p + 8
            sig = cp + tam
            if sig % 8 != 0:
                sig += 8 - (sig % 8)
        return tipo, tam, cp, sig

    pos = 0
    _, _, cp, pos = leer_elemento(pos)
    flags = np.frombuffer(bloque, dtype=byte_order + 'u4', count=1, offset=cp)[0]
    clase = flags & 0xFF
    if clase == 5:
        return None, None

    _, tam, cp, pos = leer_elemento(pos)
    dims = tuple(int(d) for d in
                 np.frombuffer(bloque, dtype=byte_order + 'i4',
                               count=tam // 4, offset=cp))

    _, tam, cp, pos = leer_elemento(pos)
    nombre = bloque[cp:cp + tam].decode('ascii', errors='ignore')

    if clase in (3, 4):
        return nombre, None

    tipo, tam, cp, _ = leer_elemento(pos)
    if tipo not in MI_NUM:
        return nombre, None
    np_dtype, _ = MI_NUM[tipo]
    valores = np.frombuffer(bloque, dtype=byte_order + np_dtype,
                            count=tam // np.dtype(np_dtype).itemsize,
                            offset=cp)
    if len(dims) == 2:
        try:
            arr = valores.reshape(dims, order='F')
        except ValueError:
            arr = valores
    else:
        arr = valores
    return nombre, arr


def extraer_señal_y_rpm(variables, rpm_default=1750):
    
    nombre_señal = None
    señal        = None
    rpm          = None

    for nombre, arr in variables.items():
        if arr is None:
            continue
        if 'DE_time' in nombre:
            nombre_señal = nombre
            señal = np.asarray(arr).flatten().astype(float)
        elif nombre_señal is None and arr.size > 1000:
            nombre_señal = nombre
            señal = np.asarray(arr).flatten().astype(float)

    for nombre, arr in variables.items():
        if arr is None:
            continue
        if 'RPM' in nombre.upper():
            rpm = float(np.asarray(arr).flatten()[0])
            break

    if rpm is None:
        rpm = float(rpm_default)

    return nombre_señal, señal, rpm



def guardar_config_csv(J, tipo_entropia, fd, fs, ruta='config.csv'):
    
    df = pd.DataFrame([{'J': J, 'Tipo_Entropia': tipo_entropia,
                         'Fd': fd, 'Fs': fs}])
    df.to_csv(ruta, index=False)
    return df


def construir_matriz_caracteristicas(entropias, sub_bandas, fs):
    
    n_bandas = len(sub_bandas)
    columnas = [f'canal_{i+1}' for i in range(n_bandas)]
    energias = [float(np.sum(xj ** 2)) for xj in sub_bandas]
    return pd.DataFrame(
        [energias, list(entropias)],
        index=['E1', 't2'],
        columns=columnas,
    )


def exportar_matriz_caracteristicas(matriz, archivo,
                                     prefijo='matriz_caracteristicas'):
    
    ruta = f'{prefijo}_{archivo}.csv'
    matriz.to_csv(ruta, index=True, index_label='metrica')
    return ruta



_COLOR_FALLA = {'BPFO': '#e53935', 'BPFI': '#1e88e5', 'BSF': '#43a047'}
_COLOR_ARM   = 'darkorange'
_COLOR_PICO  = 'red'


def graficar_resultados(x_raw, x_opt, resultado_deteccion, fs, rpm,
                         titulo='Resultados', carpeta_salida='.'):
   
    frec_teo = calcular_frecuencias_teoricas(rpm)
    falla    = resultado_deteccion.get('falla_detectada')
    estado   = resultado_deteccion.get('estado_deteccion', 'No det.')
    armonicos = resultado_deteccion.get('armonicos', [])

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(
        f'{titulo}\nEstado: {estado}  |  Falla predicha: {falla or "—"}  '
        f'|  Pico: {resultado_deteccion["frecuencia_pico"]:.2f} Hz',
        fontsize=12, fontweight='bold',
    )

    
    n_vis = min(5000, len(x_raw))
    t_raw = np.arange(n_vis) / fs
    axes[0, 0].plot(t_raw, x_raw[:n_vis], color='#455a64', lw=0.6)
    axes[0, 0].set_title('① Serie Temporal Cruda  x(t)')
    axes[0, 0].set_xlabel('Tiempo [s]')
    axes[0, 0].set_ylabel('Amplitud [g]')
    axes[0, 0].grid(True, alpha=0.3)

    
    _, _, esp_crudo, f_crudo = entropia_espectral(x_raw, fs)
    axes[0, 1].plot(f_crudo, esp_crudo, color='#455a64', lw=0.7)
    axes[0, 1].set_title('② Espectro Envolvente — Señal Cruda\n'
                          '(marcadores: f_teo y armónicos 2x–4x)')
    axes[0, 1].set_xlabel('Frecuencia [Hz]')
    axes[0, 1].set_ylabel('Amplitud del Envolvente')
    axes[0, 1].set_xlim(0, 500)
    axes[0, 1].grid(True, alpha=0.3)

    
    handles_p2 = []
    for nombre, f_teo in frec_teo.items():
        color_ft = _COLOR_FALLA.get(nombre, 'gray')
        
        ln = axes[0, 1].axvline(f_teo, color=color_ft,
                                  lw=1.8, linestyle='--', alpha=0.9,
                                  label=f'{nombre}={f_teo:.1f} Hz')
        handles_p2.append(ln)
        
        for k in range(2, 5):
            fk = k * f_teo
            if fk <= 500:
                axes[0, 1].axvline(fk, color=color_ft,
                                    lw=0.9, linestyle=':', alpha=0.55,
                                    label=f'{k}×{nombre}={fk:.1f} Hz')
    axes[0, 1].legend(fontsize=6.5, ncol=2, loc='upper right')

    
    n_vis_opt = min(5000, len(x_opt))
    t_opt     = np.arange(n_vis_opt) / fs
    axes[1, 0].plot(t_opt, x_opt[:n_vis_opt], color='#1e88e5', lw=0.6)
    axes[1, 0].set_title('③ Serie Temporal — Sub-banda Óptima  x_j*(t)')
    axes[1, 0].set_xlabel('Tiempo [s]')
    axes[1, 0].set_ylabel('Amplitud [g]')
    axes[1, 0].grid(True, alpha=0.3)

    
    freqs_env   = resultado_deteccion['frecuencias_env']
    espectro_env = resultado_deteccion['espectro_env']
    axes[1, 1].plot(freqs_env, espectro_env, color='#1e88e5', lw=0.7)
    axes[1, 1].set_title('④ Espectro Envolvente — Sub-banda Óptima\n'
                          '(rojo=pico detectado, naranja=armónicos)')
    axes[1, 1].set_xlabel('Frecuencia [Hz]')
    axes[1, 1].set_ylabel('Amplitud del Envolvente')
    axes[1, 1].set_xlim(0, 500)
    axes[1, 1].grid(True, alpha=0.3)

    
    for nombre, f_teo in frec_teo.items():
        axes[1, 1].axvline(f_teo, color='gray', lw=0.8,
                            linestyle='--', alpha=0.35)

    
    f_pico = resultado_deteccion['frecuencia_pico']
    if f_pico > 0:
        axes[1, 1].axvline(
            f_pico, color=_COLOR_PICO, lw=2.2, linestyle='-',
            label=f'Pico: {f_pico:.2f} Hz → {falla or "—"}'
        )

    
    for arm in armonicos:
        axes[1, 1].axvline(
            arm['frecuencia'], color=_COLOR_ARM,
            lw=1.5, linestyle='--', alpha=0.85,
            label=f'{arm["orden"]}× = {arm["frecuencia"]:.2f} Hz'
        )

    axes[1, 1].legend(fontsize=7.5, loc='upper right')

    plt.tight_layout()

    
    nombre_png = titulo.replace(' ', '_').replace('/', '_').replace('@', 'at')
    ruta_png = f'{nombre_png}.png' 
    
    fig.savefig(ruta_png, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return ruta_png



def validar_prediccion(archivo, falla_predicha, ground_truth):
    """Retorna (es_correcto: bool, mensaje: str)."""
    if falla_predicha is None:
        return False, 'No se detecto falla'
    if falla_predicha == ground_truth:
        return True, f'Correcto: {falla_predicha}'
    return False, f'Incorrecto: predijo {falla_predicha}, esperaba {ground_truth}'
