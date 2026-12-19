# Detección de fallas en rodamientos con procesamiento de señales

Pipeline en Python que detecta y clasifica fallas en rodamientos a partir de señales de vibración reales del dataset **CWRU** (Case Western Reserve University), rodamiento SKF 6205-2RS.

> Proyecto académico (PUCV, 2026), realizado junto a Franco Ugarte.

## Problema

Una falla incipiente en un rodamiento genera impactos periódicos de baja energía que quedan escondidos bajo el ruido y las resonancias de la máquina. La señal cruda casi nunca muestra la falla directamente: hay que aislar la banda donde aparece antes de mirar el espectro.

## Método

1. **Filtrado iterativo por FFT** de la señal en J = 4 niveles de sub-bandas.
2. **Envolvente de Hilbert** de cada sub-banda.
3. **Selección automática de la banda óptima** por mínima entropía. Se comparan dos criterios:
   - entropía espectral de Shannon (método de referencia),
   - entropía de Shannon probabilística sobre la distribución de amplitudes (método propuesto).
4. **FFT del espectro de envolvente**: búsqueda del pico y sus armónicos cerca de las frecuencias teóricas de falla (BPFO, BPFI, BSF), con tolerancia de 2 %.

## Resultados (5 registros del dataset CWRU)

| Registro | Falla real | Entropía espectral | Error | Entropía probabilística | Error |
|---|---|---|---|---|---|
| IR007_2 | Pista interna (BPFI) | ✅ BPFI | 0,23 % | ❌ BSF | — |
| B007_2 | Bola (BSF) | ✅ BSF | 1,93 % | ✅ BSF | 1,93 % |
| OR007@6_2 | Pista externa (BPFO) | ✅ BPFO | 0,39 % | ✅ BPFO | 0,39 % |
| OR007@3_2 | Pista externa (BPFO) | ✅ BPFO | 0,40 % | ✅ BPFO | 0,40 % |
| OR007@12_2 | Pista externa (BPFO) | ✅ BPFO | 0,33 % | ✅ BPFO | 0,33 % |

- **Entropía espectral:** 5 de 5 fallas detectadas, con error medio de 0,65 % frente a la frecuencia teórica.
- **Entropía probabilística:** 4 de 5. Elige siempre la sub-banda más impulsiva (curtosis muy alta), lo que confundió la falla de pista interna.
- El error restante es coherente con el deslizamiento mecánico de los elementos rodantes que describe la literatura (1–2 %).

![Comparativa de métodos](comparativa_metodos.png)

## Cómo ejecutarlo

~~~bash
pip install -r requirements.txt
python comparativa.py
~~~

Genera comparativa_resultados.csv y comparativa_metodos.png en la misma carpeta.

## Archivos

| Archivo | Contenido |
|---|---|
| comparativa.py | Corre ambos métodos sobre los 5 registros y compara |
| utility.py | Filtrado FFT, Hilbert, entropía espectral, detección de picos y lectura de .mat |
| shannon_probabilistico.py | Entropía de Shannon probabilística |
| *.mat | Registros del dataset CWRU (12 kHz, lado de accionamiento) |
| comparativa_resultados.csv, comparativa_metodos.png | Resultados generados |

## Referencias

- Smith, W. A., & Randall, R. B. (2015). Rolling element bearing diagnostics using the Case Western Reserve University data: A benchmark study. *Mechanical Systems and Signal Processing*, 64–65, 100–131.
- Case Western Reserve University Bearing Data Center.

**Tecnologías:** Python · NumPy · pandas · Matplotlib · procesamiento de señales · FFT · transformada de Hilbert · entropía de Shannon
