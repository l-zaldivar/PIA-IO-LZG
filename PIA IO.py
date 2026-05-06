#Leonardo Zaldivar Gonzalez 2177663
#PIA  Investigacion de Operaciones
#Tema 22: Juego de Suma Cero  Ciberseguridad (Defensores vs. Atacantes)
#Empresa ficticia: AeroNova S.A. de C.V.
#Facultad de Ciencias Fisico Matematicas



# ## 1. Importacion de librerias


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pulp import *



# ## 2. Definicion de la matriz de pagos
# 
# Los valores representan el **daño evitado en millones de pesos MXN** para AeroNova.
# - Valores **positivos**: la defensa fue efectiva, se evito daño.
# - Valores **negativos**: el ataque tuvo exito y genero perdida neta.
# 
# **Anclas del modelo:**
# - Impacto maximo potencial: $280M MXN (escalado desde caso Delta Airlines 2024, factor 2.83%)
# - Perdida neta maxima posible: -$80M MXN (costos de respuesta + multas INAI + daño reputacional)
# 
# | | A1 Ransomware | A2 Phishing | A3 DDoS |
# |---|---|---|---|
# | **D1 Firewall** | +98 | -42 | +148 |
# | **D2 Antiphishing** | -32 | +196 | +42 |
# | **D3 Cifrado/Backup** | +196 | +70 | -65 |


# Estrategias del defensor (AeroNova)
estrategias_defensor = [
    'D1: Firewall Perimetral',
    'D2: Antiphishing + Capacitacion',
    'D3: Cifrado + Backup'
]

# Estrategias del atacante (SkyBreak)
estrategias_atacante = [
    'A1: Ransomware',
    'A2: Spear Phishing',
    'A3: DDoS'
]

# Matriz de pagos (millones de pesos MXN)
# Filas = defensor, Columnas = atacante
M = np.array([
    [ 98, -42, 148],   # D1: Firewall
    [-32, 196,  42],   # D2: Antiphishing
    [196,  70, -65]    # D3: Cifrado/Backup
], dtype=float)

# Mostrar matriz como DataFrame
df_matriz = pd.DataFrame(
    M,
    index=estrategias_defensor,
    columns=estrategias_atacante
)

print('=' * 60)
print('MATRIZ DE PAGOS AeroNova vs SkyBreak')
print('(Daño evitado en millones de pesos MXN)')
print('=' * 60)
print(df_matriz.to_string())
print('=' * 60)


# ---
# ## 3. Verificacion de punto de silla
# 
# Se comprueba si existe una solucion en **estrategias puras** mediante el criterio **maximin = minimax**.
# 
# - **Maximin (defensor):** para cada fila se toma el minimo, luego se maximiza.
# - **Minimax (atacante):** para cada columna se toma el maximo, luego se minimiza.
# - Si ambos son iguales → existe punto de silla → solucion en estrategias puras.


# Minimos por fila (peor caso del defensor en cada estrategia)
min_por_fila = M.min(axis=1)

# Maximos por columna (peor caso del atacante en cada estrategia)
max_por_col = M.max(axis=0)

# Maximin: el defensor elige la fila cuyo minimo es mayor
maximin = min_por_fila.max()
fila_maximin = min_por_fila.argmax()

# Minimax: el atacante elige la columna cuyo maximo es menor
minimax = max_por_col.min()
col_minimax = max_por_col.argmin()

print('=' * 60)
print('ANALISIS DE PUNTO DE SILLA')
print('=' * 60)
print('\nMinimos por fila (peor escenario del defensor):')
for i, val in enumerate(min_por_fila):
    marca = ' <-- maximin' if i == fila_maximin else ''
    print(f'  {estrategias_defensor[i]}: {val:.0f}M MXN{marca}')

print('\nMaximos por columna (peor escenario del atacante):')
for j, val in enumerate(max_por_col):
    marca = ' <-- minimax' if j == col_minimax else ''
    print(f'  {estrategias_atacante[j]}: {val:.0f}M MXN{marca}')

print(f'\nMaximin (defensor) = {maximin:.0f}M MXN')
print(f'Minimax (atacante)  = {minimax:.0f}M MXN')

if maximin == minimax:
    print('\nRESULTADO: Existe punto de silla. Solucion en estrategias puras.')
    print(f'Estrategia optima defensor: {estrategias_defensor[fila_maximin]}')
    print(f'Estrategia optima atacante: {estrategias_atacante[col_minimax]}')
    print(f'Valor del juego: {maximin:.0f}M MXN')
else:
    print('\nRESULTADO: NO existe punto de silla.')
    print('Se requiere calcular estrategias mixtas mediante Programacion Lineal.')
print('=' * 60)


# ---
# ## 4. Solucion mediante Programacion Lineal (PuLP)
# 
# Al no existir punto de silla, se plantea el juego como un **Problema de Programacion Lineal**.
# 
# **Problema del defensor (maximizar V):**
# 

n = len(estrategias_defensor)  # numero de estrategias del defensor
m_cols = len(estrategias_atacante)  # numero de estrategias del atacante

# -------------------------------------------------------
# PROBLEMA DEL DEFENSOR (maximizar V)
# -------------------------------------------------------
prob_defensor = LpProblem('AeroNova_Defensor', LpMaximize)

# Variables: probabilidades p1, p2, p3 y valor del juego V
p = [LpVariable(f'p{i+1}', lowBound=0) for i in range(n)]
V = LpVariable('V', lowBound=None)

# Funcion objetivo: maximizar V
prob_defensor += V

# Restricciones: pago esperado >= V para cada estrategia del atacante
for j in range(m_cols):
    prob_defensor += lpSum(M[i][j] * p[i] for i in range(n)) >= V

# Las probabilidades deben sumar 1
prob_defensor += lpSum(p) == 1

# Resolver (silencioso)
prob_defensor.solve(PULP_CBC_CMD(msg=0))

# Extraer resultados
probs_defensor = [value(pi) for pi in p]
valor_juego = value(V)

print('=' * 60)
print('SOLUCION ESTRATEGIAS MIXTAS DEL DEFENSOR (AeroNova)')
print('=' * 60)
print(f'Estado del solver: {LpStatus[prob_defensor.status]}\n')
for i, (estrategia, prob) in enumerate(zip(estrategias_defensor, probs_defensor)):
    presupuesto = prob * 4200  # presupuesto total: $4,200M MXN
    print(f'  {estrategia}')
    print(f'    Probabilidad optima: {prob:.4f} ({prob*100:.1f}%)')
    print(f'    Presupuesto asignado: ${presupuesto:.0f}M MXN\n')
print(f'Valor del juego V = {valor_juego:.2f}M MXN')
print(f'(Daño esperado garantizado independientemente del atacante)')
print('=' * 60)


# -------------------------------------------------------
# PROBLEMA DEL ATACANTE (minimizar V)  Problema dual
# -------------------------------------------------------
prob_atacante = LpProblem('SkyBreak_Atacante', LpMinimize)

# Variables: probabilidades q1, q2, q3 y valor del juego W
q = [LpVariable(f'q{j+1}', lowBound=0) for j in range(m_cols)]
W = LpVariable('W', lowBound=None)

# Funcion objetivo: minimizar W
prob_atacante += W

# Restricciones: pago esperado <= W para cada estrategia del defensor
for i in range(n):
    prob_atacante += lpSum(M[i][j] * q[j] for j in range(m_cols)) <= W

# Las probabilidades deben sumar 1
prob_atacante += lpSum(q) == 1

# Resolver
prob_atacante.solve(PULP_CBC_CMD(msg=0))

probs_atacante = [value(qj) for qj in q]

print('=' * 60)
print('SOLUCION ESTRATEGIAS MIXTAS DEL ATACANTE (SkyBreak)')
print('=' * 60)
print(f'Estado del solver: {LpStatus[prob_atacante.status]}\n')
for j, (estrategia, prob) in enumerate(zip(estrategias_atacante, probs_atacante)):
    print(f'  {estrategia}: {prob:.4f} ({prob*100:.1f}%)')
print(f'\nValor del juego W = {value(W):.2f}M MXN')
print('(Confirma dualidad: V ~ W)')
print('=' * 60)


# ---
# ## 5. Verificacion: pagos esperados por estrategia del atacante
# 
# Con las probabilidades optimas del defensor, el pago esperado debe ser **igual a V** para cualquier estrategia del atacante. Esto confirma que el atacante es indiferente entre sus opciones.


print('=' * 60)
print('VERIFICACION PAGO ESPERADO POR ESTRATEGIA DEL ATACANTE')
print('=' * 60)
for j, ataque in enumerate(estrategias_atacante):
    pago = sum(M[i][j] * probs_defensor[i] for i in range(n))
    diferencia = abs(pago - valor_juego)
    print(f'  {ataque}: {pago:.2f}M MXN  (diferencia con V: {diferencia:.4f})')
print(f'\n  Valor del juego V = {valor_juego:.2f}M MXN')
print('\n  Todos los pagos esperados convergen a V.')
print('  El atacante es completamente indiferente entre sus estrategias.')
print('=' * 60)



# ## 6. Visualizaciones

fig, ax3 = plt.subplots(figsize=(6, 5))
fig.suptitle('AeroNova  Analisis de Ciberseguridad: Juego de Suma Cero', 
             fontsize=14, fontweight='bold', y=1.02)

im = ax3.imshow(M, cmap='RdYlGn', aspect='auto',
                vmin=-100, vmax=200)

ax3.set_xticks(range(m_cols))
ax3.set_yticks(range(n))
ax3.set_xticklabels(['Ransomware', 'Phishing', 'DDoS'], fontsize=9)
ax3.set_yticklabels(['Firewall', 'Antiphishing', 'Cifrado/\nBackup'], fontsize=9)

ax3.set_title('Mapa de calor  Matriz de pagos\n(M MXN, verde=favorable, rojo=desfavorable)', fontsize=10)

for i in range(n):
    for j in range(m_cols):
        color_texto = 'white' if abs(M[i, j]) > 120 else 'black'
        ax3.text(j, i, f'{M[i, j]:.0f}M',
                 ha='center', va='center', fontsize=11,
                 fontweight='bold', color=color_texto)

plt.colorbar(im, ax=ax3, label='M MXN')
plt.tight_layout()
plt.show()









