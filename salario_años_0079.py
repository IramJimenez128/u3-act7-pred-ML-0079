# =====================================================
# EJEMPLO: Predicción de SALARIO a partir de AÑOS DE EXPERIENCIA
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================
# Iram Jimenez NC = 0079
# 1️⃣ IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2️⃣ CREAR LOS DATOS (simulamos 30 empleados)
# Años de experiencia (entre 0 y 15 años)
np.random.seed(42)  # Para que los resultados sean siempre iguales
experiencia = np.random.uniform(0, 15, 30)

# Salarios generados con una fórmula + ruido realista (en miles o unidades monetarias)
# Fórmula base: salario ≈ 25000 + 3500 * años_experiencia
salarios = 25000 + 3500 * experiencia + np.random.normal(0, 3000, 30)

# Crear tabla (DataFrame)
datos = pd.DataFrame({
    'Anos_Experiencia': experiencia,
    'Salario': salarios
})

print("📊 Primeros 5 datos:")
print(datos.head())

# 3️⃣ SEPARAR EN "ENTRENAMIENTO" Y "PRUEBA"
# X = entrada (años de experiencia), y = salida (salario)
X = datos[['Anos_Experiencia']]   # debe ser matriz (con doble corchete)
y = datos['Salario']              # vector

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# test_size=0.2 → 80% para entrenar, 20% para probar

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)   # ¡Aquí el modelo "aprende"!

# 5️⃣ HACER PREDICCIONES
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR EL MODELO
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 Error cuadrático medio (MSE): {mse:.2f}")
print(f"📈 R² (qué tan bien ajusta, 1 es perfecto): {r2:.3f}")
print(f"📐 Fórmula aprendida: Salario = {modelo.intercept_:.2f} + {modelo.coef_[0]:.2f} * Años_Experiencia")

# 7️⃣ PREDECIR UN CASO NUEVO
nueva_experiencia = pd.DataFrame({'Anos_Experiencia': [5.0]})
salario_predicho = modelo.predict(nueva_experiencia)
print(f"\n💼 Para una persona con 5 años de experiencia, el salario predicho es: ${salario_predicho[0]:,.2f}")

# 8️⃣ VISUALIZAR RESULTADOS
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Puntos de entrenamiento (azul) y prueba (rojo)
sns.scatterplot(x=X_train['Anos_Experiencia'], y=y_train,
                color='blue', s=80, label='Entrenamiento')
sns.scatterplot(x=X_test['Anos_Experiencia'], y=y_test,
                color='red', s=80, label='Prueba', marker='X')

# Línea de regresión 
x_linea = pd.DataFrame({'Anos_Experiencia': np.linspace(0, 15, 100)})
y_linea = modelo.predict(x_linea)
plt.plot(x_linea['Anos_Experiencia'], y_linea, color='green', linewidth=2, label='Línea del modelo')

# Punto de la predicción nueva
plt.scatter(5.0, salario_predicho, color='orange',
            s=150, marker='*', zorder=5, label='Nueva predicción (5 años)')

plt.title('Predicción de Salario a partir de Años de Experiencia Iram Jimenez NC = 0079', fontsize=14, fontweight='bold')
plt.xlabel('Años de experiencia')
plt.ylabel('Salario ($)')
plt.legend()
plt.tight_layout()
plt.show()
print("Iram Jimenez NC = 0079")