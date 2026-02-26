import numpy as np
import pandas as pd

###############################################
#           creacion de dataframe             #
#           conversion de datos               #
###############################################
np.random.seed(42)
n = 500

promedio_previo = np.random.normal(75,10,n)
horas_estudio = np.random.normal(8,3,n)
asistencia = np.random.normal(54,3,n)
tareas = np.random.randint(4,11,n)

docente = np.random.choice(["lucio","zamora","rodolfo"],n)
docente_A = (docente=="lucio").astype(int)
docente_B = (docente=="zamora").astype(int)
docente_C = (docente=="rodolfo").astype(int)


calificacion_final= (
0.4*promedio_previo +
1.5*horas_estudio + 
0.3*asistencia +
2.0*tareas+
3*docente_A +
-2*docente_B + 
2*docente_C +
np.random.normal(0,5,n)
)


data = pd.DataFrame({
    "promedio_previo":promedio_previo,
    "horas_estudio": horas_estudio,
    "asistencias": asistencia,
    "tareas": tareas,
    "docente_A":docente_A,
    "docente_B": docente_B,
    "docente_C": docente_C,
    "calificacion_final": calificacion_final
})

print(data)




#regresion lineal

X = data.drop(columns=["calificacion_final"]).values
Y = data["calificacion_final"].values.reshape(-1,1)


#normalizacion
X = (X-X.mean(axis=0)) / X.std(axis = 0);

n_estudiantes, n_variables = X.shape

W = np.zeros((n_variables,1)) 
b = 0
rango_aprendizaje = 0.01
generaciones = 2000

for generacion in range(generaciones):
    y_pred = X@W + b
    error = y_pred - Y
    dW = (2/n_estudiantes)*X.T@error
    db = (2/n_estudiantes)*np.sum(error)

    W -= rango_aprendizaje*dW
    b -= rango_aprendizaje*db 

    if generacion%100 == 0:
        perdida = np.mean(error**2)
        print(f"generacion {generacion}:, perdida: {perdida}")

