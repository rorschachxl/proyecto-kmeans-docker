from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np

app = FastAPI()
class KMeans:
    def __init__(self, n_clusters=3, max_iter=100):
        self.n_clusters = n_clusters # Si el usuario define la cantidad de clusters se guardan aqui
        self.max_iter = max_iter # Guarda el numero de iteraciones maximas en este caso 100
        self.centroids = None # Esta variable guarda las coordenas de los hospitales o centroides
    
    def fit(self, X):
        # Paso 1: Inicialización aleatoria de centroides
        indices_aleatorios = np.random.choice(X.shape[0], self.n_clusters, replace=False) # Como al principio no sabameos donde poner los hospitales se eligen aleatoriamente
        self.centroids = X[indices_aleatorios] 
        
        for i in range(self.max_iter): # Este ciclo es de prueba y error hasta que quede perfecto o hasta que llegue a las 100 iteraciones
            # Paso 2: Asignación de clusters
            labels = self._asignar_clusters(X, self.centroids) # Aqui se asignan los vecindarios a los hospitales mas cercanos en una lista de etiquetas
            
            centroides_antiguos = self.centroids.copy() # Se guarda una copia de los centroides antiguos para comparar despues
            
            # Paso 3: Actualización de centroides
            self.centroids = self._actualizar_centroides(X, labels) # Aqui se actualizan las posiciones de los hospitales al promedio de sus vecindarios asignados
            
            # Paso 4: Convergencia
            if np.all(centroides_antiguos == self.centroids): # Aqui se compara si los centroides o hospiatles se movieron, si se movieron se repite el ciclo si no se movieron se detiene
                break
                
        return self.centroids, labels

    def _asignar_clusters(self, X, centroids):
        # Distancia Euclidiana manual
        distancias = np.sqrt(((X - centroids[:, np.newaxis])**2).sum(axis=2))
        return np.argmin(distancias, axis=0)
    
    def _actualizar_centroides(self, X, labels):
        nuevos_centroides = np.zeros((self.n_clusters, X.shape[1])) # Crea una matriz de ceros para guardar los nuevos centroides
        for k in range(self.n_clusters): # Iteramos sobre cada hospital para calcular su nueva posicion
            vecindarios_en_k = X[labels == k] # Crea una lista de Verdadero/Falso. "True" si la casa pertenece al hospital k , "False" si no.
            if len(vecindarios_en_k) > 0:
                nuevos_centroides[k] = vecindarios_en_k.mean(axis=0) # Calcula el promedio de las coordenadas de las casas asignadas al hospital k
            else:
                nuevos_centroides[k] = self.centroids[k] # Si no hay casas asignadas, el hospital no se mueve
        return nuevos_centroides

    def calcular_wcms(self, X, labels): # Suma de cuadrados dentro del cluster, si el wcms es bajo significa que las casas estan cerca de sus hospitales sino es alto
        wcms = 0
        for k in range(self.n_clusters): # Analizamos cada hospital
            puntos_k = X[labels == k] # Selecciona las casas asignadas al hospital k
            if len(puntos_k) > 0: # Verificamos que el hospital tenga pacientes. Si está vacío, no suma error.
                wcms += np.sum((puntos_k - self.centroids[k])**2) # Calculamos la diferencia de posición (distancia X e Y) entre cada casa y su hospital, sumamos esas diferencias al cuadrado
        return wcms
    
class InputData(BaseModel):
    X: list       # Lista de listas [[x1, y1], [x2, y2]...]
    n_clusters: int
    max_iter: int = 100


@app.post("/train")
def train_model(data: InputData):
    # 1. Convertir lista de Python a Numpy Array
    X_np = np.array(data.X)
    
    # 2. Instanciar y entrenar
    modelo = KMeans(n_clusters=data.n_clusters, max_iter=data.max_iter)
    centroides, etiquetas = modelo.fit(X_np)
    wcms = modelo.calcular_wcms(X_np, etiquetas)
    
    # 3. Devolver resultados (Convertir Numpy a Listas para JSON)
    return {
        "centroids": centroides.tolist(),
        "labels": etiquetas.tolist(),
        "wcms": wcms
    }