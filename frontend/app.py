import streamlit as st
import requests
import numpy as np
import matplotlib.pyplot as plt

# 1. CONFIGURACIÓN DE LA PÁGINA
st.set_page_config(page_title="K-Means Microservicios", layout="wide")
st.title("🏥 Optimización de Hospitales ")

# 2. SIDEBAR (Configuración)
st.sidebar.header("⚙️ Configuración")
M = st.sidebar.slider("Tamaño del Plano", 50, 500, 100)
N = st.sidebar.slider("Cantidad de Vecindarios", 50, 1000, 200)
seed = st.sidebar.number_input("Semilla", value=42)
k_value = st.sidebar.slider("Hospitales (K)", 1, 15, 4)

# Generar datos visuales
np.random.seed(seed)
X = np.random.rand(N, 2) * M

# URL del Backend (nombre del servicio en docker-compose)
BACKEND_URL = "http://backend:8000/train"

# 3. CREACIÓN DE PESTAÑAS
tab1, tab2, tab3 = st.tabs([" Ejecución del Modelo","Metodo del codo", " Explicación del Código "])

# --- PESTAÑA 1: SIMULACIÓN (Llamada a la API) ---
with tab1:
    if st.button(" Calcular K-Means "):
        with st.spinner("Conectando con el contenedor Backend"):
            try:
                # A. Preparar datos para enviar
                payload = {
                    "X": X.tolist(),
                    "n_clusters": k_value,
                    "max_iter": 100
                }
                
                # B. Llamada HTTP al Backend
                response = requests.post(BACKEND_URL, json=payload)
                
                if response.status_code == 200:
                    data = response.json()
                    
                    # C. Recuperar resultados
                    centroides = np.array(data["centroids"])
                    etiquetas = np.array(data["labels"])
                    wcms = data["wcms"]
                    
                    # D. Graficar
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        fig, ax = plt.subplots(figsize=(8, 6))
                        # Vecindarios
                        ax.scatter(X[:, 0], X[:, 1], c=etiquetas, s=30, cmap='viridis', alpha=0.6, label='Vecindarios')
                        # Hospitales
                        ax.scatter(centroides[:, 0], centroides[:, 1], c='red', s=200, marker='X', edgecolor='black', label='Hospitales')
                        ax.legend()
                        ax.set_title(f"Mapa Optimizado (Inercia: {wcms:.2f})")
                        ax.grid(True, linestyle='--', alpha=0.3)
                        st.pyplot(fig)
                        
                    with col2:
                        st.success("¡Procesado Exitosamente!")
                        st.info(f"Cálculo realizado por el servicio Backend.")
                        st.metric("Métrica WCMS", f"{wcms:.2f}")
                else:
                    st.error(f"Error del servidor: {response.status_code}")
                    
            except requests.exceptions.ConnectionError:
                st.error(" Error de Conexión: No se encuentra el contenedor 'backend'. ¿Ejecutaste docker-compose up?")

# --- PESTAÑA 2: MÉTODO DEL CODO ---
with tab2:
    st.header("Determinación de la cantidad óptima de Hospitales")
    st.markdown("""
    El Método del Codo ejecuta el algoritmo K-Means múltiples veces (de 1 a 10 hospitales) 
    para encontrar el balance entre costo y beneficio.
    """)
    
    if st.button("Calcular Curva del Codo"):
        with st.spinner("El Backend está procesando 10 escenarios diferentes..."):
            inercias = []
            rango_k = range(1, 11)
            errores = False
            
            # Barra de progreso visual
            progreso = st.progress(0)
            
            for i, k in enumerate(rango_k):
                # 1. Preparamos la petición para k hospitales
                payload = {
                    "X": X.tolist(),
                    "n_clusters": k,
                    "max_iter": 100
                }
                
                try:
                    # 2. Llamamos al Backend repetidamente
                    response = requests.post(BACKEND_URL, json=payload)
                    
                    if response.status_code == 200:
                        data = response.json()
                        # Guardamos solo el valor WCMS (Inercia)
                        inercias.append(data["wcms"])
                    else:
                        st.error(f"Error en K={k}")
                        errores = True
                        break
                except:
                    st.error("No se pudo conectar con el Backend.")
                    errores = True
                    break
                
                # Actualizar barra
                progreso.progress((i + 1) / len(rango_k))
            
            if not errores:
                # 3. Graficar la Curva
                st.success("¡Cálculo completado!")
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.plot(rango_k, inercias, 'bo-', linewidth=2, markersize=8)
                ax.set_title('Método del Codo')
                ax.set_xlabel('Cantidad de Hospitales (K)')
                ax.set_ylabel('Inercia (Error WCMS)')
                ax.grid(True)
                st.pyplot(fig)
                st.info("El punto donde la curva se aplana . Ese es el K ideal.")

# --- PESTAÑA 3: EXPLICACIÓN (Texto Estático) ---
with tab3:
    # --- SECCIÓN 1: INIT ---
    st.subheader("1. Configuración Inicial (El Constructor)")
    st.markdown("Aquí definimos los 'planos' del modelo antes de empezar.")
    st.code("""
def __init__(self, n_clusters=3, max_iter=100):
    self.n_clusters = n_clusters # Si el usuario define la cantidad de clusters se guardan aqui 
    self.max_iter = max_iter     # Guarda el numero de iteraciones maximas, freno de seguridad 
    self.centroids = None        # Esta variable guarda las coordenadas de los hospitales empieza vacía
    """, language='python')

    st.divider()

    # --- SECCIÓN 2: FIT ---
    st.subheader("2. El Motor del Aprendizaje ")
    st.markdown("""
    Esta es la función principal. Ejecuta un ciclo de asignar y actualizar repetidamente 
    hasta que los hospitales encuentran su lugar óptimo.
    """)
    st.code("""
def fit(self, X):
    # Paso 1: Inicialización aleatoria
    # Como al principio no sabemos donde poner los hospitales se eligen aleatoriamente
    indices_aleatorios = np.random.choice(X.shape[0], self.n_clusters, replace=False) 
    self.centroids = X[indices_aleatorios] 
    
    # Este ciclo es de prueba y error hasta que quede perfecto o llegue al límite
    for i in range(self.max_iter): 
        
        # Paso 2: Asignación (Clusterización)
        # Aqui se asignan los vecindarios a los hospitales mas cercanos
        labels = self._asignar_clusters(X, self.centroids) 
        
        # Se guarda una copia de los centroides antiguos para comparar despues
        centroides_antiguos = self.centroids.copy() 
        
        # Paso 3: Actualización 
        # Los hospitales se mueven al promedio de sus vecindarios asignados
        self.centroids = self._actualizar_centroides(X, labels) 
        
        # Paso 4: Convergencia
        # Si los hospitales no se movieron, terminamos el ciclo (break)
        if np.all(centroides_antiguos == self.centroids): 
            break
            
    return self.centroids, labels
    """, language='python')

    st.divider()

    # --- SECCIÓN 3: MATEMÁTICAS ---
    st.subheader("3. Las Matemáticas Internas")
    st.markdown("Aquí es donde reemplazamos las librerías por cálculo puro gracias a numpy.")

    col_a, col_b = st.columns(2)
    
    with col_a:
        st.markdown("**A. Cálculo de Distancia **")
        st.info("Usamos vectorización para medir distancias sin bucles lentos.")
        st.code("""
def _asignar_clusters(self, X, centroids):
    # Distancia Euclidiana manual 
    # Crea una matriz de distancias de todos contra todos
    distancias = np.sqrt(((X - centroids[:, np.newaxis])**2).sum(axis=2))
    
    # Retorna el índice del hospital más cercano para cada casa
    return np.argmin(distancias, axis=0)
        """, language='python')

    with col_b:
        st.markdown("**B. Reubicación de Hospitales**")
        st.info("El nuevo centro es el promedio aritmético de las coordenadas.")
        st.code("""
def _actualizar_centroides(self, X, labels):
    # Matriz de ceros para los nuevos centros
    nuevos_centroides = np.zeros((self.n_clusters, X.shape[1])) 
    
    for k in range(self.n_clusters): 
        # Filtramos las casas del hospital 'k'
        vecindarios_en_k = X[labels == k] 
        
        if len(vecindarios_en_k) > 0:
            # El hospital se mueve al promedio de sus casas
            nuevos_centroides[k] = vecindarios_en_k.mean(axis=0) 
        else:
            # Si no tiene pacientes se queda quieto
            nuevos_centroides[k] = self.centroids[k] 
            
    return nuevos_centroides
        """, language='python')

    st.divider()

    # --- SECCIÓN 4: METRICA ---
    st.subheader("4. Métrica de Eficacia (WCMS)")
    st.markdown("""
    Esta función calcula la suma de errores al cuadrado para saber qué tan bien ubicados están los hospitales.
    **Es vital para el Método del Codo.**
    """)
    st.code("""
def calcular_wcms(self, X, labels): 
    # WCMS: Within-Cluster Sum of Squares o suma de cuadrados dentro del cluster, si el wcms es bajo significa que las casas estan cerca de sus hospitales sino es alto
    wcms = 0
    for k in range(self.n_clusters): 
        # Selecciona las casas asignadas al hospital k
        puntos_k = X[labels == k] 
        
        if len(puntos_k) > 0: 
            # Sumamos la distancia al cuadrado de cada casa a su hospital
            wcms += np.sum((puntos_k - self.centroids[k])**2) 
            
    return wcms
    """, language='python')