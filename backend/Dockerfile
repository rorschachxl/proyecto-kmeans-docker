# Usamos una imagen ligera de Python
FROM python:3.9-slim

# Directorio de trabajo dentro del contenedor
WORKDIR /app

# Copiar requerimientos e instalarlos
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiar el código
COPY . .

# Comando para encender el servidor (Uvicorn)
# host 0.0.0.0 permite conexiones externas
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]