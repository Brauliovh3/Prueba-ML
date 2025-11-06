# 🤖 Clasificador ML Universal

Dashboard de Machine Learning para entrenar modelos de clasificación con cualquier dataset CSV/Excel.

## 🚀 Características

- **Subida de archivos**: Soporta CSV y Excel
- **Modelos múltiples**: Regresión Logística y Bosque Aleatorio
- **Visualizaciones**: Gráficas automáticas con matplotlib
- **Interfaz moderna**: Dashboard responsive con gradientes
- **Procesamiento automático**: Maneja datos categóricos automáticamente

## 📋 Requisitos

```bash
Django==5.2.8
pandas
numpy
scikit-learn
matplotlib
plotly
openpyxl
```

## 🛠️ Instalación

1. Clona el repositorio:
```bash
git clone https://github.com/Brauliovh3/Prueba-ML.git
cd Prueba-ML
```

2. Crea entorno virtual:
```bash
python -m venv ml_env
ml_env\Scripts\activate  # Windows
```

3. Instala dependencias:
```bash
pip install -r requirements.txt
```

4. Ejecuta migraciones:
```bash
python manage.py migrate
```

5. Inicia el servidor:
```bash
python manage.py runserver
```

6. Ve a: `http://127.0.0.1:8000`

## 📊 Uso

1. **Subir CSV/Excel**: Carga tu dataset (última columna debe ser el target)
2. **Entrenar modelos**: Se entrenan automáticamente 2 modelos
3. **Ver resultados**: Métricas de precisión y gráficas
4. **Analizar**: Visualizaciones automáticas del dataset

## 🏗️ Estructura

```
ml_dashboard/
├── ml_model/           # App principal
│   ├── models.py       # Modelos Django
│   ├── views.py        # Lógica ML
│   ├── urls.py         # URLs
│   └── templates/      # HTML
├── requirements.txt    # Dependencias
└── manage.py          # Django manager
```

## 📈 Modelos Soportados

- **Regresión Logística**: Modelo lineal rápido
- **Bosque Aleatorio**: Ensemble más robusto

## 🎨 Visualizaciones

- Distribución de clases (pie chart)
- Scatter plots de características
- Boxplots de distribuciones
- Análisis automático del dataset

## 📄 Licencia

© 2024 By BVH3 INDUSTRIES - Todos los derechos reservados