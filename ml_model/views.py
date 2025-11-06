from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Backend sin GUI
import matplotlib.pyplot as plt
import plotly.graph_objs as go
import plotly.offline as pyo
from .models import MLModel
import io
import base64
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import numpy as np
import os

def create_sample_data():
    """Crear dataset de ejemplo genérico"""
    np.random.seed(42)
    data = []
    
    # Clase A
    for _ in range(50):
        data.append([
            np.random.normal(5.0, 0.3),
            np.random.normal(3.4, 0.3),
            np.random.normal(1.5, 0.2),
            np.random.normal(0.2, 0.1),
            'Clase_A'
        ])
    
    # Clase B
    for _ in range(50):
        data.append([
            np.random.normal(6.0, 0.4),
            np.random.normal(2.8, 0.3),
            np.random.normal(4.3, 0.4),
            np.random.normal(1.3, 0.2),
            'Clase_B'
        ])
    
    # Clase C
    for _ in range(50):
        data.append([
            np.random.normal(6.5, 0.5),
            np.random.normal(3.0, 0.3),
            np.random.normal(5.5, 0.5),
            np.random.normal(2.0, 0.3),
            'Clase_C'
        ])
    
    df = pd.DataFrame(data, columns=['caracteristica_1', 'caracteristica_2', 'caracteristica_3', 'caracteristica_4', 'categoria'])
    return df

def process_data(df):
    """Procesar datos para clasificación"""
    df = df.dropna()
    
    if df.empty:
        raise ValueError("Dataset vacío después de limpiar")
    
    X = df.iloc[:, :-1].copy()
    y = df.iloc[:, -1].copy()
    
    # Codificar variables categóricas en X
    encoders = {}
    for col in X.columns:
        if X[col].dtype == 'object':
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            encoders[col] = le
    
    # Codificar target
    target_encoder = LabelEncoder()
    y_encoded = target_encoder.fit_transform(y.astype(str))
    
    return X, y_encoded, encoders, target_encoder, list(target_encoder.classes_)

def train_models(X, y):
    """Entrenar múltiples modelos de clasificación"""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    models = {
        'Regresión Logística': LogisticRegression(random_state=42, max_iter=1000),
        'Bosque Aleatorio': RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    results = {}
    predictions = {}
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        results[name] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'train_accuracy': model.score(X_train, y_train),
            'test_accuracy': model.score(X_test, y_test)
        }
        predictions[name] = {'y_test': y_test, 'y_pred': y_pred}
    
    return results, predictions, X_test, y_test

def dashboard(request):
    return render(request, 'ml_model/dashboard.html')

@csrf_exempt
def train_model(request):
    if request.method == 'POST':
        try:
            if 'csv_file' in request.FILES:
                csv_file = request.FILES['csv_file']
                model_name = request.POST.get('name', 'modelo_cargado')
                
                file_path = f'uploads/{csv_file.name}'
                os.makedirs('uploads', exist_ok=True)
                
                with open(file_path, 'wb+') as destination:
                    for chunk in csv_file.chunks():
                        destination.write(chunk)
                
                if file_path.endswith('.xlsx'):
                    df = pd.read_excel(file_path)
                else:
                    df = pd.read_csv(file_path)
                os.remove(file_path)
                
            else:
                data = json.loads(request.body)
                model_name = data.get('name', 'datos_ejemplo')
                df = create_sample_data()
            
            # Procesar datos
            X, y, encoders, target_encoder, class_names = process_data(df)
            
            # Entrenar modelos
            model_results, predictions, X_test, y_test = train_models(X, y)
            
            # Guardar datos en sesión para gráficas
            request.session['current_data'] = df.to_dict('records')
            
            # Preparar respuesta
            results = {
                'models': model_results,
                'data_info': {
                    'shape': df.shape,
                    'features': list(X.columns),
                    'classes': class_names,
                    'categorical_features': list(encoders.keys()),
                    'total_samples': len(df)
                },
                'sample_data': df.head(10).to_dict('records')
            }
            
            return JsonResponse(results)
            
        except Exception as e:
            return JsonResponse({'error': str(e)})
    
    return JsonResponse({'error': 'Método no permitido'})

def get_chart_data(request):
    """Generar gráficas con los datos cargados"""
    try:
        # Obtener datos de la sesión o crear ejemplo
        df_data = request.session.get('current_data')
        if df_data:
            df = pd.DataFrame(df_data)
        else:
            df = create_sample_data()
        
        X, y, _, target_encoder, class_names = process_data(df)
        
        plt.style.use('default')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Gráfica 1: Distribución de clases
        target_col = df.columns[-1]
        class_counts = df[target_col].value_counts()
        axes[0,0].pie(class_counts.values, labels=class_counts.index, autopct='%1.1f%%', 
                     colors=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8'])
        axes[0,0].set_title(f'Distribución de {target_col.replace("_", " ").title()}\nTotal: {len(df)} muestras', 
                           fontsize=14, fontweight='bold')
        
        # Gráfica 2: Scatter plot primeras dos columnas
        col1, col2 = df.columns[0], df.columns[1]
        
        for i, class_name in enumerate(class_names):
            class_data = df[df[target_col] == class_name]
            if len(class_data) > 0:
                axes[0,1].scatter(class_data[col1], class_data[col2], 
                                label=f'{class_name} ({len(class_data)})', alpha=0.7, s=60)
        
        axes[0,1].set_xlabel(col1.replace('_', ' ').title())
        axes[0,1].set_ylabel(col2.replace('_', ' ').title())
        axes[0,1].set_title(f'{col1.replace("_", " ").title()} vs {col2.replace("_", " ").title()}', fontsize=14, fontweight='bold')
        axes[0,1].legend()
        axes[0,1].grid(True, alpha=0.3)
        
        # Gráfica 3: Scatter plot siguientes dos columnas (si existen)
        if len(df.columns) >= 4:
            col3, col4 = df.columns[2], df.columns[3]
            for i, class_name in enumerate(class_names):
                class_data = df[df[target_col] == class_name]
                if len(class_data) > 0:
                    axes[1,0].scatter(class_data[col3], class_data[col4], 
                                    label=f'{class_name} ({len(class_data)})', alpha=0.7, s=60)
            
            axes[1,0].set_xlabel(col3.replace('_', ' ').title())
            axes[1,0].set_ylabel(col4.replace('_', ' ').title())
            axes[1,0].set_title(f'{col3.replace("_", " ").title()} vs {col4.replace("_", " ").title()}', fontsize=14, fontweight='bold')
            axes[1,0].legend()
            axes[1,0].grid(True, alpha=0.3)
        else:
            axes[1,0].text(0.5, 0.5, 'Necesita al menos 4 columnas\npara esta visualización', 
                          ha='center', va='center', transform=axes[1,0].transAxes)
        
        # Gráfica 4: Boxplot de todas las columnas numéricas
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            box_data = [df[col] for col in numeric_cols]
            axes[1,1].boxplot(box_data, labels=[col.replace('_', ' ').title() for col in numeric_cols])
            axes[1,1].set_title('Distribución de Características Numéricas', fontsize=14, fontweight='bold')
            axes[1,1].grid(True, alpha=0.3)
            axes[1,1].tick_params(axis='x', rotation=45)
        else:
            axes[1,1].text(0.5, 0.5, 'No hay columnas\nnuméricas suficientes', 
                          ha='center', va='center', transform=axes[1,1].transAxes)
        
        plt.tight_layout()
        
        # Convertir a base64
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
        buffer.seek(0)
        image_png = buffer.getvalue()
        buffer.close()
        plt.close()
        graphic = base64.b64encode(image_png).decode('utf-8')
        
        # Gráfica interactiva Plotly 3D
        fig = go.Figure()
        
        # Obtener columnas numéricas (excluyendo la última que es target)
        all_cols = df.columns.tolist()
        target_col = all_cols[-1]
        feature_cols = all_cols[:-1]
        
        # Filtrar solo columnas numéricas
        numeric_features = []
        for col in feature_cols:
            if pd.api.types.is_numeric_dtype(df[col]):
                numeric_features.append(col)
        
        if len(numeric_features) >= 3:
            x_col, y_col, z_col = numeric_features[0], numeric_features[1], numeric_features[2]
            
            # Colores RGB vibrantes
            rgb_colors = [
                'rgb(255, 99, 132)',   # Rosa
                'rgb(54, 162, 235)',   # Azul
                'rgb(255, 205, 86)',   # Amarillo
                'rgb(75, 192, 192)',   # Verde agua
                'rgb(153, 102, 255)',  # Púrpura
                'rgb(255, 159, 64)',   # Naranja
                'rgb(199, 199, 199)',  # Gris
                'rgb(83, 102, 255)',   # Azul índigo
                'rgb(255, 99, 255)',   # Magenta
                'rgb(99, 255, 132)'    # Verde lima
            ]
            
            for i, class_name in enumerate(class_names):
                class_data = df[df[target_col] == class_name]
                if len(class_data) > 0:
                    fig.add_trace(go.Scatter3d(
                        x=class_data[x_col].values,
                        y=class_data[y_col].values,
                        z=class_data[z_col].values,
                        mode='markers',
                        name=f'{class_name} ({len(class_data)})',
                        marker=dict(
                            size=10,
                            color=rgb_colors[i % len(rgb_colors)],
                            opacity=0.8,
                            line=dict(width=1, color='white')
                        ),
                        hovertemplate=f'<b>{class_name}</b><br>' +
                                    f'{x_col.replace("_", " ").title()}: %{{x:.2f}}<br>' +
                                    f'{y_col.replace("_", " ").title()}: %{{y:.2f}}<br>' +
                                    f'{z_col.replace("_", " ").title()}: %{{z:.2f}}<extra></extra>'
                    ))
            
            # Detectar tipo de dataset para título dinámico
            dataset_name = "Dataset"
            target_lower = target_col.lower()
            if 'species' in target_lower or 'especie' in target_lower:
                dataset_name = "Especies"
            elif 'class' in target_lower or 'clase' in target_lower:
                dataset_name = "Clasificación"
            elif 'type' in target_lower or 'tipo' in target_lower:
                dataset_name = "Tipos"
            elif 'category' in target_lower or 'categoria' in target_lower:
                dataset_name = "Categorías"
            
            fig.update_layout(
                title={
                    'text': f'Análisis 3D Interactivo - {dataset_name}<br><sub>Total: {len(df)} muestras | {len(class_names)} clases</sub>',
                    'x': 0.5,
                    'xanchor': 'center',
                    'font': {'size': 18, 'color': '#2c3e50'}
                },
                scene=dict(
                    xaxis_title=x_col.replace('_', ' ').title(),
                    yaxis_title=y_col.replace('_', ' ').title(),
                    zaxis_title=z_col.replace('_', ' ').title(),
                    bgcolor='rgba(240,240,240,0.1)',
                    xaxis=dict(gridcolor='rgba(0,0,0,0.1)'),
                    yaxis=dict(gridcolor='rgba(0,0,0,0.1)'),
                    zaxis=dict(gridcolor='rgba(0,0,0,0.1)')
                ),
                height=650,
                font=dict(size=12),
                legend=dict(
                    yanchor="top",
                    y=0.99,
                    xanchor="left",
                    x=0.01,
                    bgcolor="rgba(255,255,255,0.8)",
                    bordercolor="rgba(0,0,0,0.2)",
                    borderwidth=1
                ),
                margin=dict(l=0, r=0, b=0, t=80)
            )
        else:
            # Mensaje cuando no hay suficientes columnas numéricas
            fig.add_annotation(
                text=f"⚠️ Visualización 3D no disponible<br><br>Se necesitan al menos 3 columnas numéricas<br>Columnas numéricas encontradas: {len(numeric_features)}",
                xref="paper", yref="paper",
                x=0.5, y=0.5, xanchor='center', yanchor='middle',
                showarrow=False, 
                font=dict(size=16, color='#e74c3c'),
                bgcolor="rgba(255,255,255,0.8)",
                bordercolor="#e74c3c",
                borderwidth=2
            )
            fig.update_layout(
                height=400,
                title="Visualización 3D - Datos Insuficientes"
            )
        
        try:
            plotly_div = pyo.plot(fig, output_type='div', include_plotlyjs=False)
        except Exception as plot_error:
            plotly_div = f'<div style="color: red; padding: 20px;">Error generando gráfica 3D: {str(plot_error)}</div>'
        
        return JsonResponse({
            'matplotlib_chart': graphic,
            'plotly_chart': plotly_div
        })
        
    except Exception as e:
        return JsonResponse({'error': str(e)})