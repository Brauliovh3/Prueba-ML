from django.db import models
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import pickle
import os

class MLModel(models.Model):
    name = models.CharField(max_length=100)
    created_at = models.DateTimeField(auto_now_add=True)
    accuracy = models.FloatField(null=True, blank=True)
    model_file = models.CharField(max_length=200, null=True, blank=True)
    
    def train_model(self, data_path):
        # Cargar datos
        df = pd.read_csv(data_path)
        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]
        
        # Dividir datos
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Entrenar modelo
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        # Evaluar
        y_pred = model.predict(X_test)
        self.accuracy = r2_score(y_test, y_pred)
        
        # Guardar modelo
        model_path = f'models/{self.name}_model.pkl'
        os.makedirs('models', exist_ok=True)
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        self.model_file = model_path
        self.save()
        
        return {
            'accuracy': self.accuracy,
            'mse': mean_squared_error(y_test, y_pred),
            'predictions': y_pred.tolist(),
            'actual': y_test.tolist()
        }