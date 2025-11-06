from django.urls import path
from . import views

urlpatterns = [
    path('', views.dashboard, name='dashboard'),
    path('train/', views.train_model, name='train_model'),
    path('charts/', views.get_chart_data, name='charts'),
]