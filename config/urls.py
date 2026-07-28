"""URL configuration for the Day 21 MNIST Digit Classifier (multi-page)."""
from django.contrib import admin
from django.urls import path

from net import views

urlpatterns = [
    path('', views.overview, name='overview'),
    path('architecture/', views.architecture, name='architecture'),
    path('training/', views.training, name='training'),
    path('playground/', views.playground, name='playground'),
    path('api/predict/', views.predict_api, name='predict'),
    path('admin/', admin.site.urls),
]
