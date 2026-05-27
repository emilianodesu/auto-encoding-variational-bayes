# Rough Idea

## Contexto
Proyecto Final del curso de Aprendizaje Profundo, Licenciatura en Ciencia de Datos (Junio 2026).

## Artículo Seleccionado
**4B) Kingma, D. P., & Welling, M. (2013). Auto-Encoding Variational Bayes.**
- Categoría: Modelos Generativos
- URL: https://arxiv.org/abs/1312.6114v11

## Objetivo
Implementar fielmente el Variational Autoencoder (VAE) propuesto en el paper usando PyTorch. El proyecto debe demostrar comprensión profunda de la arquitectura, el truco de reparametrización, y la función de pérdida (ELBO = Reconstruction Loss + KL Divergence).

## Entregables Requeridos (según rúbrica)
1. **Preprocesamiento y Tubería de Datos (10 pts)**: Dataset/DataLoader robusto, sin data leakage
2. **Implementación Arquitectónica en PyTorch (20 pts)**: Topología fiel al paper, print(model), desglose de parámetros por capa, justificación de cada componente
3. **Ciclo de Entrenamiento y Validación (15 pts)**: Loss function (ELBO), optimizador, validación, guardado de mejores pesos
4. **Fase de Inferencia y Métricas (15 pts)**: model.eval(), torch.no_grad(), métricas apropiadas para modelo generativo
5. **Diagnóstico Visual (15 pts)**: Curvas train/val loss, norma L2 de gradientes por capa
6. **Análisis Crítico y Conclusiones (25 pts)**: Responder 8 preguntas de reproducibilidad, proponer mejoras arquitectónicas

## Consideraciones Específicas del VAE
- Dataset: MNIST o similar (usado en el paper original)
- Métricas: Para modelos generativos no aplican Precision/Recall/F1 directamente — se usan reconstruction loss, KL divergence, y calidad visual de muestras generadas
- Visualizaciones adicionales posibles: muestras generadas, interpolación en espacio latente, reconstrucciones
- El paper usa MLP (fully connected), no CNN — decisión a tomar si extender a convolucional

## Framework
PyTorch (obligatorio según instrucciones del curso)
