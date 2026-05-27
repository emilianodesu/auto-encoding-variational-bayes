# Research: Hiperparámetros, FID Score y Early Stopping para VAE-MNIST

## 1. Hiperparámetros de Adam para VAE en MNIST

### Hallazgos de implementaciones de referencia:

| Fuente | Learning Rate | Batch Size | Hidden Units | Épocas |
|--------|--------------|------------|--------------|--------|
| Paper original (Adagrad) | {0.01, 0.02, 0.1} | M=100 | 500 | ~1667 equiv. |
| Modern PyTorch VAE (Heidenreich) | AdamW | 128 | 512 | 150 |
| PyTorch oficial (examples) | 1e-3 | 128 | 400 | 10-50 |
| Implementaciones comunes | 1e-3 a 3e-4 | 64-128 | 400-500 | 50-100 |

### Recomendación para nuestro proyecto:
- **Learning rate**: `1e-3` (default de Adam, funciona bien para VAE-MNIST)
- **Batch size**: `128` (buen balance entre velocidad y estabilidad en M4)
- **Hidden units**: `500` (fiel al paper)
- **Weight decay**: `0` (el paper no usa regularización explícita, el KL ya regulariza)
- **L=1** (samples por datapoint, como el paper: "L=1 as long as M was large enough")

### KL Annealing (Warmup)
Técnica moderna para evitar posterior collapse:
- Empezar con β=0 e incrementar linealmente a β=1 durante las primeras N épocas
- Recomendación: warmup de 10-20 épocas
- El paper original NO usa KL annealing, pero es una mejora conocida
- **Decisión**: Implementar como opción configurable, reportar diferencia en análisis

## 2. FID Score para MNIST (28×28 grayscale)

### Problema
FID usa InceptionV3 que espera imágenes RGB de 299×299. MNIST es 28×28 grayscale (1 canal).

### Solución estándar
1. **Resize**: Escalar de 28×28 a 299×299 (bilinear interpolation)
2. **Convertir a RGB**: Replicar el canal grayscale 3 veces (grayscale → RGB)
3. **Usar pytorch-fid** (`pip install pytorch-fid`) o `torchmetrics.image.fid`

### Implementación práctica:
```python
# Opción 1: pytorch-fid (CLI)
# Guardar imágenes reales y generadas en carpetas separadas
# python -m pytorch_fid path/real path/generated

# Opción 2: torchmetrics (programático, recomendado para notebook)
from torchmetrics.image.fid import FrechetInceptionDistance
fid = FrechetInceptionDistance(feature=2048)
# Imágenes deben ser uint8, shape (N, 3, 299, 299) o se redimensionan internamente
```

### Consideraciones:
- FID requiere mínimo ~2048 imágenes por dataset para ser estadísticamente significativo
- Para MNIST, valores típicos de FID con VAE MLP: **~50-150** (vs GANs que logran ~10-30)
- FID no fue diseñado para imágenes tan pequeñas, pero es el estándar de facto
- **Alternativa**: También podemos reportar reconstruction MSE como métrica complementaria

### Librería recomendada:
- `torchmetrics` — ya incluye FID con manejo automático de resize
- `pip install torchmetrics[image]`

## 3. Early Stopping

### Best practices para VAE:
- **Métrica a monitorear**: Validation ELBO (total loss = reconstruction + KL)
- **Patience**: 10-20 épocas (para VAE, la convergencia puede ser lenta y no monótona)
- **Min delta**: 0.1-1.0 (cambios menores a esto se consideran no-mejora)
- **Max épocas**: 200 (safety cap)
- **Restaurar mejores pesos**: Sí, siempre

### Recomendación:
```python
patience = 15
min_delta = 0.5  # en escala de ELBO (~100-150 para MNIST)
max_epochs = 200
```

### Nota importante:
El KL divergence puede oscilar durante entrenamiento (especialmente con KL annealing). Monitorear el ELBO total es más estable que monitorear componentes individuales.

## 4. Loss Scaling (Importante)

Del research de Heidenreich:
- **Reconstruction loss**: `sum` over features, `mean` over batch
- **KL loss**: `sum` over latent dims, `mean` over batch
- NO usar `reduction='mean'` en BCE (dividiría por 784 pixels, haciendo el KL dominante)
- El paper original usa esta misma convención (sum over dims, average over batch)

## 5. Parametrización de σ

| Método | Pros | Contras |
|--------|------|---------|
| Log-variance (paper original) | Fiel al paper, numéricamente estable para log | Puede explotar si logvar → ∞ |
| Softplus | Gradientes acotados, más estable | Ligeramente diferente al paper |

**Decisión**: Usar log-variance como el paper (encoder produce μ y log(σ²)), mencionar softplus como alternativa en análisis.

## Referencias
- Kingma & Welling (2013). Auto-Encoding Variational Bayes. arXiv:1312.6114
- Heidenreich (2024). Modern PyTorch VAEs: A Detailed Implementation Guide
- mseitzer/pytorch-fid: https://github.com/mseitzer/pytorch-fid
- torchmetrics FID: https://lightning.ai/docs/torchmetrics/stable/image/frechet_inception_distance.html
