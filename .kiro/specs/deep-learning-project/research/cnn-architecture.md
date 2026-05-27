# Research: Arquitecturas CNN para VAE en MNIST

## Implementaciones de referencia analizadas

### 1. TensorFlow oficial — CVAE Tutorial (canónico)

URL: https://www.tensorflow.org/tutorials/generative/cvae

**Encoder**:
```
Input(28, 28, 1)
Conv2D(filters=32, kernel=3, strides=2, activation='relu')  → (14, 14, 32)
Conv2D(filters=64, kernel=3, strides=2, activation='relu')  → (7, 7, 64)
Flatten()                                                    → (3136,)
Dense(2 * latent_dim)  # produces mu and logvar concatenated
```

**Decoder**:
```
Input(latent_dim,)
Dense(7*7*32, activation='relu')                                            → (1568,)
Reshape((7, 7, 32))
Conv2DTranspose(64, k=3, s=2, padding='same', activation='relu')            → (14, 14, 64)
Conv2DTranspose(32, k=3, s=2, padding='same', activation='relu')            → (28, 28, 32)
Conv2DTranspose(1, k=3, s=1, padding='same')  # logits, sigmoid externa     → (28, 28, 1)
```

**Hallazgos clave**:
- **2 capas Conv** son suficientes para MNIST 28×28
- **No usa BatchNorm**: cita explícita: *"it's common practice to avoid using batch normalization when training VAEs, since the additional stochasticity due to using mini-batches may aggravate instability on top of the stochasticity from sampling"*
- Filtros 32→64 (encoder), 32→64→32→1 (decoder)
- Output del decoder son logits; sigmoid se aplica al evaluar

### 2. PyImageSearch VAE — Fashion-MNIST 32×32

URL: https://pyimagesearch.com/2023/10/02/a-deep-dive-into-variational-autoencoders-with-pytorch/

**Encoder**:
```
Conv2d(1, 32, 3, stride=2, padding=1)  + ReLU
Conv2d(32, 64, 3, stride=2, padding=1) + ReLU
Conv2d(64, 128, 3, stride=2, padding=1) + ReLU  # capa extra (porque trabajan con 32×32)
Flatten
Linear(128*4*4, embedding_dim)  # mu
Linear(128*4*4, embedding_dim)  # logvar (separados)
```

**Decoder**: simétrico con `ConvTranspose2d` y `output_padding=1`.

**Hallazgos**:
- Trabajan con Fashion-MNIST paddeado a 32×32 → necesitan 3 capas conv
- Usan capas `mu` y `logvar` separadas (no concatenadas) — mismo enfoque que el paper original VAE

## Comparación con la propuesta inicial

| Característica | Propuesta inicial design.md | TF CVAE (canónico) | Decisión final |
|----------------|----------------------------|---------------------|----------------|
| Capas Conv encoder | 2 (32, 64) | 2 (32, 64) | **2 (32, 64)** ✓ |
| Capa Linear extra encoder | Sí (256 hidden) | No (directo a mu/logvar) | **No** (canónico) |
| Capa Linear extra decoder | Sí (256 hidden) | No | **No** |
| Total parámetros (Nz=20) | ~1.66M | ~229K | **~229K** |
| Salidas mu/logvar | Lineales separadas | Concatenadas | **Lineales separadas** (más legible, mismo conteo) |
| BatchNorm | No | No (recomendado) | **No** ✓ |
| Activación output | sigmoid | logits + sigmoid externa | **sigmoid integrada** |

## Arquitectura final adoptada

**Encoder**:
```
x: (B, 1, 28, 28)
→ Conv2d(1, 32, k=3, s=2, p=1) + ReLU   → (B, 32, 14, 14)
→ Conv2d(32, 64, k=3, s=2, p=1) + ReLU  → (B, 64, 7, 7)
→ flatten                                → (B, 3136)
→ branch:
    μ:      Linear(3136, Nz)             → (B, Nz)
    log σ²: Linear(3136, Nz)             → (B, Nz)
```

**Decoder**:
```
z: (B, Nz)
→ Linear(Nz, 3136) + ReLU                                       → (B, 3136)
→ reshape                                                        → (B, 64, 7, 7)
→ ConvTranspose2d(64, 32, k=3, s=2, p=1, op=1) + ReLU            → (B, 32, 14, 14)
→ ConvTranspose2d(32, 1,  k=3, s=2, p=1, op=1) + sigmoid         → (B, 1, 28, 28)
```

### Conteo de parámetros (Nz=20)

| Capa | Cálculo | Parámetros |
|------|---------|------------|
| `enc_conv1` (1→32, 3×3) | 1·32·3·3 + 32 | 320 |
| `enc_conv2` (32→64, 3×3) | 32·64·3·3 + 64 | 18,496 |
| `enc_mu` (3136→20) | 3136·20 + 20 | 62,740 |
| `enc_logvar` (3136→20) | 3136·20 + 20 | 62,740 |
| `dec_fc` (20→3136) | 20·3136 + 3136 | 65,856 |
| `dec_deconv1` (64→32, 3×3) | 64·32·3·3 + 32 | 18,464 |
| `dec_deconv2` (32→1, 3×3) | 32·1·3·3 + 1 | 289 |
| **Total** | | **228,905** |

### Conteo de parámetros (Nz=2)

| Capa | Parámetros |
|------|------------|
| `enc_conv1` | 320 |
| `enc_conv2` | 18,496 |
| `enc_mu` | 6,274 |
| `enc_logvar` | 6,274 |
| `dec_fc` | 9,408 |
| `dec_deconv1` | 18,464 |
| `dec_deconv2` | 289 |
| **Total** | **59,525** |

## Por qué esta arquitectura es preferible

1. **Reproducibilidad de la literatura**: Muy cercana al CVAE canónico de TensorFlow, que es la implementación de referencia más citada.
2. **Eficiencia**: ~229K parámetros vs ~1.66M de la propuesta inicial. Entrenamiento más rápido en M4 con MPS, menos riesgo de overfitting.
3. **Estructura espacial preservada**: 2 capas conv son suficientes para MNIST sin perder información (28→14→7 mantiene información espacial relevante).
4. **Comparación más justa con MLP**: 229K (CNN) vs 815K (MLP fiel al paper) muestra que la mejora arquitectónica de CNN puede ser **más eficiente en parámetros** además de explorar la dimensión espacial — eso es un resultado interesante para el análisis crítico.
5. **No BatchNorm**: best practice documentado para VAEs (TF tutorial). La estocasticidad del muestreo + BN puede inestabilizar el entrenamiento.

## Decisiones técnicas adicionales

- **`output_padding=1`** en `ConvTranspose2d` con stride=2: necesario para que 7→14 y 14→28 sean exactos (sin esto, 7→13 y 13→25 con stride=2).
- **`padding='same'` (TF) vs `padding=1` (PyTorch)**: equivalentes para kernel=3, ambos preservan tamaño cuando stride=1 o lo dividen exactamente cuando stride=2.
- **ReLU vs LeakyReLU**: ReLU estándar funciona bien para MNIST. LeakyReLU sería para datasets más complejos.
- **Inicialización de pesos**: usar PyTorch default (Kaiming/He uniform para Conv y Linear). El paper VAE original usa N(0, 0.01); esto se documenta como diferencia #4.

## Referencias

- TensorFlow CVAE Tutorial: https://www.tensorflow.org/tutorials/generative/cvae
- PyImageSearch VAE: https://pyimagesearch.com/2023/10/02/a-deep-dive-into-variational-autoencoders-with-pytorch/
- Hunter Heidenreich (2024): Modern PyTorch VAEs Implementation Guide
- Kingma & Welling (2013): Auto-Encoding Variational Bayes (paper original)
