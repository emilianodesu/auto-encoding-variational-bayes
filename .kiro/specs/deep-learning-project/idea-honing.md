# Idea Honing — VAE (Auto-Encoding Variational Bayes)

## Q1: ¿Qué dataset quieres usar para el proyecto?
El paper original usa MNIST (dígitos escritos a mano, imágenes 28x28 binarias) y Frey Face (rostros continuos). MNIST es la opción más directa para reproducir fielmente los resultados del paper. ¿Quieres usar MNIST, o prefieres otro dataset (ej. Fashion-MNIST, CelebA, CIFAR-10)?
**A:** MNIST

## Q2: ¿Quieres implementar la arquitectura exacta del paper (MLP con una sola hidden layer) o prefieres usar una versión convolucional (CNN) que es más moderna?
El paper usa MLPs simples: encoder y decoder con una hidden layer de 500 unidades. Una CNN daría mejores reconstrucciones visualmente, pero se alejaría de la reproducción fiel del paper. Podrías hacer ambas (MLP fiel + CNN como mejora propuesta en el análisis crítico).
**A:** MLP fiel + CNN como mejora propuesta

## Q3: ¿Qué dimensionalidad del espacio latente quieres usar?
El paper experimenta con Nz = 2, 3, 5, 10, 20 y 200. Con Nz=2 puedes hacer visualizaciones bonitas del manifold latente (como la Figura 4 del paper). Una opción sería entrenar con Nz=20 (buen balance) y adicionalmente con Nz=2 para las visualizaciones. ¿Qué prefieres?
**A:** 2 y 20

## Q4: ¿Qué métricas de evaluación quieres reportar?
Para un modelo generativo como el VAE, las métricas clásicas de clasificación (Precision/Recall/F1) no aplican directamente. Las métricas naturales son:
- **ELBO** (variational lower bound) — la métrica principal del paper
- **Reconstruction loss** (BCE para Bernoulli decoder)
- **KL divergence** (regularización del espacio latente)
- **Calidad visual** de muestras generadas e interpolaciones

La rúbrica pide "métricas de desempeño detalladas". ¿Quieres limitarte a las métricas del paper (ELBO, reconstruction, KL) o agregar alguna adicional como FID score para calidad generativa?
**A:** Usar las métricas del paper + FID score

## Q5: ¿Qué visualizaciones quieres incluir además de las obligatorias (curvas train/val loss y norma L2 de gradientes)?
Opciones naturales para un VAE:
1. **Reconstrucciones** — input original vs reconstrucción (obligatorio para demostrar que funciona)
2. **Muestras generadas** — samplear z ~ N(0,I) y decodificar (como Figura 5 del paper)
3. **Manifold latente 2D** — grid en el espacio latente decodificado (como Figura 4 del paper, con Nz=2)
4. **Interpolación** — transición suave entre dos dígitos en el espacio latente
5. **t-SNE/scatter del espacio latente** — colorear por clase para ver separación

¿Cuáles quieres incluir?
**A:** Todas (1, 2, 3, 4, 5)

## Q6: ¿Qué restricciones de cómputo tienes?
Esto afecta decisiones como número de épocas, batch size, y si vale la pena experimentar con múltiples configuraciones. ¿Tienes acceso a GPU (local o cloud como Colab/Kaggle)? ¿Hay un límite de tiempo para entrenamiento?
**A:** Mac Pro M4, 16GB de RAM (usaremos MPS como device de PyTorch)

## Q7: ¿Cuál es el formato de entrega del proyecto?
¿Es un Jupyter Notebook, un script .py, un reporte PDF, o una combinación? ¿Hay fecha límite específica?
**A:** Jupyter Notebook

## Q8: ¿Quieres usar el optimizador exacto del paper (Adagrad con learning rates de {0.01, 0.02, 0.1}) o prefieres Adam que es el estándar moderno para VAEs?
El paper usa Adagrad. Adam (publicado por el mismo Kingma en 2014, un año después) es más estable y converge mejor en la práctica. Usar Adam podría ser una de las "diferencias en la implementación" que discutas en el análisis crítico.
**A:** Adam

## Q9: ¿Quieres incluir reproducibilidad explícita (fijar seeds para torch, numpy, random) y logging con alguna herramienta (ej. TensorBoard, Weights & Biases) o solo guardar métricas en listas de Python?
La rúbrica menciona "control sobre la semilla de aleatoriedad para mitigar la crisis de reproducibilidad" como criterio de excelencia en el análisis crítico.
**A:** Fijar seeds en 42 y logs en TensorBoard

## Q10: Para el decoder del MLP, el paper usa Bernoulli (eq. 11) para datos binarios como MNIST. ¿Quieres binarizar MNIST (threshold > 0.5) como hace el paper, o usar los valores continuos [0,1] con BCE loss sin binarizar?
Binarizar es más fiel al paper (el modelo asume datos binarios). Sin binarizar es más común en implementaciones modernas y da reconstrucciones más suaves visualmente.
**A:** Usar valores continuos [0,1] con BCE loss sin binarizar

## Q11: ¿Cuántas épocas de entrenamiento quieres usar?
El paper no especifica épocas directamente, sino "training samples evaluated" (hasta ~10^8, que con 60K imágenes de MNIST serían ~1667 épocas). En la práctica, con Adam y MNIST, un VAE MLP converge bien en 50-100 épocas. ¿Quieres usar un número fijo (ej. 50, 100) o implementar early stopping basado en validation loss?
**A:** Early stopping basado en validation loss

## Q12: ¿Cómo quieres dividir los datos?
MNIST viene con train (60K) y test (10K) predefinidos. Para validación necesitas separar una porción del train. Opciones:
- 50K train / 10K val / 10K test (estándar)
- 55K train / 5K val / 10K test

¿Cuál prefieres?
**A:** 50K train / 10K val / 10K test (estándar)

## Q13: ¿Quieres implementar KL Annealing (warmup) como parte del entrenamiento base, o solo como experimento adicional para el análisis crítico?
El research mostró que es una técnica moderna para evitar posterior collapse. Opciones:
- **Incluirlo en el modelo principal** (warmup 10-20 épocas, β de 0→1)
- **Solo como experimento comparativo** (entrenar con y sin, comparar en análisis)
**A:** Incluir en el modelo principal

## Q14: ¿Quieres que el notebook esté en español o inglés?
Esto aplica a los comentarios, markdown cells explicativas, y títulos de gráficas.
**A:** Comentarios, markdown cells y títulos de gráficas en español. Código y nombres de variables en inglés.

## Q15: ¿El sistema debe permitir comportamiento determinístico durante training (no solo eval)?
Tres modos: training estocástico (necesario para reparametrization trick), eval para reconstrucción (z=μ), eval para generación (z~N(0,I)). La pregunta es si agregar un flag de debug que fuerce ε=0 incluso en training.
**A:** Comportamiento estándar siguiendo la convención de PyTorch — el modo `train()/eval()` solo afecta capas como Dropout/BatchNorm, no el sampling. El control del sampling se hace mediante un parámetro explícito `sample: bool = True` en `forward()`: con `sample=True` se aplica el reparametrization trick (z = μ + σ·ε), con `sample=False` se fija z = μ. No hay flag oculto que altere el comportamiento de training. Las reconstrucciones determinísticas usan `sample=False`; el cálculo de métricas (ELBO/Loss) usa `sample=True` para ser consistente con el estimador de Monte Carlo del paper (eq. 7). Implementado idéntico en MLP_Model y CNN_Model para consistencia entre arquitecturas.
## Research completado

Se investigaron los puntos pendientes. Ver `research/hyperparameters-and-metrics.md` para detalles completos.

**Resumen de hallazgos clave:**
- **Adam lr=1e-3**, batch_size=128, hidden=500 (estándar para VAE-MNIST)
- **FID score**: Usar `torchmetrics` con resize automático a 299×299 RGB. Valores esperados ~50-150 para VAE MLP
- **Early stopping**: patience=15, min_delta=0.5, max_epochs=200, monitorear ELBO total
- **Loss scaling**: sum over features, mean over batch (NO usar reduction='mean' en BCE)
- **KL annealing**: Implementar como mejora opcional (warmup 10-20 épocas)
- **Parametrización σ**: Log-variance como el paper

---

# Refinamiento de decisiones (post-análisis paper + rúbrica)

Tras revisar las decisiones contra el paper original (Kingma & Welling 2013, especialmente Apéndice C) y la rúbrica de `ProyectoFinal.pdf`, se detectaron 5 inconsistencias que se resuelven a continuación. Estas decisiones **complementan o sobrescriben** las respuestas anteriores donde se indica.

## R1: Justificación explícita de métricas (refina Q4)

La rúbrica IV ("Excelente, 15 pts") menciona literalmente *"Precision, Recall, F1-Score y Accuracy"*, pero usa el conector "por ejemplo", lo que permite métricas apropiadas al tipo de problema. Para evitar ambigüedad ante el evaluador, se incluirá en el notebook una **tabla de mapeo justificada** que demuestre por qué las métricas clásicas de clasificación no aplican y cuáles las sustituyen.

| Métrica de rúbrica | Razón de no aplicabilidad al VAE | Métrica equivalente |
|---|---|---|
| Accuracy | Requiere etiquetas discretas; VAE genera distribuciones | ELBO (lower bound) |
| Precision / Recall | Requieren clases positivas/negativas; el output es una imagen reconstruida | Reconstruction BCE por píxel (interpretable como precisión pixel-wise) |
| F1-Score | Promedio armónico de P/R, no aplicable | KL Divergence (mide qué tan cerca está q(z\|x) del prior) |
| (métrica global de calidad) | — | FID Score (calidad perceptual de muestras generadas) |

Esta tabla irá tanto en el notebook (sección de métricas) como en el análisis crítico, justificando matemáticamente la sustitución.

## R2: BCE con valores continuos como desviación declarada (refina Q10)

El paper define el decoder como **Bernoulli MLP** (eq. 11, Apéndice C.1), que asume formalmente $x_i \in \{0,1\}$. Usar BCE con valores continuos en $[0,1]$ es una práctica estándar moderna, pero **no es lo que el paper hace**.

**Decisión:** Mantener BCE con valores continuos (Q10), pero declararlo explícitamente como **diferencia 1 con el paper** en el análisis crítico (responde pregunta III). Justificación a documentar:
- Reconstrucciones más suaves visualmente
- Práctica estándar en implementaciones modernas (PyTorch examples, todas las referencias modernas)
- Equivale a usar BCE como proxy de log-likelihood (no es densidad estricta de Bernoulli)

## R3: KL Annealing como ablation A/B, no en modelo principal (refina Q13)

El paper original **no usa KL annealing** (esa técnica viene de Bowman et al. 2016, ~3 años después). Incluirlo "en el modelo principal" significaría que el modelo entrenado no es fiel al paper, lo que contradice el objetivo de reproducción y la pregunta I del análisis crítico.

**Decisión revisada:** Implementar como **ablation A/B**, no como parte del modelo principal:
- **Run A (fiel al paper):** VAE-MLP **sin** KL annealing (β=1 desde época 0)
- **Run B (mejora propuesta):** VAE-MLP **con** KL annealing (β: 0→1 lineal en 10 épocas)

Comparación reportada en el análisis crítico como una de las "mejoras justificadas" (rúbrica VI pide "cambios justificados en la arquitectura para mejorar el desempeño").

## R4: Plan de entrenamientos dimensionado (refina Q3)

Con las decisiones consolidadas, el set de runs queda explícito:

| Run | Arquitectura | Nz | KL Annealing | Propósito |
|-----|--------------|----|----|-----------|
| A1 | MLP (fiel al paper) | 20 | No | Reproducción principal, métricas + FID |
| A2 | MLP (fiel al paper) | 2 | No | Visualización del manifold latente (Figura 4) |
| B1 | MLP + KL annealing | 20 | Sí | Ablation: ¿annealing mejora ELBO/FID? |
| C1 | CNN (mejora propuesta) | 20 | No | Mejora arquitectónica (rúbrica VI) |
| C2 | CNN (mejora propuesta) | 2 | No | Manifold con CNN (comparación visual) |

**Total: 5 entrenamientos.** Con early stopping (patience=15, max=200 épocas), Adam lr=1e-3, batch=128 y MPS en M4, se estima un costo total razonable (cada run típicamente converge en 30-80 épocas para MNIST). Si el tiempo aprieta, B1 y C2 son los primeros candidatos a recortar.

## R5: Resultados esperados — diferencias con el paper (refina Q11)

El paper reporta ELBO en función de "training samples evaluated" (hasta 10⁸ ≈ 1667 épocas equivalentes). Con early stopping pararemos en 30-80 épocas, por lo que **se anticipan ELBO finales peores que los del paper**.

**Decisión:** Anticipar esto en el análisis crítico (responde pregunta V: "¿Existen diferencias en los resultados obtenidos?"). Argumentos a documentar:
- Adam converge más rápido pero a un mínimo distinto al de Adagrad+1667 épocas
- Early stopping prioriza generalización sobre optimización exhaustiva del ELBO de train
- Comparación cualitativa (manifold, muestras, FID) puede ser cercana al paper aunque ELBO numérico difiera

## R6: Tabla consolidada de diferencias con el paper

Esta tabla irá en el análisis crítico (responde directamente preguntas III, IV, V):

| # | Componente | Paper | Nuestra implementación | Justificación |
|---|------------|-------|------------------------|---------------|
| 1 | Optimizador | Adagrad, lr ∈ {0.01, 0.02, 0.1} | Adam, lr=1e-3 | Adam (Kingma 2014) es estándar moderno y más estable |
| 2 | Decoder loss | Bernoulli (datos binarios) | BCE con valores continuos [0,1] | Reconstrucciones más suaves, práctica moderna |
| 3 | Iteraciones | ~10⁸ samples evaluated (~1667 épocas) | Early stopping (patience=15, max=200) | Evita overfitting, eficiencia computacional |
| 4 | Inicialización | N(0, 0.01) | PyTorch default (Kaiming/Xavier) | Inicialización moderna, mejor para ReLU |
| 5 | KL annealing (Run B) | No usa | Ablation con β: 0→1 lineal en 10 épocas | Mitiga posterior collapse (Bowman 2016) |
| 6 | Arquitectura (Run C) | MLP 1 hidden layer 500u | CNN (encoder/decoder convolucional) | Mejora propuesta para preservar estructura espacial |
| 7 | Activación oculta | tanh (eq. 11, 12) | A confirmar en design (probablemente ReLU) | ReLU evita saturación de gradientes |
| 8 | Hardware | Intel Xeon CPU | Apple M4 (MPS) | Recursos disponibles |

**Nota sobre la activación (#7):** El paper usa explícitamente `tanh` (ver eq. 11 y 12 del Apéndice C). Esta es una decisión a confirmar en la fase de design — `tanh` es fiel pero ReLU es estándar moderno. Recomendación: usar `tanh` en la arquitectura fiel (Run A) y ReLU en la CNN (Run C).

## R7: Decisiones consolidadas (resumen final)

| Tema | Decisión final |
|------|----------------|
| Dataset | MNIST, split 50K/10K/10K |
| Arquitectura principal | MLP fiel al paper: 784 → 500 (tanh) → (μ, log σ²) y simétrico para decoder |
| Arquitectura mejora | CNN (Run C) — diseño exacto a definir en design.md |
| Dimensión latente | Nz=20 para métricas, Nz=2 para visualización del manifold |
| Optimizador | Adam, lr=1e-3, weight_decay=0 |
| Loss | ELBO = BCE(sum, mean batch) + KL(sum, mean batch); L=1 sample por datapoint |
| Activación oculta (MLP fiel) | tanh (fiel al paper, eq. 11/12) |
| Decoder output | Sigmoid (Bernoulli MLP), BCE con [0,1] continuo |
| Reparametrización | μ + σ·ε, ε ~ N(0,I); encoder produce log σ² |
| KL annealing | A/B (Run A sin, Run B con) |
| Early stopping | patience=15, min_delta=0.5, max_epochs=200, monitorea val ELBO |
| Reproducibilidad | seed=42 en torch, numpy, random + torch.use_deterministic_algorithms |
| Logging | TensorBoard + listas Python (curvas + gradientes L2) |
| Métricas | ELBO, Recon BCE, KL, FID (torchmetrics, ≥2048 muestras) |
| Visualizaciones | Reconstrucciones, muestras, manifold 2D, interpolación, t-SNE |
| Plan de runs | 5 runs total (A1, A2, B1, C1, C2) |
| Hardware | Apple M4, MPS device |
| Formato | Jupyter Notebook |
| Idioma | Markdown/comentarios/títulos en español; código en inglés |
