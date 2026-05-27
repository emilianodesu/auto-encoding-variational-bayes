# Requirements Document

## Introduction

Este documento define los requisitos para el Proyecto Final del curso de Aprendizaje Profundo. El sistema implementa el Variational Autoencoder (VAE) propuesto por Kingma & Welling (2013) "Auto-Encoding Variational Bayes" en PyTorch, entrenado sobre MNIST. La entrega es un único Jupyter Notebook que cubre el pipeline de datos, dos arquitecturas (MLP fiel al paper y CNN como mejora propuesta), entrenamiento con validación y early stopping, inferencia con métricas, diagnósticos visuales, análisis crítico y reproducibilidad. Los requisitos están atados explícitamente a las seis áreas de la rúbrica de `ProyectoFinal.pdf` (100 pts) y codifican las decisiones consolidadas en la sección R7 de `idea-honing.md`.

Los identificadores de sistema, nombres de variables y código aparecen en inglés; los textos explicativos, comentarios y títulos de figuras del entregable irán en español (decisión Q14). El plan de cinco entrenamientos (Run A1, A2, B1, C1, C2) y las ocho diferencias declaradas con el paper (tabla R6) son parte central de los requisitos.

## Glossary

- **MNIST**: Dataset de dígitos escritos a mano con 60.000 imágenes de entrenamiento y 10.000 de prueba, cada una de 28×28 píxeles en escala de grises con valores normalizados a [0,1].
- **Data_Pipeline**: Módulo del notebook responsable de descargar MNIST, dividirlo en conjuntos de entrenamiento/validación/prueba y exponerlos vía DataLoader de PyTorch.
- **MLP_Model**: Implementación del VAE con encoder y decoder de tipo Multi-Layer Perceptron, fiel al paper (eqs. 11 y 12 del Apéndice C).
- **CNN_Model**: Implementación del VAE con encoder y decoder convolucionales, propuesta como mejora arquitectónica.
- **VAE_Model**: Término genérico que cubre tanto MLP_Model como CNN_Model.
- **Encoder**: Red que mapea una imagen de entrada x a los parámetros (μ, log σ²) de la distribución variacional q(z|x).
- **Decoder**: Red que mapea una muestra latente z a una reconstrucción x̂ con activación sigmoide en la salida.
- **Reparametrization_Trick**: Operación z = μ + σ · ε con ε ~ N(0, I) y σ = exp(0.5 · log σ²), que permite gradientes a través del muestreo.
- **ELBO**: Evidence Lower Bound, definido en el paper (eqs. 3 y 10) como ELBO = E_q[log p(x|z)] - D_KL(q(z|x)‖p(z)). Es una cantidad a **maximizar** durante la optimización variacional. En el código se reporta con signo positivo y se calcula como ELBO = -Loss.
- **Loss**: Función de pérdida que se **minimiza** en el `Training_Loop`. Definida como Loss = -ELBO ≈ Recon_BCE + β · KL_Divergence (con β controlado por el Requirement 3). Minimizar Loss es matemáticamente equivalente a maximizar ELBO.
- **Recon_BCE**: Pérdida de reconstrucción por entropía cruzada binaria entre x ∈ [0,1] y x̂ ∈ [0,1], calculada con `F.binary_cross_entropy(reduction='sum')` y dividida por el tamaño del batch (sum sobre los 784 píxeles, mean sobre el batch).
- **KL_Divergence**: Divergencia de Kullback-Leibler entre q(z|x) = N(μ, σ²) y el prior p(z) = N(0, I), calculada de forma cerrada según la eq. 10 del paper, sumada sobre las dimensiones latentes y promediada sobre el batch.
- **KL_Annealing**: Técnica que multiplica KL_Divergence por un coeficiente β que crece linealmente de 0 a 1 durante un número fijo de épocas iniciales.
- **Training_Loop**: Módulo del notebook responsable del bucle de entrenamiento, validación y guardado de pesos.
- **Early_Stopping**: Mecanismo que detiene el entrenamiento cuando la métrica monitoreada no mejora durante un número de épocas dado.
- **Inference_Module**: Módulo del notebook que evalúa el modelo en el conjunto de prueba y calcula métricas finales.
- **FID_Score**: Fréchet Inception Distance calculada con `torchmetrics.image.fid.FrechetInceptionDistance` sobre al menos 2048 muestras generadas y 2048 muestras reales.
- **Visualization_Module**: Módulo del notebook que produce las gráficas obligatorias y generativas.
- **Critical_Analysis**: Sección final del notebook que responde a las ocho preguntas de la rúbrica VI y documenta las ocho diferencias con el paper.
- **Reproducibility_Module**: Módulo del notebook que fija seeds y configura algoritmos deterministas.
- **Notebook**: Archivo `.ipynb` único que constituye el entregable del proyecto.
- **TensorBoard_Logger**: Instancia de `torch.utils.tensorboard.SummaryWriter` usada para registrar métricas y gradientes durante el entrenamiento.
- **Run_A1**: Entrenamiento de MLP_Model con Nz=20 y sin KL_Annealing.
- **Run_A2**: Entrenamiento de MLP_Model con Nz=2 y sin KL_Annealing.
- **Run_B1**: Entrenamiento de MLP_Model con Nz=20 y con KL_Annealing.
- **Run_C1**: Entrenamiento de CNN_Model con Nz=20 y sin KL_Annealing.
- **Run_C2**: Entrenamiento de CNN_Model con Nz=2 y sin KL_Annealing.
- **Nz**: Dimensionalidad del espacio latente.
- **MPS**: Backend Metal Performance Shaders de PyTorch para aceleración en Apple Silicon.
- **Metric_Mapping_Table**: Tabla justificativa que sustituye Accuracy/Precision/Recall/F1 por ELBO/Recon_BCE/KL_Divergence/FID_Score (definida en R1 de `idea-honing.md`).
- **Differences_Table**: Tabla de ocho diferencias declaradas con el paper original (definida en R6 de `idea-honing.md`).

## Requirements

### Requirement 1: Pipeline de datos MNIST

**User Story:** Como estudiante, quiero un pipeline de datos robusto para MNIST, para satisfacer la rúbrica I (10 pts) y garantizar la ausencia de fuga de datos entre los conjuntos de entrenamiento, validación y prueba.

#### Acceptance Criteria

1. THE Data_Pipeline SHALL cargar MNIST mediante `torchvision.datasets.MNIST` con `download=True`, aplicando `transforms.ToTensor` para producir tensores `torch.float32` con valores en el rango [0.0, 1.0].
2. WHEN el Data_Pipeline divide el conjunto de entrenamiento original de 60.000 imágenes, THE Data_Pipeline SHALL producir un subconjunto de 50.000 imágenes para entrenamiento y un subconjunto de 10.000 imágenes para validación, usando un generador pseudoaleatorio inicializado con la semilla 42.
3. THE Data_Pipeline SHALL usar las 10.000 imágenes del conjunto de prueba original de MNIST como conjunto de prueba sin transformaciones adicionales más allá de `transforms.ToTensor`.
4. THE Data_Pipeline SHALL exponer tres objetos `DataLoader` independientes (train_loader, val_loader, test_loader) con tamaño de batch igual a 128, donde la independencia exige tanto que cada DataLoader sea una instancia distinta como que cada uno esté configurado con su propio dataset, sampler y generador.
5. THE Data_Pipeline SHALL configurar `shuffle=True` para train_loader y `shuffle=False` para val_loader y test_loader.
6. IF un mismo índice del conjunto de entrenamiento original aparece simultáneamente en train_loader y en val_loader, THEN THE Data_Pipeline SHALL detener la ejecución mediante una aserción que reporte la fuga de datos sin modificar el estado de los DataLoader.
7. THE Data_Pipeline SHALL incluir una aserción que verifique que `len(train_loader.dataset) == 50000`, `len(val_loader.dataset) == 10000` y `len(test_loader.dataset) == 10000`, deteniendo la ejecución si alguna de estas igualdades no se cumple. WHEN las tres aserciones de tamaño se satisfacen, THE Data_Pipeline SHALL permitir la finalización del pipeline incluso si otros pasos de validación posteriores fallan, registrando dichos fallos como advertencias sin abortar.
8. WHEN el Data_Pipeline finaliza la construcción de los tres DataLoader, THE Data_Pipeline SHALL imprimir el tamaño exacto de cada conjunto y un ejemplo de tensor con su `shape` igual a (1, 28, 28), su `dtype` igual a `torch.float32`, su valor mínimo en [0.0, 1.0] y su valor máximo en [0.0, 1.0].

### Requirement 2: Arquitectura MLP fiel al paper (Run A1 y Run A2)

**User Story:** Como estudiante, quiero implementar el VAE MLP exactamente como lo describe el paper en las eqs. 11 y 12, para satisfacer la rúbrica II (20 pts) y servir como reproducción primaria del artículo.

#### Acceptance Criteria

1. THE MLP_Model SHALL implementar un encoder con la topología 784 → 500 → (μ ∈ ℝ^Nz, log σ² ∈ ℝ^Nz), donde la capa oculta de 500 unidades aplica activación `tanh` y las dos capas de proyección a μ y log σ² son lineales sin activación. WHEN se ejecuta el forward del encoder, THE MLP_Model SHALL validar en runtime que μ y log σ² tienen la forma exacta (batch, Nz) y SHALL lanzar una excepción si la forma no coincide.
2. THE MLP_Model SHALL implementar un decoder simétrico con la topología Nz → 500 → 784, donde la capa oculta aplica activación `tanh` y la capa de salida aplica activación `sigmoid` que restringe los valores al rango [0.0, 1.0].
3. THE MLP_Model SHALL aceptar Nz como hiperparámetro entero positivo en su constructor y SHALL soportar cualquier entero positivo, garantizando funcionamiento sin modificaciones de código para los valores requeridos por los runs Nz=20 (Run_A1) y Nz=2 (Run_A2).
4. IF el constructor de MLP_Model recibe un valor de Nz que no es un entero positivo, THEN THE MLP_Model SHALL lanzar una excepción `ValueError` antes de instanciar cualquier capa.
5. THE MLP_Model SHALL aceptar un parámetro `sample: bool` en su método `forward()` con valor por defecto `True`. WHEN `sample=True`, THE MLP_Model SHALL aplicar el Reparametrization_Trick mediante z = μ + exp(0.5 · log σ²) · ε, donde ε se obtiene con `torch.randn_like` sobre μ de modo que ε comparte forma, dtype y device con μ y log σ². WHEN `sample=False`, THE MLP_Model SHALL fijar z = μ (equivalente a ε = 0) para producir reconstrucciones determinísticas. El comportamiento es independiente del estado `train()/eval()` del módulo, siguiendo la convención estándar de PyTorch.
6. WHEN MLP_Model recibe un tensor de entrada de forma (batch, 1, 28, 28) con batch ≥ 1 y valores en el rango [0.0, 1.0], THE MLP_Model SHALL aplanarlo a (batch, 784) antes del encoder y SHALL devolver una reconstrucción de forma (batch, 1, 28, 28).
7. IF MLP_Model recibe un tensor de entrada cuya forma no coincide con (batch, 1, 28, 28) o cuyos valores caen fuera de [0.0, 1.0], THEN THE MLP_Model SHALL lanzar una excepción antes de ejecutar el encoder.
8. WHEN el Notebook construye una instancia de MLP_Model con Nz=20, THE Notebook SHALL ejecutar `print(model)` e incluir su salida completa en una celda de salida visible del notebook.
9. WHEN el Notebook reporta la composición de parámetros de MLP_Model, THE Notebook SHALL imprimir una tabla que para cada capa con parámetros entrenables liste el nombre de la capa, el número entero de parámetros entrenables y el porcentaje del total redondeado a 2 decimales, donde la suma de todos los porcentajes cae en el rango [99.99, 100.01].
10. THE Notebook SHALL incluir una celda Markdown en español que justifique exactamente cinco componentes arquitectónicos (capa lineal, activación `tanh`, salida `sigmoid`, parametrización por log-varianza, reparametrización), donde cada justificación cita explícitamente el número de la ecuación correspondiente del paper.

### Requirement 3: Variante con KL annealing (Run B1)

**User Story:** Como estudiante, quiero entrenar una variante del MLP con KL annealing, para aportar una mejora justificada al modelo base y satisfacer las rúbricas II y VI.

#### Acceptance Criteria

1. THE Training_Loop SHALL aceptar un coeficiente β de tipo flotante en el rango [0.0, 1.0] que se aplica al término KL_Divergence al componer la pérdida total como `loss = recon_bce + beta * kl_divergence`.
2. WHEN Run_B1 está activo y la época actual e satisface 0 ≤ e < 10, THE Training_Loop SHALL fijar β = e / 10, de modo que β = 0.0 en la época 0 y β = 0.9 en la época 9.
3. WHILE la época actual durante Run_B1 es mayor o igual a 10 y menor o igual al número total de épocas configurado, THE Training_Loop SHALL fijar β = 1.0.
4. WHEN Run_A1, Run_A2, Run_C1 o Run_C2 están activos, THE Training_Loop SHALL fijar β = 1.0 en todas las épocas desde la época 0 hasta el número total de épocas configurado.
5. WHEN finaliza cada época durante Run_B1, THE TensorBoard_Logger SHALL registrar el valor de β de esa época en un escalar dedicado bajo el tag `train/beta`.
6. IF el run configurado es Run_B1 y el número total de épocas configurado es menor a 10, THEN THE Training_Loop SHALL detener la ejecución mediante una excepción antes de iniciar el entrenamiento, indicando que la rampa de β requiere al menos 10 épocas.

### Requirement 4: Mejora arquitectónica CNN (Run C1 y Run C2)

**User Story:** Como estudiante, quiero una arquitectura convolucional como mejora justificada, para preservar la estructura espacial 2D de las imágenes y satisfacer las rúbricas II y VI.

#### Acceptance Criteria

1. THE CNN_Model SHALL implementar un encoder convolucional que mapee tensores de entrada de forma (batch, 1, 28, 28) con valores en [0.0, 1.0] a un par de tensores (μ, log σ²) cada uno de forma (batch, Nz), usando capas `nn.Conv2d` con activación `ReLU` en todas las capas ocultas y sin activación en las dos capas lineales finales que producen μ y log σ². WHEN se ejecuta el forward del encoder, THE CNN_Model SHALL validar en runtime que μ y log σ² tienen la forma exacta (batch, Nz) y SHALL lanzar una excepción si la forma no coincide.
2. THE CNN_Model SHALL implementar un decoder con capas `nn.ConvTranspose2d` o equivalentes que mapee z ∈ ℝ^(batch × Nz) a una reconstrucción de forma (batch, 1, 28, 28) con valores en [0.0, 1.0], aplicando activación `sigmoid` únicamente en la capa de salida y `ReLU` en todas las capas ocultas.
3. THE CNN_Model SHALL aceptar Nz como hiperparámetro entero positivo en su constructor y SHALL soportar cualquier entero positivo, garantizando funcionamiento sin modificaciones de código para los valores requeridos por los runs Nz=20 (Run_C1) y Nz=2 (Run_C2).
4. THE CNN_Model SHALL aceptar un parámetro `sample: bool` en su método `forward()` con valor por defecto `True`. WHEN `sample=True`, THE CNN_Model SHALL aplicar el Reparametrization_Trick z = μ + exp(0.5 · log σ²) · ε con ε ~ N(0, I) muestreado vía `torch.randn_like(mu)`. WHEN `sample=False`, THE CNN_Model SHALL fijar z = μ (equivalente a ε = 0) para producir reconstrucciones determinísticas. El comportamiento es independiente del estado `train()/eval()` del módulo, siguiendo la convención estándar de PyTorch donde `eval()` solo afecta capas como Dropout y BatchNorm.
5. WHEN el Notebook construye una instancia de CNN_Model con Nz=20, THE Notebook SHALL ejecutar `print(model)` e incluir su salida completa en una celda de salida visible del notebook.
6. WHEN el Notebook reporta la composición de parámetros de CNN_Model, THE Notebook SHALL imprimir una tabla que para cada capa con parámetros entrenables liste el nombre de la capa, el número entero de parámetros entrenables y el porcentaje del total con 2 decimales, e incluya una fila final con la suma total.
7. THE Notebook SHALL incluir una celda Markdown en español, de longitud entre 80 y 400 palabras, que justifique la elección de `ReLU` en CNN_Model frente a `tanh` del MLP fiel al paper, citando explícitamente la diferencia #7 de la Differences_Table mediante su identificador textual.

### Requirement 5: Ciclo de entrenamiento, validación y early stopping

**User Story:** Como estudiante, quiero un ciclo de entrenamiento con validación, early stopping y guardado de los mejores pesos, para satisfacer la rúbrica III (15 pts).

#### Acceptance Criteria

1. THE Training_Loop SHALL usar el optimizador `torch.optim.Adam` con `lr=1e-3` y `weight_decay=0`.
2. THE Training_Loop SHALL calcular la pérdida total como `loss = recon_bce + beta * kl_divergence`, donde `recon_bce` se obtiene con `F.binary_cross_entropy(reduction='sum')` dividido por el tamaño del batch, `kl_divergence` se calcula de forma cerrada según la eq. 10 del paper sumada sobre dimensiones latentes y promediada sobre el batch, y β se determina según los criterios del Requirement 3.
3. WHEN finaliza cada época de entrenamiento, THE Training_Loop SHALL ejecutar una pasada completa de validación con el modelo en `eval()` y dentro de un bloque `torch.no_grad()`.
4. WHEN finaliza la pasada completa de validación de una época, THE Training_Loop SHALL evaluar la condición de early stopping; IF la pérdida total de validación (Loss) no disminuye en más de `min_delta=0.5` durante 15 épocas consecutivas, THEN THE Training_Loop SHALL detener el entrenamiento al final de la época en curso.
5. WHEN el contador de épocas alcanza 200, THE Training_Loop SHALL detener el entrenamiento incluso si Early_Stopping no se ha activado.
6. WHEN una época produce un nuevo mínimo de pérdida total de validación (mejor época de validación), THE Training_Loop SHALL guardar los pesos del modelo en un archivo `.pt` cuyo nombre identifique unívocamente el run (por ejemplo `best_run_a1.pt`).
7. WHEN el Training_Loop termina por Early_Stopping o por alcanzar 200 épocas, THE Training_Loop SHALL recargar los mejores pesos guardados en el modelo antes de pasar al Inference_Module.
8. WHERE el dispositivo MPS está disponible, THE Training_Loop SHALL ejecutar el modelo y los tensores en el dispositivo MPS.
9. IF el dispositivo MPS no está disponible, THEN THE Training_Loop SHALL ejecutar el modelo y los tensores en CPU sin abortar la ejecución.
10. WHEN finaliza cada época, THE TensorBoard_Logger SHALL registrar los valores de Loss total, ELBO (= -Loss), Recon_BCE y KL_Divergence tanto para entrenamiento como para validación.
11. WHEN finaliza cada época, THE Training_Loop SHALL almacenar las mismas métricas en listas de Python para uso posterior por Visualization_Module.

### Requirement 6: Inferencia y métricas

**User Story:** Como estudiante, quiero una fase de inferencia con métricas detalladas y una tabla justificativa de mapeo, para satisfacer la rúbrica IV (15 pts) y demostrar que las métricas clásicas no aplican al VAE.

#### Acceptance Criteria

1. WHILE el Inference_Module está computando métricas sobre el conjunto de prueba, THE Inference_Module SHALL mantener el modelo en estado `eval()` y dentro de un bloque `torch.no_grad()`. THE Inference_Module SHALL invocar el modelo con `sample=True` para el cálculo de Loss/ELBO/Recon_BCE/KL_Divergence (consistente con el estimador de Monte Carlo del paper, eq. 7) y con `sample=False` para la generación de reconstrucciones determinísticas usadas en visualizaciones.
2. THE Inference_Module SHALL calcular Loss total, ELBO (= -Loss), Recon_BCE y KL_Divergence como promedio por muestra sobre las 10.000 imágenes del conjunto de prueba completo, con al menos 4 decimales de precisión, para cada uno de los cinco runs.
3. THE Inference_Module SHALL calcular FID_Score con al menos 4 decimales de precisión usando `torchmetrics.image.fid.FrechetInceptionDistance`, con al menos 2048 muestras generadas (z ~ N(0, I) decodificadas) y al menos 2048 muestras reales muestreadas sin reemplazo del conjunto de prueba con una semilla documentada.
4. WHEN se calcula FID_Score, THE Inference_Module SHALL convertir las imágenes 28×28 en escala de grises a RGB de 299×299 mediante interpolación bilineal y replicación del canal único en los tres canales RGB antes de pasarlas al backbone Inception.
5. IF el número de muestras disponibles para FID_Score (generadas o reales) es menor a 2048, THEN THE Inference_Module SHALL detener el cálculo de FID y reportar un error que indique el déficit de muestras.
6. THE Notebook SHALL incluir la Metric_Mapping_Table en formato Markdown con tres columnas (Métrica clásica, Métrica sustituta, Justificación), justificando que Accuracy se sustituye por ELBO (lower bound a maximizar), Precision/Recall por Recon_BCE, F1 por KL_Divergence y la métrica global de calidad por FID_Score.
7. THE Notebook SHALL imprimir una tabla Markdown comparativa con una fila por cada uno de los cinco runs (A1, A2, B1, C1, C2) y una columna por cada una de las cuatro métricas (ELBO, Recon_BCE, KL_Divergence, FID_Score), con al menos 4 decimales por celda.

### Requirement 7: Visualizaciones obligatorias y generativas

**User Story:** Como estudiante, quiero visualizaciones de diagnóstico y generativas, para satisfacer la rúbrica V (15 pts) y demostrar la calidad del modelo entrenado.

#### Acceptance Criteria

1. WHEN finaliza un run, THE Visualization_Module SHALL generar una gráfica de curvas de pérdida (Loss total, Recon_BCE y KL_Divergence) de entrenamiento y validación por época, con eje vertical en escala lineal, para ese run.
2. WHEN finaliza un run, THE Visualization_Module SHALL generar una gráfica de norma L2 de gradientes por capa por época con eje vertical en escala logarítmica para ese run.
3. WHEN finaliza un run, THE Visualization_Module SHALL generar una figura de reconstrucciones que muestre exactamente 8 imágenes originales del conjunto de prueba junto a sus 8 reconstrucciones para ese run.
4. WHEN finalizan Run_A1, Run_B1 y Run_C1, THE Visualization_Module SHALL generar para cada uno una figura con exactamente 64 muestras generadas a partir de z ~ N(0, I) decodificadas, organizadas en una cuadrícula 8×8.
5. WHEN finalizan Run_A2 y Run_C2, THE Visualization_Module SHALL generar para cada uno un manifold latente 2D mediante un grid uniforme 20×20 sobre el rango [-3, 3] en cada eje del espacio latente decodificado, validando los parámetros de rango antes de generar el grid; IF los parámetros recibidos son inválidos (valores no numéricos, mínimo mayor al máximo o fuera de rango razonable), THEN THE Visualization_Module SHALL sustituirlos por el rango por defecto [-3, 3]. WHERE los parámetros de rango son numéricamente válidos pero el mínimo es igual al máximo (por ejemplo [0, 0]), THE Visualization_Module SHALL aceptar la configuración y generar un manifold de un único punto.
6. WHEN finalizan Run_A1 y Run_C1, THE Visualization_Module SHALL generar para cada uno una figura de interpolación lineal en el espacio latente entre dos imágenes de prueba de clases distintas, con exactamente 10 pasos intermedios.
7. WHEN finalizan Run_A2 y Run_C2, THE Visualization_Module SHALL generar para cada uno un scatter plot 2D del espacio latente del conjunto de prueba coloreado por la clase del dígito con 10 colores distintos correspondientes a las clases 0–9.
8. WHEN finalizan Run_A1 y Run_C1, THE Visualization_Module SHALL generar para cada uno un scatter plot 2D del espacio latente reducido por t-SNE del conjunto de prueba coloreado por la clase del dígito con 10 colores distintos correspondientes a las clases 0–9.
9. THE Visualization_Module SHALL incluir en cada figura producida un título descriptivo en español, etiquetas de ejes en español con unidades cuando apliquen, y una leyenda en español si la figura contiene más de una serie.
10. IF un run requerido por una visualización no ha producido los artefactos necesarios (pesos, métricas o tensores), THEN THE Visualization_Module SHALL omitir esa visualización específica e intentar reportar un mensaje de advertencia en una celda de salida; si el mecanismo de advertencia falla, THE Visualization_Module SHALL continuar la ejecución silenciosamente sin abortar el Notebook.

### Requirement 8: Análisis crítico y conclusiones

**User Story:** Como estudiante, quiero una sección final que responda a las ocho preguntas de reproducibilidad de la rúbrica y documente las diferencias con el paper, para satisfacer la rúbrica VI (25 pts).

#### Acceptance Criteria

1. THE Critical_Analysis SHALL contener exactamente ocho subsecciones rotuladas "Pregunta I", "Pregunta II", …, "Pregunta VIII" que respondan en orden a las ocho preguntas de la Sección 4 de `ProyectoFinal.pdf`, donde cada respuesta tiene una longitud entre 80 y 600 palabras.
2. IF una pregunta de las ocho no puede ser respondida por falta de datos disponibles, THEN THE Critical_Analysis SHALL declarar explícitamente "Información no disponible" y justificar la causa en al menos 40 palabras.
3. THE Critical_Analysis SHALL incluir la Differences_Table en formato Markdown con cuatro columnas (Componente, Implementación del paper, Implementación propia, Justificación) y exactamente ocho filas correspondientes a las ocho diferencias declaradas (optimizador, decoder loss, número de iteraciones, inicialización de pesos, KL annealing, arquitectura CNN, activación oculta, hardware).
4. THE Critical_Analysis SHALL comparar cuantitativamente Run_A1 contra Run_B1 reportando ELBO (= -Loss), Recon_BCE, KL_Divergence y FID_Score con al menos 4 decimales por celda, y SHALL declarar para cada una de las cuatro métricas un veredicto explícito de "mejora", "empeora" o "sin cambio", donde "mejora" significa: ELBO aumenta, Recon_BCE disminuye, KL_Divergence disminuye o FID_Score disminuye.
5. THE Critical_Analysis SHALL comparar cuantitativamente Run_A1 contra Run_C1 reportando las mismas cuatro métricas con al menos 4 decimales por celda, y SHALL declarar para cada una de las cuatro métricas un veredicto explícito de "mejora", "empeora" o "sin cambio" usando la misma definición de dirección que el criterio 4.
6. THE Critical_Analysis SHALL comparar cualitativamente las visualizaciones del manifold de Run_A2 y Run_C2 con la Figura 4 del paper evaluando al menos tres atributos observables (continuidad de transiciones entre clases, separación entre clases vecinas y nitidez visual de los dígitos generados).
7. THE Critical_Analysis SHALL discutir las diferencias esperadas en ELBO numérico respecto al paper en función del número de épocas y el optimizador, incluyendo en el notebook (a) el rango aproximado de ELBO reportado por el paper para MNIST según la Figura 2 y la dimensionalidad latente correspondiente, (b) el ELBO obtenido por el run propio, y (c) el razonamiento que conecta la diferencia con las decisiones de Adam (vs Adagrad), early stopping (~30-80 épocas vs ~1667 equivalentes del paper) y el resto de diferencias listadas en la Differences_Table.
8. IF alguna métrica requerida en los criterios 4 o 5 no se calculó por una falla previa, THEN THE Critical_Analysis SHALL registrar el valor "N/D" en la celda correspondiente y referenciar el motivo en una nota al pie de la tabla.

### Requirement 9: Reproducibilidad

**User Story:** Como estudiante, quiero control explícito de la aleatoriedad y registro de configuración, para satisfacer el criterio de excelencia de la rúbrica VI sobre reproducibilidad.

#### Acceptance Criteria

1. WHEN el Notebook inicia su ejecución, THE Reproducibility_Module SHALL fijar la semilla 42 mediante `torch.manual_seed(42)`, `numpy.random.seed(42)`, `random.seed(42)` y `torch.mps.manual_seed(42)` antes de la creación de cualquier DataLoader, modelo u optimizador.
2. WHEN el Notebook inicia su ejecución, THE Reproducibility_Module SHALL invocar `torch.use_deterministic_algorithms(True, warn_only=True)` antes de la creación de cualquier modelo u optimizador, permitiendo que operaciones no deterministas en MPS emitan warnings en lugar de excepciones (`warn_only=True` requiere PyTorch ≥ 1.11).
3. WHEN se construye cada uno de los tres DataLoader (train_loader, val_loader, test_loader), THE Reproducibility_Module SHALL fijar `worker_init_fn` y `generator` con semilla 42 de modo que dos ejecuciones consecutivas del Notebook produzcan secuencias de batches idénticas batch a batch durante la primera época.
4. WHEN finaliza la ejecución del Reproducibility_Module al inicio del Notebook, THE Notebook SHALL imprimir en una celda de salida una tabla consolidada que liste exactamente los campos "PyTorch version", "torchmetrics version", "Device" (con valores "MPS" o "CPU"), "Seed" (con valor 42) y "Deterministic algorithms" (con valor "True"); se permite imprimir campos individuales antes de la tabla consolidada con fines de diagnóstico.
5. IF el dispositivo MPS no está disponible al inicio del Notebook, THEN THE Reproducibility_Module SHALL registrar el dispositivo CPU como fallback y continuar la ejecución; IF el registro del dispositivo CPU como fallback falla, THEN THE Reproducibility_Module SHALL imprimir el último estado de dispositivo intentado (potencialmente inconsistente) en una celda de salida y abortar la ejecución mediante una excepción que indique la causa.
6. WHEN se inicia cada uno de los cinco runs (Run_A1, Run_A2, Run_B1, Run_C1, Run_C2), THE Training_Loop SHALL imprimir y registrar en TensorBoard_Logger los hiperparámetros del run (Nz, β-schedule, optimizer name, lr, batch_size, max_epochs, patience, min_delta).
7. WHEN dos ejecuciones consecutivas del Notebook completan la primera época de Run_A1 desde un estado limpio, THE Training_Loop SHALL producir un valor de Loss total de validación idéntico hasta al menos 4 decimales en MPS o 6 decimales en CPU. IF el backend MPS no soporta determinismo bit-exact en alguna operación específica del modelo (típicamente reducciones), THEN THE Reproducibility_Module SHALL registrar la advertencia emitida por `warn_only=True` sin abortar y la tolerancia de 4 decimales SHALL aplicar.

### Requirement 10: Notebook entregable

**User Story:** Como estudiante, quiero un único notebook bien estructurado en español para el código y comentarios, para cumplir con el formato de entrega y el idioma acordado en Q14.

#### Acceptance Criteria

1. THE Notebook SHALL ser un único archivo `.ipynb` que contenga las ocho secciones del proyecto en este orden exacto: (1) Configuración y reproducibilidad, (2) Pipeline de datos, (3) Arquitectura MLP, (4) Arquitectura CNN, (5) Entrenamiento (Run_A1, Run_A2, Run_B1, Run_C1, Run_C2), (6) Inferencia y métricas, (7) Visualizaciones, (8) Análisis crítico.
2. THE Notebook SHALL escribir todas las celdas Markdown, los comentarios de código y los títulos de figuras en español, permitiendo nombres propios y referencias bibliográficas en su idioma original.
3. THE Notebook SHALL escribir todos los identificadores de código (nombres de clases, funciones, variables, parámetros) en inglés.
4. WHEN el Notebook se ejecuta de principio a fin en un entorno con PyTorch 2.x y torchmetrics instalados, THE Notebook SHALL completar la ejecución sin lanzar excepciones no manejadas y sin dejar celdas en estado de error.
5. IF el dispositivo MPS no está disponible durante la ejecución del Notebook, THEN THE Notebook SHALL ejecutarse íntegramente en CPU sin abortar; este fallback aplica únicamente durante la ejecución activa del Notebook y no modifica configuraciones del entorno fuera de esa ejecución. WHEN la indisponibilidad de MPS ha sido detectada por la verificación inicial, THE Notebook SHALL forzar el fallback inmediato a CPU para cualquier intento posterior de usar MPS dentro de la misma ejecución, sin reintentar la verificación.
6. WHEN se abre el Notebook, THE Notebook SHALL incluir como primera celda Markdown un índice con enlaces ancla navegables a cada una de las ocho secciones listadas en el criterio 1.
7. IF la ejecución de un run requiere artefactos previamente guardados (pesos `.pt`) y dichos artefactos no existen, THEN THE Notebook SHALL entrenar el run desde cero, guardar los pesos resultantes y continuar la ejecución sin requerir intervención manual.
