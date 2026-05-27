# Implementation Plan: VAE — Auto-Encoding Variational Bayes

## Overview

Plan de implementación incremental para el notebook único `proyecto_final_vae.ipynb`. Cada sección del notebook se construye bottom-up: primero la base de reproducibilidad y datos, luego las dos arquitecturas, después el ciclo de entrenamiento con los cinco runs ejecutados en orden `A1 → A2 → B1 → C1 → C2`, y finalmente inferencia, visualizaciones, análisis crítico y pulido. Los identificadores de código respetan los contratos de `design.md` (`set_seeds`, `setup_device`, `seed_worker`, `print_environment`, `get_dataloaders`, `MlpVae`, `CnnVae`, `KLAnnealer`, `EarlyStopping`, `vae_loss`, `train_run`, `ensure_run_complete`, `evaluate_test`, `parameter_breakdown`); los textos explicativos son español. Todas las tareas son obligatorias: el smoke check centralizado (9.1), las verificaciones de propiedades (1.5, 3.6, 4.5, 5.11) y el resto de pasos del plan deben completarse para satisfacer los requirements y las correctness properties documentadas.

Convenciones:

- Cada leaf task termina con `_Requirements: X.Y, X.Z | Properties: N_` referenciando `requirements.md` y la sección Correctness Properties de `design.md`.
- Las propiedades de correctitud se verifican en las tareas de check (1.5, 3.6, 4.5, 5.11) y en el smoke check centralizado (9.1).

## Tasks

- [x] 1. Sección 1 — Configuración y reproducibilidad
  - [x] 1.1 Implementar `set_seeds(seed=42)` y orden estricto de inicialización
    - Fijar `random.seed(42)`, `numpy.random.seed(42)`, `torch.manual_seed(42)` y `torch.mps.manual_seed(42)` cuando MPS esté disponible.
    - Llamar `torch.use_deterministic_algorithms(True, warn_only=True)` antes de cualquier modelo / DataLoader / optimizador.
    - Crear celda Markdown que documente el orden estricto: seeds → deterministic → device → resto.
    - _Requirements: 9.1, 9.2 | Properties: 8_

  - [x] 1.2 Implementar `setup_device()` con cache y fallback monotónico a CPU
    - Variable módulo-global `_DEVICE_CACHE` que evita reintentar MPS tras el primer fallo (Req 10.5).
    - try/except que ante fallo imprime el último estado intentado antes de `raise` (Req 9.5).
    - Garantizar que llamadas posteriores devuelvan el mismo `torch.device` sin reintentar la detección.
    - _Requirements: 9.5, 10.5 | Properties: 10_

  - [x] 1.3 Implementar `seed_worker` y `print_environment()`
    - `seed_worker(worker_id)` para `worker_init_fn` del DataLoader: deriva semilla de `torch.initial_seed()`.
    - `print_environment()` imprime tabla consolidada con `PyTorch version`, `torchmetrics version`, `Device` (`MPS` o `CPU`), `Seed=42`, `Deterministic algorithms=True`.
    - Permitir prints diagnósticos individuales antes de la tabla consolidada.
    - _Requirements: 9.3, 9.4_

  - [x] 1.4 Añadir tabla de contenidos navegable como primera celda Markdown
    - Lista numerada de las 8 secciones con enlaces ancla (`#config`, `#data`, `#mlp`, `#cnn`, `#train`, `#infer`, `#viz`, `#analysis`).
    - Cada header de sección debe llevar el `<a id="..."></a>` correspondiente.
    - _Requirements: 10.1, 10.6_

  - [x] 1.5 Smoke check de configuración
    - Tras invocar `set_seeds`, comprobar que `random.getstate()`, `np.random.get_state()` y `torch.initial_seed()` reflejan la semilla 42.
    - Llamar `setup_device()` dos veces y `assert d1 is d2` (cache monotónico, propiedad 10).
    - Si el device cacheado es CPU, verificar que un nuevo intento no reintenta MPS (Req 10.5).
    - _Requirements: 9.1, 9.5, 10.5 | Properties: 10_

- [x] 2. Sección 2 — Pipeline de datos
  - [x] 2.1 Implementar `get_dataloaders(batch_size=128, val_size=10_000, seed=42, num_workers=0)`
    - Cargar `MNIST(train=True/False)` con `transforms.ToTensor()`.
    - `random_split(60_000 → 50_000 + 10_000)` con `torch.Generator().manual_seed(42)` dedicado al split.
    - Construir tres DataLoader independientes con `generator` propio por loader y `worker_init_fn=seed_worker`; `shuffle=True` solo para train.
    - Documentar la decisión `num_workers=0` (estabilidad en MPS).
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 9.3_

  - [x] 2.2 Aserciones estrictas de tamaño y leakage (abortan ejecución)
    - `assert set(train_subset.indices).isdisjoint(set(val_subset.indices))` con mensaje "Data leakage detected".
    - `assert len(train_subset) == 50_000`, `len(val_subset) == 10_000`, `len(test) == 10_000`.
    - _Requirements: 1.6, 1.7 | Properties: 1_

  - [x] 2.3 Validaciones suaves post-aserción (warnings)
    - `warnings.warn(...)` si dtype distinto de `torch.float32`, shape distinto de `(1, 28, 28)`, o min/max fuera de `[0.0, 1.0]`.
    - No abortar el pipeline; permitir que finalice incluso si estas validaciones fallan.
    - _Requirements: 1.7_

  - [x] 2.4 Imprimir tamaños y tensor de ejemplo
    - Imprimir `len(train)`, `len(val)`, `len(test)`.
    - Tomar un único tensor de ejemplo y reportar `shape`, `dtype`, `min`, `max`.
    - _Requirements: 1.8_

- [x] 3. Sección 3 — Arquitectura MLP fiel al paper
  - [x] 3.1 Implementar clase `MlpVae` con `encode`, `reparameterize`, `decode`, `forward`
    - Encoder: `Linear(784, 500)` + `tanh` → dos `Linear(500, Nz)` para μ y log σ².
    - Reparametrización controlada por `sample: bool` en `forward()` (no por `train()/eval()`); `sample=True` aplica `z = μ + exp(0.5·logσ²)·ε`, `sample=False` fija `z = μ`.
    - Decoder: `Linear(Nz, 500)` + `tanh` → `Linear(500, 784)` + `sigmoid`; reshape a `(B, 1, 28, 28)`.
    - _Requirements: 2.1, 2.2, 2.3, 2.5, 2.6 | Properties: 2, 3, 4_

  - [x] 3.2 Validaciones runtime y constructor
    - `ValueError` si `nz` no es entero positivo.
    - Validación pre-encoder: `ValueError` si `x.shape[1:] != (1, 28, 28)` o si `x` no está en `[0, 1]`.
    - Validación post-encoder: `RuntimeError` si `mu.shape` o `logvar.shape` distinto de `(B, Nz)`.
    - _Requirements: 2.1, 2.4, 2.7 | Properties: 3_

  - [x] 3.3 Implementar helper compartido `parameter_breakdown(model)`
    - Recorrer `model.named_parameters()` filtrando `requires_grad`, calcular porcentaje con 2 decimales.
    - Aserción `99.99 <= sum(pcts) <= 100.01`.
    - Devolver lista de filas y agregar fila `TOTAL`.
    - Reutilizable por MLP y CNN (Req 4.6).
    - _Requirements: 2.9, 4.6_

  - [x] 3.4 Imprimir `MlpVae(nz=20)` y tabla de parámetros
    - `print(model)` con la salida visible en celda de output.
    - Tabla Markdown / DataFrame con `(layer, count, pct)` derivada de `parameter_breakdown`.
    - _Requirements: 2.8, 2.9_

  - [x] 3.5 Celda Markdown — justificación de los 5 componentes arquitectónicos
    - Cinco viñetas: capa lineal, `tanh`, `sigmoid`, parametrización log-varianza, reparametrization trick.
    - Cada viñeta cita explícitamente la ecuación correspondiente del paper (eqs. 4, 9, 11, 12).
    - En español.
    - _Requirements: 2.10, 10.2_

  - [x] 3.6 Property checks de `MlpVae`
    - Para `nz ∈ {2, 20}`, generar `x = torch.rand(4, 1, 28, 28)` y verificar `x_recon.shape == (4, 1, 28, 28)`.
    - Verificar `mu.shape == (4, nz)` y `logvar.shape == (4, nz)`.
    - Llamar `forward(x, sample=False)` dos veces y `assert torch.equal(...)` (determinismo).
    - Inputs malformados (`(B, 28, 28)` o valores en `[-1, 1]`) deben lanzar `ValueError`.
    - _Requirements: 2.1, 2.5, 2.6, 2.7 | Properties: 2, 3, 4_

- [x] 4. Sección 4 — Arquitectura CNN (mejora propuesta)
  - [x] 4.1 Implementar clase `CnnVae` con encoder/decoder convolucional
    - Encoder: `Conv2d(1→32, k=3, s=2, p=1) + ReLU` → `Conv2d(32→64, k=3, s=2, p=1) + ReLU` → flatten `(B, 3136)` → `Linear(3136, Nz)` × 2 sin activación.
    - Decoder: `Linear(Nz, 3136) + ReLU` → reshape `(B, 64, 7, 7)` → `ConvTranspose2d(64→32, k=3, s=2, p=1, output_padding=1) + ReLU` → `ConvTranspose2d(32→1, k=3, s=2, p=1, output_padding=1) + sigmoid`.
    - Mismo contrato `forward(x, sample: bool = True)` que `MlpVae`; misma reparametrización `z = μ + exp(0.5·logσ²)·ε`.
    - _Requirements: 4.1, 4.2, 4.3, 4.4 | Properties: 2, 3, 4_

  - [x] 4.2 Aplicar mismas validaciones de input/output que MLP
    - Validación pre-encoder: shape `(B, 1, 28, 28)` y rango `[0, 1]`.
    - Validación post-encoder: μ y log σ² con shape exacto `(B, Nz)`, `RuntimeError` en caso contrario.
    - `ValueError` si `nz` no es entero positivo.
    - _Requirements: 4.1, 4.3 | Properties: 3_

  - [x] 4.3 Imprimir `CnnVae(nz=20)` y tabla de parámetros usando `parameter_breakdown`
    - `print(model)` en celda visible.
    - Tabla con suma `pct ∈ [99.99, 100.01]` y fila `TOTAL`.
    - Total esperado documentado: 228,905 parámetros.
    - _Requirements: 4.5, 4.6_

  - [x] 4.4 Celda Markdown — justificación de `ReLU` vs `tanh`
    - Texto en español de 80–400 palabras citando la diferencia #7 de la `Differences_Table` por su identificador textual.
    - Mencionar saturación de gradientes, eficiencia computacional y estándar moderno en convolucionales.
    - _Requirements: 4.7, 8.3, 10.2_

  - [x] 4.5 Property checks de `CnnVae`
    - Para `nz ∈ {2, 20}`, verificar `x_recon.shape == (4, 1, 28, 28)`, `mu.shape == (4, nz)`, `logvar.shape == (4, nz)`.
    - Determinismo de `forward(x, sample=False)`.
    - Inputs malformados lanzan `ValueError`.
    - _Requirements: 4.1, 4.2, 4.3, 4.4 | Properties: 2, 3, 4_

- [x] 5. Sección 5 — Entrenamiento (5 runs)
  - [x] 5.1 Implementar `vae_loss(x_recon, x, mu, logvar, beta)`
    - `recon = F.binary_cross_entropy(x_recon.view(B, -1), x.view(B, -1), reduction='sum') / B`.
    - `kl = -0.5 * sum(1 + logvar - mu² - exp(logvar), dim=1).mean()` (paper eq. 10).
    - `loss = recon + beta * kl`. Devolver tres escalares.
    - Documentar que `loss == recon + beta * kl` se satisface módulo redondeo flotante.
    - _Requirements: 5.2 | Properties: 7_

  - [x] 5.2 Implementar `KLAnnealer`
    - Atributos `warmup_epochs` y `enabled`; método `get_beta(epoch)`.
    - Schedule: `enabled=False → 1.0`; `enabled=True ∧ epoch < warmup → epoch/warmup`; `epoch ≥ warmup → 1.0`.
    - Validación pre-loop: si `enabled=True ∧ max_epochs < warmup_epochs` lanzar `ValueError` (Req 3.6).
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.6 | Properties: 5, 6_

  - [x] 5.3 Implementar `EarlyStopping`
    - `__init__(patience=15, min_delta=0.5, checkpoint_path)`.
    - `step(val_loss, model, epoch) -> bool`: actualizar `best_loss`, `best_epoch`, guardar `state_dict` con `torch.save` cuando hay mejora; reset del contador.
    - `restore(model)`: cargar el `.pt` guardado en el modelo.
    - _Requirements: 5.4, 5.6, 5.7_

  - [x] 5.4 Implementar `train_run(model, train_loader, val_loader, annealer, run_name, ...)`
    - Optimizador `torch.optim.Adam(lr=1e-3, weight_decay=0)`.
    - Loop hasta `max_epochs=200` o trigger de `EarlyStopping`.
    - Por época: train con `sample=True`, captura de gradientes L2 por capa en el primer batch del epoch (Req 7.2), luego val con `model.eval()` + `torch.no_grad()` y `sample=True` (Req 6.1 / paper eq. 7).
    - Logging TensorBoard (`runs/{run_name}`): tags `train/loss`, `train/elbo`, `train/recon`, `train/kl`, `val/loss`, `val/elbo`, `val/recon`, `val/kl`, `train/beta` (Run_B1), `train/grad_l2/<layer>`, `hparams`.
    - Replicar las mismas métricas en el dict `history` para el `Visualization_Module`.
    - Tras break, invocar `early_stop.restore(model)` antes de retornar.
    - Imprimir hiperparámetros del run al inicio (Req 9.6).
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 5.9, 5.10, 5.11, 7.2, 9.6_

  - [x] 5.5 Implementar `ensure_run_complete(run_name, model_factory, ...)`
    - Si `best_{run_name}.pt` existe → cargar pesos, devolver `(model, None)` sin reentrenar.
    - Si no existe → invocar `train_run`, guardar pesos, devolver `(model, history)`.
    - Documentar que cuando `history` es `None`, las visualizaciones de curvas/gradientes se omiten con warning (delega en Req 7.10).
    - _Requirements: 10.7_

  - [x] 5.6 Ejecutar Run_A1 (MlpVae, Nz=20, annealer disabled)
    - `model_factory = lambda: MlpVae(nz=20)`, `KLAnnealer(enabled=False)`.
    - Artefactos esperados: `best_run_a1.pt`, `history_a1` dict, dir `runs/run_a1/` con eventos TensorBoard.
    - Es el primer run en ejecutarse: detecta errores en pipeline antes que las variantes (Decisión confirmada #2 del design).
    - _Requirements: 5.1–5.11, 9.6, 10.7 | Properties: 6, 7_

  - [x] 5.7 Ejecutar Run_A2 (MlpVae, Nz=2, annealer disabled)
    - `model_factory = lambda: MlpVae(nz=2)`, `KLAnnealer(enabled=False)`.
    - Artefactos: `best_run_a2.pt`, `history_a2`, `runs/run_a2/`.
    - _Requirements: 2.3, 5.1–5.11, 9.6, 10.7 | Properties: 6, 7_

  - [x] 5.8 Ejecutar Run_B1 (MlpVae, Nz=20, annealer enabled, warmup=10)
    - `model_factory = lambda: MlpVae(nz=20)`, `KLAnnealer(warmup_epochs=10, enabled=True)`.
    - Artefactos: `best_run_b1.pt`, `history_b1`, `runs/run_b1/`. Incluye `train/beta` por época.
    - _Requirements: 3.1–3.6, 5.1–5.11, 9.6, 10.7 | Properties: 5, 6, 7_

  - [x] 5.9 Ejecutar Run_C1 (CnnVae, Nz=20, annealer disabled)
    - `model_factory = lambda: CnnVae(nz=20)`, `KLAnnealer(enabled=False)`.
    - Artefactos: `best_run_c1.pt`, `history_c1`, `runs/run_c1/`.
    - _Requirements: 4.3, 5.1–5.11, 9.6, 10.7 | Properties: 2, 3, 6, 7_

  - [x] 5.10 Ejecutar Run_C2 (CnnVae, Nz=2, annealer disabled)
    - `model_factory = lambda: CnnVae(nz=2)`, `KLAnnealer(enabled=False)`.
    - Artefactos: `best_run_c2.pt`, `history_c2`, `runs/run_c2/`.
    - _Requirements: 4.3, 5.1–5.11, 9.6, 10.7 | Properties: 2, 3, 6, 7_

  - [x] 5.11 Reproducibility check (epoch-0 val Loss)
    - Desde estado limpio (kernel reiniciado, `best_run_a1.pt` eliminado), ejecutar la primera época de Run_A1 dos veces.
    - En CPU: `assert abs(val_loss_run1 - val_loss_run2) < 1e-6`.
    - En MPS: tolerancia relajada `< 1e-4`. Justificar la relajación citando los warnings emitidos por `warn_only=True`.
    - _Requirements: 9.1, 9.2, 9.3, 9.7 | Properties: 8_

- [x] 6. Sección 6 — Inferencia y métricas
  - [x] 6.1 Implementar `evaluate_test(model, test_loader, n_fid_samples=2048, n_elbo_samples=10)`
    - Modelo en `eval()` y bloque `torch.no_grad()`.
    - Para cada batch: 10 forward passes con `sample=True`, promediar `loss/recon/kl` sobre L=10 y luego sobre las 10.000 muestras.
    - Reportar `loss`, `elbo = -loss`, `recon_bce`, `kl` con ≥4 decimales.
    - Documentar que `sample=True` para métricas (consistente con eq. 7) y `sample=False` solo para reconstrucciones determinísticas en visualizaciones.
    - _Requirements: 6.1, 6.2_

  - [x] 6.2 Implementar cómputo de FID con torchmetrics
    - `torchmetrics.image.fid.FrechetInceptionDistance(feature=2048, normalize=True)`.
    - Tomar ≥2048 muestras reales del test sin reemplazo con semilla documentada (`Generator().manual_seed(42)`).
    - Generar ≥2048 muestras: `z ~ N(0, I)`, `x_gen = model.decode(z)`.
    - Convertir 28×28 grayscale a RGB 299×299 vía `repeat(1, 3, 1, 1)` (resize automático en torchmetrics).
    - Reportar `n_fid_real` y `n_fid_gen` en el dict resultado.
    - _Requirements: 6.3, 6.4_

  - [x] 6.3 FID sample-count guard
    - Antes de invocar `fid.compute()`, validar `n_real >= 2048 and n_gen >= 2048`.
    - Si no, lanzar excepción explícita que indique el déficit (qué lado y cuánto faltó).
    - Nunca reportar un FID computado con menos de 2048 muestras de cada lado.
    - _Requirements: 6.3, 6.5 | Properties: 9_

  - [x] 6.4 Renderizar `Metric_Mapping_Table` en celda Markdown
    - Tabla 3 columnas: Métrica clásica | Métrica sustituta | Justificación.
    - Filas: Accuracy → ELBO; Precision/Recall → Recon_BCE; F1 → KL_Divergence; calidad global → FID.
    - _Requirements: 6.6, 10.2_

  - [x] 6.5 Renderizar tabla comparativa de métricas (5 runs × 4 métricas)
    - Filas: Run_A1, Run_A2, Run_B1, Run_C1, Run_C2.
    - Columnas: ELBO, Recon_BCE, KL_Divergence, FID_Score.
    - ≥4 decimales por celda. Si alguna métrica falló, registrar `N/D` con nota al pie (referenciado por Req 8.8).
    - _Requirements: 6.7, 8.8_

- [x] 7. Sección 7 — Visualizaciones
  - [x] 7.1 Curvas de pérdida por run (Loss / Recon / KL — train + val)
    - Para cada run con `history` disponible (5 runs), 3 subplots compartiendo eje X (épocas), eje Y lineal.
    - Si `history is None` (run reanudado), warning silencioso y omitir.
    - _Requirements: 7.1, 7.10_

  - [x] 7.2 Norma L2 de gradientes por capa por época
    - Eje Y en escala logarítmica, una línea por capa, X = épocas.
    - Datos provenientes de `history["grad_norms_per_epoch"]` capturado en el primer batch de cada época.
    - _Requirements: 7.2, 7.10_

  - [x] 7.3 Reconstrucciones (8 originales + 8 reconstrucciones) por run
    - Sample fijo de 8 imágenes del test (mismo set para los 5 runs vía índice fijo / generador seedado).
    - `torchvision.utils.make_grid` 2 filas × 8 columnas, modelo en `sample=False`.
    - _Requirements: 6.1, 7.3, 7.10_

  - [x] 7.4 Muestras generadas 8×8 grid para Run_A1, Run_B1, Run_C1
    - `z ~ N(0, I)` con shape `(64, Nz)`, decodificar y `make_grid(nrow=8)`.
    - _Requirements: 7.4, 7.10_

  - [x] 7.5 Manifold latente 2D 20×20 para Run_A2 y Run_C2
    - Validación de parámetros antes del grid:
      - Inválidos (no numéricos, `min > max`, fuera de rango razonable) → fallback a `[-3, 3]`.
      - Degenerado válido (`min == max`, ej. `[0, 0]`) → aceptar y generar manifold de un único punto.
    - Construir grid `linspace(z_min, z_max, 20)²`, decodificar y mostrar como `make_grid(nrow=20)`.
    - _Requirements: 7.5, 7.10_

  - [x] 7.6 Interpolación lineal latente 1×10 para Run_A1 y Run_C1
    - Tomar dos imágenes de prueba de clases distintas, encodear (`sample=False`), interpolar `linspace(0, 1, 10)` entre los dos `μ`.
    - Decodificar los 10 puntos y mostrar en una fila.
    - _Requirements: 7.6, 7.10_

  - [x] 7.7 Scatter latente 2D para Run_A2 y Run_C2
    - Llamar `model.encode(x)` (no `model.forward`) sobre el conjunto de prueba para obtener `μ` sin reparametrizar ni decodificar.
    - `matplotlib.scatter` 2D coloreado por clase 0–9.
    - _Requirements: 7.7, 7.10_

  - [x] 7.8 t-SNE scatter para Run_A1 y Run_C1
    - Llamar `model.encode(x)` sobre el conjunto de prueba para obtener la matriz de `μ`.
    - Aplicar `sklearn.manifold.TSNE(n_components=2, perplexity=30, random_state=42)` sobre esa matriz.
    - Scatter 2D coloreado por clase 0–9.
    - _Requirements: 7.8, 7.10_

  - [x] 7.9 Etiquetas en español + try/except por figura
    - Cada figura: título, ejes (con unidades cuando aplique) y leyenda en español.
    - Cada función de visualización envuelta en try/except que imprime warning y continúa; si el warning falla, continuar silenciosamente.
    - _Requirements: 7.9, 7.10, 10.2_

- [x] 8. Sección 8 — Análisis crítico
  - [x] 8.1 Renderizar `Differences_Table` (8 filas × 4 columnas)
    - Filas: optimizador, decoder loss, número de iteraciones, inicialización de pesos, KL annealing, arquitectura CNN, activación oculta, hardware.
    - Columnas: Componente | Implementación del paper | Implementación propia | Justificación.
    - Cada fila identificable textualmente (ej. `#7 Activación oculta`) para que la justificación de Req 4.7 pueda citarla.
    - _Requirements: 8.3, 10.2_

  - [x] 8.2 Comparación cuantitativa Run_A1 vs Run_B1 (efecto del KL annealing)
    - Tabla 4 métricas (ELBO, Recon_BCE, KL, FID) ≥4 decimales.
    - Veredicto explícito por métrica: `mejora` / `empeora` / `sin cambio` con la dirección definida (ELBO ↑, Recon ↓, KL ↓, FID ↓).
    - _Requirements: 8.4, 10.2_

  - [x] 8.3 Comparación cuantitativa Run_A1 vs Run_C1 (efecto MLP→CNN)
    - Misma estructura que 8.2 con la dirección de mejora idéntica.
    - _Requirements: 8.5, 10.2_

  - [x] 8.4 Comparación cualitativa de manifolds Run_A2 / Run_C2 vs Figura 4 del paper
    - Evaluar al menos tres atributos observables: continuidad de transiciones entre clases, separación entre clases vecinas, nitidez visual.
    - Texto en español; referenciar las figuras producidas en 7.5.
    - _Requirements: 8.6, 10.2_

  - [x] 8.5 Discusión de ELBO numérico vs paper (3 componentes obligatorios)
    - (a) Rango aproximado del paper para la dimensión latente correspondiente, leído cualitativamente de la Figura 2.
    - (b) ELBO obtenido por el run propio (≥4 decimales).
    - (c) Razonamiento que conecta la diferencia con Adam vs Adagrad, early stopping (~30–80 épocas vs ~1667 equivalentes) y demás filas de la `Differences_Table`.
    - _Requirements: 8.7, 10.2_

  - [x] 8.6 Responder las 8 preguntas de reproducibilidad (Pregunta I … Pregunta VIII)
    - Una subsección Markdown por pregunta, en orden, cada una de 80–600 palabras.
    - Si alguna pregunta no puede responderse por falta de datos: declarar "Información no disponible" y justificar la causa en ≥40 palabras.
    - _Requirements: 8.1, 8.2, 10.2_

  - [x] 8.7 Manejo de N/D para métricas faltantes
    - Para cada celda de las tablas de 8.2 / 8.3 que no se haya podido calcular: registrar `N/D` y agregar nota al pie con el motivo (referenciada desde Req 6.7 / 8.8).
    - _Requirements: 8.8, 6.7_

- [x] 9. Sección X — Smoke check + pulido final del notebook
  - [x] 9.1 Insertar smoke check al final de la Sección 1 del notebook
    - Identidad numérica de `vae_loss`: con `mu = zeros((4, 20))`, `logvar = zeros((4, 20))`, `x = x_recon`, comprobar `kl ≈ 0` y `loss == recon + beta * kl` para `beta ∈ {0.0, 0.5, 1.0}` (propiedad 7).
    - `KLAnnealer(warmup=10, enabled=True)`: `get_beta(0)==0.0`, `get_beta(9)==0.9`, `get_beta(10)==1.0`, `get_beta(50)==1.0`. Con `enabled=False`: `get_beta(e)==1.0` para `e ∈ {0, 5, 50}` (propiedades 5, 6).
    - `EarlyStopping`: secuencia decreciente → `step` devuelve `False` y crea `.pt`; secuencia plana durante `patience+1` → devuelve `True`.
    - Shape validation MLP/CNN para `nz ∈ {2, 20}`: `x_recon.shape == (4, 1, 28, 28)`, `mu/logvar.shape == (4, nz)`, determinismo de `sample=False` (propiedades 2, 3, 4).
    - La celda se redacta al final del desarrollo pero se **coloca** al final de la Sección 1 en el notebook.
    - _Requirements: 5.2, 3.2, 3.3, 3.4, 5.4, 5.6, 2.1, 2.5, 2.6, 4.1, 4.4 | Properties: 2, 3, 4, 5, 6, 7_

  - [x] 9.2 Pulido final — idioma, identificadores, fallback CPU, índice
    - Revisión: todas las celdas Markdown, comentarios y títulos de figuras en español; todos los identificadores en inglés (Req 10.2, 10.3).
    - Verificar que el notebook se ejecuta de principio a fin sin excepciones no manejadas (Req 10.4).
    - Ejercicio del fallback CPU: forzar `torch.backends.mps.is_available = lambda: False` en una copia local y validar que el notebook finaliza igual (Req 10.5).
    - Verificar que la TOC (1.4) navega correctamente a las 8 secciones por anclas (Req 10.6).
    - _Requirements: 10.1, 10.2, 10.3, 10.4, 10.5, 10.6_

  - [x] 9.3 Checkpoint final
    - Asegurar que todas las aserciones in-line pasan, consultando al usuario si surgen dudas durante la verificación final.
    - Asegurar que `best_run_a1.pt`, `best_run_a2.pt`, `best_run_b1.pt`, `best_run_c1.pt`, `best_run_c2.pt` existen.
    - Asegurar que las 5 filas de la tabla 6.5 tienen valores numéricos (o `N/D` con nota al pie justificada).
    - _Requirements: 10.4, 10.7_

## Notes

- Todas las tareas son obligatorias. Las verificaciones distribuidas (1.5, 3.6, 4.5, 5.11) y el smoke check centralizado (9.1) cubren las correctness properties documentadas en `design.md`. Ninguna lleva el marcador `*`.
- Este proyecto adopta el patrón de smoke check centralizado (excepción documentada en `.kiro/skills/SKILL.md` para entregables tipo notebook): los tests/asserts de invariantes se concentran en task 9.1 al final de la Sección 1 del notebook, en lugar de distribuirse por task. La task 9.1 NO es opcional.
- Cada task referencia los requirements granulares de `requirements.md` y, donde aplique, las correctness properties de `design.md`.
- Los 5 runs (5.6 → 5.10) se ejecutan estrictamente en orden `A1 → A2 → B1 → C1 → C2` por la decisión confirmada #2 del design (detectar errores con MLP simple antes de variantes y CNN).
- El smoke check (9.1) se redacta al final pero se coloca físicamente al final de la Sección 1 en el notebook.
- La verificación FID de Req 6.5 vive en su propio subtask (6.3) para hacer explícita la propiedad 9.
- Cobertura de Correctness Properties (impl = implementación, check = verificación):
  - P1 → 2.2 (impl)
  - P2 → 3.1/4.1 (impl), 3.6/4.5/9.1 (check)
  - P3 → 3.2/4.2 (impl), 3.6/4.5/9.1 (check)
  - P4 → 3.1/4.1 (impl), 3.6/4.5/9.1 (check)
  - P5 → 5.2 (impl), 9.1 (check)
  - P6 → 5.2 (impl), 9.1 (check)
  - P7 → 5.1 (impl), 9.1 (check)
  - P8 → 5.11 (check)
  - P9 → 6.3 (impl)
  - P10 → 1.2 (impl), 1.5 (check)
- La cobertura de requirements es completa: Req 1→2.x, Req 2→3.x, Req 3→5.2 (annealer impl) / 5.4 (uso de β) / 5.6-5.10 (runs), Req 4→4.x, Req 5→5.x, Req 6→6.x, Req 7→7.x, Req 8→8.x, Req 9→1.x / 5.4 / 5.6-5.10 / 5.11, Req 10→1.4 / 5.5 / 9.x.
- La task 5.11 (reproducibility check) se ejecuta en su propia wave después de los 5 runs, NO en paralelo con runs activos. Razón: requiere reiniciar el kernel y eliminar `best_run_a1.pt`, side-effects que invalidarían cualquier run que estuviera ejecutándose simultáneamente.

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1"] },
    { "id": 1, "tasks": ["1.2"] },
    { "id": 2, "tasks": ["1.3", "1.5", "3.1", "4.1"] },
    { "id": 3, "tasks": ["1.4", "2.1", "3.2", "4.2"] },
    { "id": 4, "tasks": ["2.2", "3.3", "3.6", "4.5"] },
    { "id": 5, "tasks": ["2.3", "3.4", "4.3"] },
    { "id": 6, "tasks": ["2.4", "3.5", "4.4"] },
    { "id": 7, "tasks": ["5.1"] },
    { "id": 8, "tasks": ["5.2"] },
    { "id": 9, "tasks": ["5.3"] },
    { "id": 10, "tasks": ["5.4"] },
    { "id": 11, "tasks": ["5.5", "9.1"] },
    { "id": 12, "tasks": ["5.6"] },
    { "id": 13, "tasks": ["5.7"] },
    { "id": 14, "tasks": ["5.8"] },
    { "id": 15, "tasks": ["5.9"] },
    { "id": 16, "tasks": ["5.10"] },
    { "id": 17, "tasks": ["5.11"] },
    { "id": 18, "tasks": ["6.1", "7.1", "7.2", "7.3", "7.4", "7.5", "7.6", "7.7", "7.8"] },
    { "id": 19, "tasks": ["6.2", "7.9"] },
    { "id": 20, "tasks": ["6.3"] },
    { "id": 21, "tasks": ["6.4"] },
    { "id": 22, "tasks": ["6.5"] },
    { "id": 23, "tasks": ["8.1"] },
    { "id": 24, "tasks": ["8.2"] },
    { "id": 25, "tasks": ["8.3"] },
    { "id": 26, "tasks": ["8.4"] },
    { "id": 27, "tasks": ["8.5"] },
    { "id": 28, "tasks": ["8.6"] },
    { "id": 29, "tasks": ["8.7"] },
    { "id": 30, "tasks": ["9.2"] },
    { "id": 31, "tasks": ["9.3"] }
  ]
}
```

### Visual flow (Mermaid)

```mermaid
graph TD
    %% Section 1 — Configuración y reproducibilidad
    subgraph S1["Sección 1 — Configuración y reproducibilidad"]
        T1_1["1.1 set_seeds + orden estricto"]
        T1_2["1.2 setup_device cache + fallback"]
        T1_3["1.3 seed_worker + print_environment"]
        T1_4["1.4 TOC navegable"]
        T1_5["1.5 Smoke config"]
    end

    %% Section 2 — Pipeline de datos
    subgraph S2["Sección 2 — Pipeline de datos"]
        T2_1["2.1 get_dataloaders"]
        T2_2["2.2 Aserciones leakage + tamaños"]
        T2_3["2.3 Validaciones suaves (warnings)"]
        T2_4["2.4 Imprimir sizes + sample"]
    end

    %% Section 3 — MLP
    subgraph S3["Sección 3 — Arquitectura MLP"]
        T3_1["3.1 MlpVae"]
        T3_2["3.2 Validaciones runtime"]
        T3_3["3.3 parameter_breakdown helper"]
        T3_4["3.4 print(model) + tabla Nz=20"]
        T3_5["3.5 Justificación 5 componentes"]
        T3_6["3.6 Property checks MLP"]
    end

    %% Section 4 — CNN
    subgraph S4["Sección 4 — Arquitectura CNN"]
        T4_1["4.1 CnnVae"]
        T4_2["4.2 Validaciones runtime CNN"]
        T4_3["4.3 print(model) + tabla CNN"]
        T4_4["4.4 Justificación ReLU vs tanh"]
        T4_5["4.5 Property checks CNN"]
    end

    %% Section 5 — Entrenamiento
    subgraph S5["Sección 5 — Entrenamiento (5 runs)"]
        T5_1["5.1 vae_loss"]
        T5_2["5.2 KLAnnealer"]
        T5_3["5.3 EarlyStopping"]
        T5_4["5.4 train_run"]
        T5_5["5.5 ensure_run_complete"]
        T5_6["5.6 Run_A1 (MLP Nz=20)"]
        T5_7["5.7 Run_A2 (MLP Nz=2)"]
        T5_8["5.8 Run_B1 (MLP Nz=20 + annealing)"]
        T5_9["5.9 Run_C1 (CNN Nz=20)"]
        T5_10["5.10 Run_C2 (CNN Nz=2)"]
        T5_11["5.11 Reproducibility check"]
    end

    %% Section 6 — Inferencia
    subgraph S6["Sección 6 — Inferencia y métricas"]
        T6_1["6.1 evaluate_test L=10"]
        T6_2["6.2 FID con torchmetrics"]
        T6_3["6.3 FID sample-count guard"]
        T6_4["6.4 Metric_Mapping_Table"]
        T6_5["6.5 Tabla 5 runs × 4 métricas"]
    end

    %% Section 7 — Visualizaciones
    subgraph S7["Sección 7 — Visualizaciones"]
        T7_1["7.1 Curvas Loss/Recon/KL"]
        T7_2["7.2 Norma L2 gradientes (log Y)"]
        T7_3["7.3 Reconstrucciones 8+8"]
        T7_4["7.4 Muestras 8x8 (A1, B1, C1)"]
        T7_5["7.5 Manifold 20x20 (A2, C2)"]
        T7_6["7.6 Interpolación 1x10 (A1, C1)"]
        T7_7["7.7 Scatter latente (A2, C2)"]
        T7_8["7.8 t-SNE (A1, C1)"]
        T7_9["7.9 Spanish labels + try/except"]
    end

    %% Section 8 — Análisis crítico
    subgraph S8["Sección 8 — Análisis crítico"]
        T8_1["8.1 Differences_Table (8 filas)"]
        T8_2["8.2 A1 vs B1 con veredicto"]
        T8_3["8.3 A1 vs C1 con veredicto"]
        T8_4["8.4 Manifolds vs Figura 4"]
        T8_5["8.5 ELBO vs paper (3 componentes)"]
        T8_6["8.6 Preguntas I–VIII"]
        T8_7["8.7 N/D handling"]
    end

    %% Section X — Smoke + polish
    subgraph SX["Sección X — Smoke check + pulido final"]
        T9_1["9.1 Smoke check (al final de S1)"]
        T9_2["9.2 Pulido idioma + fallback CPU + TOC"]
        T9_3["9.3 Checkpoint final"]
    end

    %% Intra-section deps — S1
    T1_1 --> T1_2
    T1_2 --> T1_3
    T1_3 --> T1_4
    T1_1 --> T1_5
    T1_2 --> T1_5

    %% Intra-section deps — S2
    T1_3 --> T2_1
    T2_1 --> T2_2
    T2_2 --> T2_3
    T2_3 --> T2_4

    %% Intra-section deps — S3
    T1_2 --> T3_1
    T3_1 --> T3_2
    T3_2 --> T3_3
    T3_3 --> T3_4
    T3_4 --> T3_5
    T3_2 --> T3_6

    %% Intra-section deps — S4
    T1_2 --> T4_1
    T4_1 --> T4_2
    T3_3 --> T4_3
    T4_2 --> T4_3
    T4_3 --> T4_4
    T4_2 --> T4_5

    %% Intra-section deps — S5
    T3_2 --> T5_1
    T4_2 --> T5_1
    T5_1 --> T5_2
    T5_2 --> T5_3
    T5_3 --> T5_4
    T5_4 --> T5_5
    T5_5 --> T5_6
    T5_6 --> T5_7
    T5_7 --> T5_8
    T5_8 --> T5_9
    T5_9 --> T5_10
    T5_10 --> T5_11

    %% Intra-section deps — S6
    T5_10 --> T6_1
    T6_1 --> T6_2
    T6_2 --> T6_3
    T6_3 --> T6_4
    T6_4 --> T6_5

    %% Intra-section deps — S7
    T5_10 --> T7_1
    T5_10 --> T7_2
    T5_10 --> T7_3
    T5_10 --> T7_4
    T5_10 --> T7_5
    T5_10 --> T7_6
    T5_10 --> T7_7
    T5_10 --> T7_8
    T7_1 --> T7_9
    T7_2 --> T7_9
    T7_3 --> T7_9
    T7_4 --> T7_9
    T7_5 --> T7_9
    T7_6 --> T7_9
    T7_7 --> T7_9
    T7_8 --> T7_9

    %% Intra-section deps — S8
    T6_5 --> T8_1
    T7_9 --> T8_1
    T8_1 --> T8_2
    T8_2 --> T8_3
    T8_3 --> T8_4
    T8_4 --> T8_5
    T8_5 --> T8_6
    T8_6 --> T8_7

    %% Intra-section deps — SX (smoke + polish at the end)
    T5_4 --> T9_1
    T3_2 --> T9_1
    T4_2 --> T9_1
    T8_7 --> T9_2
    T9_1 --> T9_2
    T9_2 --> T9_3
```
