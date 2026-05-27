# Design

## Overview

El proyecto implementa el VAE de Kingma & Welling (2013) en PyTorch, entrenado sobre MNIST, entregado como un único Jupyter Notebook (Req 10). El sistema cubre cinco entrenamientos (Runs A1, A2, B1, C1, C2) que combinan dos arquitecturas (MLP fiel al paper y CNN como mejora) con dos dimensionalidades latentes (Nz=2 para visualización, Nz=20 para métricas) y una variante con KL annealing.

Las decisiones más importantes:
- Loss = Recon_BCE + β·KL minimizada con Adam (lr=1e-3); ELBO = -Loss reportado al usuario.
- Reparametrization controlado por parámetro `sample: bool` en `forward()` (no por `train()/eval()`).
- log-varianza como parametrización (fiel al paper, eqs. 11/12).
- TensorBoard como sistema de logging primario, listas Python como secundario para visualizaciones.
- 5 runs ejecutados secuencialmente; pesos guardados en archivos `.pt` separados por run.

## Architecture

La arquitectura general del flujo de datos es:

```
MNIST raw → Data_Pipeline → DataLoader (50K/10K/10K)
                                ↓
                        VAE_Model (MLP o CNN)
                        encoder → (μ, log σ²)
                              ↓ reparametrization
                              z (sample=True) o μ (sample=False)
                              ↓
                        decoder → x̂ (sigmoid)
                                ↓
                        Loss = Recon_BCE + β · KL_Divergence
                                ↓
                Training_Loop ←→ EarlyStopping + KLAnnealer
                                ↓
                Best weights .pt → Inference_Module → métricas
                                ↓
                                ↓ → Visualization_Module
                                ↓ → Critical_Analysis
```

### Mapeo notebook → requirements

El notebook tendrá 8 secciones (Req 10.1) que mapean a los requirements así:

| Sección notebook | Requirements satisfechos |
|------------------|--------------------------|
| 1. Configuración y reproducibilidad | Req 9 (todos) + Req 10.4, 10.6 |
| 2. Pipeline de datos | Req 1 (todos) |
| 3. Arquitectura MLP | Req 2 (todos) |
| 4. Arquitectura CNN | Req 4 (todos) |
| 5. Entrenamiento (5 runs) | Req 3 (todos) + Req 5 (todos) + Req 9.6, 9.7 + Req 10.7 |
| 6. Inferencia y métricas | Req 6 (todos) |
| 7. Visualizaciones | Req 7 (todos) |
| 8. Análisis crítico | Req 8 (todos) |

### Tabla de contenidos del notebook (Req 10.6)

La primera celda del notebook es Markdown y contiene un índice con enlaces ancla navegables a las 8 secciones. Cada sección expone un anchor `<a id="..."></a>` adyacente a su título para que los enlaces funcionen sin dependencias externas:

```markdown
# Proyecto Final — VAE (Auto-Encoding Variational Bayes)

## Tabla de contenidos
1. [Configuración y reproducibilidad](#config)
2. [Pipeline de datos](#data)
3. [Arquitectura MLP](#mlp)
4. [Arquitectura CNN](#cnn)
5. [Entrenamiento (Run_A1, Run_A2, Run_B1, Run_C1, Run_C2)](#train)
6. [Inferencia y métricas](#infer)
7. [Visualizaciones](#viz)
8. [Análisis crítico](#analysis)
```

Los headers de cada sección incluyen el anchor correspondiente: `## 1. Configuración y reproducibilidad <a id="config"></a>`.

### Esquema de TensorBoard logging

| Tag | Tipo | Frecuencia | Valor | Requirement |
|-----|------|------------|-------|-------------|
| `train/loss` | scalar | por época | mean Loss train | 5.10 |
| `train/elbo` | scalar | por época | -train/loss | 5.10 |
| `train/recon` | scalar | por época | mean Recon_BCE train | 5.10 |
| `train/kl` | scalar | por época | mean KL_Divergence train | 5.10 |
| `val/loss` | scalar | por época | mean Loss val | 5.10 |
| `val/elbo` | scalar | por época | -val/loss | 5.10 |
| `val/recon` | scalar | por época | mean Recon_BCE val | 5.10 |
| `val/kl` | scalar | por época | mean KL_Divergence val | 5.10 |
| `train/beta` | scalar | por época (Run_B1) | β actual | 3.5 |
| `train/grad_l2/<layer>` | scalar | por época | norma L2 gradiente | 7.2 (también en listas Python) |
| `hparams` | hparams | una vez al inicio | dict de config | 9.6 |

Cada run usa su propio `SummaryWriter(f"runs/{run_name}")` para que sean separables en TensorBoard UI.

### Diagrama de secuencia (un run)

```
User → Notebook
  Notebook → set_seeds(42)
  Notebook → setup_device()
  Notebook → get_dataloaders()
  Notebook → model = MlpVae(nz=20)
  Notebook → annealer = KLAnnealer(enabled=False)
  Notebook → history = train_run(model, ..., "run_a1", ...)
    train_run → optimizer = Adam(lr=1e-3)
    train_run → early_stop = EarlyStopping(patience=15, min_delta=0.5)
    train_run → writer = SummaryWriter("runs/run_a1")
    loop epoch ∈ [0, max_epochs):
      train_run → beta = annealer.get_beta(epoch) = 1.0
      train_run → forward + backward + step (sample=True)
      train_run → eval val (sample=True)
      train_run → writer.add_scalar(...)
      train_run → if early_stop.step(val_loss): break
    train_run → early_stop.restore(model)
  Notebook → metrics = evaluate_test(model, test_loader)
  Notebook → visualizations(model, history, metrics)
```

### Constraints

#### Hardware
- Mac Pro M4, 16 GB RAM, MPS backend.
- MNIST + DataLoaders + 5 modelos < 2 GB RAM esperado.
- Tiempo estimado por run con early stopping: 5-15 min en MPS.

#### Frameworks
- PyTorch 2.x (requerido para `torch.mps.manual_seed`).
- torchmetrics ≥ 1.0 (para FID).
- torchvision (datasets MNIST + utils.make_grid).
- matplotlib, numpy, scikit-learn (TSNE).

**Versiones exactas verificadas funcionalmente** (ver `requirements.txt` en la raíz del proyecto para el listado completo):

| Paquete | Versión |
|---------|---------|
| Python | 3.12.13 |
| PyTorch | 2.12.0 (MPS) |
| torchvision | 0.27.0 |
| torchmetrics | 1.9.0 |
| numpy | 2.4.6 |
| scikit-learn | 1.8.0 |
| matplotlib | 3.10.9 |
| pandas | 3.0.3 |
| tensorboard | 2.20.0 |
| JupyterLab | 4.5.7 |

Notas de compatibilidad:
- **numpy 2.x**: APIs deprecadas de numpy 1.x (ej. `np.float`, `np.int`) eliminadas. El código del notebook usa APIs modernas (`np.float64`, `np.int64`) o tipos nativos de Python.
- **PyTorch 2.12 + MPS**: `torch.use_deterministic_algorithms(True, warn_only=True)` es obligatorio (no `warn_only=False`); algunas reducciones en MPS aún no son deterministas y emitirían `RuntimeError` sin esta combinación.
- **pandas 3.x**: API distinta a pandas 2.x. El notebook minimiza el uso de pandas (solo para tablas Markdown opcionales en sección 6); donde aplica, se prefiere `display(DataFrame.to_markdown())` que es estable.

#### Tiempo
- 5 runs × 5-15 min = 25-75 min total de cómputo.
- Tiempo total de entrega (incluyendo desarrollo, debugging, escritura): no especificado por el usuario.

#### Reproducibilidad
- Bit-exact en CPU (6 decimales).
- Hasta 4 decimales en MPS por non-determinism inherente (Req 9.7).

## Components and Interfaces

### Reproducibility_Module

**Propósito**: Fijar seeds y configurar determinismo (Req 9).

**API**:
```python
def set_seeds(seed: int = 42) -> None: ...
def setup_device() -> torch.device: ...  # MPS si disponible, else CPU; cachea resultado
def seed_worker(worker_id: int) -> None: ...  # para DataLoader workers
def print_environment() -> None: ...  # imprime tabla de versiones/device/seed
```

(Los `torch.Generator` con semilla se construyen inline donde se necesitan — `Data_Pipeline` los crea localmente vía `torch.Generator().manual_seed(seed)`. No se expone una función helper dedicada porque solo se usa en un sitio.)

**Orden estricto de ejecución** (Req 9.1, 9.2):
1. `set_seeds(42)` — antes de cualquier operación tensorial
2. `torch.use_deterministic_algorithms(True, warn_only=True)` — (Req 9.2)
3. `setup_device()` → guarda en variable global `DEVICE` (cacheada, no se reintenta)
4. `print_environment()` — imprime tabla con PyTorch version, torchmetrics version, Device, Seed=42, Deterministic=True (Req 9.4)
5. Cualquier creación de DataLoader/modelo/optimizador después de este punto.

**Detalle de seeding** (Req 9.1):
```python
def set_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
```

**Detalle de `setup_device()` con caching y fallback robusto** (Req 9.5, Req 10.5):

```python
_DEVICE_CACHE: torch.device | None = None  # módulo-global

def setup_device() -> torch.device:
    """Detecta y cachea el device. NO reintenta MPS una vez detectada su indisponibilidad
    (Req 10.5). Si el fallback a CPU también falla, imprime el último estado intentado
    antes de abortar (Req 9.5)."""
    global _DEVICE_CACHE
    if _DEVICE_CACHE is not None:
        return _DEVICE_CACHE  # Req 10.5: no reintentar MPS
    
    last_attempted = "unknown"
    try:
        if torch.backends.mps.is_available():
            last_attempted = "mps"
            _DEVICE_CACHE = torch.device("mps")
        else:
            last_attempted = "cpu"
            _DEVICE_CACHE = torch.device("cpu")
        return _DEVICE_CACHE
    except Exception as e:
        # Caso edge muy improbable: ni MPS ni CPU disponibles, o fallo en el registro.
        # Req 9.5: imprimir último estado intentado antes de abortar.
        print(f"⚠️ Falla al configurar device. Último intentado: {last_attempted!r}. "
              f"Causa: {e}")
        raise
```

Una vez cacheado, cualquier llamada posterior a `setup_device()` devuelve el mismo `torch.device` sin reintentar MPS, satisfaciendo Req 10.5 ("THE Notebook SHALL forzar el fallback inmediato a CPU para cualquier intento posterior de usar MPS dentro de la misma ejecución").

### Data_Pipeline

**Propósito**: Cargar MNIST con split 50K/10K/10K reproducible (Req 1).

**API**:
```python
def get_dataloaders(
    batch_size: int = 128,
    val_size: int = 10_000,
    seed: int = 42,
    num_workers: int = 0,  # 0 para MPS evita issues
) -> tuple[DataLoader, DataLoader, DataLoader]: ...
```

**Implementación**:
1. Cargar `MNIST(train=True)` (60K) y `MNIST(train=False)` (10K) con `transforms.ToTensor()` (Req 1.1).
2. Crear generador `g_split = torch.Generator().manual_seed(seed)` para `random_split` (Req 1.2).
3. `train_subset, val_subset = random_split(train_full, [50_000, 10_000], generator=g_split)`.
4. **Aserciones estrictas (abortan ejecución)** — Req 1.6 y primera parte de Req 1.7:
   - `set(train_subset.indices) & set(val_subset.indices)` debe ser vacío → `AssertionError` (Req 1.6).
   - `len(train_subset) == 50_000`, `len(val_subset) == 10_000`, `len(test) == 10_000` → `AssertionError` (Req 1.7 primera parte).
5. DataLoaders independientes con generators dedicados (Req 1.4, 1.5, 9.3) — los tres loaders reciben su propio `generator` con semilla 42 y `worker_init_fn` para garantizar secuencias de batches idénticas entre ejecuciones, incluso aunque val/test usen `shuffle=False`:
   ```python
   def _make_gen(seed: int) -> torch.Generator:
       return torch.Generator().manual_seed(seed)

   train_loader = DataLoader(train_subset, batch_size=128, shuffle=True,
                              generator=_make_gen(seed),
                              worker_init_fn=seed_worker)
   val_loader = DataLoader(val_subset, batch_size=128, shuffle=False,
                            generator=_make_gen(seed),
                            worker_init_fn=seed_worker)
   test_loader = DataLoader(test, batch_size=128, shuffle=False,
                             generator=_make_gen(seed),
                             worker_init_fn=seed_worker)
   ```
   Cada generator se construye fresco para evitar estado compartido entre loaders (Req 1.4 "su propio dataset, sampler y generador").
6. **Validaciones posteriores suaves (warnings, no abortan)** — segunda parte de Req 1.7:
   Una vez que las aserciones de tamaño pasan, las verificaciones siguientes se reportan como `warnings.warn(...)` y NO abortan:
   - Verificación de `dtype` del tensor de ejemplo (esperado `torch.float32`).
   - Verificación de `shape` del tensor de ejemplo (esperado `(1, 28, 28)`).
   - Verificación de `min/max` del tensor de ejemplo (esperado en `[0.0, 1.0]`).
   
   Estas son las validaciones que Req 1.8 pide imprimir; si alguna no cumple lo esperado, se imprime warning pero el pipeline finaliza correctamente. Esto da robustez frente a cambios menores en `torchvision` sin sacrificar las garantías de tamaño y leakage.
7. Imprimir tamaños y un ejemplo de tensor (shape, dtype, min, max) (Req 1.8).

**Decisión técnica — num_workers=0**: MPS tiene issues conocidos con multi-worker DataLoaders en algunas versiones de PyTorch. En M4 con MNIST (que cabe completo en memoria), el costo de num_workers=0 es despreciable y elimina una fuente de no-determinismo. Se documenta esta decisión.

### MLP_Model

**Propósito**: Implementar el VAE MLP del paper (Apéndice C, eqs. 11 y 12) (Req 2).

**Arquitectura**:

```
Encoder:
  x: (B, 1, 28, 28)
  → flatten → (B, 784)
  → Linear(784, 500) + tanh → (B, 500)
  → branch:
      μ:      Linear(500, Nz)        → (B, Nz)
      log σ²: Linear(500, Nz)        → (B, Nz)

Reparametrization (sample=True):
  ε ~ N(0, I), shape (B, Nz)
  σ = exp(0.5 · log σ²)
  z = μ + σ · ε

Reparametrization (sample=False):
  z = μ

Decoder:
  z: (B, Nz)
  → Linear(Nz, 500) + tanh → (B, 500)
  → Linear(500, 784) + sigmoid → (B, 784)
  → reshape → (B, 1, 28, 28)
```

**Conteo de parámetros (Nz=20)**:

| Capa | Pesos | Sesgos | Total |
|------|-------|--------|-------|
| `enc_fc1` (784→500) | 392,000 | 500 | 392,500 |
| `enc_mu` (500→20) | 10,000 | 20 | 10,020 |
| `enc_logvar` (500→20) | 10,000 | 20 | 10,020 |
| `dec_fc1` (20→500) | 10,000 | 500 | 10,500 |
| `dec_fc2` (500→784) | 392,000 | 784 | 392,784 |
| **Total** | | | **815,824** |

**Conteo de parámetros (Nz=2)**: `enc_mu`/`enc_logvar` cambian de 10,020 a 1,002; `dec_fc1` cambia de 10,500 a 1,500. Total: **789,786**.

**API**:
```python
class MlpVae(nn.Module):
    def __init__(self, nz: int):
        if not isinstance(nz, int) or nz <= 0:
            raise ValueError(f"nz must be positive int, got {nz}")
        super().__init__()
        self.nz = nz
        # capas como arriba
    
    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """x: (B, 1, 28, 28) → (mu, logvar) cada uno (B, nz).
        Valida shape de salida (Req 2.1)."""
        # ... aplicar Linear(784→500), tanh, Linear(500→nz) × 2
        # Validación post-encoder:
        expected = (x.size(0), self.nz)
        if mu.shape != expected or logvar.shape != expected:
            raise RuntimeError(
                f"Encoder produced wrong shape. Expected mu={expected}, "
                f"logvar={expected}. Got mu={tuple(mu.shape)}, "
                f"logvar={tuple(logvar.shape)}"
            )
        return mu, logvar
    
    def reparameterize(self, mu: Tensor, logvar: Tensor, sample: bool) -> Tensor:
        if sample:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + std * eps
        return mu
    
    def decode(self, z: Tensor) -> Tensor:
        """z: (B, nz) → x_recon: (B, 1, 28, 28)"""
    
    def forward(self, x: Tensor, sample: bool = True) -> tuple[Tensor, Tensor, Tensor]:
        """Returns (x_recon, mu, logvar)"""
        if x.shape[1:] != (1, 28, 28):
            raise ValueError(f"Expected (B,1,28,28), got {x.shape}")
        if x.min() < 0 or x.max() > 1:
            raise ValueError(f"Expected x ∈ [0,1], got [{x.min()},{x.max()}]")
        mu, logvar = self.encode(x)  # incluye validación de shape
        z = self.reparameterize(mu, logvar, sample)
        x_recon = self.decode(z)
        return x_recon, mu, logvar
```

**Justificación arquitectónica** (Req 2.10) — celda Markdown con 5 componentes:
1. **Linear(784→500)** — paper Apéndice C; capacidad suficiente para MNIST.
2. **`tanh`** — paper eq. 11/12 (no ReLU); evita activaciones muertas con Adam.
3. **`sigmoid` en salida** — Bernoulli MLP del paper (eq. 11); restringe x̂ ∈ [0,1].
4. **Parametrización log-varianza** — paper eq. 9; estable para σ > 0 sin softplus.
5. **Reparametrization trick** — paper eq. 4 y sección 2.4; permite gradientes a través del sampling.

**Helper compartido — desglose de parámetros con validación de suma** (Req 2.9, Req 4.6):

```python
def parameter_breakdown(model: nn.Module) -> list[dict]:
    """Devuelve filas con (layer_name, param_count, percentage).
    Valida que la suma de porcentajes caiga en [99.99, 100.01]."""
    rows = []
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        pct = round(100.0 * p.numel() / total, 2)  # 2 decimales (Req 2.9, 4.6)
        rows.append({"layer": name, "count": p.numel(), "pct": pct})
    pct_sum = sum(r["pct"] for r in rows)
    assert 99.99 <= pct_sum <= 100.01, (
        f"Sum of percentages out of tolerance: {pct_sum} ∉ [99.99, 100.01]"
    )
    rows.append({"layer": "TOTAL", "count": total, "pct": pct_sum})
    return rows
```

Esta función se usa tanto en `MLP_Model` (Req 2.9) como en `CNN_Model` (Req 4.6). La aserción sobre `pct_sum` es la verificación de salud documentada en Testing Strategy.

### CNN_Model

**Propósito**: Mejora arquitectónica con encoder/decoder convolucional (Req 4). Diferencia #6 y #7 de Differences_Table.

**Decisión arquitectónica**: Tras research (`research/cnn-architecture.md`), se adoptó la arquitectura del CVAE canónico de TensorFlow, descartando la propuesta inicial con capa Linear extra (~1.66M params) en favor de una arquitectura más eficiente (~229K params) y más cercana al estándar de la literatura.

**Arquitectura**:

```
Encoder:
  x: (B, 1, 28, 28)
  → Conv2d(1, 32, k=3, s=2, p=1) + ReLU  → (B, 32, 14, 14)
  → Conv2d(32, 64, k=3, s=2, p=1) + ReLU → (B, 64, 7, 7)
  → flatten → (B, 64·7·7=3136)
  → branch:
      μ:      Linear(3136, Nz)
      log σ²: Linear(3136, Nz)

Reparametrization: idéntica a MLP_Model (mismo método, mismo parámetro `sample`)

Decoder:
  z: (B, Nz)
  → Linear(Nz, 3136) + ReLU → (B, 3136)
  → reshape → (B, 64, 7, 7)
  → ConvTranspose2d(64, 32, k=3, s=2, p=1, output_padding=1) + ReLU → (B, 32, 14, 14)
  → ConvTranspose2d(32, 1,  k=3, s=2, p=1, output_padding=1) + sigmoid → (B, 1, 28, 28)
```

**Conteo de parámetros (Nz=20)**:

| Capa | Total |
|------|-------|
| `enc_conv1` (1→32, 3×3) | 320 |
| `enc_conv2` (32→64, 3×3) | 18,496 |
| `enc_mu` (3136→20) | 62,740 |
| `enc_logvar` (3136→20) | 62,740 |
| `dec_fc` (20→3136) | 65,856 |
| `dec_deconv1` (64→32, 3×3) | 18,464 |
| `dec_deconv2` (32→1, 3×3) | 289 |
| **Total** | **228,905** |

**Conteo de parámetros (Nz=2)**: 59,525 (las capas mu/logvar/dec_fc cambian dramáticamente con Nz).

**Decisiones técnicas**:
- `output_padding=1` necesario para que `ConvTranspose2d` con stride=2 produzca exactamente 14→28 y 7→14 en MNIST (sin esto, salida sería 13 y 25).
- `kernel_size=3, padding=1` — tamaño estándar para CNN sobre MNIST; preserva borders sin overshoot.
- **No BatchNorm**: best practice documentado para VAEs (TensorFlow tutorial oficial). La estocasticidad del muestreo combinada con BN puede inestabilizar el entrenamiento.
- **2 capas conv son suficientes** para MNIST 28×28; agregar más no aporta y aumenta el riesgo de overfitting.
- **Sin capa Linear extra** entre Flatten y mu/logvar — directo a las proyecciones, siguiendo el estándar canónico.
- **ReLU vs tanh**: fiel a la diferencia #7 declarada. ReLU es más eficiente, evita saturación y es estándar en arquitecturas convolucionales modernas. Justificación detallada en celda Markdown (Req 4.7).
- **Comparación con MLP fiel**: CNN tiene ~228K params vs ~815K del MLP — esta diferencia (CNN siendo más eficiente en parámetros además de explorar dimensión espacial) es un resultado interesante para el análisis crítico.

**API**: idéntica a `MlpVae` — mismo método `forward(x, sample: bool = True)` con la misma semántica para `sample` (cuando `sample=True` aplica el reparametrization trick `z = μ + exp(0.5·logvar)·ε` con ε ~ N(0,I); cuando `sample=False` fija `z = μ` para reconstrucciones determinísticas, independiente de `train()/eval()`). Mismas validaciones de input shape/range. Misma validación post-encoder que verifica que μ y log σ² tienen forma exacta `(batch, Nz)` lanzando `RuntimeError` si no coincide (Req 4.1). Mismo helper `parameter_breakdown` para el desglose con verificación de suma `pct_sum ∈ [99.99, 100.01]` (Req 4.6).

### KLAnnealer

**Propósito**: β scheduler lineal para Run B1 (Req 3).

**API**:
```python
class KLAnnealer:
    def __init__(self, warmup_epochs: int = 10, enabled: bool = True):
        self.warmup_epochs = warmup_epochs
        self.enabled = enabled
    
    def get_beta(self, epoch: int) -> float:
        if not self.enabled:
            return 1.0
        if epoch < self.warmup_epochs:
            return epoch / self.warmup_epochs  # 0.0, 0.1, ..., 0.9
        return 1.0
```

**Validación**: si `enabled=True` y `max_epochs < warmup_epochs`, lanzar `ValueError` antes de iniciar Training_Loop (Req 3.6).

**Mapeo a runs** (Req 3.4):
- Run A1, A2, C1, C2: `KLAnnealer(enabled=False)` → β=1.0 siempre
- Run B1: `KLAnnealer(warmup_epochs=10, enabled=True)`

### EarlyStopping

**Propósito**: Detener entrenamiento si Loss validación no mejora (Req 5.4, 5.6, 5.7).

**API**:
```python
class EarlyStopping:
    def __init__(self, patience: int = 15, min_delta: float = 0.5,
                 checkpoint_path: str = "best_run.pt"):
        self.patience = patience
        self.min_delta = min_delta
        self.checkpoint_path = checkpoint_path
        self.best_loss = float("inf")
        self.counter = 0
        self.best_epoch = -1
    
    def step(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        """Returns True si debe detenerse"""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.counter = 0
            torch.save(model.state_dict(), self.checkpoint_path)  # Req 5.6
            return False
        self.counter += 1
        return self.counter >= self.patience
    
    def restore(self, model: nn.Module) -> None:
        model.load_state_dict(torch.load(self.checkpoint_path))  # Req 5.7
```

### Training_Loop

**Propósito**: Bucle de entrenamiento por run (Req 5).

**API**:
```python
def vae_loss(x_recon: Tensor, x: Tensor, mu: Tensor, logvar: Tensor,
             beta: float) -> tuple[Tensor, Tensor, Tensor]:
    """Returns (loss, recon_bce, kl_divergence) — todos escalares"""
    # Recon: BCE sum sobre píxeles, mean sobre batch
    recon = F.binary_cross_entropy(
        x_recon.view(x.size(0), -1), x.view(x.size(0), -1),
        reduction='sum'
    ) / x.size(0)
    # KL closed-form (paper eq. 10): -0.5 * sum(1 + logvar - mu² - exp(logvar))
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
    loss = recon + beta * kl
    return loss, recon, kl


def train_run(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    annealer: KLAnnealer,
    run_name: str,
    max_epochs: int = 200,
    patience: int = 15,
    min_delta: float = 0.5,
    lr: float = 1e-3,
) -> dict:
    """Returns dict con métricas por época y mejores pesos."""
```

**Loop completo**:
```python
optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0)
early_stop = EarlyStopping(patience, min_delta, f"best_{run_name}.pt")
writer = SummaryWriter(f"runs/{run_name}")
history = {"train_loss": [], "val_loss": [], ...}  # listas para visualizaciones

# Logging hiperparámetros (Req 9.6)
writer.add_hparams({
    "Nz": model.nz, "lr": lr, "batch_size": 128,
    "max_epochs": max_epochs, "patience": patience, "min_delta": min_delta,
    "annealer_enabled": annealer.enabled,
    "annealer_warmup": annealer.warmup_epochs,
}, {})

for epoch in range(max_epochs):
    beta = annealer.get_beta(epoch)
    
    # === train ===
    model.train()
    train_metrics = {"loss": [], "recon": [], "kl": []}
    for batch_idx, (x, _) in enumerate(train_loader):
        x = x.to(DEVICE)
        optimizer.zero_grad()
        x_recon, mu, logvar = model(x, sample=True)
        loss, recon, kl = vae_loss(x_recon, x, mu, logvar, beta)
        loss.backward()
        # Captura gradientes L2 por capa solo en primer batch (visualización)
        if batch_idx == 0:
            grad_norms = {n: p.grad.norm(2).item()
                          for n, p in model.named_parameters() if p.grad is not None}
            history["grad_norms_per_epoch"].append(grad_norms)
        optimizer.step()
        # acumular metrics...
    
    # === val ===
    model.eval()
    with torch.no_grad():
        val_metrics = {"loss": [], "recon": [], "kl": []}
        for x, _ in val_loader:
            x = x.to(DEVICE)
            x_recon, mu, logvar = model(x, sample=True)  # Req 6.1: sample=True para metrics
            loss, recon, kl = vae_loss(x_recon, x, mu, logvar, beta)
            # acumular...
    
    # === log ===
    writer.add_scalar("train/beta", beta, epoch)  # Req 3.5
    writer.add_scalar("train/loss", train_loss_mean, epoch)  # Req 5.10
    writer.add_scalar("train/elbo", -train_loss_mean, epoch)
    # ... etc, y val/*
    
    # === early stopping ===
    if early_stop.step(val_loss_mean, model, epoch):
        print(f"Early stopping at epoch {epoch}")
        break

early_stop.restore(model)  # Req 5.7
return history
```

**Orquestador `ensure_run_complete` (Req 10.7)** — wrapper que reconcilia la reanudación del notebook a mitad del flujo. Si los pesos `.pt` ya existen, los carga sin reentrenar; si no, entrena, guarda y continúa sin intervención manual:

```python
def ensure_run_complete(
    run_name: str,
    model_factory: Callable[[], nn.Module],
    train_loader: DataLoader,
    val_loader: DataLoader,
    annealer: KLAnnealer,
    **train_kwargs,
) -> tuple[nn.Module, dict | None]:
    """
    Garantiza que un run esté listo para inferencia (Req 10.7).
    
    - Si `best_{run_name}.pt` existe → carga pesos, retorna (model, None).
    - Si no existe → entrena desde cero, guarda pesos, retorna (model, history).
    
    El llamador puede inspeccionar el segundo elemento del tuple para saber si
    hay history disponible para visualizaciones (curvas de loss, gradient norms);
    si es None, esas visualizaciones se omiten con warning (Req 7.10).
    """
    model = model_factory()
    ckpt_path = f"best_{run_name}.pt"
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
        return model, None  # history no disponible al reanudar
    history = train_run(
        model, train_loader, val_loader, annealer, run_name, **train_kwargs
    )
    return model, history
```

La sección 5 del notebook invoca `ensure_run_complete` para los 5 runs en lugar de llamar directamente a `train_run`. Esto satisface Req 10.7 ("entrenar el run desde cero, guardar los pesos resultantes y continuar la ejecución sin requerir intervención manual") sin requerir que el usuario decida manualmente si reentrenar.

### Inference_Module

**Propósito**: Calcular métricas finales sobre test (Req 6).

**API**:
```python
def evaluate_test(
    model: nn.Module,
    test_loader: DataLoader,
    n_fid_samples: int = 2048,
    n_elbo_samples: int = 10,  # L=10 para reducir varianza en test
) -> dict:
    """Returns {'loss', 'elbo', 'recon_bce', 'kl', 'fid'}"""
```

**Decisión sobre L (samples por datapoint)**:
- **Training**: L=1 (paper, eq. 7) — máxima eficiencia, varianza absorbida por el batch.
- **Test (reportar ELBO final)**: L=10 — promediar 10 muestras por datapoint reduce varianza del estimador Monte Carlo y produce un valor de ELBO más estable y reproducible para reportar. Esta diferencia respecto al paper (que evalúa con L=1) se documenta en la sección de análisis crítico como una decisión metodológica (no como diferencia arquitectónica).

**Flujo**:
1. `model.eval()` + `torch.no_grad()` (Req 6.1).
2. Iterar test_loader; para cada batch hacer 10 forward passes con `sample=True` y promediar Loss/Recon/KL → promedio sobre L=10 → promedio sobre N=10000 muestras.
3. `elbo = -loss` (signo positivo del lower bound).
4. **FID computation** (Req 6.3, 6.4, 6.5):
   - Usar `torchmetrics.image.fid.FrechetInceptionDistance(feature=2048, normalize=True)`.
   - Recolectar 2048 imágenes reales del test (`torch.utils.data.Subset` con seed fija).
   - Generar 2048 muestras: `z ~ N(0,I)`, `x_gen = model.decode(z)`.
   - Convertir a RGB 299×299: `x.repeat(1, 3, 1, 1)` luego resize automático por torchmetrics.
   - `fid.update(real_imgs, real=True)`, `fid.update(gen_imgs, real=False)`.
   - `fid_score = fid.compute()`.

**Decisión técnica — torchmetrics vs pytorch-fid**: `torchmetrics` se eligió porque (a) es programático (no requiere guardar imágenes en disco), (b) integra con el flujo del notebook, (c) maneja el resize internamente, (d) tiene `normalize=True` que acepta floats en [0,1] directamente.

### Visualization_Module

**Propósito**: Generar las figuras requeridas (Req 7).

**Layouts y APIs**:

| Visualización | API | Layout | Aplicable a runs |
|---------------|-----|--------|------------------|
| Curvas de pérdida (Req 7.1) | `matplotlib` 3 subplots | Loss / Recon / KL × (train, val) | Todos los runs |
| Norma L2 gradientes (Req 7.2) | `matplotlib`, eje Y log | Una línea por capa, X = épocas | Todos los runs |
| Reconstrucciones (Req 7.3) | `torchvision.utils.make_grid` | 2 filas × 8 cols (orig / recon) | Todos los runs |
| Muestras generadas (Req 7.4) | `make_grid` | 8×8 grid | Run_A1, B1, C1 |
| Manifold latente 2D (Req 7.5) | grid en latente decodificado | 20×20 grid, [-3, 3]² | Run_A2, C2 |
| Interpolación (Req 7.6) | linspace en latente | 1×10 grid | Run_A1, C1 |
| Scatter latente 2D (Req 7.7) | `matplotlib.scatter` | 2D, 10 colores por clase | Run_A2, C2 |
| t-SNE latente (Req 7.8) | `sklearn.manifold.TSNE` + scatter | 2D, 10 colores por clase | Run_A1, C1 |

**Detalles**:
- **Manifold 2D** (Req 7.5): `z = torch.tensor([[zx, zy]] for zx,zy in product(linspace(z_min,z_max,20), linspace(z_min,z_max,20)))`. Validar parámetros antes de generar el grid:
  - **Inválido** (sustituir por default `[-3, 3]`): `z_min > z_max`, valores no numéricos, o fuera de rango razonable.
  - **Degenerado pero válido** (aceptar): `z_min == z_max` produce un manifold de un único punto (todas las celdas del grid son la misma muestra). El módulo NO sustituye este caso por el default.
  - **Default**: `[-3, 3]` aplica solo cuando los parámetros son inválidos.
- **t-SNE**: aplicar sobre las μ del encoder evaluado en test (no sobre z muestreado). Usar `TSNE(n_components=2, perplexity=30, random_state=42)`.
- **Idioma** (Req 7.9): todos los títulos, ejes y leyendas en español. Mapeo de variables EN → texto ES en código.
- **Robustez** (Req 7.10): cada función de visualización envuelta en try/except que imprime warning y continúa.

### Critical_Analysis

**Propósito**: 8 preguntas + tablas comparativas (Req 8).

**Metric_Mapping_Table** (Req 6.6) — celda Markdown con 3 columnas:

| Métrica clásica | Métrica sustituta | Justificación |
|-----------------|-------------------|---------------|
| Accuracy | ELBO (lower bound, signo positivo) | El VAE no clasifica; ELBO es la métrica que el modelo optimiza (paper eq. 3) y debe maximizarse. |
| Precision / Recall | Recon_BCE (BCE por píxel, sum sobre 784, mean sobre batch) | Mide qué tan bien la reconstrucción reproduce la entrada; análogo de "precisión pixel-wise". |
| F1-Score | KL_Divergence (eq. 10) | Regularización del espacio latente; mide cuán cerca está q(z\|x) del prior N(0, I). |
| (calidad global) | FID_Score (torchmetrics, ≥2048 muestras) | Distancia Fréchet entre distribuciones de features de Inception; estándar de facto para modelos generativos. |

**Estructura de la sección 8 del notebook** (todo Markdown):

```markdown
## 8. Análisis crítico

### 8.1 Differences_Table
[tabla 8 filas — Req 8.3]

### 8.2 Comparación A1 vs B1 (efecto del KL annealing)
[tabla 4 métricas con dirección de mejora — Req 8.4]

### 8.3 Comparación A1 vs C1 (efecto del cambio MLP→CNN)
[tabla 4 métricas — Req 8.5]

### 8.4 Comparación cualitativa de manifolds
[Run_A2 vs Run_C2 vs Figura 4 paper — Req 8.6]

### 8.5 Discusión de ELBO numérico vs paper
[Req 8.7 — la sección debe contener TRES componentes explícitos:
  (a) **Rango aproximado del paper**: lectura cualitativa de la Figura 2 del paper para la dimensión latente correspondiente al run reportado (ej. `Nz=20` ⇒ ELBO ≈ -100 a -95 según la Figura 2 superior derecha).
  (b) **ELBO obtenido**: valor numérico del run propio (al menos 4 decimales, conforme Req 6.2/6.7).
  (c) **Razonamiento de la diferencia**: conexión explícita con (i) Adam vs Adagrad, (ii) early stopping (~30-80 épocas vs ~1667 equivalentes del paper), (iii) las demás filas de la Differences_Table relevantes para la magnitud del ELBO.]

### 8.6 Pregunta I — ¿Se logró reproducir el modelo?
### 8.7 Pregunta II — ¿Qué dificultades se enfrentaron?
### 8.8 Pregunta III — ¿Qué diferencias en la implementación?
### 8.9 Pregunta IV — ¿Información faltante en el artículo?
### 8.10 Pregunta V — ¿Diferencias en resultados?
### 8.11 Pregunta VI — ¿Técnicas para detectar fallas?
### 8.12 Pregunta VII — ¿Acuerdo con la arquitectura?
### 8.13 Pregunta VIII — ¿Qué cambiarías?
```

Cada pregunta entre 80-600 palabras (Req 8.1). Si falta info para alguna, declarar "Información no disponible" con justificación de ≥40 palabras (Req 8.2).


## Data Models

Esta sección consolida los modelos de datos del sistema: conteos de parámetros de las arquitecturas, contratos de las funciones principales, y schemas de los diccionarios que el `Training_Loop` y el `Inference_Module` producen y consumen.

### Conteo de parámetros — MLP_Model (Nz=20)

| Capa | Pesos | Sesgos | Total |
|------|-------|--------|-------|
| `enc_fc1` (784→500) | 392,000 | 500 | 392,500 |
| `enc_mu` (500→20) | 10,000 | 20 | 10,020 |
| `enc_logvar` (500→20) | 10,000 | 20 | 10,020 |
| `dec_fc1` (20→500) | 10,000 | 500 | 10,500 |
| `dec_fc2` (500→784) | 392,000 | 784 | 392,784 |
| **Total** | | | **815,824** |

**Conteo de parámetros — MLP_Model (Nz=2)**: `enc_mu`/`enc_logvar` cambian de 10,020 a 1,002; `dec_fc1` cambia de 10,500 a 1,500. Total: **789,786**.

### Conteo de parámetros — CNN_Model (Nz=20)

| Capa | Total |
|------|-------|
| `enc_conv1` (1→32, 3×3) | 320 |
| `enc_conv2` (32→64, 3×3) | 18,496 |
| `enc_mu` (3136→20) | 62,740 |
| `enc_logvar` (3136→20) | 62,740 |
| `dec_fc` (20→3136) | 65,856 |
| `dec_deconv1` (64→32, 3×3) | 18,464 |
| `dec_deconv2` (32→1, 3×3) | 289 |
| **Total** | **228,905** |

**Conteo de parámetros — CNN_Model (Nz=2)**: 59,525 (las capas mu/logvar/dec_fc cambian dramáticamente con Nz).

### Contrato — `vae_loss(...)`

```python
def vae_loss(x_recon: Tensor, x: Tensor, mu: Tensor, logvar: Tensor,
             beta: float) -> tuple[Tensor, Tensor, Tensor]:
    """Returns (loss, recon_bce, kl_divergence) — todos escalares"""
```

- **Entradas**:
  - `x_recon`: `(B, 1, 28, 28)` con valores en `[0, 1]` (post-sigmoid).
  - `x`: `(B, 1, 28, 28)` con valores en `[0, 1]`.
  - `mu`, `logvar`: `(B, Nz)` cada uno.
  - `beta`: `float` en `[0.0, 1.0]`.
- **Salidas**: tres escalares (`loss`, `recon_bce`, `kl_divergence`).
- **Identidad**: `loss == recon_bce + beta * kl_divergence` en cada paso.
- **Recon**: `F.binary_cross_entropy(reduction='sum')` dividido por el tamaño del batch (sum sobre los 784 píxeles, mean sobre el batch).
- **KL closed-form** (paper eq. 10): `kl = -0.5 * sum(1 + logvar - mu² - exp(logvar))` sumado sobre dimensiones latentes y promediado sobre el batch.

### Schema — `history` dict del `Training_Loop`

El `Training_Loop` retorna y mantiene un diccionario con claves estables, una entrada por época. Estas listas alimentan al `Visualization_Module`:

| Clave | Tipo | Longitud | Descripción |
|-------|------|----------|-------------|
| `train_loss` | `list[float]` | n_epochs ejecutadas | mean Loss train por época |
| `train_recon` | `list[float]` | n_epochs | mean Recon_BCE train por época |
| `train_kl` | `list[float]` | n_epochs | mean KL_Divergence train por época |
| `train_elbo` | `list[float]` | n_epochs | `-train_loss[i]` por época |
| `val_loss` | `list[float]` | n_epochs | mean Loss val por época |
| `val_recon` | `list[float]` | n_epochs | mean Recon_BCE val por época |
| `val_kl` | `list[float]` | n_epochs | mean KL_Divergence val por época |
| `val_elbo` | `list[float]` | n_epochs | `-val_loss[i]` por época |
| `beta` | `list[float]` | n_epochs | β aplicado en esa época |
| `grad_norms_per_epoch` | `list[dict[str, float]]` | n_epochs | `{layer_name: l2_norm}` capturado en el primer batch |
| `best_epoch` | `int` | escalar | época del checkpoint cargado tras `early_stop.restore` |
| `run_name` | `str` | escalar | identificador del run (`"run_a1"`, etc.) |

### Schema — métricas devueltas por `evaluate_test(...)`

```python
def evaluate_test(model, test_loader, n_fid_samples=2048, n_elbo_samples=10) -> dict
```

| Clave | Tipo | Descripción |
|-------|------|-------------|
| `loss` | `float` | mean Loss sobre las 10.000 imágenes de test, promediada sobre L=10 muestras por datapoint |
| `elbo` | `float` | `-loss` (signo positivo del lower bound) |
| `recon_bce` | `float` | mean Recon_BCE sobre test (promedio L=10) |
| `kl` | `float` | mean KL_Divergence sobre test (promedio L=10) |
| `fid` | `float` | FID_Score con ≥2048 muestras generadas y ≥2048 reales |
| `n_fid_real` | `int` | número exacto de muestras reales usadas para FID |
| `n_fid_gen` | `int` | número exacto de muestras generadas usadas para FID |

Todos los valores numéricos se reportan con al menos 4 decimales de precisión en las tablas del notebook (Req 6.2, 6.3).

### Schema — TensorBoard tags

| Tag | Tipo | Frecuencia | Valor | Requirement |
|-----|------|------------|-------|-------------|
| `train/loss` | scalar | por época | mean Loss train | 5.10 |
| `train/elbo` | scalar | por época | -train/loss | 5.10 |
| `train/recon` | scalar | por época | mean Recon_BCE train | 5.10 |
| `train/kl` | scalar | por época | mean KL_Divergence train | 5.10 |
| `val/loss` | scalar | por época | mean Loss val | 5.10 |
| `val/elbo` | scalar | por época | -val/loss | 5.10 |
| `val/recon` | scalar | por época | mean Recon_BCE val | 5.10 |
| `val/kl` | scalar | por época | mean KL_Divergence val | 5.10 |
| `train/beta` | scalar | por época (Run_B1) | β actual | 3.5 |
| `train/grad_l2/<layer>` | scalar | por época | norma L2 gradiente | 7.2 (también en listas Python) |
| `hparams` | hparams | una vez al inicio | dict de config | 9.6 |

## Correctness Properties

*Una propiedad es una característica o comportamiento que debe mantenerse a través de todas las ejecuciones válidas del sistema — esencialmente, una declaración formal sobre lo que el sistema debe hacer. Las propiedades sirven de puente entre las especificaciones legibles por humanos y las garantías de correctitud verificables por máquina.*

Las siguientes invariantes describen el comportamiento que la implementación debe satisfacer. Cada propiedad está atada a una o más cláusulas EARS de `requirements.md` y es verificable mediante aserciones automáticas en el notebook (ver Testing Strategy).

### Property 1: No data leakage

For all splits producidos por `Data_Pipeline`, la intersección de `train_subset.indices` y `val_subset.indices` debe ser vacía, y los tamaños deben cumplir `len(train)==50000`, `len(val)==10000`, `len(test)==10000`.

**Validates: Requirements 1.6, 1.7**

### Property 2: Forward shape preservation

For any input `x` de forma `(B, 1, 28, 28)` con `B ≥ 1` y valores en `[0.0, 1.0]`, `MlpVae.forward(x)` y `CnnVae.forward(x)` devuelven una reconstrucción `x_recon` con la misma forma `(B, 1, 28, 28)`.

**Validates: Requirements 2.6, 4.1, 4.2**

### Property 3: Latent shape contract

For any input `x` de forma `(B, 1, 28, 28)`, el encoder produce `mu` y `logvar` ambos de forma exacta `(B, Nz)`; cualquier desviación lanza `RuntimeError` antes de continuar el forward.

**Validates: Requirements 2.1, 4.1**

### Property 4: Deterministic reconstruction when `sample=False`

For any input `x` y todo modelo (MLP o CNN), dos llamadas a `forward(x, sample=False)` devuelven la misma reconstrucción bit-a-bit, ya que `z = μ` (equivalente a ε = 0) elimina la fuente de aleatoriedad.

**Validates: Requirements 2.5, 4.4**

### Property 5: KL annealing schedule

For all `epoch ≥ 0` y un `KLAnnealer(warmup_epochs=10, enabled=True)`, `get_beta(epoch)` cumple: `epoch < 10 ⇒ beta == epoch / 10` y `epoch ≥ 10 ⇒ beta == 1.0`. Para `enabled=False`, `get_beta(epoch) == 1.0` para todo `epoch`.

**Validates: Requirements 3.2, 3.3, 3.4**

### Property 6: β domain

For all run y toda época, el coeficiente β aplicado a la pérdida pertenece al rango `[0.0, 1.0]`.

**Validates: Requirements 3.1, 3.2, 3.3, 3.4**

### Property 7: Loss decomposition identity

For all paso de entrenamiento o validación, los escalares devueltos por `vae_loss` cumplen exactamente `loss == recon_bce + beta * kl_divergence` (módulo error de redondeo en punto flotante).

**Validates: Requirements 5.2**

### Property 8: Bit-exact reproducibility on CPU (epoch 0)

For all par de ejecuciones consecutivas del notebook desde un estado limpio en dispositivo CPU, el valor de `val_loss` al final de la época 0 de Run_A1 coincide hasta al menos 6 decimales. En MPS, la tolerancia se relaja a 4 decimales por non-determinism inherente del backend.

**Validates: Requirements 9.1, 9.2, 9.3, 9.7**

### Property 9: FID sample-count guard

For any cómputo de FID_Score, si el número de muestras disponibles (generadas o reales) es menor a 2048, el `Inference_Module` detiene el cálculo y reporta una excepción explícita; nunca se reporta un FID computado con menos de 2048 muestras de cada lado.

**Validates: Requirements 6.3, 6.5**

### Property 10: Device choice monotonicity

For any ejecución del notebook, una vez que `setup_device()` cachea CPU como dispositivo (porque MPS no estaba disponible), cualquier llamada posterior dentro de la misma ejecución devuelve CPU sin reintentar la detección de MPS.

**Validates: Requirements 9.5, 10.5**

## Error Handling

La siguiente tabla consolida cómo cada falla esperada se detecta y se responde. Cada fila se corresponde con una o más cláusulas EARS de `requirements.md` (Req 1, 2, 3, 4, 5, 6, 7, 9, 10) y con las propiedades de correctitud listadas arriba.

| Falla | Detección | Respuesta |
|-------|-----------|-----------|
| Data leakage train/val | Aserción Req 1.6 | `AssertionError` antes de entrenar |
| Tamaños incorrectos splits | Aserción Req 1.7 (1ª parte) | `AssertionError` |
| dtype/shape/range del tensor de ejemplo incorrectos | Validación post-aserción Req 1.7 (2ª parte) | `warnings.warn(...)`, no aborta |
| Shape inválida (μ, log σ²) post-encoder | Validación runtime Req 2.1 / 4.1 | `RuntimeError` |
| Nz inválido | Validación constructor | `ValueError` |
| Input shape/range incorrecto al `forward()` | Validación pre-encoder | `ValueError` |
| max_epochs < warmup en Run_B1 | Validación pre-loop | `ValueError` (Req 3.6) |
| < 2048 muestras para FID | Validación pre-FID | Excepción explícita (Req 6.5) |
| MPS no disponible | `torch.backends.mps.is_available()` en `setup_device()` | Fallback CPU silencioso, cacheado (Req 5.9, 9.5, 10.5) |
| Fallback CPU también falla | try/except en `setup_device()` | Print de último device intentado y `raise` (Req 9.5) |
| MPS no soporta op determinista | `warn_only=True` en `use_deterministic_algorithms` | Warning, continúa (Req 9.2) |
| Visualización falla | try/except | Warning, omitir esa figura (Req 7.10) |
| Manifold con `min > max` o no numérico | Validación pre-grid | Sustituir por default `[-3, 3]` (Req 7.5) |
| Manifold con `min == max` | Validación pre-grid | Aceptar, generar manifold de un punto (Req 7.5) |
| Pesos `.pt` no existen al reanudar | Check de archivo en `ensure_run_complete()` | Re-entrenar desde cero, guardar y continuar (Req 10.7) |

## Testing Strategy

Como el entregable es un único Jupyter Notebook (Req 10.1), no se mantiene una suite separada de `pytest`. En su lugar, el notebook incluye una **celda de "smoke check"** al final de la sección 1 (Configuración y reproducibilidad) y verificaciones puntuales en línea cuando aplican. Cada bloque de aserciones está alineado con una o más de las propiedades listadas en Correctness Properties.

### Unit-level checks (smoke cell)

La celda de smoke check construye instancias mínimas y ejecuta aserciones en memoria. Debe completarse en segundos y no escribe a disco:

- **`vae_loss` numérico** — para `mu = zeros((4, 20))`, `logvar = zeros((4, 20))`, `x = x_recon`, verificar que `kl ≈ 0` y que `loss == recon_bce + beta * kl` para `beta ∈ {0.0, 0.5, 1.0}`. Cubre la propiedad *Loss decomposition identity*.
- **`KLAnnealer.get_beta`** — instanciar `KLAnnealer(warmup_epochs=10, enabled=True)` y comprobar `get_beta(0) == 0.0`, `get_beta(9) == 0.9`, `get_beta(10) == 1.0`, `get_beta(50) == 1.0`. Para `enabled=False`, comprobar `get_beta(e) == 1.0` para `e ∈ {0, 5, 50}`. Cubre las propiedades *KL annealing schedule* y *β domain*.
- **`EarlyStopping.step`** — alimentar una secuencia decreciente de `val_loss` y verificar que `step()` devuelve `False` mientras hay mejora; alimentar una secuencia plana durante `patience+1` épocas y verificar que devuelve `True`. Verificar que el archivo `.pt` se crea cuando hay mejora.
- **Shape validation `MlpVae` y `CnnVae`** — para `nz ∈ {2, 20}` construir el modelo, generar un batch dummy `x = torch.rand(4, 1, 28, 28)`, verificar:
  - `x_recon.shape == (4, 1, 28, 28)` (propiedad *Forward shape preservation*).
  - `mu.shape == (4, nz)` y `logvar.shape == (4, nz)` (propiedad *Latent shape contract*).
  - `forward(x, sample=False)` llamado dos veces devuelve tensores idénticos (propiedad *Deterministic reconstruction when `sample=False`*).
  - Inputs malformados (`(B, 28, 28)`, valores en `[-1, 1]`) lanzan `ValueError`.

### Reproducibility check (Req 9.7)

Como aserción opcional ejecutable bajo demanda al final de la sección 5:

- Desde un estado limpio (kernel reiniciado, archivos `.pt` eliminados), ejecutar la primera época de Run_A1 dos veces y comparar el `val_loss` de la época 0.
- En CPU: `assert abs(val_loss_run1 - val_loss_run2) < 1e-6` (≥6 decimales).
- En MPS: tolerancia relajada a `1e-4` (≥4 decimales) por non-determinism documentado.
- Cubre la propiedad *Bit-exact reproducibility on CPU (epoch 0)*.

### Data leakage assertion (Req 1.6)

La aserción de fuga vive dentro de `Data_Pipeline` y se ejecuta cada vez que se construyen los DataLoader:

- `assert set(train_subset.indices).isdisjoint(set(val_subset.indices))`, mensaje: "Data leakage detected".
- `assert len(train_subset) == 50000 and len(val_subset) == 10000 and len(test) == 10000`.
- Cubre la propiedad *No data leakage*.

### FID sample-count guard (Req 6.5)

Antes de invocar `fid.compute()`, el `Inference_Module` valida:

- `n_real >= 2048 and n_gen >= 2048`, en caso contrario lanza una excepción explícita que indica el déficit.
- Cubre la propiedad *FID sample-count guard*.

### Notebook-level smoke check

Al ser el entregable un notebook, la "suite de tests" final consiste en ejecutar el notebook completo de principio a fin (Req 10.4) en un entorno con PyTorch 2.x y torchmetrics. Si todas las aserciones in-line pasan y no hay excepciones no manejadas, el notebook se considera verificado. Las celdas que producen métricas con ≥4 decimales (Req 6.2, 6.3, 6.7) y los conteos de parámetros con suma 99.99–100.01 (Req 2.9) operan también como verificaciones de salud durante la ejecución.

No se introducen tests adicionales más allá de los descritos arriba: el alcance está estrictamente alineado con lo que `requirements.md` exige.

## Decisiones confirmadas

Las cuatro decisiones que estaban pendientes en la primera versión del design fueron confirmadas tras research y discusión:

1. **Arquitectura CNN**: Adoptada la versión canónica del CVAE de TensorFlow (~229K params, 2 capas conv, sin Linear extra). Documentada en `research/cnn-architecture.md`. Reemplaza la propuesta inicial de ~1.66M params.

2. **Orden de ejecución de runs**: `A1 → A2 → B1 → C1 → C2`. Empezar con MLP simple (A1) permite detectar errores en el pipeline de datos, training loop y evaluación antes de introducir variantes (B1) o cambios arquitectónicos (C1, C2).

3. **L=10 para ELBO en test**: Cada datapoint del test se evalúa con 10 muestras de ε y se promedia. Reduce la varianza del estimador Monte Carlo y produce un ELBO de test más estable. Training se mantiene con L=1 (fiel al paper). Diferencia metodológica documentada en análisis crítico.

4. **Manifold latente solo para Run_A2 y Run_C2 (Nz=2)**: Confirmado. No se intenta proyectar el espacio latente de Nz=20 a 2D para el grid del manifold; para esos runs se usa interpolación (Req 7.6) y t-SNE (Req 7.8) como alternativas que sí soportan alta dimensionalidad.
