"""Inserta las celdas 1.6 (smoke check centralizado) en el notebook.

Se ejecuta una única vez. Idempotente: si la celda Markdown `### 1.6 Smoke check
centralizado` ya existe, no hace cambios.
"""
from __future__ import annotations

import json
from pathlib import Path

NB_PATH = Path("/Users/emidesu/Documents/DL/FinalProject/proyecto_final_vae.ipynb")

MARKDOWN_SOURCE = """### 1.6 Smoke check centralizado (propiedades 2–7)

Esta celda consolida en un único punto las invariantes que el resto del notebook
verifica de manera distribuida. Se coloca al final de la Sección 1 para que el
lector las encuentre antes de adentrarse en el pipeline, pero por orden de
ejecución del notebook (Sección 1 corre antes que las definiciones de Secciones
2–5) se ejecuta en **dos pasadas**:

1. **Primera pasada (kernel limpio).** Al ejecutar las celdas de la Sección 1 de
   arriba abajo, los símbolos `vae_loss`, `KLAnnealer`, `EarlyStopping`, `MlpVae`
   y `CnnVae` aún no están definidos. La celda detecta esa situación con
   `try/except (NameError, ImportError)` y emite un aviso `⏭️` indicando que las
   verificaciones quedan diferidas; la ejecución del notebook continúa sin
   abortar.
2. **Segunda pasada (tras la Sección 5).** Una vez que se han ejecutado todas
   las definiciones (clases y funciones), basta volver a ejecutar **solo esta
   celda** para que las aserciones se materialicen y se imprima `✅`.

Las invariantes verificadas son:

- **Identidad numérica de `vae_loss` (propiedad 7).** Con `mu = logvar = 0` se
  fuerza `kl == 0` analíticamente y se comprueba `loss == recon + β · kl` para
  `β ∈ {0.0, 0.5, 1.0}` (la BCE se evalúa con `x = x_recon = 0.5` para que sea
  finita y no degenere a `0`).
- **Schedule del `KLAnnealer` (propiedades 5 y 6).** Con `warmup=10`,
  `enabled=True`: `get_beta(0)=0.0`, `get_beta(9)=0.9`, `get_beta(10)=1.0`,
  `get_beta(50)=1.0`. Con `enabled=False`: `get_beta(e)=1.0` para todo `e`.
- **Comportamiento de `EarlyStopping`.** Una secuencia decreciente devuelve
  `False` y persiste el checkpoint `.pt`; una secuencia plana durante
  `patience+1` pasos devuelve `True` en el último.
- **Validación de shapes en MLP/CNN (propiedades 2, 3, 4).** Para
  `nz ∈ {2, 20}` se verifica `x_recon.shape == (4, 1, 28, 28)`,
  `mu.shape == logvar.shape == (4, nz)` y el determinismo de `sample=False`
  sobre dos llamadas consecutivas.

El checkpoint temporal de `EarlyStopping` se crea con `tempfile` y se elimina al
final de la celda; la limpieza está envuelta en `try/except` para no propagar
errores de I/O al cuaderno.
"""

CODE_SOURCE = '''# Smoke check 1.6 — verificación centralizada de las propiedades 2–7.
#
# Estrategia de doble pasada: en una primera ejecución del notebook desde un
# kernel limpio, las clases/funciones de Secciones 2–5 todavía no existen y la
# celda emite un aviso `⏭️` listando los símbolos pendientes. Tras ejecutar el
# resto del notebook basta re-ejecutar esta celda para que las aserciones
# corran con los símbolos ya definidos.
import os
import tempfile

try:
    # Resolución diferida de los símbolos: si alguno no está definido, el
    # `NameError` se captura abajo y la celda se salta sin abortar el cuaderno.
    _vae_loss = vae_loss
    _KLAnnealer = KLAnnealer
    _EarlyStopping = EarlyStopping
    _MlpVae = MlpVae
    _CnnVae = CnnVae

    # ── 1) Identidad numérica de vae_loss (propiedad 7) ─────────────────────
    # Con mu = logvar = 0 el término KL en forma cerrada es exactamente cero:
    #   KL = -0.5 * sum(1 + 0 - 0 - exp(0)) = -0.5 * sum(1 + 0 - 0 - 1) = 0.
    # Para que la BCE sea finita y no degenere a 0 elegimos x = x_recon = 0.5.
    _mu = torch.zeros((4, 20))
    _logvar = torch.zeros((4, 20))
    _x = torch.full((4, 1, 28, 28), 0.5)
    _x_recon = _x.clone()
    for _beta in (0.0, 0.5, 1.0):
        _loss, _recon, _kl = _vae_loss(_x_recon, _x, _mu, _logvar, _beta)
        assert abs(_kl.item()) < 1e-6, (
            f"vae_loss: kl debería ser ≈ 0 con mu=logvar=0; obtenido {_kl.item()}"
        )
        _expected = _recon.item() + _beta * _kl.item()
        assert abs(_loss.item() - _expected) < 1e-5, (
            f"vae_loss: loss != recon + beta * kl para beta={_beta}; "
            f"loss={_loss.item()}, recon+beta*kl={_expected}"
        )

    # ── 2) Schedule del KLAnnealer (propiedades 5 y 6) ──────────────────────
    _annealer_on = _KLAnnealer(warmup_epochs=10, enabled=True)
    assert _annealer_on.get_beta(0) == 0.0, (
        f"KLAnnealer(enabled=True).get_beta(0) debería ser 0.0; "
        f"obtenido {_annealer_on.get_beta(0)}"
    )
    assert abs(_annealer_on.get_beta(9) - 0.9) < 1e-9, (
        f"KLAnnealer(enabled=True).get_beta(9) debería ser 0.9; "
        f"obtenido {_annealer_on.get_beta(9)}"
    )
    assert _annealer_on.get_beta(10) == 1.0, (
        f"KLAnnealer(enabled=True).get_beta(10) debería ser 1.0; "
        f"obtenido {_annealer_on.get_beta(10)}"
    )
    assert _annealer_on.get_beta(50) == 1.0, (
        f"KLAnnealer(enabled=True).get_beta(50) debería ser 1.0; "
        f"obtenido {_annealer_on.get_beta(50)}"
    )
    _annealer_off = _KLAnnealer(enabled=False)
    for _epoch in (0, 5, 50):
        _beta_off = _annealer_off.get_beta(_epoch)
        assert _beta_off == 1.0, (
            f"KLAnnealer(enabled=False).get_beta({_epoch}) debería ser 1.0; "
            f"obtenido {_beta_off}"
        )

    # ── 3) Comportamiento de EarlyStopping ─────────────────────────────────
    # Usamos un checkpoint temporal (tempfile) que se limpia al final.
    _tmp = tempfile.NamedTemporaryFile(suffix=".pt", delete=False)
    _tmp_path = _tmp.name
    _tmp.close()
    try:
        # Modelo dummy mínimo (un nn.Linear) suficiente para que torch.save
        # tenga un state_dict no vacío.
        _dummy_model = nn.Linear(1, 1)

        # 3a) Secuencia decreciente: cada llamada mejora la pérdida → False
        #     y el checkpoint debe existir tras cada step.
        _es_decreasing = _EarlyStopping(
            patience=15, min_delta=0.5, checkpoint_path=_tmp_path
        )
        for _epoch_idx, _val_loss in enumerate([10.0, 9.0, 8.0]):
            _stop = _es_decreasing.step(_val_loss, _dummy_model, _epoch_idx)
            assert _stop is False, (
                f"EarlyStopping.step debería devolver False con secuencia "
                f"decreciente; epoch={_epoch_idx}, val_loss={_val_loss}, "
                f"stop={_stop}"
            )
            assert os.path.exists(_tmp_path), (
                f"EarlyStopping.step debería persistir el checkpoint en disco; "
                f"epoch={_epoch_idx}, path={_tmp_path}"
            )

        # 3b) Secuencia plana durante patience+1 pasos: la última llamada
        #     debe devolver True (paciencia agotada).
        _es_flat = _EarlyStopping(
            patience=3, min_delta=0.5, checkpoint_path=_tmp_path
        )
        # Primer paso: establece best_loss y guarda; debe devolver False.
        _stop_initial = _es_flat.step(5.0, _dummy_model, 0)
        assert _stop_initial is False, (
            "EarlyStopping.step inicial debería devolver False; "
            f"obtenido {_stop_initial}"
        )
        # Tres pasos planos sin mejora: el contador llega a patience y la
        # cuarta llamada (counter == patience == 3) devuelve True.
        _flat_results = [
            _es_flat.step(5.0, _dummy_model, _e) for _e in (1, 2, 3)
        ]
        assert _flat_results[-1] is True, (
            "EarlyStopping.step debería devolver True tras patience+1 "
            f"valores planos; obtenido {_flat_results}"
        )
    finally:
        # Limpieza del archivo temporal: nunca debe propagar errores.
        try:
            os.unlink(_tmp_path)
        except OSError:
            pass

    # ── 4) Validación de shapes y determinismo en MLP/CNN (propiedades 2–4) ─
    _x_shape = torch.rand(4, 1, 28, 28)
    for _model_class in (_MlpVae, _CnnVae):
        for _nz in (2, 20):
            _model = _model_class(nz=_nz)
            _model.eval()  # mantenemos eval() para evitar dropout/BN futuros
            _x_recon, _mu, _logvar = _model(_x_shape, sample=True)
            assert tuple(_x_recon.shape) == (4, 1, 28, 28), (
                f"{_model_class.__name__}(nz={_nz}): x_recon.shape esperado "
                f"(4, 1, 28, 28); obtenido {tuple(_x_recon.shape)}"
            )
            assert tuple(_mu.shape) == (4, _nz), (
                f"{_model_class.__name__}(nz={_nz}): mu.shape esperado "
                f"(4, {_nz}); obtenido {tuple(_mu.shape)}"
            )
            assert tuple(_logvar.shape) == (4, _nz), (
                f"{_model_class.__name__}(nz={_nz}): logvar.shape esperado "
                f"(4, {_nz}); obtenido {tuple(_logvar.shape)}"
            )

            # Determinismo de sample=False: dos llamadas idénticas deben
            # devolver tensores bit-a-bit iguales en los tres outputs.
            _xr_a, _mu_a, _lv_a = _model(_x_shape, sample=False)
            _xr_b, _mu_b, _lv_b = _model(_x_shape, sample=False)
            assert torch.equal(_xr_a, _xr_b), (
                f"{_model_class.__name__}(nz={_nz}): sample=False no es "
                f"determinista en x_recon."
            )
            assert torch.equal(_mu_a, _mu_b), (
                f"{_model_class.__name__}(nz={_nz}): sample=False no es "
                f"determinista en mu."
            )
            assert torch.equal(_lv_a, _lv_b), (
                f"{_model_class.__name__}(nz={_nz}): sample=False no es "
                f"determinista en logvar."
            )

    print("✅ Smoke check 9.1 — todas las invariantes centralizadas se cumplen.")

except (NameError, ImportError) as _exc_deferred:
    # Primera pasada: alguno de los símbolos requeridos aún no está definido.
    # Recorremos los nombres esperados y reportamos los pendientes.
    _required = ("vae_loss", "KLAnnealer", "EarlyStopping", "MlpVae", "CnnVae")
    _pending = [_n for _n in _required if _n not in globals()]
    if not _pending:
        # El error vino de un ImportError (p. ej. tempfile/torch) o de un
        # NameError indirecto: lo re-emitimos como aviso textual.
        _pending = [str(_exc_deferred)]
    print(
        f"⏭️ Smoke check 9.1 — diferido (símbolos pendientes: "
        f"{', '.join(_pending)}). Re-ejecutar tras la Sección 5."
    )
'''


def _build_markdown_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": _split_source(source),
    }


def _build_code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _split_source(source),
    }


def _split_source(text: str) -> list[str]:
    """Notebook source se almacena como lista de líneas con `\\n` final salvo
    la última."""
    if not text:
        return []
    lines = text.split("\n")
    out: list[str] = []
    for idx, line in enumerate(lines):
        if idx == len(lines) - 1:
            if line:
                out.append(line)
        else:
            out.append(line + "\n")
    return out


def main() -> int:
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    cells = nb["cells"]

    # Idempotencia: si ya existe la celda 1.6, salimos sin tocar nada.
    for cell in cells:
        src = cell.get("source")
        if isinstance(src, list):
            joined = "".join(src)
        else:
            joined = src or ""
        if "### 1.6 Smoke check centralizado" in joined:
            print("Celda 1.6 ya existe — sin cambios.")
            return 0

    # Localizamos el índice de la celda Markdown `## 2. Pipeline de datos` y
    # insertamos las dos celdas nuevas justo antes.
    insert_at = None
    for idx, cell in enumerate(cells):
        if cell.get("cell_type") != "markdown":
            continue
        src = cell.get("source")
        joined = "".join(src) if isinstance(src, list) else (src or "")
        if joined.lstrip().startswith("## 2. Pipeline de datos"):
            insert_at = idx
            break

    if insert_at is None:
        raise SystemExit("No se encontró el header `## 2. Pipeline de datos`.")

    md_cell = _build_markdown_cell(MARKDOWN_SOURCE)
    code_cell = _build_code_cell(CODE_SOURCE)
    cells[insert_at:insert_at] = [md_cell, code_cell]

    NB_PATH.write_text(
        json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(f"Insertadas celdas 1.6 (markdown+code) en la posición {insert_at}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
