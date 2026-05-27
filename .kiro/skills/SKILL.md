---
name: spec-driven-development-dl
description: Generates requirements.md, design.md, and tasks.md specifications for Deep Learning projects before implementation. Use when starting a new DL project, model architecture, or experiment pipeline. Use when user says "spec", "plan", "design", or wants to plan before coding.
tags: [skill, spec, requirements, design, planning, deep-learning, ml]
---

# Spec Driven Development — Deep Learning Projects

## Overview

Guide DL project development through structured specification phases — project setup, idea honing, research, design, tasks, implementation — producing working documents that serve as the AI's reference throughout.

## Usage

Use when:
- Starting a new DL project or experiment
- Designing model architectures, training pipelines, or evaluation strategies
- Planning data preprocessing, augmentation, or dataset creation
- Beginning any non-trivial ML work that benefits from upfront planning
- User wants to continue or resume an existing spec-driven flow

### Resuming an Existing Spec

When the user asks to continue spec-driven development:

1. Scan `.kiro/specs/` for existing spec directories
2. If multiple specs exist, list them and ask which to continue
3. Read all existing files in the spec directory
4. Determine the current phase:
   1. Only `rough-idea.md` exists → resume at Phase 1 (Idea Honing)
   2. `idea-honing.md` exists but `requirements.md` does NOT → resume at Iteration Checkpoint
   3. `requirements.md` exists but `design.md` does NOT → resume at Phase 4 (Design)
   4. `design.md` exists but `tasks.md` does NOT → resume at Phase 5 (Tasks)
   5. `tasks.md` exists with unchecked items → resume at Phase 6 (Implementation)
   6. All items checked → spec is complete
5. Present summary and confirm next step with user

## Workflow

### Phase 0: Project Setup

1. Create `.kiro/specs/<project-name>/`
2. Create `.kiro/specs/<project-name>/research/`
3. Create `rough-idea.md` — save user's initial idea verbatim
4. Create `idea-honing.md` — header only

Present options:
1. **Start with idea honing** (default)
2. **Start with preliminary research** — literature review, existing approaches
3. **Provide additional context** — dataset details, constraints, etc.

Wait for user's choice.

### Phase 1: Idea Honing

Refine the idea through one-on-one dialogue. Record in `idea-honing.md`.

**One question at a time:**
1. Write question to file
2. Present to user
3. Wait for response
4. Append answer to file
5. Formulate next question

**DL-specific topics to explore:**
- Problem type (classification, generation, segmentation, etc.)
- Dataset availability and characteristics
- Baseline approaches and SOTA references
- Compute constraints (GPU, training time budget)
- Evaluation metrics and success criteria
- Deployment/inference requirements (if any)
- Academic requirements (paper format, presentation, deadlines)

### Phase 2: Research

Investigate architectures, papers, datasets, and existing implementations.

Document in `.kiro/specs/<project-name>/research/`:
- `literature.md` — relevant papers and their key contributions
- `architectures.md` — model architectures considered
- `datasets.md` — dataset analysis, preprocessing needs
- `baselines.md` — baseline approaches and expected performance

### Iteration Checkpoint

Before moving to requirements, present:
1. Key decisions from idea honing
2. Research findings summary
3. Open questions

User chooses: proceed to requirements, return to idea honing, or research more.

### Phase 3: Requirements

Create `.kiro/specs/<project-name>/requirements.md`:

```markdown
# Requirements

## Introduction
[What is being built and why — problem statement]

## Glossary
- **Term**: Definition

## Requirements

### Requirement 1
**User Story:** As a [researcher/student], I want [capability], so that [benefit].

#### Acceptance Criteria
1. WHEN [condition], THE system SHALL [behavior]
2. IF [condition], THEN THE system SHALL [behavior]
```

**EARS format rules for acceptance criteria — MANDATORY:**

Every acceptance criterion MUST follow one of the five EARS (Easy Approach to Requirements Syntax) patterns and MUST contain SHALL (or SHOULD/MAY):

| Pattern | Template | Use case |
|---------|----------|----------|
| **Ubiquitous** | `THE [system] SHALL [behavior]` | Universal truths that always apply (e.g., "THE Notebook SHALL be a single .ipynb file") |
| **Event-driven** | `WHEN [trigger], THE [system] SHALL [behavior]` | Behavior triggered by an event |
| **Conditional** | `IF [condition], THEN THE [system] SHALL [behavior]` | Behavior gated by a condition |
| **State-driven** | `WHILE [state], THE [system] SHALL [behavior]` | Behavior tied to a sustained state |
| **Feature-driven** | `WHERE [feature/option included], THE [system] SHALL [behavior]` | Behavior conditional on optional features |

Use SHALL for mandatory behavior, SHOULD for preferred, MAY for optional.

DL-specific requirements to consider:
- Model performance targets (accuracy, loss, F1, etc.)
- Training requirements (convergence, time budget)
- Data pipeline requirements
- Reproducibility requirements (seeds, logging)
- Experiment tracking requirements
- Report/presentation deliverables

### Phase 4: Design

Create `.kiro/specs/<project-name>/design.md`:

```markdown
# Design

## Overview
[Architecture summary and approach]

## Model Architecture
- **Architecture**: [e.g., Transformer, CNN, GAN]
- **Key components**: layers, attention mechanisms, etc.
- **Input/Output shapes**: tensor dimensions

## Data Pipeline
- **Preprocessing**: transforms, normalization
- **Augmentation**: strategies
- **DataLoader**: batching, sampling

## Training Strategy
- **Optimizer**: type and hyperparameters
- **Scheduler**: learning rate schedule
- **Loss function**: and rationale
- **Regularization**: dropout, weight decay, etc.

## Evaluation
- **Metrics**: primary and secondary
- **Validation strategy**: split, cross-validation, etc.
- **Ablation studies**: planned experiments

## Experiment Tracking
- **Logging**: what to track (loss curves, metrics, samples)
- **Checkpointing**: frequency and strategy

## Constraints
- Hardware limitations
- Time budget
- Framework choices (PyTorch, TensorFlow, etc.)
```

### Phase 5: Tasks

Create `.kiro/specs/<project-name>/tasks.md`:

```markdown
# Tasks

## Task 1: [Short description]
**Requirements:** REQ-1
- [ ] Subtask description
- [ ] Add/update tests or validation scripts
- [ ] Verify the code runs without errors

## Task 2: [Short description]
**Requirements:** REQ-2
- [ ] Subtask description
- [ ] Add/update tests or validation scripts
- [ ] Verify the code runs without errors
```

Every task MUST end with:
- `- [ ] Add/update tests or validation scripts`
- `- [ ] Verify the code runs without errors`

**EXCEPTION — Notebook deliverables (single .ipynb file):**

Cuando el entregable es un único Jupyter Notebook (sin build system separado), los dos subtasks obligatorios pueden centralizarse en una task de smoke check al final de la sección de configuración del notebook, en lugar de repetirse por task. Esta variante:

- Es válida solo cuando el entregable es un notebook único ejecutable de principio a fin.
- Debe documentarse explícitamente en el `tasks.md` (en la sección Notes o en la descripción de la task de smoke check).
- La task de smoke check centralizada NO es opcional — verifica las invariantes del proyecto y debe ejecutarse cada vez que el notebook se ejecuta.
- La verificación de ejecución sin errores queda concentrada en la task de smoke check centralizada (que valida invariantes del proyecto) y en una task de checkpoint final (que verifica que el notebook ejecuta de principio a fin sin excepciones). No se requiere repetir el subtask `- [ ] Verify the code runs without errors` en cada task individual cuando el patrón de smoke check centralizado se aplica.

### Phase 6: Implementation

For each task:
1. Read relevant requirement + design sections
2. Implement the subtasks
3. Write validation scripts or tests
4. Verify code runs without errors
5. Mark checkboxes complete in tasks.md
6. Update specs if implementation reveals changes
7. Commit with conventional message referencing task number

## Quick Reference

| Phase | Output | Key Question |
|-------|--------|-------------|
| Setup | Directory structure | Where do artifacts go? |
| Idea Honing | idea-honing.md | What exactly do we want? |
| Research | research/*.md | What papers/approaches exist? |
| Requirements | requirements.md | What are we building? |
| Design | design.md | What architecture and strategy? |
| Tasks | tasks.md | In what order? |
| Implement | Code | Build it, validate it |
