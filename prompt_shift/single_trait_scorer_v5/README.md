# Model C1 — Single-trait rubric relationship matching with evidence projection

This modifies the supplied Model B files, with **one new model component**: a
single-trait 768→64→768 residual bottleneck adapter on essay token features
**before rubric-to-essay cross-attention**.

## Architecture
- Essay encoding: unchanged RoBERTa essay encoder.
- Base regression: unchanged head on original mean-pooled essay features.
- New criterion-specific adapter: `H_trait = H_essay + scale * Up(GELU(Down(H_essay)))`.
  The Up projection is zero-initialized so the initial evidence representation
  matches Model B exactly (aside from independently initialized other modules).
- Cross-attention K/V: `H_trait`, query: each score-level descriptor.
- Attention pooling, relationship MLP, matching CE, normalized score prior,
  gate-based fusion and metric outputs remain as in Model B.
- One selected trait per training run (e.g., organization); NOT a separate
  adapter per score level.

## Training protocol
Same source heldout-prompt split, 10% source dev split, seeds 12/22/32/42/52,
Prompt 2, and crossed 30-run target adaptation schedule as supplied.
`protocol.py` was copied unchanged; target split inputs remain in `target_splits_v3`.
The SLURM paths are configured for the `single_trait_scorer_c1/` code directory.

New base flags: `--adapter_bottleneck 64 --adapter_dropout 0.1
--adapter_scale_init 0.1 --adapter_lr 1e-4`.
New adaptation flags: `--adapter_lr 5e-4` and optional
`--freeze_criterion_adapter` ablation.

## Important
- Existing Model B checkpoint is **not directly compatible** with C1's strict
  architecture check: train C1 base checkpoints first.
- Requires your external project `utils.py`, actual ASAP data, prompt metadata,
  target split files, dependencies, and a GPU for full training.
- Missing traits are masked as in Model B; observed gold rubric levels must
  have exact matching descriptor keys.
- This is C1 **static single-trait** projection, NOT C2 rubric-conditioned gating.
- Initial zero-up projection makes the evidence adapter identity, but the
  new base training still retrains all Model B parameters; it does not freeze
  or initialize from a separately pretrained essay-only model.
