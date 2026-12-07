# Table 4 Baseline Reproduction Design

## Intent

Reproduce the Janus-Pro-7B Baseline and TWIG-ZS rows from Table 4 on T2I-CompBench++. The current checkout directly implements the TWIG-ZS generation path; the baseline needs a separate Janus image-generation path that uses the same prompts and evaluator suite.

## Goals

- Generate the Table 4 validation prompts with unmodified Janus-Pro-7B for the Baseline row and with the repository's interleaved prompts/reflection for TWIG-ZS.
- Evaluate both image sets with the same BLIP, CLIP, UniDet, and numeracy scripts, including the repository's 3-in-1 complex score.
- Save each method to a distinct output directory and compare all eight Table 4 metrics with the published values.
- Keep sufficient run metadata to identify the code revision, model revision, environment, CUDA device, settings, and outputs.

## Non-goals

- Reproducing TWIG-SFT or TWIG-RL; this checkout contains neither their training code nor their checkpoints.
- Changing the evaluator formulas, prompt files, or model architecture.
- Claiming a successful reproduction based only on the expected paper numbers.

## Approaches

1. **Separate Baseline generation script (selected).** Add `baseline.py` using the standard Janus-Pro image-generation path with the original prompt and no TwiG thinking or reflection. Make it accept the same worker, dataset, model, output, and sampling arguments as `twig.py`. This keeps the baseline and TWIG-ZS protocols visibly separate while allowing the existing `twig.sh` orchestration and evaluator commands to be reused.
2. **Add a Baseline mode to `twig.py`.** This shares the model-loading and orchestration code, but mixes the baseline protocol into the TwiG implementation and makes changes to the existing generation path more likely.

The separate script was selected to make the method distinction auditable and protect the author-provided TWIG-ZS path.

## Execution details

- Use the same Janus-Pro-7B checkpoint and validation prompt files for both methods. Baseline conditions on the original prompt only. TWIG-ZS uses the repository's existing `twig.py`, with three layers, temperature 1.0, CFG weight 5.0, 576 image tokens, and reflection threshold 90 as currently configured.
- Baseline generation must follow the standard Janus-Pro image-generation prompt format and decoder, without calling TwiG `understand` or `reflection` steps.
- The new script must produce the same image naming and `samples/` layout expected by all existing evaluator scripts. It must support the `--theta` argument passed by `twig.sh` for CLI compatibility, even though the baseline does not use it.
- Reuse `twig.sh` for both methods through its runtime overrides (`MODEL_PATH`, `BASE_OUTPUT`, `OUTPUT_FOLDER`, `EVAL_SCRIPT`, `NUM_GPUS`, `CUDA_DEVICE`). Run one worker on host 20.245, CUDA 0 (RTX A5000); do not use the eight-GPU default.
- Keep output separate under `/mnt/mmlab2024nas/anhndt/Thinking-while-Generating_results/baseline/` and `/mnt/mmlab2024nas/anhndt/Thinking-while-Generating_results/twig/`.
- Table 4 expectations:

  | Method | Color | Shape | Texture | 2D-Spatial | 3D-Spatial | Non-Spatial | Numeracy | Complex |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | Janus-Pro-7B Baseline | 63.59 | 35.28 | 49.36 | 20.61 | 32.94 | 30.85 | 41.32 | 35.59 |
  | TWIG-ZS | 73.11 | 41.55 | 64.77 | 21.98 | 33.68 | 30.90 | 36.58 | 48.16 |

  Source: [Thinking-while-Generating, Table 4](https://arxiv.org/pdf/2511.16671).

## Constraints and known risks

- The baseline script is new code. The existing `twig.sh` was minimally made configurable by environment variables so both methods can use the same orchestration without overwriting one another.
- The selected CUDA mapping was verified with the CUDA driver API: `cuda:0` is the RTX A5000. That device was idle at the last check.
- The pre-existing shared `twig` environment has PyTorch 2.15.0+cu132, which fails CUDA initialization with the installed driver. Use a separate environment at `/mnt/mmlab2024nas/anhndt/miniconda3/envs/Thinking-while-Generating_twig_repro` with a driver-compatible PyTorch build.
- Janus-Pro-7B weights were not found in the searched NAS or home paths. Store the downloaded checkpoint in its own project data directory and verify the model revision before generation.
- The current scripts do not set a sampling seed. Record this limitation and report observed scores and differences; do not impose a post hoc acceptance threshold.
- Do not delete or overwrite existing artifacts. Both methods use separate output folders.

## Builder decisions

- Exact default Janus prompt serialization and sampling behavior should follow the original Janus-Pro inference example, adapted only enough to match the current repository's output layout and argument contract.
- Any change that affects generation randomness or metric inputs must be recorded in the experiment plan and reported with results.
