# Table 4 Baseline and TWIG-ZS Implementation Plan

> **For agentic workers:** Implement this plan task by task. Keep Baseline separate from the existing TWIG-ZS generation path.

**Goal:** Generate and evaluate the Janus-Pro-7B Baseline and TWIG-ZS rows of Table 4 on T2I-CompBench++ using one shared evaluator protocol.

**Architecture:** Add a standalone `baseline.py` that follows standard Janus-Pro image-token generation with the raw prompt and saves files in the layout already consumed by `twig.sh` evaluators. Run both it and the existing `twig.py` through the same configurable `twig.sh`, using distinct output folders.

**Tech Stack:** Python 3.11, PyTorch, Transformers, Janus-Pro-7B, existing BLIP/CLIP/UniDet/numeracy evaluators, Bash.

**Spec:** `docs/superpowers/specs/2026-12-05-table4-baseline-design.md`

## Global Constraints

- Keep source code in this checkout and generated images, logs, and checkpoints under `/mnt/mmlab2024nas/anhndt/Thinking-while-Generating_results`.
- Use host 20.245, CUDA 0 (RTX A5000), with a compatible isolated environment at `/mnt/mmlab2024nas/anhndt/miniconda3/envs/Thinking-while-Generating_twig_repro`.
- Do not alter the shared `twig` environment or overwrite outputs from either method.
- Preserve current TWIG-ZS generation and evaluator formulas; use Janus-Pro's raw-prompt image-generation path for Baseline.
- Use a single worker and explicitly bind CUDA 0; do not use the script's eight-worker default.
- Do not introduce a unit-test suite; verify the implementation through CLI inspection and a one-prompt generation/evaluation smoke run before the full benchmark runs.
- Record model revision, repository revision, command/config, environment, GPU, elapsed time, and output paths.

## Review Focus

- Prompt/filename ordering: test that the prompt at dataset index `i` is saved as `<prompt>_<i:03d>.png` in `samples/`.
- Worker slicing: test that `--idx 0 --num_workers 1` processes all supplied prompts exactly once.
- Baseline protocol isolation: test that baseline generation does not call TwiG's `understand()` or `reflection()` functions.
- CUDA placement: verify the selected CUDA 0 is the RTX A5000 and no child process binds to another GPU.
- Output separation: verify Baseline and TWIG-ZS resolve to distinct output roots before starting full generation.

---

### Task 1: Add Baseline Janus generation driver

**Files:**
- Create: `baseline.py`

**Interfaces:**
- CLI: accept `--idx`, `--num_workers`, `--dataset`, `--model_path`, `--output_path`, `--theta`, `--temperature`, `--parallel_size`, `--cfg_weight`, `--image_token_num`, `--img_size`, `--patch_size`, and `--decode_channels` with defaults matching `twig.py` where relevant.
- Inputs: newline-delimited prompt file and local Janus-Pro-7B checkpoint.
- Outputs: `<output_path>/samples/<prompt>_<global_index:03d>.png`.

- [ ] Load `VLChatProcessor` and `MultiModalityCausalLM` using the local checkpoint with `trust_remote_code=True`, BF16 weights, and the selected visible CUDA device.
- [ ] Format each prompt using the standard Janus-Pro image-generation prompt, without calling TwiG `understand()` or `reflection()`.
- [ ] Generate one 576-token image per prompt with temperature 1.0, CFG weight 5.0, and the standard Janus paired conditional/unconditional sampling procedure; decode to 384×384 PNG.
- [ ] Split prompts with the same chunking contract as `twig.py`, create the `samples/` directory, and preserve global indices in filenames.
- [ ] Accept `--theta` for `twig.sh` compatibility and leave it unused in Baseline.
- [ ] Inspect `--help` and run the driver on one prompt to confirm output shape, filename, and CUDA placement.

### Task 2: Run and compare both Table 4 rows

**Files:**
- Modify: `plan.md` with actual model revision, environment, and commands before full generation.
- Create or update: `results.md` after measurements are complete.

**Interfaces:**
- Reuse `twig.sh` as the evaluator orchestrator. For Baseline set `EVAL_SCRIPT=baseline.py OUTPUT_FOLDER=baseline`; for TWIG-ZS use `EVAL_SCRIPT=twig.py OUTPUT_FOLDER=twig`.
- Both runs use the same `BASE_OUTPUT`, `MODEL_PATH`, one worker, and `CUDA_DEVICE=0`.

- [ ] Confirm the model revision and isolated environment dependencies; verify CUDA 0 remains available.
- [ ] Run one prompt through generation and the relevant evaluator path; confirm component files and the 3-in-1 result are written under the correct output root.
- [ ] Run the complete Baseline pipeline and then the complete TWIG-ZS `twig.sh` pipeline, keeping outputs separate.
- [ ] Record all eight scores for each row, paper values, absolute differences, run metadata, and limitations in `results.md`, with required headings `Kết luận` and `Kiến thức cho vòng sau`.

**Expected paper rows:**

| Method | Color | Shape | Texture | 2D-Spatial | 3D-Spatial | Non-Spatial | Numeracy | Complex |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Janus-Pro-7B Baseline | 63.59 | 35.28 | 49.36 | 20.61 | 32.94 | 30.85 | 41.32 | 35.59 |
| TWIG-ZS | 73.11 | 41.55 | 64.77 | 21.98 | 33.68 | 30.90 | 36.58 | 48.16 |
