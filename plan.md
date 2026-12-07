# Reproduction Plan: Table 4 Baseline and TWIG-ZS

Date: 2026-12-05  
Repository revision: `658830880b5172df56a4f08847241a3424d1598d`  
Target command: `bash twig.sh` for TWIG-ZS, with `EVAL_SCRIPT=baseline.py` for Baseline

## Purpose and target

Reproduce the Janus-Pro-7B Baseline and TWIG-ZS rows in Table 4 on T2I-CompBench++. Run the repository's full evaluation script for TWIG-ZS, including the `complex` subset's 3-in-1 evaluation. The baseline needs an independent generation path because this checkout only implements TwiG generation.

## Hypothesis and expected result

With Janus-Pro-7B and the supplied validation prompts, the paper's expected Table 4 scores are:

- Baseline: Color 63.59, Shape 35.28, Texture 49.36, 2D-Spatial 20.61, 3D-Spatial 32.94, Non-Spatial 30.85, Numeracy 41.32, Complex 35.59.
- TWIG-ZS: Color 73.11, Shape 41.55, Texture 64.77, 2D-Spatial 21.98, 3D-Spatial 33.68, Non-Spatial 30.90, Numeracy 36.58, Complex 48.16.

The repository's TWIG-ZS configuration uses `theta=90`. The paper does not define an acceptance tolerance for a rerun; report observed scores and absolute differences without imposing a post hoc pass threshold.

## Data and metrics

- Prompts: tracked files under `dataset/`; complex aggregation reads `complex_val.txt`, `complex_val_spatial.txt`, and `complex_val_action.txt`.
- Evaluators: BLIP attribute score, UniDet spatial scores, CLIP relation score, and the project's numeracy evaluator. `3_in_1_eval/3_in_1.py` combines the appropriate two or three component scores per complex prompt and reports their mean.
- Expected comparison: Table 4, Baseline and TWIG-ZS rows, [arXiv:2511.16671](https://arxiv.org/abs/2511.16671).

## Planned execution and resources

- Use host 20.245 and CUDA 0 (RTX A5000, verified through the CUDA driver API). CUDA logical device order differs from `nvidia-smi` physical index order; `CUDA_VISIBLE_DEVICES=0` was verified to expose the A5000 as visible device 0.
- Do not modify the existing shared `twig` environment. An isolated Python 3.11 environment is being prepared at `/mnt/mmlab2024nas/anhndt/miniconda3/envs/Thinking-while-Generating_twig_repro` with PyTorch 2.5.1+cu121 and torchvision 0.20.1+cu121.
- Janus-Pro-7B source: `deepseek-ai/Janus-Pro-7B`, revision `5c3eb3fb2a3b61094328465ba61fcd4272090d67`; local directory `/mnt/mmlab2024nas/anhndt/Thinking-while-Generating_model/Janus-Pro-7B`.
- Store outputs under `/mnt/mmlab2024nas/anhndt/Thinking-while-Generating_results/baseline` and `/mnt/mmlab2024nas/anhndt/Thinking-while-Generating_results/twig`.
- `twig.sh` now accepts runtime overrides for model, output, evaluation driver, worker count, and CUDA device. Use one worker on CUDA 0; do not use the eight-GPU default.
- Planned commands, from the repository root after setup: `MODEL_PATH=/mnt/mmlab2024nas/anhndt/Thinking-while-Generating_model/Janus-Pro-7B BASE_OUTPUT=/mnt/mmlab2024nas/anhndt/Thinking-while-Generating_results OUTPUT_FOLDER=baseline EVAL_SCRIPT=baseline.py NUM_GPUS=1 CUDA_DEVICE=0 bash twig.sh`, then the same command with `OUTPUT_FOLDER=twig EVAL_SCRIPT=twig.py`.
- Record the final command/config, environment, model source/revision, GPU, start/end time, and result paths.

## Constraints and limitations

- This request is inference/evaluation, not training.
- Changing the worker count affects throughput, not the per-prompt sampling configuration. The script does not set an explicit random seed, so generated images and metric values may vary between runs.
- Recheck CUDA 0 availability before launch; its runtime mapping is RTX A5000 even though `nvidia-smi` prints the physical devices in a different order.
- The original shared `twig` environment cannot initialize CUDA because its Torch build targets CUDA 13.2 while the installed driver reports CUDA 12.8. Keep using the new isolated environment.
- Janus-Pro-7B snapshot revision `5c3eb3fb2a3b61094328465ba61fcd4272090d67` was downloaded under `/mnt/mmlab2024nas/anhndt/Thinking-while-Generating_model/Janus-Pro-7B`.
- Storage-policy note added 2026-12-05: the already-running job continues using its loaded checkpoint as-is; do not stop/restart it or move weights. Treat the existing snapshot at `/mnt/mmlab2024nas/anhndt/Thinking-while-Generating_model/Janus-Pro-7B` as reusable and do not download another copy. After this job finishes, first verify the snapshot's exact revision and all consumers; then propose a safe deduplication plan to place/reuse it in `/mnt/mmlab2024nas/anhndt/hf_cache` and update project paths. Wait for user approval before moving files. Before any later Janus-Pro load, check the shared cache for `deepseek-ai/Janus-Pro-7B` at revision `5c3eb3fb2a3b61094328465ba61fcd4272090d67` and configure Hugging Face to use that cache. A shallow scan on 2026-12-05 did not find a Janus entry; this is not grounds to download another copy while the existing snapshot is available. Do not make copies with `local_dir` or `save_pretrained`.
- The repository's original evaluator mount `/mnt/dolphinfs/...` is absent on host 20.245. Compatible public evaluator assets were collected under `/mnt/mmlab2024nas/anhndt/Thinking-while-Generating_evaluator`; provenance and remaining checkpoint-equivalence limits are recorded in `results.md`.
- Use 384x384 images, matching the repository/Janus decoder default and the available resource budget; this reproduction does not claim results at a higher resolution.

## Status

Smoke generation and one-image evaluator checks completed on 2026-12-05. Baseline generation and all eight Baseline metric evaluations completed on 2026-12-06. TWIG-ZS generation-only is active on the selected A5000; at the latest 2026-12-07 check, seven subsets have 300 images each and `complex` has 1/300 (2,101/2,400 total). The pipeline will run TWIG evaluation-only after all images are generated. Both rows use CUDA 0 only and separate output roots. The pipeline log/PID are stored under the Baseline result directory.
