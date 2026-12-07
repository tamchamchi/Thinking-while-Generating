# Table 4 Baseline and TWIG-ZS: Reproduction Status

Date: 2026-12-07  
Repository base revision: `658830880b5172df56a4f08847241a3424d1598d`  
Host: `20.245` (`mmlab-SYS-420GP-TNR`)  
Selected device: CUDA logical `cuda:0`, RTX A5000, PCI `56:00.0`  
Model: `deepseek-ai/Janus-Pro-7B`, revision `5c3eb3fb2a3b61094328465ba61fcd4272090d67`

## Status

Both generation paths and the benchmark evaluator components passed smoke runs on the selected A5000. Baseline generation and all eight Baseline metrics completed on 2026-12-06. The first attempt stopped during `color` after 111 images; those PNGs were retained and validated, then resume generated only missing files. One chained evaluation attempt was interrupted by a launcher syntax error after the launcher was replaced while executing; the stable evaluation-only run then completed. At the latest check on 2026-12-07, TWIG-ZS has 300 images in each of `color`, `shape`, `texture`, `non_spatial`, `spatial`, `3d_spatial`, and `numeracy`; generation of `complex` has begun with 1/300 images (2,101/2,400 total). TWIG scores have not been computed yet; evaluation starts after all images are generated. The first complex sample took about 75 seconds, so remaining generation time is not yet stable enough to estimate reliably.

## Paper targets and observed results

| Method | Color | Shape | Texture | 2D-Spatial | 3D-Spatial | Non-Spatial | Numeracy | Complex (3-in-1) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Janus-Pro-7B Baseline, paper | 63.59 | 35.28 | 49.36 | 20.61 | 32.94 | 30.85 | 41.32 | 35.59 |
| Janus-Pro-7B Baseline, this run | 53.25 | 32.99 | 41.97 | 16.93 | 28.48 | 31.30 | 45.21 | 38.45 |
| TWIG-ZS, paper | 73.11 | 41.55 | 64.77 | 21.98 | 33.68 | 30.90 | 36.58 | 48.16 |
| TWIG-ZS, this run | — | — | — | — | — | — | — | — |

The TWIG-ZS dashes mean its full-row metrics have not yet been computed. The smoke outputs are generation checks, not benchmark results. Baseline scores above are the generated evaluator averages multiplied by 100 to match Table 4's scale. At the initial interruption, Baseline had 111/2,400 images; resume completed the row without overwriting those files.

Baseline difference from paper (run minus paper), in Table 4 points: Color −10.34, Shape −2.29, Texture −7.39, 2D-Spatial −3.68, 3D-Spatial −4.46, Non-Spatial +0.45, Numeracy +3.89, Complex +2.86. Evaluator provenance, including the public UniDet R50 checkpoint source, is documented below; exact byte-for-byte equivalence to the inaccessible private R50 checkpoint cannot be confirmed.

The eight validation files each contain 300 prompts when read as text lines, for 2,400 prompts total; `wc -l` reports 2,394 because six files lack a final newline. A rough linear estimate from smoke generation times is about 19.5 A5000-hours for Baseline and 28.4 hours for TWIG-ZS, about 47.9 hours combined before evaluator time and process startup. The resumed Baseline generation has been running near 20 seconds per image, so its remaining generation time is lower; actual runtimes vary by prompt.

## Smoke generation

The prompt was the first line of `dataset/complex_val.txt`: `The red hat was on top of the brown coat rack.` Each path produced one RGB PNG at 384x384. This is the repository and Janus-Pro decoder default (`img_size=384`, `patch_size=16`), and it is the chosen resolution under the available compute budget; no higher-resolution result is claimed.

| Method | Command settings | Elapsed generation time | Output |
|---|---|---:|---|
| Baseline | `baseline.py`, `--idx 0 --num_workers 1 --theta 90` | 29.25 s | `/mnt/mmlab2024nas/anhndt/Thinking-while-Generating_results/smoke_baseline/complex/samples/The red hat was on top of the brown coat rack._000.png` |
| TWIG-ZS | `twig.py`, `--idx 0 --num_workers 1 --theta 90` | 42.65 s | `/mnt/mmlab2024nas/anhndt/Thinking-while-Generating_results/smoke_twig/complex/samples/The red hat was on top of the brown coat rack._000.png` |

The evaluator pipeline was also smoke-tested on one Baseline image. Observed one-image component outputs were CLIP `0.338867`, BLIP VQA `0.9167`, UniDet 2D spatial `0.0`, UniDet 3D spatial `0.0`, and the merged 3-in-1 score `0.45835`. Numeracy was smoke-tested separately on a generated `two boys` image and returned `1.0`. These are diagnostic checks on one sample only and are not benchmark scores.

Commands used the isolated environment `/mnt/mmlab2024nas/anhndt/miniconda3/envs/Thinking-while-Generating_twig_repro`, PyTorch `2.5.1+cu121`, Transformers `4.38.2`, Detectron2 `0.6`, NumPy `1.26.4`, OpenCV `4.10.0`, and model directory `/mnt/mmlab2024nas/anhndt/Thinking-while-Generating_model/Janus-Pro-7B`.

CUDA device enumeration needs care: PyTorch's unmasked logical `cuda:0` is the RTX A5000, while `nvidia-smi` lists that card at physical index 2. Setting `CUDA_VISIBLE_DEVICES=2` selected a 16 GB A4000 and caused an OOM before an image was written. Retrying with `CUDA_VISIBLE_DEVICES=0` correctly exposed the A5000 (24 GB) and both smoke runs completed. The failed attempt created no sample image.

## Evaluator assets and provenance

The repository's original `/mnt/dolphinfs/...` mount is absent on host 20.245, so backward-compatible path overrides were added. `EVAL_CKPT_ROOT` selects the local checkpoint bundle, and `TWIG_BERT_TOKENIZER_PATH` selects the local BLIP tokenizer. The model files are stored under `/mnt/mmlab2024nas/anhndt/Thinking-while-Generating_evaluator`.

| Asset | Source and revision | SHA-256 / verification |
|---|---|---|
| `ViT-B-32.pt` | OpenAI CLIP official ViT-B/32 URL | `40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af` (matches URL's expected SHA-256) |
| `model_base_vqa_capfilt_large.pth` | Official BLIP VQA checkpoint URL referenced in `BLIP/configs/vqa.yaml` | `7a7d546209f1ccfa8b3cd3a0138c53e0d1e95e4a4bc280bef8f67e20fe4925ae` |
| Prismer/UniDet expert files | `shikunl/prismer`, revision `5578a7b42469f6b9442dd2ed85db824be5400f7c` | Pinned Hub revision; RS200 SHA-256 `b19a836811c0d0d7aebf04f83ff4ea1da77ccf57b85cd65819746c1fccbff258` |
| `Unified_learned_OCIM_R50_6x+2x.pth` | `maze/aigc`, revision `4a9d177eb25714353deab7514f16c632ff963098` | `630dbe1eb012a8985016b7b8ca96aa7f9db588ac8921604cf9eea81d6c9f6e21`; same content hash is published by a second Hub mirror |
| BERT tokenizer files | `google-bert/bert-base-uncased`, revision `86b5e09` | Tokenizer/config files only; no BERT model weights downloaded |

The BLIP evaluator additionally hard-coded a separate BERT tokenizer directory under `/mnt/dolphinfs`; that path now has a compatible local override. All five evaluator paths needed for the Table 4 categories (CLIP, BLIP, UniDet spatial, UniDet depth/3D, and UniDet R50/numeracy) passed one-image smoke runs. UniDet weights came from public mirrors because the original private checkpoint mount is not available; the R50 file's SHA-256 matches two independent mirrors, but no checksum for the inaccessible private copy was available for byte-for-byte comparison.

Dependency adjustments in the isolated env after smoke failures: `setuptools==80.10.2` restores `pkg_resources` needed by the repo's CLIP code; `Pillow==9.5.0` restores the `Image.LINEAR` alias needed by this pinned Detectron2; `word2number==1.1` is missing from `requirements.txt` but imported by the numeracy evaluator. These changes do not affect metric formulas.

## Kết luận

The Janus-Pro checkpoint loads, both generation paths produce 384x384 smoke samples, and all evaluator components required for Table 4 produced outputs on smoke inputs. Baseline generation and evaluation are complete; the measured row is recorded above. TWIG-ZS generation is underway and its evaluation is pending. The row comparison remains provisional until TWIG-ZS finishes; the public R50 checkpoint limits exact checkpoint equivalence for the reported UniDet-derived metrics.

## Kiến thức cho vòng sau

Preserve the recorded model/evaluator revisions and use `CUDA_VISIBLE_DEVICES=0` for the selected CUDA logical device. Keep the partial 111 images and validate/skip them during resume. Report full metrics separately from the one-image smoke values; note that the R50 checkpoint was fetched from public mirrors and cannot be compared against the private original file hash.
