#!/bin/bash
model_path=${MODEL_PATH:-Janus-Pro-7B}   # Local path to the pre-trained model weights
output_folder=${OUTPUT_FOLDER:-twig}     # Subfolder name for this specific evaluation task
base_output=${BASE_OUTPUT:-/path/to/your/project/results} # Root directory for generated images and scores
file_name=${EVAL_SCRIPT:-twig.py}         # The evaluation script to execute

n=${NUM_GPUS:-8}           # Number of concurrent workers/GPUs
threshold=${THRESHOLD:-90} # Reflection score threshold to trigger layerwise regeneration
generation_only=${GENERATION_ONLY:-0}
evaluation_only=${EVALUATION_ONLY:-0}

if [[ $generation_only == 1 && $evaluation_only == 1 ]]; then
    echo "GENERATION_ONLY and EVALUATION_ONLY are mutually exclusive." >&2
    exit 2
fi

run_parallel_eval() {
    local subset=$1
    local output_path=$base_output/$output_folder/$subset
    local -a resume_args=()
    local -a worker_pids=()
    if [[ ${RESUME:-0} == 1 && ${file_name##*/} == baseline.py ]]; then
        resume_args+=(--resume)
    fi
    echo "Subset: $subset"
    for i in $(seq 0 $((n - 1))); do
        echo "Run $i (index=$i)"
        local cuda_device=${CUDA_DEVICE:-$i}
        CUDA_VISIBLE_DEVICES=$cuda_device python3 "$file_name" \
            --idx $i --num_workers $n \
            --model_path "$model_path" --output_path "$output_path" \
            --theta $threshold --dataset "dataset/${subset}_val.txt" "${resume_args[@]}" &
        worker_pids+=("$!")
    done
    if [[ $generation_only == 1 || ${file_name##*/} == baseline.py ]]; then
        local worker_pid worker_status first_failure=0
        for worker_pid in "${worker_pids[@]}"; do
            worker_status=0
            wait "$worker_pid" || worker_status=$?
            if (( first_failure == 0 && worker_status != 0 )); then
                first_failure=$worker_status
            fi
        done
        if (( first_failure )); then
            echo "Generation failed for subset $subset (${file_name##*/}, exit $first_failure)." >&2
            return "$first_failure"
        fi
    else
        wait
    fi
    echo "Subset $subset generation done."
    echo "----------------------------------------"
}

for subset in color shape texture non_spatial spatial 3d_spatial numeracy complex; do
    if [[ $evaluation_only != 1 ]]; then
        run_parallel_eval "$subset" || exit $?
    fi
    if [[ $generation_only == 1 ]]; then
        continue
    fi

    echo "Running post-evaluation."
    output_path=$base_output/$output_folder/$subset
    case $subset in
        color|shape|texture)
            (cd BLIP && bash test.sh "$output_path") || exit $?
            ;;
        non_spatial)
            (cd CLIP && python3 CLIP_similarity.py --outpath="${output_path}") || exit $?
            ;;
        spatial)
            (cd UniDet && python3 2D_spatial_eval.py --outpath "$output_path") || exit $?
            ;;
        3d_spatial)
            (cd UniDet && python3 3D_spatial_eval.py --outpath "$output_path") || exit $?
            ;;
        numeracy)
            (cd UniDet && python3 numeracy_eval.py --outpath "$output_path") || exit $?
            ;;
        complex)
            echo "output_path: $output_path"
            (cd UniDet && python3 2D_spatial_eval.py --outpath "$output_path" --complex=True) || exit $?
            (cd CLIP && python3 CLIP_similarity.py --outpath="${output_path}" --complex=True) || exit $?
            (cd BLIP && bash test.sh "$output_path") || exit $?
            (cd 3_in_1_eval && python3 3_in_1.py --outpath="$output_path") || exit $?
            ;;
    esac
    echo "Subset $subset completed!"
    if [[ $subset != complex ]]; then
        echo "----------------------------------------"
    fi
done
