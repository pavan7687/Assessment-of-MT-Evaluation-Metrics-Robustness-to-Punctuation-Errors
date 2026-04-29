#!/bin/bash
# Auto-submit remaining jobs as slots free
JOBS=("synth_realgt_qwen14b_automqm_job.slurm")
for job in "${JOBS[@]}"; do
    while true; do
        N=$(squeue -h -u 25m0803 | wc -l)
        if [ "$N" -lt 5 ]; then
            echo "Slot free. Submitting $job"
            sbatch "$job"
            sleep 30
            break
        else
            echo "$(date +%H:%M:%S) — $N jobs in queue, waiting..."
            sleep 600
        fi
    done
done
echo "All jobs submitted."
