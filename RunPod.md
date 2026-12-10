# Running the three-hop series on Runpod

For a fresh pod follow sections 1–3 of [the environment and cache runbook](RunPod_two_hop.md). The same Qwen checkpoint, verified lens and virtual environment are used here. The old two-hop launch commands remain in that archive.

## Launch with the resident worker

From a second terminal, while the worker is idle, update the exact checkout it uses:

    git -C /root/head-jlens-tracing pull --ff-only origin main

If you already see qwen>, enter the stage name:

    three_hop

To start a new resident worker in Bash:

    cd /root/head-jlens-tracing
    unset PYTHONPATH
    export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
    export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
    .venv/bin/python -m head_jlens_tracing.experiments.resident

Enter three_hop at its prompt. Use tmux if disconnecting. For one standalone run after setting the same environment:

    run_dir="/workspace/results/three-hop-$(date -u +%Y%m%dT%H%M%SZ)"
    .venv/bin/python -m head_jlens_tracing.experiments.three_hop --run-dir "$run_dir"

## Watch and archive

Set run_dir to the directory printed by resident in a separate terminal:

    tail -F "$run_dir/progress.log"

After completion:

    cat "$run_dir/status.json" "$run_dir/gate.json"
    py=/root/head-jlens-tracing/.venv/bin/python
    "$py" -m head_jlens_tracing.experiments.pipeline archive --run-dir "$run_dir"
    "$py" -m zipfile -t "${run_dir}-results.zip"

## Experimental design

The stage generates 12 validation, 60 development and 32 test families with disjoint IDs. Facts give all three mappings in shuffled order. The question asks only for the final color. A shared validation set yields 24 ownership-swap pairs and 24 rule-swap pairs with distinct colors. Each check requires at least 20 fully correct pairs. A failed gate saves raw answers and stops before lens loading.

Development selects A at the queried name across all attention layers with room for two later attention layers. The fitted locker centroids define a direction; amplitude is the mean distance between distinct centroids. For each family, both rule contexts get exactly the same signed perturbation. B is selected by the rule-oriented item-margin change at the subject or answer boundary, with at least one later attention layer. Selection also records the unrestricted best receiver and a reachable downstream item readout C. The independent linear readout uses item centroids from clean development B activations. All sites and parameters are frozen before test. C is a readout of propagation; changes at B alone do not identify where the item lookup was computed.

Test uses answer-preserving and answer-changing assignments, both rule orientations, an equal-norm random sender direction, clean B restoration and same-layer control-head restoration. Inspect both raw rule orientations in test.jsonl: the primary hypothesis predicts opposite signs in the fixed item contrast. summary.json averages the signed effect across rule orientations and bootstraps whole families. A positive oriented mean alone can arise from an effect in only one orientation. For mediation compare the free-minus-restored change at C with the matched-head control. The color margin is behaviorally interpretable primarily on distinct-color trials; same-color trials track the same diagnostic color contrast although the correct answer stays fixed. test.jsonl includes clean generated answers; patched output is measured by color margin. Successful status is three_hop_complete.
