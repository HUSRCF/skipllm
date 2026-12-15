# P4 science multiple choice review

This run recovers the 2026-12-14 queue. Its eight local vLLM workers failed when parsing UUIDs as integers and published no completed shard. The registered input, ../p4.py and local evaluation processes were left intact.

## Generation

The bundle directory contains only the 7,592 training prompts, model hashes, receipts and the ROCm runner. Gold keys and the P1 panel stay on the local host. prepare_rocm.py checks the stored plan, prompt texts, answer rotations, unique origins and P1 origin exclusion. It computes exact prompt token hashes. bundle/run.sh checks these hashes again on DiamondHill and verifies the model files and existing page isolation before starting workers.

The eight MI250 workers use stock Qwen3.5-9B BF16 with Transformers and FLA, greedy decoding, thinking disabled, a 384-token generation cap and a 2,048-token context. Each worker receives 949 prompts in batches of up to 64. Hardware and inference backend may affect individual greedy outputs. The original CUDA UUID launch path has not been used or modified.

## Local verification

watch.sh runs collect.py on CPU. It verifies plan, batch and shard hashes, exact coverage and output order, reconstructs the original queue layout and calls the original p4.aggregate(). Both permutations must finish and match their respective keys under the original format checks. The original-order answer must also fit 18–220 supervised tokens. WebInstruct and ARC-Challenge have priority over ARC-Easy. Question rank breaks ties.

For a repeatable audit after done.json appears, run from this directory

    ( source ../env.sh && "$py" -B p4-rocm-20261215/audit.py )
    python -B -c 'from find_risks import review_flags; review_flags()'

review-manifest.json links the two separate candidate lists relative to development. Only zh-amd/review-v2/zh-aligned.review.jsonl is the Chinese review source. The old arithmetic-only file stays excluded. Failure counts stop at the first rejection per question. Generation-level truncations in done.json count both orders. context-check.json is a manual screening aid. Matching both keys cannot establish that every derivation is valid. No file here authorizes training, edits a split or changes a threshold.

## Recommended review files

Start with screened-manifest.json. It points to science-mcq.screened.review.jsonl and the Chinese review file. They remain separate and require manual review. The original automatic list and receipts are unchanged.

Screening identified two missing graphs, a missing chemical equation, an unspecified reaction with an elimination cue, another elimination cue, and a pair of ambiguous choices. The six IDs and reasons are in science-holds.jsonl. The six next eligible ARC-Easy candidates were taken in the original ranking. This post-hoc check examined flagged contexts and a sample of answers. It is not an exhaustive human verification of all derivations.

    ( source ../env.sh && "$py" -B p4-rocm-20261215/screen.py )
