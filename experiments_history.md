# Three-hop experiment history

Task: name → locker → item → color. The primary endpoint is rule-dependent transfer from a locker representation to an internal item readout. Append an entry after analyzing each completed run.

The previous series and its evidence for locker-to-locker transfer are recorded in [the two-hop history](experiments_history_two_hop.md).


## 2026-12-11 — Initial three-hop behavioral gate

The run stopped with gate_failed before sender discovery, lens interventions or test evaluation. Qwen3.5-4B revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a generated 39/48 correct individual answers (81.25%). Ownership-swap paired accuracy was 16/24 (66.67%) and rule-swap paired accuracy 17/24 (70.83%). Both required at least 20/24 fully correct pairs. Seven of the twelve validation families had all four answers correct.

All nine errors were valid color words. They occurred in five families, with counts 3, 2, 2, 1 and 1. Seven wrong answers matched colors of items outside the two swapped entities; two matched the alternative item within that pair. Expected colors were checked against the saved family assignments and the generator's owner/rule mapping. This identifies a behavioral failure rather than a parser failure, without locating which retrieval step failed.

Next diagnostic proposal: evaluate the three individual links and the two partial compositions on separate development families, then compare shuffled and grouped fact order on identical scenes. Keep the paired threshold and reserve untouched evaluation families after prompt selection. No conclusion about a three-hop circuit can be drawn from this run.

[Gate](results/qwen-three_hop-20261211T092646899724Z-results/gate.json) · [Raw generations](results/qwen-three_hop-20261211T092646899724Z-results/generations.jsonl) · [Family assignments](results/qwen-three_hop-20261211T092646899724Z-results/families.json)


## 2026-12-11 — Three-hop model comparison with thinking disabled

Run: `three-hop-comparison-20261211T102610Z-results`. The comparison completed successfully on an NVIDIA A40 using BF16, deterministic generation and max_new_tokens=8. Both models received identical task prompts and expected answers: 12 validation families, four owner/rule combinations per family, 48 answers. Explicit thinking was disabled; this does not establish anything about internal reasoning.

| Model | Individual answers | Ownership pairs | Rule pairs | Fully correct families | Gate |
| --- | --- | --- | --- | --- | --- |
| Qwen3.5-4B, previous baseline | 39/48 (81.25%) | 16/24 (66.67%) | 17/24 (70.83%) | 7/12 | Fail |
| Qwen3-8B | 40/48 (83.33%) | 17/24 (70.83%) | 18/24 (75.00%) | 7/12 | Fail |
| Qwen3.5-9B | 45/48 (93.75%) | 21/24 (87.50%) | 21/24 (87.50%) | 9/12 | Pass |

Each paired check requires both generated colors to be correct, with at least 20/24 passing pairs. All outputs were parseable; punctuation and capitalization are accepted. Qwen3.5-9B corrected five of the eight Qwen3-8B errors and introduced no new errors on these prompts. Its three remaining errors occurred in separate families:

- ACDB-coin-key-book-ring, owner=1, rule=1: green instead of yellow.
- CDAB-key-ring-book-coin, owner=0, rule=0: green instead of blue.
- ADCB-coin-key-book-ring, owner=0, rule=1: green instead of yellow.

These observations support selecting Qwen3.5-9B for the next behavioral confirmation. They do not prove a general scaling effect: the models differ in architecture and training, and the sample is small. The 48 answers and the two sets of 24 pairs share only 12 families, so they must not be treated as independent observations. Passing by one pair above the minimum is not evidence that population paired accuracy reliably exceeds 80%.

Next steps: confirm the unchanged task on a larger, newly generated behavioral set with disjoint family identities, preserving mechanistic test data. Report both paired endpoints and family-cluster uncertainty; freeze the model and prompt before mechanistic evaluation. If confirmed, fit and validate model-specific head J-lens readouts for Qwen3.5-9B, then search internal locker-to-item transfer with rule-dependent direction reversal and causal restoration controls. The 4B fitted lens cannot be reused for 9B. No head selection, lens fitting or circuit evidence was produced by this behavioral comparison.

Revisions: Qwen3-8B `b968826d9c46dd6066d109eabc6255188de91218`; Qwen3.5-9B `c202236235762e1c871ad0ccb60c8ee5ba337b9a`. Runtime: torch 2.11.0+cu128, transformers 5.27.0.

[Comparison](results/three-hop-comparison-20261211T102610Z-results/comparison.json) · [8B generations](results/three-hop-comparison-20261211T102610Z-results/qwen3-8b/generations.jsonl) · [9B generations](results/three-hop-comparison-20261211T102610Z-results/qwen3.5-9b/generations.jsonl)
