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


## 2026-12-11 — Independent larger behavioral confirmation

Run: `three-hop-independent-20261211T110017Z-results`; status `comparison_complete`. Both pinned checkpoints completed on NVIDIA A40, BF16, deterministic eight-token generation, thinking disabled. Seed 20261211 generated eight color/order variants for each of the 40 canonical assignment families excluded from all original validation, development and test splits: 320 scenes and 1,280 answers per model.

Audit of raw records confirmed unique and complete owner/rule combinations, correct expected colors against the generator, identical task prompts between models, matching dataset digests, and no assignment-cluster overlap with the reserved splits. Recomputed metrics matched the saved summaries.

| Model | Individual accuracy | Ownership paired accuracy | Rule paired accuracy | Gate |
| --- | --- | --- | --- | --- |
| Qwen3-8B | 917/1280 = 71.64% [69.06, 74.22] | 333/640 = 52.03% [48.13, 56.25] | 357/640 = 55.78% [51.72, 60.00] | Fail |
| Qwen3.5-9B | 1165/1280 = 91.02% [88.59, 93.13] | 535/640 = 83.59% [79.06, 87.34] | 541/640 = 84.53% [80.63, 87.97] | Pass |

Brackets are 95% percentile bootstrap intervals, resampling 40 whole assignment clusters (2,000 replicates, seed 42). Gate remains the prespecified point threshold: at least 512/640 fully correct pairs for each endpoint. The ownership interval for 9B crosses 80%; do not claim a confidence-bound guarantee or joint 95% assurance for both endpoints. These are intervals under assignment-cluster resampling within this fixed task, not guarantees across tasks, vocabulary or model families.

All four answers were correct in 236/320 scenes for 9B and 125/320 for 8B. Qwen3-8B produced 21 unparseable answers, including locker labels and longer sentence prefixes; Qwen3.5-9B produced none. The 8B failures are not predominantly parsing failures: it had 363 wrong individual answers, of which 342 were parseable wrong colors. Some longer outputs appear truncated under the unchanged eight-token limit; changing the parser or decoding budget would constitute a separate protocol, not a correction to this score.

A paired cluster bootstrap on the same scenes estimated 9B minus 8B differences: individual +19.38 percentage points [16.48, 22.03], ownership +31.56 [27.03, 35.78], rule +28.75 [24.38, 32.97]. The comparison supports selecting 9B for this task and protocol; architecture/training differences prevent interpreting it as an isolated parameter-count effect. Relative to the pilot, both declined, especially 8B; the independent assignments and color/order variations do not identify which distribution feature caused the decline.

Decision: proceed with Qwen3.5-9B and retain the original task, prompt and gate. Next, fit and audit model-specific head J-lens readouts before searching internal locker-to-item transfer. Keep the mechanistic development/test split untouched by behavioral model selection; freeze selection on development and report test effects both over all prespecified cases and over a clearly reported clean-correct subset, without silently dropping failures. Continue to require rule-dependent reversal and causal restoration controls. This run establishes behavioral suitability under the agreed criterion, not a reasoning circuit or an internal algorithm. Do not reuse the 4B lens weights for 9B.

[Comparison](results/three-hop-independent-20261211T110017Z-results/comparison.json) · [8B uncertainty](results/three-hop-independent-20261211T110017Z-results/qwen3-8b/uncertainty.json) · [9B uncertainty](results/three-hop-independent-20261211T110017Z-results/qwen3.5-9b/uncertainty.json)

## 2026-12-14 - All-layer structural validation and projected VJP pilot

Both [structural](results/structural-9b-20261214T112735Z-diagnostics/status.json) and [comparison](results/vjp-9b-20261214T113357Z-diagnostics/summary.json) runs completed on the pinned Qwen3.5-9B. Both used the same two preflight texts. All 64 layer-prompt checks passed in each run, covering 8 full attention and 24 DeltaNet mixers and 32 MLPs. Maximum relative errors were about 3e-7 for FP32 head recomposition, 0.00171 for the mixer chain rule and 0.00242 for the MLP chain rule. These validate the output anchors on these inputs. Recurrent state mechanisms were not audited.

On A40 with dim_batch 4 and two 128-token fit texts, direct VJPs for 16 concept rows took 2.569 s versus 481.857 s for the full basis (187.6x loop speedup, projected first). Both peaked at 23.11 GiB allocated and 23.59 GiB reserved. Matrix storage was 15.75 MiB versus 3.94 GiB. Overall comparison elapsed time was 11m32s including loading and serialization. A single timing pair cannot establish sustained throughput.

Across 63 A/B anchors the median relative Frobenius discrepancy between direct VJPs and U @ J was 1.10%, maximum 2.45% at A0. The worst individual direction reached 7.72% at A0. The equality holds in exact arithmetic. BF16 rounding is a plausible contributor. The diagnostics archive does not include tensors for independent recomputation.

| Within-layer rankings | Direct VJP vs full linear top-1 | Full RMSNorm vs full linear top-1 | Mean normalized vs linear top-3 overlap |
| --- | --- | --- | --- |
| Full attention | 758/768 | 337/768 | 67.9% |
| DeltaNet | 2280/2304 | 522/2304 | 36.6% |
| Overall | 3038/3072 | 859/3072 | 44.4% |

Recomputed from rankings.json. These correlated comparisons cover two development families, two rule settings, owner 0, the answer boundary and 24 signed contrasts per layer. They do not measure across-layer sender selection, MLP rankings, lens convergence or causal accuracy. The discrepancy with RMSNorm changes the scientific score definition. Preserve both scoring rules. Next compare their selected heads by matched interventions on development, including the subject position and both owners. Measure projected ranking stability across nested corpus budgets before committing to a large full fit. Reserve mechanistic test for frozen decisions.

## 2026-12-14 - Experiment 3. Projected VJP convergence

[Convergence run](results/convergence-9b-20261214T120759Z-results/status.json) completed. All recorded artifact hashes verified and the n1000 digest matches the causal run. The first and last completed prompts were 21m26s apart. The full run took about 24m30s. The same 16 concepts and 63 residual anchors were retained.

| N vs 1000 | Median relative matrix error | Worst error | Mean direction cosine | Mean Spearman | Top-1 / top-5 overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | .785 | 19.736 | .685 | .765 | .938 / .938 |
| 8 | .336 | 5.053 | .836 | .881 | 1 / .988 |
| 32 | .165 | 1.542 | .939 | .943 | 1 / 1 |
| 128 | .067 | .456 | .989 | .981 | 1 / 1 |
| 256 | .047 | .273 | .996 | .989 | 1 / 1 |
| 512 | .028 | .146 | .999 | .998 | 1 / 1 |
| Disjoint 500 vs 500 | .051 | .285 | .995 | .991 | 1 / 1 |

Top-5 measures set overlap. The 16 ranking comparisons average four overlapping groups, two positions and two concepts on eight fixed development families. Nested samples share data with the reference. [Disjoint halves](results/convergence-9b-20261214T120759Z-results/split_half.json) confirm stable leaders on these scenes, with A0 still the worst anchor. The 1000-text estimate is a reference, not ground truth. Reuse n1000 for analysis and consider 128 for pilots. Stability does not establish semantic or causal validity.

## 2026-12-14 - Experiment 4. Causal sender benchmark

[Selection](results/causal-9b-20261214T123340Z-results/selection.json) and [method means](results/causal-9b-20261214T123340Z-results/by_method.json). Eight selection families and 12 separate evaluation families were drawn from development. All 384 unique site/family/rule/owner records were present. There were 45/48 correct clean generations and 21/24 fully correct ownership pairs. No generated color changed. The 42 correct-pair directions per site show the same main pattern.

Linear2, VJP1000 and direct selected identical boundary sites in order L27H11, L23H0, L23H9. Normalized2 moved only L27H11 to the subject. Activation norm replaced the first site with L27H1 at the boundary. Mean donor-oriented color margin shifts across individually patched heads were +0.669 for the three identical selections, +0.613 for normalized, +0.712 for norm and +0.008 for random. Shared sites were executed once. The single random draw included only earlier DeltaNet layers and does not control for depth or architecture. No advantage over direct selection was demonstrated.

| Patched site | B28 locker | B28 item | Color margin [95% interval] |
| --- | ---: | ---: | ---: |
| L23H0 boundary | +1.996 | +7.941 | +1.060 [0.775, 1.390] |
| L23H9 boundary | +0.553 | +1.417 | +0.767 [0.598, 0.928] |
| L27H11 boundary | +5.844 | -0.266 | +0.178 [0.126, 0.232] |
| L27H11 subject | +0.053 | +0.004 | +0.010 [-0.005, 0.026] |
| L27H1 boundary | -0.095 | -0.659 | +0.310 [0.220, 0.393] |

Exploratory percentile intervals resample 12 family means, 5000 draws, seed 42. B28 refers to the block output at the answer boundary. Full donor patches can carry item and color directly. A downstream residual shift can also reflect the original write carried through skip connections. Neither the negative item shift nor zero switches establish compensation. L23H0 color effects were positive under both rules (+0.977 and +1.144). Unrestricted item rankings on selection scenes nominate L27H6, L23H7 and L27H5 at the boundary. They have not been tested as mediators.

Next use fresh development families from index 22 onward. Separate direct residual carry from downstream recomputation. Compare full and locker-only L23H0 patches with a fixed sender direction across rules, same-color controls and matched random directions. Measure receiver writes including L24-26 DeltaNet and MLPs. Restore clean receiver activations against matched controls before claiming mediation. Keep mechanistic test sealed. A separate selector comparison needs divergent rankings and matched random sites.

## 2026-12-14 - Expanded family behavioral gate

[Gate](results/expanded-gate-9b-20261214T131526Z-results/gate.json) and [family bootstrap](results/expanded-gate-9b-20261214T131526Z-results/uncertainty.json). Qwen3.5-9B at the same pinned revision, greedy decoding with thinking disabled, passed both prespecified 360/450 thresholds. Transformers was 5.27.1 versus 5.27.0 in the prior pilot. Dataset and record fingerprints matched. Verified 1,125 distinct family IDs, 900 unique validation combinations, and the correct three facts and answer for each prompt. All 20 space-prefixed concepts have distinct single-token IDs.

| Endpoint | Correct | Accuracy | 95% family bootstrap interval |
| --- | ---: | ---: | ---: |
| Individual | 834/900 | 92.67% | 90.56-94.56% |
| Ownership | 387/450 | 86.00% | 82.22-89.56% |
| Rule | 390/450 | 86.67% | 83.11-90.00% |

All four generations were correct in 175/225 families. All errors were parseable. Of 66 wrong colors, 22 matched the swapped alternative and 44 matched distractors. This breakdown does not localize the failed hop. When both queried links used new labels, 91/100 individual answers were correct. Among families containing each new focal label, ownership/rule success counts out of 150 were E 131/131, F 125/126, pen 127/127 and cup 132/133 (two counts per label). These overlapping subgroup checks are exploratory.

Individual results varied across targets, e.g. A 150/150 versus C 130/150 and book 147/150 versus key 127/150. Check label sensitivity in subsequent rankings. Qualify the expanded task for selection. Verify compatibility of the original 16 directions before appending four VJPs for E, F, pen and cup on the same fit tokens. Preserve per-family scores across 450 selection families and check stability by 225 focal strata. Reserve evaluation and test. No causal inference follows from this behavioral run.

## 2026-12-14 - Frozen concept panel and CPU positional estimator pilot

Verified 256 distinct space-prefixed single tokens using the pinned Qwen3.5-9B tokenizer. Controls were fixed before scoring the expanded panel. Names and letters use associations, not synonyms. Frequency matching uses the finite WikiText fit sample and is approximate.

The [CPU reference](tests/jlens/omega_cpu_reference.json) uses one nonlinear causal cumulative-sum graph, 32 positions, width 8, one output direction and 32 sign seeds in float64. Explicit autograd Jacobian and coordinate sweeps agree. Pooled relative error was 3.86e-16. At eight iid probes median relative errors were 1.77%, 31.82%, 28.39% and 52.20% across lag 0, 1-4, 5-16 and 17+. Randomized orthogonal probes gave 1.77%, 25.85%, 24.63% and 42.36%. Complete orthogonal coverage gave maximum relative error below 1.2e-15. An exhaustive small sign-space test checks the expectation. This demonstrates the estimator identity and the risk of noisy distant bins on a synthetic example. It does not establish accuracy on Qwen or functional separation of positional modes. Check the real-model pilot before using approximate rankings.

## 2026-12-14 - Qwen3.5-9B positional audit and 256-direction standard fit

Both A40 stages completed. [Vocabulary fit](results/vocab256-9b-20261214T140042Z-results/status.json) took about 34m46s including setup. Both SHA-256 checks passed. All 63 matrices are finite [256,4096]. Fit token IDs match the prior n128 prefix and the first 16 output directions are identical. Maximum relative Frobenius discrepancy for those rows across anchors was 2.113e-7. The expanded fit is ready for exploratory scoring. This comparison says nothing about convergence of the other 240 directions or their semantic specificity.

[Omega audit](results/omega-9b-20261214T134944Z-results/omega_summary.json) took about 8 min including setup, 4m58s in the audit. Two WikiText prefixes, 32 valid positions each, four directions (A, coin, blue, pen), 63 anchors. Coordinate VJPs are the BF16 reference. Standard pooled versus summed exact bins had median relative error 0.61% and maximum 2.34%. Recomputed medians exclude zero reference norms. All eight A31 cases have zero future response for every off-diagonal bin because only the positionwise MLP and residual remain. Report absolute errors there. Dividing by the 1e-20 floor explains the extreme maxima in the original summary.

| Median relative error | Diagonal | Lag 1-4 | Lag 5-16 | Lag 17-31 |
| --- | ---: | ---: | ---: | ---: |
| IID 32 | 5.78% | 50.57% | 67.31% | 101.50% |
| Orthogonal 8 | 8.78% | 64.79% | 98.74% | 144.46% |
| Orthogonal 16 | 5.21% | 44.65% | 53.56% | 87.01% |
| Orthogonal 32 | 0.50% | 0.74% | 0.85% | 1.24% |

Post-hoc control using omega.pt. Let F be the exact sum of off-diagonal bins, D the reference diagonal, Dhat its randomized estimate, and P the directly pooled VJP. For each nonzero F, bound the relative error of P-Dhat by abs(a-b)/norm(F) and (a+b)/norm(F), where a=norm(Dhat-D) and b=norm(P-D-F) from the saved pooled absolute error. The pooled vector was not saved. With eight orthogonal probes the median lies between 6.22% and 8.19%, versus 63.65% for summing the three noisy future bins. At 16 probes the bounds are 3.82-5.92% versus 34.01%. This only recovers aggregate future influence. Pooling, masks and inputs must match. Do not subtract these short-prefix diagonals from the 128-text standard fit.

Median norm(F)/norm(D) was 2.028, 1.702, 0.603 and 0.284 over layers 0-7, 8-15, 16-23 and 24-30 respectively. This exploratory depth pattern does not establish reasoning roles. Shared probes across concepts and two prompts limit inference. Next verify pooled-minus-diagonal directly on longer prompts and independent seeds, save pooled vectors, compare rankings to exact subsets and use matched negative controls. Proceed with standard per-family scoring on selection only. Defer fine-grained randomized lag attribution.

## 2026-12-14 - Full semantic selection and 64-position Omega audit

Both A40 runs completed at 5f4cd71. Local diagnostic archives matched remote SHA-256. Full per-rule deltas and audit vectors remain on RunPod. [Semantic](results/semantic-9b-20261214T153444Z-results/summary.json) uses the pooled 128-text lens, not the new Omega estimator. All saved family metrics are finite across 450 selection families, 1,800 prompts, two positions, 896 heads and 32 MLPs. Neither evaluation nor test was used.

For owner 1 minus owner 0, subtract old from new token scores and average the two rules within each family. Specificity subtracts the analogous frequency-control contrast. Leaders below maximize mean specificity among heads. Rank averages the new descending and old ascending midranks within the 256-token panel. Wins count unordered focal pairs where the head leads on the pair mean.

| Target and position | Head | Specificity | Neighbor contrast | Mean rank | Positive families | Pair wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Locker subject | L27H11 | 8.03 | -0.04 | 2.42 | 100% | 15/15 |
| Locker last | L27H11 | 10.71 | -0.08 | 10.11 | 100% | 15/15 |
| Item subject | L27H6 | 1.47 | 0.17 | 50.25 | 95.1% | 8/15 |
| Item last | L27H6 | 11.84 | 1.44 | 46.81 | 94.9% | 7/15 |
| Color subject | L27H4 | 0.44 | 0.06 | 66.26 | 97.3% | 5/6 |
| Color last | L31H14 | 17.24 | 1.71 | 2.13 | 100% | 4/6 |

L27H6 won all five coin pairs at the last position, but only two of ten others. For book/key it scored -0.02 versus 19.49 for L23H7. L27H0 led three other book pairs. The strongest last-position DeltaNet heads were L28H29 (locker 1.56), L29H9 (item 2.38) and L26H17 (color 10.61). MLP31 had item contrast 10.16 and mean rank 13.09. These are exploratory associations. Large pooled scores may reflect downstream conversion. In particular L23H0 scores 4.26, 8.00 and 15.16 for locker, item and color. L27H11 and L27H6 are parallel writes, ruling out direct serial mediation between those outputs.

[Omega64](results/omega64-9b-20261214T154141Z-results/errors.json) used three WikiText prefixes, four directions and three seeds. Values are median / 90th percentile relative vector errors over nonzero references, with nearest upper order statistic for p90. Exclude A31 future (absolute error zero). Pooled minus coordinate diagonal versus coordinate future gave 0.91% / 2.11%.

| Probes | Same | Future |
| --- | ---: | ---: |
| 4 | 19.71% / 66.18% | 11.57% / 42.12% |
| 8 | 14.29% / 47.22% | 7.82% / 34.47% |
| 16 | 8.64% / 31.74% | 5.08% / 17.65% |

At 16 probes median same errors were 21.81%, 10.26%, 3.17%, 0.84% across successive eight-layer bands. Future errors were 7.90%, 5.31%, 4.47%, 2.99%. Perfect future top-six overlap is weak evidence because all 12 reference rankings select exactly A/B anchors in layers 0-2. This does not validate head rankings or semantic effects. Shared prompts and probes limit generalization.

Next freeze selection hypotheses before evaluation. Patch L23H0 at subject and last separately, compare full and locker-only edits, measure item response in L27H6/H5/H0 under both rules and restore receivers individually and jointly. Include matched random edits, unchanged-answer controls and separate coin versus non-coin reporting. Test L27H11 only against later sites such as L29H9. Validate 16-probe rankings against coordinate readouts on selected writes before scaling. Keep test sealed.

## 2026-12-14 - Omega head rankings, receiver restoration and item specialization

[Run](results/circuits-9b-20261214T160410Z-results/design.json) at 8b7b689 completed on A40 in 50m10s including loading. Local and remote archive SHA-256 matched (ffffb0a6abf45d76674c37c77867395a72428b2e57ed97fbf59bcf4071db699c). Both intervention runs contain the same 225 distinct evaluation families, both rules and owners, finite scores, and identical clean controls across batches and stages. Test remains sealed. Raw Omega checkpoints remain on RunPod.

### 1. Matched Omega comparison

[Ranking diagnostics](results/circuits-9b-20261214T160410Z-results/rank.json) on 450 selection families, 896 heads, 16 directions. Against coordinate references on the same first two texts, all 12 aggregate top-1 rankings agreed. Overlap among the top 89 heads was 97.75-100% for same and 95.51-100% for future. Relative L2 errors of mean head score vectors were 0.047-0.365% and 0.280-1.570% respectively. This assesses averaged signed contrasts, not individual vectors or causal identification.

On the 16-text fit, pooled and same winners agree in all six comparisons. Future changes only last-position color, from L31H14 to L23H0 (3.359). A31 has no subsequent position mixing, so zero future for L31H14 is structural. Last-position L23H0 (pooled / same / future) scores are 4.45 / 3.21 / 1.24 for locker, 8.00 / 6.08 / 1.92 for item and 15.10 / 11.75 / 3.36 for color. The mixed readout remains. Future is a corpus-averaged transport applied to a write, not evidence that a final prompt token already affected a later position.

### 2. Causal tracing

[Trace schedule](results/circuits-9b-20261214T160410Z-results/trace/schedule.json). Positive effects increase the donor versus clean color margin (first-token log mass over answer forms). Subtract paired clean, orient toward donor, then average both directions and rules within family. Approximate 95% intervals are mean +/- 1.96 family standard errors, unadjusted. Intervention readouts use the frozen pooled 128-text lens. Mean clean advantage was 4.130. Token changes below are argmax changes, not generated accuracy.

| Last-position sender | Full patch | Locker only | Orthogonal control | Full minus joint restoration |
| --- | ---: | ---: | ---: | ---: |
| L23H0 | 1.1755 [1.1114,1.2396] | 0.0281 | -0.0044 | 0.0036 [-0.0006,0.0078] |
| L27H11 | 0.1726 [0.1582,0.1870] | 0.0010 | -0.0006 | -0.0002 [-0.0032,0.0028] |

Subject full effects were -0.0007 and 0.0016. Same-answer full last effects over 24 families were -0.0489 and -0.0080 (both intervals include zero). Full last changed 18/900 and 1/900 top tokens respectively, matching the clean donor token in 14 and 1 changed cases. Locker minus random was 0.0326 [0.0238,0.0413] and 0.0016 [-0.0029,0.0062].

Full L23H0 shifted last item readouts in L27H6 by 1.0535 [0.9303,1.1766], H5 by 0.6635 [0.5645,0.7625] and H0 by 0.4433 [0.3527,0.5338]. Both rule orientations gave positive donor-aligned means. Locker-only versus random differences included zero for all three. Joint restoration returned all three readouts to clean yet retained almost the entire output shift. Full L27H11 moved L29H9 item by only 0.0163 [0.0106,0.0220]. Restoring L29H9 and L31H14 jointly had negligible effect. Neither proposed serial path explains appreciable net margin transfer under these interventions. This does not isolate a direct edge or demonstrate compensation.

### 3. Specialization

[Schedule](results/circuits-9b-20261214T160410Z-results/specialization/schedule.json). Coin means coin in the focal pair (75 families versus 150), even when coin appears as a distractor elsewhere. Clean L27H6 item contrast was 18.99 versus 7.97. Its response to L23H0 full patch was 1.49 versus 0.84. Yet the coin minus other margin effect was 0.0039 [-0.0068,0.0146] for full L27H6 swap and 0.0052 [-0.0046,0.0150] for zero ablation (independent group standard errors). Full swap changed 0/900 top tokens. The semantic association replicated without clear evidence of selective behavioral necessity.

Zeroing the L27 trio shifted margin by 0.0207, all four by 0.0173 (3/900 top changes each). Joint minus summed single zero effects were -0.0035 [-0.0115,0.0045] and -0.0075 [-0.0178,0.0028]. Secondary zero-ablation interactions for L27H0/book (+0.0191) and L23H7/key (+0.0168) are exploratory given multiple comparisons.

Next separate item and color using same-color item swaps and fixed-item color remapping. On development, decompose L23H0 full transfer into residual bypass and downstream mixer/MLP effects by restoring writes, including DeltaNet. Compare causal rankings against matched direct readouts. Freeze the resulting contrasts before test. Avoid claiming a completed circuit or Hydra effect.

## 2026-12-15 - Global responses, bypass, head subspaces and residual swaps

[Design](results/pathways-9b-20261215T120438Z-results/design.json) at e271e41 on L40S, one load, 46m14s through pathways_complete. ZIP verified locally against remote SHA-256 4fe5c3e4026d563c7585d0b289b6f5658f6d4777db5fc8cd9bb946128db6b651. All 450/225/60/60 family files present and compact patch tensors finite. Test remains sealed. All analyses are exploratory. Positive margin shifts favor the donor over the clean color. Average both directions and rules within family before taking means and approximate 95% intervals (1.96 family standard errors, unadjusted). The last two stages share the first 60 evaluation families.

### Global response

Across 450 selection families all seven subject full patches had absolute mean margin shifts below 0.001. Last-position full shifts were +1.185 for L23H0, +0.443 for DeltaNet L26H17 and +0.188 for L27H11. Single norm-matched control heads can themselves be important (L27H4 as control for L27H11 gave +0.334). Use multiple controls in follow-ups.

L23H0 full changed last color readouts in L26H17 (+1.730), L27H4 (-2.262), MLP27 (+1.976), MLP28 (+2.606) and L31H14 (-0.091). Patching L26H17 changed L27H4 by -3.629 and MLP28 by +0.707. L27H6 full changed MLP28 item by +0.933 and MLP31 item by +0.854 despite a margin shift of -0.0013. MLP readouts use post-block minus post-mixer residuals. These signed readout responses include indirect effects and are not additive logit contributions. No individual receiver restoration was performed in this scan.

### Bypass on 225 evaluation families

| Sender | Full | All later writes restored | Restore MLP | Restore attention | Restore DeltaNet | Restore all mixers | Downstream only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L23H0 | 1.164 | 1.883 | 1.162 | 1.611 | 1.365 | 1.883 | -0.761 |
| L27H11 | 0.172 | 0.356 | 0.299 | 0.174 | 0.202 | 0.206 | -0.187 |
| L27H6 | -0.004 | -0.019 | -0.021 | -0.001 | -0.004 | -0.005 | 0.012 |

Full minus direct was -0.719 [-0.773,-0.665] for L23H0 and -0.184 [-0.201,-0.167] for L27H11. Later computation attenuates the donor shift. This does not identify a compensating circuit. Downstream-only subtracts the source mixer delta before final normalization. Margins need not add. On raw full rows, mean residual reconstruction errors / mean final delta norms were 1.53/23.28, 1.36/10.32 and 1.37/10.90. Treat small effects cautiously under BF16.

### Intervention comparison

Mean donor-oriented margin change at alpha 1. Random is orthogonal and norm-matched to plane only.

| Head | Full | 1D | 2D | Swap | Remainder | Random |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L23H0 locker | 1.1735 | 0.0345 | 0.0429 | 0.0155 | 1.1419 | -0.0015 |
| L27H11 locker | 0.1597 | 0.0038 | 0.0100 | 0.0095 | 0.1564 | 0.0039 |
| L27H6 item | 0.0001 | 0.0123 | 0.0041 | 0.0029 | 0.0013 | 0.0002 |

Plane transfer errors in the two coordinates relative to clean-donor distance were 0.087%, 0.067%, 0.041%. L23H0 full / plane / remainder shifted L27H6 item by 1.060 / 0.028 / 1.021 and MLP28 color by 2.421 / 0.043 / 2.405. At alpha 2 the L23H0 margin shifts were 2.165 / 0.058 / 2.132. Remainder norm at unit strength was 12.32 versus 4.14 for plane. The remainder can encode other concepts or alternative locker directions. Test equal norms and direct color removal before interpreting this as a representational dissociation.

### Generated residual swaps

Clean correct 224/240, both ownership answers correct 105/120 pairs. None of the 12 semantic conditions produced the donor color on any of the 210 eligible prompts. The six unconditional donor hits per semantic condition were confined to excluded pairs. L19-27 all-position edits moved last B27 locker and item contrasts by +15.05 and +72.77 respectively. The intended positive control failed behaviorally despite moving internal scores. This was an alpha-one normalized source projection swap during prefill. It was not an exact reproduction of the Anthropic protocol.

Next use development-only direct restoration of L26H17, L27H4 and MLP28 individually and jointly after L23H0 edits. Compare full, plane and orthogonal remainder under matched magnitude. Separate item and color using gated counterfactual prompts. Calibrate residual editing against a natural residual donor patch and verify the original swap implementation before interpreting negative results. Keep test sealed.

## 2026-12-15 - Official fitting parity and country swaps

[Local summary](results/parity-9b-20261215T133227Z-results/summary.json), code 9a5c5f7, L40S, 14m46s. ZIP SHA-256 6af1d7adc4508d2fb618f3dc6275f03260485cd5e91a3deebdea8fb24731b8af verified. [Anthropic fitting](https://github.com/anthropics/jacobian-lens/blob/581d398613e5602a5af361e1c34d3a92ea82ba8e/jlens/fitting.py) supplies jacobian_for_prompt and the package supplies transport. There is no public swap function in that revision. We implemented [the paper's Writing formula](https://transformer-circuits.pub/2026/workspace/) with pseudoinverse coefficients exchanged in the two-vector basis. The previous pathways swap removed the source projection and added the same amplitude along the target. It did not exchange both coordinates. This corrects the interpretation of the prior negative control.

Matched audit on one WikiText prefix (49 tokens, 32 valid sites), B6-B27, eight country directions. Official and local full 4096-square Jacobians, probe transport and decoded probe logits matched exactly. Full direction relative errors below 4.5e-7. Direct projected VJP median 1.511%, max 5.482%, minimum cosine 0.998538. Recombining 16-probe same and complementary future gave the same statistics by construction. BF16 backward arithmetic and differing batch sizes are possible sources of deviation. This is not a separate test of component accuracy.

Direct country and implicit city-to-country-to-capital prompts each passed 8/8 clean. All 56 ordered swaps per template were eligible. Greedy generations, thinking disabled, exact city with optional punctuation. Each prompt reused seven times. The 112 comparisons are not independent. Matched L10-24 unit swaps at alpha one yielded 0/56 direct and 6/56 implicit for official, local full, projected, recombined and independent unit reflection. All matched methods reproduced 112/112 official-direction generated strings and first token IDs. Projected versus official first-token logit maximum absolute difference reached 0.65625. Behavioral parity here does not imply numeric identity, long-fit parity or parity on boxes.

| L10-24, alpha 1 | Direct | Implicit |
| --- | ---: | ---: |
| Official one prefix, unit | 0/56 | 6/56 |
| Projected 32 texts, unit (primary) | 24/56 | 30/56 |
| Projected 32 texts, raw | 23/56 | 30/56 |
| Projected 32 texts, random | 0/56 | 0/56 |
| Projected 32 texts, previous source-only | 56/56 | 56/56 |

The longer fit also changed prefix length. Random controls match local unit-swap magnitude at their own activation, not the source-only trajectory. On Hamburg the primary Germany-to-France intervention produced Paris instead of Berlin. Only country directions were applied. Source-only was exploratory and succeeded across all tested bands and both strengths. Repeated symmetric swaps can reverse earlier swaps. At alpha two our extrapolated update triples the contrast magnitude for fixed unit axes and reverses its sign. L10-24 last-position post-edit absolute contrast peaked above ten million versus 26.7 at alpha one. Treat those zero-hit runs as unstable. Do not equate doubled displacement with a validated implementation of the authors' clamping.

Next test on fresh countries and predicates with equal-norm controls for source-only, odd/even bands and clean-coordinate clamping. Compare against synthetic bindings under matched fitting and prompt protocols. Do not infer the cause of the earlier boxes failure from the country experiment alone.

## 2026-12-15 - Localizing factual swaps to distributed head writes

[Localization](results/localize-9b-20261215T140902Z-results/summary.json) at 804e277 and [subset follow-up](results/subsets-9b-20261215T141744Z-results/summary.json) at fb48062 completed on L40S. Both ZIP hashes matched the server. All 16 clean prompts passed and refit B directions matched exactly. The 111 and 29 conditions yielded 15,680 generated answers including controls and repeated conditions. Top four and top sixteen reproduced all raw answers across runs. See RunPod section 21 for axes and controls.

The one-sided edit acts at all prompt positions, alpha one. Rank by mean-position, clean implicit country contrasts within two four-country groups (24 directed swaps). Cross scores cover 32 unused pairings of those same prompts. The eight countries were already used in the parity study. No new country or template generalization is established.

| Intervention | Explicit /56 | Implicit /56 | Explicit cross /32 | Implicit cross /32 |
| --- | ---: | ---: | ---: | ---: |
| Residual L10-24 | 56 | 56 | 32 | 32 |
| Random residual | 0 | 0 | 0 | 0 |
| Residual L15 | 30 | 37 | 16 | 20 |
| All mixer outputs | 0 | 10 | 0 | 8 |
| All MLP outputs | 2 | 0 | 1 | 0 |
| Independent edits of every head in band | 53 | 56 | 30 | 32 |
| Highest-ranked head per layer | 28 | 48 | 15 | 27 |
| Global top four | 30 | 43 | 17 | 25 |
| Global top sixteen | 52 | 56 | 29 | 32 |

The best explicit single residual was L14 (31/56). No single layer's mixer or MLP alone switched an answer. Editing all heads within L20 yielded one implicit hit. Separately editing just the attention mixer outputs or just the DeltaNet mixer outputs gave zero hits. Post-projection aggregate and independent pre-projection edits are different operators with different write norms.

Top four were L20H4 and L24H30 (DeltaNet), L23H8 and L23H9 (attention). Each alone scored zero, as did each layer winner. Best implicit pairs L20H4 with L23H8 or L24H30 reached 14/56. The exploratory trio L20H4, L23H8, L24H30 gave 39/56 implicit and 20/56 explicit. Top four kept the original answer in the other 13 implicit cases. All seven Shanghai swaps failed, while all seven Hamburg swaps succeeded. Top sixteen cover L17,18,19,20,22,23,24. This is the smallest tested global rank cutoff with perfect implicit success, not a proven minimum.

All three locally norm-matched random group draws and all three randomized orientations within selected heads yielded zero implicit hits for both sizes. One scaled top-four control yielded one explicit hit. Norms match after output projection per position on the current trajectory before rounding. Cumulative norms can differ between trajectories. Results support joint sufficiency for steering. They do not prove necessity, direct edges, compensation, or nonlinear interactions beyond the decoding threshold. Next validate frozen sites on unseen countries and relations, compare alternative ranking methods and test restoration/ablation with continuous margins.

## 2026-12-15 | Frozen country circuit, transfer and zero ablation

Run factual-9b-20261215T143657Z, code 5d009fb, L40S, one model load. Archive SHA-256 35375a629f72a2a704356dc6a1d63c7f0311f9a64ec11666859697f174868ad6. All 24 space-prefixed readout labels were single tokens. The 32-text pooled VJP fit used frozen head IDs from localization. Generation used the source-only pre-projection edit on every prefill position. The response is the first-token target minus source logit margin or the actual generated answer, as indicated. Both restoration and untouched same-layer head checks gave zero maximum error.

| Task | Clean pairs | Top 4 | Top 16 | Residual L10-24 |
|---|---:|---:|---:|---:|
| City to capital | 56/56 | 43 | 56 | 56 |
| Country to capital | 56/56 | 30 | 52 | 56 |
| New cities and countries | 56/56 | 22 | 55 | 56 |
| City to currency | 36/36 | 17 | 35 | 36 |
| City to continent | 34/34 | 8 | 34 | 34 |
| City to language | 42/56 | skipped | skipped | skipped |

The 80% clean gate excluded language after Barcelona elicited Catalan. Only pairs with different answers count. New countries were Brazil, India, Australia, Russia, Mexico, Turkey, Sweden and Egypt. The only Top 16 miss there was Istanbul to Brazil (Ankara). Country directions changed with the labels. The original cities were reused for other predicates. Ordered pairs share sources and targets.

### Response and mediation

A = L20H4, B = L23H8, C = L23H9, D = L24H30. On city prompts, A alone gave zero flips but raised the mean margin by 2.855. Clean restoration of B, C, D, BC or BCD reduced that gain by 1.077, 0.579, 1.065, 1.521 or 2.017 respectively. Each reduction was positive on average for all eight sources. Restoring BC reduced D's mean country contrast shift from 0.237 to 0.135 and capital shift from 0.191 to 0.110. Explicit prompts showed a smaller A effect (+0.868) and near-zero mean D country response (-0.001). This supports partial mediation with alternate routes. It cannot identify a direct edge. L29H23 had the largest mean positive downstream country and capital changes after A on both templates. Check causal restoration there and at L26 MLP next. Raw J-score scales and correlated axes limit ranking interpretation.

Top 16 without editing the four gave 2/56 implicit and 0/56 explicit. Forcing the four back to clean during the Top 16 edit gave zero hits on both. Restoring all 16 during repeated residual edits still allowed 42/56 and 21/56, respectively. Repeated edits can inject the signal downstream.

### Joint effects

Implicit Shapley values for A through D were 5.20, 4.60, 0.81 and 3.93 logits. Explicit values were 3.44, 6.26, 1.89 and 3.18. Joint gain exceeded the sum of singleton gains by 6.44 and 9.62 logits. This descriptive excess includes lower-order interactions and trajectory changes. At strengths 0.25, 0.5, 0.75, 1, 1.25, 1.5 and 2, the four produced 0, 1, 13, 43, 48, 52 and 55 implicit hits and 0, 0, 2, 30, 42, 48 and 53 explicit hits.

### Prefill zero ablation

Each single deletion among A-D preserved 8/8 on both templates. Removing all four preserved 5/8 implicit and 6/8 explicit. Removing all 16 preserved 1/8 and 3/8. Below are correct sources out of eight for three nested random orders excluding Top 16.

| Scope | Disabled | Implicit | Explicit | Implicit Top 16 swaps out of 56 |
|---|---:|---|---|---|
| L10-24 | 40 | 8/8/8 | 8/8/8 | 56/56/56 |
| L10-24 | 80 | 8/8/8 | 8/8/8 | 55/56/51 |
| L10-24 | 120 | 8/6/5 | 8/8/8 | 55/52/29 |
| L10-24 | 200 | 8/3/1 | 8/8/8 | 50/33/20 |
| L10-24 | 300 | 0/0/0 | 8/2/1 | 17/0/0 |
| All | 9 | 8/8/8 | 8/8/8 | 56/56/56 |
| All | 44 | 8/6/8 | 8/8/8 | 56/44/56 |
| All | 88 | 7/5/8 | 8/8/8 | 50/17/56 |
| All | 176 | 2/0/1 | 8/8/8 | 19/0/6 |
| All | 440 | 0/0/0 | 0/0/0 | 0/0/0 |

Both all-other endpoints failed completely. These are sampled masks, not a maximum removable set. MLPs remain active and decoding is unmasked. A matched random 16-head deletion baseline and larger independent prompts are needed for specificity.

## 2026-12-15 | Expanded factual panels and isolated routes

Run expanded-9b-20261215T161315Z (0c4486f), Qwen3.5-9B, L40S. SHA-256 42f2ffe2a90dd7d979bc7ef2020b45c62109aeb578258ad11658c390081352fe. The previous run stopped at the first test batch due to a missing donor row. The corrected run repeated gate, pruning and frozen configuration byte for byte. Only the complete run is analyzed.

All 60 fresh countries passed both templates (20 development, 40 test). Of 156 prompts the three clean misses were penguin, one and eight. The animal development split and both square splits failed the 80% pair gate. The animal test split passed independently. Frozen country heads and source-only edits were used throughout. These adaptations of the Anthropic examples do not reproduce the original model or prompts.

| Held-out panel | Sources | Sampled pairs | Top 4 | Top 16 | Residual |
|---|---:|---:|---:|---:|---:|
| City to capital | 40 | 80 | 21 | 53 | 73 |
| Country to capital | 40 | 80 | 14 | 39 | 75 |
| Animal legs | 6 | 26 | 0 | 5 | 17 |
| Month length | 6 | 18 | 0 | 3 | 4 |

Spider to ant changed 8 to 6 for Top 16 and residual. Cross-family transfer was weak overall. Capital swaps sample two targets per source. Even restricting city pairs to single-token countries gave 51/75 Top 16 hits. Exact matching ignores accents and terminal punctuation but misses variants such as Dacca for Dhaka. The larger panel substantially qualifies the earlier 55/56 result.

### City test

* Clean accuracy was 40/40. Zeroing Top 16 gave 0/40 (39 London, one Belgrade). Ten layer-matched random groups excluding Top 16 preserved 399/400 source responses collectively. These reuse the same 40 prompts. Zeroing A, B, C or D retained 39, 35, 40 and 40. Joint deletion retained 24.
* The development-selected mask disabled 80 of 400 other L10-24 heads. Test retained 38/40 (misses Bulgaria and Nigeria), with 57/80 target swaps vs 53/80 intact. This is a feasible mask, not a maximal deletion or evidence of improved transfer.
* A raised mean target-minus-source first-token margin by 1.493. Restoring BCD removed 0.989. Restoring L29H23, L26 MLP or both removed 0.142, 0.472 or 0.607. Transplanting those late responses alone into clean runs raised margin by 0.096, 0.309 or 0.398.
* The isolated A to B to D path gave +0.009, via C +0.002, via BC +0.008 (descriptive source bootstrap 95% interval -0.011 to +0.026). Maximum null discrepancy was zero. This fails to support the proposed direct serial path. Aggregate restoration can involve indirect or parallel paths. Interpret only first-token effects because cache histories differ.
* After deleting ABCD, clamping the development-selected L31H12, L31H15 and L25H8 to clean reduced accuracy from 24 to 11 of 40. Median-ranked control clamping retained 24. Added margin deterioration was 2.863 logits (source bootstrap 2.154 to 3.558) vs 0.013 control. This is consistent with functional compensation. Specific adaptive repair requires stronger layer and magnitude matched controls and individual restorations. Candidates for single deletions and their responses are in frozen.json and report.json.
* All manipulations are prefill-only. First-token margins use canonical answer spellings, and can miss alternate tokenizations. Intervals condition on sampled targets and have no multiplicity correction. See RunPod section 23 for reproducibility.

## 2026-12-15 | Compensation at the final mixer

Run compensation-9b-20261215T163846Z, code 74aab21, one Qwen3.5-9B load on L40S, SHA-256 0be0738ed505f27a2a4e17318e1ecdafe7268cabbc77b24e3f2fd5d2b3ec45a7. All 60 city prompts passed. Same 20 development and 40 test sources as the previous run. This is a follow-up, not a new independent test. E = L25H8, F = L31H12 and G = L31H15. Positive shifts mean that clamping to clean hurts the correct capital's first-token margin relative to the Top 4 attenuated baseline, averaged over the same two distractors. See RunPod section 24.

| Top 4 attenuation | Correct baseline | Correct FG clamp | Correct EFG clamp | FG shift | EFG shift |
|---|---:|---:|---:|---:|---:|
| 0% | 40 | 40 | 40 | 0 | 0 |
| 25% | 40 | 39 | 39 | 0.158 | 0.173 |
| 50% | 38 | 37 | 37 | 0.557 | 0.559 |
| 75% | 36 | 25 | 26 | 1.522 | 1.459 |
| 100% | 23 | 10 | 11 | 3.157 | 2.875 |

At full deletion, E, F, G, EF and EG clamping retained 24, 15, 17, 16 and 18 correct, with shifts -0.143, 2.155, 0.960, 1.929 and 0.762. The baseline differs from the earlier 24/40 on Colombia (Madrid instead of Bogota). The reason is unresolved. The EFG 11/40 correct set reproduced exactly.

FG shifts were positive for 40/40 sources (source bootstrap 95% interval 2.57 to 3.80). Five nearest layer and norm controls averaged -1.303. Three included L31H14 and improved margins substantially. The other two shifted by +0.15 and approximately zero. FG minus mean control was +4.459 [3.64, 5.33]. EFG controls averaged -2.183 and all included L31H14. On test their summed last-position norms were 100-104% of EFG and position-averaged norms 79-89%. Controls overlap and are imperfect. E minus controls was -0.068 [-0.331, 0.138]. No evidence for E as a standalone compensator here.

For F, G and FG, earlier-only restoration had exactly zero first-token effect and last-only equaled all-position restoration on every trial. This follows from the final mixer's location. Holding the final MLP write at the attenuated baseline left FG shift +2.334 vs total +3.157. The residual route includes final normalization and unembedding. The difference is conditional on the MLP clamp. At full deletion the last-position normalized source contrasts shifted by -0.056 and +0.331 for country and +3.216 and +2.506 for capital (F and G). These are descriptive readouts, not evidence that the final heads recompute the country. The result supports output-level buffering, with no demonstrated adaptive repair algorithm. Next isolate L31H14, compare independent controls and test earlier mediators and fresh sources.

## 2026-12-16 | Internal recovery before L31 and the L31H14 output probe

Run internal-9b-20261216T094151Z, code a9a23eb, single Qwen3.5-9B load on A40, Transformers 5.27.0. SHA-256 c46eae0e7b7850ef3dae721e861f92d8086d3598e763738facb839c69c249ad0. Section 25 of RunPod.md documents the protocol. Same 20 development and 40 test city prompts and two targets per source. Repeated zero rows count once per city. All clean responses passed. Intervals below are exploratory source bootstrap percentiles conditional on the target sample.

Selection used last-position changes in the source-minus-target country contrast orthogonalized against the capital contrast. No L31 component entered ranking. Positive loss means clean clamping removes source evidence at B30 or worsens the correct capital margin.

| Top 4 intervention | Development heads | B30 orthogonal loss | Margin deterioration |
|---|---|---:|---:|
| Zero | L29H23, L25H10, L25H9 | 0.138 [-0.052, 0.317] | -0.021 [-0.163, 0.120] |
| Country swap | L25H10, L26H14, L27H7 | 0.104 [0.058, 0.152] | 0.102 [-0.003, 0.211] |

Under swap the group supported the source score by 0.110 and suppressed the target score by 0.027 at B30. L27H7 had the strongest individual orthogonal effect (0.065 [0.042, 0.095]). Relative to three layer controls the swap group had 0.174 more orthogonal loss and 0.316 more margin deterioration. Controls improved the margin when clamped and matched magnitudes imperfectly (summed test norms 4.83-5.79 vs 6.51, zero controls 5.67-11.38 vs 16.27). Original answers changed from 31/80 to 32/80 and target hits from 21 to 22 after swap group clamping. This supports weak local opposition, not reliable behavioral repair. After zero, L25H9 was exploratory (+0.049 orthogonal loss and +0.049 margin deterioration). Group clamping reduced correct answers from 24 to 21 of 40. L29H23 changed its own country contrast by +0.688 under zero but -7.515 under swap. Clamping the zero-selected group during swap improved B30 orthogonal evidence by 3.189.

The fixed B30 orthogonal country deficit versus clean after zero was -4.147 at B24, -5.215 at B26 and -3.814 at B30. Fixed capital deficit worsened from -4.365 at B26 to -7.719 at B30. Under swap the fixed orthogonal deficit went from -10.264 at B26 to -9.745 at B28 then -13.313 at B30. Both searches selected L30 MLP. Restoring it during swap reduced country evidence by 0.322 but improved the correct capital margin by 2.920. A country readout alone is insufficient to identify output repair.

L31H14 clean restoration after zero raised correct answers from 24 to 38 of 40, while deleting the head reduced them to 21. Clean deletion alone kept 40/40 but worsened the mean margin by 2.514. During swap clean restoration raised original answers from 31 to 52 of 80, deletion to 33. Pre-L31 discrepancies were zero. Clean writes may reintroduce the answer. These probes cannot establish active interference. Next confirm L27H7 and L25H9 on new sources with position-specific edits, direction-selective clamps and norm-matched controls.

## 2026-12-16 | Global three-task pilot across 896 heads and 32 MLPs

Run global_scan-9b-20261216T101630Z, code b9b092d, one A40 load, Qwen3.5-9B, Transformers 5.27.0. All 180 generated answers were correct. All six gates passed (380/380 development and 1560/1560 test pairs per task). Of 55 triples with compatible donors, the first 4 development and 8 test triples entered the expensive pilot, one donor per source. The tasks below are city to country (lookup), country to capital (explicit) and city to capital (implicit). Earlier studies used these entities. See section 26 of RunPod.md.

All positions were scored for all 180 prompts. The fit used four corpus texts, 32 positions per text and 16 orthogonal sign probes. Relative additivity error stayed below 8.4e-7. This checks arithmetic, not estimator accuracy or fit convergence. Across all tasks, development selected L31 MLP as the highest pooled and same-position mean country readout and L23H8 as the highest future-only readout. Its test future-only scores were 0.52, 0.57 and 0.41. L29H23 pooled scores were 5.02, 5.36 and 4.31. Raw scores depend on scale and are not calibrated for selectivity.

The 133,632 individual prefill interventions include zero, development mean, full donor patch and country direction swap. The 36 unmodified first-token baselines matched. Maximum upstream discrepancy was zero. Test changes in donor minus source first-token margin are shown in logits. Counts measure donor first-token hits after full patching only.

| Component | Lookup patch | Explicit patch | Implicit patch | Donor hits / 8 in task order | Implicit country swap |
|---|---:|---:|---:|---|---:|
| L1 MLP | 16.42 | 0.14 | 12.99 | 3, 0, 2 | -0.06 |
| L2 MLP | 26.27 | 20.61 | 21.21 | 7, 5, 8 | -0.02 |
| L23H8 | 7.87 | 16.64 | 8.36 | 0, 5, 1 | 2.30 |
| L26 MLP | 9.19 | 10.23 | 7.10 | 1, 0, 0 | 0.25 |
| L29H23 | 2.08 | 0.77 | 0.94 | 0, 0, 0 | 0.38 |

L1 MLP zero ablation changed margins by 6.38, 0.30 and 4.78. Mean replacement gave 6.66, 0.57 and 5.34. L1 donor patches shifted the last-position L23H8 country contrast by 5.41, 1.12 and 5.25. L2 patches gave 7.72, 7.01 and 7.45. This is a downstream response with unrestricted intervening computation. Full patches can replace the input entity. The pattern motivates position-specific L1/L2 tests and mediation through L23H8. It does not show that L1 retrieves countries or prove a direct edge. L23H8 led development semantic edits for both capital tasks, while L31H14 led lookup where country was the actual answer.

Local verified archives (SHA-256): full 44444aa264088bd5da1fb822b0d864555bdda56e702becab21ec5fb4effcce38, results 4fe458f79ec4c2a2c1392714da8805cdb8825d65f0195b35f6a4ac2968778f0f. The full copy includes positional tensors, maps and compact readouts.

## 2026-12-16 | Retrospective baseline benchmark on global_scan-9b-20261216T101630Z

Local analysis of the existing 133,632 intervention records. No model or GPU rerun. Run the following from the repository root with PyTorch, NumPy and SciPy installed after extracting the scan and compact atlas or generating atlas_means.pt with report_global_scan.py.

~~~bash
python scripts/runpod/retrospective.py results/global_scan-9b-20261216T101630Z-results
~~~

The retrospective subdirectory contains metrics.csv (all tasks and intervention targets), scores.csv (site rankings and test patch effect), intervals.json (2,000 paired source bootstrap resamples of development and test separately) and sensitivity.json (leave one source out and head-type splits). The 4 development and 8 test source countries have one aligned donor each. Donors can recur as sources within a split. The same test scenes were already inspected in the global pilot. Results are exploratory.

The primary target is mean absolute change in donor minus source first-token margin after full donor patching in city-to-capital prompts. Source scores for each lens are the absolute value of the position-averaged raw correct-country readout, averaged across the same four development sources. This is a fixed-label score, not a country-versus-distractor contrast. BRS adapts [Bridge Routing Heads](https://arxiv.org/abs/2610.09733) as z(lookup) + z(implicit) - z(explicit), standardizing each task's mean absolute development intervention effect within the component family. Original gradient-mask scores were unavailable. Direct patch uses only the implicit development effect for this comparison. Both BRS and direct approaches require causal labels. All rankings are frozen before computing test metrics. No test interventions enter predictor fitting.

| Predictor | Head Spearman | Head lift | Head overlap | MLP Spearman | MLP lift | MLP overlap |
|---|---:|---:|---:|---:|---:|---:|
| Pooled J | 0.032 | 3.31 | 32.1% | 0.120 | 1.04 | 0/3 |
| Same-position | -0.060 | 3.31 | 27.8% | 0.138 | 1.04 | 0/3 |
| Future-only | 0.158 | 2.50 | 28.1% | 0.009 | 1.01 | 0/3 |
| BRS zero | 0.237 | 3.17 | 35.4% | 0.324 | 3.93 | 2/3 |
| BRS mean | 0.275 | 3.20 | 40.0% | 0.293 | 4.74 | 3/3 |
| BRS patch | 0.337 | 3.55 | 45.4% | 0.727 | 4.74 | 3/3 |
| Direct patch | 0.333 | 3.58 | 50.1% | 0.881 | 4.50 | 2/3 |

Lift divides mean selected test effect by the all-site mean within each family. Overlap compares the selected and actual top deciles (90 of 896 heads and 3 of 32 MLPs) with fractional boundary ties. Spearman uses average ranks for ties. For heads the paired bootstrap difference in rho for future minus pooled was +0.126 [0.041, 0.140]. BRS patch minus direct patch was +0.004 [-0.056, 0.047]. The latter adds no convincing ranking advantage. Intervals are descriptive and conditional on the observed donors, fitted maps and prompts.

Head rho for pooled/same/future was -0.076/-0.182/0.149 for DeltaNet and 0.266/0.208/0.072 for full attention. Equal-weight means of within-layer correlations were 0.17/0.18/0.18. Leave-one-source-out global future rho ranged from 0.142 to 0.165. For zero and mean ablation targets, future rho was 0.374 and 0.293 vs pooled 0.143 and 0.083. These comparisons do not support uniform superiority of either lens. Semantic swap uses pooled J directions and is a dependent secondary target.

L23H8 ranked first under future, BRS patch and test donor patch. L29H23 ranked first under pooled and tenth under test patch. L1 and L2 MLP ranked 32 and 26 by pooled country score but 2 and 1 by test effect. BRS patch recovered L1, L0 and L2 MLP, with rho varying from 0.203 to 0.793 on leave-one-source-out. No lens recovered any of the top three MLPs. Full patching can move entity information beyond a country direction. The ranking target measures impact, not bridge specificity or direct routing. Next compare against role-specific controllable interventions on independent cities, retaining direct patch as a mandatory comparator.

### 2026-12-16. Within-layer reranking of the global scan

Reused the same 4 dev and 8 test sources and the absolute implicit patch target. Z-scoring each development predictor across heads within each layer changed global Spearman rho and top-decile lift as follows.

| Predictor | Raw rho | Layer rho | Raw lift | Layer lift |
|---|---:|---:|---:|---:|
| Pooled | .032 | .131 | 3.31 | 2.55 |
| Same | -.060 | .117 | 3.31 | 2.59 |
| Future | .158 | .135 | 2.50 | 2.42 |
| BRS patch | .337 | .188 | 3.55 | 2.97 |
| Direct patch | .333 | .167 | 3.58 | 2.99 |

Future, BRS and direct changed their first choice from L23H8 to L20H4. Layer normalization helped overall ranks for two lenses but decreased lift across all five. No within-layer MLP comparison is possible. Script scripts/runpod/report_citybench.py accepts the extracted global scan with atlas_means.pt.

### 2026-12-16. Citybench behavioral gate

Run citybench-9b-20261216T115359Z. Two additional cities per country, original split. Both generations must be correct, ordered pairs with different answers only. Repeated cities and countries make pair counts dependent.

| Split | Lookup | Explicit | Implicit |
|---|---:|---:|---:|
| Dev | 1444/1520 | 380/380 | 1370/1520 |
| Test | 5930/6240 | 1560/1560 | 6084/6240 |

All gates exceeded 80%. Selected 20 dev and 40 test sources with correct generations and aligned cross-country donors. Same-country aligned controls cover 16 dev and 29 test sources. Control cities may include the original city. The source selection conditions on success. Fitting and feature capture completed, causal ranking pending.

### 2026-12-16. Citybench completed

All 100 patch files and 120 feature files from citybench-9b-20261216T115359Z. Results ZIP SHA256 d16d0bae7c7a975af86553db633122482698b1608950c73ab73779dd5683717c. The local report reproduced the remote JSON exactly. Run scripts/runpod/report_citybench.py and then scripts/runpod/audit_citybench.py on the extracted directory.

Country MRR on 80 implicit test prompts, closed set of 60 countries, averaged over layers. Both new cities are included regardless of behavioral success. Mean pools positions before ranking.

| Readout | Mean L0-9 | Mean L10-19 | Mean L20-30 | Mean all | Last all |
|---|---:|---:|---:|---:|---:|
| J | .135 | .175 | .719 | .355 | .402 |
| R approximation | .152 | .220 | .752 | .387 | .401 |
| Released J++ | .277 | .536 | .759 | .531 | .431 |

Paired country bootstrap (2000 draws) for J++ minus J, mean positions, gives [.122,.224] overall and [.261,.455] on L10-19. On L0-9 last position J++ scored .086 vs J .089. Fitting budgets differ (64 vs 4 texts). This compares residual readouts, without isolating filtering or testing head-level J++.

Development ranking vs 40 test sources, absolute first-token donor minus source margin change under all-position full patch. Layer columns use within-layer head z-scores. Lift is for the top decile.

| Predictor | Head rho | Layer rho | Raw lift | MLP rho |
|---|---:|---:|---:|---:|
| Pooled | .094 | .203 | 3.61 | .093 |
| Same | -.021 | .197 | 3.61 | .089 |
| Future | .209 | .213 | 2.67 | .016 |
| Norm | -.156 | .202 | 2.96 | -.068 |
| Country logit last | -.043 | .243 | 3.71 | -.052 |
| Answer logit last | -.060 | .258 | 3.67 | -.053 |
| BRS patch | .734 | .306 | 4.31 | .744 |
| Direct patch | .789 | .360 | 4.39 | .969 |

Excluding L31 heads, future .263 vs pooled .052 and direct .783. Future minus pooled descriptive source bootstrap interval [.156,.227] (500 dev/test resamples, fixed donors, shared entities). Future and direct both selected L23H8. Pooled and same selected L29H23. BRS patch selected L31H14. Both intervention baselines recovered all top three MLPs, none of the clean predictors did. The answer baseline uses the known answer. Intervention baselines have a higher selection cost.

| Site | Absolute delta 40 | Donor first token /40 | Cross absolute 29 | Same absolute 29 | Source first token lost on same /29 |
|---|---:|---:|---:|---:|---:|
| L0 MLP | 12.23 | 9 | 10.46 | 5.10 | 10 |
| L1 MLP | 12.88 | 9 | 11.93 | 3.28 | 7 |
| L2 MLP | 15.86 | 22 | 15.77 | 1.54 | 1 |
| L20H4 | 3.07 | 0 | 3.18 | .20 | 0 |
| L23H8 | 7.86 | 4 | 8.15 | .53 | 0 |
| L24H23 | 4.65 | 3 | 4.76 | .20 | 0 |
| L26 MLP | 8.78 | 7 | 9.47 | .39 | 0 |
| L31H14 | 6.76 | 3 | 6.68 | .21 | 0 |
| L31H12 | 2.09 | 0 | 2.03 | .25 | 0 |

L31H12 signed change was -2.05. Opposite sign alone cannot establish compensation. Matched comparisons use the same rival capital for both edits. A country change also changes the correct capital, so neither country mediation nor a direct edge is identified. Prioritize a crossed country vs answer test, then path-specific restoration for L2 MLP and L23H8/L24H23 with L26 MLP as a downstream candidate. Evaluate full generation separately.

## Crossed relations and receiver restoration (2026-12-22)

Run `crossed-run-9b-20261222T151343Z`, code `771b99d`, Qwen3.5-9B, one A40, batches 8/8, four sources per cell. All six stages completed. Peak allocated/reserved memory was 21.96/22.18 GiB during fitting. The run produced 5,280 decomposition, 10,800 transfer and 37,280 restoration records. Both full archives passed ZIP verification on the pod. Local compact ZIP SHA-256 `8165d3c5f45f3ba0b41e15da89d8d2a7df26c869a17cdc3f8fe714375cd7fee7` excludes tensors and per-position response arrays.

1. **Behaviour.** 1,291/1,320 clean generations passed. All 24 changed-answer cells exceeded 80% joint correctness (minimum 81.44%). On test, implicit capital/currency/continent pairs passed at 95.0/91.1/100% in both orders. Ordered pairs reuse prompts.
2. **Atlas.** 245 prompts, 512 labels, 928 sites. For the 40 primary test capital sources, country top-5 inclusion averaged over L10-19 at the last city token was 94.75/93.75/96.75% for J/R/J++, versus 18.50/16.25/19.25% at the final prompt token. At the final token over L20-30 it reached 85.00/90.23/92.95%. Restricted vocabulary, unequal fit budgets and repeated layers limit these descriptive comparisons.
3. **L2 MLP.** On 24 changed test jobs (six distinct source countries), full entity replacement shifted the target-minus-source first-token margin by +8.885 and generated the target 4/24 times. Last entity token alone gave +8.453 and 4/24, outside the entity +0.125 and 0/24. The joint city/country/answer projection gave +0.010 and 0/24, its orthogonal remainder +8.768 and 4/24. Country alone gave +0.039. The pooled axes miss most of this early causal effect.
4. **Crossed transfer.** The target combines the source relation with the donor country and differs from both original answers. Full L2 entity edits produced 13/24 targets with explicit country donors (3/8 capital, 4/8 currency, 6/8 continent), 4/24 with implicit city donors. Neither produced the donor answer. With city fixed and relation changed, full L2 replacement across all positions gave 18/24 donor answers vs 0/24 at the entity alone. Full all-position L23H8 gave 4/24 explicit transfers (two examples repeated across orders) and 0/24 implicit. Country-only L23H8 raised the margin by 2.796 on average vs 0.195 for norm-matched noise but left all 48 original answers intact. These small cells reuse countries and donors. Explicit and implicit donor sets differ.
5. **Response.** One relation-first capital source per country, 20 development and 40 test. Screening used pooled contrasts, sign-flip maxT within each sender/edit, consistency and magnitude filters. 16/36 groups had discoveries, including none of the 16 random-head control groups. The other 20 used exploratory fallbacks. After full L20H4 edits, final-position L23H8 country contrast increased in 40/40 test sources (mean +1.660). After full L23H8 edits, L26 MLP answer contrast increased in 39/40 (+1.704), while L31H12 averaged -2.187.
6. **Restoration.** Means below use 40 test sources. Sender effect is patched minus clean margin. Removal is patched minus repaired margin. Positive removal attenuates a positive effect. Receiver position is the final prompt token.

| Full sender | Effect | Receiver | Full removal | Country | Answer | Country-norm noise | Matched full |
|---|---:|---|---:|---:|---:|---:|---:|
| L20H4 | 2.841 | L23H8 | 0.561 | 0.412 | 0.222 | 0.005 | 0.008 (L23H0) |
| L23H8 | 7.133 | L26 MLP | 1.617 | 0.050 | 0.311 | -0.005 | 0.444 (L25 MLP) |
| L23H8 | 7.133 | L31H12 | -1.130 | 0.014 | -0.258 | -0.008 | -0.017 (L31H0) |

L23H8 full removal was positive on 38/40 and zero twice. Country minus random removal averaged +0.408 (descriptive paired source bootstrap 95% interval 0.297 to 0.530, 5,000 draws, seed 44). L26 MLP full removal was positive on 39/40. L31H12 full removal was negative on 38/40, consistent with late buffering. L24H23 had a sizable sender effect (+4.62) but restoring its selected group removed only +0.05. Restoring all 33 selected receivers after L2 MLP removed +14.01 of +14.67, a broad multi-site reset with no size-matched group control.

The two positive links were tested separately. The capital screen couples country and answer and reuses 32 donor countries across 40 sources. These are candidate dependencies. Direct edges, a serial country-to-answer computation and internal compensation remain open. Next test serial restoration and reinjection on fresh crossed relations, include same-answer controls, compare matched random groups and score full generation as well as margins.

## Serial mediation and semantic reinjection (2026-12-22)

Run `serial-9b-20261222T163218Z`, code `263bd23`, one A40, Qwen3.5-9B, edit batch 8, peak 18.47 GiB allocated. Verified 360 serial, 400 reinjection and 10,144 fresh intervention records. Local ZIP SHA-256 `ca6db2f2e31e3c7a1128e1e53d8174211167b97ff71ff1be2e957116be0359b6`.

A = L20H4 full aligned donor replacement, B = L23H8 and C = L26 MLP at the final prompt token. Country and answer edits project onto the span of the two respective pooled readout axes. All 10,904 batch clean generations passed. The original 40 cases are follow-ups. Dakar and Dhaka share a first token so the protocol used an unrelated rival for one pair. Exclude it from target-margin estimates below. On all 40, B country restoration removed 0.4125 logits, replicating the previous analysis of these pairs.

### Original panel, 39 valid target margins

A raised the donor-minus-source first-token margin by 2.870. Its mean B country and C answer contrasts rose by 1.665 and 0.643 respectively (lens-score units). Restoring B country reduced the C answer change to 0.447, compared with 0.626 for matched noise and 0.373 for full B restoration.

| Restoration after A | Mean margin removed |
|---|---:|
| Full B | 0.566 |
| B country | 0.420 |
| B answer | 0.216 |
| B country-norm noise | 0.011 |
| L23H0 | 0.010 |
| Full C | 0.431 |
| B country and full C | 0.723 |
| Full B and full C | 0.825 |
| C answer only | 0.082 |

Define the serial interaction as removal(B country) + removal(C) - removal(B country and C). The result is +0.128 logits (descriptive 95% paired bootstrap interval 0.077 to 0.183). With C clamped, 0.292 of the 0.420 B country effect remains. Full B gives an interaction of 0.171. These are non-additivities under interventions. Other routes, nonlinearities and indirect effects remain possible.

After A with B reset, adding back only B's A-induced country projection recovered +0.372 logits vs reset (0.263 to 0.495), compared with +0.171 for answer and approximately zero for matched noise. C answer contrast recovered by 0.173. Injecting the same B country change without A gave only +0.093 vs clean and +0.034 C contrast. A alone generated zero donor answers on 40 pairs. Comparisons use within-batch baseline differences because small numerical differences arise across batch sizes.

### Fresh wording, reused test countries

634/666 prompts correct. Changed-pair accuracy in relation-first / entity-first order was 95.04 / 73.53% for capital, 86.79 / 88.91% for currency and 100 / 98.17% for continent. Entity-first capitals failed the 80% gate and were excluded. There were 634 eligible jobs after selection, independently of the prompt count. The following contrasts use the same 30 relation-first city pairs across tasks (23 distinct donor countries).

| Relation | A margin shift | B country contrast | C answer contrast | C contrast lost after B country reset | B country margin removal | Serial interaction (95% interval) |
|---|---:|---:|---:|---:|---:|---:|
| Capital | 1.940 | 1.856 | 0.712 | 0.194 | 0.354 | 0.119 (0.056 to 0.196) |
| Currency | 1.523 | 1.799 | 0.544 | 0.144 | 0.275 | 0.047 (0.007 to 0.088) |
| Continent | 1.123 | 1.371 | 0.173 | 0.074 | 0.196 | 0.044 (0.004 to 0.083) |

The B country-minus-answer removal difference for continent was 0.027 (-0.019 to 0.075). Intervals use 5,000 resamples of source pairs with NumPy seed 2212, in order serial, reinjection, capital, currency, continent. They ignore shared donors and multiplicity. Avoid inferring differences between tasks from individual intervals.

A shifted B country contrast toward the donor in 180/180 changed, 180/180 cross-relation and 96/96 different-country/same-answer jobs. In the last group the mean was +1.026 and all original answers survived (78 continent and 18 Euro jobs). The answer contrast is identically zero for shared labels. On 88 common sources the B source-country score changed by -0.713 (changed), -0.521 (same answer) and +0.008 (within country). A preserved 178/180 source answers in each changed and cross group. No tested mode generated the target in either group. Jobs reuse entities and orders.

Evidence supports a context-dependent B country contribution with partial C dependence. This does not establish a direct serial edge, a sufficient country code or compensation. Next isolate A-dependent support with matched co-interventions, test C-specific routes against matched MLP clamps, and replicate with independent donors and a full-answer likelihood measure.

## Cooperation, direct residual paths and global receivers (2026-12-22)

Run `cooperate-9b-20261222T172047Z`, code `7cd3559`, Qwen3.5-9B, one A40, peak 18.91 GiB allocated. Use this rerun only. The first attempt stopped on a duplicate record key. Verified local ZIP SHA-256 `732e2ec93b7add67fd4d8896fbfbed83b08571961c3d2e1e9fac72c8664e2da3`. Reused the gated capital panel. Senegal was skipped for a shared first token. Verified 20 dev and 39 test response tensors, 19,222 cooperation records (926 sites on dev, 18 on test), 1,357 path records (23 per pair), 1,716 restorations (44 per test pair). All outcome effects below are first-token donor-minus-source logit margins. No answers were generated. Intervals are descriptive 95% paired bootstrap intervals over 39 test sources, 10,000 draws, seed 2212. Reused countries and multiple comparisons limit inference.

### Cooperation

B = final L23H8. Its country injection replays the projected B change induced by A = L20H4. With B clamped to clean or clean plus this change, measure how replacing D changes the incremental benefit of injection. Through the L20 mixer, D comes from the donor prompt. Later D comes from the A run. These two regimes cannot establish a common ranking of natural partners.

| D | Dev interaction | Test | Control | Test minus control |
|---|---:|---:|---|---:|
| L2 MLP | .477 | .242 | L3 MLP | .212 [.145, .282] |
| L1 MLP | .233 | .183 | L3 MLP | .153 |
| L6 MLP | .317 | .168 | L7 MLP | .147 [.058, .268] |
| L5 MLP | .248 | .144 | L4 MLP | -.010 [-.132, .088] |
| L0 MLP | .170 | .130 | L3 MLP | .100 |

B injection gained .109 alone and .351 with donor L2 MLP. L2 alone with B clean already moved the mean margin from -12.353 to +.873. Adding the country change raised it to +1.224 (positive margins 21 to 22 of 39). This is context dependence under a major upstream edit. L2 precedes A and cannot mediate A's effect. No downstream partner was among the five highest positive dev scores. Negative extremes did not replicate convincingly. Screen the A-responsive regime separately.

### Direct residual routes

Only the receiver sees the extra residual write at its norm input. Replay its final output into a clean run. Results below are raw mean test changes. B country and C = L26 MLP answer are lens contrasts.

| Route | B country | C answer | Margin |
|---|---:|---:|---:|
| Unrestricted A | 1.676 | .658 | 2.845 |
| A with final B reset | .001 | .389 | 2.240 |
| Isolated A to B | 1.803 | .063 | .130 |
| V only | 1.783 | .068 | .122 |
| Q only | .067 | .006 | -.011 |
| K only | .003 | .000 | -.016 |
| Gate only | -.011 | -.005 | -.006 |
| B sham | .008 | .004 | .002 |
| Isolated A to B to C | .000 | .090 | -.008 |
| B country to C | .000 | .055 | -.002 |
| C sham | .000 | -.008 | -.024 |

Full A-to-B minus sham was .128 [.077, .183], V minus sham .120 [.064, .180], full minus V .008 [-.011, .027]. V alone closely reproduces this isolated route. This is not a necessity test or an additive partition. A-to-B-to-C minus C sham was .016 [-.016, .050]. B country to C minus sham was .022 [-.003, .047]. A directly to C minus sham was .059 [.018, .104]. Prior serial non-additivity remains compatible with indirect routes and contextual interactions. No robust isolated three-node effect on the margin was established.

### Global receivers after B country injection alone

Development selected 26 sites plus controls. Negative removal means restoring clean output strengthens the donor margin. L23 MLP removal was -.080 across positions and -.066 at final only. Compared with L24 MLP the differences were -.085 [-.133, -.040] and -.085 [-.128, -.043]. Direct B to L23 MLP replay also opposed the edit (-.090 raw). L26 MLP all-position removal was .008 [-.019, .035]. L24H23 and L24H30 had large opposing pooled country contrasts (-.300, -.188) but modest all-position removals (-.030, -.026). The latter differences vs controls included or touched zero. L23 MLP had a smaller pooled country contrast (-.024). Semantic response magnitude and causal importance diverge.

Only the final prompt token was edited. Earlier positions cannot respond. Differences between final and all-position restoration therefore flag batch or precision sensitivity. Future-only axes at this position are readouts, not observed future transport. No conclusion about a winning lens or a Hydra mechanism follows. Next run paired same-batch sham clamps and bidirectional edits, isolate V by source token and leave-V-out, then separate downstream-only cooperation and L23 MLP / L24 head joint restoration with generated answers.

## Token value and opposition audit (2026-12-22)

Run `value_audit-9b-20261222T175316Z`, code `b30a9b2`, A40, 19.54 GiB peak allocation. First attempt failed before generation and is excluded. Verified local ZIP SHA-256 `e700ab274cf08cb1a02f79e31098693543b7bd80124c1be6441d1574cc08d2c2`. Counts across 20 development and 39 test pairs were 4,878 values, 944 generations, 4,248 opposition, 7,392 partners and 59 audit records. All results below are test only. Intervals are approximate descriptive paired 95% source bootstrap intervals (10,000 draws, seed 2212). This reused capital panel has 32 donor countries. Multiple comparisons and repeated donors limit inference.

### Token ranking and isolated L20H4 to L23H8 route

For each token use the absolute first-token margin difference between V-only and V-only minus that token. Compute Spearman within each prompt with average ranks for ties, then average the 39 correlations. The restricted analysis starts at the first city token. It and the attention-weighted change baseline are post hoc checks.

| Predictor | All positions | City onward |
|---|---:|---:|
| Absolute country J contribution | .576 | .537 |
| Clean attention or scaled QK | .376 | .526 |
| Clean V norm | -.025 | -.086 |
| Change in V, L2 norm | .557 | .485 |
| Attention times L2 norm of V change | .576 | .537 |

All 546 pre-city tokens had zero value change and zero leave-out effect. J minus attention was +.200 [.166, .233] overall but +.011 [-.007, .028] from the city onward. J minus weighted change was +.0003 [-.004, .005] overall. The apparent advantage over attention depends on including the unchanged prefix. The semantic predictor has no established ranking advantage over the stronger baseline. Both use a donor pass.

Top-3 replay by absolute J contribution gave +.109 vs attention +.101 (difference +.008 [-.011, .027]) and clean V norm +.034. J and attention shared the first choice on 33/39 and all three choices on 24/39. Of 117 J selections, 48 were city tokens and 66 chat suffix tokens including final. Excluding the J top three left +.011 vs sham +.005. The same attention exclusion left +.006.

Full and V-only both averaged +.130, full minus V .000 [-.027, .027]. Restoring V reduced full by .117 [.063, .172]. No-V minus sham was .008 [-.014, .030]. QK only +.010 and gate only +.013. This supports V dominance for the isolated replay. It does not imply necessity for unrestricted model behaviour.

### Internal opposition

Removal equals edited minus restored donor margin. Subtract the corresponding clean replay sham per source. Negative means the natural response opposed the edit.

| Edit | L23 MLP | L24H23 + L24H30 | All three |
|---|---:|---:|---:|
| Country projection | -.072 | -.053 | -.030 |
| Coefficient swap | -.268 | -.160 | +.002 |
| Country removal | -.377 | -.287 | -.192 |
| Zero | -.471 | -.545 | -.260 |
| Full donor | +.072 | +.215 | +.676 |
| Country-norm noise | +.010 | -.013 | +.035 |

Country projection intervals were [-.117,-.029], [-.098,-.011], and [-.080,.016] respectively. Group effects are non-additive. After country removal, source vs donor scores rose by +1.345 vs -.006 in L24H23 and +1.073 vs +.250 in L24H30. Swap country contrasts opposed the edit in both directions (reverse rows retain original axis order). This supports selective opposition in these settings. Noise matches the country projection only. Full donor and zero interventions differ greatly in norm. A general Hydra mechanism remains unproven.

### Downstream cooperation and numerical reliability

315 candidates were scanned on development. All ten individual partner-minus-control intervals included zero on test. L23 MLP plus L24H30 gave +.019 vs -.018 controls (difference +.037 [.005,.071]). Adding L25H22, L29H25 and L29H23 gave +.034 vs -.013 (difference +.047 [.005,.090]). Both groups are exploratory and overlap. The B clamp and replay measure a different interaction from restoration.

Median reconstruction error relative to full change was 2.67% for native vs FP32 and 3.07% for BF16 reconstruction vs FP32. Maximum absolute token sum residual was 1.49e-6. Duplicate clean margins agreed exactly, but the explicit B sham had mean absolute effect .040 and maximum .188. All 624 clean test generations were correct. 618/624 edited rows retained the source and 0/624 generated the target. These are repeated conditions on 39 pairs.

Next use active positions and weighted value change as baselines, score signed semantic specificity with same-answer and different-relation donors, test joint opposition with size- and norm-matched controls and independent prompts, and use full-answer likelihood alongside generation.

## Specificity, graded response and causal blocking (2026-12-22)

Run `specificity-9b-20261222T183531Z`, code `ebef355`, Qwen3.5-9B, one A40, peak allocation 18.47 GiB. Local status specificity_complete. 12,041 specificity, 885 dose and 24,780 blocking rows. All analyses below use the test split. Intervals are descriptive 95% paired bootstrap intervals over 39 source pairs with 10,000 resamples (NumPy seed 2212). Repeated donors, prior selection on these questions and multiple comparisons limit inference.

### Semantic specificity

158 relation-first test jobs reuse 110 source prompts across 40 countries. Score the cosine of the activation change with each pooled concept axis. The donor-minus-source country contrast at L23H8 was positive on 158/158 for unrestricted L20H4, isolated full and isolated V routes. For V replay the mean contrast was .708, compared with .226 for city and .473 for capital. Country exceeded city on 150/158 and capital on 143/158. Donor country ranked first among 60 countries on 106/158 and top five among 512 labels on 122/158. Pairwise contrast and open identification are different tests.

In 48 same-answer jobs (9 currency and 39 continent) the mean country contrast was .601, positive on 48/48. Donor country ranked first among countries on 26/48 and top five overall on 34/48. Shared-answer contrast is zero by construction. Country identity remains decodable but co-encoded city and related facts are possible. Under isolated V replay, L24H23 and L24H30 had negative country contrasts on 136 and 137 of 158 jobs. Under unrestricted A their mean contrasts were +.003 and +.122. Opposition depends on intervention context.

### Dose response

59 capital pairs with distinct first tokens (20 dev, 39 test). Scale the A-induced final L23H8 country projection by alpha. Negative alpha extrapolates away from the donor. Values below are test mean donor-minus-source readout changes and first-token margin shifts.

| Alpha | L23H8 | L24H23 | L24H30 | Margin |
|---:|---:|---:|---:|---:|
| -2 | -3.355 | +.853 | +.402 | -.127 |
| -1 | -1.677 | +.401 | +.200 | -.066 |
| 0 | 0 | 0 | 0 | 0 |
| 1 | 1.677 | -.314 | -.184 | .095 |
| 2 | 3.355 | -.557 | -.341 | .218 |
| 3 | 5.032 | -.676 | -.457 | .399 |

Per-pair slopes through zero were negative for 34/39 and 35/39, averaging -.295 [-.377,-.216] and -.172 [-.226,-.124]. Noise slopes averaged +.015 and +.002 using five doses rather than ten. L23 MLP slope was -.022 [-.052,.013]. All 585 clean baselines passed. No target generations. Three errors at alpha 1.5, 2 and 3 came from a single Malaysia prompt producing Brunei. Duplicate clean margins agreed.

### Blocking

Clamp final receiver activations after the sender edit. Paired removal equals the frozen edited receiver margin minus the restored margin. Negative values mean the receiver response opposed the donor shift. Average five country-norm matched noise directions per source before comparisons.

| Sender edit | L24H23 + L24H30 full | Country | Answer | Remainder | Random | Country minus random (95% interval) |
|---|---:|---:|---:|---:|---:|---:|
| Natural projected change | -.085 | -.027 | -.016 | -.040 | -.014 | -.013 [-.035,.009] |
| Coefficient swap | -.157 | -.064 | -.026 | -.083 | +.003 | -.067 [-.125,-.014] |
| Country removal | -.272 | -.104 | -.038 | -.139 | +.012 | -.116 [-.171,-.062] |
| Zero | -.547 | -.234 | -.090 | -.266 | +.017 | -.251 [-.378,-.131] |

After country removal the two-head country reset exceeded answer reset in opposition by .066 [.027,.106] and the control pair by .098 [.045,.152]. Answer axes were not norm matched. L23 MLP behaved differently (full -.367, country +.054, remainder -.396). The MLP and the pair together removed -.178 under full restoration. Group clamps are non-additive. The country span contributes under substantial disruption, but is neither sufficient to explain the entire effect nor clearly stronger than noise under the natural projected change. Blocking measures margins only. These interventions do not establish adaptive self-repair or a generated-answer rescue.

Next replicate on disjoint countries with blinded donor identification, norm-matched answer and unrelated semantic subspaces, multi-dose blocking, and full-answer likelihood and generation. Separate isolated V replay from unrestricted sender edits.

## Recovery mechanisms and new geography panel (2026-12-22)

Run `recovery-9b-20261222T195752Z`, code `ac47b25`, single A40 load, peak allocation 21.93 GiB. SHA-256 of verified results ZIP `2cb4ee34a6c76f61e0256e2d50bc0345a48aa2dc818a0b95d7db67e752d6def3`. 5,208 trace, 5,040 serial and 12,096 dose records match 84 pairs (62/60/144 rows each). New countries and cities are disjoint from the crossed panel. Some countries appeared in earlier project pilots. No cross-model replication. Intervals below are descriptive 95% paired bootstrap intervals over source jobs (10,000 resamples, NumPy seed 2212). Ordered pairs reuse entities. Secondary analyses have no multiplicity correction.

### Frozen test first

Changed-answer pair gates passed for capitals (552/552) and continents (330/372). Sydney yielded Australia for continent. Intervention sample sizes are 24 new capital pairs, 21 new continent pairs with 11 distinct donor prompts and 39 prior capital pairs. The two new tasks share countries. Only new capitals are primary.

After removing the two-country projection from final L23H8, restore the response of final L24H23 and H30 along their country axes. Removal equals natural edited margin minus restored margin. Primary contrast subtracts mean removal for five matched random directions within each source. Negative means country restoration increases donor preference more than random restoration.

| Panel | Country removal metric | Random | Difference (95% interval) | Country minus random shift in full-answer log likelihood ratio |
|---|---:|---:|---:|---:|
| New capitals | -.065 | .000 | -.065 [-.110,-.022] | +.062 [.017,.109] |
| New continents | -.065 | .006 | -.071 [-.117,-.025] | +.072 [.025,.119] |
| Prior capitals | -.104 | .008 | -.113 [-.165,-.064] | +.105 [.053,.159] |

On new capitals 16 differences were negative, 2 zero and 6 positive. Country vs control heads was -.073 [-.125,-.018], but country vs answer was -.013 [-.044,.021]. This supports opposition relative to random directions. Unique country specificity relative to the answer remains unresolved. The log ratio uses summed canonical token log probabilities, donor minus source, without EOS.

The gate accepted Washington, D.C. while the generation scorer flagged this alias for all 144 US-source rows. All were unchanged correct responses under the gate convention. Excluding both US-source and Washington-target pairs gives -.066 [-.114,-.021]. No donor answer was generated. The only other source errors were 46 Brunei outputs for the old Malaysia prompt. Treat repeated conditions as dependent.

### DeltaNet source tracing

Compare country removal with clean under the same prefix state. Replay both reconstructed head outputs in an otherwise clean run. Median native reconstruction distance was zero and maximum 0.0162 or less on the standard full reconstruction across panels. The following means use new capitals. Country contrasts are donor minus source.

| Isolated condition | L24H23 | L24H30 | Margin shift |
|---|---:|---:|---:|
| Native state, full | -.696 | -.653 | -.089 |
| Output gate only | -.741 | -.760 | -.109 |
| All except output gate | +.046 | +.081 | +.013 |
| Current V only | +.220 | +.245 | +.023 |
| Empty prefix state | +.784 | +.580 | +.148 |
| Donor prefix state | +1.655 | +1.205 | +1.023 |
| Skip city state updates | -.411 | -.449 | -.031 |
| Skip chat suffix updates | -.712 | -.574 | -.068 |

Output gate only / without gate margin shifts were -.107 / +.012 for new continents and -.178 / +.014 for prior capitals. The output gate modulates a history-dependent readout. Swapping the whole prefix also changes unrelated features. Skipping updates preserves convolutional context. Under the separate B-removal bypass test, replacing the final input to L23 shifted the new-capital margin by +2.339 and replacing the other 15 L23 heads by +.474. These broad edits affect multiple paths.

### L23 MLP mediation and doses

After B country removal, restoring the full L23 MLP flipped mean L24H23/H30 contrasts from -.696/-.653 to +.834/+.841 on new capitals. Restoring its country projection alone gave -.690/-.640, versus +.806/+.831 for its orthogonal remainder. Full restoration flipped both means on new continents and prior capitals too. The full MLP margin removal on new capitals was -.109 [-.287,.057]. The serial and gate interventions are separate. A joint MLP-by-output-gate clamp is needed to test that specific path.

Country-minus-random removal at alpha 1 / 3 was +.001 / -.013 on new capitals, -.002 / -.016 on new continents and -.017 / -.056 on prior capitals. New-capital alpha 3 interval [-.054,.039] includes zero. Zero ablation gave -.163 [-.259,-.076] on new capitals. Strong disruptions replicate more clearly than graded natural edits. Next test joint gate mediation, equal-norm answer and semantic controls, and independent donor permutations. Preserve the gate alias rules during scoring.

## 2026-12-22 — Mechanism, five interventions on Qwen3.5-9B

Run `mechanism-9b-20261222T205034Z`, code 5bb885a, RunPod.md section 34. One load, peak allocation 23.12 GiB. The verified archive contains 9,912 rows including 84 audits. All batch baselines passed. Development ranking used 20 capital pairs. The panels below reuse recovery sources, so "new" means disjoint from the original crossed panel, with no fresh confirmatory sample since recovery. Capitals and continents overlap by country. Intervals are descriptive 95% paired source-row percentile bootstraps (10,000 draws), without multiplicity adjustment or donor clustering.

B = L23H8, M = L23 MLP, receivers = L24H23 and L24H30. All edits affect the last prefill position. C is the mean across receivers of the change in donor minus source country score, using unit pooled J directions. D is the change in donor minus source first-answer-token logit margin. Negative values oppose the donor. Exact generated answers are a separate endpoint.

### 1. Does the MLP transmit its response through the two output gates?

Remove the projection of B onto both country axes. Compare the resulting response with interventions on M and the two pre-SiLU output gates. The path intervention subtracts the M change only at the input to the gate computation before RMSNorm.

| Panel | C natural | Reset M | Reset gates | Reset both | Reset M and reinject edited gates | Exclude M change from gates | M change to gates alone on clean |
|---|---:|---:|---:|---:|---:|---:|---:|
| New capitals (24) | -.678 | +.840 | +.059 | +.334 | -.361 | +.615 | -1.281 |
| New continents (21) | -.426 | +.637 | +.068 | +.295 | -.172 | +.453 | -.889 |
| Prior capitals (39) | -1.087 | +.949 | +.031 | +.396 | -.642 | +.656 | -1.726 |

Natural minus path-excluded C was negative for 24/24, 21/21 and 39/39 sources. The corresponding D differences were -.214 [-.302,-.135], -.253 [-.351,-.161] and -.429 [-.569,-.293]. Natural D was +.292, +.396 and +.386. No donor answers occurred in this experiment. On new capitals the natural source and donor country scores rose by .784 and .106, respectively. Their answer scores also rose by .511 and .024. The pathway partially offsets donor preference. Other M outputs and gate inputs matter, as shown by incomplete reinjection and the stronger isolated gate effect. Gate recomputation introduces small numerical shifts (capital sham D -.018). The sham-adjusted natural minus gate-reset D was -.117 on new capitals.

### 2. Local prefix-state readout

For each state edit subtract the clean-B response with the same edit from the B-removal response. Native C was -.675 / -.428 / -1.098. Removing the two local country gradients gave -.591 / -.356 / -.992. Empty state yielded +.672 / +.642 / +.226. Keeping only the country projection yielded +.254 / +.358 / -.238. Country removal weakened opposition relative to three random controls by .084 / .070 / .106, and relative to answer removal by .034 [.012,.063] / .023 [.009,.039] / .049 [.034,.067]. The analogous D contrast against answer removal was +.026 / -.068 / .000. These local gradients were constructed for the tested semantic score, so score selectivity is partly built in. Local replay does not edit the live decoding state. Max relative prefix reconstruction error was 1.55e-7 or less, max relative head error .713% or less, max absolute finite-difference discrepancy .00229 or less.

### 3. Equal-norm B edits

Mean C difference with gates free minus clean-clamped, relative to a random edit of equal norm, was -.769 / -.459 / -1.083 for source-axis removal, -.552 / -.429 / -.780 for a rescaled coefficient swap and +.090 / -.096 / +.081 for donor addition. Source removal gave corresponding D effects of -.107 / -.176 / -.250. Largest actual vs requested norm discrepancy was .0105 or less. No donor switches. Direction matters. These probes change the projection onto the source axis by different amounts. A fixed response gain could generate this asymmetry. The unrelated country control used a single deterministic alternative per pair.

### 4. Distributed final-position patches

The leading four of 704 eligible heads were L23H8, L20H4, L23H9 and L18H25. Selection used the development signed country projection. Full replaces each selected final head with its donor value. Country transfers only the projection of its donor difference.

| Panel | Full D at k = 1 / 4 / 16 / 64 | Country D at k = 16 | Full donor hits at 16 | Country donor hits at 16 |
|---|---|---:|---:|---:|
| New capitals | 2.95 / 6.48 / 7.99 / 8.35 | 3.89 | 2/24 | 0/24 |
| New continents | 2.65 / 5.07 / 7.34 / 7.67 | 3.89 | 1/21 | 0/21 |
| Prior capitals | 2.67 / 8.01 / 10.09 / 10.74 | 4.01 | 4/39 | 0/39 |

At k=16 resetting M changed country D to 3.98 / 4.14 / 4.01, resetting gates to 3.79 / 3.95 / 3.87. The single-sender gate result does not generalize uniformly to group interventions. Saturation within this ranking provides no pruning guarantee. Earlier all-position swaps used a different intervention.

### 5. L23 MLP channels

Rank the 12,288 channels on development by absolute activation change times local gradient along the observed two-gate displacement. Under B removal, restore selected contributions to clean values or replay only those changes on top of clean M. The J-lens measures the receiver response. Channel selection used a gate gradient.

| Panel | Restore 128 C | Random restore C | Replay 128 C | Random replay C | Restore / replay fraction |
|---|---:|---:|---:|---:|---:|
| New capitals | +.639 | -.682 | -.449 | +.843 | 86.8% / 84.9% |
| New continents | +.470 | -.422 | -.229 | +.635 | 84.3% / 81.5% |
| Prior capitals | +.694 | -1.075 | -.781 | +.935 | 87.5% / 85.0% |

Fractions divide the shift of mean C from natural (restore) or M-reset (replay) by the corresponding full shift between those endpoints. Top 32 restored 56% / 49% / 57%. Top 128 restore minus random D was +.141 [.026,.266] / +.176 [.098,.253] / +.327 [.200,.464]. Replay minus random D was -.154 / -.235 / -.353. One random permutation per source controls count only. This is concentration of a conditional effect. Directly test the selected channels through the gate edge and compare activation-, norm- and gradient-matched alternatives before attributing the entire serial path to them.

### Literature and discriminating tests

- [Hydra](https://arxiv.org/abs/2307.15771) and [Explorations of Self-Repair](https://proceedings.mlr.press/v235/rushing24a.html) establish downstream compensation and heterogeneous contributions. [Every Ablation Is a Dose](https://arxiv.org/abs/2610.02173) supplies the strongest alternative here. Fit a signed fixed-gain model on natural source/donor contrasts, predict held-out doses and test context interactions at matched projected dose. Nonlinearity alone could reflect RMSNorm or SiLU.
- [Anthropic's neuron analysis](https://alignment.anthropic.com/2026/neuron-basis-theory/) combines J-lens output readouts with activation contexts and interventions. [Neuron-basis sparsity](https://arxiv.org/abs/2601.22594) precedes this concentration result. Compare top channels across tasks and gate-specific versus residual effects. Test if they generalize to unrelated disruptions before naming them country neurons.
- [What Attention Recalls and Recurrence Controls](https://arxiv.org/abs/2609.04434) separates cache channels in hybrid models. Test prefix state and current output gates factorially, with independent same-country and same-answer controls. [Subspace intervention pitfalls](https://arxiv.org/abs/2311.17030) motivate an independent behavioural endpoint and natural activation swaps.
- [Summing Up the Facts](https://arxiv.org/abs/2402.07321) motivates comparing joint patches with summed individual effects. Evaluate a frozen set on new sources and templates, including matched rankings, before claiming a discovery advantage.

## 2026-12-22 — Signed doses, neuron readouts and the sparse L23 MLP to L24 gate path

Run `sparse_gate-9b-20261222T211748Z`, code eb24e7b, RunPod.md section 35. One load, 22.21 GiB peak allocation, 4,992 dose and 2,772 path records. Archive SHA-256 `7b0c7f37b9e4d4cfd45dceec4f2ed98662890de11b0ffeea085415cd1c40bd4a`. No clean path failures, zero duplicate-clean margin discrepancy. Same sources as mechanism, with the same frozen 128 of 12,288 L23 MLP channels selected by development gate gradient times activation change. Reported panels are the 24 disjoint-panel capitals, 21 continents and 39 original test capitals, in that order. The first two share countries. These are follow-up interventions on reused prompts. C and D retain the definitions above. Intervals are descriptive paired source-row bootstrap percentiles (10,000 draws), with no adjustment for multiple tests or shared donors.

### 1. Signed response of L23H8 and the two receivers

Positive source dose subtracts a multiple of the clean source projection, negative dose amplifies it. Natural dose interpolates or extrapolates along donor minus clean. Country restricts this difference to the country plane. Orthogonal noise matches the source-removal norm. Interventions are at the final prefill token. Only first-token logits were measured in the sweep.

| Panel | Source C at -1 / 0 / +1 / +2 | Even component at 1 (95% interval) | Natural C at +1 / +2 |
|---|---|---|---|
| Capitals | 1.080 / .016 / -.683 / -.698 | .183 [.105,.269] | .491 / 3.580 |
| Continents | .698 / .003 / -.432 / -.496 | .130 [.063,.202] | .560 / 2.854 |
| Original test | 1.398 / .000 / -1.071 / -1.318 | .163 [.104,.222] | -.090 / 3.614 |

The even component is (C(+a)+C(-a))/2 minus C(0). An affine response predicts zero. At a=.5 the source component was .049 / .033 / .046 versus .000 / .005 / .009 for orthogonal controls. Fit through-origin dose models on the 20 development capital pairs. Linear vs cubic held-out C RMSE was .980 vs .917 / .822 vs .799 / .784 vs .716 for source removal and 2.419 vs 1.494 / 2.030 vs 1.318 / 2.451 vs 1.407 for natural differences. Cubic fits did not consistently improve D. The fitted models use raw deltas, including small offsets at zero.

An additional within-prompt check centered C at dose zero and fit one slope per source using +/- .25 and .5. For absolute doses at least 1, the reduction in squared error relative to predicting no change was 73% / 77% / 81% for source removal and -72% / -56% / -106% for natural differences. This comparison holds out doses only. Strong departures from linearity in the total response need not originate in the sparse path. The path was isolated at one different edit, with no factorial dose-by-path test. Ordinary gating, normalization and extrapolation remain plausible. Adaptive repair is unresolved.

### 2. Neuron atlas

Absolute cosine winner among 512 concepts, counting any of the original 60 countries. The positive orientation restricted J-share uses 25 nonnegative matching pursuit steps. Both orientations are saved in atlas.pt.

| Lens | Country winners, Top 128 | Other channels | Mean restricted J-share, Top / others |
|---|---:|---:|---:|
| Pooled | 29 (22.7%) | 6.0% | .01107 / .00850 |
| Same | 29 (22.7%) | 6.0% | .01108 / .00869 |
| Future | 27 (21.1%) | 7.7% | .00769 / .00583 |

The pooled winner rate was 14.8% in the activation-change control and 10.9% in the gradient control. Mean positive pooled share was higher in the weight control (.0138) than in Top 128. Absolute cosine ignores activation sign. Vocabulary membership, concept correlations and geographic selection limit specificity. Neither country specialization nor a control-only role for the remaining channels follows.

### 3. Direct sparse path

Remove both country axes at L23H8. Alter only the inputs used to recompute the two output gates at L24H23/H30, leaving other MLP routes intact. Exclude subtracts the selected channel changes from the gate input and compares to recomputed edited gates. Replay adds those changes to the edited gate input with the full MLP change removed. Fractions use the ratio of group means to the corresponding all-channel gate effect.

| Panel | Exclude C | Replay C | Exclude / replay fraction | Replay D (95% interval) |
|---|---:|---:|---:|---:|
| Capitals | +1.116 | -1.108 | 86.4% / 85.7% | -.190 [-.258,-.122] |
| Continents | +.724 | -.722 | 82.9% / 82.6% | -.190 [-.268,-.119] |
| Original test | +1.528 | -1.502 | 87.7% / 86.2% | -.380 [-.506,-.260] |

Every source had positive exclude and negative replay contrasts in C. Replaying only the gate change on otherwise clean input gave C shifts of -1.105 / -.730 / -1.492. No path condition generated a donor answer. Top replay retained 24/24, 21/21 and 38/39 source answers. The last panel includes a Kuala Lumpur to Brunei error. The effect measures internal opposition and partial margin buffering.

Development output weight norms matched closely (.72777 vs .72778). Mean absolute activation change (.309 vs .171) and gradient magnitude (.189 vs .137) remained imbalanced after nearest matching without replacement. Mean capital input displacement was 4.68 for Top 128 vs 1.94 for change and .69 for gradient controls. Strong concentration at natural scale is supported. Superiority at equal displacement remains untested.

Next cross signed doses with gate exclusion, recompute and replay. Normalize control displacement per source and log both raw and scaled effects. Freeze the 29 country winners and the remaining 99 for a matched subset comparison. Then carry the frozen 128 to fresh currency, animal and locker prompts after per-family behavioral gates. Use full-answer log likelihood alongside generation.

## 2026-12-22 — Sparse gate controls, signed path response and cross-task transport

Run `transport-9b-20261222T214234Z`, code 6a69bdf, RunPod.md section 36. One load, 22.02 GiB peak allocation. Verified archive SHA-256 `b257e827e1e85d57a6b58739dd35ced1308c393cab10d3d9e5170c19e2e95cf8`. Counts were 9,156 path, 5,040 dose, 1,130 activation, 798 frozen, 38 rediscovered and five rankings. No donor hits in path, dose or frozen. Duplicate clean margin discrepancies were zero on path. Directional shifts in first-token margins do not establish answer recovery.

C denotes the mean change in donor minus source intermediate J-score at L24H23/H30. D denotes the change in donor minus source first-answer-token logit margin. For experiments 1-3 and 5, panel order is 24 capitals / 21 continents / 39 original capitals. These panels reuse earlier data and the first two share countries. Intervals below are exploratory paired source-row bootstrap percentiles (10,000 draws), without multiplicity or shared-donor correction. Replay differences compare against zero replay with the full MLP change excluded from the two gates. Exclusion differences compare against zero exclusion.

### 1. Subsets of the frozen 128

Under two-axis removal in L23H8, the groups are defined by the largest absolute pooled cosine among 512 concepts. A country winner may be unrelated to the prompt country. The 99 remaining neurons need not be control neurons.

| Panel | Replay C, 29 winners | Other 99 | All 128 | Interaction (95% interval) | Exclude C, 29 / 99 |
|---|---:|---:|---:|---:|---:|
| Capitals | -.360 | -.746 | -1.108 | -.002 [-.010,.006] | +.362 / +.753 |
| Continents | -.181 | -.544 | -.722 | +.002 [-.008,.013] | +.179 / +.547 |
| Original | -.668 | -.812 | -1.502 | -.022 [-.033,-.011] | +.701 / +.845 |

Interaction is joint minus the two baseline-subtracted subset shifts. Mean semantic effects were close to additive at these doses. D interactions varied in sign (-.078 / .000 / +.055). The 29 winners accounted for 33% / 25% / 44% of the mean joint C shift with 23% of channels. Counts and natural contribution norms differ, so the larger total from 99 channels does not establish a functional division.

### 2. Equal input displacement

All 84 activation-change control vectors could be scaled to the corresponding Top-128 input displacement without exceeding 8x. C for these controls was -.004 / -.037 / -.115 versus -1.108 / -.722 / -1.502 for Top-128. Top minus control D was -.201 [-.276,-.128] / -.193 [-.262,-.125] / -.345 [-.471,-.223]. Scaling Top-128 down to the native change control gave C differences of -.446 / -.268 / -.600 relative to that control. Relative to gradient controls at their native norms the downscaled differences were -.098 / -.092 / -.185. Only 7/24, 12/21 and 7/39 gradient controls reached Top-128 magnitude without capping. Match is at the gate branch input before RMSNorm. This supports a directional contribution beyond displacement size for the tested controls.

### 3. Dose applied to the source axis only

Subtract each condition's zero-dose shift before contrasting conditions. Negative alpha amplifies the source. The isolated path effect is recompute minus Top-128 exclusion. Replay is Top-128 replay minus full MLP exclusion.

| Panel | Natural C at +1 / +2 | Path C at +1 / +2 | Replay C at +1 / +2 | Natural D at +1 | Path D at +1 |
|---|---:|---:|---:|---:|---:|
| Capitals | -.699 / -.713 | -1.104 / -1.658 | -1.098 / -1.634 | +.208 | -.203 |
| Continents | -.436 / -.501 | -.680 / -1.050 | -.669 / -1.024 | +.253 | -.146 |
| Original | -1.071 / -1.318 | -1.487 / -2.312 | -1.460 / -2.254 | +.324 | -.340 |

The isolated effect continues to grow where the total response flattens. At +1 the C shift with the full MLP change removed from gates was +.568 / +.380 / +.628. The even component of the isolated path at unit dose was .094 [.059,.134] / .066 [.038,.097] / .028 [-.016,.071]. The data support opposing contributions and modest curvature. Static nonlinear gates could produce both. Adaptive error detection remains open.

### 4. Cross-task pilot

Preassigned pairs, eight per family, screened on both splits jointly before tracing. Only fully correct pairs enter analysis. Each pair contributes two directions, averaged together. The same city panel serves multiple relations. Frozen C and D are Top-128 replay minus zero replay. Discovery ranked all 928 final-position components on development. Senders must have a later layer. Receiver C is the selected receiver's intermediate response to sender removal. The last column is sender-only D minus D after restoring the receiver. This is a different intervention from frozen replay.

| Family | Gate | Test pairs | Frozen C / D | Selected sender to receiver | Receiver C | D difference |
|---|---:|---:|---:|---|---:|---:|
| Capital | 8/8 | 4 | -1.137 / -.102 | L24H30 to L29H23 | -.483 | +.039 |
| Language | 7/8 | 3 | -1.100 / -.208 | L24H30 to L29H23 | -.681 | +.115 |
| Legs | 8/8 | 4 | -.001 / +.016 | L30H20 to L31H12 | -.058 | +.031 |
| Class | 8/8 | 4 | .000 / -.031 | L29H9 to L30H25 | -.029 | -.016 |
| Locker | 8/8 | 4 | .000 / .000 | L23H0 to L28H12 | -.065 | -.008 |
| Currency | 0/8 | 0 | skipped | skipped | | |

On capitals and languages all seven pair means showed negative frozen and receiver C. L29H23 restoration reduced donor margin on all three language pairs but only two capital pairs (two ties). Thus the semantic sign alone does not establish downstream compensation. Both searches share source cities and dev geography. No rediscovered intervention changed the generated baseline answer. L31H12 is a terminal candidate. The original L23H8 intermediate contrast shifts averaged +4.08, +4.87, +1.03, +.15 and -.29 in table order. Frozen Top-128 gate input displacement norms were 5.40, 5.14, .11, .04 and .06. Tiny nongeographic effects do not rule out downstream reuse under comparable input. Currency had five correct responses out of 16 with many country codes. Guangzhou elicited Cantonese rather than the national language.

### 5. Activation-aware readouts

For each channel, multiply the signed change in its activation by the dot product of its down-projection column and a unit post-MLP concept direction. Max disagreement with stored pooled contributions was below 3e-8. Summed donor-minus-source changes after two-axis removal were -.030 / -.095 / +.081 (pooled), -.024 / -.081 / +.079 (same), -.041 / -.109 / +.061 (future). Pooled shifts were +.093 and +.112 on fresh capital and language prompts. The direct readout lacks the consistent sign of the receiver replay effect. These scores live at different sites and cannot be interpreted as a common causal scale.

Next freeze L24H30 and L29H23 on fresh cities with disjoint countries. Combine upstream Top-128 replay with downstream restoration and separate individual gates. Include matched heads and full-answer likelihood. For nongeographic tasks start from the newly selected senders and match upstream perturbation strength before testing reuse. A separate currency pilot should explicitly distinguish ISO 4217 from ISO 3166.

## 2026-12-22 — Expanded chain validation and local semantic control

Local run [chain-9b-20261222T221453Z](results/chain-9b-20261222T221453Z), code 1261bd2, RunPod.md section 37. Verified chain_complete, 266 aligned jobs, 18,816 unique per-job intervention records and finite derivatives of shape 266 x 4 x 12,288. Duplicate clean log-ratio discrepancy was zero. Reproduce key aggregates with `python scripts/runpod/report_chain.py results/chain-9b-20261222T221453Z`. Intervals are descriptive within-family paired percentiles (10,000 resamples, no multiplicity correction). Geography families reuse countries and cities. Do not treat 152 contrasts as independent countries.

### 4. Behavioral qualification and frozen transfer

Eight diagnostic dev and 40 test pairs per family, two templates. At least 32 correct test pairs required, one predetermined direction per fully correct pair. Locker passed on test despite 6/8 on dev. Interventions use teacher forcing on canonical answer strings without EOS. C is donor minus source intermediate score averaged over L24H23/H30. D is log P(donor answer) minus log P(source answer). The table contrasts sparse gate replay with no_m after two-axis L23H8 removal. The 128 channels were fixed in an earlier run.

| Family | Correct test pairs | Mean C shift | Negative C | Mean D shift (95% interval) | Source / donor log probability shifts |
|---|---:|---:|---:|---:|---:|
| Capital | 38/40 | -1.428 | 38 | -.289 [-.443,-.160] | +.012 / -.278 |
| Currency | 37/40 | -.832 | 37 | -.229 [-.323,-.141] | +.014 / -.215 |
| Language | 37/40 | -.894 | 37 | -.139 [-.191,-.091] | +.006 / -.134 |
| Continent | 40/40 | -.849 | 39 | -.215 [-.282,-.152] | +.005 / -.210 |
| Legs | 39/40 | near zero | 21 | +.002 [-.018,.021] | -.001 / +.001 |
| Class | 40/40 | near zero | 16 | +.008 [-.012,.028] | -.001 / +.007 |
| Locker | 35/40 | near zero | 25 | -.012 [-.029,.004] | +.007 / -.006 |

Most of the geographic D shift comes from lowering the nominated alternative, already unlikely in no_m (mean donor log probabilities -14.23, -15.16, -14.67, -8.89). No test of generated answer rescue under intervention. Both templates had negative mean D in each geographic relation. In an exploratory split by source country absent from the earlier crossed and recovery panels, C remained negative on average in each family, but the 11 capital cases had mean D +.015. These are small subsets and prior panels overlap the full test. Some city names and accepted language labels are ambiguous. Improved currency performance followed both new prompts and new pairs.

### 1 and 2. Serial mediation and split heads

| Family | C via H23 alone / H30 alone | D from clean head zeroing H23 / H30 | L29H23 intermediate replay shift | D replay with L29H23 reset / matched reset |
|---|---:|---:|---:|---:|
| Capital | -.981 / -.447 | +.788 / +.225 | +.300 | -.295 / -.274 |
| Currency | -.520 / -.312 | +1.072 / +.206 | +.317 | -.189 / -.196 |
| Language | -.640 / -.254 | +.659 / +.154 | +.115 | -.139 / -.138 |
| Continent | -.561 / -.288 | +.873 / +.157 | +.078 | -.217 / -.215 |

H23 contributes more to mean C. The two isolated gate contributions sum closely to the joint shift. Whole-head zeroing is a broader intervention. L29H23 reacts in the opposite direction to the pair. For each relation the paired interval for the difference between matched and L29H23 restoration on replay D includes zero. A clean-background sparse injection changed D by -.215 / -.146 / -.090 / -.124, versus -.217 / -.143 / -.072 / -.128 with L29H23 reset. No support here for treating L29H23 as a necessary serial mediator. Controls were matched by same-layer native displacement, not by semantic role. Mean absolute clean gate recomputation shifts were .024-.054 log units on geography.

### 3. Content and control

Clean K is the derivative of the mean receiver intermediate contrast with respect to L23 MLP activations through all routes. Median relative error of the directional finite difference along normalized K was .8-1.7% across families. Per-prompt groups of 64 selected for both high content and high control gave mean absolute C replay effects .648 / .511 / .492 / .501 relative to full MLP reset, versus .057 / .085 / .049 / .043 for control alone and .040 / .029 / .040 / .028 for content alone. The both group also had much larger activation changes. This is not a matched comparison of selection methods.

Post hoc test on the frozen 128, independent of the current quadrant rankings. Predict native minus reset128 by summing clean K times the observed activation change, then compare to direct post-MLP content times the same change. The target is a full MLP-channel intervention, distinct from isolated gate replay.

| Family | Pearson r for C, K / content | Mean absolute error K / leave-one-out K | Pearson r for D using K |
|---|---:|---:|---:|
| Capital | .982 / -.037 | .112 / .558 | .124 |
| Currency | .996 / .049 | .041 / .491 | .381 |
| Language | .989 / -.168 | .078 / .459 | -.075 |
| Continent | .987 / -.206 | .075 / .332 | .218 |

The leave-one-out mean mixes both contexts and concept contrasts. Local K predicts the quantity differentiated and requires measured activation changes. This check does not demonstrate a discovery advantage over attribution baselines, general-purpose control neurons, or accurate downstream behavior prediction. In legs, class and locker the frozen-set C correlations were .729, -.167 and .149 with tiny responses.

### 5. Matched senders

With a requested +1 shift in local intermediate contrast, the L23H8 sparse contribution to C (free minus excluded) was -.160 / -.132 / -.132 / -.127 versus -.002 / -.007 / -.003 / -.005 for L23H0. On the other three families both were near zero. Matching the readout does not match latent states. L23H0 on lockers evoked -.029 in L28H12, but restoration changed D by only -.002 [-.023,.020] in the free-minus-restored direction. The later pilot senders also lacked clear behavioral mediation. These tests are confined to the last prompt position.

### Next decisions

Prioritize joint validation of the earlier cross-position L20H4 to L23H8 value route and the L23-to-L24 response. Compare matched competitors, neutral answers and actual generated answers, including near-boundary cases. Benchmark semantic edge prediction and behavioral ranking separately against attention times value change, direct patching, BRS and attribution. Test top-set deletion and complement sufficiency separately. Keep MLP control as a mechanistic subproblem and search the locker task across positions before assuming shared circuitry.

## 2026-12-23 — Cross-position routes, nonlinear transfer and head retention

Run `routes-9b-20261223T062934Z`, code `3c2f04b`, RunPod section 38. One Qwen3.5-9B load. Verified ZIP and counts (3,648 upstream, 1,260 Jacobian, 6,228 restoration, 4,368 pruning and 2,100 position records plus seven scans). The 672-prompt gate reused the chain benchmark. Eight development pairs per family. Upstream used all eligible geographic test pairs. The other tests used 12 eligible pairs per family (seed 921), one source direction. Geographic relations reuse entities. These are descriptive comparisons on existing tasks.

D denotes the change in teacher-forced donor minus source summed log likelihood (canonical answers, no EOS). C denotes the shift in donor minus source intermediate J-score at the final prompt token. HJ averages L24H23 and L24H30. Restoration effects below are sender-only D minus D after resetting the specified component at that token. Positive values indicate attenuation of a positive shift.

### 1. L20H4 to L23H8 and beyond

| Relation | Pairs | Full D | Country projection D | Noise D | V replay D | Full C at L23H8 | Replay C at L23H8 | Full C at HJ | Replay C at HJ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Capital | 38 | 4.136 | 2.414 | -.018 | .223 | 1.730 | 1.888 | .588 | -.435 |
| Currency | 37 | 1.602 | .878 | .004 | .053 | 1.334 | 1.505 | .650 | -.286 |
| Language | 37 | 2.373 | 1.281 | -.004 | .177 | 1.264 | 1.543 | .294 | -.329 |
| Continent | 40 | 1.570 | 1.471 | .002 | .170 | 1.537 | 1.673 | .313 | -.253 |

Full aligned replacement, two-axis projection and isolated V replay each gave positive L23H8 C on 152/152 pairs. Noise matched overall norm only. Median relative native reconstruction error was 2.89% (maximum 6.94%). Replay inserts the isolated V change at L23H8, so resetting that head in replay is a sanity check.

In table order, restoring L23H8 after full replacement attenuated D by .839/.266/.395/.353, leaving mean HJ C at .451/.666/.283/.316. Restoring HJ attenuated D by .377/.268/.233/.100. Restoring the frozen L23 MLP 128-channel contribution increased HJ C on 144/152 full patches and 149/152 replays. Replay means became .146/.150/.108/.185. The corresponding D attenuation in replay was -.044/-.084/-.020/-.102. This supports local opposition with weak behavioral consequences. The measured L23H8 contrast alone cannot explain the full intervention.

### 2. Local Jacobian versus finite patches

Across 48 geographic cases, exact directional VJP versus central difference at ±.125 had Pearson r=.986 for L20H4 to L23H8 and .997 for L23H8 to L24H23. At full strength the respective correlations were .888 and .499, with sign agreement 46/48 and 17/48. For the latter edge the mean slope was -3.244 and mean responses at .125/.25/.5/1 were -.341/-.560/-.354/+3.421. In 27/48 cases the response was negative at .125 and positive at 1. All four relation means reversed. These are total responses through intervening computation.

### 3. Global receiver search and clean restoration

Across 35 sender-family combinations, mean Spearman correlations of development mean absolute central difference and full response with test mean absolute full response were .831 and .844 across downstream sites before L31. Against test mean absolute D attenuation among the selected preterminal receivers and controls these were .316 and .393. The latter comparison has selection bias and a smaller candidate pool.

For L23H8, mean D was 11.61/7.64/5.00/6.40. L24H23 restoration attenuated it by 1.44/1.04/.41/.45. L31H14 gave 2.73/2.18/.58/.79, with opposing L31H12 effects on the first three relations. For L24H23, promising earlier receivers include MLP26 on capital and continent (.83/.62) and MLP27 on currency and language (1.07/.87). These exploratory single resets cannot be summed. Locker D was 2.82 for L23H0 and -.18 for L23H8.

### 4. Necessity and sufficiency

Prefill only, all MLPs retained, normal decoding. Clean generation reproduced 82/84 correct sources (two locker mismatches). All methods scored 0/84 retaining at most 256 of 896 heads. First-token attribution retained 49/84 at 448 and 79/84 at 672 (79/82 clean-correct). Frozen, semantic and all three frozen-layer-matched random rankings scored zero even at 672. Their masks removed every mixer head in L0–2 on geography and L0–3 elsewhere. Attribution preserved every layer. This confounds ranking with depth coverage.

Deleting the frozen 16 gave 37/84 (36/82 clean-correct), including 0/12 capital, 4/12 currency, 3/12 language, 3/12 continent, 12/12 legs, 12/12 class and 3/12 locker. Random deletions gave 81/74/76 correct out of 84. Necessity is task dependent. Sufficiency of a small standalone set remains unsupported.

### 5. Position specificity and next tests

Mean absolute pooled final-token response on geography for L20H4 to L23H8 was 1.325 from the subject, .336 from chat suffix and .244 from final token. For L23H8 to L24H23 these were .267/1.207/1.805. Locker L23H0 to L28H12 gave .015/.467/.245. Group interventions need not add. A future-oriented lens at the final position cannot establish transport to later tokens.

Next test dose-dependent reversals with and without the frozen channels, crossing sender positions with receiver resets and measuring generation. Compare joint preterminal MLP and head resets with matched controls on fresh entities. Repeat pruning under identical per-layer counts, preserving early mixers and matching random controls to attribution. Re-discover locker candidates independently.

## 2026-12-25 — Nonlinear transfer, channel clamps, path replay, balanced masks and Locker discovery

Run `transfer-map-9b-20261225T152548Z` on A40, code e0661a4, section 39. Verified SHA-256 and CRC of 93 files. The run completed 96/96 pairs in about 52 minutes, peak 21.96 GiB allocated. Counts were 6,240 curve, 2,160 serial, 9,072 pruning and 1,200 discovery records. Both-correct test counts out of 40 were 38 capital, 37 currency, 37 language, 40 continent, 39 legs, 40 class and 35 locker. Fresh capitals passed 12/12. The 12-pair samples per original family reuse the prior pilot. Fresh cities and templates were used only for the serial test. Countries can recur. Treat all comparisons as exploratory.

C is the donor minus source intermediate J-score change at the last prompt token. D is the shift in summed donor minus source canonical answer log likelihood without EOS. Positive D need not change generation.

### 1–2. Dose response and sparse opposition

Across 48 geographic cases, mean L24H23 C under an all-position L23H8 patch reached about -.576 at alpha .30–.35, crossed zero between .55 and .60 and reached 3.414 at 1.0. This is a population curve. Native sign reversals between .125 and 1 occurred on 29/48. A descriptive sensitivity check subtracting the alpha-zero C per case and requiring both magnitudes above .125 retained 26/48. Native zero-dose absolute C reached .122. Across all conditions the 99th percentile absolute discrepancy between gradient-pass and generation-prefill scores was .211. Small crossings are sensitive to batch and numerical effects.

| Boundary clamp | Mean initial slope | C at .125 | C at 1 | Reversals | Sensitivity check | D at 1 |
|---|---:|---:|---:|---:|---:|---:|
| Native | -3.248 | -.349 | 3.414 | 29 | 26 | 7.681 |
| Frozen 128 | 1.514 | .222 | 4.343 | 12 | 4 | 7.241 |
| Random 128 | -3.251 | -.351 | 3.414 | 29 | 25 | 7.706 |
| Other 128 | -2.814 | -.293 | 3.619 | 28 | 23 | 7.692 |
| All L23 MLP channels | 2.652 | .364 | 4.996 | 6 | 1 | 7.512 |

Frozen 128 increased the initial slope and C at .125 relative to random on 48/48 pairs. Negative initial slopes fell from 43 to 16. This supports local semantic suppression. At full strength C increased but D decreased on average versus random. Native donor generations were 1/48 at alpha 1 and 26/48 at 1.5. The extrapolated intervention is outside the clean-to-donor segment. No general behavioral recovery mechanism follows from these measurements.

### 3. Serial circuit validation

Across 60 pairs, full L20H4 patch D averaged 2.742, joint clean reset of L23H8, L24H23 and MLP26/27 left 1.946 and alternative reset left 2.257. Sequential replay at H23, MLP26 and MLP27 yielded -.014/-.019/-.011 respectively. Direct candidate endpoint means stayed within .04 of zero in every family. Fresh capitals gave full D 3.589, joint 2.693 and serial H23 .021. Full L20H4 generated zero donor answers across all 60. These boundary replays fail to establish a sufficient serial circuit. They can miss multi-position and parallel effects.

### 4. Balanced prefill retention

On the 82/84 clean-correct sources, retaining all L0–3 and rounding per layer gave these counts. All MLPs and decode heads stayed active.

| Retained heads | Norm | Attribution | Pooled | Same | Future | Hybrid | Random range |
|---|---:|---:|---:|---:|---:|---:|---:|
| 504 | 40 | 11 | 0 | 1 | 6 | 5 | 0–1 |
| 700 | 75 | 73 | 73 | 70 | 77 | 72 | 41–56 |
| 798 | 76 | 78 | 80 | 80 | 80 | 82 | 58–75 |

Hybrid preserved 82/82 at 798 heads, dropping 98. This is sample retention with family-specific masks. No protected or unprotected method succeeded at 10% or 25%. At 672 unprotected, norm led with 63/84 versus future 48/84. Early protection changes total counts as well as allocation. Compare methods within budgets.

### 5. Independent discovery

Locker development attribution selected L19H11 (18th pooled among eligible senders). Pooled selected L23H0. Full L19H11 and its eight chat suffix positions alone each generated donor color on 12/12, including 11/11 actual switches on clean-correct cases. Pair 275 already produced donor color. Full donor hits at .25/.5/.75/1 were 3/5/10/12 out of 12. Full D was 6.026, suffix 5.859, queried name .052 and boundary .135. L23H0 showed object C +4.536 after full L19H11. Restoring L23H0 reduced D to 5.609 (control 5.953) and left all 12 donor outputs. Its own full patch generated 6/12 donor answers. The object, letter, name and color covary.

Capital pooled selected L29H23 and attribution selected L23H8. Full L23H8 gave D 11.687, L29H23 C +4.262 and D 11.438 after L29H23 reset. L29H23 alone gave D .679. Large semantic response and behavioral sufficiency remain distinct.

### Next decisions

Replicate L19H11 on independent bidirectional Locker scenes, varying letter, object and color separately. Resolve suffix tokens and attention/value contributions. Restore L23H0 across positions and jointly with other development-selected receivers. Replicate frozen-channel slope changes on new entities with matched channel sets and fixed batch geometry. Keep attribution and norm baselines and compare protected masks at equal total counts.

## 2026-12-25 — L19H11 routing, all-position mediation and independent sparse clamps

Run `locker-study-9b-20261225T163131Z`, bc4c2f8, section 40. One A40 model load, about 16 minutes, peak allocated 21.95 GiB. Verified SHA-256, CRC and record counts (1,288 replication, 680 concepts, 432 attention, 432 mediation, 160 development and 341 suppression). Results below count directions unless explicitly counted by scene. The two directions share facts.

### Gate and replication

Among 904 prompts the both-correct test counts were 66/80, 57/80 and 63/80 for sizes 3, 4 and 5, 19/32, 19/32, 23/32 and 26/32 for A/B/C/E, and 8/16, 15/16 and 16/16 for capital, continent and ISO-2. Only size 3, E, continent and ISO-2 met 80%. Eight correct size-3 development pairs supported receiver selection. Size-4 failure limits comparison with the earlier 11/11 pilot. Several capital errors returned the country.

On 66 eligible size-3 D scenes, full L19H11 switched 106/132 directions (42/66 both ways), suffix 95/132 (34/66 both ways), boundary 0/132, L23H0 suffix 14/132 and three same-layer controls 0/0/1 hits respectively. All matched replication clean generations were correct. Suffix switch rates ranged from 61% to 83% across templates. Mean first-token color margin shifts were +6.03 full and +5.68 suffix. On the 26 size-4 E scenes, which swap two color facts, full and suffix both switched 0/52. The contrast between D and E also varies scene size. No within-size identification of name, locker, object or color is possible in this run.

### Concept and attention tests

On eight aligned D scenes (16 directions), individual name, locker, object or color projections and their joint span each switched 0/16. Removing any individual projection retained 12/16 switches. The same projections gave no switches on E. Small projected interventions need norm controls before concluding absence of encoding. Across all 132 D directions, the L19H11 suffix patch shifted mean final L23H0 letter/object/color contrasts by +1.00/+2.62/+4.79.

Of eight suffix tokens, only zero-based index 4 (newline after assistant and before the opening think tag) alone gave 12/16 switches. Omitting it gave zero. Query-only and pattern-only replay each gave 12/16, key, value and gate individually zero. The reconstructed full change gave 12/16 and QKV gave 13/16. At index 4 median relative change reconstruction error was 1.4%, maximum 3.6%. Across all positions median was 5.7%, maximum 65.6%. At index 4 the largest attention weight targeted the relevant locker-to-object sentence in 12/16 prompts (nine object tokens and three trailing periods), the assignment in two and the color fact in two. This supports a role in query-dependent routing. Token and query interventions were separate tests. The critical position was selected retrospectively.

### Distributed restoration

Starting with the L19H11 suffix patch, restoring L23H0 at the last token kept 12 donor hits, and at all positions kept 10. Restoring the first 1/2/4/8/12 ranked components at all positions left 10/8/2/0/1 hits. Eight controls left 12, twelve controls left five. The six selected heads alone (L23H0, L27H1, L23H9, L23H6, L29H3, L30H21) restored source answers in 16/16, including the 12 switched cases. Six MLPs alone left seven donor hits. Restoration need not be monotonic. These data establish neither a minimal set nor six direct edges. Freeze the head group and compare matched head-only controls on fresh pairs.

### Independent suppression

Across 31 geographic pairs mean initial L23H8 to L24H23 country slope changed from -.421 to +.641/1.192/1.410 for frozen 32/64/128 channels, versus +1.508 for all L23 boundary channels. Three random groups averaged near -.42 and three absolute-activation-matched groups near -.40. Top128 increased the slope on 28/31 versus native and 26/31 versus mean matched. Continent changed from +.058 to +1.508 and ISO-2 from -.871 to +1.318. Scores varied by up to .430 across batch sizes. Mean full-dose behavioral shift was 6.337 native and 6.409 Top128. Local opposition generalizes more clearly than a universal sign reversal or behavioral compensation.

### Next decisions

Freeze suffix index 4 and jointly test query-only editing there. Repeat D and E at the same size, repair A/B/C task clarity and repeat the gate on fresh scenes. Trace upstream query formation, compare relevant versus distractor fact positions, and validate frozen multi-position receivers with matched controls before calling the route a circuit.

## 2026-12-25 — Frozen Query transfer, QK-J screening and receiver coalitions

Run `query-study-9b-20261225T165905Z`, code 88d6fae, section 41. One Qwen3.5-9B load on A40, about 29 minutes, peak allocation 21.88 GiB. Verified 65 ZIP entries and SHA-256 3aaae6f7538b24fe8d6cf35114e84ea81e78eafb61c7256f9bd4937c05f33c4d. Counts matched for development 58, replication 6624, concepts 4660, game 6144, summary 96, upstream 1440 and chain 144.

All three-locker families passed the 80% both-correct test gate. D passed 122/128 grouped and 60/64 shuffled. A/B/C/E passed 48/43/47/48 of 48. Development used 15 grouped and 14 shuffled D scenes. Evaluate both directions, cluster by scene and restrict to valid same-batch clean outputs. One grouped D direction (pair 74) failed that check in replication. Accuracy is conditional on solved prompts. The behavioral margin uses first-token color logits.

### 1. Query-only and receiver replication

| Generated donor color | Grouped D (243) | Shuffled D (120) |
|---|---:|---:|
| Full L19H11 | 217 | 104 |
| Chat suffix | 210 | 100 |
| Suffix without index 4 | 0 | 1 |
| Head output at index 4 | 176 | 83 |
| Query only at index 4 | 175 | 84 |
| Query plus six clean heads | 1 | 1 |
| Query plus six clean controls | 169 | 81 |
| Clean Query sham | 0 | 0 |

Index 4 was fixed as the newline following assistant. Normalized Query transfer before RoPE switched 259/363 (71.3%, descriptive 95% scene bootstrap 67.0–75.8%, 5000 draws, seed 2512). Both directions switched in 88 scenes. Mean donor minus source object-token QK preference moved from -5.57 to +5.56. Mean attention mass on the source locker-to-object fact fell from .486 to .007 and on the donor fact increased from .006 to .506. Donor span mass exceeded source in 363/363 after editing. Object-token score preference was positive in 361/363. The attention change alone did not guarantee the donor answer.

Among 259 switches, all-position restoration of the frozen six returned the original answer in 257 (99.2%, bootstrap 98.0–100%), against 11/259 with six controls. Two still produced donor after the selected reset. These interventions can overwrite multiple routes, including computations outside the proposed chain.

### 2. QK-J discovery

Frozen-key directional ranking used development pairs only, over every head before L19. In the 48 detailed test directions, L15H11, L17H5, L15H1 and L15H2 individually changed QK preference by +3.01/+2.98/+5.92/+1.54 and switched 12/3/27/1 answers. Test Pearson correlations of predicted and actual score changes were .51/.50/.18/.86. The top-ranked head was not the strongest causal sender. L17H5 peaked at the query position on 48/48. Three L15 heads often peaked 14 tokens earlier. Mean signed cosines with pooled contrasts at peak were small (absolute means below .025). Individual projected name, letter and object edits of the four senders produced no switches. Screen utility comes from the QK gradient here. A comparative advantage of J-lens directions remains unestablished.

### 3. Matched concepts

42 matched worlds (84 directions) passed all five A–E conditions. Query transfer kept the answer on 83/84 A, 84/84 B and 84/84 C. B and C changed mean QK preference by +6.63 and +10.72 despite the shared answer. D switched 61/84. E switched 0/84 when the prompt changed only the color binding at fixed query. In A the two target spans coincide. In E the second span is a distractor, not a second queried locker, so exclude both from directional object-preference comparisons. Neither test identifies a unique encoded variable. On the broader D projection sample, Query switched 70/94, the joint name/letter/object/color output span switched 0/94 and removing individual projections retained 64–69 switches. Control intervention norms before drawing a representation-level conclusion.

### 4. All subsets of the six heads

Two 64-mask games on each of 48 directions from 24 scenes. On 35 initially switched cases the smallest successful subset sizes 1/2/3/4/none occurred 17/10/6/1/1 times. Mean Shapley attenuation of donor margin in L23H0, L23H9, L23H6, L27H1, L29H3, L30H21 order was 1.78/1.22/.51/.81/.24/.31. The L23H0 + L23H9 interaction was +.59, L23H0 + L27H1 was -.51. These are intervention interactions, not directed edges. L23H0 alone restored 14/35, H0+H9 27/35 and H0+H9+H6 33/35. All six restored 34/35. Controls restored 3/35 jointly. The three-head result is post hoc and needs fresh confirmation.

### 5. End-to-end intervention

Joint upstream replacement shifted QK by +10.03 and switched 42/48, versus 1/48 for controls. Holding the original Query at index 4 reduced QK shift to +.026 but left 25/48 donor answers. Restoring L19H11 output at the position left 23/48. Restoring the six downstream heads left 2/48 versus 42/48 with controls. Isolated replay of the induced Query on clean prompts switched 34/48. Six-head restoration reduced this to 2/48, controls to 31/48. This supports a causal Query route and additional paths under joint intervention.

Next freeze the L23 triple and test against matched subsets, isolate L15H1 at the early peak versus L17H5 at the Query position, localize the remaining donor shift under a clean Query clamp, and compare QK-only with semantic and attribution rankings on new scenes.

## Research focus and retrospective analysis of the 2026-12-25 Query study

The primary question is whether changes in concept readouts can guide discovery of causal interactions between components at specific positions. The hypothesis is that semantic responses to a controlled perturbation help identify which receiver carries which intermediate variable, beyond routing or answer sensitivity alone. Test this using independent interventions and generated answers. Sparsity, alternative routes and compensation are follow-up properties of validated circuits. Balanced prefill mask performance does not establish minimal circuit size.

Keep the evidence streams separate. On 4B, the preferred site in L27H11 varied by prompt template. On 9B geography, Future and direct patching both prioritized L23H8 in Citybench. Sparse L23 MLP channels opposed the local L24 response, but serial replay did not account for the behavioral effect. On 9B Locker, attribution independently selected L19H11 and pooled J selected L23H0. The upstream ranking used the QK gradient. The six-head clean reset was highly effective, but that test used whole outputs at every position. None of these results establishes a discovery advantage for a lens.

### Post hoc readout check with a fixed answer

Reused query-study-9b-20261225T165905Z-results/replication.jsonl. Filter mode=query and clean_ok. Intersect (world, side) across A through E, giving 42 worlds in both directions. For each head take the pooled change at the last prompt token, subtracting the source column from the donor column in semantic[head_index][2] (plan.json site order, zero-based columns 3 minus 2 for letter, 5 minus 4 for object). Positive signs indicate movement toward the donor relative to clean, regardless of absolute preference.

| Condition | Contrast | L23H0 positive | L23H9 positive | L23H6 positive | Original answer retained |
|---|---|---:|---:|---:|---:|
| B, different lockers with the same object | Letter | 81/84 | 78/84 | 79/84 | 84/84 |
| C, different objects with the same color | Object | 84/84 | 84/84 | 60/84 | 84/84 |

Mean object shifts on C were +.970, +.417 and +.109 respectively. Names and letters also vary in C. Identical labels yield identical readout columns by construction. The directed shift alone cannot show that the model uses a particular intermediate representation.

### Post hoc separation of successful and unsuccessful Query edits

Use all clean-valid D and shuffle directions with mode=query (259 donor generations and 104 other outcomes). AUROC is the fraction of success vs failure pairs ordered by a larger score, with ties worth half. No fitted classifier.

| Score | Mean on success | Mean on failure | AUROC |
|---|---:|---:|---:|
| Post-edit object-token QK preference in L19H11 | 5.655 | 5.317 | .537 |
| Clean donor minus source color margin | -5.044 | -7.194 | .780 |
| Final prompt L23H0 object contrast change | 1.518 | .437 | .836 |
| Final prompt L23H9 object contrast change | .714 | .155 | .808 |
| Final prompt L23H6 object contrast change | .110 | .026 | .598 |

These are descriptive scores at different depths and intervention stages, using previously inspected heads. Directions share worlds. This comparison measures neither incremental predictive value over clean margin nor edge discovery. Freeze the hypotheses for new worlds. Compare discovery methods with matched information and verification budgets, break the correlation between object and answer with remapped facts, and validate the selected routes by both blocking and replay.

## 2026-12-25 — Independent semantic tracing, remapping and receiver benchmark

Run [trace-study-9b-20261225T180434Z](results/trace-study-9b-20261225T180434Z-results), fa6d69a, RunPod section 42. One Qwen3.5-9B load on A40, 18:04:37–19:44:53 UTC to model completion, peak allocated 21.88 GiB. Full ZIP SHA-256 9b7f24708b33c7913bcfa4aa9ddcc0660e38e8b5e9f969bcbdb965bec83d8e3e and CRC of all 48 entries verified locally. Counts verified for development 60, transfer 4,024, upstream 7,168, benchmark 128, subspace 5,120, remap 310, circuit 7,168 and 2,012 natural/Query map pairs. Reproduce tables with scripts/runpod/analyze_trace_study.py. The two directions within each world are dependent. The estimates below condition on correct clean answers and selected tasks. Exploratory intervals resample worlds with fixed selections, without multiplicity correction.

### 1. Behavioral gate and internal readouts

Both-correct test worlds out of 128 were A 119, B 105, C 106, D 110, E 118, F 114, G 110, H 114 and remapped R 110. All passed 80%. Development D passed 30/32 and the auxiliary lookup and explicit tasks each passed 32/32. Fresh worlds combine four templates and grouped or shuffled facts. Recheck same-batch clean correctness for generated rows. The clean Query sham retained all valid source answers. Query swaps in D changed to the donor color in 161/219 valid directions (world-weighted bootstrap 67.3–78.6%). Donor span attention exceeded source in 219/219. E, where only color bindings changed, produced zero donor colors in 236 directions.

| Condition | Final pooled contrast | L23H0 positive | L23H9 positive | L23H6 positive | Source answer retained |
|---|---|---:|---:|---:|---:|
| B, same object | Letter | 170/209 | 169/209 | 180/209 | 209/209 |
| C, different objects and same color | Object | 207/212 | 205/212 | 138/212 | 210/212 |
| F, contents swapped at fixed name, letter and color | Object | 158/228 | 145/228 | 115/228 | 228/228 |
| G, assignments changed at fixed object | Letter | 154/220 | 150/220 | 145/220 | 216/220 |
| H, assignments changed at fixed color and name | Object | 193/228 | 191/228 | 126/228 | 226/228 |

Mean L23H0 object shifts for C/F/H were +1.004/+.158/+.485. In F, natural donor versus source contrasts were positive in 228/228 directions for both H0 and H9 across all three lenses. This isolates a readable object contrast from the final answer, while a Query-only swap leaves the original facts and keys in place. Equal labels have zero contrast by construction.

D descriptive AUROC for switching was .825 clean margin, .536 post-edit QK, .854 H0, .820 H9 and .559 H6 object response. Five-fold logistic predictions grouped by world gave .825 with clean margin and QK, .858 adding H0 (paired 95% interval for the gain +.007 to +.061) and .856 adding the triple. Brier score fell from .139 to .127 adding H0. This exploratory check conditions on the fitted folds. H0 is measured after the intervention and later in the network. A comparison with equally late nonsemantic signals is still needed.

### 2. Discovery benchmark

Frozen rankings on development, exhaustive all-position individual clean resets at 349 sites after L19H11 on 32 C and 32 D worlds in both directions. D outcome is the mean absolute change in the first-token donor minus source color margin relative to a donor-Query reference. The alternative C target is absolute change in L30H21 object readout among sites before L30. The direct and BRS rankings use three aligned donor patch tasks on 60 development directions. The combined feature pass took about 28.5 seconds and the full development screen including those sweeps took 1,859 seconds, excluding the shared lens fit. Timings are aggregate wall times.

| Method | D Spearman | D excluding L31 | C object Spearman | D top 3 joint restores /48 |
|---|---:|---:|---:|---:|
| Norm | .134 | .099 | .081 | 0 |
| Activation difference | .219 | .171 | .097 | 17 |
| Clean pooled | .122 | .082 | .063 | 3 |
| Pooled response | .140 | .086 | .022 | 41 |
| Same response | .141 | .087 | .021 | 41 |
| Future response | .165 | .132 | .068 | 45 |
| Direct logit approximation | .102 | .039 | -.047 | 29 |
| Gradient | .608 | .586 | .511 | 35 |
| Direct patch | .768 | .749 | .730 | 35 |
| BRS | .354 | .330 | .359 | 45 |

All three semantic response scores ranked L23H0 first. Future placed H9 and H6 at 8 and 27. Its top three were L23H0, L31H14 and L27H6. BRS also restored 45/48. Gradient and direct patch selected all three strongest individual effects, including L31 MLP with mean signed attenuation -1.55. Ranking absolute effects can include opposing components. On the common 48 full-attention heads, D Spearman was .330 attention, .287 QK, .445 QK plus pooled, .507 pooled, .589 activation difference and .979 gradient. Joint success depends on budget and includes terminal heads. No overall semantic ranking advantage. The strongest C object effects were L23H14 and H15 with opposite signed attenuation (-.505 and +.498). This depends on the chosen L30H21 probe and does not establish autonomous compensation.

### 3. Interpretable subspaces and context transfer

**Correction after checking the intervention masks.** Run fa6d69a used L23H0, L23H6 and L27H1 for triple interventions. The three L23 readouts in section 1 are independent of these masks. Replay of the Query-induced mixed-layer changes on clean D inputs switched 17/64. Pooled object projection alone switched 0/64, its complement 16/64, color 8/64, joint concept span 8/64, natural difference projection 11/64 and object-norm-matched noise 0/64. Same and Future object directions each switched 0/64. Removing the pooled object component under the donor Query preserved all 48 switches. Removing the color component restored 29/48 and resetting the triple restored 40/48. Small projected norms can limit sufficiency.

In 62 aligned directions, adding the full D displacement to the clean R triple generated 0 new donor colors, 55 R source answers and 7 original D donor colors. The object-only displacement retained all 62 R source answers. Native R Query swaps across the larger sample switched 157/219. These results do not support a transferable object intervention at this site.

### 4. Upstream token roles

L15H11, L17H5, L15H1 and L15H2 all-position donor patches switched 10/3/42/5 of 64 D directions. For L15H1 the queried name alone gave 29/64 and mean fixed-key QK shift +5.18, versus +7.39 for the whole head. The queried name was exactly offset -14 in all 64 cases. This panel cannot distinguish token identity from a fixed offset. L17H5 at the Query gave +2.21 and 2/64. The tested sender name, letter, object and joint projected edits gave no switches.

### 5. Parallel routes and reconstruction

Query alone switched 48/64. The actual mixed triple (L23H0, L23H6, L27H1) restored 40/48 versus 1/48 for L23H2, L23H7, L27H4. The six earlier heads restored 46/48 versus 1/48. Replaying the six on clean inputs gave 36/64. Joint upstream intervention gave 60/64 versus 0/64 controls, isolated induced Query 50/64 and joint with original Query clamped 34/64. Resetting the triple under that clamp left 4/64. The clean Query alone therefore misses substantial upstream influence.

The development bypass screen selected L23H0, MLP31, L27H4, L27H10, L29H9 and L27H6. The union with the mixed triple has eight sites, including L27H1 and excluding L23H9. Joint restoration left 4/64 donor answers, and replaying the upstream-induced states at this union on clean prompts reproduced 58 of the 60 donor switches, with no extra donor hits. Mean shift was +11.01 versus +14.02 upstream. The union contains a terminal MLP and uses all positions. This is conditional replay of externally supplied states. It does not prove eight independent edges, a minimal circuit or sufficiency for natural reasoning.

Next test the frozen union without MLP31, compare size- and layer-matched alternatives and measure upstream-induced replay at earlier boundaries. Vary the distance from the queried name to the assistant boundary. Benchmark incremental object information against activation differences and gradients at the same receiver, and test H14/H15 opposition on an independent probe and behavioral outcome.

## Audit of trace-study-9b-20261225T180434Z and planned role study

**Correction to the previous interpretation.** In fa6d69a the intervention code indexed DOWN at 0, 2 and 3. With the actual recorded order this gives L23H0, L23H6 and L27H1. The matched controls were L23H2, L23H7 and L27H4. In the saved circuit.jsonl, triple_2 suppressed the readout change at L23H6 and triple_4 at L27H1, while the change at H9 remained. The 40/48 restoration, triple projection tests, cross-context replay and 58/60 union replay therefore concern the mixed group or its union. They do not confirm the post hoc 33/35 for the all-L23 triple from query-study (mask 7). The mixed group was 27/35 there (mask 13). The isolated H0/H9 readouts, six-head tests and independent development rankings retain their original identities. No archived results were overwritten. Future trace runs use explicit site tuples and record intervention identities separately from readout order.

### Prepared locally, GPU execution pending — RunPod section 43

The focus is interpreting a component's role with controlled semantic contrasts and testing which of those contrasts support causal interventions. Overall head-ranking performance is secondary. The CPU smoke test uses a synthetic network and cannot supply empirical claims about Qwen.

1. Compare the historical and intended triples and their unions on the same worlds. Measure replay and clean resets without MLP31 and then without L29, with matched controls. Test MLP31 alone and distinguish upstream-induced replay from Query-only recovery.
2. On L23H0/H9/H6 compare semantic axes, the object vocabulary span, development object and color SVD subspaces, natural differences and gradients under matched controls, signed doses, removal and D-to-R transfer.
3. Move the queried name relative to the Query boundary and compare L15H1 and L17H5 at the name, -14, Query and other positions, with controls and Query clamping.
4. Test whether signed concept responses distinguish the field changed in G/F/E on held-out paired worlds. Use the same alternatives even for unchanged fields, report fixed-head results first, then compare equal head budgets at the same token and depth. Evaluate behavioral restoration separately.
5. Test whether L23H14/H15 have opposing effects under independent resets, replay and graded changes on two downstream heads and a natural activation reference. Treat behavioral recovery as a separate question.

No RunPod run or new model results are recorded in this entry.

## 2026-12-26 — Role study completed and archive recovered

Run role-study-9b-20261226T062129Z at 59feeb1, one A40 load, 21.88 GiB peak, 06:21:32 to 07:04:37 UTC. The last status file still said tested (576/576), while progress.log ended with role_study_complete and the shell wrote commit.txt after Python exited successfully. The initial report refused this inconsistent state. Reporter c0a8966 verified completion evidence, all 29,840 records and uniqueness, then packaged on CPU with original status and recovery.json. Verified 33 local ZIP entries and SHA-256 66d724d856400f879e0e584f9d589263cc29832fd76a952653af1869fc8c6b68. All ten behavioral families passed (112–121 of 128 test worlds). Intensive comparisons use 32 worlds in both directions. Directions are dependent.

1. Under the Query swap the intended L23H0/H9/H6 reset restored 40/41 switches, historical mixed reset 32/41 and L23 controls 0/41. Joint upstream patch produced 59/64 donor answers. The L23 triple alone replayed 57 of the original switches with one extra hit. Adding L27H4/H10/H6 reproduced 59/59 with no extra hits. Matched six and MLP31 alone gave zero. The six-site reset removed all donor hits and returned the original on 58/59. Ordinary later computation remained active. This is conditional replay, not a minimal circuit.
2. Under Query-induced replay on D, full L23 edits switched 30/64, object 0, full-norm object 0, object complement 28, color 26, empirical F basis 2. Transferring the full displacement into R gave zero new donor colors versus 42/64 native R Query swaps.
3. With the short and long sentence after the question, L15H1 at the actual queried name switched 23/64 and 18/64 versus zero at -14 in both. When the sentence preceded the question, name and -14 each yielded 20 and 21 respectively.
4. On the frozen L23 triple at the last prompt token a development-fitted nearest-centroid classifier with three pooled axes identified the changed field in 188/192 held-out G/F/E directions (64/64 letter, 62/64 object, 62/64 color). The world bootstrap interval was 94.8–100%. Single object score accuracy was 56.2%. Single-channel QK was 69.8%. The three-axis input has more features. Controlled fact edits may reveal location, and decoding does not imply causal transport.
5. In C, L23H14/H15 reset attenuation at L30H21 was -.663/+.729 pooled and -.665/+.686 along the natural contrast. In D it was -.678/+.648 pooled with margin attenuation -.706/+.585. Opposing effects are consistent with distinct contributions. Parallel heads cannot react to each other's same-layer outputs.

### Post hoc audit of role-study-9b-20261226T062129Z

Reproduce with python scripts/runpod/audit_role_results.py results/role-study-9b-20261226T062129Z-results. All intervals below are descriptive percentiles from 5,000 world resamples conditional on fixed development fits. No new inference.

The L23 replay gave 58 donor answers but reproduced 57/59 original hits. Mean margin shift was 7.64 versus 12.86 upstream. L23 plus L27 added 2.28 [1.98,2.60], exceeding the isolated L27 increment by .745 [.509,.989]. The H0/H9 joint Query reset attenuated the margin by .594 [.377,.825] more than the sum of individual attenuations. This does not identify directed edges. L23 replay moved L30H21 pooled object contrast by only .179 versus 2.211 upstream. L23 reset left 2.097 despite removing 54/59 donor hits. Avoid interpreting L27H6 readouts when directly overwritten. Under Query-induced replay, full-norm object projection moved H0 object contrast by +4.10 but never switched answers. Color projection switched 26/64, and its removal returned 39/41.

Both directions have identical signed pooled features on G/F/E. The 188/192 last-token result therefore represents 94/96 distinct contrasts across 32 worlds. A post hoc nine-feature control combining activation, gradient and QK on the same three heads and with the same centroid procedure scored 151/192. Paired difference +19.27 pp [11.46,26.58]. Pooled H0 alone scored 186/192, triple advantage +1.04 pp [-2.08,4.17]. Largest signed mean across heads scored 156/192 raw and 188/192 when standardized by development SD per axis and head without class centroids. These distinguish edit types under known alternatives, not free concept identification. At the final token, pooled top-three single-position reset restored just 2/41, even though role classification was strong. Test binding and content separately before assigning an algorithmic role.

## L23 semantic identification and mechanism — launched 2026-12-26

Run `identification-9b-20261226T082833Z`, code `db863e7`, Qwen3.5-9B on A40. No results claimed at launch. Follow RunPod.md section 44.

1. Freeze L23H0/H9/H6 at the final prompt token. Rank old and new words by signed extrema of the mean per-head score change without supplying the class or alternatives. Compare pooled, same, future, direct output projection and pooled residual scores with and without development scaling. Report coverage and both endpoints separately from role classification. Even 1024 candidates constitute a finite dictionary.
2. Compare G/F/E edits with identical edited facts while asking about a different unaffected chain. Test standard, mixed vocabulary, homogeneous links, shuffled links, reversed order and held-out vocabulary with a new question. The last condition jointly changes wording and vocabulary. Separate family gates and clean-correct filtering can change composition. Compare matched worlds. G/F have unchanged colors, so the gate alone cannot establish that the model used the intermediate concept.
3. Patch L19H11 normalized Query at the assistant boundary, measure the post-RoPE L23 attention pattern, value, interaction and final gate terms, then replay and subtract the resulting vectors at all destination positions. Include native and reconstruction checks. Token selection by contribution norm is exploratory. Conditioning on successful Query switches is secondary. Source attribution of the gate term follows donor attention weighting and does not locate the gate's cause.

### Identification results — 2026-12-26

Completed 08:51:13 UTC after one model load, peak allocation 21.69 GiB. ZIP SHA-256 `8fa35b18b05ca528459e4aa1e7389c93bfc12f3854ae90935b2686f0559c39f9`. Verified all 13 entries and the two separate tensor files. Run `python scripts/runpod/audit_identification.py results/identification-9b-20261226T082833Z-results` with pandas, torch and both tensors in that directory. Additional analyses use 10,000 paired world bootstrap draws, descriptive intervals without multiplicity adjustment.

**Eligibility.** 3,744 prompts. All 96 development pairs passed. Standard, mixed and held-out vocabulary plus question passed all 48 pairs per edit and relevance condition. Homogeneous links, shuffled links and reversed links failed every gate (0–27/48), so syntax invariance remains unresolved. D passed 44/48. Mechanism used the first 32 eligible D worlds in both directions. All in-batch clean checks passed.

**Blind identification.** The 256 list already contained all 20 task terms. Union is the same candidate set. At 1024 candidates, unscaled pooled L23H0/H9/H6 at the final prompt token produced the following results over 48 worlds repeated across three styles. Endpoints average over both signs. Joint requires both correct.

| Edit | Endpoint top-1 | Top-5 | MRR | Joint | Direct joint | Residual joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G locker | 33.3% | 47.2% | .394 | 1/144 | 0/144 | 0/144 |
| F object | 67.7% | 99.0% | .818 | 67/144 | 73/144 | 120/144 |
| E color | 100% | 100% | 1 | 144/144 | 144/144 | 144/144 |

Overall joint exact rates were 49.1% pooled, 49.5% same, 42.8% future, 50.2% direct and 61.1% residual. Per-word development scaling reduced pooled joint to 8.1%. The direct comparator includes final norm gain. Residual reads the entire post-attention state. G pooled endpoint advantage over direct +8.68 pp [5.21,12.50] does not translate to reliable joint recovery. F pooled joint minus residual was -36.81 pp [-45.14,-28.47].

**Post hoc diagnostics.** In G, low and high extrema matched the designated old and new letters 2 and 94 times. The unchanged answer was the minimum in 124 cases. Both swap directions were not independently sampled. The base template asks about the first name and switches to the second locker associated with the same item. Test position counterbalancing before interpreting asymmetry as a temporal process. In F, 67 of 93 endpoint errors were the uppercase initial. H0 alone achieved 79 joint object recoveries, H9 one and H6 zero. Each head recovered all color pairs. Restricting candidates to the correct class yields 95/144 G and 144/144 F and E. True signed pooled contrast was positive for all 432 edits. These oracle restrictions distinguish available evidence from blind discovery.

**Structural controls.** Development-scaled signed contrasts classified 407/432 relevant edits (94.2%, world CI 91.7–96.5%). Direct 95.6%, residual 99.8%. Relevant minus irrelevant target scores averaged +0.994 G, +0.774 F and +2.411 E. The relevant score won 144, 130 and 144 times. Standard F accuracy was only 31/48. Relevance changes which name is queried and its fact position. G and F preserve the answer. Behavioral success alone cannot certify the intermediate route.

**Causal decomposition.** L19H11 Query swap changed 50/64 generations to the donor, mean margin shift +6.55. All-position replay of the induced L23 triple gave +5.155 and 30 donor hits, pattern alone +5.146 and 31, color-source terms +5.091 and 29. Clean restoration or subtraction under the Query edit recovered 48, 49 and 49 of 50 switches respectively. Value, interaction and gate individually produced zero hits or rescues. Pattern minus native replay was -0.009 logits [-0.046,0.023]. Median relative reconstruction errors H0/H9/H6 were 2.30/1.45/3.15%, max 7.59%. Joint replay exceeded the sum of single heads by 0.560 [0.254,0.870] logits. This is non-additivity on this outcome scale.

Donor color attention rose in all 64 directions at both recorded destinations in each head. At the assistant boundary H0/H9/H6 rose from .007/.021/.048 to .347/.642/.263. Since the edited Query follows all facts, earlier keys and values are invariant by causality. This isolates late routing conditional on fixed facts. It does not test how earlier values were written or establish a direct edge, object mediation, global sufficiency or a general QK advantage.

Next prioritize matched color competition and direct edge controls, independent position and initial-letter randomization, and an intervention before the color facts to test value construction.

## Binding and orthography — launched 2026-12-26

Run `binding-9b-20261226T092611Z`, code `a386204`, one Qwen3.5-9B session on A40. See RunPod.md section 45. This entry records the protocol before results. The 16 dev and 48 fresh test seeds are disjoint. The 80% behavioral gate applies independently per split and condition. A passing family contributes only fully correct pairs. Mechanism uses the first 32 test seeds, causal spelling tests the first 24 and lexical scores all 48, without replenishing failures.

1. **Source of object information at the color position.** Exchange the object subjects of two color statements while preserving the color tokens and question. Scan L0–22 head and MLP writes at these two positions. Freeze four candidates per criterion (signed J-score or change in L23H0 donor-versus-source QK score), compare low-score controls and test forward patch and restoration with downstream recomputation. Separately replay the isolated change to K, V or K+V at L23H0/H9/H6, keeping the rest of the clean attention calculation fixed.
2. **Query path.** Patch the normalized L19H11 Query at the assistant boundary. Extract L19–22 contributions to L23 input, explicitly separate the L19H11 residual contribution and its complement, and isolate changes through L23 Query. Compare full, object-axis, complement, rescaled, initial, color and norm-matched noise. Object axes are pooled B22 J-lens contrasts in residual space before the model's nonlinear Query or Key transformation. Do not interpret a single path replay as natural sufficiency. QK scores are post-RoPE. Only the designated three heads from assistant boundary through final prefill token are replayed.
3. **Orthographic competition.** Within the same world change locker labels to matching initials, cyclically mismatched initials, unrelated letters or digits. Matching refers to the original assignment before the F edit. Include same-initial object pairs with unrelated letters or digits. In F the answer is fixed and contents swap. In D the question changes and the answer changes. Compare 1,024-candidate object and initial predictions, cosine geometry, initial-only and object-only replay and complements. A collision gives a zero initial contrast by construction. Digit tokens may change prompt length. Use actual paired intersections and record token lengths. Digit labels remove standalone letter identifiers, not alphabetic text.

### Binding launch correction

The first attempt `binding-9b-20261226T092611Z` ended after development with no test interventions. Three of four eligible MLPs were selected by QK on the short path. Three distinct disjoint MLP controls did not exist. Commit `e6238f4` preserves all four discovery candidates and explicitly records the largest type-matched subset with disjoint controls, in score order. Verified on the failed run's development rows before restarting. For short-path QK compare L19H11 + MLP19 with L19H0 + MLP20. Report the full quartet separately. The development-informed correction preceded all test intervention results. The replacement run is `binding-9b-20261226T093238Z`, one fresh model load for the entire series. The first attempt required an additional load. Shell log for the replacement is /root/binding-retry.log.

### Binding results — 2026-12-26

Replacement run completed at 09:46:11 UTC, peak 22.00 GiB. All 1,312 prompts processed. Both development families passed 16/16, all test families passed at least 43/48. Executed 32 development pairs, 62 test mechanism pairs in both directions, 286 fixed-answer lexical pairs and 129 changed-answer edit pairs. Report-only commit 73ab124 corrected a coverage check that expected only the fixed-answer subset in lexical.jsonl. No inference rerun was needed. All 18 files verified, ZIP SHA-256 `155f293159987c8d7a00a993bac7cae9edef4906b8537e2c669ef7fa90735b34`.

- Source branch (32 worlds). Exchanging object subjects with the color tokens fixed gave 52/64 donor generations via L23 triple K-only replay (+7.798 logits), 0/64 via V-only (+0.022), 52/64 via K+V. The B22 object projection gave 0/64 and the complement 53/64. Upstream native patches of QK-selected MLP18/L22H27/L17H31/MLP19 at both color positions gave 27/64 versus 0/64 for their low controls and 0/64 for J-selected L22H15/L19H15/L19H2/L21H18. This comparison is conditional on the candidate budget and criterion.
- Query branch (30 worlds). Of 60 directions one in-batch clean reference failed for the main conditions. Isolated L23 Query replay gave 28/59 donor hits, object projection 0/59, complement 27/59, direct L19H11 residual contribution alone 5/59. World-weighted shifts +5.110, +0.002, +5.097 and +1.808 respectively. Allowing layers to recompute after an L19H11 output patch is a different intervention. Signed semantic readability does not imply that the one-dimensional axis mediates the path.
- Fixed-answer pooled mean over the L23 triple. With unrelated letters, the correct object initial won 19/96 endpoints versus 21/96 with digits. Paired difference +2.08 pp, 95% world bootstrap interval [-4.17,8.33]. Joint object recovery 18/48 versus 17/48, top-5 92.7% for both. Digits increased length from 76 to 82 tokens. Standalone letter labels are unnecessary for this readout error. The interval does not establish equivalence. Same-initial pairs gave joint recovery 9/48 and 11/48, with different second objects. In changed-answer suffix replay, full L23 triple changes switched 123/129, initial-only 0/129, norm-matched initial 0/86 noncollision trials, complement 121/129. Evidence does not establish causal spelling-based retrieval.

### Binding retrospective — signed interpretation versus routing

Reproduce with `python scripts/runpod/audit_binding.py results/binding-9b-20261226T093238Z-results`. Exploratory analysis of the existing archive. Pair contrasts on common eligible directions and average within world before resampling 10,000 times. Intervals are descriptive, without multiplicity adjustment. Raw QK uses both directions independently of generation eligibility.

- Source branch. Signed object contrast on the two color positions rises from -0.008 after L5 to +0.101 after L6, +0.492 after L18, +1.156 after L19 and +1.755 after L22. Layer readouts differ, so these are score trajectories, not additive transfers. Among 679 writers Spearman correlation of mean signed J with L23H0 boundary QK is -0.02. Test leader by J (L19H15) ranked 656 by QK. MLP18 ranked first by QK and 45 by J. Both development top-four QK sets replicated in order on test. Isolated source K replay changes mean margin by +7.798 [7.175,8.420], V +0.022 [-0.001,0.044]. K replay favors the donor over the original color at the boundary in 64/64, 64/64, 63/64 for H0/H9/H6. Upstream QK-selected patch exceeds J selection by +5.303 [4.758,5.868]. Groups differ in component types and norms. The two source restoration directions duplicate opposite forward contrasts.
- Query branch. Across 116 components signed J vs H0 QK rho +0.16. L19H11 ranks first for both while L22H15 ranks second by J with small QK effect. Unrestricted patch of L19H11 generated identical strings to the J and QK groups on all 60 trials (45/59 eligible donor hits). The intervention itself starts in L19H11. Isolated direct plus remaining shifts fall short of full Query replay by +1.979 [1.414,2.554]. Joint L19H11 and MLP19 exceeds the sum of separate shifts by +1.594 [1.162,2.040]. This is conditional non-additivity. L20H14 lowered donor preference for all 60 directions and all three heads at the boundary. It is an opposition candidate without demonstrated adaptive rescue.
- Cross-position observation. H0 full Query replay changes boundary/final QK by +6.195/+1.828 versus +6.763/+0.363 with the four QK writers. The quartet yields 23/59 donor answers while none of the three heads favors donor over original at the final position in any of 60 directions. Location and path remain unresolved.
- Median energy along the single B22 object contrast is 0.495% for K inputs and 0.0236% for Q inputs. Even rescaling to full per-position norm gives shifts -0.007 [-0.070,0.064] and +0.001 [-0.022,0.024]. The result concerns that restricted projection, not all object codes. In the separate spelling task, initials remain observable without letter locker labels. D and F have different manipulations. A zero initial contrast in same-initial pairs is algebraic, not independent evidence against spelling.

## Relay study — launched 2026-12-26

Run `relay-9b-20261226T112922Z`, code `a201f75`, Qwen3.5-9B on A40. See RunPod.md section 46. No results inferred at launch. Seeds 97336–97399 for development and 97400–97495 for test. Each world has four prompts combining question identity with an independent swap of the object subjects of two color statements. Require at least 80% fully correct pairs on every edge separately by split. Select up to 16 development and 24 test worlds with all four generations correct in fixed seed order. One original orientation per world. Keep the existing template and the earlier receiver triple fixed. The design tests a causal interpretation conditional on behavioral competence.

1. Readability vs utilization. Scan 679 source and 116 query components. Freeze signed/absolute development rankings for J, direct, activation/write norm, gradient attribution and QK. On the first eight test worlds individually patch native components and replay isolated L23 K or Q output effects, using margin for throughput. Compare top-quantile curves and layer/type/position and nearest-norm head controls. Scan all layers at the five suffix destinations for 15 previous candidates. Same-layer MLP matching is unavailable.
2. Receiver-conditioned directions. For L19H15, L22H27 and MLP18 on source tokens and L19H11 and MLP19 at the boundary, backpropagate the L23H0 object and color contrasts and QK preference. Compare local VJPs and means of unit development gradients to a J contrast, two-direction subspace, random and natural changes, using projected doses .5/1/1.5, complement and full-norm replay on the first 12 test worlds. Local gradients use the current labels. Development directions average across different concept pairs and may cancel. This is a transfer test, not a concept-specific fit.
3. Factorial binding. Predict donor after either single swap and source after both. Measure interaction before softmax and in output margins. Cross induced Q with changed source K in a 5 x 5 grid. Test natural Q, individual heads, B22 object projection, receiver-gradient contributions and actual upstream patches. The receiver-gradient variant sums selected direct writes at B22. The algebraic bilinear check does not establish causal semantic binding.
4. MLP and cross-position mediation. Restore and replay MLP19–22 individually and jointly at the boundary, intermediate chat tokens, final token, suffix and full prompt. Compare 16/128 MLP19 neurons ranked by J or QK contribution to random channels. Freeze six component-position pairs per pooled/same/future estimator on development and patch each on test. The Omega estimates are averaged readouts applied to individual sites.
5. Opposition. Interpolate normalized L19H11 Query at doses 0/.5/1/1.5 and compare free, clean, induced and zero L20H14 against H0 and H29 controls. Include natural question changes and global head/MLP scans. Interpret L31 separately. A negative QK response is insufficient for adaptive recovery. Require behavioral interaction and replay on matched backgrounds.

### Relay results and paired audit — 2026-12-26

Completed in 20m30s with one model load. Extracted archive relay-9b-20261226T112922Z-results.zip (27 entries, SHA-256 d17eaf253822644798327e9b2a28de02afe6abd716be246a54c9be6d6e8cdfef). Reproduce supplementary statistics with NumPy and pandas via `python scripts/runpod/audit_relay.py results/relay-9b-20261226T112922Z-results`. Gate counts in Q/K/reverse-Q/reverse-K order were 61/61/61/62 of 64 development and 91/90/89/92 of 96 test. All passed. Results condition on four correct clean generations per selected world. Positive shift favors the alternative color in first-token logit margin. Hits use generations. Intervals below are exploratory paired 95% percentile bootstraps across worlds (10,000 draws, seed 975), without multiplicity correction.

1. **Readability and use.** 12,720 logit interventions across eight worlds, two routes and 679 K plus 116 Q sites. Average held-out Spearman correlations of absolute development rankings with absolute native effects for J / direct / write norm / gradient / H0 QK were .068/.067/.090/.201/.146 on K and .161/.186/.234/.251/.241 on Q. At the top 1%, J vs H0 QK mean absolute K effects were .123 vs 1.050. Across 24 worlds the J quartet shifted K-side output by +.23 (0 hits) vs +5.49 (8 hits) for MLP18, L22H27, L17H31 and MLP19. Group composition differs. The Q-side J group produced +7.69 and 16 hits, consistent with L19H11 alone. No general ranking advantage.
2. **Directional tests.** Across 12 worlds the natural / J / receiver-color VJP / local QK / development QK projection shifts were 2.664/.002/.545/1.611/.022 for K MLP18, 1.009/−.005/.285/.807/.021 for K L22H27 and 7.564/.021/.114/3.810/.452 for Q L19H11. Receiver-color minus J was +.543 [.346,.742], +.291 [.182,.405] and +.093 [−.181,.449]. No unit receiver-object or receiver-color projection switched the generated answer. MLP18 receiver-color projection recovered +1.556 of +2.474 mean H0 boundary color readout, while L19H11 gave −2.973 vs +9.353 naturally. A local derivative can fail over finite edits. Removing the local QK projection leaves +.947/+.135/+2.595 respectively. Rescaling MLP18 QK to the full norm yields 12/12 donor hits versus 0/12 naturally. This is steering with known alternatives. Averaging gradients over heterogeneous development contrasts transferred poorly.
3. **Crossed routing.** Reconstruct L23H0/H9/H6 with original V and gate. Natural alternate-question Q alone yields 20/24 donor hits, remapped K alone 19/24, both 24/24 original. Strict four-corner success is 17/24. With L19H11-induced Q these counts are 11,19,22 and 9. Native upstream L19H11 plus four K writers gives 16,8,9 and 0 (both singles worked in seven worlds). Mean joint shifts are +.195 [−.078,.445], +4.036 [3.261,4.873], +7.308 [6.557,8.086]. Output interactions are −16.44 [−17.57,−15.36], −9.33 [−10.40,−8.29], −5.87 [−6.54,−5.19]. Natural H0 boundary object/color changes are +3.04/+13.25 under Q, −.56/+9.79 under K, +3.79/+.33 jointly. The dissociation is consistent with conditional matching. The upstream set is incomplete. For synthetic replay use interaction.jsonl for reconstructed QK (maximum bilinear error below 8e-6). Generic QK and mass fields observe the unmodified attention before output injection. Isolated K edits yield 1/0/0 hits for H0/H9/H6. Triple minus summed individual margins +.50 [−.16,1.14] for K and +.57 [−.19,1.25] for induced Q are compatible with additive accumulation across heads.
4. **Mediation.** L19H11 gives +7.69 and 16/24 switches. Restoring MLP19–22 at the assistant boundary rescues 13/16 with margin attenuation +4.20 [3.41,4.99]. Replaying them alone gives +2.39 and 1 hit. Restoring the triple at boundary / last / all suffix positions rescues 14/16, 1/16 and 16/16. Replay gives 6/24, 0/24 and 11/24 hits. MLP19 J-selected top 16/128 neurons attenuate the effect by +1.21/+1.71 beyond one random control vs +1.43/+1.55 for QK, with 10/16 and 69/128 overlap. All three Omega variants include L19H11 at the boundary. Restoration does not establish sufficient isolated transmission.
5. **Opposition.** Free versus clean-clamped L20H14 donor counts at L19H11 doses 0/.5/1/1.5 are 0/3/16/16 vs 0/10/18/17. At .5, clamp minus free is +.794 [.576,1.018] versus zero minus free −.015 [−.141,.109]. Induced H14 replay on clean gives −.383 [−.514,−.274], interaction −.316 [−.538,−.099]. A natural question change also shows moderation without generation changes. H14 boundary object/color means +.077/+.024 do not demonstrate semantic reversal. L27H2 and L27H7 show negative boundary color responses (−2.98 and −1.94) and require independent causal tests.

Next priorities are branch completion by hybrid swaps, position and concept counterbalancing, finite-step and transferable directional tests, receiver subset and MLP sufficiency, and adaptive compensation controls. Keep L31 separate.

## Flow — five follow-up experiments, 2026-12-26

Launched flow-9b-20261226T121430Z on A40, Qwen3.5-9B, code 73993cc. See RunPod.md section 47. Status at launch only. Independent core worlds 98436–98499 (dev) and 98500–98595 (test). Require 80% fully correct pairs on each of four edges by split. Up to 16/24 all-correct worlds in seed order. The pooled lens uses four fitting texts and an extended vocabulary. Treat per-world margins, generated answers and intermediate scores as distinct endpoints.

1. Complete Q and K branches. Rank L0–22 writes on development by signed projection onto the residual change missing after subtracting fixed writers. Q uses natural alternative-question changes for extra sites and induced L19H11 output for the anchor. K uses remapped facts. Compare adding 0/4/16/64 sites per arm, separately and jointly, with native recomputation versus isolated reconstructed Q/K at the receiver triple. Test strict four-corner behavior, distances, angles and attention distributions.
2. Binding. Cross three questions with all six assignments of subjects to three color facts. Use seeds 99000–99015 paired across base, digits, reversed order, new items, rotated colors, aliases, similar names, tag color and question paraphrase. Gate Q and K changed-answer pairs separately within each family. Take up to six aligned worlds with all 18 generations correct. Compare predictions with the inverse permutation, including non-binary cycles. Condition on behavioral and alignment selection and report coverage.
3. Integrated transport. Five sites, local and eight-midpoint integrated gradients of receiver H0 boundary object/color and QK, semantic projection, random and norm controls. A rank-four SVD weights development directions by object overlap with the evaluated contrast. Compare projection, removal and rescaling on up to 12 test worlds. Numerical integration agreement alone is insufficient evidence of causal sufficiency.
4. Sufficiency. All eight receiver subsets, isolated four corners, restoration, replay and zeroing. Separately mask 25/50/75/90/95/99% of 896 prefill heads on all four real prompts. Zero and length-matched development donor replacement. Causal margin, triple QK sensitivity and J-score change use four development worlds. Circuit ordering starts with fixed candidates and uses completion then causal ranks. Three random orders. QK sensitivity ties are expected at and after L23. Up to eight worlds for this pilot. No MLP removal or decode masking.
5. Compensation. L20H14, L27H2/H7, L30H15, joint groups and layer controls. Clean clamp, zero, induced replay under several doses, opposite and matched random perturbations and an alternative natural question. Check generated behavior alongside downstream object/color scans. Require semantic recovery beyond generic opposition. Analyze L31 separately.

### Flow results and interpretation — 2026-12-26

Run flow-9b-20261226T121430Z completed on A40 in 25m43s, one Qwen3.5-9B load, 22.25 GiB peak allocated. Verified 25 archive entries and SHA-256 218861648d77d345ded66339b69593a4b104b37ca172804e45cf712ffbfe6736. Reproduce with NumPy and pandas via `python scripts/runpod/audit_flow.py results/flow-9b-20261226T121430Z-results`. Core test Q/K/reverse Q/reverse K passed 96/95/93/94 of 96. Conditioning and budgets as above. Intervals are exploratory paired percentile bootstraps (10,000 draws, seed 98500), no multiplicity adjustment. Positive forward shifts favor the alternative color.

1. **Completion.** Natural isolated Q/K yielded 21 and 22 single switches, 24 original double answers, 21/24 strict successes (previously 17/24). Interaction −16.75 [−18.15,−15.31]. With natural K, induced Q achieved 6/24 strict, adding MLP22, MLP19, MLP21 and L22H11 to the L19H11 anchor reached 20/24. With natural Q, K anchor plus 0/4/16/64 extra writers yielded 0/1/3/17 strict. K cosine to natural rose .90 to .99 while change norm rose 13.34 to 25.33 vs natural 27.05. Native strict counts by extra Q rows and K columns (0/4/16/64) were [0,1,7,14], [0,1,13,24], [0,1,12,23], [0,2,10,22]. The exploratory best q4_k64 used five Q and 68 K sites (55 heads and 13 MLPs on K). It gave 24/24 native vs 18/24 isolated. Native joint margin shift remained +4.14 [3.48,4.82] vs natural +.33 [.02,.66]. Freeze before replication. Large donor patches may recruit parallel paths. No minimality claim.
2. **Binding.** Alias Q failed 228/288, so excluded. Eight families, six qualified panels each, just 11 unique seeds. Correct isolated generations 741/864, including 461/576 changed answers, 144/192 changed answers on three-cycles, 20/48 perfect panels. Base/digits/order/items/colors/similar/relation/question scored 97/98/75/97/105/93/78/98 of 108. Family selection differs. At the assistant boundary, comparing delta J for candidate 1 vs 2 on nonzero indices, H0 object contrast tracks question identity 95.5% vs color slot 47.6%. Color contrast tracks slot 97.4% vs identity 52.6%. Mean within-seed identity minus slot accuracy differences +.478 [.441,.517] and −.421 [−.496,−.332]. On 192 cases where both indices changed and disagreed, three-way argmax over delta scores jointly recovered object and color 175/192 for H0, 105 H9 and 93 H6. H0 attention identified the slot 179/192. H0 joint readout succeeded even in 21/30 generation failures. Scores are restricted to scene candidates and the synthetic edit. Test object decoding against attention plus source identities, direct readouts and randomized controls.
3. **Integrated transport.** L19H11 color endpoint MAE fell 9.435 to .152, QK 3.111 to .014. Independent check via projection on 12 worlds: natural +7.74 (9 switches), sender J −.01 (0), local/integrated color +.02/+2.99 (0/3), local/integrated QK +2.55/+6.32 (2/7). Paired gains +2.96 [1.50,4.58] and +3.77 [2.77,4.76]. H0 color response −.97 to +5.43 for color projections vs +8.56 naturally. Removing integrated QK left +.76 and no switches. Dev rank-four color/QK gave +2.68/+3.80. K MLP18 integrated color +.84 vs +.45 local, QK +1.83 vs +1.68. L22H27 QK about +.48 for both. Integral completeness does not imply transferable causal coding.
4. **Subsets and masking.** H0/H9/H6 strict counts alone 2/1/0, H0+H9 9, H0+H6 4, H9+H6 2, triple 21. Triple restoration rescued 16/17 induced switches. Zeroing it on clean preserved 23/24. Causal ranking with 50% donor replacement preserved 32/32 generations and all eight panels vs 25/32 and three panels for zeroing. At 75% replacement 18/32 and two panels vs 0/32 zero. Circuit ranking at 25% gave 32/32 resample and 30/32 zero, at 50% only 4/32 and 0/32. J at 25% resample gave 16/32 vs random 14/13/16. One development donor per length, prefill only. QK rankings have structural ties downstream.
5. **Opposition.** Full clean clamp minus free +.712 [.539,.913] L20H14, +.420 [.362,.481] L27H2, +.154 [.103,.205] L27H7 and +.023 [−.009,.058] L30H15. Half dose H14 now 3 to 3 hits despite +.566 margin. H2/H7 boundary color −3.07/−1.70. Joint clamp +.562 [.487,.643] and 17 to 19 switches, replay on clean −.52. Final-position L30H21 color response +6.71 to +7.30 with clamp, −.60 replay. Natural reverse clamp −1.14 in reverse orientation also favors the new correct color. Consistent with semantic opposition, adaptive error detection remains unresolved.

Next: prospectively replicate q4_k64 and dissociation with fresh balanced scenes, matched alternative readouts, necessity and bypass tests, transported gradient subspaces and correct versus incorrect signal controls.

## Prospective series — 2026-12-26

Launched prospective-9b-20261226T144308Z, code b012b09 on A40, one Qwen3.5-9B session. See RunPod.md section 48. Protocol only. No outcomes inferred at launch.

1. Freeze both Flow orders from flow-9b-20261226T121430Z in prospective.json. Primary native q4_k64 strict four-corner success on first 96 all-correct test scenes from 112000–112191. Gate each edge at 80% separately on dev and test. Compare q0_k0, q4_k16, natural and isolated combinations, margin and attention recovery. Controls use natural Q donors, write norm, gradient, native causal ranking from four dev worlds, three random and three layer/type matched groups. Same-layer MLP matches necessarily reuse the MLP.
2. Paired natural questions, 3–5 objects, five families, 24 dev and 40 test seeds per size shared across styles. Report gates and alignment coverage. Compare raw and change scores for J, direct unembedding, attention on color positions with/without source labels, restricted OV, shifted coordinates, permuted labels and dev ridge probes. Use 256 candidates and restricted panels separately. Shared colors test identity with fixed answer. Group inference by seed. No synthetic permutation in this panel.
3. First 32 core tests. Interchange L23H0 boundary projections along object, color, mutually residualized, random and natural joint changes at projected and full norm. Separately intervene on L19H11 via integrated receiver and dev rank-four directions. Assess independent downstream object/color trajectories and generations.
4. Block L23 triple throughout prefill. Select six later L24–30 components by correct-color response on dev. Test restore/replay, single and combined ablation against random sites. Compare isolated and leave-one-out Q/K/V reconstructions, residual bypass and clean global scans. Generic attention fields precede synthetic output injection.
5. Compare normalized L19H11 queries A/B and equal signed displacements on both natural contexts. Clamp H14, H2, H7 individually, jointly and with control heads. Analyze sign-aligned margins, generation and downstream scans. Equal intervention norm does not guarantee equal induced corruption.

### Prospective results — 2026-12-26

Completed in 40m33s on one A40 session. Verified archive SHA-256 8406b7384ee8ecedd5a22c696ab76295295d6962b56952b46a6bd1e18a9f8768. Reproduce with NumPy and pandas via `python scripts/runpod/audit_prospective.py results/prospective-9b-20261226T144308Z`. Paired percentile intervals use 10,000 world resamples, seed 112000, exploratory without multiple-testing adjustment. Core test gates 191/190/187/188 of 192 in Q/K/reverse-Q/reverse-K order.

1. Primary native q4_k64 gave 92/96 Q switches, 92 K switches, 92 double restorations and 86 strict successes (89.6%, CI 83.3–94.8%). Native q0_k0 and q4_k16 gave 6 and 46 strict. Natural isolated Q/K gave 77 and isolated q4_k64 gave 66. Joint shifts +3.30 native vs +.10 natural. Write norm tied at 86 (paired difference CI −3.1 to +3.1 percentage points), sharing 4/5 Q and 46/68 K sites. Causal 75, gradient 3, random 0/0/0, matched 0/1/1. Control Q donors and selection budgets differ. No general ranking advantage.
2. Seven of 15 families passed both gates, none at five items. 482 test prompts across 80 unique seeds. Restricted object/color accuracy: raw J 94.6/89.2%, direct 94.8/91.1%, source-labelled attention 96.3/96.3%, restricted OV 40.2/96.9%, ridge 93.8/72.0%. Shared-color object J 93%. With 256 labels J 32.4/52.9%, direct 27.8/58.3%, ridge 82.6/61.6%. Equal-weight seed J minus direct differences +4.5 [2.0,7.2] and −4.9 [−7.1,−3.1] points. Heldout style contributes probe training examples. Two queried objects per scene. Attention uses annotated source positions.
3. On 32 worlds, norm-matched L23H0 object-only vs random changed final-position L30H21 object +.958 [.797,1.130], color −.005 [−.238,.237], margin −.039 [−.096,.014]. Color-only changed object −.135 [−.353,.085], color +4.401 [3.314,5.568], margin +3.445 [2.991,3.960]. Donor hits 0 vs 7. Unscaled color-only +1.78 vs full H0 +2.14. L19H11 integrated QK +5.69 (18 hits), color +2.85 (6), dev QK +2.62 (7). Downstream selectivity supports distinct effects but both sites use related lens axes. Object use in a second task remains open.
4. Clean 32/32, L23 triple blocked 31, six selected alone 32, jointly 22 vs random joint 31. Interaction +2.367 [2.058,2.675] vs random −.011. Restoring selected clean outputs during block gave 25/32. Selected L27H4/H2/H7/H11/H10 and MLP24. Control lacks matched MLP. Q/K/V alone +7.88/+6.94/+.01, joint −.12. Evidence of conditional dependence, no complete alternative circuit established.
5. Clamping L20H14/L27H2/H7 increased wrong-color margin +1.079 [.906,1.286] and +1.216 [.996,1.508] on opposite swaps. Matched outward moves yielded +.060 and +.059 but much smaller receiver responses. Control group amplified corruption when free (clamp effects −1.228 and −1.077). Swap and corresponding signed displacement duplicate each other. Adaptive error detection remains unresolved.

Next prioritize independent object-report and color-report interchange on identical facts, source-labelled attention controls, overlapping versus exclusive write-norm sites, factorial backup tests with matched MLPs and receiver-response-matched corruption.

## Selectivity — 2026-12-27

Launched selectivity-9b-20261227T084140Z on A40, code 0f3b083. See RunPod.md section 49. Protocol only. One Qwen3.5-9B session. Require 80% fully correct generated pairs by task on both splits. Color required. Prioritize common all-correct seeds across eligible locker tasks. New locker seeds 129968–129999 dev and 130000–130079 test. Use up to 48 aligned test pairs per task.

1. Same facts, questions about object, color and locker. Compare fixed L23H0 and independently ranked head via pooled J, direct, dev ridge, class means, natural and three random directions. Raw and residualized projections and full norm edits. Track generated answers, first-token margin and downstream readouts. Probe examples pooled per site. Exclude unseen labels for probe-specific sensitivity.
2. Decompose L23H0 at the assistant boundary over all token contributions with fixed gate. Test group value removal, renormalized attention exclusion, gate swap and ungated output.
3. First 32 color pairs. L19H11 normalized query interpolation/extrapolation at steps of 1/16 up to 3 for swap, reinforcement, third question, irrelevant fact and random. Target signed H0 color response with tolerance .25 at magnitudes 1/2/4/6/8. Add direct signed receiver injections. Compare clean clamps of L20H14 and L27H2/H7 and their joint clamp. Third and random effects scored on original color contrast. Natural mode transplants the alternate query.
4. First 16 color pairs. All subsets of L27H4/H2/H7/H11/H10 and MLP24 vs random L27 heads with same MLP. Common suffix positions. Zero and resample on both backgrounds, restore on blocked and replay on intact. One dev donor.
5. Independently rank pre-L31 heads at assistant boundary by absolute intermediate and answer J contrasts. For up to 24 scenes per eligible task test individual and nested groups, integrated transfer to a later head and exploratory restoration of opposing components. Capital and animal-leg tasks reuse chain_data. Estimates describe sampled heads, no claim of global minimality. Opposing sites here selected per example.

### Selectivity results — 2026-12-27

Completed in 45m27s. ZIP verified locally (21 entries, SHA-256 7fb2c8ff2018e3096e8a6f558bc4c0755316c9f45372f1377775036baa5dafaa). Reproduce via `python scripts/runpod/audit_selectivity.py results/selectivity-9b-20261227T084140Z` with pandas and NumPy. Test gates color/object/locker 73/79/80 of 80, capital/legs 38/39 of 40. All passed. Exploratory 95% intervals are paired world percentile bootstraps with 10,000 draws, seed 130000, no multiplicity correction.

1. L23H0 ranked first independently for each locker question (fixed and discovered coincide). On the same 48 worlds, matched residualized J directions in color/object/locker order shifted the corresponding first-token margin +3.77/+1.22/+3.53, with off-target means 0 to +.08. Each diagonal was positive on all 48. Against direct, paired gains +.143 [.103,.184], +.232 [.195,.272], +.551 [.430,.673]. Direct and mean directions also showed selectivity. Natural-scale J projections +2.11/+.69/+2.70. Only four donor generations for matched color and none for object/locker. Direction sign and scale depend on the donor. On color questions the object edit moved L30H21 object/color +.91/+.04 and color edit −.07/+4.23. L30H21 locker response was near zero even for a locker edit.
2. L23H0 boundary decomposition on 48 worlds: color tokens 45.4% attention and −5.385 color contrast, item after contains 7.4% and −.884 object contrast. Nine fact periods (ID 13) carried 35.5%, including 31.1% at three content sentence endings. These periods contributed only about −.264 object contrast. Hypothesis for position-specific controls. Maximum relative reconstruction error across triple/suffix 1.63%. Removing color values or excluding their positions shifted margin +.30/+.25. Every tested source edit preserved all answers.
3. Calibration limitation: actual swap contrasts within .25 on 29/59 selected edits and reinforcement 0/3. No matched upstream test of error detection. Direct H0 injections at +8/−8 achieved +7.99/−8.02. Joint clamp changed margin +.122/−.045, consistent with attenuation in both directions. Natural query transplant gave +8.36 receiver score and +6.86 margin vs +1.20 margin for direct +8. Clamping L20H14 cannot mediate a later direct edit.
4. On 16 worlds intact, L23 block and backup six alone each retained 16 correct. Double zero retained 11 vs 16 matched. Interaction +2.036 [1.545,2.531] vs −.136 [−.325,.077]. L27H4 alone interacted +1.802 [1.274,2.319] vs +.208 [−.521,1.024] for remaining five. H4 mean marginal effect across masks +1.597 zero and +1.916 resample. H2/H7 joint zero interaction −.013 but restoring them after block added +.650. H4 is a conditional backup candidate. Masks are repeated observations of 16 worlds.
5. Top 16 boundary patches on 24 pairs each gave color/object/locker/capital/legs switches 18/2/16/0/12. Factual rank leaders L29H23 and L30H15. Integrated L22H15 to L30H15 on legs +.77 vs +1.09 full and +.18 after removal. No integrated single-site switches. Capital +7.97 margin without donor generation. First-token margins, prompt lengths, task difficulty and head ordering preclude a direct sparsity comparison.

Next: independently test H4 conditional rescue, fix calibration and split clamps by causal order, intervene on punctuation positions, and validate signed semantic directions without test donor activations. Compare factual and prompt circuits at matched baseline margins.

## Prior work note on boundary tokens

The high attention mass at fact-ending periods in Selectivity is a model/task observation of a known phenomenon. Do not claim discovery of punctuation attention. In the local QK collection, Query-Key Score Reasoning for Hypothesis Selection and Verification (p. 2) motivates punctuation or line endings as premise and response anchors for QK measurements. Query–Key Ensembles for Reasoning Verification (p. 20, position sweep) reports identical extracted QK measurements for EOL and terminal punctuation in its four settings and deduplicates these views. This does not imply equivalence for arbitrary tokenizations. The [attention sink literature](https://openreview.net/pdf/2171583f757f2e32af66490da59d553613756c5b.pdf) also discusses prompt-dependent punctuation sinks. Distinguish pre-softmax query-key alignment, normalized attention mass, signed gated Value contribution and causal necessity. A separate punctuation experiment is outside this run.

## Steering — 2026-12-27

Launched steering-9b-20261227T095139Z on A40 with one Qwen3.5-9B load, code f1ed016. Protocol only. RunPod.md section 50. Fresh base dev seeds 149952–149999, base test 150000–150159, novel test 151000–151047. Require 80% correct generated pairs by family/task/split. Intersect aligned all-correct worlds across questions for steering. The novel condition combines new items and one extra irrelevant fact chain. It cannot separate those two changes.

1. At L23H0 set sign by target minus source labels and scale by median dev paired change norm across the three tasks. Doses .25/.5/1/2. Compare J, direct, ridge, class means, three random axes, full donor and donor projections on up to 48 base and 24 novel worlds. Novel objects have no supervised class estimates. Donor-free refers to edit construction. Paired prompts still determine eligibility and reference outcomes.
2. Freeze per-task pre-L31 boundary head order on development. Up to 32 base and 12 novel worlds. Top 1/2/4/8/16/32, each vs total budgets at .5 and 1, signed J and direct axes, random and natural controls. Compare task-specific margins, off-target shifts and actual generated answers. Energy refers to native head coordinates before output projection.
3. Replicate suffix L23H0/H9/H6 block by L27H4 zeroing on up to 96 qualified base color worlds, with five L27 controls. Reconstruct H4 and recombine all four attention factors on both backgrounds. Record source contributions, attention and gate norms. First 16 worlds screen other L23 and L24–26 head and MLP suffix changes by restoration and replay. A changed H4 response motivates further mediation tests.

### Steering results — 2026-12-27

Completed 10:38:54 UTC in about 47 min, one model load. Verified ZIP SHA-256 7ea1a9106491c8f457469d9eaf428577bda9242162e9607b3ff3d72f5a5650f1. Reproduce with pandas and NumPy via `python scripts/runpod/audit_steering.py results/steering-9b-20261227T095139Z`. All gates passed, base test color/object/locker 158/159/160 of 160, novel 46/48/48 of 48. All clean batch controls passed (13,248 single, 22,968 multi, 4,224 backup, 3,616 upstream rows). Exploratory paired world bootstrap 95% intervals, 10,000 resamples, seed 150000, no multiplicity correction. Positive shift favors target over source in first-token logits.

1. L23H0 ranked first on all three questions. At dose 1 (norm 11.451), matched J edits shifted color/object/locker by +3.685/+1.197/+3.676 on 48 base worlds and +4.248/+1.633/+3.216 on 24 novel worlds. All matched changes positive. Mean mismatched shifts on base +.01 to +.08. Gains over direct on base +.140 [.101,.179], +.222 [.183,.261], +.544 [.427,.667]. Mean directions competitive, ridge weak. At dose 2 color target generations 28/48 J vs 27/48 direct, 13/24 each on novel. Base object 0 and locker 1 for J. This tests control given target labels, not inference of a hidden reasoning chain.
2. Base J target generations at k=1/2/4/8/16/32, dose 1, n=32. Each budget color 4/15/17/27/26/26, object 0/0/0/6/18/13, locker 0/4/8/6/2/0. Total budget color 4/7/3/13/16/19, object all zero, locker 0/0/4/8/6/6. At k=8 each, color J 27 vs direct 26, natural 17 and random 0. Both mismatched J edits preserved 32/32 answers. On novel color J 8/12 at k=8 each. Novel object only 3/12 at k=16 each, with 6 source answers and 3 other outputs. Natural locker 24/32 at k=32 vs J each 0. Group sizes highlighted post hoc. Energy is measured before output projection. Fixing downstream activations to clean plus edit can suppress earlier changes. No minimality or head selection advantage established.
3. Color correct out of 96: clean 96, H4 zero 96, L23 triple zero 93, both 77 (18 newly wrong, 2 recovered vs triple). H4 zeroing changes margin by −.22 clean and +1.65 after block. Interaction +1.874 [1.609,2.138], positive 85/96, five control means −.102 to +.071. Max relative reconstruction error 1.64%. Restoring clean H4 factors after block changes margin by Q +.560, K +.001, V approximately zero, gate +.437, Q+gate +.957 [.807,1.112], all +.973 [.824,1.128]. All restored gives 91/96 correct. Reverse full transfer on clean −.314. Conditional protection includes pre-existing contributions. Evidence for adaptive routing and gating at margin level is stronger than at generation level. Negligible effects of changing V do not imply V is dispensable. In 16 upstream worlds L26H17 gives the largest absolute mean H4 boundary color score change in both directions (−.611 replay, +.886 restore). MLP26 restoration has largest absolute mean margin change (−.277). Screen only, no established path.

## Circuit audit — 2026-12-27

Launched circuit_audit-9b-20261227T105542Z, code 135bb3f, one Qwen3.5-9B process. Protocol and monitoring in RunPod.md section 51. No results claimed here. Paired generated-answer gate of 80% by relation and split. Locker development 159976–159999, test 160000–160095. Reuse the legs benchmark for a factual comparison. Do not treat those prompts as independent replication. Analyze at world level, keeping the two mappings together.

1. Select the strongest absolute object contrast per layer and global top eight from all 896 heads on development. For 32 jointly solved scenes reverse the first two object-to-color bindings without changing the queried names or locker contents. At the chat boundary compare pooled J object edits, object edits orthogonalized against all six color rows, direct, random, color and full paired activations. Fixed norm from L23H0 development. Require movement toward the context-specific alternative in both mappings. Track downstream semantic responses. A color shift alone cannot establish serial reasoning.
3. On 64 original scenes replay or restore L26H17, MLP25, MLP26 and comparison sites L26H0 and MLP24 between clean and L23H0/H9/H6-zeroed suffixes. Prefix 0 means replay on clean, 1 restoration on blocked. Clamp H4 output, Q, gate or both to the corresponding background. Test attenuation of the upstream effect versus its background with and without clamps.
4. On the same scenes erase the signed source-target projection for color, object or locker from each triple head at every suffix position. Compare per-token norm-matched random changes, color reinforcement (−1), reversal pressure (+1) and full zeroing. Contrast free H4 with clean H4 clamp and zero H4. Separate adaptive response from constitutive support. Random controls match native head norms, not baseline damage.
5. Rank by summed absolute intermediate and answer contrasts across development pairs. Compare J masks with one within-layer shuffle at k=4/8/16/32/64/128/256/512, retaining or removing each set. Cross whole prefill vs boundary-to-end and zero vs task-specific development mean over tokens. Freeze original ranking for paraphrases, rank legs separately. The sparse panels measure conditional head dependence with intact MLPs. Neither global minimality nor equal difficulty across domains is assumed.

### Circuit audit results — 2026-12-27

Completed 11:38:34 UTC after about 43 minutes. Verified local ZIP SHA-256 bbd9d3581d26533d56d5bd7bfe7fb16dd371b78973df837b3db8eb25af34a19a. Reproduce with NumPy and pandas via `python scripts/runpod/audit_circuit.py results/circuit_audit-9b-20261227T105542Z`. Generated-pair test gates original/remapped/paraphrase 93/93/94 of 96, legs 39/40. Transfer 14,592 rows, mediation and damage each 3,840, factors 1,408, sparse 9,216. All non-sparse generation controls passed. Positive margin shifts favor the alternative. Exploratory intervals use paired world bootstrap (10,000 draws, seed 160000), averaging mappings within world, no multiplicity adjustment. Panels reuse some worlds. H4 scores below are measured at the first suffix position. Maximum relative reconstruction error 1.98%.

1. Transfer. Among 37 single sites and one top-eight group, no J object or color-orthogonalized object edit produced the alternative color under both mappings of the same world. Across 64 prompts the group hit 0 for either object edit, 33 for explicit color steering and 12 for full paired head replacement. This group was selected by object contrast and includes two L31 heads, so results are not a repeat of the previous color-selected group. At L23H0, J object minus random moved the later L30H21 object score +.891 [.733,1.051], color score +.033 [−.114,.200] and output margin +.019 [−.017,.060]. The object score effect survived color orthogonalization (+.884). Direct also moves the object readout. This supports indirect object signal transmission without establishing serial object-to-color computation or a direct edge. Exploratory L12H10 and L11H14 margin gains over random +1.586 and +1.338 warrant tests with an unrelated third object and site-specific doses. L0H18 J +2.64 versus random +2.57 illustrates nonspecific damage.
3. Mediation. Subtract the corresponding background from each replay or restoration effect. L26H17 replay into clean shifted H4 color −.477 and margin +.081. Clamping H4 to clean increased the latter by +.084 [.047,.123]. Restoring L26H17 on blocked shifted H4 color +.697 and margin −.107. Clamping H4 to blocked changed this by −.112 [−.160,−.066]. Query and gate together gave +.078 and −.103. H4 opposes part of this perturbation. MLP25 showed weaker similar interactions (+.027/−.056). MLP26 restoration changed margin −.214 with clamp interaction −.001. MLP24 restoration showed opposite interaction +.096. These are intervention-dependent paths with other routes still active.
4. Damage. Correct out of 64 free / clean H4 clamp / H4 off were 64/64/62 clean, 63/59/53 triple zero, 64/61/56 color erase. Background-adjusted clamp minus free +.792 [.623,.971] for triple zero and +.426 [.364,.491] for color erase. Color erase changed H4 toward source in 64/64 (mean −1.772), reinforcement toward alternative in 63/64 (+1.247). Reinforcement clamp interaction −.283 [−.359,−.216]. Query plus gate gave +.424 and −.282. Random color-norm control −.002, object erase −.007 and locker erase +.007. This supports signed attenuation. Controls match intervention norm or remove a different projection but do not match downstream damage. The evidence does not establish error detection, deliberate repair or an exclusively color-specific mechanism.
5. Sparsity. All 120 failed batch controls came from original world 160012. Exclude this world in both locker templates for paired analysis. Removing 32 ranked heads by whole-prefill mean replacement left original 2/23 and paraphrase 1/23 correct versus within-layer shuffle 19/23 and 20/23. Unfiltered 3/24 and 2/24 versus 20/24 and 21/24. Legs 22/24 vs 24/24, but source labels were 19 twos and 5 sixes. Removing 128 left 11/24 vs 24/24 for legs. Only one shuffle. All retain-only masks failed, even 512/896. This budget keeps zero heads in L0–6 for lockers and L0–5 for legs. About 40% of retained-only outputs contained a think tag. Raw generation failure includes format breakdown. This design cannot estimate minimal circuit size or establish relative sparsity between domains.

Next tests should distinguish attenuation from error correction with matched margin changes, test early object candidates against third-object distractors and preserve early layers with multiple layer-matched masks, balanced factual sources and independent format controls.

## Signed response — 2026-12-27

Launched signed_response-9b-20261227T121601Z on A40 at code 928f699. One Qwen3.5-9B process. Protocol only. RunPod.md section 52. Locker development seeds 179976–179999, test 180000–180095. Each three-item scene has two alternative queries and a cyclic color remapping. The source query repeats within a mapping. Use paired worlds as sampling units. Require 80% generated-pair accuracy for original alternative 1 development and all four test conditions. Select up to 20 original development, 64 original test and 32 jointly solved edge worlds. Panels overlap.

1. Sweep signed color perturbations at −2, −1.5, −1, −.5, −.25, 0, .25, .5, 1, 1.5 and 2 across L23H0/H9/H6 individually and jointly. Per suffix token the unit is the absolute clean projection onto the unit alternative-minus-source color direction. Positive doses favor the alternative. Compare free versus clean-clamped H4, semantic responses in L23, MLP24–26, L26H17, L27H4 and L30H21, H4 query/gate norms and generation. Estimate local gain only when the sender contrast changes measurably.
2. With H4 clamped target +2 alternative margin units on development. Compare color, object and random directions on the triple, natural paired differences and color edits at L23H1/H2/H3. Object and random use color projection magnitudes. Freeze the first interpolated upward crossing or nearest grid point. On test report actual primary damage, count within ±0.5, and paired overlap with color. Avoid interpreting unequal realized damage as selectivity. Extreme grid doses may be off distribution.
3. Scale each sender by its median paired development change norm at the boundary. Use ±.25 central differences for L11H14 and L12H10 object, L23H0 object and color, and L26H17 color. Screen downstream heads and MLPs at boundary and final prompt position. Select maximal absolute mean signed response per concept on development and add prespecified L23H0 when downstream, L27H4 and L30H21. Test all four contrasts with free receiver, clean receiver clamp and adjacent component control. Compare signed responses, margin attenuation and target generations. These are local sensitivity and mediation tests. Neither clamp nor readout proves a direct edge.

### Signed response results — 2026-12-27

Completed 12:47:15 UTC in about 31 minutes, code 928f699. Verified local ZIP SHA-256 f303ddae6b2df322b8fe85455bf8da627076a07994aa8d3b9211575f99346f6b. Reproduce via `python scripts/runpod/audit_signed_response.py results/signed_response-9b-20261227T121601Z --plot` with NumPy, pandas and optional Matplotlib. All 5,632 curve, 5,504 matching and 13,056 edge rows passed their batch controls. Test gates 94/93/91/90 of 96, respectively. Intervals below are exploratory 95% paired world percentiles, 10,000 draws, seed 180000, no multiple-testing correction. Positive margin favors the alternative. Clamp effects subtract the corresponding zero-dose change. H4 scores refer to the boundary unless specified.

1. Triple L23 color sweep, 64 worlds. H4 boundary color change decreased strictly across all 11 doses in 61 worlds. At −1 and +1 it was +1.260 and −1.928. The clamp-minus-free margin response was −.319 [−.376,−.262] and +.550 [.477,.627]. Across nonzero doses H4 attenuated 11.4–13.7% of the mean clamped change (ratio of means, not a universal gain). At +1.5, 29/64 alternative answers free vs 46/64 clamped, 17 discordant pairs all in one direction, difference 26.6 percentage points [17.2,37.5]. At +2 it was 58 vs 61. The behavioral threshold differs from the smooth internal response. Local H4 change divided by sender change near zero, ratios of means at ±.25, was −.113/−.069/−.229 for H0/H9/H6 and −.125 for the summed triple. Scores across sites have different scales.
2. Primary test damage / attenuation for color, natural, other L23 heads, object and random respectively: 1.936/.247, 1.979/.182, 1.923/.092, .754/−.028 and .240/.004. Object and random reached the dose cap 8 without hitting the target on development. Within [1.5,2.5] on both color and comparator, overlap with natural/other/object/random was 22/13/5/2. Color minus other protection +.184 [.107,.257] on 13 matched worlds, color minus natural +.045 [approximately 0,.089] on 22. This suggests dependence on sender identity, with insufficient overlap for a semantic vs generic claim. Matching subsets are secondary and selected on measured damage.
3. Edges, 32 worlds with four contrasts averaged per world. Values are central differences per unit of site-specific dose. L23H0 color to H4 boundary, L30H21 final, L31H14 final yielded color responses −2.049/+1.376/+3.182 and margin slope changes after receiver clamp +.209/−.114/−.559. Clamp vs neighboring control +.209 [.147,.280], −.120 [−.166,−.079], −.603 [−.776,−.457]. All four contrasts agreed in mean sign. L31H14 was selected on development and is a late readout candidate. H4 and L30H21 were prespecified for this sender. Post hoc, clamping H4 increased the L30H21 color response by .654 [.406,.946] vs free and .635 [.396,.916] vs control. For L26H17 color, H4 was discovered on development, response −.302, clamp vs control margin +.024 [−.008,.056], L30H21 color response difference +.078 [.048,.111]. These dependencies allow intervening paths.
4. L23H0 object to L30H21 object +.789 [.642,.988], to L31H14 object +1.460 [1.272,1.658], margin −.008 [−.050,.028]. Early L11H14/L12H10 object margin slopes +.015 and −.061 both include zero. Development scales 1.516 and .901 vs the previous common 10.037. No generated changes anywhere in the local edge scan. Target-minus-source readouts cannot distinguish target gain from loss of the source. No evidence yet for serial object-to-color computation.

Priorities: factorial H4 by L30H21 clamping with L31H14 readout, signed target vs third-object measurements at multiple positions, and independent development calibration of non-color controls with adequate damage overlap.

### Review replication | protocol

Run review_pair-9b-20270102T051936Z started on A40, code 4d7717b. See RunPod.md section 53. Use 320 fresh worlds (190000 to 190319), two paired question wordings, original four-text pooled steering, the fixed L23 triple and the L27H4 response. Compare the previous +1.5 generation contrast, signed margin attenuation and Query/gate controls. Independently audit positional convergence against exact derivatives on the fitting corpus. The positional estimator does not determine the pooled intervention. No new finding until the run and controls are assessed.

### Review replication | results

The first run stopped before intervention data because the context lacked the vocabulary. Fixed and restarted as review_pair-9b-20270102T052632Z on A40, f984f5a. One successful load. ZIP SHA-256 c9e986b4881d9f17be9dce6c967cf49e7e33f6caa196aa83531fd67682059d57. All 33,912 intervention records were stable on the unedited batch control.

1. Both templates passed 314/320 pairs each, 313 shared worlds. Alternative generations at +1.5 (original/reworded) were 122/130 free, 220/221 fixed H4, 115/125 random clamp, 184/187 Q, 173/171 gate, 219/220 Q + gate. Fixed minus free +31.2 [26.1,36.3] and +29.0 [24.2,33.8] percentage points, 4,000 paired scene bootstrap resamples. All 98 and 91 discordances favored protection. Difference between effects on the 313 common worlds +2.24 pp [−1.60,6.07] (10,000 paired bootstrap samples). No equivalence claim. Joint Q + gate and full H4 differed on alternative hits for 7 and 3 scenes. Fixed minus free margin shifts +0.845/+0.861 versus joint +0.870/+0.875. Mean attenuation ranged 11.3–12.5% and 11.8–13.0% over eight nonzero doses. H4 boundary response decreased strictly in 306 and 309 scenes. Supports counteraction, still compatible with a fixed counterweight.
2. Matched 32-position reference (each text positions 16–47) versus nested randomized Hadamard, 32 post-mixer layers and two contrasts. For 16 probes median relative errors (%) at 4/16/64/256/1000 texts were 3.823/2.039/1.251/.603/.280 same and 4.040/2.205/1.512/.719/.334 future. At 1000 texts and 16 probes p90 1.807/1.398%, mean Spearman .99998/.99999, mean top-20 overlap 1/.975 by projected head norm. Full 32 probes retained .025/.061% median discrepancy in finite precision. The 3543 s includes reference, probes and behavioral tests. No separate timing by budget. One randomized sequence per text. These estimates characterize projection approximation, not population error or causal rank. On 32 red/blue originals the exact L23H0 edits never changed generation across the checkpoints, so identical generations are uninformative. Repeat near the switching threshold.

### Three review tests | protocol

Launched review_circuit-9b-20270102T073815Z on A40, 5e877ab. One Qwen3.5-9B load, pooled four-text fit. Original wording only. Fresh 32 development and 320 test worlds starting at 199968 and 200000. Both splits must pass 80% correct generated pairs. First 256 jointly solved test pairs. Identical sites across experiments. RunPod.md section 54.

1. Mediation. At zero and ±1.5 edit L23H0/H9/H6 on the suffix. Clamp B=L27H4 on the suffix and C=L30H21 at the final input separately or together. P=L27H5 and Q=L30H22 are neighboring controls. Primary interaction at +1.5 is (B − free) − (BC − C) in mean margin shift adjusted to each mode at zero. Compare with (BQ − Q) − (BC − C). Also measure L31H14, generation and negative dose. This tests functional dependence, not a direct edge or an additive mediated fraction.
2. Specificity. At L23H0 boundary use the median development activation distance as unit. Compare J object, direct object, paired activation difference, random, J color and third-object axes at −0.25, +0.25 and +1. Primary readout is target minus third at L30H21 final versus random, with separate source and third scores, direct readout and local slopes. Secondary challenge uses frozen development doses targeting +2 logits with B fixed. Check achieved damage across color, natural, random, object and other heads. A nearest grid point need not achieve the target.
3. Dense. 1.00 to 2.00 by 0.05 plus zero, free, B fixed and random layer-27 head fixed. Compare at prespecified 1.5 and report first sampled dose reaching 50%. Eight generation batches per world across all journals, each with an unedited control. Use the scene as the resampling unit.

Protocol correction before inference. The first run was interrupted during interventions because single-row reference activations and varying batch sizes left nonzero clamped readout differences (up to 0.734 at L30H21 in the first eight worlds). Exclude all pilot observations. Relaunched review_circuit-9b-20270102T074620Z on cba90e8 with 25 rows per prefill, including an untouched last row. Apply sender deltas to the contemporaneous clean write and restore receivers from the same batch. Seven generation batches per world. Same seeds and hypotheses. The pilot shares stimuli with this run and is not an independent sample.

### Three review tests | matched results

Run review_circuit-9b-20270102T074620Z, cba90e8, SHA-256 7e4b5064847ddee4a2918d5a905741c98b245d85ac2283769003b5bf9663771c. Gate 32/32 development and 310/320 test, first 256 solved. All 30,976 batch controls stable. Zero-dose margin shifts and both clamped response errors were zero. Intervals below are pointwise paired scene bootstraps (4,000 resamples). The interrupted pilot overlaps and is excluded.

1. At +1.5, fixing B added .8481 logits free, .7389 with C fixed, .8494 with Q fixed. Interaction .1092 [.0859,.1359], 12.9% [10.5,15.2] of the mean B effect. Versus Q .1105 [.0874,.1370], control P interaction −.0015 [−.0115,.0079]. At −1.5 interaction −.0416 [−.0560,−.0289]. At +1.5 the interaction for alternative generation was .39 pp [−4.30,5.47] and for L31H14 color −.0054 [−.0137,.0033]. Evidence for a limited functional interaction on the margin. No unique serial pathway established.
2. L23H0 object edit vs matched random at unit dose changed L30H21 original −.4503 [−.5201,−.3873], target +.4674 [.3995,.5415], third +.0109 [−.0139,.0363]. Both intended signs in 218/256. Target minus third +.4565 [.3885,.5312], local slope +.3665 [.3140,.4203], direct readout +.4556. Steering third instead gave −.5648. Direct steering +.4405 and activation +.0404. J minus direct .0160 [.0027,.0293], exploratory and small. Margin vs random +.0384 [.0128,.0648], no target answer in either condition. Challenge fixed damage / attenuation was 2.049/.253 color, 1.880/.158 natural, 2.335/.086 other, .694/−.069 object, .241/.002 random. Last two reached the dose cap and failed matching. Exclusive semantic compensation remains unresolved.
3. First ≥50% alternative generation at 1.40 fixed vs 1.60 free and control. At 1.50, 159/256 fixed vs 97 free vs 99 control, +24.22 pp [19.14,29.69], 62 discordances all protective. Same hits as mediation. Use current numbers only with current plots. Earlier pooled wording estimates use different worlds and reference batches.

### Transfer and distributed mediation | protocol, 2027-01-02

Run review_transfer-9b-20270102T103308Z, code 81fd26c. New worlds 209960–209999 for development and 210000–210159 for test. Require 80% jointly correct generated pairs per split and vocabulary. First 128 solved real test worlds and their jointly solved nonce counterparts. Use paired world estimates, report batch-clean eligibility separately. Four fitting texts.

1. Replace all three objects with labels drawn from 12 invented names while preserving assignments and order. Test both directions at L23H0 on the chat boundary with a common development median norm. Compare L30H21 source, target and third scores relative to equal-norm random edits. Direct, activation, color and third-object controls. Tokenization and lexical familiarity can change together.
2. Screen 96 heads and three MLPs at the last position of L28–30 for reduction of the fixed-minus-free L27H4 color margin effect under L23 triple steering at 1.5. Freeze head ranks on development. On test compare top 1/4/8/16 against three layer-matched groups each, individual top eight, L30H21, MLPs, a joint group and top eight excluding the anchor at 1 and 1.5. Compare joint and summed individual interactions. Clamps measure functional dependence, not unique mediation.
3. Swap donor and recipient prompts in both directions. Compare absolute donor writes at L23H0 boundary or the L23 triple suffix with paired color and object projections, color complement, reversed color, equal-color-norm random and sham. Projected deltas use separate reference captures, full writes use the donor capture. Report margin, generation and receiver scores separately. No autonomous reasoning claim.

Launch note. The first process stopped during model import because system torchvision targeted another torch version. After isolating the virtual environment, the replacement run was review_transfer-9b-20270102T103703Z (81fd26c, L40S, /root/transfer2.log). Use this run for analysis.

### Review transfer | completed 2027-01-02

Run review_transfer-9b-20270102T103703Z. Verified local ZIP SHA-256 460245b381610873cf536f9426f2099c6abb101ac88ab5f30607bd249430954c. All 3,000 transfer, 14,848 distributed and 7,000 interchange records present. Paired generation dev/test 39/40 and 156/160 familiar, 37/40 and 152/160 invented. Of 128 selected real worlds, 122 had solved counterparts. Excluding world 210119 for batch-clean instability leaves 121 matched worlds with two directions averaged per world. Distributed uses all 128 stable real worlds, one direction. Pointwise 95% bootstrap intervals (5,000 world draws, seed 210000). Reproduce via scripts/runpod/report_review_transfer.py.

1. At L30H21 after a unit L23H0 boundary object edit versus equal-norm random, original/target/third J-score shifts were −.513/+.479/−.029 familiar and −.174/+.131/+.010 invented. Target minus third .508 [.439,.583] vs .121 [.088,.155], paired decline .386 [.308,.472]. Both intended signs 201 vs 154 of 242 directed interventions. J minus direct on this J-based endpoint .027 [.016,.039] and .042 [.034,.050]. Neither J object arm yielded donor colors. Twelve nonce labels vary in tokenization. Lexical transfer alone remains possible.
2. Development ranked L30H21, L29H3, L30H20, L29H9, L30H7, L28H1, L30H15, L29H28 first. At 1.5 the fixed-minus-free L27H4 effect was .814 logits. Attenuation top 1/4/8/16 = .113/.193/.231/.220. Top eight vs matched controls .236 [.193,.280], excluding L30H21 raw .122 [.096,.149]. Top 16 minus eight −.012 [−.026,.003]. At 1 the top eight attenuated .098 of .493. At 1.5 MLPs alone −.314, joint +.103. Joint minus separate .185 [.115,.261]. No unique path or additive share inferred. Top eight switch attenuation 6.25 pp [−3.12,15.62].
3. Natural donor patch of L23H0/H9/H6 across the suffix yielded donor colors in 229/242 familiar and 211/242 invented trials. Projecting each paired difference onto its head-specific, answer-informed color contrast yielded 212 (105 forward,107 reverse) and 185 (90,95). Both directions succeeded in 92 and 65 of 121 worlds. Orthogonal remainder 1 and 3, object, reverse, sham and equal-color-norm random 0 each. Familiar full/color/remainder shifts 8.261/7.563/.741 logits. At L23H0 boundary alone only 7/242 full and 5/242 color switched. Head count and position coverage co-vary. This demonstrates intervention-specific sufficiency, not endogenous necessity, target-free discovery or superiority to direct color readout. Compare direct and wrong-label projections, then cross heads and positions.

### Five interchange tests | protocol, 2027-01-02

Run review_axes-9b-20270102T120201Z on L40S, 9f4efc1, Qwen3.5-9B, four fitting texts, one load. RunPod.md section 56. Fresh deterministic worlds from seeds 220000 and 230000. The 96 development and 120 test pairs use disjoint unordered source/target color and object pairs by circular vocabulary distance. Color neighbors and objects within three vocabulary steps are reserved for test. The remapped color pair also satisfies the holdout. This changes the sampled distribution and holds out combinations, not words. Gate each form at 80% both generations correct. Evaluate both directions in the first 96 solved color test worlds, conditional on paired success in each other form. Remapping uses forward only to leave source facts unchanged for its queried object.

1. Compare natural L23H0/H9/H6 suffix differences projected on normalized J and direct readout contrasts, development class means and centered multiclass ridge probe directions per head and position. Include full writes, orthogonal remainders, third-color, random projected, size-matched random and sham controls. Contrast donor generation and first-token margin shifts. Label-informed projections are not blind predictions.
2. Apply object and locker projections to their respective questions and to color questions. In the remapped arm change only the assignments of the second and third colors. Evaluate whether the frozen original object or locker delta produces the newly mapped target color versus the old donor color. The object and locker axes do not use a color label, but natural donor activations can carry answer information.
3. Cross all seven nonempty subsets of three heads with seven subsets of three suffix regions. This is an exploratory 49-cell grid. Any minimum selected here needs independent confirmation.
4. Test the same interventions after paraphrasing and after remapping. Compare frozen original deltas with context-specific projections. Keep the changed mapping separate from unchanged paraphrase results.
5. Screen 208 heads and seven MLPs at L24–30 on the first 16 solved development worlds by loss of the J color patch margin shift when their suffix writes are restored. Freeze top 1/4/8 heads, layer-matched controls, two MLPs, their joint group with top eight, opposing heads and previous anchors. Test with generation and logit margins. This measures functional dependence under intervention, not a unique serial edge.

### Five interchange tests | results, 2027-01-02

review_axes-9b-20270102T120201Z finished at 12:20:46 UTC. Verified local archive SHA-256 245ba7ff50c3d97c1869f14b758afed4d18e0beb4b161a2274b244422a50586c. All 23,202 rows accounted for. Run scripts/runpod/report_review_axes.py on the extracted directory. Dev color 93/96. Test color, object, locker, paraphrase, remap gates respectively 114,119,120,116,114 of 120. No unstable batch-clean exclusions. Main 96 worlds, two directions each. Object 95 worlds, remap 95 forward only. Pointwise 95% intervals via 5,000 world resamples. Repeated all-head all-position patch reproduced all 192 benchmark outputs.

1. Donor color generation and margin shift: full 187/192 (+8.642), mean 185 (+8.627), J 175 (+7.969), direct 168 (+7.515), ridge 0 (+1.249), J remainder 0 (+.737). Wrong, sham and both random controls 0 hits. J minus direct +3.65 pp [1.04,6.77], J minus mean −5.21 [−8.85,−2.08]. Mean/J/direct average patch norms 19.54/16.65/16.07. The projection comparison includes scale. Mean uses labeled development activations. All color contrasts use known targets.
2. Matched 95 worlds, rows edited locker/object/color, columns asked locker/object/color, mean logit shifts [[7.979,.015,.018],[.014,3.723,.088],[.008,.052,7.961]]. Each question has its own donor capture. Locker projection switched 38/192 vs full 136/192, object 1/190 vs full 38/190. Both projections switched zero colors. This supports selective answer editing, not intermediate recomputation.
3. H0/H9/H6 alone across the suffix switched 10/1/0 of 192, best pair H0+H9 109, triple 175. Triple first/last/first+last/interior+last 69/0/167/1. Full minus endpoints +4.17 pp [1.56,7.29]. Triple margin shift minus sum of singles +.784 [.630,.931]. Exploratory subset comparisons, no global minimality claim.
4. Frozen color projection on paraphrase 174/192. With remapped colors, frozen color projection gave old/new target 84/0 of 95, frozen full difference 88/1, recomputed J 0/86. Both frozen locker and object edits retained the source answer 95/95. This favors late answer transfer in this setup.
5. Ranked L27H1, L26H17, L30H21, L29H3, L29H9, L30H20, L30H7, L29H2. Restoring clean suffix outputs of top 1/4/8 reduced J hits from 175 to 110/41/26 of 192. Final position only for top eight 110. Matched control groups 175/181/189, two include opposing heads. MLP28+27 alone 51, joint with eight heads 2 donor and 188 original. Joint reduction 90.10 pp [85.42,94.27] but +3.317 logits remain. Restoring L27H4 alone raised hits to 189 (+7.29 pp [4.17,10.94]). No matched joint MLP control or sufficiency test. Neither unique serial mediation nor the full reasoning circuit follows.

### Circuit replay, live restoration and early search | protocol 2027-01-02

Run review_paths-9b-20270102T124245Z, c25baf8, L40S, one Qwen3.5-9B load, section 57 of RunPod.md. Worlds 249968–249999 development and 250000–250127 test. Require both generations correct in at least 80% of pairs per form and split. Use first 16/96 jointly solved development/test worlds, forward direction. Original L23H0/H9/H6 color projection across the suffix, four fitting texts. Previous review_axes receiver ordering is fixed.

1. Replay induced suffix writes of eight heads and MLP28/27 into clean runs without editing L23. In the other direction restore clean writes under L23 intervention. Test singletons, leave-one-out groups, nested top 1/2/4/6 heads with and without MLPs, all heads, both MLPs and union. Three controls use other heads in the same layers with either the same MLPs or other late MLPs. Absolute replay may overwrite signals from earlier replayed nodes. This tests intervention-specific sufficiency and restricted pruning, not global minimality.
2. At each receiver remove the projection of its current change relative to the batch-clean row onto color, object, locker, wrong color or random directions. Also retain only the color projection of the change. Test individual sites, heads, MLPs and all ten. Later changes are recomputed following earlier edits. The directions need not be orthogonal and their effects need not add. This is component-level dependence, not isolated edge attribution.
3. Screen all 679 sites (656 heads and 23 MLPs, L0–22). Transplant the original pair difference from the last differing query token through the final input into two reordered assignments. Paint swaps target and third object colors. Contents swaps the two locker contents instead. Both require the same new target color. Rank full transfers on development by mean worst-case gain of the hypothesized answer against source and rival across both forms. Locker candidates predict new/new, object candidates new/old. Test full, object, locker and color projections on frozen singles, top groups, head and MLP subsets and controls. Report actual paired generations and logit shifts. A transferred name can also yield new/new. A content-dependent signal can mimic object transfer. The local L23 color positive control uses the new target label.

Recovery note. Run review_paths-9b-20270102T124245Z finished 16 development screens but failed before the first test edit because the generic baseline helper expected a color field. All three test logs were empty. Retry review_paths-9b-20270102T125438Z (f3e083b) computes the identical J projection directly and adds the explicit color alias. The retry validates the prior screening inputs and selected design before reuse. No test data from the failed process enter the analysis.

### Circuit replay, live restoration and early search | results 2027-01-02

Run review_paths-9b-20270102T125438Z completed 13:13:53 UTC. Verified local ZIP SHA-256 6f827b898091f1c805cbc78f888af5ea94c582c380bc888d4ded998950bc1a92. All 16 reused screens, 7,296 replay, 7,680 semantic and 21,888 early rows accounted for. Dev gates original/paint/contents 31/32, 32/32, 29/32, test 123/128, 123/128, 128/128. All 96 shared forward test scenes stable in all three tests. Pointwise 95% percentile intervals use 5,000 world draws (250000), no multiple testing correction. See scripts/runpod/report_review_paths.py.

1. L23 sender 86/96 donor answers (+7.189 logits), clean restoration at eight heads and MLP28/27 6 (+2.966), reduction 83.33 pp [76.04,90.62]. Replaying their induced writes without L23 gave 39/96 (+4.969), shortfall 48.96 pp [38.54,59.38]. Head-only and MLP-only replay 8 and 6, three alternate groups 4/1/2 and other heads with the same two MLPs 6/4/6. Removing L27H1, MLP28, MLP27 or L26H17 from replay left 12,17,24,25 hits respectively. Replaying just these four gave 26, restoring them left 9. Restricted pruning, no minimality or complete sufficiency. Later replay sites overwrite upstream effects.
2. Online removal of the target vs source color projection of induced changes across ten components reduced donor generation to 20/96 (+4.484), a drop of 68.75 pp [59.38,78.12] and 2.705 logits [2.523,2.891]. Removing locker, object or random projections left 85 each, wrong color 79. Keeping only the color projection of each current change left 41. Removing color only in heads or only in MLPs left 59 or 49. Individually MLP28/27 left 63/74. The effect is selective under these contrasts. Projection norms were not matched. No isolated directed edge was tested.
3. Full original deltas at L15H1, L19H11, L11H10 and L15H11 yielded the new target in 95/96 paint and 65/96 contents, 64/96 both [57.29%,76.04%]. Top eight 96 and 59, eight controls 2 and 0. L15H1 alone 63 and 56 (46 both), L19H11 87 and 47 (45 both). New then stale answer 3 vs 23 respectively, exploratory. Object-ranked top eight 3 and 0 new, one new/old. For the top four locker candidates, locker/object/color J projections gave 1/0/1 new in paint and zero in contents. The full changes can redirect computation to new assignments, but these axes fail to reproduce it. Query identity, routing and token alignment remain alternatives. Next separate names from lockers and items, isolate query positions and compare matched-norm controls and earlier readouts.

### Early routing and downstream links | protocol 2027-01-02

Run review_links-9b-20270102T163714Z, b8749a6 on L40S. See RunPod.md section 58. Frozen L15H1, L19H11 and group with L11H10 and L15H11. 96 original development worlds starting at 259904, 128 test worlds starting at 260000. Each form must pass the 80% paired generation gate. First 96 jointly solved equal-length worlds, forward only. Four lens fitting texts. Same load for all five studies.

1. Transfer original differences from the differing name token onward after swapping target and third names, locker contents or colors. In that order, predicted new-target vs stale-donor signatures are 111 for name, 011 for locker, 001 for object and 000 for color. Neither source nor other responses count as stale donor. Compare single heads, four heads and three layer-matched groups. Routing can mimic identity transfer.
2. Isolate the name, remaining question before the tested suffix, whole suffix, first/interior/last suffix positions. For L15H1 and L19H11 reconstruct each head with its associated grouped keys and values, check both endpoints below 5% relative error and compare all 15 nonempty Q/K/V/gate substitutions. Only the selected head output difference is injected.
3. Compare pooled, same-position, future-only, direct, class mean, ridge and random axes for all four original concept pairs. Train mean and ridge on development span-averaged vectors. Save per-site natural projection energy ratios and edit norms. Equal length rescales the signed projection to each token and head's full difference length. This can amplify weak axes.
4. Record new and stale color contrasts across all three L23 heads and suffix positions. Under each early transfer and sham, restore L23 or the ten late components, remove current new-color, stale-color or object projections, or restore both groups. Report generation separately from J scores. The original object and the remapped object may differ.
5. Repeat late color removal on unmodified scenes with the L23 sender. Compare natural removal and an equal budget based on each site's and token's pooled projection norm in the sender-only run. Signs follow current changes. Test heads, MLPs and all ten. Include random and third-color controls. Clamping is diagnostic and cannot establish unique serial mediation.

### Early routing and downstream links | results 2027-01-02

review_links-9b-20270102T163714Z completed 17:11:06 UTC. Verified local ZIP SHA-256 6710fa9cd05fdac763c489c13f92a9a09c5f995c05d50c375f299e0f5e99c83a. All 79,392 rows present, no unstable batch-clean exclusions. Gate 93/96 development, original/name/contents/paint 124/121/122/125 of 128 test. Validated the queried factual chains in all eight prompts of every retained world. Run scripts/runpod/report_review_links.py. Denominators below are 96 matched scenes, one direction. Intervals are pointwise 95% world bootstraps with 5,000 draws, seed 260000. Triples follow name/contents/paint order. The same three target colors compete within each scene (source, old donor, new donor).

1. Four full-span early edits gave new answers 38/68/96, old 54/26/0. Joint 111,011,001,000 signatures 32/32/21/0 (11 other). L15H1 29/3/2/0 and L19H11 16/18/22/0. Many outcomes include the source answer. No unique head labels follow. All three controls gave at most 6 consistent 111 scenes each.
2. Four heads at the query name alone gave 85/92/93 new, 82 all three, versus 32 for name through suffix, paired gain 52.08 pp [41.67,62.50]. Suffix alone 26/40/81, 19 all three. L15H1 name alone 25/28/20, suffix 0/0/0. L19H11 name 0/0/0, suffix 24/38/78. Q alone gave 36/37/44 and 19/33/74 respectively versus reconstructed QKVG 42/46/50 and 25/39/79. KVG without Q gave zero new for both. Max relative reconstruction error 1.37%. QKV substitutions use full span, not a factorial cross with position.
3. Four-head natural pooled name/locker/object/color projections averaged 0.669/0.423/0.381/0.600% of difference energy (unweighted head means). All yielded zero new answers. Even at full per-token norm, pooled/same/future produced at most 4/96 new in any of these cells. Equal-budget mean object 17/18/49, only 23 joint 001. This is a full-span test, not a test of name-only axes.
4. For full-span four-head edits, dropping the new color change at L23H0/H9/H6 gave 1/2/8 new, dropping old 33/52/92, object 39/68/96, full restoration 1/1/2. Name swap old answers fell from 54 to 2 when blocking old versus 47 when blocking new. Paint new reduction 91.67 pp [85.42,96.88]. Restoring ten later components gave 8/10/29 new, both groups 1/0/0. Exploratory sign of average new minus old L23 J-score change agreed with 87/92 name and 82/94 contents generations conditional on either donor color. These label-informed tests show selective dependence under intervention. No mediation test of the stronger name-only patch or unique direct edge.
5. Separate original-scene L23 patch gave 77 donor generations, restoration of ten late outputs left one. Natural/equal removal left pooled 9/4, same 9/5, future 29/18, direct 11/5, mean 1/26, ridge 54/58, random 78/77, third color 65/52. Equal-budget remaining margin shift direct minus pooled +.066 [−.024,.137], mean minus pooled +1.353 [1.234,1.472]. No clear advantage over direct. Next cross position with routing and L23 restoration, test simultaneous old/new output controls and freeze a held-out score prediction protocol.

### Frozen prefix and internal reasoning | protocol 2027-01-02

Launched review_prefix-9b-20270102T174718Z at 65ea2a0 on one L40S. See RunPod.md section 59. Single Qwen3.5-9B session, fixed candidate sites from prior work, four shared VJP fitting texts. Worlds 270000-270127. Require both clean generations correct in at least 80% of pairs per form. Intersect eligible forms within each panel and retain up to 96 aligned worlds differing by exactly one query token, minimum 24. Exclude unstable batch controls in analysis. Treat worlds as the sampling unit. This is a protocol entry, not a result.

1. Routing. For L15H1, L19H11 and the group with L11H10 and L15H11, cross name, question remainder, suffix, each suffix token and full span with full write, Q, Q+gate, donor attention pattern at fixed source V/gate and source pattern at donor V/gate. Joint edits replay isolated output differences against clean activations.
2. Disclosure. Put the selected name after ownership facts and before locker contents. Freeze the original four-head intervention at the name or name through punctuation. Check token prefixes, run layer controls, individual heads, sham and a donor embedding positive control.
3. Invariant. Compare base and same-color scenes. Restore intermediate heads and MLPs after name edits. Measure L23H0/H9/H6 signed changes in locker, object and color J contrasts plus direct object readout. Same-color hit is undefined and shift compares a foil with the shared answer. The pair label refers to two sender layers with three heads. Restoring L23 itself mechanically removes its own readout and only downstream outcomes are informative for that intervention.
4. Edges. L11H10 to L15H1, L15H1 or L15H11 to L19H11, L19H11 to each L23 head. With sender active, reconstruct isolated receiver outputs reverting Q, K, V, gate or pattern to clean. Include full restoration and unmodified replay. Reject endpoint relative errors at or above 5%. These are conditional dependencies and may include indirect paths.
5. Continuation. Compare three cyclic color assignments, shared color and a changed locker mapping. Read L23 between the selected name sentence and the first color fact, and separately at the chat suffix. For both the frozen name intervention and the donor embedding control, restore all three L23 outputs or remove object, locker, distinct color or object-norm-matched random projections. A prefix response can reflect a transferred name. Recomputing the answer alone cannot establish explicit locker or object mediation.

Initial attempt stopped before routing measurements. All seven gates passed (126, 128, 117, 116, 117, 121 and 118 of 128 in panel order). The L15H1 reconstruction error was 5.67% against a 5% ceiling. Paired-batch hidden inputs had been compared to single-prompt reference outputs. Retry review_prefix-9b-20270102T175218Z at 8fe7ea0 uses the matching single-prompt residuals with the same threshold and fresh gates. Monitor /root/prefix-retry.log. Do not pool the aborted run.

### Frozen prefix and internal reasoning | results 2027-01-02

review_prefix-9b-20270102T175218Z at 8fe7ea0 finished at 18:19:06 UTC. Verified local archive SHA-256 cd51e8e129909ea7bbca2453d87afc5ac0f632ff8ff48c5452cd70f2451f574c. All 38,112 records passed the report_review_prefix.py audit. Zero unstable batch controls. Maximum reconstruction errors 1.51% routing and 4.35% edges. Gates reproduced 126/128, 128/128, 117/128, 116/128, 117/128, 121/128 and 118/128. Both panels retained 96 jointly solved worlds each, not necessarily the same subset. Pointwise 95% intervals use 10,000 paired world resamples with replacement, NumPy default_rng(270000), percentile method. Average repeated continuations within world before resampling. Forward interventions only.

1. Routing. Across all four heads, full / Q / Q+gate / donor pattern / donor V+gate with source pattern produced 88/83/87/76/0 donor answers at name, 79/77/78/63/0 at suffix and 94/95/94/90/0 across name through suffix (out of 96). L15H1 alone gave 19 name and 0 suffix hits. L19H11 gave 0 name, 80 suffix, 54 first suffix position, 0 each other position. These ordinary prompts do not test the prior remapping signatures.
2. Frozen four-head name write before contents and colors. Original, rotate, reverse and rebind counts 23/23/22/26. Total 94/384, world mean 24.48% [17.19,32.29]. All three rotations 18/96, all four 15/96, no hits 63/96. Name through punctuation 24/25/25/29. Control group and sham 0/384, donor embedding 384/384. World 270003 illustrates black, white, red, white from one patch. This supports use of later facts in a subset, compatible with transferring the name alone.
3. Invariant. L11H10+L15H1+L15H11 at name kept 96/96 same-color answers. Mean suffix object contrast change across L23H0/H9/H6 +.742 (95/96 positive), .177 after L19H11 restoration, .726 after L19H3. Paired reduction .565 [.492,.639], positive in 94/96, .561 on the 94 worlds retaining the answer after restoration. Direct object readout .698 to .165 (correlation with the initial J change .991). Locker change also fell by .291. With distinct colors donor answers 87 to 2 versus 87 with L19H3 restored, reduction 88.54 pp [82.29,94.79]. Four-head intervention 88, object or locker removal at L23 88 each, random 87, color removal 9, full L23 restoration 3, late core restoration 21. Readable object content need not be a required one-dimensional mediator.
4. Conditional dependencies. Restoring receiver Q reduced mean donor margin shift by 2.46, 1.70, .43, 2.53, 1.45 and .61 logits for L11H10 to L15H1, L15H1 to L19H11, L15H11 to L19H11 and L19H11 to L23H0/H9/H6 respectively. Corresponding hits 20 to 1, 19 to 0, 1 to 0, 80 to 36/59/68. L19H11 to H0 reduction 2.53 [2.23,2.83]. Separate interventions cannot establish a unique serial path. No component additivity assumed.
5. Continuation. In the delayed same-color arm, four-head name patch kept all 96 answers. Pre-color L23 locker/object contrasts increased in 92/78 worlds, means .099/.010. Across the four distinct-color continuations the frozen name patch gave 94 donor hits. Pre-color L23 full restoration left 95, object removal 94. Suffix object removal left 92, random 95, color 12, full restoration 6. Paired drop from suffix color removal 21.35 pp [14.84,28.39], object .52 pp [-.78,1.82]. Donor embedding plus suffix color removal left 100/384. Test receiver Query mediation with equal answers and remapped referents, earlier prefixes and multiple controls before assigning semantic roles.

### Query mediation and delayed discovery | protocol 2027-01-02

Run review_query-9b-20270102T184111Z at 4d4e060 on one L40S. See RunPod.md section 60. Qwen3.5-9B with a shared four-text J fit. Development 279936-279999 and test 280000-280127. Require 80% generated both-correct pairs in each split and form. Take up to 64 matched test scenes across standard, same-color, paint swap and two delayed forms. One forward direction. Analyze at world level. This entry records the design only.

1. On base and same-color prompts patch L11H10/L15H1/L15H11 at the query name or L19H11 at the chat suffix. Restore receiver Q, K, V, gate, attention pattern or full output, including joint L23H0/H9/H6 and an edited replay control. Test the L23 object response, locker and color contrasts, direct object readout and generation. Restoring L23 output mechanically fixes its own readout.
2. After a name-position L11H10 patch block L15H1, L15H11, L19H11, the late triple, combinations or matched head controls. Rescue with previously captured downstream responses. In separate runs replay induced changes alone at each successive stage, allowing intermediate layers to run. This tests serial transfer and bypasses without claiming isolated direct edges.
3. For the same interventions compare scaled QK, attention mass and visible counts grouped by token role. Contrast clean, changed Q only, changed K only and both. The queried name is separate from facts. The same-color label is shared. Lexical groups use exact stripped token matches.
4. Compute the local post-RoPE Query gradient of a head-output J contrast at fixed source K, V and gate. Check the analytic formula against float64 autograd. Project natural donor Query changes onto locker and object gradients, direct pullbacks, development Query mean differences and seeded random directions. Compare natural and per-position full Query norm. Include full write, Query-only and natural output J baselines. Freeze the induced head-output differences from base for same-color and paint tests. This is a first-order local pullback, not a separately fitted global Query lens.
5. For each of three prompt regions scan all 928 sites on eight development scenes in both directions by signed logit margin shift. Reverse transfer approximates restoration after an input swap. Freeze the top four heads and two MLPs separately per role and region. Test individual leaders, groups and controls on delayed original and rebind with generated answers. Restore selected groups after donor token replacement or the chosen name-head patch. Head controls match layers, MLP controls use other layers. The small discovery sample makes rankings exploratory.

### Query mediation and delayed discovery | results 2027-01-02

review_query-9b-20270102T184111Z at 4d4e060 finished 19:15:37 UTC. Verified local ZIP SHA-256 e4ad429f1cdbc9b0bb15ee44f748683c51ece7e04e552b522a5df55fb7824d0e. All 70,720 rows and attention mass checks passed. Maximum mediation reconstruction error 4.11%, Query lens test 3.82%. Both development gates 61/64, test base/same/original/rebind/paint 122/125/116/122/123 of 128. Experiments 1-4 have 64 stable matched scenes. For experiment 5 all 46 unstable controls were original world 280038. Drop both forms of that world for paired analysis (63 scenes). The automatic audit reports by form and therefore retains one extra rebind world. Intervals are exploratory pointwise percentile bootstraps of paired scene effects with 10,000 draws using default_rng(280000).

1. Patching L11H10, L15H1 and L15H11 at the query name kept 64/64 same-color answers. L23 suffix mean object contrast +.775 fell to .290 when L19H11 Q was restored, a reduction in all 64 worlds, mean .486 [.408,.567]. K/V/gate/pattern/full left .778/.644/.776/.341/.186. Distinct-color donor answers 63 to 3 for Q, pattern or full restoration, 63 for K, V or gate. After L19H11 suffix patch, restoring Q jointly at L23H0/H9/H6 took object response .511 to -.003 and hits 59 to 1. Direct and J object responses correlated .993 after the early patch. These are dependencies under intervention, not proof of object-specific encoding.
2. L11H10 alone yielded 15/64 donor hits. Restoring L15H1, L15H11, both, L19H11, L23 triple or control left 2/4/1/0/0/17. Replaying the sender-induced L19H11 change with both L15 heads blocked rescued 12, 11 overlapping original successes. Serial replay of induced changes through L15H1 alone then L19H11 then L23 gave 0. With both L15 heads the same procedure gave 9, 8 overlapping sender successes, margin shift 1.181 versus 3.741 for the original sender. H0 alone at the last step gave 2. Partial transfer, not an isolated or sufficient serial circuit.
3. Early-patch Query-only change in donor-minus-source attention mass for name/locker/object/color fact groups was +2.94/7.48/4.83/5.65 pp at L19H11 and +.27/1.26/8.34/59.74 at L23H9. Same-color object contrast +4.08 and +7.71 pp respectively. Scaled QK contrasts at L23H9 rose by 3.20/4.05/4.02/3.80 on base. Group sizes, clean scores and competition affect mass. Query spans differ between L19 and L23. Exclude shared color labels from donor-source comparisons.
4. Frozen full output differences at L19H11 versus the L23 triple gave 59 vs 61 base hits. After paint swap they gave 60 vs 0 new donor hits, 0 vs 58 old donor outputs (trimmed lowercase). Frozen output differences induced by Q alone gave 56 vs 56 base, 53 vs 0 new and 0 vs 53 old. New-hit gaps 93.75 pp [87.50,98.44] full and 82.81 [73.44,92.19] Q. These edits freeze the write, not the Query recomputed against new keys and values. L19 equal-norm object J/Direct/mean/random gave 7/8/7/0 base hits, locker 8/7/15/1. Natural J gave 4 each. No clear advantage. L23 object output projection preserved its own J contrast by construction but yielded 0 base hits.
5. All 928 sites, eight discovery worlds, separate signed margin ranks. Name-region L11H10/L7H4/L11H14/L15H1 gave 53/57 hits on original/rebind, both 52/63 [73.02,92.06%], controls 0/0. MLP0+1 gave 59/60, both 57/63, controls 0/0. A transferred name remains plausible. With name-head patch active, restoring contents-region L12H10/L11H14/L15H11/L15H1 left 36/35 vs 56/58 controls. Restoring answer-region L19H11/L15H11/L15H1/L31H14 left 0/0 and recovered all source answers vs 57/58 donor hits with controls. All four name senders and answer restoration heads retained top-four membership across eight leave-one-world-out development rerankings. This is not independent replication. The answer group includes L31 and the restoration is not pure pre-output mediation. Next isolate L31, cross live Q versus frozen writes and disambiguate name from locker using new ownership mappings.
