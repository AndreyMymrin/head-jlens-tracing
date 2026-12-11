# Three-hop experiment history

Task: name → locker → item → color. The primary endpoint is rule-dependent transfer from a locker representation to an internal item readout. Append an entry after analyzing each completed run.

The previous series and its evidence for locker-to-locker transfer are recorded in [the two-hop history](experiments_history_two_hop.md).


## 2026-12-11 — Initial three-hop behavioral gate

The run stopped with gate_failed before sender discovery, lens interventions or test evaluation. Qwen3.5-4B revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a generated 39/48 correct individual answers (81.25%). Ownership-swap paired accuracy was 16/24 (66.67%) and rule-swap paired accuracy 17/24 (70.83%). Both required at least 20/24 fully correct pairs. Seven of the twelve validation families had all four answers correct.

All nine errors were valid color words. They occurred in five families, with counts 3, 2, 2, 1 and 1. Seven wrong answers matched colors of items outside the two swapped entities; two matched the alternative item within that pair. Expected colors were checked against the saved family assignments and the generator's owner/rule mapping. This identifies a behavioral failure rather than a parser failure, without locating which retrieval step failed.

Next diagnostic proposal: evaluate the three individual links and the two partial compositions on separate development families, then compare shuffled and grouped fact order on identical scenes. Keep the paired threshold and reserve untouched evaluation families after prompt selection. No conclusion about a three-hop circuit can be drawn from this run.

[Gate](results/qwen-three_hop-20261211T092646899724Z-results/gate.json) · [Raw generations](results/qwen-three_hop-20261211T092646899724Z-results/generations.jsonl) · [Family assignments](results/qwen-three_hop-20261211T092646899724Z-results/families.json)
