# Unbound v1.3 output checks

One attempt per item, temperature zero and thinking off. Each configuration used the same NVFP4 pack and tile build. Only the external PLE table varied. The supplemental requests used separate fresh starts for Q8_0 and IQ4_NL. BF16 continued in its direct-mode server after the 40 local tasks. Q8_0 supplemental requests overlapped the BF16 download.

| Measure | IQ4_NL | Q8_0 | BF16 |
|---|---:|---:|---:|
| Code tasks, all checks required | 6/12 | 7/12 | 7/12 |
| Individual code checks | 951/1,226 | 978/1,226 | 1,074/1,226 |
| Short reasoning | 4/12 | 2/12 | 2/12 |
| Mock tool tasks | 8/8 | 8/8 | 8/8 |
| Short multilingual answers | 4/4 | 4/4 | 4/4 |
| Retrieval, about 30K tokens | 4/4 | 4/4 | 4/4 |
| **Local tasks** | **26/40** | **25/40** | **25/40** |
| GSM8K | 98/100 | 98/100 | 97/100 |
| Boolean expressions | 45/50 | 47/50 | 45/50 |
| Five-object deduction | 49/50 | 49/50 | 49/50 |
| **Reasoning with worked solutions** | **192/200** | **194/200** | **191/200** |
| Irrelevant tools, normal answer without a call | 59/100 | 53/100 | 53/100 |
| Unnecessary tool calls, lower is better | 33/100 | 37/100 | 36/100 |
| Irrelevant tools, hit length limit | 8/100 | 10/100 | 11/100 |

The two larger tables fixed the same free-interval coding task and lost the same two short reasoning tasks (clock and subsequence). BF16 passed more individual checks, especially on grid pathfinding and simultaneous edits. Q8_0 returned unrelated file-processing code for the edit task. Checks within each program are correlated. Counts weight the tasks unequally. The 200 supplemental reasoning items use other problems and a longer response budget, so do not interpret their scores as the effect of extra tokens alone.

One tool task needed clarification. BF16 asked for the order number or customer ID using a list without a question mark. The initial punctuation heuristic missed it. The final grading checked the requested identifying information and lack of a tool call across all three answers. The separate 100-item tool-restraint test shows why eight easy checks cannot establish safe unattended use. No generated calls were executed.

[Per-task results](quality.csv) · [Supplemental results](supplement.csv) · [Method and limitations](method.md)
