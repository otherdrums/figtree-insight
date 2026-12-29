# figtree-insight benchmark summary

## Run metadata

- **tasks**: data/tasks/kr10.jsonl
- **endpoint**: <redacted>
- **model**: <redacted>
- **mode**: baseline
- **max_turns**: 4
- **temperature**: 0.2
- **max_tokens**: 1024
- **split**: None

## Side-by-side

| mode | pass_rate | mean_tokens | median_tokens | mean_turns(success) | median_turns(success) | mean_wall_s | success_only_mean_tokens | success_only_mean_wall_s | insight_used% | failure_modes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 100.00% | 642.30 | 495.00 | 1.10 | 1.00 | 13.51 | 642.30 | 13.51 | 0.00% | {} |

## Per-task

| task | mode | success | turns | tokens_total | wall_s | failure |
|---|---|---:|---:|---:|---:|---|
| kr01_echo_line | baseline | 1 | 1 | 442 | 9.76 |  |
| kr02_count_chars | baseline | 1 | 1 | 236 | 4.48 |  |
| kr03_count_lines | baseline | 1 | 1 | 355 | 7.89 |  |
| kr04_trim_blanks | baseline | 1 | 1 | 313 | 6.67 |  |
| kr05_reverse_string | baseline | 1 | 1 | 548 | 11.66 |  |
| kr06_strindex | baseline | 1 | 2 | 2211 | 40.33 |  |
| kr07_atoi | baseline | 1 | 1 | 561 | 13.15 |  |
| kr08_malloc_reverse | baseline | 1 | 1 | 330 | 6.51 |  |
| kr09_word_count | baseline | 1 | 1 | 771 | 19.11 |  |
| kr10_unique_lines | baseline | 1 | 1 | 656 | 15.51 |  |
