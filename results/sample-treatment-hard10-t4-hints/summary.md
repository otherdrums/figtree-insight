# figtree-insight benchmark summary

## Run metadata

- **tasks**: data/tasks/hard10.jsonl
- **endpoint**: <redacted>
- **model**: <redacted>
- **mode**: treatment-text
- **max_turns**: 4
- **temperature**: 0.2
- **max_tokens**: 1024
- **split**: None

## Side-by-side

| mode | pass_rate | mean_tokens | median_tokens | mean_turns(success) | median_turns(success) | mean_wall_s | success_only_mean_tokens | success_only_mean_wall_s | insight_used% | failure_modes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| treatment-text | 90.00% | 2427.90 | 824.00 | 1.44 | 1 | 38.51 | 1978 | 29.55 | 0.00% | {"compile_error": 1} |

## Per-task

| task | mode | success | turns | tokens_total | wall_s | failure |
|---|---|---:|---:|---:|---:|---|
| hard01_ring_buffer | treatment-text | 1 | 1 | 1202 | 24.71 |  |
| hard02_csv_field | treatment-text | 0 |  | 6477 | 119.20 | compile_error |
| hard03_rle | treatment-text | 1 | 1 | 734 | 12.99 |  |
| hard04_brackets | treatment-text | 1 | 1 | 588 | 9.70 |  |
| hard05_parse_int | treatment-text | 1 | 3 | 6764 | 84.38 |  |
| hard06_word_freq | treatment-text | 1 | 3 | 5821 | 86.32 |  |
| hard07_transpose | treatment-text | 1 | 1 | 558 | 9.09 |  |
| hard08_rle_decode | treatment-text | 1 | 1 | 914 | 17.95 |  |
| hard09_dedupe_sorted | treatment-text | 1 | 1 | 537 | 8.49 |  |
| hard10_palindrome_words | treatment-text | 1 | 1 | 684 | 12.29 |  |
