# figtree-insight benchmark summary

## Run metadata

- **tasks**: data/tasks/hard10.jsonl
- **endpoint**: <redacted>
- **model**: <redacted>
- **mode**: baseline
- **max_turns**: 1
- **temperature**: 0.2
- **max_tokens**: 1024
- **split**: None

## Side-by-side

| mode | pass_rate | mean_tokens | median_tokens | mean_turns(success) | median_turns(success) | mean_wall_s | success_only_mean_tokens | success_only_mean_wall_s | insight_used% | failure_modes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 60.00% | 844.70 | 883.00 | 1 | 1.00 | 19.67 | 707.67 | 15.79 | 0.00% | {"compile_error": 4} |

## Per-task

| task | mode | success | turns | tokens_total | wall_s | failure |
|---|---|---:|---:|---:|---:|---|
| hard01_ring_buffer | baseline | 1 | 1 | 638 | 12.15 |  |
| hard02_csv_field | baseline | 0 |  | 1192 | 29.52 | compile_error |
| hard03_rle | baseline | 1 | 1 | 967 | 22.89 |  |
| hard04_brackets | baseline | 0 |  | 632 | 14.40 | compile_error |
| hard05_parse_int | baseline | 0 |  | 1190 | 29.34 | compile_error |
| hard06_word_freq | baseline | 0 |  | 1187 | 28.71 | compile_error |
| hard07_transpose | baseline | 1 | 1 | 382 | 7.53 |  |
| hard08_rle_decode | baseline | 1 | 1 | 799 | 18.09 |  |
| hard09_dedupe_sorted | baseline | 1 | 1 | 396 | 8.28 |  |
| hard10_palindrome_words | baseline | 1 | 1 | 1064 | 25.82 |  |
