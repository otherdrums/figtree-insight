# figtree-insight benchmark summary

## Run metadata

- **tasks**: data/tasks/hard10.jsonl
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
| baseline | 80.00% | 2116.60 | 1090.50 | 1.25 | 1.00 | 42.31 | 1220.88 | 23.68 | 0.00% | {"compile_error": 2} |

## Per-task

| task | mode | success | turns | tokens_total | wall_s | failure |
|---|---|---:|---:|---:|---:|---|
| hard01_ring_buffer | baseline | 1 | 2 | 2556 | 39.33 |  |
| hard02_csv_field | baseline | 0 |  | 6009 | 116.71 | compile_error |
| hard03_rle | baseline | 1 | 1 | 771 | 17.81 |  |
| hard04_brackets | baseline | 1 | 1 | 842 | 20.82 |  |
| hard05_parse_int | baseline | 0 |  | 5390 | 116.92 | compile_error |
| hard06_word_freq | baseline | 1 | 2 | 2617 | 41.77 |  |
| hard07_transpose | baseline | 1 | 1 | 410 | 8.22 |  |
| hard08_rle_decode | baseline | 1 | 1 | 1045 | 25.50 |  |
| hard09_dedupe_sorted | baseline | 1 | 1 | 390 | 7.67 |  |
| hard10_palindrome_words | baseline | 1 | 1 | 1136 | 28.29 |  |
