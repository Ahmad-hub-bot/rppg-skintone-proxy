SHA-256 prefixes (first 16 hex characters) of the analysis input files, as reported in the paper (Section 2.7).

| File | SHA-256 prefix |
|---|---|
| all_predictions.csv | 7c5b90bcbeaefef5 |
| classical_predictions.csv | 9e414d408f3c71f4 |
| skin_tone_estimates_allregions.csv | 8e0966df308f2f3a |
| exposure_hue_features.csv | 17d8a6e99cb82d9a |
| clip_lighting.csv | d30ec1b98ac5af6c |
| src/rppg_inference.py | 69e7418de5c042eb (verified against the committed file) |

Supporting files from the post hoc analyses (not listed in the paper's Section 2.7):

| File | SHA-256 prefix |
|---|---|
| PhysNet128_predictions.csv (128-frame chunk re-run, Section 3.5) | 6930d73bcb3e053c |
| classical_window_sensitivity_forehead.csv (CHROM/POS window lengths, Section 3.2) | e1219795cfeffa34 |

The CSVs contain per-clip estimates and colour summaries only; no video data.
