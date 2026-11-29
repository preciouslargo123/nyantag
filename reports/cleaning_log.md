# Cleaning log

| # | Step | Rows after | Detail |
| --- | --- | --- | --- |
| 1 | Load Adoption Prediction train.csv | 14993 | 24 columns, cats and dogs |
| 2 | Remove duplicate PetIDs | 14993 |  |
| 3 | Keep cats only (Type = 2) | 6861 |  |
| 4 | Keep rows with a valid AdoptionSpeed (0-4) | 6861 |  |
| 5 | Map breed, color, state and coded columns to readable labels | 6861 |  |
| 6 | Fill missing descriptions and names with empty text | 6861 | 9 missing descriptions, 612 missing names |
| 7 | Engineer features | 6861 | has_name, desc_words, is_free, age_group, is_group_listing, has_video, is_domestic_breed, color_count, fully_vet_checked, rescuer_listings |
| 8 | Protect privacy | 6861 | masked emails and phone numbers in descriptions; dropped names; replaced RescuerID with a neutral code |
| 9 | Split into train/val/test (group) | 6861 | train 71.5%, test 14.3%, val 14.3% |

Split method: **group**.

AdoptionSpeed share (%) per split:

| split | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| test | 3.5 | 24.1 | 27.3 | 19.1 | 26.0 |
| train | 3.5 | 24.1 | 27.3 | 19.1 | 26.0 |
| val | 3.5 | 24.1 | 27.3 | 19.1 | 26.0 |