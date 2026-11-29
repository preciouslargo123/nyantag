# EDA summary

- Listings analyzed: 5,882 cats (train + validation). Test set held out: 979.
- Most common outcome: 8-30 days (27% of listings).
- Not adopted after 100 days: 26% of listings.
- Factors significantly linked to adoption speed (after correction): 22 of 22.

## Significant factors, strongest first

| Factor | Test | Adjusted p | Effect size | Strength |
| --- | --- | --- | --- | --- |
| fully_vet_checked | Chi-square | 6.7e-32 | 0.163 (Cramer's V) | moderate |
| sterilized_label | Chi-square | 6.4e-58 | 0.158 (Cramer's V) | moderate |
| age_group | Chi-square | 2.5e-79 | 0.153 (Cramer's V) | moderate |
| vaccinated_label | Chi-square | 1.6e-30 | 0.118 (Cramer's V) | small |
| furlength_label | Chi-square | 1.7e-14 | 0.085 (Cramer's V) | small |
| dewormed_label | Chi-square | 7e-14 | 0.083 (Cramer's V) | small |
| is_domestic_breed | Chi-square | 3.2e-07 | 0.080 (Cramer's V) | small |
| state | Chi-square | 1e-11 | 0.079 (Cramer's V) | small |
| Age | Kruskal-Wallis | 3.1e-91 | 0.074 (Epsilon squared) | moderate |
| has_video | Chi-square | 7.8e-05 | 0.065 (Cramer's V) | small |
| maturitysize_label | Chi-square | 1.1e-05 | 0.051 (Cramer's V) | small |
| color_main | Chi-square | 7.8e-05 | 0.051 (Cramer's V) | small |
| is_free | Chi-square | 0.008 | 0.049 (Cramer's V) | negligible |
| is_group_listing | Chi-square | 0.011 | 0.048 (Cramer's V) | negligible |
| has_name | Chi-square | 0.029 | 0.043 (Cramer's V) | negligible |
| health_label | Chi-square | 0.014 | 0.041 (Cramer's V) | negligible |
| gender_label | Chi-square | 0.014 | 0.041 (Cramer's V) | negligible |
| PhotoAmt | Kruskal-Wallis | 6.5e-30 | 0.025 (Epsilon squared) | small |
| desc_words | Kruskal-Wallis | 1.8e-14 | 0.012 (Epsilon squared) | small |
| Quantity | Kruskal-Wallis | 0.0036 | 0.003 (Epsilon squared) | negligible |
| Fee | Kruskal-Wallis | 0.007 | 0.003 (Epsilon squared) | negligible |
| color_count | Kruskal-Wallis | 0.019 | 0.002 (Epsilon squared) | negligible |

## Share adopted within 30 days, by age group

| Age group | % adopted within 30 days |
| --- | --- |
| Adult (1-6 yr) | 38.8 |
| Kitten (0-3 mo) | 64.7 |
| Senior (over 6 yr) | 31.6 |
| Young (4-12 mo) | 45.4 |

## Median values by adoption speed

| Adoption speed | Age | Fee | PhotoAmt | desc_words | Quantity | color_count |
| --- | --- | --- | --- | --- | --- | --- |
| Same day | 3 | 0 | 3 | 48 | 1 | 2 |
| 1-7 days | 2 | 0 | 3 | 49 | 1 | 2 |
| 8-30 days | 3 | 0 | 4 | 48.5 | 1 | 2 |
| 31-90 days | 3 | 0 | 4 | 54 | 1 | 2 |
| Not adopted after 100 days | 6 | 0 | 3 | 38 | 1 | 2 |

Note: these are associations, not proof of cause. A link between, say, photo count and speed
may partly reflect more active rescuers, who also post more photos.