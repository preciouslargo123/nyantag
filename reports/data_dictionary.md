# Data dictionary: cats_clean.csv

| Column | Type | Description | Example |
| --- | --- | --- | --- |
| Type | int64 | Animal type (2 = cat; only cats are kept) | 2 |
| Age | int64 | Age in months when listed | 3 |
| Breed1 | int64 | Primary breed code | 299 |
| Breed2 | int64 | Secondary breed code (0 = none) | 0 |
| Gender | int64 | 1 Male, 2 Female, 3 Mixed group of pets | 1 |
| Color1 | int64 | Main color code | 1 |
| Color2 | int64 | Second color code | 7 |
| Color3 | int64 | Third color code | 0 |
| MaturitySize | int64 | Size at maturity (0 not specified to 4 extra large) | 1 |
| FurLength | int64 | Fur length (0 not specified, 1 short, 2 medium, 3 long) | 1 |
| Vaccinated | int64 | 1 Yes, 2 No, 3 Not sure | 2 |
| Dewormed | int64 | 1 Yes, 2 No, 3 Not sure | 2 |
| Sterilized | int64 | 1 Yes, 2 No, 3 Not sure | 2 |
| Health | int64 | 0 not specified, 1 healthy, 2 minor injury, 3 serious injury | 1 |
| Quantity | int64 | Number of pets in the listing | 1 |
| Fee | int64 | Adoption fee in Malaysian ringgit (0 = free) | 100 |
| State | int64 | Malaysian state code | 41326 |
| VideoAmt | int64 | Number of videos uploaded | 0 |
| Description | str | Listing text, with emails and phone numbers masked | Nibble is a 3+ month old ball of cutenes |
| PetID | str | Unique listing ID (used to find the listing's photos: <PetID>-1.jpg) | 86e1089a3 |
| PhotoAmt | float64 | Number of photos uploaded | 1.0 |
| AdoptionSpeed | int64 | TARGET: 0 same day, 1 within 1-7 days, 2 within 8-30 days, 3 within 31-90 days, 4 not adopted after 100 days | 2 |
| breed_main | str | Primary breed name | Tabby |
| breed_second | str | Secondary breed name | None |
| color_main | str | Main color name | Black |
| color_count | int64 | ENGINEERED: number of listed colors (1-3) | 2 |
| state | str | State name | Selangor |
| gender_label | str | Readable Gender | Male |
| maturitysize_label | str | Readable MaturitySize | Small |
| furlength_label | str | Readable FurLength | Short |
| vaccinated_label | str | Readable Vaccinated | No |
| dewormed_label | str | Readable Dewormed | No |
| sterilized_label | str | Readable Sterilized | No |
| health_label | str | Readable Health | Healthy |
| has_name | int64 | ENGINEERED: 1 if the cat has a real name (not blank or 'No Name'). Reason: a name may make a cat feel more personal to adopters | 1 |
| desc_words | int64 | ENGINEERED: word count of the description. Reason: more detail may build adopter trust | 69 |
| is_free | int64 | ENGINEERED: 1 if Fee = 0. Reason: cost is a common adoption barrier | 0 |
| age_group | str | ENGINEERED: Kitten, Young, Adult or Senior. Reason: kittens are often adopted faster; groups are easier to read than raw months | Kitten (0-3 mo) |
| is_group_listing | int64 | ENGINEERED: 1 if the listing has more than one pet. Reason: adoption speed then covers the whole group | 0 |
| has_video | int64 | ENGINEERED: 1 if any video was uploaded. Reason: video may increase engagement | 0 |
| is_domestic_breed | int64 | ENGINEERED: 1 for domestic/tabby/mixed cats. Reason: pure breeds may attract more interest | 1 |
| fully_vet_checked | int64 | ENGINEERED: 1 if vaccinated, dewormed and sterilized. Reason: lower cost and risk for the adopter | 0 |
| rescuer_listings | int64 | ENGINEERED: number of pets (cats and dogs) this rescuer listed in the dataset. Reason: active rescue groups and one-off owners behave differently; uses no outcome information | 8 |
| rescuer_code | str | Neutral code replacing RescuerID (privacy); used to keep each rescuer in one split | R00000 |
| split | str | train, val or test | train |
| adoption_speed_label | str | Readable version of AdoptionSpeed | 8-30 days |