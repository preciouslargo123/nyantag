# Adoption model: universal features (no Malaysia-specific features)

Removed: Fee, desc_non_ascii_ratio, state, text_topic_0..19. Description topics rebuilt from English words only (on average 97% of a description's words were kept).

| Metric | Current: validation | Current: test | Universal: validation | Universal: test |
| --- | --- | --- | --- | --- |
| QWK | 0.451 | 0.407 | 0.448 | 0.395 |
| Accuracy | 0.377 | 0.369 | 0.392 | 0.373 |
| Macro F1 | 0.310 | 0.304 | 0.308 | 0.284 |
| Long-stay AUC | 0.813 | 0.824 | 0.809 | 0.815 |

## English topic words (top 8 per topic)

- **text_en_topic_0**: cat, home, kitten, kittens, playful, adoption, cats, active
- **text_en_topic_1**: active, playful, toilet, active playful, hair, club, deposit fully, fully refundable
- **text_en_topic_2**: adoption, kittens, cat adoption, kittens adoption, kitten adoption, contact, cat, female
- **text_en_topic_3**: adoption, active, playful, kittens adoption, friendly, cat adoption, kittens, cute
- **text_en_topic_4**: friendly, cat, cat adoption, adoption, affectionate, litter, trained, food
- **text_en_topic_5**: friendly, cute, home, loving, adoption, looking, adorable, cat adoption
- **text_en_topic_6**: cute, cat, active, care, kittens, cat adoption, adopt, birth
- **text_en_topic_7**: kittens, friendly, mother, kittens adoption, birth, old, white, black
- **text_en_topic_8**: kitten, contact, interested, cute, kitten adoption, adopt, active, friendly
- **text_en_topic_9**: active, new, contact, friendly, new home, interested, home, owner
- **text_en_topic_10**: trained, cute, litter, toilet trained, toilet, litter trained, litter box, box
- **text_en_topic_11**: affectionate, contact, interested, playful, interested contact, kittens adoption, kittens, trained
- **text_en_topic_12**: affectionate, loving, female, male, active, cat, loving home, cute
- **text_en_topic_13**: affectionate, active, adoption, kittens, kittens adoption, kitten adoption, kitten, little
- **text_en_topic_14**: new, affectionate, owner, male, female, new owner, new home, toilet
- **text_en_topic_15**: loving, kitten, toilet, male, female, toilet trained, cat, white
- **text_en_topic_16**: affectionate, kitten, healthy, toilet, toilet trained, mother, cat, house
- **text_en_topic_17**: good, toilet, toilet trained, good home, cats, care, looking good, looking
- **text_en_topic_18**: rescued, healthy, dewormed, rescued ling, ling, loves, little, new
- **text_en_topic_19**: healthy, old, good, cat adoption, owner, white, weeks, month old