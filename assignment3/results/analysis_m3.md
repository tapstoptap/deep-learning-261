# M3 analysis (validation)

## Support and conflict: 2 × 2 counts of right (VQA accuracy 1) and wrong (0) answers

| pair | seed | e right, other wrong (support) | e wrong, other right (conflict) | both right | both wrong |
|---|---|---|---|---|---|
| e vs text only (b) | 261 | 580 | 426 | 1,119 | 2,056 |
| e vs text only (b) | 262 | 612 | 463 | 1,096 | 2,047 |
| e vs text only (b) | 263 | 636 | 471 | 1,042 | 2,002 |
| e vs concat fusion (d) | 261 | 361 | 426 | 1,348 | 2,036 |
| e vs concat fusion (d) | 262 | 391 | 445 | 1,329 | 2,032 |
| e vs concat fusion (d) | 263 | 386 | 433 | 1,323 | 2,046 |


Mean over 3 seeds, by answer type:

| answer type | questions | e vs b: support | e vs b: conflict | e vs d: support | e vs d: conflict |
|---|---|---|---|---|---|
| yes/no | 1,996 | 262 | 241 | 186 | 184 |
| number | 701 | 71 | 59 | 70 | 49 |
| other | 2,568 | 276 | 153 | 124 | 202 |


## Examples (seed 261; five random per group, image id = COCO train2014 id)

- support (e right, b wrong): 580 questions
- conflict (b right, e wrong): 426 questions
- failure (b, d, e all wrong): 1,708 questions
- partly right (e scores 0.3 to 0.6, annotators split): 750 questions

| group | question_id | image_id | question | majority answer | b | d | e | e score |
|---|---|---|---|---|---|---|---|---|
| support | 186777002 | 186777 | How many people have their head covered? | 2 | 1 | 0 | 2 | 1.0 |
| support | 202861001 | 202861 | How many pizzas? | 2 | 1 | 2 | 2 | 1.0 |
| support | 257102015 | 257102 | How many chairs are in this room? | 4 | 2 | 3 | 4 | 1.0 |
| support | 330256008 | 330256 | Is the person wearing cleats? | yes | no | no | yes | 1.0 |
| support | 336569009 | 336569 | Is this a play kitchen? | no | yes | no | no | 1.0 |
| conflict | 219674002 | 219674 | Is she wearing Adidas brand? | yes | yes | yes | no | 0.0 |
| conflict | 231078012 | 231078 | What color is his hat? | black | black | blue | pink | 0.0 |
| conflict | 290354002 | 290354 | Is the woman with the umbrella attractive? | yes | yes | yes | no | 0.0 |
| conflict | 338642003 | 338642 | What design pattern is on the baby's pajamas? | stripes | stripes | stripes | 0 | 0.0 |
| conflict | 340345009 | 340345 | Are the giraffes walking? | no | no | no | yes | 0.0 |
| failure | 184585000 | 184585 | How many flags are visible? | 3 | 1 | 1 | 1 | 0.0 |
| failure | 203611001 | 203611 | Is this a public bathroom? | no | yes | yes | yes | 0.0 |
| failure | 270906000 | 270906 | What is the white line behind the two planes? | clouds | white | unknown | sky | 0.0 |
| failure | 331076002 | 331076 | What is the phone number? | 1 800 738 8622 | 0 | 0 | 0 | 0.0 |
| failure | 334259003 | 334259 | Are these geese taking off or landing? | taking off | yes | no | yes | 0.0 |
| partly right | 180466006 | 180466 | Where are the other players waiting for their turn? | dugout | yes | baseball | yes | 0.3 |
| partly right | 189778013 | 189778 | Is this man going to paddle board? | yes | no | no | no | 0.6 |
| partly right | 248850000 | 248850 | Is the man making a funny face? | yes | no | no | no | 0.3 |
| partly right | 311469006 | 311469 | What season was this taken in? | summer | summer | summer | winter | 0.3 |
| partly right | 312494000 | 312494 | Think this Picture has been taken in a restaurant? | yes | no | yes | no | 0.6 |


## Error groups of model e (errors = predicted answer scores 0; mean over 3 seeds)

Errors per seed: [2645, 2655, 2652] of 5,265 val questions.

| error group | count | % of errors | % of val | examples (seed 261) | hypothesised cause | improvement idea |
|---|---|---|---|---|---|---|
| answer outside vocabulary | 652 | 24.6 | 12.4 | “How crowded is the beach?” gt not crowded, e 1; “What emotion is the woman feeling?” gt happiness, e dog | the majority answer is not one of the 771 classes, so no output can match it | larger K, or a generative answer head |
| annotator disagreement | 236 | 8.9 | 4.5 | “What color is the meter?” gt gray, e red; “Why are there nets behind the man?” gt safety, e yes | annotators gave no answer that three of them share, so the best reachable score is below 1 | soft targets already help; a rater-agreement filter or label cleaning |
| yes/no wrong | 497 | 18.7 | 9.4 | “Is this a color photograph?” gt no, e yes; “Is the boat tied to the dock?” gt yes, e no | answers are binary, so the prior is strong and the image must settle the case; pooled features lose detail | higher-resolution regions, a detector or CLIP features |
| counting wrong | 327 | 12.3 | 6.2 | “How many people are holding umbrellas?” gt 2, e 1; “How many wheels are in this picture?” gt 14, e 2 | one pooled or attended vector does not encode object count; the grid is only 7 × 7 | object-level (detector) features and count-aware supervision |
| colour wrong | 270 | 10.2 | 5.1 | “What color is the bike?” gt orange, e black; “What color is the plane?” gt red and white, e white | colour questions need the right region; attention may pick the wrong one or colours may be ambiguous | bottom-up region features, finer grid |
| other object/scene/attribute wrong | 668 | 25.2 | 12.7 | “What is on the ceiling?” gt lights, e white; “What design is on the dress?” gt floral, e flowers | fine-grained recognition or reasoning beyond a frozen ImageNet encoder and a 20-epoch head | fine-tune the image encoder, a stronger pretrained vision-language encoder |


```json
{
 "unimodal_b_pred_yes_rate_on_yes_no": 0.3867735470941884,
 "fusion_simple_pred_yes_rate_on_yes_no": 0.5293921175684703,
 "fusion_improved_pred_yes_rate_on_yes_no": 0.49014696058784235,
 "gt_yes_rate_on_yes_no": 0.501002004008016,
 "counting_errors_off_by_one_share": 0.36029624669592186,
 "colour_top_confusions_gt_to_pred_3seed_counts": [
  [
   "black",
   "white",
   47
  ],
  [
   "brown",
   "white",
   42
  ],
  [
   "blue",
   "white",
   33
  ],
  [
   "white",
   "blue",
   32
  ],
  [
   "red",
   "white",
   28
  ],
  [
   "white",
   "red",
   27
  ],
  [
   "red",
   "black",
   26
  ],
  [
   "green",
   "white",
   23
  ]
 ]
}
```
