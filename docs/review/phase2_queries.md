# Phase 2 review: do these look like real searches?

**Who:** any team member · **Time:** about 15 minutes · **What to do:** read the two tables and note anything a
real shopper would *not* type, or a synonym pair that is wrong. Write notes at the bottom or tell Claude.
(This file is rebuilt by `python data/generate_search_logs.py`, so copy notes elsewhere before re-running.)

## 30 random searches from the simulated logs

Picked at random from the 50,000 logged searches, so common queries show up more often, as they would in a
real store. "Old search found" is how many products the old keyword search returned (0 = a zero-result search).

| # | Shopper typed | Kind | What they wanted | Old search found |
|---|---|---|---|---|
| 1 | `quartz watch` | described product | quartz watch | 583 |
| 2 | `womens shoes` | category | Women's Shoes | 334 |
| 3 | `sandals` | product type | sandal | 277 |
| 4 | `white mask` | colour + product | white mask | 6 |
| 5 | `fashion watch` | described product | fashion watch | 129 |
| 6 | `skincare products` | category | Skin Care Products | 31 |
| 7 | `tennis shoes` | described product | tennis shoe | 34 |
| 8 | `headphones` | product type | headphone | 1,110 |
| 9 | `womens pirse` | typo | purse, for women | 0 |
| 10 | `mens watch under 50` | several conditions | watch, for men, max $50 | 298 |
| 11 | `pocket watch` | product type | pocket watch | 76 |
| 12 | `jacket for women` | for men/women | jacket, for women | 37 |
| 13 | `womens shoes under 75` | several conditions | shoe, for women, max $75 | 276 |
| 14 | `my account` | help question | help with an order or account | 0 |
| 15 | `montessori toy` | described product | montessori toy | 82 |
| 16 | `boxerbriefs` | words run together | boxer brief | 0 |
| 17 | `headset` | product type | headset | 306 |
| 18 | `ladies boots` | for men/women | boot, for women | 7 |
| 19 | `knapsack` | everyday word | backpack | 7 |
| 20 | `melissa & doug puzzle` | brand + product | Melissa & Doug puzzle | 4 |
| 21 | `sneakers` | product type | sneaker | 305 |
| 22 | `sofa` | not sold here | a product the store doesn't sell | 6 |
| 23 | `shoes under $50` | price limit | shoe, max $50 | 759 |
| 24 | `gumboots` | everyday word | boot | 0 |
| 25 | `printer` | not sold here | a product the store doesn't sell | 0 |
| 26 | `desk lamp` | not sold here | a product the store doesn't sell | 0 |
| 27 | `popsockets phone grip under 15` | several conditions | PopSockets phone grip, max $15 | 10 |
| 28 | `wired earphones` | described product | wired earphone | 107 |
| 29 | `womens watch under 50` | several conditions | watch, for women, max $50 | 297 |
| 30 | `watch` | product type | watch | 1,986 |

## Synonym list (57 pairs)

Everyday words shoppers use that product titles rarely contain. The new search system uses this list; the old
one doesn't.

| Shopper says | Catalog word |
|---|---|
| trainers | sneaker |
| kicks | sneaker |
| tennis shoes | sneaker |
| gym shoes | sneaker |
| rucksack | backpack |
| knapsack | backpack |
| bookbag | backpack |
| trolley bag | luggage |
| roller bag | luggage |
| check in bag | luggage |
| pocketbook | purse |
| billfold | wallet |
| phone cover | case |
| mobile cover | case |
| cellphone case | case |
| screen guard | screen protector |
| battery pack | portable charger |
| notebook sleeve | laptop sleeve |
| jumper | sweater |
| hoody | hoodie |
| sweats | jogger |
| slacks | pant |
| tee shirt | t-shirt |
| undies | underwear |
| bathing suit | swimsuit |
| swimming costume | swimsuit |
| nightie | nightgown |
| pjs | pajama |
| sliders | slide |
| wellies | boot |
| gumboots | boot |
| stilettos | heel |
| wristwatch | watch |
| timepiece | watch |
| watch bracelet | watch band |
| moisturiser | moisturizer |
| sunblock | sunscreen |
| sun cream | sunscreen |
| face cleanser | cleanser |
| frying pan | pan |
| fry pan | pan |
| coffee machine | coffee maker |
| smoothie maker | blender |
| chopping board | cutting board |
| teddy bear | plush |
| soft toy | plush |
| stuffie | plush |
| building bricks | building set |
| jigsaw | puzzle |
| remote control car | rc car |
| knee support | brace |
| ankle support | brace |
| cycle | bike |
| in ear headphones | earbud |
| earpods | earbud |
| cans | headphone |
| purse for women | purse |

## Your notes

-
