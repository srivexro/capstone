# Phase 2 review: do these look like real searches?

**Who:** any team member · **Time:** about 15 minutes · **What to do:** read the two tables and note anything a
real shopper would *not* type, or a synonym pair that is wrong. Write notes at the bottom or tell Claude.
(This file is rebuilt by `python data/generate_search_logs.py`, so copy notes elsewhere before re-running.)

## 30 random searches from the simulated logs

Picked at random from the 50,000 logged searches, so common queries show up more often, as they would in a
real store. "Old search found" is how many products the old keyword search returned (0 = a zero-result search).

| # | Shopper typed | Kind | What they wanted | Old search found |
|---|---|---|---|---|
| 1 | `jeans` | product type | jeans | 86 |
| 2 | `screen protector` | product type | screen protector | 334 |
| 3 | `stuffie` | everyday word | plush | 0 |
| 4 | `bra for women` | for men/women | bra, for women | 38 |
| 5 | `womens tote bag` | for men/women | tote bag, for women | 247 |
| 6 | `laptop` | not sold here | a product the store doesn't sell | 1,107 |
| 7 | `return window` | help question | help with an order or account | 0 |
| 8 | `womens pants under 30` | several conditions | pant, for women, max $30 | 20 |
| 9 | `contact us` | help question | help with an order or account | 0 |
| 10 | `handbag umder $25` | typo | handbag, max $25 | 0 |
| 11 | `wellies` | everyday word | boot | 0 |
| 12 | `mens underwear` | for men/women | underwear, for men | 23 |
| 13 | `laptop charger` | described product | laptop charger | 217 |
| 14 | `black watch` | colour + product | black watch | 334 |
| 15 | `clutch for women` | for men/women | clutch, for women | 120 |
| 16 | `gaming laptop` | not sold here | a product the store doesn't sell | 38 |
| 17 | `watch` | product type | watch | 1,986 |
| 18 | `womens handbag` | for men/women | handbag, for women | 545 |
| 19 | `wallet` | product type | wallet | 197 |
| 20 | `battery pack` | everyday word | portable charger | 25 |
| 21 | `watch for men` | for men/women | watch, for men | 400 |
| 22 | `disney crossbody bag under 50` | several conditions | Disney crossbody bag, max $50 | 4 |
| 23 | `women's shoes` | category | Women's Shoes | 1,031 |
| 24 | `sun cream` | everyday word | sunscreen | 4 |
| 25 | `jabra` | brand | anything by Jabra | 12 |
| 26 | `shoes for women` | category | Women's Shoes | 334 |
| 27 | `bllue purse` | typo | blue purse | 0 |
| 28 | `return policy` | help question | help with an order or account | 0 |
| 29 | `bluetooth headphones` | described product | bluetooth headphone | 534 |
| 30 | `cuisinart pan` | brand + product | Cuisinart pan | 2 |

## Synonym list (54 pairs)

Everyday words shoppers use that product titles rarely contain. The new search system uses this list; the old
one doesn't.

| Shopper says | Catalog word |
|---|---|
| trainers | sneaker |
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
| in ear headphones | earbud |
| earpods | earbud |
| purse for women | purse |

## Your notes

-
