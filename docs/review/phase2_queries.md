# Phase 2 review: do these look like real searches?

**Who:** any team member · **Time:** about 15 minutes · **What to do:** read the two tables and note anything a
real shopper would *not* type, or a synonym pair that is wrong. Write notes at the bottom or tell Claude.
(This file is rebuilt by `python data/generate_search_logs.py`, so copy notes elsewhere before re-running.)

## 30 random searches from the simulated logs

Picked at random from the 50,000 logged searches, so common queries show up more often, as they would in a
real store. "Old search found" is how many products the old keyword search returned (0 = a zero-result search).

| # | Shopper typed | Kind | What they wanted | Old search found |
|---|---|---|---|---|
| 1 | `racket` | product type | racket | 25 |
| 2 | `washing machine` | not sold here | a product the store doesn't sell | 1 |
| 3 | `knapsack` | everyday word | backpack | 7 |
| 4 | `watch strap` | product type | watch strap | 533 |
| 5 | `gym shoes` | everyday word | sneaker | 16 |
| 6 | `wrok boots` | typo | work boot | 0 |
| 7 | `mens shoes` | category | Men's Shoes | 288 |
| 8 | `work boots` | described product | work boot | 77 |
| 9 | `return policy` | help question | help with an order or account | 0 |
| 10 | `track package` | help question | help with an order or account | 0 |
| 11 | `printer` | not sold here | a product the store doesn't sell | 0 |
| 12 | `ear tip less than 10 dollars` | price limit | ear tip, max $10 | 11 |
| 13 | `return policy` | help question | help with an order or account | 0 |
| 14 | `method soap` | brand + product | Method soap | 3 |
| 15 | `black crossbody` | colour + product | black crossbody | 33 |
| 16 | `black erbuds` | typo | black earbud | 0 |
| 17 | `compressionsocks under $20` | words run together | compression sock, max $20 | 0 |
| 18 | `knee high boots` | described product | knee high boot | 53 |
| 19 | `toys and games` | category | Toys & Games | 1,005 |
| 20 | `bifold wallet` | described product | bifold wallet | 13 |
| 21 | `socks under 20 dollars` | price limit | sock, max $20 | 185 |
| 22 | `wellies` | everyday word | boot | 0 |
| 23 | `mens pajamas` | for men/women | pajama, for men | 10 |
| 24 | `goldwatch` | words run together | gold watch | 0 |
| 25 | `black earbuds` | colour + product | black earbud | 264 |
| 26 | `apply promo code` | help question | help with an order or account | 0 |
| 27 | `sneakers` | product type | sneaker | 305 |
| 28 | `watch` | product type | watch | 1,986 |
| 29 | `mosiso` | brand | anything by MOSISO | 17 |
| 30 | `billfold` | everyday word | wallet | 0 |

## Synonym list (55 pairs)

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
| cycle | bike |
| in ear headphones | earbud |
| earpods | earbud |
| purse for women | purse |

## Your notes

-
