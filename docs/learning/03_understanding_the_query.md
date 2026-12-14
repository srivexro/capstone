# 03 Understanding the query

Before searching, the system works out what the shopper meant. Four steps, in this order:

```mermaid
flowchart LR
    A["Blak backpak for women under $40"] --> B["1 Clean up<br/>blak backpak for women under 40"]
    B --> C["2 Fix spelling<br/>black backpack for women under 40"]
    C --> D["3 Filters<br/>colour black, gender women, price up to 40<br/>left to search: backpack"]
    D --> E["4 Kind of search<br/>attribute search"]
```

Code: `app/search_engine.py`, functions `normalize_text`, `correct_query`, `extract_constraints` and
`predict_intent`. Notebook Phases 4 and 5.

## Step 1: clean up (normalising)

Makes different ways of typing the same thing look the same.

| Rule | Before | After |
|---|---|---|
| Lower case | `Blak Backpak` | `blak backpak` |
| Remove accents | `Fjällräven` | `fjallraven` |
| Possessive "s" | `women's` | `womens` |
| Symbols removed | `under $40` | `under 40` |
| Number stuck to a word | `under50` | `under 50` |

## Step 2: spelling correction (SymSpell)

**What it does.** For each word not in its dictionary, it looks for dictionary words that are one or two small edits
away (an edit is one letter added, removed, changed or swapped) and picks the most frequent.

**The dictionary** is built from the catalog itself: every word in titles, brands, product types and categories,
with title words counted ten times more than description words. That way ties go to product words: "wathc" becomes
"watch", not "match".

**Why SymSpell?** It is very fast. Instead of comparing a typo with every word, it precomputes the "deletes" of every
dictionary word ("watch" gives "atch", "wtch", "wach"...), so a lookup takes microseconds. That matters when the
whole search must finish in under 30 ms.

**Safety rules**, each added after a real mistake:

| Rule | Why | Example |
|---|---|---|
| Words of 5 letters or fewer: only 1 edit | at 2 edits a short typo is close to dozens of words | "hta" could become "hat", "bra", "tea" or "the" |
| Common English words are never changed | they are real words, not typos | "crib" stays "crib" (it was once turned into "rib") |
| Frequent words from the search log are added to the dictionary | shoppers ask for things the shop doesn't sell | "mower" stays "mower", so the search can say "not sold here" |
| Rare title words one edit from a much commoner word are removed | sellers make typos too | a title saying "headphnes" doesn't teach the dictionary a typo |

**Words typed together.** If a long word is not in the dictionary, SymSpell tries to split it into known words:
"runningshoes" becomes "running shoes". Brands glued to the next word are handled first: "jblheadphones" becomes
"jbl headphones".

**Result.** 95.1% of 410 test misspellings corrected (20 missed). Most misses are short typos that sit one edit
away from two real words, where the more common one wins: "sirt" becomes "shirt" when the shopper meant "skirt",
"seaker" becomes "sneaker" instead of "speaker". A few are typos that are themselves English words, so they are
left alone ("cain" for "chain"). Switching spelling correction off costs more ranking quality than removing any other
part (nDCG 0.86 to 0.69).

## Step 3: filters (constraint extraction)

The system pulls out the conditions in the query and turns them into filters that every result must meet.

| Condition | How it is found | Examples |
|---|---|---|
| Price | word patterns | "under 40", "below $50", "less than 30 dollars", "between 50 and 100", "over 200" |
| Brand | the brand list learned from titles (guide 02) | "lego", "jbl", "sony" |
| Colour | a list of colour words, with aliases | "black", "gray" becomes "grey", "rose gold" |
| Gender | a word list | "women", "womens", "ladies", "men", "mens", "boys" |

What is left after removing the conditions and filler words ("for", "the", "best") is the **core**: the product
itself. In the example, the core is just "backpack". This matters later: the meaning-based search looks for
"backpack", not "black backpack for women under 40", so the word "black" can't pull in black products of the wrong
kind.

**Why hard filters?** A shopper who says "under 40" means it. Showing a $90 backpack wastes their time. If the
filters together leave nothing, a later step relaxes them one by one (guide 04).

## Step 4: the kind of search (FastText intent classifier)

**The five kinds**

| Intent | Example | Share of training queries |
|---|---|---|
| `product_search` | "running shoes", "toys" | 46% |
| `attribute_search` (colour or gender) | "black backpack", "sandals for women" | 29% |
| `price_filter` | "backpack under 40" | 19% |
| `brand_search` | "lego" | 5% |
| `non_product_service_query` (help question) | "track my order" | 0.7% |

**What FastText is.** A small text classifier from Facebook Research. It turns each word, and each pair of
neighbouring words, into a short list of numbers, averages them, and picks the most likely class. It trains in
seconds and answers in microseconds. The production model is compressed ("quantized") to 1.7 MB.

**Two design choices to explain in the viva**

1. **Brands are hidden from the model.** It sees "brandname headphones", not "sony headphones". It can't know every
   brand, and the brand list already does that job. This way it learns the pattern "brand plus product".
2. **Train and test are split by clean query.** "wathc" and "watch" always fall on the same side, otherwise the test
   would partly measure memory instead of understanding.

**Result on 1,275 test queries**

| Intent | Precision | Recall | F1 | Test queries |
|---|---|---|---|---|
| product | 0.98 | 0.98 | 0.98 | 580 |
| attribute | 0.98 | 0.99 | 0.98 | 340 |
| price | 1.00 | 1.00 | 1.00 | 257 |
| brand | 0.98 | 0.97 | 0.97 | 87 |
| help question | 1.00 | 0.55 | 0.71 | 11 |
| **macro average** | 0.99 | 0.90 | **0.93** | |
| accuracy | | | **98.3%** | |

- **Precision**: of the queries the model put in a class, the share that really belong there.
- **Recall**: of the queries that really belong to a class, the share the model found.
- **F1**: one number that balances the two (their harmonic mean).
- **Macro F1**: the plain average of the five F1 scores, so the small help-question class counts as much as the
  big product class. That is why it (0.93) is lower than accuracy (98.3%).

**The weak class and the fix.** Help questions are only 42 of the 6,374 training queries, and the model alone finds
6 of the 11 in its test set ("track package" and "delivery time" are missed). So a **rule layer** runs first: if the
query contains help words ("refund", "track", "return", "delivery", "password"...) and no product words, it goes
straight to the matching help page. With the rules, 97% of help questions reach the right page.

**Safety checks on the model's answer**

| Check | Why |
|---|---|
| A query with product words is never sent to help on the model's word alone | sending "return policy" to help is fine; sending "black backpack" there loses a sale |
| Confidence under 0.6: fall back to rules based on the filters found | a guess shouldn't change the results |
| "brand search" needs a brand to have been found; "price filter" needs a price | the label must agree with what was extracted |

**What the intent is used for.** It routes help questions away from the product search, and it is reported in
every API answer and counted in Grafana, so the shop can see the mix of searches. The filters themselves come from
step 3, not from the intent.

## The help pages

| Words in the query | Page |
|---|---|
| refund | /help/refunds |
| return, policy, warranty | /help/returns |
| track, order, cancel, package, status | /help/orders |
| payment, billing, promo, coupon | /help/payments |
| shipping, delivery, address | /help/delivery |
| exchange | /help/exchange |
| account, login, password | /help/account |
| customer service, support, contact | /help/contact |
