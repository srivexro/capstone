# 05 One query, end to end

Every member should be able to tell this story from memory. It follows one real query through every step, with
the values the system actually produced. To reproduce them, run the notebook up to "Building the search engine",
then `show("Blak backpak for women under $40", 10)`.

**The query:** `Blak backpak for women under $40`

## With the old search

The old search requires every word to appear in a product's title, brand or category, spelled as typed. No title
contains "blak" or "backpak".

**Result: 0 products. Empty page.**

## With the new search

### 1. Clean up

```
Blak backpak for women under $40   ->   blak backpak for women under 40
```
Lower case, and the "$" removed.

### 2. Fix spelling (SymSpell)

```
blak     -> black       (1 edit: add "c")
backpak  -> backpack    (1 edit: add "c")
for, women, under, 40   unchanged (known words, or numbers)
```
Corrected query: `black backpack for women under 40`

### 3. Filters

| Found | Filter |
|---|---|
| "under 40" | price at most $40 |
| "black" | colour black |
| "women" | gender women (products for women, unisex or anyone) |
| "for" | filler word, ignored |

Left to search for (the core): **backpack**

### 4. Kind of search (FastText)

The model sees `black backpack for women under 40` and answers **attribute search**, with 74% confidence. No help
words, so it is not sent to the help page.

### 5. Apply the filters

| Filter alone | Products passing |
|---|---|
| colour black | 1,535 |
| for women, unisex or anyone | 12,990 |
| price up to $40 | 10,358 |
| **all three together** | **791 of 16,000** |

Everything below happens only among these 791.

### 6. Find candidates

- **Keywords.** "backpack" is expanded with its synonyms: rucksack, knapsack, bookbag. 93 of the 791 products
  contain one of them and are a backpack by type.
- **Meaning.** "backpack" is turned into 384 numbers. Qdrant returns the 100 nearest of the 791. Their similarity
  ranges from 0.50 to 0.68; 77 are above the 0.55 bar.

### 7. Relevance gate

A product stays if it is a keyword match, or a meaning match at 0.55 or more. **98 products pass.** None needed
relaxing, so recovery is not used.

### 8. Score and rank

For each of the 98: relevance = 0.6 x meaning + 0.4 x keywords, then final = 0.70 x relevance + 0.15 x in stock +
0.15 x popularity. The top five:

| # | Product | Price | Meaning | Keywords | Relevance | In stock | Popularity | Final |
|---|---|---|---|---|---|---|---|---|
| 1 | Black Leather Laptop Backpack for Men Women School College... | $28.99 | 0.622 | 0.926 | 0.743 | 1 | 0.690 | 0.774 |
| 2 | Black School Backpack for Girls Lightweight College High School... | $18.86 | 0.616 | 0.897 | 0.728 | 1 | 0.758 | 0.773 |
| 3 | 17.3 Inch Laptop Backpack, School Backpacks for teen boys, College... | $27.99 | 0.677 | 0.772 | 0.715 | 1 | 0.740 | 0.762 |
| 4 | Bicycle Backpack 12L Unisex Nylon Waterproof Bicycle Shoulder... | $35.99 | 0.615 | 1.000 | 0.769 | 1 | 0.484 | 0.761 |
| 5 | abshoo Big Student Laptop Backpack For College Women Middle... | $39.99 | 0.635 | 0.765 | 0.687 | 1 | 0.790 | 0.749 |

**Check the first row by hand** (a good viva exercise):

```
relevance = 0.6 x 0.622 + 0.4 x 0.926 = 0.373 + 0.370 = 0.743
final     = 0.70 x 0.743 + 0.15 x 1 + 0.15 x 0.690 = 0.520 + 0.150 + 0.104 = 0.774
```

**Something to notice.** Product 4 has the best relevance (0.769) but drops to fourth because fewer people buy it
(popularity 0.484). Product 2 is slightly less relevant than product 1 but nearly ties because it is more popular.
That is the popularity weight at work: it reorders near-ties, it doesn't override relevance.

All five are black, cost under $40 and are for women or unisex, because the filters guarantee it.

### 9. The answer

The API returns the top 10 with an explanation:

```json
{
  "original_query": "Blak backpak for women under $40",
  "corrected_query": "black backpack for women under 40",
  "corrections": {"blak": "black", "backpak": "backpack"},
  "intent": "attribute_search",
  "constraints": {"color": "black", "gender": "women", "price_max": 40.0},
  "relaxed_constraints": [],
  "recovery_steps": ["spelling_correction", "synonym_expansion"],
  "recovery_applied": true,
  "result_count": 10,
  "products": ["... ten products ..."]
}
```

`recovery_applied: true` means the old search would have shown nothing for this query. Grafana counts these as
"recovered searches".

**Time taken:** 18.8 ms on the laptop, under the 30 ms target.

## The same story in one table

| Step | Old search | New search |
|---|---|---|
| Reads "blak backpak" | as typed: no match | as "black backpack" |
| Understands "for women under $40" | as words to match | as filters |
| Knows a rucksack is a backpack | no | yes (synonyms and meaning) |
| Results | 0 | 98 candidates, top 10 shown |
| Business outcome | lost sale | a chance to sell |

## Three other endings to know

| Query | What happens |
|---|---|
| "track my order" | Help words and no product words: sent to /help/orders, no product search |
| "lawn mower" | Nothing passes the gate, no filters to relax: "not sold here", logged as unmet demand |
| "red lego under 5" | Nothing passes; price filter dropped, then colour; LEGO sets from $7.99 shown with a note |
