# 08 Viva questions

Likely questions with model answers, grouped by the member who should answer first. Anyone may be asked anything,
so read all of them. Answer out loud before reading the model answer. Keep answers short: say the point, give one
number, stop. If the examiner wants more, they will ask.

Owners (see guide 10): **Member 1** problem, data and business case. **Member 2** query understanding, retrieval
and ranking. **Member 3** system, evaluation and demo.

## Everyone: the opening questions

**Q1. Explain your project in one minute.**
Online shoppers often search and get an empty page or the wrong products, mostly because of typos, unusual wording
or filters the search doesn't understand. On a simulated log of 50,000 searches over a real Amazon catalog of 16,000
products, the old keyword search left 16% of searches empty. We built a search that corrects spelling, understands
filters like "under $40", matches by meaning as well as keywords, and answers honestly when the shop doesn't sell
something. On held-out test queries it raises nDCG@10 from 0.55 to 0.86 and cuts empty pages for products the shop
sells from 24.5% to 1.1%. It answers within 30 ms and runs in Docker with monitoring and a business dashboard. The
business case pays back if conversion rises by just 0.056 percentage points.

**Q2. What is the business problem in money terms?**
A search that fails usually means a lost sale: the shopper already wanted to buy. Problem Statement 13 puts the
cost at up to 15% of sales. In our log, 16.2% of searches ended empty and 42.2% ended with no click.

**Q3. What is real and what is simulated?**
Real: the 16,000 Amazon products and all their data, and both searches' results, which are computed. Simulated: the
shoppers' searches, clicks and purchases, and stock status. So all business figures are offline estimates.

**Q4. What did you build yourselves and what did you reuse?**
We reused standard open-source tools: SymSpell, FastText, Sentence-Transformers, Qdrant, FastAPI, Prometheus,
Grafana, Streamlit. We designed how they fit together and built the rest ourselves: query understanding, the
filters, the relevance gate, recovery, ranking, the log simulation, the automatic judge, the evaluation and the
business model.

**Q5. How did you use AI in this project?**
An AI assistant helped write code and draft documentation, and an AI graded a sample of results to check our
automatic judge. The team chose the problem framing, the dataset and categories, the business assumptions and the
cautious scenarios, and checked every number against the outputs. Section 18 of the final report lists it.

## Member 1: problem, data and business case

**Q6. Why this dataset?**
It is real, recent (2023), in English and USD, has an open licence (ODC-By), and contains a real sales signal: units
bought last month. That lets popularity come from real data rather than invented numbers.

**Q7. Why only 16,000 products?**
Speed and clarity. 16 everyday categories that anyone can judge, 1,000 each. The search must answer in under 30 ms
on a laptop. The method doesn't depend on size: Qdrant and BM25 handle millions of products in production.

**Q8. How did you clean the data?**
From 1.43 million listings: keep 16 categories (182,234), drop zero prices, very short titles, non-English titles,
duplicate titles and extreme prices (168,661), then sample 1,000 per category with a fixed seed.

**Q9. The dataset has no brand or colour. How do you filter by them?**
We read them from the title. A word that starts many titles and rarely appears elsewhere is a brand. It works for
electronics (45% of headphones have a brand found) but not fashion, where titles rarely start with the brand. Overall
82% of products have no brand found, so we apply the brand filter only where a brand is known.

**Q10. Why simulate the search logs? Isn't that a weakness?**
No shop publishes search logs; they are private customer data. It is a limitation, so we made it as honest as we
could: queries are built from the real catalog, the old search's results are really computed for every query, and
clicks depend on how relevant each result is. What stays a model is how likely shoppers are to click and buy. We say
"simulated" next to every business number.

**Q11. How does the simulation create realistic queries?**
It builds queries from real product types, brands, colours and prices, then adds realistic problems in planned
shares: typos (9%), everyday words like "trainers" (7%), unsold products (6%), help questions (3%), words typed
together (2%). A few queries are very common and most are rare, as in real logs: the top 1% make up 35% of searches.

**Q12. Couldn't you make the old search look bad on purpose?**
The old search is an ordinary "every word must match" keyword search, typical of a basic shop. Its 16.2% empty rate
is measured, not set. Both searches face the same queries, and the judge grades both with the same rules.

**Q13. What did the catalog analysis tell you?**
Cheap, well-rated products sell most: under $10 with 4.5 stars or more, about 680 units a month; over $100 under 4
stars, about 3. Best sellers are 1.3% of products and sell about 11 times more. That's why ranking includes
popularity.

**Q14. Does a discount cause more sales?**
Our data shows they go together (over 40% off: about 520 units a month; no discount: about 210), but that's a
correlation. Sellers may discount products that already sell.

**Q15. Why are searches empty? Who owns each cause?**
Spelling 54%, help questions 18%, words typed together 12%, unsold products 10%, everyday words 3%, filters too
narrow 2%. Search fixes spelling, glued words, wording and filters. Help questions belong to customer service. Unsold
products are a buying-team signal.

**Q16. How do you get from better rankings to more sales?**
A click model: shoppers look at each position with decreasing probability (0.85 per step down), click and buy with
probabilities that rise with relevance. We set two scale factors so the old search reproduces the log's
click-through (57.8%) and conversion (9.6%), then apply them to the new search. Conversion rises to 11.97%.

**Q17. Walk me through the ROI.**
5 million searches a month x 2.37 points lift x 25% assumed real = 29,625 extra orders. x $29.53 average order =
$874,826 extra sales. x 12% margin = $104,979 profit, minus $5,000 running cost = $99,979 a month. Build cost $60,000
pays back in 0.6 months. 12-month ROI 950%.

**Q18. 950% ROI sounds too good to be true.**
Agreed, which is why we lead with break-even, not ROI. The system covers a year of costs if conversion rises by
0.056 points, about 1/40 of the simulated gain. Even if the simulation overstates the gain many times over, the
investment holds. The A/B test only has to show the real lift is above that bar.

**Q19. Why only 25% of the gain in the Base case?**
Offline tests usually overstate live results, and some shoppers would have found the product by browsing anyway.
Our simulated sales gain (+25%) is also larger than the 15% the problem statement says poor search costs. So we
assume only 10%, 25% or 50% is real.

**Q20. Where do $60,000 and $5,000 a month come from?**
Our estimates for a mid-size shop: a small team for about three months, plus integration, testing and an A/B test.
Running: about $1,500 servers, Qdrant and monitoring, plus about $3,500 part-time upkeep. They are in
`outputs/roi_assumptions.csv`, and the dashboard calculator lets anyone change them.

**Q21. Which assumption matters most?**
The five revenue inputs matter equally, because profit is their product: halving any one drops ROI from 950% to 425%.
Halving a cost raises ROI to 1,300%. The real uncertainty is how much of the gain is real, which the A/B test
measures.

**Q22. Why $29.53 as the order value?**
It's the median price of products bought in the simulated click log. We used the median so a few expensive
purchases don't inflate it.

**Q23. What would you recommend to management?**
Roll out in stages, starting with spelling correction and filters (most of the gain, low risk). Run an A/B test with
success set at 0.085 points (the Conservative break-even). Send help questions to the help pages. Give the buying
team a weekly unmet-demand report: "lawn mower" was searched 229 times.

**Q24. What are the main risks?**
That the simulated gain doesn't appear live (handled by the A/B test), that the gate hides products the shop sells
(1.1% of answerable queries, monitored), spelling correction changing real words (common words are protected), and
speed (28.8 ms against 30, little room).

## Member 2: query understanding, retrieval and ranking

**Q25. Walk me through what happens to one query.**
"Blak backpak for women under $40". Cleaned to lower case without the "$". SymSpell corrects "blak" and "backpak".
Filters: black, women, up to $40, leaving "backpack". FastText says attribute search. 791 products pass the filters.
Keyword search with synonyms finds 93, meaning search the 100 nearest; 98 pass the gate. Ranked by 0.70 relevance +
0.15 stock + 0.15 popularity. About 19 ms. The old search shows nothing.

**Q26. How does SymSpell work, and why it?**
It finds dictionary words within one or two edits of the typo and picks the most frequent. It precomputes deleted
versions of every dictionary word, so a lookup is a quick table match instead of comparing with every word. That
speed matters for a 30 ms budget.

**Q27. Where does the spelling dictionary come from?**
The catalog: every word in titles, brands, types and categories, with title words weighted ten times more than
description words. Frequent log words that aren't typos are added ("mower"), so they aren't corrected into catalog
words.

**Q28. What goes wrong with spelling correction?**
It can change real words. "crib" was once corrected to "rib", so common English words are never changed. Words of
five letters or fewer get only one edit. Accuracy is 95.1% on 410 test misspellings. Most of the 20 misses are short typos close to two
real words: "sirt" becomes "shirt" when the shopper meant "skirt".

**Q29. How do you handle "runningshoes"?**
If a long word isn't in the dictionary, SymSpell tries splitting it into known words: "running shoes". Brands glued
to a word are tried first: "jblheadphones" becomes "jbl headphones".

**Q30. What is FastText and why use it?**
A small text classifier that averages word and word-pair vectors. It trains in seconds, predicts in microseconds,
and the compressed model is 1.7 MB. A large language model would be far slower and costlier for a five-class job.

**Q31. Accuracy is 98.3% but macro F1 is 0.93. Why the gap?**
Macro F1 averages the five classes equally. The help-question class is tiny (11 test queries) and the model alone
finds 6, so its F1 is 0.71 and pulls the average down. Accuracy is dominated by the big classes.

**Q32. So help questions are poorly handled?**
Not in the system. A rule layer runs first: help words and no product words go straight to the help page. With rules,
97% of test help questions reach the right page. The model is a backup, and it is never allowed to send a query with
product words to help.

**Q33. Why hide brand names from the intent model?**
It can't learn every brand, and the brand list already finds them. Replacing the brand with a placeholder teaches it
the pattern "brand plus product" rather than memorising names.

**Q34. How did you avoid leaking test data into training for the intent model?**
We split by the clean query, so "wathc" and "watch" always land on the same side. Otherwise the test would partly
measure memory.

**Q35. Why are filters hard rules, not just ranking hints?**
"Under $40" is a clear instruction; a $90 result wastes the shopper's time. If filters leave nothing, we relax them
one at a time and say so.

**Q36. What is an embedding?**
A list of numbers (384 here) that represents a text's meaning. Texts with similar meanings get similar numbers, even
with no shared words: "sneakers for women" and "women's running shoes" score 0.78 out of 1.

**Q37. Which embedding model, and why?**
`multi-qa-MiniLM-L6-cos-v1` from Sentence-Transformers. It was trained to match short questions with longer answers,
which fits queries and product titles, and it is small enough for a laptop CPU.

**Q38. What does DPR-style bi-encoder mean?**
Query and product are encoded separately. Product vectors are computed once in advance; at search time only the
query is encoded. That's what makes it fast. DPR is the paper that made the approach popular.

**Q39. Why embed only "backpack" and not the whole query?**
The filters already guarantee black, women's, under $40. Embedding "black" would make black products of other kinds
look similar.

**Q40. Why Qdrant and not Pinecone?**
Open source, runs locally and in Docker with no account or fee, and filters on product fields inside the search, so
we get the 100 nearest among products that already pass the filters.

**Q41. What is BM25?**
The standard keyword score. A product scores higher if it contains the query words, especially rare ones, and if its
text is short, so the match isn't diluted.

**Q42. Why do you need keywords if you have meaning search?**
Keywords are precise for brands, model numbers and exact product words; meaning search catches different wording.
Each covers the other's gaps. Relevance = 0.6 x meaning + 0.4 x keywords.

**Q43. What is the relevance gate and why is it needed?**
Meaning search always returns a "nearest" product, even for "lawn mower" in a shop with no garden tools. The gate
keeps only keyword matches whose head word fits the product type, or meaning matches at 0.55 or above. Without it, no
unsold test product got an honest answer; with it, 80% did.

**Q44. How did you choose 0.55?**
On the dev half only, with a rule fixed beforehand: at most 1% of answerable queries may come back empty, then catch
as many unsold products as possible. The test half was never used for tuning.

**Q45. What happens when nothing passes?**
Relax the price filter (ranking nearest prices first), then colour, then brand, then gender. If still nothing,
answer "not sold here" and log the query as unmet demand.

**Q46. Why these ranking weights?**
Relevance must dominate (0.70); stock and popularity only break near-ties (0.15 each). It's a business choice, not a
learned result. Learning weights would need real click data.

**Q47. Popularity shows no gain in your tests. Why keep it?**
The judge grades relevance from facts, not popularity, so offline it can't show value (0.864 with, 0.868 without).
Real shoppers do prefer products others buy, which is why it should be tested live. It's a modest 15% weight.

**Q48. Your meaning-based search doesn't improve nDCG either. Why keep it?**
Its value is fewer empty pages: without it, 2.6% of answerable test queries come back empty; with it, 1.1%. It finds
products for wording that no list covers. We report the nDCG result honestly: no significant difference.

**Q49. Sentence-Transformers only beat TF-IDF by 0.02. Is that significant?**
Borderline: p = 0.04, but the 95% interval runs from −0.003 to 0.042, so it touches zero. We call it small and
borderline. TF-IDF is also twice as slow in our tests and can't handle new wording.

**Q50. Why is "rucksack" vs "backpack" only 0.26?**
The model is weaker on less common British words. That's why we keep a checked synonym list next to it: "backpack"
also searches "rucksack", "knapsack" and "bookbag".

## Member 3: system, evaluation and demo

**Q51. Describe the architecture.**
The shop website calls a FastAPI service, which runs the pipeline and asks Qdrant for vectors. Prometheus collects
the API's counters every 15 seconds and Grafana shows them live. Streamlit is the business dashboard. All of it runs
in Docker with one command.

**Q52. Why FastAPI?**
It validates every request, generates API documentation automatically (at `/docs`), and is fast. Bad input like an
empty query or `top_k` above 50 gets a clear 422 error.

**Q53. What does Docker give you?**
The same environment everywhere: code, libraries, model and data in containers. Anyone can start the full stack with
one command and get the same results.

**Q54. How fast is it, and how did you measure it?**
We sent 600 logged searches to the running Docker stack. 95 of 100 finish within 28.8 ms inside the pipeline, against
a 30 ms target; the middle search takes 22.3 ms; with the network round trip, 33.3 ms.

**Q55. Did you have any performance problems?**
Yes. In Docker, p95 was first 78 ms. The maths libraries started one thread per core for tiny calculations, and
coordinating them cost more than the work. Limiting them to one thread brought it to 28.8 ms.

**Q56. What do you monitor and why split by reason?**
Requests, zero results by reason, recovered searches, search kinds, latency and errors. A rise in "not sold here" is a
business signal; a rise in errors is a technical problem. One combined number would hide that.

**Q57. Why Grafana and Streamlit, not Power BI?**
The problem statement names Grafana; the course asks for a dashboard. Grafana serves operations, Streamlit serves
business users. Both read live data in the same Docker stack, with no manual exports.

**Q58. How do you know which results are relevant?**
An automatic judge grades every product 0, 1 or 2 against what the simulated shopper wanted, using only catalog
facts. It never sees either search's results, so it treats both equally.

**Q59. Isn't the judge biased towards your system?**
It doesn't know which system produced a result. We also checked it: an AI graded 540 results without seeing the
judge's grades and agreed 94% on relevant or not. The disagreements show the judge is slightly generous with word
matches of the wrong meaning, so our precision is slightly high.

**Q60. Kappa is only 0.59. Is that bad?**
It's moderate. Kappa subtracts agreement expected by luck, and almost every result is relevant, so luck alone gives
high agreement. Raw agreement is 94%.

**Q61. Explain nDCG simply.**
A 0 to 1 score for whether the best products appear first. Exact matches count more than partial ones, and higher
positions count more. 1 means the perfect order.

**Q62. How do you know the improvement isn't luck?**
A paired bootstrap: resample the 327 test queries 2,000 times and recompute the difference. The nDCG gain of 0.317 has
a 95% interval of 0.272 to 0.368, never near zero; p below 0.001.

**Q63. What is an ablation and what did it show?**
Switching parts off one at a time. Spelling correction matters most: removing it drops nDCG from 0.864 to 0.693.
Filters next (0.782), then synonyms (0.826).

**Q64. Why split dev and test?**
So we tune on one half and report on the other, like practice questions and an exam. Reporting on tuning data would
overstate results.

**Q65. Where is your system weakest?**
New everyday words no list covers (nDCG 0.17 on 8 queries) and unsold products that share a word with something the
shop sells (75% caught). The unsold and help sets are small (25 and 29 queries), so those rates are uncertain.

**Q66. How do you know the code works?**
100 automated tests cover the API, query understanding, search behaviour, metrics and the ROI maths. They run with
`pytest`.

## Tricky questions

**Q67. Your results come from data you generated. Isn't this circular?**
Partly, and we say so. The judge and the simulation share the shopper's intent, but neither sees the search code,
and the old search is graded with the same rules. The catalog is real. An independent AI check agreed 94%. The real
test is live: that's why we recommend an A/B test against a low bar.

**Q68. Would this work on a catalog of 10 million products?**
The method would, with standard scaling: Qdrant and Elasticsearch are built for that. Embedding would run in batches,
and latency would need re-measuring. We didn't test at that scale.

**Q69. Why not use a large language model for everything?**
Cost and speed. An LLM call takes hundreds of milliseconds and costs money per search; our pipeline takes about 20 ms
on a CPU. Each step here is a small, well-understood problem.

**Q70. What would you do with three more months?**
Real logs and a live A/B test; human relevance labels; train the embedding model on real queries and clicks; grow
the synonym list from the empty-search log; learn ranking weights from clicks.

**Q71. The simulated gain is +25% sales, more than the 15% the problem statement says is lost. Contradiction?**
Yes, which is why we don't claim it. We assume only 10 to 50% of it is real, and we argue from break-even.

**Q72. What if the A/B test shows no lift?**
Then we'd look at which searches did worse, by kind of query, using the Grafana breakdown. Spelling correction and
help routing are low-risk improvements that should help regardless. If even 0.085 points isn't reached, the
investment doesn't pay and we'd say so.

**Q73. What did you learn?**
Most search failures are simple (typos, filters), and fixing them gives most of the gain. Sophisticated parts like
meaning search help less than expected but fill specific gaps. And a search must know when to say "we don't sell
this".
