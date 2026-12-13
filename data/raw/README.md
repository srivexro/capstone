# Raw data (not in git)

Put the two files from the Kaggle download here:

- `amazon_products.csv` (376 MB, 1,426,337 products)
- `amazon_categories.csv` (248 categories)

**Source:** "Amazon Products Dataset 2023 (1.4M Products)" by asaniczka, Kaggle:
https://www.kaggle.com/datasets/asaniczka/amazon-products-dataset-2023-1-4m-products
Scraped from amazon.com in September 2023.

**Licence:** Open Data Commons Attribution License (ODC-By) v1.0. We may use, adapt and share the data,
provided we credit the source as above.

Then run `python data/prepare_catalog.py` to build `data/products.csv`.
