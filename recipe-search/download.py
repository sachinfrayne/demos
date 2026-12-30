"""Step 1: get the recipes and their ratings, 220 MB in two files.

Food.com recipes and reviews from https://huggingface.co/datasets/everyinfra/food-com-recipes-user-reviews.
The recipes belong to Food.com and the cooks who shared them. Keep your copy for trying this demo, and do not publish it.
"""

import urllib.request

from tqdm import tqdm

from config import DATA

SOURCE = "https://huggingface.co/datasets/everyinfra/food-com-recipes-user-reviews/resolve/main/data/"


def run():
    DATA.mkdir(exist_ok=True)
    for name in ("RAW_recipes.parquet", "RAW_interactions.parquet"):
        path = DATA / name
        if path.exists():
            continue
        part = path.with_suffix(".part")
        with urllib.request.urlopen(SOURCE + name, timeout=60) as r, part.open("wb") as f, \
                tqdm(total=int(r.headers.get("Content-Length", 0)), unit="B", unit_scale=True, desc=name) as bar:
            while block := r.read(1 << 20):
                f.write(block)
                bar.update(len(block))
        part.rename(path)
    print("recipes and ratings are in data/")
