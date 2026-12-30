"""Read the recipes and work out their labels: vegetarian, no nuts, cheap, and so on.

The labels come from tags, ingredients, and nutrition figures that people typed. They are sometimes wrong,
so nobody should rely on them for an allergy.
"""

import ast
import re

import duckdb

from config import DATA

# Ingredients that rule a label out. Each list has exceptions: coconut milk is not dairy, rice flour has no gluten.
MEAT = r"chicken|beef|pork|bacon|ham|hams|turkey|lamb|veal|sausages?|pepperoni|prosciutto|salami|chorizo|steaks?|duck|goose|venison|fish|salmon|tuna|cod|halibut|tilapia|anchov\w*|shrimps?|prawns?|crab|crabmeat|lobster|clams?|mussels?|oysters?|scallops?|squid|gelatin|lard|worcestershire sauce|meatballs?|hot dogs?|frankfurters?|kielbasa|oxtails?|rabbit|liver|jell-?o|gelatine|marshmallows?|bouillon( cubes?)?"
VEGGIE_WORD = r"vegetable|pudding|vegetarian|vegan|meatless|veggie|imitation|soy|tofu|substitute"
EGG_HONEY = r"eggs?|egg whites?|egg yolks?|honey|mayonnaise"
DAIRY = r"milk|buttermilk|butter|margarine|cheese\w*|cream|creme|yogurt|yoghurt|half-and-half|ghee|whey|custard|ice cream|parmesan|mozzarella|cheddar|feta|ricotta|gouda|brie|mascarpone|velveeta|romano|asiago|gruyere|provolone|queso|dulce de leche|milk chocolate|white chocolate|butterscotch\w*|caramels?|cool whip|whipped topping|colby|swiss(?! chard| steak)|monterey jack|pepper jack|havarti|neufchatel|kefir|paneer|cheez whiz|chocolate chips|candy bars?|pesto|ranch|alfredo|(lemon|lime|cheese) curds?|curds"
NOT_DAIRY = r"(coconut|almond|soy|soya|rice|oat|cashew|hemp) (milk|cream|butter|yogurt)|(peanut|apple|almond|cashew|nut|cocoa|pumpkin) butter|cream of (tartar|coconut)|(non-?dairy|dairy-free|vegan|soy|tofu)[\w -]*|bean curds?|butter(nut| beans?| lettuce)[\w -]*"
GLUTEN = r"(all-purpose |bread |cake |plain |self[- ]rising |whole wheat |pastry )?flours?|wheat|bread\w*|breadcrumbs?|pasta|spaghetti|noodles?|macaroni|lasagna|linguine|fettuccine|penne|rigatoni|orzo|ravioli|tortellini|couscous|bulgur|barley|rye|semolina|farina|seitan|soy sauce|soya sauce|teriyaki sauce|hoisin sauce|worcestershire sauce|crackers?|cookies?|crumbs?|croutons?|biscuits?|buns?|rolls?|bagels?|pitas?|pita|tortillas?|phyllo|filo|puff pastry|pastry|pie crusts?|pie shells?|pizza dough|dough|cake mix|baking mix|bisquick|pancake mix|brownie mix|beer|ale|stout|malt\w*|cereal|oats|oatmeal|cream of \w+ soup|condensed \w+( \w+)? soup|gravy mix|stuffing\w*|graham\w*|pretzels?|wontons?|egg rolls?|\w*wafers?|muffins?|cakes?|pizza crusts?|crusts?|oyster sauce|brownies?|doughnuts?|(onion|noodle|mushroom) soup mix|baguettes?|ciabatta|croissants?|sourdough|brioche|challah|focaccia|naan|chapatis?|lavash|panko|toasts?|breadsticks?|matzoh?s?|saltines?|triscuits?|ritz|ladyfingers?|waffles?|pancakes?|vermicelli|fusilli|rotini|ziti|farfalle|manicotti|cannelloni|tagliatelle|pappardelle|bucatini|ditalini|angel hair|bow ties?|gnocchi|ramen|udon|spaetzle|farro|spelt|kamut|freekeh|(oat|wheat) bran|wheat germ|licorice|sandwich\w*|strudels?|dumplings?|pie|candy bars?"
# Ingredients that taste hot. "Not spicy" keeps clear of all of them, not only of recipes that call themselves spicy.
HEAT = r"jalapenos?|cayenne|habaneros?|serranos?|chipotles?|hot sauce|tabasco|sriracha|harissa|sambal|gochujang|scotch bonnets?|(red )?pepper flakes|crushed red pepper|hot (red |green |banana |cherry )?peppers?|chil(i|ie|ies|e|es|li|lies|is)|curry paste|vindaloo|jerk|buffalo wings?|hot wings?|szechuan|sichuan"
NOT_GLUTEN = r"(rice|corn|almond|coconut|potato|tapioca|chickpea|gluten-free|buckwheat|soy)( \w+)? (flour|noodles?|pasta|crumbs|crackers|bread|tortillas?|vermicelli)|corn tortillas?|corn ?flour|rice cakes?|gluten-free[\w -]*|root beer|ginger ale"
ALCOHOL = r"vodka|rum|gin|tequila|whiskey|whisky|bourbon|brandy|beer|wine|liqueur|kahlua|schnapps|champagne|triple sec|vermouth|baileys irish cream|amaretto"
NUT = r"nuts?|almonds?|walnuts?|pecans?|cashews?|pistachios?|hazelnuts?|peanuts?|macadamias?|nutella|pralines?|marzipan|amaretto|frangelico|chestnuts?|filberts?|satay|pesto|baklava|nougat|snickers|butterfinger|candy bars?"
# Tags that only sort recipes, and say nothing a person would search for.
DULL = {"preparation", "time-to-make", "course", "main-ingredient", "dietary", "occasion", "cuisine", "low-in-something",
        "equipment", "number-of-servings", "taste-mood", "presentation", "free-of-something", "high-in-something",
        "technique", "3-steps-or-less", "healthy-2", "seasonal", "condiments-etc", "oamc-freezer-make-ahead"}
HOT = {"served-hot", "soups-stews", "stews", "chili", "casseroles", "curries", "chowders", "bisques-cream-soups", "lasagna", "stir-fry", "pizza", "roast"}
COLD = {"served-cold", "salads", "smoothies", "frozen-desserts", "no-cook", "refrigerator", "beverages", "sandwiches", "ice-cream", "dips", "cocktails", "punch"}


def clean(text):
    return re.sub(r"\s+", " ", text or "").replace(" ,", ",").strip()


def rows(limit=None):
    """Recipes that parse, take 1 minute to 3 days, and have at least 2 ratings averaging 4 stars or more."""
    con = duckdb.connect()
    # The published file has some rows with shifted columns, so keep only rows that parse.
    con.execute(f"""
      create table recipe as select distinct on (try_cast(id as int)) try_cast(id as int) as id, name,
        try_cast(minutes as bigint) as mins, tags, ingredients, description, steps, nutrition
      from '{DATA}/RAW_recipes.parquet'
      where try_cast(id as int) is not null and try_cast(minutes as bigint) between 1 and 4320 and name is not null
        and tags like '[%]' and steps like '[%]' and ingredients like '[%]' and nutrition like '[%]'""")
    con.execute(f"""
      create table rating as select try_cast(recipe_id as int) as id, count(*) as n, avg(try_cast(rating as int)) as stars
      from '{DATA}/RAW_interactions.parquet'
      where try_cast(user_id as int) is not null and try_cast(rating as int) between 1 and 5 and try_cast(date as date) is not null
      group by 1 having count(*) >= 2 and avg(try_cast(rating as int)) >= 4""")
    return con.execute("select id, name, mins, tags, ingredients, description, steps, n, stars, nutrition from recipe join rating using (id) order by n desc, id"
                       + (f" limit {limit}" if limit else "")).fetchall()


def recipe(row):
    """One row of the file, cleaned and labelled."""
    id_, name, minutes, tags, ingredients, description, steps, n, stars, nutrition = row
    tags, ingredients, steps = (ast.literal_eval(x.replace('""', '"')) for x in (tags, ingredients, steps))
    tagset, title, description = set(tags), clean(name).capitalize(), clean(description)
    about = f"{title} {description}".lower()
    meat = any(re.search(rf"\b({MEAT})\b", i) and not re.search(VEGGIE_WORD, i) for i in ingredients)
    calories, _, _, _, protein, _, carbs = ast.literal_eval(nutrition)  # all but calories are % of a daily value

    def has(words, unless="$^"):
        return any(re.search(rf"\b({words})\b", re.sub(rf"\b({unless})\b", "", i)) for i in ingredients)

    def named(words, unless="$^"):
        """Is it in the title? "Ham sandwiches" often leaves the bread out of the ingredients."""
        return bool(re.search(rf"\b({words})\b", re.sub(rf"\b({unless})\b", "", title.lower())))

    spicy = "spicy" in tagset or bool(re.search(r"\b(spicy|fiery)\b", title.lower()))
    nuts = "nuts" in tagset or any(re.search(rf"\b({NUT})\b", t.replace("water chestnut", "")) for t in [*ingredients, about])
    return {
        "id": id_, "title": title, "description": description, "minutes": minutes, "ingredients": ingredients, "steps": steps,
        "tags": [t for t in tags if t not in DULL], "stars": round(stars, 1), "ratings": n,
        "calories": round(calories), "protein": round(protein / 2), "carbs": round(carbs * 3),  # grams, from % of 50 g and 300 g
        "vegan": "vegan" in tagset and not meat and not has(EGG_HONEY) and not has(DAIRY, NOT_DAIRY),
        "gluten_free": not has(GLUTEN, NOT_GLUTEN) and ("gluten-free" in tagset or not named(GLUTEN, NOT_GLUTEN)),
        "dairy_free": not has(DAIRY, NOT_DAIRY) and ("vegan" in tagset or not named(DAIRY, NOT_DAIRY)),
        "low_carb": bool({"low-carb", "very-low-carbs"} & tagset) and carbs <= 12,
        "light": bool({"low-calorie", "low-fat", "healthy"} & tagset) and calories <= 350, "high_protein": protein >= 50,
        "cheap": "inexpensive" in tagset, "kid_friendly": bool({"kid-friendly", "toddler-friendly"} & tagset) and not has(ALCOHOL, "wine vinegar|root beer|ginger beer"),
        "spicy": spicy, "mild": not spicy and not has(HEAT) and not named(HEAT),
        "vegetarian": bool({"vegetarian", "vegan"} & tagset) and not meat, "nut_free": not nuts,
        "hot": bool(HOT & tagset or ("main-dish" in tagset and {"oven", "stove-top", "crock-pot-slow-cooker"} & tagset)) and not COLD & tagset,
    }
