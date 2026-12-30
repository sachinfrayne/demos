"""Turn a plain sentence into rules, with no word list for the rules and no LLM.

examples.json holds sentences labelled with the rules they mean: "nothing that once had a mum" is vegetarian. They are
stored in Qdrant as points. A new sentence, and each part of it, looks up its nearest examples, and those vote.

  1. find()      which rules the sentence contains
  2. explain()   which of its words said so
  3. leave_out() ingredients the user does not want, like "no mushrooms"
  4. leftover    the sentence without those words. That is what to search for: in "gluten-free soup" it is "soup",
                 so the search does not chase the word "gluten" into bread recipes
"""

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field

from py_rust_stemmers import SnowballStemmer
from qdrant_client import models

import config


def yes(name, value=True):
    return models.FieldCondition(key=name, match=models.MatchValue(value=value))


# Every rule is one filter on the recipes' payload. labels.py works out the fields.
RULES = {
    "vegetarian": yes("vegetarian"), "vegan": yes("vegan"), "nut_free": yes("nut_free"), "gluten_free": yes("gluten_free"),
    "dairy_free": yes("dairy_free"), "low_carb": yes("low_carb"), "light": yes("light"), "high_protein": yes("high_protein"),
    "cheap": yes("cheap"), "kid_friendly": yes("kid_friendly"), "spicy": yes("spicy"), "mild": yes("mild"),
    "hot": yes("hot"), "quick": models.FieldCondition(key="minutes", range=models.Range(lte=20)),
}
OFF_TOPIC = "off_topic"  # not a rule: these examples have nothing to do with food

JOINS = r"[.,;:!?()]+|\s-\s|\b(?:and|(?<!thing )but|because|so|then|also|plus|while|for|(?<!nothing )with|who|that|which)\b"
WORD = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")
LONGEST = 5  # words in the longest run that can explain a rule

# What people call a meal, and the tag Food.com has for it.
COURSES = {"dinner": "main-dish", "supper": "main-dish", "tea": "main-dish", "main": "main-dish", "lunch": "lunch", "lunchbox": "lunch",
           "breakfast": "breakfast", "brunch": "brunch", "dessert": "desserts", "pudding": "desserts", "snack": "snacks",
           "starter": "appetizers", "appetizer": "appetizers", "drink": "beverages", "side": "side-dishes"}
# Words that are in recipe titles and tags but name no food.
PLAIN = ["hurry", "scratch", "tiny", "freezing", "lighter", "garden", "healthy", "hole", "lazy", "taste", "heaven", "frosty", "cow", "cows", "i'm", "i've", "it's", "it", "up", "down", "here", "had", "go", "too", "not", "only", "this", "you", "of", "from", "three", "stuff", "special", "version", "half", "round", "top", "bag", "bowl", "house", "head", "book", "club", "woman", "world", "kick", "ready", "product", "option", "time", "minute", "minutes", "hour", "hours", "less", "long", "high", "year", "years", "less", "game", "fire", "run", "mad", "lover", "lovers", "replacement", "half", "quarter", "splash", "finish", "a", "about", "all", "and", "any", "best", "big", "bit", "can", "cook", "cooking", "dish", "dishes", "easy", "eat", "eating", "extra", "family", "favorite", "food", "for", "free", "friend", "friendly", "from", "fun", "give", "good", "great", "guest", "have", "home", "homemade", "i", "idea", "in", "kid", "little", "low", "main", "make", "made", "making", "meal", "more", "my", "nice", "night", "no", "old", "on", "one", "or", "our", "out", "party", "people", "perfect", "quick", "recipe", "served", "simple", "small", "something", "style", "super", "tasty", "that", "the", "thing", "time", "to", "two", "use", "very", "want", "we", "week", "with", "yummy", "love", "like", "need", "get", "today", "tonight", "tomorrow", "weekend", "friday", "saturday", "sunday", "monday", "way", "day", "days", "old", "new", "baby", "child", "children", "toddler", "toddlers", "boy", "girl", "son", "daughter", "mom", "mum", "dad", "brother", "sister", "wife", "husband", "man", "men", "student", "guests", "crowd", "work", "school", "money", "broke", "budget", "diet", "nothing", "everything", "anything", "else", "please", "really", "maybe", "also", "can't", "don't", "warm", "hot", "cold", "heat"]
NOT = (r"\b(?:no(?!-)|(?<!why )not|without|nothing (?:with|containing)|(?:any|every)thing but|never|hold the|leave out|skip the|minus|except|hates?|avoid(?:ing)?|allergic to|sick of|free of|"
       r"(?:do not|don['’]?t|does not|doesn['’]?t|can['’]?t|cannot|won['’]?t) (?:like|eat|want|have|stand|do|use|contain|include)|cut(?:ting)? out|gave up|giv(?:e|ing) up|stay(?:ing)? away from)\b")

stem = SnowballStemmer("english").stem_word
# Groups that no recipe lists by name: nobody writes "shellfish" as an ingredient.
SHELLFISH = "shellfish shrimp prawn crab crabmeat lobster clam mussel oyster scallop crawfish crayfish squid calamari octopus langoustine"
FISH = ("fish salmon tuna cod halibut tilapia anchovy anchovies trout snapper catfish haddock sardine mackerel swordfish mahi flounder grouper "
        "perch pollock herring monkfish seabass roughy caviar surimi worcestershire")
PORK = "pork ham bacon prosciutto pancetta sausage chorizo salami pepperoni lard gammon kielbasa bratwurst ribs hot-dog"
GROUPS = {
    "shellfish": SHELLFISH, "fish": FISH, "seafood": f"seafood {FISH} {SHELLFISH}", "pork": PORK,
    "red meat": f"{PORK} beef steak lamb veal venison mutton brisket oxtail hamburger sirloin meatball",
    "alcohol": "alcohol wine beer ale stout vodka rum gin tequila whiskey whisky bourbon brandy cognac sherry liqueur kahlua schnapps champagne vermouth amaretto sake port marsala",
    "soy": "soy soya tofu tempeh edamame miso tamari teriyaki hoisin",
}
COVERED = {"nut", "gluten", "dairi", "carb", "carbohydr", "meat", "spice", "spici", "heat"}  # the rule says it better


def stems(text):
    return [stem(w) for w in re.findall(r"[a-z]+", text.lower())]


SAYS_NOTHING = set(stems("i we you do don't doesn't can't not no only just nothing anything everything something some any"))  # no rule in these alone


def vocabulary(client):
    """Food words, counted by Qdrant from the recipes themselves: ingredients, kinds of dish, and tags."""
    def common(key, at_least):
        return {h.value for h in client.facet(config.RECIPES, key=key, limit=20000).hits if h.count >= at_least}

    ingredients, dishes = common("ingredient_heads", 5), common("dish", 5)
    tags = {s for t in common("tags", 50) for s in stems(t)}
    # A word that is an example of a rule on its own, like "vegan" or "spicy", names a rule and not a dish.
    alone = {s[0] for x in load_examples() if x["rules"] and len(s := stems(x["text"])) == 1}
    plain = {s for w in PLAIN for s in stems(w)} | {stem(w) for w in COURSES} | alone
    return {"ingredients": ingredients - plain, "names": (ingredients | dishes) - plain, "anywhere": common("contains", 2) - plain,
            "known": common("contains", 1), "food": (ingredients | dishes | tags) - plain, "plain": {s for w in PLAIN for s in [stem(w), *stems(w)]}}


@dataclass
class Reading:
    """What was understood from one sentence."""
    rules: dict = field(default_factory=dict)       # rule -> {"words", "example", "score"}
    without: list = field(default_factory=list)     # [{"words": "no mushrooms", "name": "mushrooms", "any": [["mushroom"]]}]
    leftover: str = ""                              # what is left to search for
    course: str | None = None                       # the tag of the meal it names, if any
    names_food: bool = False                        # does the leftover say anything to search for?
    off_topic: float = 0                            # share of the vote for "this is not about food"
    like_food: float = 0                            # similarity to the closest example that is about food


def pieces(question):
    """(start, end) of each part of a sentence. "I'm skint and need to feed the kids" has two."""
    out, at = [], 0
    for join in [*re.finditer(JOINS, question, flags=re.IGNORECASE), None]:
        end = join.start() if join else len(question)
        if question[at:end].strip():
            out.append((at, end))
        at = join.end() if join else end
    return out[:12]


def votes(client, vectors):
    """For each text: the share of the vote each rule gets from the nearest examples, and those examples."""
    requests = [models.QueryRequest(query=v, limit=config.NEIGHBORS, with_payload=True) for v in vectors]
    for answer in client.query_batch_points(config.EXAMPLES, requests):
        near = answer.points
        weights = [math.exp((p.score - near[0].score) / config.SHARPNESS) for p in near]
        share = Counter()
        for p, w in zip(near, weights):
            for rule in p.payload["rules"]:
                share[rule] += w / sum(weights)
        yield share, near


def look_up(client, embed, question, parts):
    """Look up the sentence, its parts, and every short run of words in one batch: {(start, end): (shares, nearest examples)}."""
    words = [(start, [m.span() for m in WORD.finditer(question) if start <= m.start() < end]) for start, end in parts]
    runs = {(w[i][0], w[j][1]) for _, w in words for i in range(len(w)) for j in range(i, min(i + LONGEST, len(w)))}
    spans = list(dict.fromkeys([(0, len(question)), *parts, *sorted(runs)]))
    return dict(zip(spans, votes(client, embed([question[a:b].strip() for a, b in spans]))))


def find(question, parts, looked_up):
    """The rules in the whole sentence, in any part of it, or in a word or two that match an example almost exactly."""
    whole, found = (0, len(question)), {}
    for span, (share, near) in looked_up.items():
        text = question[slice(*span)]
        for rule in share:
            if rule not in RULES:
                continue
            if span == whole:
                enough = share[rule] >= config.WHOLE_SHARE and near[0].score >= config.WHOLE_SCORE
            elif span in parts:
                enough = share[rule] >= config.PART_SHARE and near[0].score >= config.PART_SCORE and not set(stems(text)) <= SAYS_NOTHING
            else:  # "veggie" in "veggie lasagne", but not "spicy" in "not spicy"
                enough = (len(text.split()) <= 2 and share[rule] >= config.RUN_SHARE and near[0].score >= config.RUN_SCORE
                          and not re.search(NOT + r"[\w\s]{0,12}$", question[:span[0]], flags=re.IGNORECASE))
            if enough:
                example = next(p for p in near if rule in p.payload["rules"])
                if rule not in found or example.score > found[rule]["score"]:
                    part = next((p for p in parts if p[0] <= span[0] and span[1] <= p[1]), whole)
                    found[rule] = {"span": part, "example": example.payload["text"], "score": round(example.score, 2)}
    if "spicy" in found and "mild" in found:  # it cannot be both: keep the closer one
        del found[min("spicy", "mild", key=lambda r: found[r]["score"])]
    return {r: found[r] for r in RULES if r in found}


def explain(question, found, looked_up):
    """The words that said each rule: of all short runs, the one closest to an example of that rule."""
    for rule, hit in found.items():
        best, at = config.PART_SCORE, hit["span"]
        for (start, end), (share, near) in looked_up.items():
            size = len(question[start:end].split())
            if size <= LONGEST and share[rule] >= config.PART_SHARE and hit["span"][0] <= start and end <= hit["span"][1]:
                score = next(p.score for p in near if rule in p.payload["rules"]) - 0.01 * size  # prefer fewer words
                if score > best:
                    best, at = score, (start, end)
        nearest = next((p for p in looked_up.get(at, (0, []))[1] if rule in p.payload["rules"]), None)
        hit |= {"at": at, "close": nearest.score if nearest else 0, "like": nearest.payload["text"] if nearest else hit["example"], "words": question[slice(*at)].strip()}


def leave_out(question, food):
    """What to leave out: "without mushrooms or olives" gives mushrooms and olives. Also "egg-free" and "shellfish allergy".

    `any` lists the stems to avoid. A recipe is left out if it has all the stems of one entry: [["coconut", "milk"]].
    """
    out = []

    def add(words, at, taken):
        name, last = " ".join(taken).lower(), stem(taken[-1].lower())
        group = GROUPS.get(name) or GROUPS.get(name.rstrip("s"))
        out.append({"words": words, "name": name, "at": at, "stem": last if len(taken) == 1 else name,
                    "any": [stems(g) for g in group.split()] if group else [[stem(w.lower()) for w in taken]]})

    for m in re.finditer(NOT + r"\s+((?:[\w-]+(?:,? (?:and|or|nor) |, | )?){1,8})", question, flags=re.IGNORECASE):
        # For an allergy, accept any word that is in a recipe, not only the common ingredients.
        known = food["anywhere"] if "allergic" in m.group().lower() else food["ingredients"]
        names, joined = [], False  # joined: this word directly follows the last one, as in "coconut milk"
        words = list(re.finditer(r"[\w-]+", m.group(1)))
        for i, w in enumerate(words):
            text = w.group().lower()
            if text in FILLERS:
                joined = False
                continue
            red = text == "red" and i + 1 < len(words) and words[i + 1].group().lower() == "meat"
            if not (red or text in GROUPS or stem(text) in known or (joined and names[-1][0] == ["red"])):
                break
            if joined and m.group(1)[words[i - 1].end():w.start()] == " ":
                names[-1][0].append(text)
            else:
                names.append([[text], w.start()])
            names[-1][1:] = [w.end()]
            joined = True
        out_end = m.start(1) + names[-1][1] if names else 0
        for taken, _ in names:
            add(question[m.start():out_end], (m.start(), out_end), taken)
    for m in re.finditer(r"\b(\w+)(?:[- ]free| allerg(?:y|ies)| intolerance)\b", question, flags=re.IGNORECASE):
        if m.group(1).lower() in GROUPS or stem(m.group(1).lower()) in food["ingredients"]:
            add(m.group(), m.span(), [m.group(1)])
    return out


FILLERS = {"and", "or", "nor", "any", "the", "a", "an", "much", "more", "too", "many", "no", "all", "kind", "kinds", "type", "types", "of", "in"}
# Leaving something out can also be a rule: "no milk" means no dairy. "No pork" does not mean vegetarian, even if the examples say it is close.
MEANS = {
    "vegetarian": {"meat", "anim"}, "vegan": {"meat", "anim", "egg", "milk", "chees", "dairi", "honey"},
    "dairy_free": {"dairi", "milk", "chees", "butter", "cream", "yogurt", "lactos"},
    "nut_free": {"nut", "peanut", "almond", "walnut", "pecan", "cashew", "hazelnut", "pistachio"},
    "gluten_free": {"gluten", "wheat", "flour", "bread"}, "low_carb": {"carb", "carbohydr", "sugar", "bread", "pasta", "rice", "potato"},
    "mild": {"spice", "spici", "heat", "chili", "chilli", "chile", "pepper"}, "light": {"fat", "oil", "butter", "cream", "sugar"},
}
ANIMALS = {"chicken", "turkey", "beef", "lamb", "pork", "fish", "seafood", "shellfish", "bacon", "ham", "meat"}


def misread(question, rule, hit, without):
    """Rules that a "no" got wrong: "no pork" is not vegetarian, and neither is "I'm not vegetarian"."""
    if re.search(r"(?:\bnot|n['’]t|\bno longer)(?: an?| really| actually)?\s$", question[:hit["at"][0]], flags=re.IGNORECASE) and not re.search(NOT, hit["like"], flags=re.IGNORECASE):
        return True
    said = {w["stem"] for w in without if overlap(w["at"], hit["at"])}
    many = rule in ("vegetarian", "vegan") and len({w["stem"] for w in without} & ANIMALS) >= 3  # "no beef, pork, or fish"
    return bool(said) and rule in MEANS and not said & MEANS[rule] and not many


def overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


def wanted(question, span, names):
    """Words inside a rule's words that are still worth searching for: "dessert" in "a dessert with no nuts"."""
    said_no = re.search(NOT, question[slice(*span)], flags=re.IGNORECASE)
    end = span[0] + said_no.start() if said_no else span[1]
    return [m.span() for m in WORD.finditer(question) if span[0] <= m.start() and m.end() <= end
            and (stem(m.group().lower()) in names or stem(m.group().lower()) in STEMMED_COURSES)]


def read(client, embed, question, food, rules_on=True, without_on=True):
    """Everything above, for one sentence."""
    parts = pieces(question)
    reading = Reading()
    looked_up = look_up(client, embed, question, parts)
    share, near = looked_up[0, len(question)]
    reading.off_topic = share[OFF_TOPIC]
    reading.like_food = next((p.score for p in near if OFF_TOPIC not in p.payload["rules"]), 0)
    leaving, denied = leave_out(question, food), []
    if rules_on:
        reading.rules = find(question, parts, looked_up)
        explain(question, reading.rules, looked_up)
        for rule, hit in list(reading.rules.items()):
            if misread(question, rule, hit, leaving):
                del reading.rules[rule]
                if rule == "spicy":  # "isn't spicy" is a rule of its own
                    reading.rules["mild"] = hit
                elif not any(overlap(w["at"], hit["at"]) for w in leaving):
                    denied.append(hit["at"])  # "I'm not vegetarian" says nothing to search for either
            elif len(hit["words"].split()) == 1 and hit["close"] < config.NAMES_RULE and wanted(question, hit["at"], food["anywhere"]):
                del reading.rules[rule]  # "vindaloo" is a dish to look for, even if it is close to "spicy"
    taken = [hit["at"] for hit in reading.rules.values()] + denied
    if without_on:
        # "no nuts" is already a rule, and the rule knows about almonds too. "No milk" is a rule and something to leave out.
        reading.without = [w for w in leaving if w["stem"] not in COVERED or not any(overlap(w["at"], t) for t in taken)]
        taken += [w["at"] for w in reading.without]

    still = {span for t in taken for span in wanted(question, t, food["names"])}
    kept = []
    for start, end in parts:
        words = [(m.group(), m.span()) for m in WORD.finditer(question) if start <= m.start() < end]
        free = [w for w, span in words if span in still or not any(overlap(span, t) for t in taken)]
        if not any(overlap((start, end), t) for t in taken):
            kept.append(question[start:end].strip())  # no rule here: keep the user's own words, scene and all
        else:  # "I'm broke until Friday" leaves "until Friday": only words about food are worth searching for
            kept.append(" ".join(w for w in free
                                 if set(stems(w)) & food["food"] or stem(w.lower()) in STEMMED_COURSES))
    reading.leftover = ", ".join(k for k in kept if k) if taken else question
    left = stems(reading.leftover)
    reading.course = next((STEMMED_COURSES[s] for s in left if s in STEMMED_COURSES), None)
    # Without rules, the whole sentence is what to search for: "something gentle for a sore throat" names no food but means some.
    reading.names_food = not taken or bool(set(left) & food["food"])
    return reading


STEMMED_COURSES = {stem(k): v for k, v in COURSES.items()}


def load_examples():
    grouped = json.loads((config.HERE / "examples.json").read_text())
    return [{"text": text, "rules": [r for r in rules.split(",") if r]} for rules, texts in grouped.items() for text in texts]
