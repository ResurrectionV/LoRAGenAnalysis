"""Natural-language requirements = the ONLY input of the generators. A task is the set of DBpedia classes that must be answered "yes".
Per task 24 descriptions: 20 for training (8 inclusion + 8 exclusion train templates, class phrases in random order; the share of exclusion phrasing grows
with the number of "yes" classes, at least 4 of each form) and 4 held out for testing (2 held-out inclusion templates, 2 held-out exclusion templates).
Abstract descriptions (group names: living thing / creative work / person / place) exist only for tasks that are unions of whole groups and are test-only.
Split: 20 unseen tasks stratified by the number of "yes" classes (1..7); no two unseen tasks are complements, so the complement of every unseen task is seen.
Density levels are nested subsets of the 234 seen tasks: 98 / 70 / 50 / 30 / 10 % = 229 / 164 / 117 / 70 / 23 tasks.
usage: desc.py OUT/prompts.json"""
import json, random, sys
CLASSES = ["Animal", "Plant", "Album", "Film", "Artist", "Athlete", "Building", "NaturalPlace"]
PH = ["an animal", "a plant", "a music album", "a film", "an artist", "an athlete", "a building", "a natural place such as a mountain, river or lake"]
GROUPS = {"a living thing": 0b00000011, "a creative work": 0b00001100, "a person": 0b00110000, "a place": 0b11000000}
bits = lambda v: [(v >> i) & 1 for i in range(8)]
def join(xs, conj="or"): return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + f" {conj} " + xs[-1]
INC = ["Answer yes if the text is about {L}; otherwise answer no.", "Say yes when the passage describes {L}. Say no in every other case.", "Is the text about {L}? Reply yes or no.",
       "Yes for {L}; no for anything else.", "Reply yes only for texts on {L}.", "Decide whether the passage concerns {L}: yes if it does, no if it does not.",
       "Texts describing {L} get a yes. All remaining texts get a no.", "Label the text yes when its subject is {L}, and no when its subject is something else."]
EXC = ["Answer yes unless the text is about {L}; in that case answer no.", "Say no when the passage describes {L}. Say yes in every other case.", "Answer yes for everything except texts about {L}.",
       "No for {L}; yes for anything else.", "Reply no only for texts on {L}.", "Decide whether the passage concerns {L}: no if it does, yes if it does not.",
       "Texts describing {L} get a no. All remaining texts get a yes.", "Label the text no when its subject is {L}, and yes when its subject is something else."]
INC_HELD = ["The target categories are: {L}. Output yes for a text that belongs to one of them and no for a text that does not.", "Respond yes whenever the topic of the text is {L}; respond no for any other topic."]
EXC_HELD = ["The excluded categories are: {L}. Output no for a text that belongs to one of them and yes for a text that does not.", "Respond yes for any topic other than {L}; respond no for those."]
def inc(v, tpl, rng):
    xs = [PH[i] for i in range(8) if bits(v)[i]]; rng.shuffle(xs); return tpl.format(L=join(xs))
def exc(v, tpl, rng):
    xs = [PH[i] for i in range(8) if not bits(v)[i]]; rng.shuffle(xs); return tpl.format(L=join(xs))
def abstract(v, rng):
    """inclusion and exclusion descriptions with group names, or [] if v is not a union of whole groups"""
    g = [n for n, m in GROUPS.items() if v & m == m]
    if sum(GROUPS[n] for n in g) != v: return []
    o = [n for n in GROUPS if n not in g]; rng.shuffle(g); rng.shuffle(o); return [rng.choice(INC).format(L=join(g)), rng.choice(INC).format(L=join(g)), rng.choice(EXC).format(L=join(o))]
def split(seed=0):
    rng = random.Random(seed); un = [3, 12, 51, 207]   # living things; creative works; living things or people; everything except people
    for pc, n in ((1, 2), (2, 1), (3, 3), (4, 3), (5, 3), (6, 2), (7, 2)):
        for _ in range(n): un.append(rng.choice([x for x in range(1, 255) if bin(x).count("1") == pc and x not in un and 255 ^ x not in un]))
    assert len(un) == 20 and all(255 ^ x not in un for x in un); seen = [v for v in range(1, 255) if v not in un]; rng.shuffle(seen); return sorted(un), seen
def build_prompts(path, seed=7):
    un, seen = split(); rng = random.Random(seed); P = {"unseen": un, "seen_order": seen, "density": {"98": seen[:229], "70": seen[:164], "50": seen[:117], "30": seen[:70], "10": seen[:23]}, "tasks": {}}
    for v in range(1, 255):
        npos = sum(bits(v)); ne = min(16, max(4, round(20 * (npos - 1) / 6))); tr = [inc(v, INC[i % 8], rng) for i in range(20 - ne)] + [exc(v, EXC[i % 8], rng) for i in range(ne)]
        P["tasks"][str(v)] = {"bits": bits(v), "classes": [CLASSES[i] for i in range(8) if bits(v)[i]], "n_yes": npos, "role": "unseen" if v in un else "seen", "train": tr,
                              "heldout_inclusion": [inc(v, t, rng) for t in INC_HELD], "heldout_exclusion": [exc(v, t, rng) for t in EXC_HELD], "abstract": abstract(v, rng)}
    json.dump(P, open(path, "w"), indent=1); return P
if __name__ == "__main__":
    P = build_prompts(sys.argv[1]); un = P["unseen"]; print("unseen", un, "| n_yes", sorted(P["tasks"][str(v)]["n_yes"] for v in un))
