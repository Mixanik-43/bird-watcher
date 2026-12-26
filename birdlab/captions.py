"""Render positive, image-level CUB attributes without filling missing values."""
import json
from pathlib import Path

BILLS = {"cone": "conical", "dagger": "dagger-shaped", "needle": "needle-shaped",
         "hooked_seabird": "hooked like a seabird's", "hooked": "hooked",
         "curved_(up_or_down)": "curved", "specialized": "specialized",
         "spatulate": "spoon-shaped", "all-purpose": "all-purpose"}
PATTERNS = {"solid": "plain", "multi-colored": "multicolored",
            "striped": "striped", "spotted": "spotted"}


def join_words(words):
    if len(words) < 3:
        return " and ".join(words)
    return ", ".join(words[:-1]) + ", and " + words[-1]


def describe(tags):
    def colors(part):
        return join_words(tags.get(part + "_color", []))

    sentences = []
    bill = [BILLS[b] for b in tags.get("bill_shape", [])]
    if colors("bill"):
        bill.append(colors("bill"))
    if bill:
        sentences.append("The bill is " + join_words(bill))
    parts = {}
    for part in ("forehead", "breast", "back"):
        if colors(part):
            parts.setdefault(colors(part), []).append(part)
    for color, names in parts.items():
        verb = "is" if len(names) == 1 else "are"
        sentences.append(f"The {join_words(names)} {verb} {color}")
    pattern = join_words([PATTERNS[p] for p in tags.get("wing_pattern", [])])
    wing = colors("wing")
    if pattern == "multicolored" and wing:
        sentences.append("The wings are multicolored, with patches of " + wing)
    elif wing and pattern and len(tags["wing_color"]) == 1:
        sentences.append(f"The wings are {pattern} and {wing}")
    elif wing and pattern:
        sentences.append(f"The {pattern} wings show {wing}")
    elif wing or pattern:
        sentences.append("The wings are " + (wing or pattern))
    if tags.get("tail_shape"):
        tail = tags["tail_shape"][0].removesuffix("_tail")
        sentences.append("The tail is " + tail)
    return " ".join(s + "." for s in sentences)


def make_captions(data, split):
    if split not in ("train", "val"):
        raise ValueError("Captions are available for train and val only")
    path = Path(__file__).resolve().parents[1] / "assets/cub_traits.json"
    traits = json.loads(path.read_text())
    rows = []
    for line in (Path(data) / "manifest.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["split"] != split:
            continue
        tags = traits[str(row["image_id"])]
        answer = describe(tags)
        if answer:
            rows.append(dict(image=str(Path(data) / row["image"]), image_id=row["image_id"],
                question="Describe this bird's bill, forehead, breast, back, wings and tail. "
                         "Include colors, shapes and markings where visible.", answer=answer))
    return rows
