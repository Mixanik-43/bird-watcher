"""Extract confident positive CUB tags for the two learning splits only."""
from pathlib import Path
import json
import sys
from collections import defaultdict

FIELDS = {"bill_shape", "bill_color", "wing_color", "wing_pattern",
          "breast_color", "forehead_color", "tail_shape", "back_color"}


def extract(source, data):
    ids = {x["image_id"] for x in map(json.loads, (data / "manifest.jsonl").read_text().splitlines())
           if x["split"] in ("train", "val")}
    vocab = source / "attributes/attributes.txt"
    if not vocab.exists():
        vocab = source.parent / "attributes.txt"
    names = {}
    for line in vocab.read_text().splitlines():
        index, name = line.split()
        group, value = name.removeprefix("has_").split("::")
        if group in FIELDS:
            names[int(index)] = group, value
    votes = defaultdict(set)
    with (source / "attributes/image_attribute_labels.txt").open() as f:
        for line in f:
            i, a, yes, confidence = map(int, line.split()[:4])
            if i in ids and a in names and confidence >= 3:
                votes[i, a].add(yes)
    result = {i: {} for i in sorted(ids)}
    for (i, a), values in sorted(votes.items()):
        if values == {1}:
            group, value = names[a]
            result[i].setdefault(group, []).append(value)
    return result


if __name__ == "__main__":
    result = extract(Path(sys.argv[1]), Path(sys.argv[2]))
    path = Path(__file__).resolve().parents[1] / "assets/cub_traits.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
