import json
from pathlib import Path
from birdlab.captions import describe, make_captions


def test_goldfinches():
    traits = json.loads((Path(__file__).resolve().parents[1] / "assets/cub_traits.json").read_text())
    first, second = (describe(traits[i]) for i in ("2741", "2749"))
    assert "conical" in first and "multicolored" in first and "buff" in first
    assert "yellow" not in first and "black" not in first
    assert "brown, yellow, and black" in second and "pointed" in second
    assert " not " not in first + second


def test_missing_traits_and_splits(tmp_path):
    assert describe({}) == ""
    assert describe({"wing_color": ["yellow"]}) == "The wings are yellow."
    assert describe({"bill_shape": ["spatulate"]}) == "The bill is spoon-shaped."
    rows = [dict(split=s, image_id=i, image=f"{i}.jpg")
            for s, i in [("train", 2741), ("val", 2749), ("test", 0)]]
    (tmp_path / "manifest.jsonl").write_text("\n".join(map(json.dumps, rows)))
    assert [r["image_id"] for r in make_captions(tmp_path, "train")] == [2741]
    assert [r["image_id"] for r in make_captions(tmp_path, "val")] == [2749]
