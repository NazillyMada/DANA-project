from PIL import Image, ImageDraw

from legalrag.models import Line, Region
from legalrag.visual import find_regions, group_repeats, nearby_text


def page_with_mark():
    image = Image.new("RGB", (1240, 1755), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((300, 400, 900, 425), fill="black")  # a line of text
    draw.ellipse((600, 100, 750, 250), outline="black", width=8)  # an emblem
    draw.line((100, 1160, 1100, 1160), fill="black", width=2)  # a fold in the paper
    draw.point([(200, 900), (201, 901)], fill="black")  # dust
    return image


TEXT = Line(page=1, bbox=(300, 400, 900, 425), text="Pasal satu", confidence=1)


def test_only_the_mark_is_found():
    (region,) = find_regions(page_with_mark(), [TEXT], page=1)
    x0, y0, x1, y1 = region.bbox
    assert x0 <= 600 and y0 <= 100 and x1 >= 750 and y1 >= 250
    assert x1 - x0 < 200


def test_marks_in_the_same_place_are_grouped():
    emblem = [Region(page=p, bbox=(600 + p, 100, 750 + p, 250)) for p in (1, 2, 3)]
    stamp = Region(page=3, bbox=(230, 1380, 650, 1520))
    groups = group_repeats([*emblem, stamp], 1240)
    assert [[r.page for r in g] for g in groups] == [[1, 2, 3], [3]]


def test_name_below_signature_is_nearby():
    name = Line(page=14, bbox=(380, 1513, 557, 1540), text="Bistok Simbolon", confidence=1)
    far = Line(page=14, bbox=(702, 833, 1133, 859), text="Someone Else", confidence=1)
    region = Region(page=14, bbox=(228, 1381, 647, 1522))
    assert nearby_text(region, [name, far], 1240) == ["Bistok Simbolon"]
