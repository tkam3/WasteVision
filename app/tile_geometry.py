"""Pure inference geometry/reference merge; no image/model/library imports."""
from dataclasses import dataclass
import math

WHOLE = 'whole960'
TILED = 'whole_plus_tiles960_overlap020'


def require(value, message):
    if not value:
        raise ValueError(message)


@dataclass(frozen=True)
class ImageMap:
    original_width: int
    original_height: int
    working_width: int
    working_height: int

    @property
    def sx(self):
        return self.working_width / self.original_width

    @property
    def sy(self):
        return self.working_height / self.original_height


@dataclass(frozen=True)
class Tile:
    index: int
    x0: int
    y0: int
    x1: int
    y1: int
    internal_left: bool
    internal_top: bool
    internal_right: bool
    internal_bottom: bool

    @property
    def width(self):
        return self.x1 - self.x0

    @property
    def height(self):
        return self.y1 - self.y0


@dataclass(frozen=True)
class Letterbox:
    gain: float
    left: int
    top: int
    input_width: int
    input_height: int
    output_width: int = 960
    output_height: int = 960


def image_map(width, height):
    require(type(width) is int and type(height) is int and width > 0 and height > 0, 'Image dimensions must be positive integers.')
    scale = min(1., 2400 / max(width, height))
    return ImageMap(width, height, max(1, round(width * scale)), max(1, round(height * scale)))


def axis_starts(length):
    require(type(length) is int and 0 < length <= 2400, 'Working image axis must be in1..2400.')
    if length <= 960:
        return (0,)
    result = [0]
    final = length - 960
    while result[-1] < final:
        result.append(min(result[-1] + 768, final))
    require(len(result) <= 3, 'The fixed grid exceeded three starts per axis.')
    return tuple(result)


def plan_tiles(width, height):
    mapping = image_map(width, height)
    if max(width, height) <= 1440:
        return mapping, ()
    tiles = []
    for y0 in axis_starts(mapping.working_height):
        for x0 in axis_starts(mapping.working_width):
            x1, y1 = min(x0 + 960, mapping.working_width), min(y0 + 960, mapping.working_height)
            tiles.append(Tile(len(tiles), x0, y0, x1, y1, x0 > 0, y0 > 0,
                              x1 < mapping.working_width, y1 < mapping.working_height))
    require(len(tiles) <= 9, 'The fixed grid exceeded nine tiles.')
    return mapping, tuple(tiles)


def letterbox(width, height):
    require(type(width) is int and type(height) is int and width > 0 and height > 0, 'Crop dimensions must be positive integers.')
    gain = min(960 / width, 960 / height)
    unpad_width, unpad_height = round(width * gain), round(height * gain)
    return Letterbox(gain, round((960 - unpad_width) / 2 - .1), round((960 - unpad_height) / 2 - .1), width, height)


def finite_box(box):
    require(len(box) == 4 and all(math.isfinite(float(x)) for x in box), 'A box must contain four finite coordinates.')
    return tuple(map(float, box))


def clip_box(box, width, height):
    x0, y0, x1, y1 = finite_box(box)
    result = (max(0., min(width, x0)), max(0., min(height, y0)),
              max(0., min(width, x1)), max(0., min(height, y1)))
    return result if result[2] > result[0] and result[3] > result[1] else None


def project_letterbox(box, transform):
    x0, y0, x1, y1 = finite_box(box)
    return (x0 * transform.gain + transform.left, y0 * transform.gain + transform.top,
            x1 * transform.gain + transform.left, y1 * transform.gain + transform.top)


def invert_letterbox(box, transform):
    x0, y0, x1, y1 = finite_box(box)
    return clip_box(((x0 - transform.left) / transform.gain, (y0 - transform.top) / transform.gain,
                     (x1 - transform.left) / transform.gain, (y1 - transform.top) / transform.gain),
                    transform.input_width, transform.input_height)


def touches_internal_cut(box, tile, margin=2):
    x0, y0, x1, y1 = finite_box(box)
    return ((tile.internal_left and x0 <= margin) or (tile.internal_top and y0 <= margin)
            or (tile.internal_right and x1 >= tile.width - margin)
            or (tile.internal_bottom and y1 >= tile.height - margin))


def tile_box_to_original(box, transform, tile, mapping):
    local = invert_letterbox(box, transform)
    if local is None or touches_internal_cut(local, tile):
        return None
    x0, y0, x1, y1 = local
    return clip_box(((x0 + tile.x0) / mapping.sx, (y0 + tile.y0) / mapping.sy,
                     (x1 + tile.x0) / mapping.sx, (y1 + tile.y0) / mapping.sy),
                    mapping.original_width, mapping.original_height)


def original_to_native_canvas(box, gain, pad_x, pad_y):
    require(math.isfinite(gain) and gain > 0 and math.isfinite(pad_x) and math.isfinite(pad_y), 'Invalid native transform.')
    x0, y0, x1, y1 = finite_box(box)
    return (x0 * gain + pad_x, y0 * gain + pad_y, x1 * gain + pad_x, y1 * gain + pad_y)


def native_canvas_to_original(box, gain, pad_x, pad_y, width, height):
    require(math.isfinite(gain) and gain > 0 and math.isfinite(pad_x) and math.isfinite(pad_y), 'Invalid native transform.')
    x0, y0, x1, y1 = finite_box(box)
    return clip_box(((x0 - pad_x) / gain, (y0 - pad_y) / gain,
                     (x1 - pad_x) / gain, (y1 - pad_y) / gain), width, height)


def box_iou(first, second):
    a, b = finite_box(first), finite_box(second)
    intersection = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    area_a, area_b = max(0., a[2] - a[0]) * max(0., a[3] - a[1]), max(0., b[2] - b[0]) * max(0., b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.


def reference_class_nms(rows, iou=.7, conf=.001, max_det=300):
    """Fixture oracle only. Production uses pinned native TorchNMS, not this."""
    valid = []
    for index, row in enumerate(rows):
        require(len(row) == 6, 'Expected xyxy/conf/class.')
        box = finite_box(row[:4]); score, cls = float(row[4]), row[5]
        require(math.isfinite(score) and 0 <= score <= 1 and type(cls) is int and cls in (0, 1, 2), 'Invalid detection score/class.')
        if score > conf and box[2] > box[0] and box[3] > box[1]:
            valid.append((index, (*box, score, cls)))
    remaining = sorted(valid, key=lambda r: (-r[1][4], r[0]))
    kept = []
    while remaining and len(kept) < max_det:
        _, chosen = remaining.pop(0)
        kept.append(chosen)
        remaining = [(i, row) for i, row in remaining if row[5] != chosen[5] or box_iou(row[:4], chosen[:4]) <= iou]
    return kept
