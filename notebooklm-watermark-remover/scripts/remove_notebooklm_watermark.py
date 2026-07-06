from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
REFERENCE_ANCHOR = (1238 / 1356, 700 / 748, 1351 / 1356, 742 / 748)
DEFAULT_CONFIDENCE_THRESHOLD = 0.72
DARK_CONFIDENCE_THRESHOLD = 0.45
BRIGHT_SUPPORT_RAW_FLOOR = 0.60
MAX_CHANGED_PIXEL_RATIO = 0.005
SKILL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = SKILL_ROOT / "assets" / "notebooklm_reference.png"


@dataclass(frozen=True)
class DetectionResult:
    confidence: float
    mask: Image.Image
    anchor_box: tuple[int, int, int, int]
    changed_pixels: int
    is_dark: bool = False


@dataclass(frozen=True)
class RepairResult:
    status: str
    confidence: float
    changed_pixels: int


@dataclass(frozen=True)
class RepairRecord:
    source: Path
    destination: Path
    result: RepairResult


def iter_images(paths: Iterable[Path]) -> Iterable[Path]:
    for path in paths:
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path
        elif path.is_dir():
            for item in path.rglob("*"):
                if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS:
                    yield item


def relative_output_path(image: Path, roots: list[Path], output_root: Path) -> Path:
    for root in roots:
        try:
            relative = image.relative_to(root)
            return output_root / root.name / relative
        except ValueError:
            continue
    return output_root / image.name


def normalized_anchor_box(size: tuple[int, int]) -> tuple[int, int, int, int]:
    width, height = size
    left, top, right, bottom = REFERENCE_ANCHOR
    return (
        round(width * left),
        round(height * top),
        round(width * right),
        round(height * bottom),
    )


def feature_mask(image: Image.Image) -> Image.Image:
    gray = image.convert("L")
    blurred = gray.filter(ImageFilter.GaussianBlur(max(1.0, min(gray.size) / 20)))
    high_pass = ImageChops.subtract(gray, blurred)
    gray_values = list(gray.getdata())
    background = sorted(gray_values)[len(gray_values) // 2]
    brightness_floor = min(210, max(70, background + 28))
    return Image.eval(
        ImageChops.multiply(
            gray.point(lambda value: 255 if value >= brightness_floor else 0),
            high_pass.point(lambda value: 255 if value >= 4 else 0),
        ),
        lambda value: 255 if value else 0,
    )


def dark_feature_mask(image: Image.Image) -> Image.Image:
    gray = image.convert("L")
    blurred = gray.filter(ImageFilter.GaussianBlur(max(1.0, min(gray.size) / 20)))
    high_pass = ImageChops.subtract(blurred, gray)
    gray_values = list(gray.getdata())
    background = sorted(gray_values)[len(gray_values) // 2]
    darkness_ceiling = max(45, min(190, background - 28))
    return Image.eval(
        ImageChops.multiply(
            gray.point(lambda value: 255 if value <= darkness_ceiling else 0),
            high_pass.point(lambda value: 255 if value >= 4 else 0),
        ),
        lambda value: 255 if value else 0,
    )


def candidate_feature_mask(image: Image.Image) -> Image.Image:
    return ImageChops.lighter(feature_mask(image), dark_feature_mask(image))


def mask_overlap_score(reference_mask: Image.Image, candidate_mask: Image.Image) -> float:
    intersection = ImageChops.multiply(reference_mask, candidate_mask).histogram()[255]
    reference_pixels = reference_mask.histogram()[255]
    candidate_pixels = candidate_mask.histogram()[255]
    if not reference_pixels or not candidate_pixels or not intersection:
        return 0.0
    precision = intersection / candidate_pixels
    recall = intersection / reference_pixels
    return 2 * precision * recall / (precision + recall)


def mask_is_within_box(
    mask: Image.Image, box: tuple[int, int, int, int]
) -> bool:
    bounds = mask.getbbox()
    if bounds is None:
        return True
    left, top, right, bottom = box
    return (
        bounds[0] >= left
        and bounds[1] >= top
        and bounds[2] <= right
        and bounds[3] <= bottom
    )


def detect_notebooklm_watermark(
    image: Image.Image,
    reference: Image.Image,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> DetectionResult:
    base = image.convert("RGB")
    expected_box = normalized_anchor_box(base.size)
    reference_rgb = reference.convert("RGB")
    reference_mask = feature_mask(reference_rgb)
    score_support = reference_mask.filter(ImageFilter.MaxFilter(3))
    box_width = expected_box[2] - expected_box[0]
    box_height = expected_box[3] - expected_box[1]
    reference_width, reference_height = reference_rgb.size
    confidence = 0.0
    anchor_box = expected_box
    use_dark_features = False

    for offset_y in range(-16, 17, 2):
        for offset_x in range(-12, 13, 2):
            shift_x = round(offset_x * box_width / reference_width)
            shift_y = round(offset_y * box_height / reference_height)
            candidate_box = (
                expected_box[0] + shift_x,
                expected_box[1] + shift_y,
                expected_box[2] + shift_x,
                expected_box[3] + shift_y,
            )
            if (
                candidate_box[0] < 0
                or candidate_box[1] < 0
                or candidate_box[2] > base.width
                or candidate_box[3] > base.height
            ):
                continue
            candidate_small = base.crop(candidate_box).resize(
                reference_rgb.size, Image.Resampling.LANCZOS
            )
            bright_mask = feature_mask(candidate_small)
            bright_raw_score = mask_overlap_score(reference_mask, bright_mask)
            bright_candidate = ImageChops.multiply(bright_mask, score_support)
            dark_mask = dark_feature_mask(candidate_small)
            dark_raw_score = mask_overlap_score(reference_mask, dark_mask)
            dark_candidate = ImageChops.multiply(dark_mask, score_support)
            bright_supported_score = mask_overlap_score(reference_mask, bright_candidate)
            bright_score = (
                bright_supported_score
                if bright_raw_score >= BRIGHT_SUPPORT_RAW_FLOOR
                else bright_raw_score
            )
            dark_supported_score = mask_overlap_score(reference_mask, dark_candidate)
            dark_score = (
                dark_supported_score
                if dark_raw_score >= DARK_CONFIDENCE_THRESHOLD
                else dark_raw_score
            )
            if bright_score > confidence:
                confidence = bright_score
                anchor_box = candidate_box
                use_dark_features = False
            if dark_score > confidence:
                confidence = dark_score
                anchor_box = candidate_box
                use_dark_features = True

    full_mask = Image.new("L", base.size, 0)
    required_confidence = (
        DARK_CONFIDENCE_THRESHOLD if use_dark_features else confidence_threshold
    )
    if confidence < required_confidence:
        return DetectionResult(confidence, full_mask, anchor_box, 0, use_dark_features)

    candidate = base.crop(anchor_box)
    support = reference_mask.filter(ImageFilter.MaxFilter(3))
    candidate_full_mask = dark_feature_mask(candidate) if use_dark_features else feature_mask(candidate)
    support_full = support.resize(candidate.size, Image.Resampling.NEAREST)
    precise = ImageChops.multiply(candidate_full_mask, support_full)
    scale = max(candidate.width / reference_rgb.width, candidate.height / reference_rgb.height)
    dilation = max(3, round(scale * 3))
    if dilation % 2 == 0:
        dilation += 1
    precise = precise.filter(ImageFilter.MaxFilter(dilation))
    full_mask.paste(precise, anchor_box)
    changed_pixels = full_mask.histogram()[255]

    max_changed = round(MAX_CHANGED_PIXEL_RATIO * base.width * base.height)
    if (
        changed_pixels == 0
        or changed_pixels > max_changed
        or not mask_is_within_box(full_mask, anchor_box)
    ):
        return DetectionResult(
            confidence, Image.new("L", base.size, 0), anchor_box, 0, use_dark_features
        )
    return DetectionResult(
        confidence, full_mask, anchor_box, changed_pixels, use_dark_features
    )


def make_watermark_mask(
    roi: Image.Image,
    blur_radius: float,
    difference_threshold: int,
    brightness_threshold: int,
    dilate: int,
) -> Image.Image:
    gray = roi.convert("L")
    blurred = gray.filter(ImageFilter.GaussianBlur(blur_radius))
    high_pass = ImageChops.subtract(gray, blurred)
    mask = Image.new("L", roi.size, 0)
    gray_data = gray.load()
    diff_data = high_pass.load()
    mask_data = mask.load()

    width, height = roi.size
    for y in range(height):
        for x in range(width):
            if diff_data[x, y] >= difference_threshold and gray_data[x, y] >= brightness_threshold:
                mask_data[x, y] = 255

    size = max(3, dilate if dilate % 2 == 1 else dilate + 1)
    return mask.filter(ImageFilter.MaxFilter(size))


def inpaint_average(roi: Image.Image, mask: Image.Image, max_iterations: int) -> Image.Image:
    work = roi.convert("RGB")
    pixels = work.load()
    mask_pixels = mask.load()
    width, height = work.size
    masked = {(x, y) for y in range(height) for x in range(width) if mask_pixels[x, y] > 0}

    for _ in range(max_iterations):
        if not masked:
            break
        updates: list[tuple[int, int, tuple[int, int, int]]] = []
        for x, y in list(masked):
            neighbours = []
            for ny in range(max(0, y - 1), min(height, y + 2)):
                for nx in range(max(0, x - 1), min(width, x + 2)):
                    if (nx, ny) != (x, y) and (nx, ny) not in masked:
                        neighbours.append(pixels[nx, ny])
            if neighbours:
                count = len(neighbours)
                red = sum(color[0] for color in neighbours) // count
                green = sum(color[1] for color in neighbours) // count
                blue = sum(color[2] for color in neighbours) // count
                updates.append((x, y, (red, green, blue)))

        if not updates:
            break
        for x, y, color in updates:
            pixels[x, y] = color
            masked.remove((x, y))

    return work


def repair_one(
    source: Path,
    destination: Path,
    width_ratio: float,
    height_ratio: float,
    blur_radius: float,
    difference_threshold: int,
    brightness_threshold: int,
    dilate: int,
    max_iterations: int,
    reference_path: Path = DEFAULT_REFERENCE,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> RepairResult:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not reference_path.exists():
        shutil.copy2(source, destination)
        return RepairResult("SKIPPED", 0.0, 0)

    with Image.open(source) as img:
        base = img.convert("RGBA")
        with Image.open(reference_path) as reference:
            detection = detect_notebooklm_watermark(
                base, reference, confidence_threshold=confidence_threshold
            )
        if detection.mask.getbbox() is None:
            shutil.copy2(source, destination)
            return RepairResult("SKIPPED", detection.confidence, 0)

        box = detection.anchor_box
        roi = base.crop(box).convert("RGB")
        alpha = base.crop(box).getchannel("A")
        mask = detection.mask.crop(box)
        repaired = inpaint_average(roi, mask, max_iterations=max_iterations)
        repaired_rgba = repaired.convert("RGBA")
        repaired_rgba.putalpha(alpha)

        base.paste(repaired_rgba, box)
        if source.suffix.lower() in {".jpg", ".jpeg"}:
            base.convert("RGB").save(destination, quality=95, subsampling=0)
        else:
            base.save(destination)
    return RepairResult("REMOVED", detection.confidence, detection.changed_pixels)


def unique_qa_samples(records: list[RepairRecord]) -> list[RepairRecord]:
    removed = [record for record in records if record.result.status == "REMOVED"]
    samples: list[RepairRecord] = []
    for record in removed[:2] + removed[-2:]:
        if record not in samples:
            samples.append(record)
    return samples


def generate_qa_contact_sheet(records: list[RepairRecord], qa_path: Path) -> Path | None:
    samples = unique_qa_samples(records)
    if not samples:
        return None

    crop_width = 1200
    crop_height = 680
    thumb_width = 500
    thumb_height = 273
    label_height = 38
    row_height = thumb_height + label_height
    canvas = Image.new("RGB", (thumb_width * 3, row_height * len(samples)), "white")
    draw = ImageDraw.Draw(canvas)

    for row, record in enumerate(samples):
        with Image.open(record.source) as before, Image.open(record.destination) as after:
            box = (
                max(0, before.width - crop_width),
                max(0, before.height - crop_height),
                before.width,
                before.height,
            )
            source_crop = before.convert("RGB").crop(box)
            output_crop = after.convert("RGB").crop(box)
            diff = ImageChops.difference(source_crop, output_crop)
            mask = diff.convert("L").point(lambda value: 255 if value else 0)
            diff_overlay = Image.composite(
                Image.new("RGB", source_crop.size, (255, 30, 30)),
                ImageEnhance.Brightness(source_crop).enhance(0.35),
                mask,
            )

            thumbs = []
            for image in (source_crop, output_crop, diff_overlay):
                thumbnail = image.copy()
                thumbnail.thumbnail((thumb_width, thumb_height), Image.Resampling.LANCZOS)
                thumbs.append(thumbnail)

            y = row * row_height
            for col, thumbnail in enumerate(thumbs):
                canvas.paste(thumbnail, (col * thumb_width, y))
            draw.text(
                (4, y + thumb_height + 4),
                f"{record.source.name} source conf={record.result.confidence:.3f}",
                fill="black",
            )
            draw.text((thumb_width + 4, y + thumb_height + 4), "safe output", fill="black")
            draw.text(
                (thumb_width * 2 + 4, y + thumb_height + 4),
                "actual changed pixels in red",
                fill="black",
            )

    qa_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(qa_path, quality=94)
    return qa_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Remove small NotebookLM watermark strokes in the bottom-right corner.")
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("watermark_removed_inpaint"))
    parser.add_argument("--width-ratio", type=float, default=0.14)
    parser.add_argument("--height-ratio", type=float, default=0.12)
    parser.add_argument("--blur-radius", type=float, default=10.0)
    parser.add_argument("--difference-threshold", type=int, default=10)
    parser.add_argument("--brightness-threshold", type=int, default=90)
    parser.add_argument("--dilate", type=int, default=17)
    parser.add_argument("--max-iterations", type=int, default=160)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument(
        "--confidence-threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD
    )
    parser.add_argument("--qa-path", type=Path)
    parser.add_argument("--no-qa", action="store_true")
    args = parser.parse_args()

    roots = [path.resolve() for path in args.inputs if path.exists()]
    images = list(iter_images(roots))
    if not images:
        print("No images found.")
        return 1

    removed = 0
    skipped = 0
    records: list[RepairRecord] = []
    for image in images:
        destination = relative_output_path(image.resolve(), roots, args.output.resolve())
        result = repair_one(
            image,
            destination,
            width_ratio=args.width_ratio,
            height_ratio=args.height_ratio,
            blur_radius=args.blur_radius,
            difference_threshold=args.difference_threshold,
            brightness_threshold=args.brightness_threshold,
            dilate=args.dilate,
            max_iterations=args.max_iterations,
            reference_path=args.reference,
            confidence_threshold=args.confidence_threshold,
        )
        if result.status == "REMOVED":
            removed += 1
        else:
            skipped += 1
        records.append(RepairRecord(image, destination, result))
        print(
            f"{result.status} confidence={result.confidence:.3f} "
            f"changed={result.changed_pixels} {image} -> {destination}"
        )

    if not args.no_qa:
        qa_path = args.qa_path or args.output.resolve() / "_qa_source_output_diff.jpg"
        generated_qa = generate_qa_contact_sheet(records, qa_path)
        if generated_qa:
            print(f"QA {generated_qa}")

    print(
        f"Done. Processed {len(images)} image(s): "
        f"removed={removed}, skipped={skipped}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
