import argparse
import io
import json
import logging
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

COMPRESSION_LEVELS = [
    (150, 82),
    (130, 74),
    (115, 66),
    (100, 58),
    (85, 50),
]


def get_app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def setup_logger(logs_dir: Path) -> logging.Logger:
    logs_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = logs_dir / f"pdf_merger_{timestamp}.log"

    logger = logging.getLogger("pdf_merger")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def load_config(config_path: Path) -> dict:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_page_ranges(page_spec: str | None, total_pages: int) -> list[int]:
    """Convert 1-based page spec like '1-3,5' or 'all' into 0-based page indices."""
    if not page_spec or page_spec.strip().lower() == "all":
        return list(range(total_pages))

    selected: set[int] = set()
    parts = [part.strip() for part in page_spec.split(",") if part.strip()]

    for part in parts:
        if "-" in part:
            start_str, end_str = part.split("-", 1)
            start_page = int(start_str.strip())
            end_page = int(end_str.strip())
            if start_page < 1 or end_page < start_page or end_page > total_pages:
                raise ValueError(
                    f"Invalid range '{part}' for PDF with {total_pages} page(s)."
                )
            for p in range(start_page, end_page + 1):
                selected.add(p - 1)
        else:
            page_num = int(part)
            if page_num < 1 or page_num > total_pages:
                raise ValueError(
                    f"Page {page_num} out of bounds for PDF with {total_pages} page(s)."
                )
            selected.add(page_num - 1)

    return sorted(selected)


def resolve_unique_output_path(output_dir: Path, filename: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / filename
    if not target.exists():
        return target

    stem = target.stem
    suffix = target.suffix or ".pdf"
    counter = 1
    while True:
        candidate = output_dir / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def collect_staged_pdfs(staging_dir: Path, sort_by: str = "name") -> list[tuple[Path, str]]:
    pdf_files = [
        p for p in staging_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"
    ]

    if sort_by.lower() == "modified":
        pdf_files.sort(key=lambda p: (p.stat().st_mtime, p.name.lower()))
    else:
        pdf_files.sort(key=lambda p: p.name.lower())

    return [(pdf_path, "all") for pdf_path in pdf_files]


def build_merge_plan(config: dict, staging_dir: Path) -> list[tuple[Path, str]]:
    merge_all = bool(config.get("merge_all_in_folder", True))
    sort_by = str(config.get("sort_by", "name"))

    if merge_all:
        return collect_staged_pdfs(staging_dir, sort_by=sort_by)

    ordered = config.get("ordered_files", [])
    plan: list[tuple[Path, str]] = []
    if ordered:
        for entry in ordered:
            filename = entry.get("file", "").strip()
            pages = str(entry.get("pages", "all"))
            if not filename:
                continue
            plan.append((staging_dir / filename, pages))
    else:
        return collect_staged_pdfs(staging_dir, sort_by=sort_by)

    return plan


def compress_images_in_pdf(doc: fitz.Document, dpi: int, quality: int, logger: logging.Logger) -> None:
    """Downsample and JPEG-recompress embedded raster images in place."""
    seen_xrefs: set[int] = set()

    for page_index in range(len(doc)):
        page = doc[page_index]
        for img_info in page.get_images(full=True):
            xref = img_info[0]
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)

            try:
                base_img = doc.extract_image(xref)
                if not base_img or "image" not in base_img:
                    continue

                img_width = base_img.get("width", 0)
                img_height = base_img.get("height", 0)
                if img_width <= 0 or img_height <= 0:
                    continue

                rects = page.get_image_rects(xref)
                if rects:
                    max_pt_width = max(r.width for r in rects if r.width > 0)
                    max_pt_height = max(r.height for r in rects if r.height > 0)
                else:
                    max_pt_width = page.rect.width
                    max_pt_height = page.rect.height

                target_w = max(1, int((max_pt_width / 72.0) * dpi))
                target_h = max(1, int((max_pt_height / 72.0) * dpi))

                with Image.open(io.BytesIO(base_img["image"])) as pil_img:
                    if pil_img.mode in ("RGBA", "LA", "P"):
                        rgba = pil_img.convert("RGBA")
                        bg = Image.new("RGB", rgba.size, (255, 255, 255))
                        bg.paste(rgba, mask=rgba.split()[-1])
                        rgb_img = bg
                    else:
                        rgb_img = pil_img.convert("RGB")

                    if rgb_img.width > target_w or rgb_img.height > target_h:
                        rgb_img.thumbnail((target_w, target_h), Image.Resampling.LANCZOS)

                    buf = io.BytesIO()
                    rgb_img.save(buf, format="JPEG", quality=quality, optimize=True)
                    jpeg_bytes = buf.getvalue()

                doc.update_stream(xref, jpeg_bytes)
                doc.xref_set_key(xref, "Filter", "/DCTDecode")
                doc.xref_set_key(xref, "ColorSpace", "/DeviceRGB")
                doc.xref_set_key(xref, "Width", str(rgb_img.width))
                doc.xref_set_key(xref, "Height", str(rgb_img.height))
                doc.xref_set_key(xref, "BitsPerComponent", "8")
                for key_to_remove in ("/DecodeParms", "/SMask", "/Mask"):
                    if doc.xref_get_key(xref, key_to_remove.lstrip("/"))[0] != "null":
                        doc.xref_set_key(xref, key_to_remove, "null")

            except Exception as exc:
                logger.warning(f"Skipped re-encoding image xref {xref} on page {page_index + 1}: {exc}")


def shrink_pdf_under_limit(
    source_pdf_path: Path,
    final_output_path: Path,
    max_size_mb: float,
    logger: logging.Logger,
) -> None:
    """Ensure final_output_path stays under max_size_mb if source_pdf_path exceeds it."""
    max_bytes = int(max_size_mb * 1024 * 1024)
    initial_size = source_pdf_path.stat().st_size
    initial_mb = initial_size / (1024 * 1024)

    if initial_size < max_bytes:
        final_output_path.write_bytes(source_pdf_path.read_bytes())
        logger.info(
            f"Merged PDF is {initial_mb:.2f} MB (under {max_size_mb:.2f} MB limit). Saved directly."
        )
        return

    logger.info(
        f"Merged PDF is {initial_mb:.2f} MB (target: under {max_size_mb:.2f} MB). Compressing..."
    )

    best_temp_path: Path | None = None
    best_size = initial_size

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)

        for dpi, quality in COMPRESSION_LEVELS:
            candidate_path = tmp_dir / f"pass_{dpi}_{quality}.pdf"
            with fitz.open(source_pdf_path) as work_doc:
                compress_images_in_pdf(work_doc, dpi=dpi, quality=quality, logger=logger)
                work_doc.save(candidate_path, garbage=4, deflate=True)

            candidate_size = candidate_path.stat().st_size
            candidate_mb = candidate_size / (1024 * 1024)
            logger.info(f"Pass ({dpi} DPI, Q={quality}) -> {candidate_mb:.2f} MB")

            if candidate_size < best_size:
                best_size = candidate_size
                best_temp_path = candidate_path

            if candidate_size < max_bytes:
                final_output_path.write_bytes(candidate_path.read_bytes())
                logger.info(
                    f"Target met! Final size: {candidate_mb:.2f} MB (under {max_size_mb:.2f} MB)."
                )
                return

        if best_temp_path is not None and best_temp_path.exists():
            final_output_path.write_bytes(best_temp_path.read_bytes())
        else:
            final_output_path.write_bytes(source_pdf_path.read_bytes())

        final_mb = final_output_path.stat().st_size / (1024 * 1024)
        logger.warning(
            f"Lowest compression pass reached {final_mb:.2f} MB (limit: {max_size_mb:.2f} MB). Saved smallest version."
        )


def merge_pdfs(config: dict, base_dir: Path, logger: logging.Logger, dry_run: bool = False) -> None:
    staging_dir = (base_dir / config.get("staging_dir", "selected_pdfs")).resolve()
    output_dir = (base_dir / config.get("output_dir", "output_pdfs")).resolve()
    output_filename = config.get("output_filename", "merged_selected.pdf")
    max_size_mb = float(config.get("max_size_mb", 13.5))

    staging_dir.mkdir(parents=True, exist_ok=True)

    merge_plan = build_merge_plan(config, staging_dir)
    if not merge_plan:
        logger.warning(f"No PDF files found in '{staging_dir}'. Move selected PDFs there first.")
        return

    merged_doc = fitz.open()
    added_sources = 0
    total_pages_added = 0

    for pdf_path, page_spec in merge_plan:
        if not pdf_path.exists():
            logger.error(f"Missing source PDF, skipping: {pdf_path}")
            continue

        try:
            with fitz.open(pdf_path) as src_doc:
                if src_doc.is_encrypted:
                    logger.error(f"Encrypted PDF not supported without password, skipping: {pdf_path.name}")
                    continue

                page_indices = parse_page_ranges(page_spec, len(src_doc))
                if not page_indices:
                    logger.warning(f"No pages selected for {pdf_path.name}, skipping.")
                    continue

                if dry_run:
                    logger.info(
                        f"[DRY RUN] Would add {len(page_indices)} page(s) from '{pdf_path.name}' (pages: {page_spec})"
                    )
                else:
                    for idx in page_indices:
                        merged_doc.insert_pdf(src_doc, from_page=idx, to_page=idx)
                    logger.info(
                        f"Added {len(page_indices)} page(s) from '{pdf_path.name}' (pages: {page_spec})"
                    )

                added_sources += 1
                total_pages_added += len(page_indices)

        except Exception as exc:
            logger.error(f"Failed processing '{pdf_path.name}': {exc}")

    if added_sources == 0 or total_pages_added == 0:
        merged_doc.close()
        logger.warning("No pages were merged. Output file was not created.")
        return

    final_output_path = resolve_unique_output_path(output_dir, output_filename)

    if dry_run:
        merged_doc.close()
        logger.info(
            f"[DRY RUN] Complete: {total_pages_added} total page(s) from {added_sources} file(s) -> would save under {max_size_mb:.2f} MB to '{final_output_path}'"
        )
        return

    try:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            raw_merged_path = Path(tmp_dir_str) / "raw_merged.pdf"
            merged_doc.save(raw_merged_path, garbage=4, deflate=True)
            merged_doc.close()
            shrink_pdf_under_limit(raw_merged_path, final_output_path, max_size_mb, logger)
    finally:
        if not merged_doc.is_closed:
            merged_doc.close()

    logger.info(f"Final merged PDF saved to: {final_output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge staged PDFs and keep output under a size limit.")
    parser.add_argument(
        "--config",
        default="config.json",
        help="Path to JSON configuration file (default: config.json)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview which staged PDFs will be merged without writing output PDF.",
    )
    args = parser.parse_args()

    base_dir = get_app_dir()
    config_path = (base_dir / args.config).resolve()
    config = load_config(config_path)

    logs_dir = (base_dir / config.get("logs_dir", "logs")).resolve()
    logger = setup_logger(logs_dir)

    logger.info("Starting Staged PDF Merger...")
    merge_pdfs(config, base_dir, logger, dry_run=args.dry_run)
    logger.info("Staged PDF Merger finished.")


if __name__ == "__main__":
    main()