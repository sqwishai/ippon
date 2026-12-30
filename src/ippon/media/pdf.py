"""PDFs in requests: each page rendered as an image, as vllm-sr's MOBIUS code renders one (mobius_media._read_pdf).

A PDF sent among a request's images (base64, a `data:application/pdf;base64,` URI, or a file a Python caller names)
is read by every model that reads images as its pages, in order, where the PDF stands among them: PDFium (pypdfium2)
draws each page with its forms and annotations on white, its longer side 1,280 pixels, and the page is passed on as a
PNG, so the model's own image path reads it as it reads any picture. A model that reads PDFs itself (vllm-sr's MOBIUS,
which also reads their text) is given the PDF as sent. pypdfium2 is imported when a request first holds a PDF.
"""

from __future__ import annotations

import importlib
import io
import itertools
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from ..errors import InvalidRequest
from .decode import MAX_IMAGES, Media

if TYPE_CHECKING:
    from ..schema import Request, State

LONG_SIDE = 1280  # a page's longer side in pixels (mobius_media.PDF_LONG_SIDE)


def pdfium() -> Any:
    """pypdfium2, imported when a request first holds a PDF."""
    return importlib.import_module("pypdfium2")


def pages(media: Media, where: str = "a PDF", room: int = MAX_IMAGES) -> tuple[Media, ...]:
    """Each page of the PDF `media` as a PNG image, in order. InvalidRequest for one PDFium can't open (a password
    asks for a key ippon is never sent), one without pages, and one with more pages than the `room` its request has
    left for images, before any page is drawn."""
    module = pdfium()
    try:
        document = module.PdfDocument(media.data)
    except module.PdfiumError as error:
        if "password" in str(error).lower():
            raise InvalidRequest(f"{where}: the PDF is password-protected; send it unlocked") from None
        raise InvalidRequest(f"{where}: not a PDF PDFium can read ({error})") from None
    try:
        if len(document) < 1:
            raise InvalidRequest(f"{where}: the PDF has no pages")
        if len(document) > room:
            raise InvalidRequest(
                f"{where}: the PDF's {len(document)} pages with the request's other images are more than the "
                f"{MAX_IMAGES} images a request may hold: send fewer pages"
            )
        document.init_forms()
        out = []
        for number in range(len(document)):
            page = document[number]
            try:
                width, height = page.get_size()
                bitmap = page.render(
                    scale=LONG_SIDE / max(width, height),
                    may_draw_forms=True,
                    fill_color=(255, 255, 255, 255),
                    draw_annots=True,
                )
                png = io.BytesIO()
                bitmap.to_pil().convert("RGB").save(png, "PNG", compress_level=1)
            finally:
                page.close()
            out.append(Media.of(png.getvalue(), "image", f"{where}, page {number + 1}", limit=None))
        return tuple(out)
    finally:
        document.close()


def _paged(images: Sequence[Media]) -> list[tuple[Media, ...]]:
    """Each of `images` as the images it becomes: a PDF its pages, any other itself. InvalidRequest when that makes
    more than MAX_IMAGES images, before the page past them is drawn."""
    room, out = MAX_IMAGES - sum(m.format != "pdf" for m in images), []
    for i, m in enumerate(images):
        out.append(pages(m, f"images[{i}]", room) if m.format == "pdf" else (m,))
        room -= len(out[-1]) if m.format == "pdf" else 0
    return out


IMAGE_ANCHOR = re.compile(r"<image:(\d+)>")


def paged(request: Request, anchors: Collection[str]) -> Request:
    """`request` with each PDF among its images replaced by its pages, and, for a model that places images at the
    state's anchors (`anchors` holds "images"), each anchor of a PDF one anchor for each of its pages, the images after
    it numbered on: a state that places a 2-page PDF at <image:1> and a photo at <image:2> places them at <image:1>
    <image:2> and <image:3>. For any other model an anchor is the state's own text, left as written."""
    if not any(m.format == "pdf" for m in request.images):
        return request
    groups = _paged(request.images)
    images = tuple(p for group in groups for p in group)
    if "images" not in anchors:
        return replace(request, images=images)
    first = list(itertools.accumulate((len(g) for g in groups), initial=1))

    def anchor(match: re.Match[str]) -> str:
        n = int(match.group(1))
        if not 1 <= n <= len(groups):
            return match.group(0)
        return "".join(f"<image:{first[n - 1] + page}>" for page in range(len(groups[n - 1])))

    def placed(value: Any) -> Any:
        if isinstance(value, str):
            return IMAGE_ANCHOR.sub(anchor, value)
        if isinstance(value, Mapping):
            return {k: placed(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [placed(v) for v in value]
        return value

    state: State = placed(request.state)
    return replace(request, images=images, state=state)
