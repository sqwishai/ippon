"""PDFs among a request's images, read as their pages (media/pdf.py)."""

from __future__ import annotations

import base64
import io

import numpy as np
import pytest
from PIL import Image

from ippon.errors import ContextTooLong, InvalidRequest
from ippon.media.decode import load_rgb
from ippon.media.mobius import MAX_PDF_PAGES
from ippon.media.mobius import pdf as mobius_pdf
from ippon.media.pdf import LONG_SIDE, paged, pdfium
from ippon.schema import parse_request


def pdf(*colours: tuple[int, int, int], size: tuple[int, int] = (300, 200)) -> bytes:
    """A PDF of one page of each colour, `size` points each."""
    first, *rest = (Image.new("RGB", size, c) for c in colours)
    out = io.BytesIO()
    first.save(out, "PDF", save_all=True, append_images=rest, resolution=72.0)
    return out.getvalue()


def png(colour: tuple[int, int, int]) -> str:
    out = io.BytesIO()
    Image.new("RGB", (8, 8), colour).save(out, "PNG")
    return base64.b64encode(out.getvalue()).decode()


def test_a_pdf_among_images_is_read_as_its_pages_where_it_stands(monkeypatch: pytest.MonkeyPatch) -> None:
    """A PDF sent as a data URI between two images becomes its pages, in order, each its longer side LONG_SIDE
    pixels; one with more pages than a request holds images is refused before a page is drawn, for any model and
    for MOBIUS, which reads at most MAX_PDF_PAGES."""
    red, blue = (220, 20, 20), (20, 20, 220)
    sent = "data:application/pdf;base64," + base64.b64encode(pdf(red, blue)).decode()
    request = parse_request(
        {"state": "", "questions": {"q": {"type": "noul"}}, "images": [png((0, 0, 0)), sent, png((255, 255, 255))]}
    )
    images = paged(request, frozenset()).images
    assert [m.format for m in images] == ["png", "png", "png", "png"]
    first, second = (load_rgb(m, exif=False) for m in images[1:3])
    assert first.shape == (854, LONG_SIDE, 3)  # 300 x 200 points: 1,280 x 853.3, which PDFium rounds up
    np.testing.assert_allclose(first.reshape(-1, 3).mean(axis=0), red, atol=2)
    np.testing.assert_allclose(second.reshape(-1, 3).mean(axis=0), blue, atol=2)
    # a model that places images at the state's anchors finds one for each page, the images after numbered on
    anchored = parse_request(
        {
            "state": "Scan: <image:1>. Photo: <image:2>.",
            "questions": {"q": {"type": "noul"}},
            "images": [sent, png(red)],
        }
    )
    assert paged(anchored, frozenset({"images"})).state == "Scan: <image:1><image:2>. Photo: <image:3>."
    assert paged(anchored, frozenset()).state == anchored.state  # for any other model, the state's own text

    def drawn(*args: object, **kwargs: object) -> None:
        raise AssertionError("a page was drawn for a request that is refused")

    monkeypatch.setattr(pdfium().PdfPage, "render", drawn)
    for sent_images in ([pdf(*[red] * 13)], [None, pdf(*[red] * 12)]):  # past MAX_IMAGES, alone or with an image
        with pytest.raises(InvalidRequest, match="fewer pages"):
            paged(
                parse_request(
                    {
                        "state": "",
                        "questions": {"q": {"type": "noul"}},
                        "images": [png(blue) if p is None else base64.b64encode(p).decode() for p in sent_images],
                    }
                ),
                frozenset(),
            )
    with pytest.raises(ContextTooLong, match=f"over {MAX_PDF_PAGES} pages"):
        mobius_pdf(
            parse_request({"state": "", "questions": {"q": {"type": "noul"}}, "images": [sent]}).images[0],
            "images[1]",
            1,
        )
