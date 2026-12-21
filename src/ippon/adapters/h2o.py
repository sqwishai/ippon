"""H2O-Lightning-4B (H2O.ai, Apache-2.0): a Qwen3.5-4B decision model answering each question with the label of an
option, read as its own server reads it (h2o_lightning_shim.py with serve_config.json, the "cygnet" contract of v2.0
on), checked token for token against it (adapters/h2o_cygnet.py). It has two builds:

- the checkpoint (h2oai/h2o-lightning-4b), read two ways with its calibration head (h2o_head.py), as serve.sh's vLLM
  serves it;
- its Q8_0 GGUF build (h2oai/h2o-lightning-4b-gguf), read one way, as its launcher (h2o_lightning_llamacpp.py) serves
  it on llama.cpp, by the serve_config.json of the build's own package (`gguf.builds.Build.files`), which stands in for
  the checkpoint's: temperatures fitted to one-way reads, no head, the llama.cpp context. Its vision tower is its mmproj
  file (mmproj-lightning-f16.gguf), read as llama.cpp's --mmproj reads it; without it beside the GGUF file, text only.

Images (`Request.images`, as many as the context holds, where image.max_images, 8 or the launcher's 4, is the server's)
are decoded as the h2oai/vllm build serve.sh pins loads them (b05cc29, vLLM 0.30: turned by their EXIF orientation,
transparency composited on white), resized within image.max_pixels and the processor's floor of 65,536 pixels, and
read by the vision tower (adapters/qwen.py).
"""

from __future__ import annotations

from dataclasses import replace

from ..adapter import AdapterBase, LoadContext, Loaded
from ..arch import qwen35
from ..errors import UnsupportedModel
from ..gguf.header import Header
from ..gguf.names import Reads, Rule, qwen3vl_media_rules, qwen35_rules
from ..gguf.source import qwen35_differences
from ..media.qwen import QwenImages
from ..model_dir import API_VERSION, ModelDir
from .h2o_cygnet import MODES, H2OCygnet
from .h2o_head import LAYERS, Head
from .qwen import MIN_PIXELS

MODEL = "h2oai/h2o-lightning-4b"
ATTENTION_MODES = ("bidirectional", "causal")
WHITE = (255, 255, 255)  # vLLM's background for a transparent image (ImageMediaIO's rgba_background_color default)


def gguf_tensors(header: Header) -> tuple[list[Rule], int]:
    """A GGUF build's Qwen3.5, the output tied to the embedding (no output tensor), and its blocks, without the
    speculative decoding layer its block count includes (nextn_predict_layers) and the file leaves out."""
    return qwen35_rules(header), int(header.get("block_count")) - int(header.get("nextn_predict_layers", 0))


class H2OLightning(AdapterBase):
    api = API_VERSION
    name = "h2oai/h2o-lightning"
    gguf_rules = Reads(gguf_tensors, qwen3vl_media_rules)
    read_safely = ("calhead_4b_yfr.npz",)  # the calibration head's weights, which NumPy reads without pickles
    files = (
        "config.json",
        "serve_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "tokenizer/tokenizer.json",
        "tokenizer/tokenizer_config.json",
        "calhead_4b_yfr.json",
        "calhead_4b_yfr.npz",
        "preprocessor_config.json",
        "model*.safetensors",
        "model.safetensors.index.json",
    )

    def matches(self, model: ModelDir) -> bool:
        config = model.json("serve_config.json") if model.has("serve_config.json") else None
        return isinstance(config, dict) and config.get("model") == MODEL

    def gguf_check(self, header: Header, model: ModelDir) -> list[str]:
        """A GGUF build's Qwen3.5 against the config, and its attention (one way, as llama.cpp reads it), decision
        type and labels against serve_config.json's. The temperatures it carries are llama.cpp's own decision path's,
        which its launcher, and so ippon, does not read."""
        serve = model.json("serve_config.json") or {}
        differ = qwen35_differences(header, model.config)
        if not header.get("attention.causal", True):
            differ.append("non-causal attention against the creator's one-way GGUF")
        if header.get("decision.type") != "h2o-lightning":
            differ.append(f"decision type {header.get('decision.type')!r}, not h2o-lightning")
        if header.get("decision.labels") != [str(label) for label, _ in serve.get("wide_labels", [])]:
            differ.append("its labels differ from serve_config.json's")
        return differ

    def load(self, model: ModelDir, ctx: LoadContext) -> Loaded:
        """A build of v2.0 or later (adapters/h2o_cygnet.py) in ippon.json's `mode`, read as its serve_config.json's
        attention_mode says: two ways, or one way for the GGUF build, whose own serve_config.json stands in."""
        config = model.json("serve_config.json")
        prompt = config["prompt"]
        if prompt.get("contract") != "cygnet":
            raise UnsupportedModel(
                f"{model.path}: a build before v2.0, where ippon reads H2O-Lightning-4B from v2.0 on"
            )
        if (prompt.get("chat_template"), prompt.get("enable_thinking"), prompt.get("prefill"), prompt.get("trim")) != (
            True,
            False,
            "",
            True,
        ):
            raise UnsupportedModel(f"{model.path}: expected the trimmed chat template, thinking off, no prefill")
        reading = config.get("attention_mode")
        if reading not in ATTENTION_MODES or (model.source.kind == "gguf") != (reading == "causal"):
            raise UnsupportedModel(f"{model.path}: attention_mode {reading!r}, where ippon reads a GGUF build one way")
        name = MODES.get(str(model.settings().get("mode", "aa")))
        if name is None:
            raise UnsupportedModel(f"{model.path}: mode is one of {', '.join(MODES)}")
        weights = ctx.weights(model)
        backbone = ctx.backbone(qwen35, model, weights=weights, causal=reading == "causal")
        tokenizer = ctx.tokenizer(model, "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json")
        head = None
        which = (config.get("calibrator") or {}).get(name)
        if which is not None:
            pin = (config.get("calibrators") or {}).get(which) or {}
            if which != "residual" or "file" not in pin:
                raise UnsupportedModel(f"{model.path}: calibrator {which!r}, where ippon reads the residual head")
            head = Head.load(model.file(pin["file"]), pin.get("md5"))
            if head.width != len(LAYERS) * backbone.hidden_size:
                raise UnsupportedModel(f"{model.path}: a calibration head {head.width} values wide")
            backbone.taps = LAYERS
        image = config.get("image") or {}
        images = again = None
        if image:  # the server reads images only when serve_config.json has an image block
            images = QwenImages.attach(
                vision_named(model),
                ctx,
                backbone,
                weights,
                tokenizer,
                exif=True,
                pixels=(MIN_PIXELS, int(image["max_pixels"])),
                matte=WHITE,
            )
            budget = int(image.get("reread_budget") or 0)
            if images is not None and budget:
                again = rereading(images, budget)
        try:
            fmt = H2OCygnet.of(
                tokenizer,
                model.json("tokenizer/tokenizer_config.json"),
                config,
                name,
                backbone.hidden_size,
                output=backbone.output_matrix,
                head=head,
                images=images,
                again_images=again,
            )
        except UnsupportedModel as e:
            raise UnsupportedModel(f"{model.path}: {e}") from e
        return Loaded(
            backbone,
            fmt,
            {
                "mode": name,
                "attention_mode": reading,
                "calibration": "Y_FR head" if head is not None else "temperature",
                "noul_floor": fmt.mode.noul_floor,
                "labels": len(fmt.labels),
                "images": fmt.images_detail(),
            },
        )


def rereading(images: QwenImages, pixels: int) -> QwenImages:
    """The image re-read's reader: `images` at the server's re-read ceiling of `pixels` an image, with no total over
    a request's images, which the server's context bounds alone (H2OCygnet.cap counts each image at this size)."""
    return replace(images, config=images.config.pixels(MIN_PIXELS, pixels), budget=None)


def vision_named(model: ModelDir) -> ModelDir:
    """The model with its vision_config as transformers reads it: H2O's config.json names its vision tower's
    model_type "qwen3_5", the whole model's, and Qwen3_5Config builds that block as a Qwen3_5VisionConfig whatever it
    names (as the creator's vLLM and transformers load it)."""
    v = model.config.get("vision_config")
    if model.config.get("model_type") != "qwen3_5" or not isinstance(v, dict) or v.get("model_type") != "qwen3_5":
        return model
    return replace(model, config={**model.config, "vision_config": {**v, "model_type": "qwen3_5_vision"}})
