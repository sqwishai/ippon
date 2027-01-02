"""ippon's one catalogue: every model and build it loads by name, what has been checked of each and how it came out,
a GGUF build's pinned file, and the facts setup and `ippon recommend` read of a model. docs/models.md's table
(`scripts/models_table.py`), `ippon check`, the short model names (names.py: a build's `name`, FAMILY:TAG, as `ippon
pull d1-2b:q8_0` takes it), the GGUF builds (gguf/builds.py), `ippon suite`'s models and the licences ippon names
(licences.py) all read it.

A build's `status`:

- "verified": its answers are within the bound of a reference (docs/accuracy.md): the creator's own code in fp32 on
  the creator's requests, in the creator's bf16 where its fp32 fits no 48 GB Mac (the note says so), or, for a
  quantized build, the code it was published for (`verify --against`);
- "prompts": its prompts are token for token the creator's on the reference requests, its answers not checked
  against an fp32 reference (no reference fits a 48 GB Mac, or none is published);
- "past bound": its answers are checked and move past the bound: `distance` says by how much, the note why;
- "experimental": compatibility implemented, with outstanding full-model quality or serving gates in its note.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

# The licences the catalogue's models come under, as each names itself
APACHE, LFM, MIT, NONCOMMERCIAL = "Apache-2.0", "LFM Open License v1.0", "MIT", "CC BY-NC 4.0"
KETTEI = "Kettei Community Model License 1.0"
FASTINO = "Fastino Community License"
OPENMDW = "OpenMDW-1.1"
# Hugging Face's licence identifiers (a model card's `license`), as their licences name themselves
LICENCES = {
    "apache-2.0": APACHE,
    "mit": MIT,
    "cc-by-4.0": "CC BY 4.0",
    "cc-by-nc-4.0": NONCOMMERCIAL,
    "cc-by-sa-4.0": "CC BY-SA 4.0",
    "cc-by-nc-sa-4.0": "CC BY-NC-SA 4.0",
    "llama3.1": "Llama 3.1 Community License",
    "gemma": "Gemma Terms of Use",
    "openmdw-1.1": OPENMDW,
}
# Open-source licences, which ask nothing of a user: setup names any other licence as it downloads the model. No
# licence is asked to be accepted (as with mlx-lm, transformers and Ollama); its name and link show on `pull`, in
# Result.diagnostics and in /v1/models.
OPEN = frozenset(
    {
        "apache-2.0",
        "mit",
        "bsd-2-clause",
        "bsd-3-clause",
        LFM.casefold(),
        FASTINO.casefold(),
    }
)

# What the agent commands and `ippon start` load when neither setup nor the caller names a model: Kettei Core at 8
# bits, where it fits (onboarding.default_model gives a Mac it doesn't fit, an 8 GB one, the model to start with)
DEFAULT_MODEL = "kettei-core:q8"

Status = Literal["verified", "prompts", "past bound", "experimental"]


def status_line(status: str, note: str) -> str:
    """A build's status with its note, in a line: "past bound (...)"; the status alone without one."""
    return f"{status}{' (' + note + ')' if note else ''}"


@dataclass(frozen=True)
class Gguf:
    """A GGUF build's pinned file: its repository's revision, the file, its sha256 and header digest, and its picture
    and audio parts, a file of their own beside it (llama.cpp's --mmproj), if any. The creator's small files (config,
    tokenizer, templates) it is read with come from its model's first build, at that build's pin unless
    `base_revision` names the one its answers were checked with; `files`, JSON files of the GGUF's own repository at
    its revision, stand in for the base's of the same name (H2O's package/serve_config.json, its llama.cpp setup)."""

    revision: str
    file: str
    sha256: str
    header: str  # sha256 of the header's bytes (`gguf.header.Header.digest`)
    mmproj: str = ""
    mmproj_sha256: str = ""
    mmproj_header: str = ""
    base_revision: str = ""
    files: tuple[str, ...] = ()


@dataclass(frozen=True)
class Size:
    """A build's download in decimal GB, including its GGUF media file, and an optional format label.
    For memory estimates, Named.resident accounts for weights that stay on disk."""

    gigabytes: float
    form: str = ""

    def __str__(self) -> str:
        return f"{self.gigabytes:.1f} GB" + (f" ({self.form})" if self.form else "")


@dataclass(frozen=True)
class Build:
    # what loads it: a Hub id pinned to the revision its answers were verified at (org/name@commit, so a pull never
    # takes a later main), a GGUF build (repo:QUANT, pinned by `gguf`), or an Ollama build (ollama://name:tag)
    load: str
    weights: Size  # what its weights take, as published
    status: Status
    note: str = ""  # how it came out, for the table
    name: str = ""  # its short name, FAMILY:TAG (names.py: `ippon pull d1-2b:q8_0`); "" for one without
    # what a request may carry besides text, for this build (a GGUF build's media parts are in its mmproj file), and
    # how the answers about it came out, as `status` (`ippon recommend images`)
    media: tuple[tuple[str, Status], ...] = ()
    # the file under references/ its answers were checked against (the creator's, for text), shipped in the wheel so
    # `ippon verify NAME` checks it on any Mac without a clone; "" for a build with none
    reference: str = ""
    # its references in the attention layouts a setting chooses besides decision.json's (decision_attention_layout),
    # each (layout, file under references/), shipped too: `ippon verify NAME` checks the one the model loads in
    layouts: tuple[tuple[str, str], ...] = ()
    # a build past the bound: the largest distance of its answers from the creator's fp32 ones, as recorded (`ippon
    # suite` takes a verify within 10% of it as matching the record)
    distance: float | None = None
    gguf: Gguf | None = None  # a GGUF build's pinned file
    # the GB its weights hold in memory with every part a request may load, where that is well under its download (None:
    # about its download). A load reads the vocabulary tables' rows from the file on the CPU (admission.resident_bytes):
    # Kettei Core at 8 bits held 3.7 GiB on an 8 GB M1 Air, with answers 0.030 from the reference against a bound of
    # 0.037 (benchmarks/results/m1-2026-11-05-kettei). MOBIUS-1 Flash's builds held these on an M5 Pro with its vision
    # tower and six extensions loaded, excluding cached prefixes. Its 2.0 GB embedding stays on disk.
    resident: float | None = None

    def __post_init__(self) -> None:
        if (self.status == "past bound") != (self.distance is not None):
            raise ValueError(f"{self.load}: a build past the bound, and only one, records its distance")
        if (self.gguf is not None) != (":" in self.load and not self.load.startswith("ollama://")):
            raise ValueError(f"{self.load}: a GGUF build, and only one, pins its file")

    @property
    def answers(self) -> str:
        """How its answers stand, in a line (`status_line`): the docs' table of builds."""
        return status_line(self.status, self.note)

    @property
    def gigabytes(self) -> float:
        """What its weights take, in GB (10^9 bytes)."""
        return self.weights.gigabytes


@dataclass(frozen=True)
class Model:
    """A model and its builds, starting with the creator's checkpoint.

    Use the creator's release date, or the first Hub commit with weights when no launch date is available.
    The starter priority is independent of release order. Setup and recommend prefer lower numbers.
    """

    name: str
    licence: str
    creator: str
    parameters: str
    released: str
    builds: tuple[Build, ...]
    starter: int | None = None


_MODELS = (
    Model(
        "Clef-Flash",
        APACHE,
        creator="Cloudflare",
        parameters="9B",
        released="2026-10-01",  # https://blog.cloudflare.com/clef-decision-models/
        builds=(
            Build(
                "Cloudflare/clef-flash@8b2e5fd17c09fd49bc2880b805d5323ec7ff4ff3",
                Size(19.1, "bf16"),
                "prompts",
                "and its head on a random instance",
                name="clef-flash:bf16",
                reference="clef/clef-flash.tokens.json.gz",
                media=(("images", "prompts"), ("videos", "prompts")),
            ),
            Build(
                "mlx-community/clef-flash-8bit@5a195dc147926b63b1d139691ed4480ca9f92c0e",
                Size(10.7),
                "verified",
                "within the bound of the build's own code",
                name="clef-flash:8bit",
                reference="clef/clef-flash.tokens.json.gz",
                media=(("images", "prompts"), ("videos", "prompts")),
            ),
            Build(
                "ggml-org/Clef-Flash-GGUF:Q8_0",
                Size(9.7),
                "verified",
                "every tensor, and 0.031 from the full checkpoint",
                name="clef-flash:q8_0",
                reference="clef/clef-flash.tokens.json.gz",
                gguf=Gguf(
                    revision="8aa35d1cc7e141f3771e564eeb630a501597c681",
                    file="Clef-Flash-Q8_0.gguf",
                    sha256="87a232aa1f7495cfc90ce22f08bb3779655e1b05c991c84b21afa4c1c8c4e0f5",
                    header="93e7f47fa7de5ebe61c42fb0d7edaf8b9a64a3e671b096465a97030b4befd45c",
                ),
            ),
            Build(
                "ollama://clef-flash:9b-mxfp8",
                Size(12.4),
                "experimental",
                (
                    "0.00113 from the same weights in fp32. Ollama 0.40.13's own answers 0.378 from them, past 0.01. "
                    "Original fp32 quality unmeasured"
                ),
                name="clef-flash:mxfp8",
            ),
        ),
    ),
    Model(
        "d1-2B",
        LFM,
        creator="Liquid AI",
        parameters="2B",
        released="2026-10-27",  # https://www.liquid.ai/blog/lfm3
        builds=(
            Build(
                "LiquidAI/d1-2B@8d1a2371d74692795ed438fef5c425f2978c80f0",
                Size(3.8, "bf16"),
                "verified",
                (
                    "0.0012, bound 0.016. Images 0.0016, bound 0.01. Videos 0.0015, bound 0.01. Typed questions "
                    "0.0005, bound 0.0231"
                ),
                name="d1-2b:bf16",
                reference="d1/d1-2B.json.gz",
                media=(("images", "verified"), ("videos", "verified")),
            ),
            Build(
                "LiquidAI/d1-2B-GGUF:Q8_0",
                Size(2.0),
                "verified",
                "Text 0.0102, bound 0.0162. Images 0.0148 and videos 0.0216, both past the bound of 0.01. "
                "On single questions, 0.0023 from llama.cpp b11960 on the same file",
                name="d1-2b:q8_0",
                reference="d1/d1-2B.json.gz",
                gguf=Gguf(
                    revision="929bede74eacc1f46df9785207e979717818c639",
                    file="d1-2B-Q8_0.gguf",
                    sha256="21ae6d9eb6cbb9f5817786b95f3b08f9ea307abef91acc7726ce852c4d7fa687",
                    header="27994e468845d8677c95c05660f386a2aba0fc9686861a8f1c32bf031fd1b983",
                    mmproj="mmproj-d1-2B-Q8_0.gguf",
                    mmproj_sha256="577bf3ff355e0d68c3c6e06897e4aa3554b371114e063aabc8c8839fc2f3eecc",
                    mmproj_header="e06ef1abf38feea086cd19e000464a7e266828adf1d377449c9554769b290a1f",
                ),
                media=(("images", "past bound"), ("videos", "past bound")),
            ),
            Build(
                "LiquidAI/d1-2B-GGUF:Q4_0",
                Size(1.3),
                "past bound",
                (
                    "the build's own Q4_0 at 0.21 from the full checkpoint's fp32, bound 0.016, top answer changed on "
                    "3 of 30. 0.0016 from llama.cpp b11960's on the same file"
                ),
                name="d1-2b:q4_0",
                distance=0.21,
                reference="d1/d1-2B.json.gz",
                # its Q8_0 mmproj file reads them: images 0.10 and videos 0.18 from Liquid's fp32 (docs/accuracy.md)
                media=(("images", "past bound"), ("videos", "past bound")),
                gguf=Gguf(
                    revision="929bede74eacc1f46df9785207e979717818c639",
                    file="d1-2B-Q4_0.gguf",
                    sha256="c28038f83f9585e271035e5e6757a33d14612cefc93a2df4767e61e87090495a",
                    header="f5006208b6419fb1eeb9401290adf2135738adb929a520254efce9291f10213f",
                    mmproj="mmproj-d1-2B-Q8_0.gguf",
                    mmproj_sha256="577bf3ff355e0d68c3c6e06897e4aa3554b371114e063aabc8c8839fc2f3eecc",
                    mmproj_header="e06ef1abf38feea086cd19e000464a7e266828adf1d377449c9554769b290a1f",
                ),
            ),
            Build(
                "ollama://d1:2b",
                Size(3.9),
                "verified",
                "Ollama's default d1 build, BF16, at 0.0012, bound 0.016. Ollama 0.40.13's own answers 0.0125",
            ),
            Build(
                "ollama://d1:2b-mxfp8",
                Size(2.4),
                "past bound",
                (
                    "0.10, bound 0.016, one top answer changed. Ollama 0.40.13's own answers 0.081 on the requests "
                    "it takes"
                ),
                distance=0.1,
            ),
        ),
    ),
    Model(
        "d1-Omni-2B",
        LFM,
        creator="Liquid AI",
        parameters="2B",
        released="2026-10-27",
        builds=(
            Build(
                "LiquidAI/d1-Omni-2B@a0b7ef8eb06a45718a171cf08ac774a5d34432b8",
                Size(4.3, "bf16"),
                "verified",
                (
                    "0.0018, bound 0.017. Images 0.0048, bound 0.019. Clips 0.0010, bound 0.014. Videos 0.0021, "
                    "bound 0.0145. Typed questions 0.0015, bound 0.0402. Explicit video bf16 0.0156, past bound"
                ),
                name="d1-omni-2b:bf16",
                reference="d1/d1-omni-2B.json.gz",
                media=(("images", "verified"), ("audio", "verified"), ("videos", "verified")),
            ),
            Build(
                "LiquidAI/d1-Omni-2B-GGUF:Q8_0",
                Size(2.2),
                "past bound",
                (
                    "the build's own Q8_0 at 0.045 from the full checkpoint's fp32, bound 0.017. 0.0024 from "
                    "llama.cpp b11960 on the same file. Images 0.0086 and audio 0.0076, both within bounds. "
                    "Videos 0.0348, past the bound of 0.0145"
                ),
                name="d1-omni-2b:q8_0",
                reference="d1/d1-omni-2B.json.gz",
                distance=0.045,
                media=(("images", "verified"), ("audio", "verified"), ("videos", "past bound")),
                gguf=Gguf(
                    revision="7caa4b216831f7bc2db635f1a8e996c4b0e2d2d7",
                    file="d1-Omni-2B-Q8_0.gguf",
                    sha256="a8c0c2ecddd5276b3301c1065f0a65b6146ac237864e6efdf778d70815160d53",
                    header="327e162f5d700e350aa9300f20d22b691620d9537040622f0ded43c8a75f481a",
                    mmproj="mmproj-d1-Omni-2B-Q8_0.gguf",
                    mmproj_sha256="df82c605f811ab76c6ad27dcdadb7573630a4e7fd8207b527bf5184beb2669b3",
                    mmproj_header="e114ed1ec2dc21948cc1c906c48da68abc1f3ad5a468cc831f842e0138b66b55",
                ),
            ),
            Build(
                "LiquidAI/d1-Omni-2B-GGUF:Q4_0",
                Size(1.4),
                "past bound",
                (
                    "the build's own Q4_0 at 0.16 from the full checkpoint's fp32, bound 0.017, top answer changed on "
                    "3 of 30. 0.0007 from llama.cpp b11960's on the same file"
                ),
                name="d1-omni-2b:q4_0",
                distance=0.16,
                reference="d1/d1-omni-2B.json.gz",
                # its Q8_0 mmproj file reads them: images 0.12, clips 0.12 and videos 0.10 from Liquid's fp32
                media=(("images", "past bound"), ("audio", "past bound"), ("videos", "past bound")),
                gguf=Gguf(
                    revision="7caa4b216831f7bc2db635f1a8e996c4b0e2d2d7",
                    file="d1-Omni-2B-Q4_0.gguf",
                    sha256="248f1a8bc88bed55436774178682514fe988f0ccd6c744b72a05d95f235c6a77",
                    header="ee5da8682f2e28ac63b4c59169fd43602dc5c2aa9373ad7955d6ea5bf5c6e7b6",
                    mmproj="mmproj-d1-Omni-2B-Q8_0.gguf",
                    mmproj_sha256="df82c605f811ab76c6ad27dcdadb7573630a4e7fd8207b527bf5184beb2669b3",
                    mmproj_header="e114ed1ec2dc21948cc1c906c48da68abc1f3ad5a468cc831f842e0138b66b55",
                ),
            ),
            Build(
                "ollama://d1-omni:2b",
                Size(4.4),
                "verified",
                (
                    "Ollama's default d1-omni build, BF16, at 0.0018, bound 0.017. Ollama 0.40.13's own answers "
                    "0.029, past it"
                ),
            ),
            Build(
                "ollama://d1-omni:2b-mxfp8",
                Size(2.9),
                "past bound",
                "0.15, bound 0.017. Ollama 0.40.13's own answers 0.15 on the requests it takes",
                distance=0.15,
            ),
        ),
    ),
    Model(
        "pplx-decider flash v1.3",
        APACHE,
        creator="Perplexity",
        parameters="4B",
        released="2026-11-12",  # https://community.perplexity.ai/c/announcements/9
        builds=(
            Build(
                "perplexity-ai/pplx-decider-flash-v1.3@aaccb835b1a2c7ebd23be1a78b0104c89f0a8f3d",
                Size(9.6, "bf16"),  # Locate's adapter and span head (locate-span/) included
                "verified",
                "0.0014, bound 0.031. Images 0.0030, bound 0.033. Locate 0.011, bound 0.023 (bf16 0.061, past it)",
                name="pplx-flash:bf16",
                reference="perplexity/pplx-decider-flash-v1.3.json.gz",
                media=(("images", "verified"),),
            ),
        ),
    ),
    Model(
        "elephant-1",
        MIT,
        creator="Base Labs",
        parameters="9B",
        released="2026-10-21",  # https://www.baseten.co/resources/changelog/elephant-1-and-mammoth-1-available-on-baseten/
        builds=(
            Build(
                "baselabs/elephant-1@b3f8a93462fb1051a9de031e94a7ff380e254072",
                Size(18.8, "bf16"),
                "verified",
                "0.0037, bound 0.025. Images 0.012, bound 0.020 (bf16 0.048, past it)",
                name="elephant:bf16",
                reference="elephant/elephant-1.json.gz",
                media=(("images", "verified"),),
            ),
        ),
    ),
    Model(
        "d3-mini",
        APACHE,
        creator="vllm-sr",
        parameters="4B",
        released="2026-10-10",
        builds=(
            Build(
                "vllm-sr/d3-mini@97dd054df4b3e0b3beb6af23ab8c82b7c0052e0e",
                Size(9.1),
                "verified",
                "0.0055, bound 0.029. Images 0.0090, bound 0.019. Videos 0.020, bound 0.048",
                name="d3-mini:bf16",
                reference="d3/d3-mini.json.gz",
                media=(("images", "verified"), ("videos", "verified")),
            ),
            Build(
                "ollama://d3:4b-mxfp8",
                Size(5.6),
                "past bound",
                (
                    "0.062 from the creator's fp32, bound 0.029, and 0.0059 from the build's own weights in fp32. "
                    "Ollama 0.40.13's own answers 0.050 on the requests it takes"
                ),
                name="d3-mini:mxfp8",
                reference="batching/d3-mini-mxfp8-dequantized.json.gz",
                distance=0.062,
            ),
            Build(
                "ollama://d3:4b-nvfp4",
                Size(4.0),
                "experimental",
                (
                    "0.00895 from the same weights in fp32, bound 0.01. Up to 0.018 from Ollama's own answers. "
                    "Original fp32 quality unmeasured. Loads only by name, with a drift warning"
                ),
                name="d3-mini:nvfp4",
            ),
        ),
    ),
    Model(
        "d3.1-nano",
        APACHE,
        creator="vllm-sr",
        parameters="2B",
        released="2026-11-12",
        builds=(
            Build(
                "vllm-sr/d3.1-nano@2235850e24a41221d669e87578e87f845dd3388b",
                Size(4.4),
                "verified",
                "0.0026, bound 0.018. Images 0.052, bound 0.059. Videos 0.015, bound 0.042",
                name="d3.1-nano:bf16",
                reference="d3/d3.1-nano.json.gz",
                media=(("images", "verified"), ("videos", "verified")),
            ),
            Build(
                "vllm-sr/d3.1-nano-FP8@235d738c70e12c6815d9f047053b4936292deef7",
                Size(3.4),
                "verified",
                (
                    "0.057 from vllm-sr's FP8 code in fp32, bound 0.079, one near tie. That code rounds each "
                    "projection's input to FP8, which ippon leaves in fp16 or bf16. Against the BF16 build's fp32 "
                    "answers ippon is 0.055 off and vllm-sr's FP8 code 0.064. Images 0.071 from them, bound 0.059. "
                    "Videos 0.028, bound 0.042"
                ),
                name="d3.1-nano:fp8",
                reference="d3/d3.1-nano-fp8.json.gz",
                media=(("images", "past bound"), ("videos", "verified")),
            ),
            Build(
                "vllm-sr/d3.1-nano-INT4@ceb23c154a2c79d4b11b420a3b1201c3ca801451",
                Size(2.5),
                "verified",
                (
                    "0.0097 from vllm-sr's INT4 code in fp32, bound 0.012. Against the BF16 build's fp32 answers "
                    "ippon is 0.111 off, top answer changed on 1 of 20, and vllm-sr's INT4 code 0.107. Images 0.081 "
                    "and videos 0.167 from them, bounds 0.059 and 0.042"
                ),
                name="d3.1-nano:int4",
                reference="d3/d3.1-nano-int4.json.gz",
                media=(("images", "past bound"), ("videos", "past bound")),
            ),
        ),
    ),
    Model(
        "Torchcast Decision 4B",
        APACHE,
        creator="Torchcast AI",
        parameters="4B",
        released="2026-10-12",
        builds=(
            Build(
                "torchcast-ai/torchcast-decision-4b@492bfb19662f3c6e601cc9c4bd2911ac95609ed4",
                Size(10.4, "bf16"),
                "verified",
                "0.0026, bound 0.043. Images 0.0080, bound 0.020 (bf16 0.031, past it)",
                name="torchcast:bf16",
                reference="torchcast/torchcast-decision-4b.json.gz",
                media=(("images", "verified"),),
            ),
        ),
    ),
    Model(
        "H2O-Lightning-4B",
        APACHE,
        creator="H2O.ai",
        parameters="4B",
        released="2026-10-02",
        builds=(
            Build(
                "h2oai/h2o-lightning-4b@16910602afefc1ac381cc2a2e6f4fd51856b8ac4",
                Size(9.3, "bf16"),
                "verified",
                "0.0022, bound 0.014. Images 0.0049, bound 0.038. Mode jevbench 0.0032, bound 0.019",
                name="h2o:bf16",
                reference="h2o/h2o-lightning-4b.json.gz",
                media=(("images", "verified"),),
            ),
            Build(
                "h2oai/h2o-lightning-4b-gguf:Q8_0",
                Size(5.2),
                "past bound",
                (
                    "the build's own Q8_0, read one way, at 0.029, bound 0.022. Mode jevbench 0.034, bound 0.021. "
                    "Images 0.011, bound 0.032"
                ),
                name="h2o:q8_0",
                reference="h2o/h2o-lightning-4b-gguf.json.gz",
                distance=0.029,
                media=(("images", "verified"),),
                # its source release, v2.0 at 47a1d72, has the model pin's weights, config and tokenizer; the launcher's
                # serve_config.json comes from the build's own package
                gguf=Gguf(
                    revision="7b02f9d44f34355cdcc7388704154f546aa5dedd",
                    file="h2o-lightning-4b-Q8_0.gguf",
                    sha256="0bca1f27fd7efd3b74f902d97bb50e3ccbf4e1a41df09a283a65abba4978df54",
                    header="5a2cefc064d23dc0771510da09a596e893359b615c436aa2a799a8b981bd013e",
                    mmproj="mmproj-lightning-f16.gguf",
                    mmproj_sha256="ff1270df723c5b4d5d47667749a3689fd3bcd15181388b42cc8bdf41b96b1298",
                    mmproj_header="11f73ce7feaf6dd6c54538b0a741a3597ab89f42eab9662b67688f4656560552",
                    files=("package/serve_config.json",),
                ),
            ),
        ),
    ),
    Model(
        "Jeff-1.1-Medium",
        NONCOMMERCIAL,
        creator="Jonathan Geuter",
        parameters="12B",
        released="2026-10-22",
        builds=(
            Build(
                "jgeuter/Jeff-1.1-Medium@540c40924dd67c715d3367309ba6744bac754b00",
                Size(25.4, "bf16"),
                "verified",
                "0.0516 from the creator's bf16 on the Mac's GPU, bound 0.057: its fp32 fits no 48 GB Mac",
                name="jeff:bf16",
                reference="jeff/jeff-1.1-medium.json.gz",
            ),
        ),
    ),
    Model(
        "Jeff-1.1-Qwen-4B",
        NONCOMMERCIAL,
        creator="Jonathan Geuter",
        parameters="4B",
        released="2026-10-22",
        builds=(
            Build(
                "jgeuter/Jeff-1.1-Qwen-4B@5401940b5a8c959cba82187ebfa2dce5a21abc0a",
                Size(9.1, "bf16"),
                "verified",
                "0.0038, bound 0.01",
                name="jeff-qwen-4b:bf16",
                reference="jeff/jeff-1.1-qwen-4b.json.gz",
            ),
        ),
    ),
    Model(
        "Kev 4B",
        APACHE,
        creator="Jared Palmer",
        parameters="4B",
        released="2026-09-19",
        builds=(
            Build(
                "jaredpalmer/kev-4b@6cfce5c2fa4b4bd64026336ab649c5ca78857d52",
                Size(9.5, "bf16, its base included"),
                "verified",
                "0.0029, bound 0.010",
                name="kev-4b:bf16",
                reference="kev/kev-4b.json.gz",
            ),
        ),
    ),
    Model(
        "GLiDE 2B",
        FASTINO,
        creator="Fastino",
        parameters="2B",
        released="2026-11-05",  # https://fastino.ai/blog/glide-decision-model-family
        builds=(
            Build(
                "fastino/GLiDE-2B@00f122c120cdeed82284106cb77d9bab5a50ad16",
                Size(3.8, "bf16"),
                "verified",
                "0.0051, bound 0.016",
                name="glide-2b:bf16",
                reference="glide/glide-2b.json.gz",
            ),
        ),
    ),
    Model(
        "GLiDE 9B",
        FASTINO,
        creator="Fastino",
        parameters="9B",
        released="2026-11-05",
        builds=(
            Build(
                "fastino/GLiDE-9B@ab54df5acba0eebf7df45560ffdaacd64e32df3b",
                Size(15.9, "bf16"),
                "verified",
                "0.0032, bound 0.011, its recurrent depth included, one near tie",
                name="glide-9b:bf16",
                reference="glide/glide-9b.json.gz",
            ),
        ),
    ),
    Model(
        "AutoTrust-Decider-Mini-9B",
        APACHE,
        creator="AutoTrust",
        parameters="9B",
        released="2026-09-26",
        builds=(
            Build(
                "autotrust/AutoTrust-Decider-Mini-9B@7ac669b8fb476ba926491e3d1c39f9330d68dbed",
                Size(18.1, "bf16"),
                "verified",
                "0.0010, bound 0.014",
                name="autotrust-mini-9b:bf16",
                reference="autotrust/decider-mini-9b.json.gz",
            ),
        ),
    ),
    Model(
        "Strands-Decider-E2B",
        APACHE,
        creator="StrandsAgents",
        parameters="2B active",
        released="2026-11-23",  # https://strandsagents.com/blog/introducing-strands-decider-v2/
        builds=(
            Build(
                "StrandsAgents/strands-decider-E2B-gemma4-v2-2611@eca68159a790d1e7ff93559d166dc3fbe24d5975",
                Size(10.3, "bf16"),
                "verified",
                "0.0031 mean TV (max 0.025, 180/180 top-1) against the creator's bf16 golden vectors; "
                "prompts verified (430 of 430)",
                name="strands-e2b:bf16",
                resident=3.8,
            ),
        ),
    ),
    Model(
        "Strands-Decider-E4B",
        APACHE,
        creator="StrandsAgents",
        parameters="4B active",
        released="2026-11-23",
        builds=(
            Build(
                "StrandsAgents/strands-decider-E4B-gemma4-v2-2611@1717bca732ba4ef8c8c531fbc9875fafaf858811",
                Size(16.0, "bf16"),
                "verified",
                "0.0037 mean TV (max 0.024, 90/90 top-1) against the creator's bf16 golden vectors; "
                "prompts verified (430 of 430)",
                name="strands-e4b:bf16",
                resident=8.0,
            ),
        ),
    ),
    Model(
        "Strands-Decider-12B",
        APACHE,
        creator="StrandsAgents",
        parameters="12B",
        released="2026-11-23",
        builds=(
            Build(
                "StrandsAgents/strands-decider-12B-gemma4-v2-2611@41d5dc0d20a4deb2835690eb7529ee92463f6c9f",
                Size(23.9, "bf16"),
                "verified",
                "0.0039 mean TV (max 0.034, 89/90 top-1, up to 32.7K tokens) against the creator's bf16 "
                "golden vectors; prompts verified (430 of 430)",
                name="strands-12b:bf16",
                resident=21.8,
            ),
        ),
    ),
    Model(
        "Nemotron 3.5 Decision 8B",
        OPENMDW,
        creator="NVIDIA",
        parameters="8B",
        released="2026-12-15",  # NVIDIA's model card, Release Date
        builds=(
            Build(
                "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16@23d5cfcfa6df559b92b1d4be81c7d980055f829e",
                Size(17.0, "bf16"),
                "verified",
                "0.0055, bound 0.021 (bf16 0.031, past it)",
                name="nemotron:bf16",
                reference="nemotron/decision-8b.json.gz",
                layouts=(("state_sees_no_questions", "nemotron/decision-8b-throughput.json.gz"),),
            ),
            Build(
                "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4@ef1a265d1bb1cf78685ef48cf249a9e3e0b28535",
                Size(7.1),
                "past bound",
                (
                    "0.192 from the creator's fp32, top answer changed on 2 of 25, and 0.0035 from the build's own "
                    "weights in fp32 (bound 0.036). NVIDIA's quantization-aware NVFP4 and FP8 weights, with "
                    "activations in fp16 where NVIDIA's serving quantizes them too. Loads only on request"
                ),
                name="nemotron:nvfp4",
                reference="nemotron/decision-8b.json.gz",
                layouts=(("state_sees_no_questions", "nemotron/decision-8b-throughput.json.gz"),),
                distance=0.192,
            ),
        ),
    ),
    Model(
        "MOBIUS-1 Flash",
        APACHE,
        creator="vllm-sr",
        parameters="9B",
        released="2026-12-28",
        builds=(
            Build(
                "vllm-sr/mobius-1-flash@4b60ab29d4ad62381f4af3deffca7c731031cc88",
                Size(17.7, "bf16"),
                "verified",
                "0.0045, bound 0.028. Images, videos and PDFs 0.029, bound 0.077. Extensions 0.025, bound 0.083",
                name="mobius-1-flash:bf16",
                resident=15.8,
                media=(("images", "verified"), ("videos", "verified")),
                reference="mobius/mobius-1-flash.json.gz",
            ),
            Build(
                "vllm-sr/mobius-1-flash-FP8@1605cd405eba4a812ff7204cc465950428260278",
                Size(10.8),
                "past bound",
                (
                    "0.147 from vllm-sr's FP8 code in fp32, bound 0.111, top answer changed on 2 of 29. That code "
                    "rounds each projection's input to FP8, which ippon leaves in fp16 or bf16. Against the BF16 "
                    "build's fp32 answers ippon is 0.204 off and vllm-sr's FP8 code 0.334. Images and PDFs 0.0064 "
                    "and videos 0.027 from them, bound 0.077. Extensions 0.111, bound 0.083"
                ),
                name="mobius-1-flash:fp8",
                resident=9.1,
                media=(("images", "verified"), ("videos", "verified")),
                reference="mobius/mobius-1-flash-fp8.json.gz",
                distance=0.147,
            ),
            Build(
                "vllm-sr/mobius-1-flash-INT4@b361f50b757ad436aa29577a607770ed5344fb65",
                Size(7.8),
                "verified",
                (
                    "0.0052 from vllm-sr's INT4 code in fp32, bound 0.034. Against the BF16 build's fp32 answers "
                    "ippon is 0.260 off, top answer changed on 5 of 31, and vllm-sr's INT4 code 0.259. Images and "
                    "PDFs 0.19 and videos 0.090 from them, bound 0.077. Extensions 0.070, bound 0.083"
                ),
                name="mobius-1-flash:int4",
                resident=6.3,
                media=(("images", "past bound"), ("videos", "past bound")),
                reference="mobius/mobius-1-flash-int4.json.gz",
            ),
        ),
    ),
    Model(
        "Kettei Core",
        KETTEI,
        creator="Sqwish Labs",
        parameters="3.7B",
        released="2026-10-18",
        starter=0,
        builds=(
            Build(
                "Sqwish/Kettei-Core@5a9821633c8bb15b92b677d368083ec04720d164",
                Size(10.1, "bf16"),
                "verified",
                "0.0109, bound 0.037",
                name="kettei-core:bf16",
                resident=7.6,
                reference="kettei/kettei-core.json.gz",
            ),
        ),
    ),
    Model(
        "Kettei Dot",
        KETTEI,
        creator="Sqwish Labs",
        parameters="0.9B",
        released="2026-10-18",
        starter=1,
        builds=(
            Build(
                "Sqwish/Kettei-Dot@a8ef982f8736cbac710899810f87bb53668be6d1",
                Size(2.2, "bf16"),
                "verified",
                "0.0048, bound 0.032 (bf16 0.043, past it)",
                name="kettei-dot:bf16",
                resident=1.8,
                reference="kettei/kettei-dot.json.gz",
            ),
        ),
    ),
)


def _media(model: Model) -> int:
    """How many kinds of media besides text a model reads: the catalogue's groups, text only first."""
    return len({kind for build in model.builds for kind, _ in build.media})


# Every list of models in one order: grouped by what they read, text only first, each group newest first. Models
# released together keep the catalogue's order, and each family keeps its creator's build order.
MODELS = tuple(sorted(_MODELS, key=lambda model: (_media(model), -date.fromisoformat(model.released).toordinal())))
BUILDS = tuple(b for m in MODELS for b in m.builds)  # every build, in the catalogue's order
