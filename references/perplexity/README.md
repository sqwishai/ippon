# Perplexity reference fixtures

`make_reference.py` and `make_media_reference.py` run the model creator's bundled `pplx_decider` code in its own
environment (the requirements.txt of the checkpoint). The library never imports that code. Both scripts ask the
questions of a request in the creator's default mode, `separate`, with one sequence per question after the context of
the request, as ippon does.

- `pplx-decider-flash-v1.3.json.gz` holds the creator's FP32 answers on its 16 text requests
  (`pplx-decider-flash-v1.3.requests.json`), and its bound, which is the distance of bf16 from fp32 plus 0.0005.
  One request, `combining-marks`, holds Hindi, Thai and decomposed accents.
- `pplx-decider-flash-v1.3-media.json.gz` holds its FP32 answers on the 17 image requests of
  `../requests/media-qwen.json`, with the ids, multimodal positions and pixel hashes of every sequence. Its bound
  comes from a bf16 run of the same requests.
- `overlength.json.gz` holds the creator's FP32 answers under an explicitly configured 256-token limit
  (`overlength.requests.json`). Each question is its own sequence with the complete state. If a question does not
  fit, the whole request is refused before any inference. It keeps the bound of the text reference.
- `overlength-default.tokens.json.gz` checks the 32,768-token default without inference. Two questions of 32,664
  tokens each are read as two sequences, and a 32,835-token question is refused. `overlength_requests.py` writes its
  requests.
- `pplx-decider-flash-v1.3-locate.json.gz` holds the creator's FP32 answers to the Locate questions of its 11
  requests (`locate.requests.json`), from `make_locate_reference.py`. Two of them are refused as the creator's code
  refuses them. For each sequence it holds the ids, the rows that the span head reads and their characters in the
  state. Its bound comes from a bf16 run, with the adapter and the span head kept in FP32 as the creator evaluates
  them.
- `locate-split.tokens.json.gz` checks without inference how Locate splits its questions under a 180-token limit
  (`locate-split.requests.json`). It holds halves, quarters, a single question that does not fit, and a request of
  129 questions.

ippon pins revision aaccb835b1a2c7ebd23be1a78b0104c89f0a8f3d, the newest, and the Locate fixtures are from it. The text
reference is from revision 3df8d577c17facbdc995536bfb65785f1582a1e6. Between the two, only
`locate-span/locate_config.json` and `release-manifest.json` changed, so every file that the decision questions read
is the same. The other fixtures are from revision d06fb3f2d97e0a52325a0d463c450cf0338f44fe. Between the two revisions, only tokenizer.json
changed. Its split now keeps combining marks with their letters. But the checkpoint's tokenizer_config.json names
Qwen2Tokenizer, and in the creator's code (transformers 5.17) the split of that class replaces the split of
tokenizer.json. So the creator's prompts are the same at both revisions, and `combining-marks` shows it.

To regenerate the fixtures in the creator's environment, set `MODEL` to the downloaded flash v1.3 directory and
`REV` to the revision of the fixture. Then run these commands.

```sh
python -I references/perplexity/make_reference.py --model "$MODEL" \
  --requests references/perplexity/pplx-decider-flash-v1.3.requests.json \
  --out references/perplexity/pplx-decider-flash-v1.3.json.gz \
  --repo perplexity-ai/pplx-decider-flash-v1.3 --revision "$REV"

python -I references/perplexity/make_media_reference.py --model "$MODEL" \
  --requests references/requests/media-qwen.json --media references/media/images \
  --out references/perplexity/pplx-decider-flash-v1.3-media.json.gz \
  --repo perplexity-ai/pplx-decider-flash-v1.3 --revision "$REV" --bf16

python -I references/perplexity/make_reference.py --model "$MODEL" \
  --requests references/perplexity/overlength.requests.json --out references/perplexity/overlength.json.gz \
  --repo perplexity-ai/pplx-decider-flash-v1.3 --revision "$REV" --max-length 256 --fp32-only --bound 0.0169

python -I references/perplexity/make_locate_reference.py --model "$MODEL" \
  --requests references/perplexity/locate.requests.json \
  --out references/perplexity/pplx-decider-flash-v1.3-locate.json.gz \
  --repo perplexity-ai/pplx-decider-flash-v1.3 --revision "$REV"

python -I references/perplexity/make_locate_reference.py --model "$MODEL" \
  --requests references/perplexity/locate-split.requests.json \
  --out references/perplexity/locate-split.tokens.json.gz \
  --repo perplexity-ai/pplx-decider-flash-v1.3 --revision "$REV" --tokens-only --max-length 180

python references/perplexity/overlength_requests.py > /tmp/pplx-default-limit.requests.json
python -I references/perplexity/make_reference.py --model "$MODEL" \
  --requests /tmp/pplx-default-limit.requests.json --out references/perplexity/overlength-default.tokens.json.gz \
  --repo perplexity-ai/pplx-decider-flash-v1.3 --revision "$REV" --tokens-only
```

For `ippon verify` on `overlength.json.gz`, use `--settings` with a settings file that contains
`{"max_length": 256}`. The other fixtures need no settings. Repeat the numerical checks with `--invariance`. Use a
scratch `IPPON_CACHE`, and if you share a Mac, run GPU work one job at a time. The reports in `validation/` were
measured on the M5 Pro with 48 GB and macOS 27.0.1. `verify` checks an intentionally rejected request,
and `--invariance` skips it, because its comparisons apply only to accepted requests.
