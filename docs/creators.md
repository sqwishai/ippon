# For model creators

People can run your decision model on their Macs the day you publish it. If ippon already reads your model's form,
it needs no code from you or from us. Add the Run on ippon badge to your model card, so that Mac users find the
command.

[![Run on ippon](https://img.shields.io/badge/run%20on-ippon-2a78d6?logo=apple&logoColor=white)](https://github.com/sqwishai/ippon)

## Models that run on day 0

ippon reads these 2 standard forms with no adapter code.

| Your model | What to publish beside the weights |
|---|---|
| a `*ForSequenceClassification` checkpoint on BERT, RoBERTa, XLM-RoBERTa, DistilBERT, DeBERTa-v2/v3, ModernBERT, Llama, Mistral, Qwen2, Qwen3 or Gemma 3 | nothing, or an `ippon.json` that templates the input |
| a causal LM that answers with a token (yes or no, a label) on Llama, Mistral, Qwen2, Qwen3, Gemma 3/4, Qwen3.5 or LFM2 | an `ippon.json` with the prompt and the answers |

Publish the weights as safetensors, with the tokenizer files. ippon never runs code from a model repository and never
loads weights from a pickle. [Bring your own](bring-your-own.md) gives every field of `ippon.json`.

Then anyone with ippon can run your model by its Hub id.

```sh
ippon pull your-org/your-model
ippon decide your-org/your-model request.json
```

## Show that ippon gives your answers

ippon gives the same answers as the creator's own code. To show this for your model, write a few requests and make
their answers in fp32 with the [reference generator](../references/byo/make_reference.py), which runs transformers.
Then check ippon against that file on a Mac.

```sh
python -I make_reference.py --model DIR --requests requests.json --out your-model.json.gz
ippon verify your-org/your-model --reference your-model.json.gz
```

Publish the reference file with your model, so that anyone can do the same check at any precision.

## A new prompt layout, head or input

A model that needs its own prompt layout, readout or media handling needs an adapter, a small Python class.
`ippon new-adapter your-org/your-model --arch qwen35` writes one with TODO marks on the parts to fill in, and
[Adding a model](adding-a-model.md) tells what each part does.

## A short name in setup's list

The models with a short name (`ippon pull kettei-core`) are in the list that `ippon setup` shows. Each one is pinned
at the commit whose answers were checked against its creator's code. To ask for your model, open a
[model request](https://github.com/sqwishai/ippon/issues/new?template=model_request.yml) with a link to the code
that makes its answers. ippon adds a model only when its answers match that code.

## The badge

Put this at the top of your model card or README.

```markdown
[![Run on ippon](https://img.shields.io/badge/run%20on-ippon-2a78d6?logo=apple&logoColor=white)](https://github.com/sqwishai/ippon)
```

Under it, give the command that runs your model.

```sh
ippon pull your-org/your-model
```
