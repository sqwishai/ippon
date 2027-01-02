# Requests

A request holds one state and every question about it, each keyed by an id you choose.

```json
{
  "state": "Order #48213 was charged twice. Please reverse the second charge.",
  "questions": {
    "refund": {"type": "noul", "instructions": "Is the customer asking for money back?"},
    "team": {"type": "choice", "instructions": "Which team should handle this message?",
             "criteria": {"billing": "Charges and refunds", "shipping": "Delivery issues", "other": "Anything else"}},
    "urgency": {"type": "score", "instructions": "How urgent is the request?",
                "criteria": ["Can wait", "Needs help today", "Cannot continue working"]}
  }
}
```

## Types and limits

| Type | Asks | Criteria | Answer |
|---|---|---|---|
| `noul` | yes or no | optional `{"true": "...", "false": "..."}` | `noul`, which is P(yes) |
| `choice` | one of its options | labels, or labels to descriptions | `choice`, `confidence`, every label's `probabilities` |
| `score` | a level on 2 or more ordered levels | levels, lowest first, or an object keyed by level numbers | the creator's `score` (the expected level, the median level for d1, the most likely level for GLiDE), `confidence`, `legend` where the creator gives one, `probabilities` |

The model sets how many options or levels a question may have, as many as it has labels or codes for. That is 702
for d1's choices and 10 for its scores, and 255 for d3's. `ippon lint request.json --model MODEL` says when a
request asks for more, and with `--json` it also gives the model's `max_options`.

## Typed questions

Liquid's d1-2B and d1-Omni-2B also read values from the state and find things in an image, as their creators' code
does. Other models refuse these questions. Typed questions take no `criteria`, except a choice of several options.

| Question | Asks | Answer |
|---|---|---|
| `{"type": "text"}` | the words in the state that answer it | `text`, `found` (P that the state holds it), `span` (characters), `path` in a JSON state |
| `{"type": "number", "unit": "EUR"}` | a number written in the state | `number`, `unit`, `text`, `found`, `span` |
| `{"type": "date"}` | a date written in the state | `date` (ISO 8601), `text`, `found`, `span` |
| `{"type": "number", "range": [0, 10], "step": 1}` | an estimate in the range, `step` optional | `number` (the median), `interval` (80%) |
| `{"type": "choice", "multiple": true, "criteria": [...]}` | each option that applies | `choices`, every option's `probabilities` |
| `{"type": "box"}` | where one thing is in the image | `box` (`top`, `bottom`, `left`, `right`, 0 to 1), `found`, `confidence` |
| `{"type": "boxes", "max": 8}` | where each thing of a kind is, up to `max` (16 at most) | `boxes`, `count`, `at_least`, `presence` |

vllm-sr's MOBIUS-1 Flash answers a set question and the six questions of its extensions, as its creator's code
does. Other models refuse them. The extensions download with the model, and ippon loads each one when a question
needs it.

| Question | Asks | Answer |
|---|---|---|
| `{"type": "set", "criteria": {"late": "...", "damaged": "..."}, "threshold": 0.5}` | each option that applies, `threshold` optional (0.5) | a yes or no answer `<question>.<option>` for each option, and in `sets` the `selected` options and their `probabilities` |
| `{"type": "extract", "instructions": "The invoice total", "value": "number", "locale": "de"}` | the value the instructions name, `value` is `text` (the default), `number` or `date` | `found` (P that the state holds it), `value`, `text`, `start`, `end` |
| `{"type": "span", "criteria": {"person": "...", "company": "..."}, "threshold": 0.5}` | every part of the text that each label names | `noul` (P that a label is in the text), `spans` (each with its `label`, `text`, `start`, `end` and `probability`) |
| `{"type": "verify"}` | whether the context supports the answer (`roles` on the request) | `noul` (P that it is supported), `spans` (the parts of the answer it does not support) |
| `{"type": "relation", "head": "Marie Curie", "tail": "Warsaw"}` | which of the model's relation types holds from `head` to `tail` | `relation`, `confidence`, every type's `probabilities` |
| `{"type": "box", "instructions": "The bison"}` | where the target is in the state's one image, or `"at": 1.5` seconds into its video | `box` (`top`, `bottom`, `left`, `right`, 0 to 1), `confidence`, and with `at` also `time` and `visible` |
| `{"type": "track", "instructions": "The red ball", "rate": 2}` | where the target is through the state's one video, `rate` 1 (the default) or 2 moments a second | `track`, which gives the `time`, `box`, `confidence` and `visible` (P that it is in view) of each moment |

- `over` names the keys of an object state whose spans a span question returns. The model reads the whole state.
- `roles` on the request says what each key of an object state holds, `user`, `context` or `answer`. A verify question
  needs one `answer` key and one or more `context` keys.
- `head` and `tail` are text in the state, or `{"text", "start", "end", "key"}` objects that say where it is.
- When the text comes from a PDF, an answer that gives a place also gives the `asset`, the `page` and the `box` of
  the text on the page.

Perplexity's pplx-decider flash v1.3 answers locate questions, as its creator's code does. Other models refuse them.
Its Locate files download with the model, and ippon loads them for the first locate question.

| Question | Asks | Answer |
|---|---|---|
| `{"type": "locate", "instructions": "Person names"}` | every exact part of the text state that the instructions name, or the question's name when there are no instructions | `spans`, each with its `start` and `end` (characters, end not included), `text` and `score` |

- A request with a locate question has a text state, no images and 128 questions at most.
- The model reads all the locate questions of a request together, so one answer can change with the other locate
  questions.

Any question may add `"require_full_input": true`. Then ippon refuses the request when the state does not fit the
model's window, and does not shorten the state.

A box or boxes question reads exactly one image. A read gives `null` for its value when the model finds the text but
the text is not a number or a date that can be read for certain, for example "03/04/2026" with no other date in the
state.

## State and media

- `state` is text, a JSON object or a JSON list.
- `images` is a list of images. Images may also sit inside the state as `{"type": "image_url", ...}` parts.
- `audio` is a clip or a list of clips (WAV, MP3, M4A, FLAC, Ogg Vorbis, AIFF or CAF), for a model that hears
  (d1-Omni-2B). A question's instructions may themselves be a spoken clip.
- `videos` is a list of videos, for decision models that read video.
- `files` is one list of images, clips and videos, each told apart by its bytes. An audio-only WebM or MP4 needs its
  `data:audio/...` URI, because its bytes look like a video's.
- Over HTTP, media is base64 or a `data:` URI, and ippon does not fetch URLs. On the command line, pass local files
  with `--image PATH`, `--video PATH`, or `--audio PATH` on `ippon decide` (or `ippon lint`), and in the MCP `decide`
  and `lint` tools you may pass local file paths directly in `images`, `videos`, or `audio`.
- Media go in `images`, `audio` or `videos`. A base64 string or `data:` URI written into the state is text to
  the model, so ippon refuses the request. The state says what the media are, and the questions ask about
  them:

  ```json
  {
    "model": "d1-omni-2b",
    "state": "A voice note from a customer.",
    "audio": ["data:audio/wav;base64,UklGRi..."],
    "questions": {"angry": {"type": "noul", "instructions": "Does the speaker sound angry?"}}
  }
  ```

- Only some builds read each medium. `ippon recommend images` and `ippon recommend audio` name the builds whose
  answers about that medium are checked. GGUF builds (`:q8_0`) read images through the encoder file beside them.

## Wording that answers well

- Ask one question for each thing you need to know, as a full question that names what to look at.
- Give a choice options that do not overlap, each with a description of what belongs to it. Add one catch-all
  (`other`, `none`) for a state that fits no other option.
- Ask every question about one state together, never one request per question.
- If you ask one question about many states, keep option descriptions to a few words. Every request reads all of
  them, so long descriptions set the speed more than the states do.
- `ippon lint` flags vague or duplicate instructions, overlapping options, a missing catch-all and options long
  enough to slow every request. With `--model`, it also flags what that model would cut to fit its window.
