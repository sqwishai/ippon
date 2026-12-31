# Usage data

ippon sends Sqwish anonymous counts of how it is used, so we can see which commands, models and agents people rely on
and fix what fails. Nothing you send to a model, and nothing about you, is ever part of them.

## What is sent

Every event carries

- the ippon version, the Python version and the macOS version
- the chip (for example Apple M5 Pro) and the memory in GB
- how ippon was installed - `uv tool` (the install script), `pip`, `source` or `checkout`
- whether it ran in CI
- the agent or editor it runs in, such as Claude Code, Codex, Cursor, OpenCode, Pi or Hermes
- a random install id, made the first time ippon sends an event and kept in ippon's config folder

The events are

- `ippon command` - which command ran (`pull`, `serve`, `decide` and the rest), whether it succeeded, failed, was
  stopped or crashed, its exit code, the exception's class name for a crash, how long it took, and its model
- `ippon model loaded` - which model loaded, at which precision, how long the load took, and the adapter and
  architecture that ran it
- `ippon served` - once a day while `ippon serve` runs, and when it stops, the answers and questions since the last
  report and how many questions each agent or editor asked

A model is named only when it is one of the models `ippon pull --list` shows, by the name of its family, whether it
loads by that name, by its Hub id, as one of its Ollama builds or from its folder in the Hub cache. Any other model is
reported as `own model`. An adapter is named only when it comes with ippon, such as `generic/classifier`, and an
architecture only when ippon's own architectures cover it, such as `qwen3`. So for your own model, an event says what
kind of model it is and never what it is called. An agent or editor is named only when it is a known one, and any other
client is reported as `other`. A command, a precision or an exception is sent only when it is named the way ippon names
its own, and any other value is reported as `other`.

## What is never sent

- requests, questions, states, answers or probabilities
- file paths, folder names or the names of your own models
- error messages
- your user name, computer name or IP address
