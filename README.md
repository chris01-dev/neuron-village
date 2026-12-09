# Neuron Village

A pixel village where every villager is a small language model, and its personality is not in a prompt. It is a
handful of neurons inside the model that are pushed up or down. What happens to a villager during the day moves
those neurons, and two villagers can have a child that inherits a mix of both, even when the parents are
different model families.

![The village](docs/screenshots/village.jpg)

I built this to see if you could watch models change over time through their weights instead of through
their context window. Parts of it worked better than I expected and parts did not, both are written up below.

## The short version

- Six villagers, each a different open 3 to 4B model loaded in 4 bit (Gemma, Ministral, Granite, a few Qwen
  family tunes, DR Tulu). A bigger model (Gemma 12B in llama.cpp) sits on the side as a reader and judge.
- Every villager gets the **same neutral prompt**: the time, where it is, who is around, its needs, what just
  happened. Nothing in it says who the villager is. A test fails if a personality word ever shows up in it.
- Personality is a sparse set of neuron pushes, `{(layer, neuron): dose}`, added on the MLP outputs. Gruff is
  rude because of about 30 neurons, not because anything told him to be.
- After every interaction the reader model says how it went for each villager, and a few of that villager's
  neurons get moved to match. Every change is logged with what caused it.
- A genetic algorithm runs on top: personas are written into a shared space all the model families can be read
  in, crossed over and mutated, and a child is only born if a blind judge can see both parents in it.

## Personality lives in the weights

A founder gets its personality once, offline. The reader model writes what a character like "a blunt grumbler
who complains about everything" would say back to a set of neutral lines. Then the system finds the neurons in
the villager's own model that make its lines sound like that (I call it imitation by contrast: compare the
activations on its own lines against the target lines, keep the neurons that differ consistently and write in
the direction of the difference). The seed text is thrown away after that. The model never sees it.

What you get is a model that answers the same neutral prompt differently:

> **Gruff to Nib:** "Look what you've done. Another song to wallow in, and another meek apology to perform. Get
> off your backside and earn your coins like a proper villager, or leave me alone with my shame."

Same prompt template as everyone else. The difference is in the MLP biases.

![Gruff and Nib](docs/screenshots/gruff-nib.png)

![Suni and Mim](docs/screenshots/suni-mim.png)

(The close ups of conversations are staged: villagers placed side by side and a line they really said, taken
from the log, put back in the speech bubble.)

## The neuron explorer

Click any villager and open its neurons. Layers run left to right, each sheet is one MLP. Amber and pink are the
neurons its personality pushes up and down. Cyan and violet light up as its last turn replays token by token.
Hover a neuron and it tells you why it is pushed (seeded as a founder, a lesson from an experience, inherited
from a parent), what tokens it writes toward and away from, and where it fired in the last turn.

![The neuron explorer, a turn replaying token by token](docs/screenshots/neurons-firing.jpg)

![Hovering a neuron](docs/screenshots/neuron-hover.png)

The token readout is a direct projection of the neuron's write direction onto the output vocabulary, so it
means the most for late layers.

## Experience changes neurons

After a conversation, a gift, a trade, a shove or being ignored, the reader model returns for each villager:
how it went, how it felt, and what it leaves them a bit more of from now on (more guarded, more trusting,
bolder, more apologetic, more money minded and so on). Three small steps are then taken on that villager's
neurons:

- **reinforcement**: toward the state it was in if it went well, away if it went badly
- **influence**: toward or away from the other villager's manner, scaled by how much it likes them
- **the lesson**: toward that trait, found by running lines that show the trait against lines that show its
  opposite through the villager's own model

If a change breaks how the villager speaks or uses its tools, it is rolled back.

Some real ones from a run:

| what happened | how it felt | what it left | neurons moved |
|---|---|---|---|
| Gruff pushed Nib out of the way, Nib walked home | hurt | more guarded | 32 |
| Gruff criticised Nib's song, Nib apologised | hurt | more timid | 48 |
| Mim apologised to Pip and got no answer | guilty | more timid | 32 |
| Nib reassured Mim after her mistake | grateful | more trusting | 48 |
| Pip gave Lull more coins than asked in a trade | happy | more generous | 32 |

The panel for each villager shows all of it in words, where its lessons have leaned it, and where its
personality came from (seeding vs. experience).

![What has shaped Mim, where its lessons leaned it, where its personality came from](docs/screenshots/mind.png)

Mim was seeded with 26 steered neurons. By day 3 of that run it had 422, from 20 lesson steps, 34
reinforcement steps and 3 influence steps.

## Genetics across model families

Different models have different neurons, so you cannot copy a persona from one to another. To get around that
every species reads the same 3,000 anchor lines, which gives a common coordinate system. A persona written in
that space is the chromosome: 4 depth bands by 24 themes of talk (greeting, conflict, apology, humour, food...).

- crossover and mutation happen on the chromosome
- the child's species can be either parent's or a new one from the roster
- the child's neurons are found so that it expresses the crossed chromosome, then it is tested: a blind judge
  gets lines from the child, both parents and the plain model and has to say who each one takes after
- an optional Wisdom of Crowds consensus chromosome pulls the population together, with a guard against everyone
  converging

In the run in the screenshots, Suni (Gemma) and Mim (DR Tulu, a Qwen family model) had Nib. The judge picked
parent A 50% of the time, parent B 30% and the plain model 20%, the child still spoke and used tools fine, so
it was born and Suni retired.

![Lineage, the consensus chromosome and fitness by day](docs/screenshots/lineage.png)

Villagers get there on their own by going on dates until they are a couple, or
the village pairs the two fittest that like each other.

## The world they live in

- 48 x 32 tile village drawn in code: homes, kitchen, library, workshop, market, garden, orchard, forest, pond,
  meadow, plaza, playground, campfire. Day and night lighting. Villagers path around walls.
- 23 tools. They gather, cook, eat, sleep, wash, play, talk, and do things to each other: wave, hug, comfort,
  tease, glare, push. Whoever it is done to answers right away with whatever it wants.
- Invitations and dates that actually get acted on, knocking on doors, visiting.
- **Economy**: coins from selling what they gather or cook, from jobs that pay more with practice, and from
  art. A market that stocks what villagers sell to it and drops its price when it has too much. Tools for
  hobbies (a fishing rod, paints, a flute), gifts, furniture they carry home and place. Villagers trade with
  each other and each one wants something different each day.
- **Relationships** decide how much two villagers say to each other: a few words for someone they are on bad
  terms with, long conversations for a close friend.
- **Art**: paintings, sculptures, poems, recipes, songs. Each one is made by the villager's own model from what
  has been on its mind. For a picture the model lists what is in it, where, and in what colour, and the page
  paints exactly that. You can click any work to inspect it.

![A painting composed by a villager's model](docs/screenshots/art.jpg)

![Who feels what toward whom, the purse, the gallery](docs/screenshots/society.jpg)

![At the market](docs/screenshots/market.png)

![Up close](docs/screenshots/map-close.png)

There is also an admin tab: drag villagers around, give one a trait (it moves real neurons), hand out items,
make two villagers have a child.

## What worked and what did not

Being straight about it:

- **Worked**: personality from neurons only, visible in what villagers say. Translating a persona between
  model families well enough for a blind judge to see the parents in a child. Logged, explainable neuron
  changes from interactions, with rollback when they break something.
- **Did not work as I hoped**: the same weights have to hold the personality and get the tool call format
  right, and those fight each other. Push a villager hard and it gets more in character and worse at acting.
  To keep tools working the steering protects what villagers *do*, so personality mostly shows in what they
  *say*, and their days end up looking alike.
- **Not measured**: whether a villager's character really drifts over many days. Each interaction moves it by
  a few hundredths of its whole personality, so it needs long runs that I did not do.
- If I picked it up again I would split it: the steered model decides in plain words, a separate unsteered
  step turns that into the tool call. Then you could push the neurons a lot harder.

`docs/PROGRESS.md` has the long report: what was measured at each phase, what deviated from the plan and what
failed. `docs/SPEC.md` is the brief it was built from.

## Setup

Windows, an NVIDIA GPU with 32 GB (built on an RTX 5090), Python through `uv`. It is tight on 32 GB: six models and the reader are loaded at once.

```powershell
uv sync
uv run python scripts/download_models.py        # the ten roster species (transformers weights) + the orchestrator GGUF
```

The orchestrator runs in llama.cpp. Put a CUDA build of `llama-server` in `bin/llama/`
(the build used here: `b13082`, `llama-*-bin-win-cuda-13.5-x64.zip` plus the matching `cudart` zip
from the llama.cpp releases page).

The anchor activations of the shared space are not in the repository (5 GB); make them once:

```powershell
uv run python scripts/phase2_shared_space.py capture
```

## Run the village

```powershell
uv run python -m village                 # http://127.0.0.1:8000 (resumes the saved village "main" if there is one)
uv run python -m village --fresh         # start over from the founders
uv run python -m village --headless 48   # no browser: 48 game hours, then save and exit
```

The village starts paused; press play. Switches for experiments: `--name <run>`, `--seed N`, `--plain` (founders
with no bias at all), `--no-neurons` (verdicts and memories, but experience changes no neurons),
`--no-genetics`, `--no-woc` (the genetic algorithm without the Wisdom of Crowds consensus).

A run lives in `data/runs/<name>/`: the world, memories, every villager's bias with its change log, running
baselines, lineage, the archive of retired villagers, and the full event log. Everything is resumable.

The founders in `data/founders/` were made with `scripts/phase3_founders.py seed` from the seeds in
`config/village.yaml`; edit the seeds or the species there and run it again to make your own.

To work on the page without a GPU: `uv run python scripts/dev_web.py` (scripted stand-ins, no models).

## The page

- **Villager**: needs, belongings, how it comes across (rated by the reader model from what it said, never
  shown to it), what has shaped it, where its lessons have leaned it, relationships, its strongest genes, the
  neuron change log, memories.
- **Neuron explorer**: described above. Drag to turn, scroll to zoom, hover a neuron.
- **Village**: money, who feels what toward whom, the gallery, families and lineage, fitness by day.
- **Log** and **Debug**: every event. Click a line for the exact prompt and raw output of that turn, or what the
  reader model was asked and answered. Click a work of art to open it.
- **Admin**: things done by hand.
- The bar at the top right says what the village is doing and for how long.

## Checks and experiments

```powershell
uv run pytest                                                # world, memory, genetics, steering, rule 1 on the card
uv run python scripts/phase0_bringup.py species gemma        # one species: load, hooks, dose, tool calls
uv run python scripts/phase3_spoken_check.py                 # how each species speaks through a tool call
uv run python scripts/phase3_founders.py seed                # the founders; `apart` for the blind checks
uv run python scripts/phase3_breed.py Gruff Lull granite41   # a child outside the village, with the resemblance test
uv run python scripts/phase4_world.py card                   # the world card on every species
uv run python scripts/phase5_experience.py drift             # does experience move a villager toward a partner's manner
uv run python scripts/phase6_genetics.py day                 # a village day with experience and genetics, reported
uv run python scripts/phase8_experiments.py translation      # a persona translated into every other species
```

Every run writes to `bench/` and appends a line to `bench/history.jsonl`.

## Trying another model as a species

Every species in the roster passed one bar (stated in `scripts/candidates_report.py`; `bench/candidates.md`
lists every model measured against it, 11 of which pass). To measure another one, add a line to
`village/models/candidates.json` (`"key": {"repo": "...", "family": "..."}`, the family being one of the
adapters in `village/models/adapters.py`) and run:

```powershell
uv run python scripts/fetch.py <repo>                      # download weights, config, tokenizer
bash scripts/screen.sh <key>                               # loads, hooks, tool calls, tool choice
uv run python scripts/conversation.py <key>                # conversations with a partner of another family
uv run python scripts/conversation.py --partner qwen-dist <key>    # ... for a Gemma-family model
uv run python scripts/candidates_report.py                 # the table, pass or fail
```

## Layout

| path | what |
|---|---|
| `village/models/` | species registry, per-family adapters (MLP sites, chat template), the 4-bit runtime with hooks, the orchestrator client |
| `village/steering/` | reading and pushing neurons, the bias store, the judge, imitation by contrast, the light step for experience |
| `village/shared_space/` | anchor corpus and translation between species |
| `village/genetics/` | founders, probes, chromosomes, crossover, mutation, consensus, birth, the genetic algorithm in the village |
| `village/world/` | map, needs, tools, the world card, the scheduler, the spoken setting, experience |
| `village/memory/` | short-term and SQLite long-term memory, relationships |
| `village/web/` | the server and the browser front end |
| `village/runtime.py` | a village put together, saved and resumed |

## Data

The anchor corpus (`village/shared_space/anchors.jsonl`) contains 1,941 single utterances from
[SODA](https://huggingface.co/datasets/allenai/soda) (Kim et al., 2023), licensed CC BY 4.0, selected and
sorted into themes; the other 1,059 lines were written by the orchestrator model.
