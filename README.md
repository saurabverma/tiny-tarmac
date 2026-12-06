# Tiny Tarmac ✈️

**A small airport. A very busy sky.**

Tiny Tarmac is a minimalist air-traffic-control game for the browser. You are the tower:
clear arrivals onto runways, stack the overflow into holding patterns, turn planes around at
the gates, and get them back into the sky — while the traffic slowly ramps up until your
shift inevitably falls apart.

**Play it now → [tinytarmac.vercel.app](https://tinytarmac.vercel.app)**
*(best on a laptop, desktop, or tablet — phone screens currently get a friendly rain check)*

![Home screen](docs/screenshots/menu.png)

## How it plays

Planes arrive from the edges of the map with limited fuel. Click one (or press `S`), then
give it a runway — or park it in a holding pattern if there's no room. Landed planes taxi
to a gate, unload, and become departures that need a runway slot of their own.

There are no artificial locks on the runways: queue as many landings and takeoffs as you
like, on any open runway, including ones that cross. The spacing is entirely your problem —
two planes touching, in the air or on the tarmac, ends the shift. So does a fuel tank
running dry, or steering a plane off the edge of the map.

| Day | Night |
| --- | --- |
| ![Gameplay in Chennai](docs/screenshots/chennai-day.png) | ![Night shift at Tokyo Haneda](docs/screenshots/tokyo-night.png) |

## Ten airports, one world tour

Each city is a hand-built map with its own palette, landmarks, weather, and real-world
runway geometry — from a single alpine strip to four parallel runways:

1. **Queenstown ZQN** — one runway between the mountains and Lake Wakatipu
2. **Santorini JTR** — an island strip in the Aegean
3. **Marrakesh RAK** — desert heat and random runway closures
4. **Manchester MAN** — 23L/23R parallels, fog, and wind that flips the field
5. **Chennai MAA** — crossing 07/12 runways on the Bay of Bengal
6. **Rio de Janeiro SDU** — short parallels squeezed between bay and rock
7. **Sydney SYD** — 16L/16R plus the 07 crossing, just like the real thing
8. **Tokyo Haneda HND** — four runways and night traffic on the bay
9. **Dubai DXB** — nonstop heavies and VIP flights worth triple
10. **Los Angeles LAX** — the final boss: 24L/R + 25L/R

Reach each city's target score to unlock the next, and collect bronze, silver, and gold
medals along the way. The **daily shift** gives everyone in the world the same city and the
identical traffic sequence, once per day.

## Controls

| Input | Action |
| --- | --- |
| Click plane → click runway | Clear to land / take off |
| Click plane → click dashed circle | Send to a holding pattern |
| `S` | Cycle planes, most urgent first |
| `↑ ↓ ← →` | Vector the selected plane by compass direction |
| `R` | Clear to the least-busy runway |
| `1`–`4` | Clear to a specific runway |
| `H` | Send to the nearest holding pattern |
| `F` | Fast-forward time — 1×, 2×, 3×, 4× |
| `Space` / `M` / `Esc` | Pause / mute / deselect |

Fair warning: a vectored plane keeps flying its heading until you give it a new clearance.
The map edge does not forgive.

## Nice touches

- A full day/night cycle (8 real minutes per day) with runway edge lights after dark
- An adaptive traffic director that eases off when you're drowning and presses when you're cruising
- Emergencies (MAYDAY landings jump your queue for bonus points), snow plows, fog, wind shifts
- Approach-path previews so every queued landing is visible before it happens
- Crisp rendering on any display, from 1080p monitors to Retina laptops

## Development

Requires Node.js 26 or newer.

```bash
npm install
npm run dev      # dev server on http://localhost:5199
npm test         # headless simulation tests (vitest)
npm run build    # production build to dist/
```

### Local Python bot

The standalone Python DQN bot uses Playwright and the development-only simulation
hook. It ranks safe runway clearances, trains after each game, and reports score per
simulated minute plus a rolling rate. It randomizes the airport and traffic seed by
default; individual scores can vary while the policy learns. Score uploads to the
shared leaderboard are blocked.

Install the Python dependencies and Playwright's Chromium browser:

```bash
python -m pip install -r requirements.txt
python -m playwright install chromium
```

With `pnpm dev` (or `npm run dev`) running, start one training game:

```bash
python scripts/play_tiny_tarmac.py --headed
```

For faster headless training, run multiple game environments concurrently:

```bash
python scripts/play_tiny_tarmac.py -m 4
```

`-m N` is an alias for `--parallel-games N`. Parallel games share one DQN and replay
buffer, then save one checkpoint and replay sidecar after all episodes finish. By default, each worker
randomizes its airport, speed (1x–4x), and poll interval (20–100ms). Explicit `-a`, `-s`,
or `-p` values apply to every worker; single-game defaults remain 1x and 100ms. A
supplied `--seed S` gives workers seeds `S`, `S+1`, and so on. Parallel mode cannot be
combined with `--headed`.

Training rewards score generation rate and total score equally, using 10 points/min
and 100 points as reference scales. The reward is uncapped, so longer games can keep
earning for additional scores. Single-game runs continue to train online and save
model weights to `weights/tiny_tarmac_dqn.npz`, but do not load or save replay data.
Parallel training also loads and saves replay data separately to
`weights/tiny_tarmac_dqn.replay.npz`. Use `--fresh` to start with new weights and
replay, or `--weights PATH` to choose a model checkpoint. For an apples-to-apples
policy check, evaluate greedily without training or changing either file:

```bash
python scripts/play_tiny_tarmac.py --eval --airport chennai --seed 424242
```

Evaluation requires an explicit airport and seed. `--airport` accepts all ten airport
IDs or `random` (the default for training); training can also use
`--airport chennai --seed 424242` for a repeatable traffic sequence.
`--headed` opens Chromium maximized with browser controls visible; omit it to run the
browser in the background. The game fits the whole map to the available viewport.
The bot does not offer Hold when a plane has 10 seconds of fuel or less.
`-s` accepts speeds `1` through `4`, and `-p` sets the polling interval in milliseconds.

Built with [Phaser 3](https://phaser.io), TypeScript, and Vite. The flight simulation is
plain TypeScript with no engine dependencies, driven at a fixed timestep and fully unit-tested;
Phaser handles rendering and input. Gameplay maps are drawn procedurally; the menu uses
hand-made postcard art.

Visual style inspired by the wonderful [Mini Metro and Mini Motorways](https://dinopoloclub.com/).

## License

MIT
