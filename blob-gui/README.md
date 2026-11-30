# BlobMaster GUI

Tauri 2 + SvelteKit copilot for Blob, the trick-taking card game. Tracks a real-table game, surfaces AI suggestions from a loaded ONNX model, persists sessions, and stays out of your way at the table.

## Install & dev loop

Prereqs: Bun, Rust toolchain, Tauri prerequisites for your OS (WebView2 on Windows). See the [Tauri prerequisites guide](https://v2.tauri.app/start/prerequisites/) once.

```sh
cd blob-gui
bun install
bun tauri dev      # hot-reload dev build; regenerates src/lib/api.ts on launch
```

## Build

```sh
bun tauri build    # produces a release exe under ../target/release/
```

The Windows installer step is intentionally skipped in the current release scope.

## Models

A model is a gen-2 **directory**: `policy.onnx` (P), `value.onnx` (V), `meta.json` ([gen-2.md](../gen-2.md) §5.3, [models/README.md](../models/README.md)). The setup screen lists the directories under the repo's `models/` (the committed play models; start with `models/gen2-2026-10-09`) and `checkpoints/` (run outputs, on the training machine), keeps a recents list, and has a folder picker. Both networks check the encoder layout they were exported with, so a model from another layout (or a gen-1 single `.onnx` file) is refused at load.

What the overlay shows, per legal card or bid ([src-tauri/src/ai.rs](src-tauri/src/ai.rs)):

| Field | Meaning |
|---|---|
| policy | P's probability (the display temperature applied) |
| expected points | my expected points this round after the move: V on sampled deals, weighted by the bids made |
| margin | my expected points minus the table's mean: search's value when search ran, V's otherwise |
| visits | search visits (search on only) |

The recommendation is P's top move by default ("network only", like `blobmaster play --bot network`): the play model is past what search improves on. Setting search simulations above 0 runs `mcts_search` (plays: sampled deals × simulations; bids: the engine's 20 × 25). Without a model, suggestions come from rule bot 2. Without `value.onnx`, values show `—` and search is off.

Everything is computed from the public state: the opponents' hands are never known. P reads only your cards, and the sampled deals deal the unseen cards consistent with the voids shown.

## Tests

```sh
cargo test -p blob-gui    # from the repo root: sessions, undo, suggestions (real model if models/ has it)
bun run check             # frontend type check
cargo run -p blob-gui --bin export-bindings   # regenerate src/lib/api.ts after a command/type change
```

## Card-grid contract

The right pane on `/play` is a 4-column × 13-row CSS grid (suits ♠♥♣♦ left→right, ranks A→2 top→bottom). Clicking a `legal` cell records the active player's card for that turn — engine validates legality. The same component drives `/hand-entry` (toggle cells until count = `cards_dealt`).

Card encoding: `card_index = suit * 13 + rank`. Suits ♠=0 ♥=1 ♣=2 ♦=3, ranks 2=0 … A=12.

## Trump overrides

The round-progress strip at the top of `/play`, `/hand-entry`, and `/round-summary` doubles as a trump editor. Click **Edit trumps** → digits **1**–**5** set the cursor round's trump (♠ ♥ ♣ ♦ NT) and advance to the next round. Past rounds are locked. **Enter** saves; **Esc** cancels. Manual overrides survive `advance_round` and are persisted with the session.

## Keyboard shortcuts

Press **?** at any time to bring up the live keyboard-help overlay, generated from a single [`KEYMAP`](src/lib/keymap.ts) constant so docs can't drift from behavior.

| Context | Keys |
|---|---|
| Global | `?` toggle help · `Esc` cancel/close |
| Hand entry | `2`–`9` `T J Q K A` pre-arm rank · `S H C D` toggle cell at armed rank |
| Bidding | `0`–`9` record bid · `Enter` accept AI's recommended bid |
| Trick play | `Enter` play recommended card · `E` cycle eval display |
| Trump editor | `1`-`5` set trump and advance · `←`/`→` move cursor · `Enter` save · `Esc` cancel |
| Round summary | `N` continue to next round |

## Architecture

Authoritative game state is `BlobState` in `blob-engine`, wrapped in `Mutex<GameSession>` inside `tauri::State`. The frontend never mutates locally — every action is a Tauri command round-trip that returns a fresh `SessionSnapshot`. Type-safe IPC via `tauri-specta`; `src/lib/api.ts` is regenerated on every dev launch.

Sessions persist as JSON to `~/.blobmaster/sessions/<unix_secs>.json` on every round end and on app close. Setup-screen form values live at `~/.blobmaster/settings.json`.

## Layout cheat sheet

```
src-tauri/src/
  lib.rs         — app state, plugin setup, command registration
  main.rs        — the binary
  ai.rs          — gen-2 model loading and per-move suggestions (Tauri-free; unit-tested)
  commands.rs    — every #[tauri::command] entry point
  session.rs     — GameSession (held in tauri::State), event log, undo, persistence
  types.rs       — wire types crossing the IPC bridge
  bin/export_bindings.rs — writes src/lib/api.ts

src/
  routes/
    setup/         pre-game form + Resume saved sessions
    hand-entry/    enter the human's hand for the round
    play/          three-pane play screen (Players · MyHand · CardGrid)
    round-summary/ scoring & continue
    end/           final standings, export log
  lib/
    api.ts                 (generated)
    cardUtils.ts           card encoding helpers
    evalUtils.ts           eval display helpers
    keymap.ts              shared keyboard-shortcut catalog
    components/
      CardGrid.svelte
      PlayersPanel.svelte
      MyHandPanel.svelte
      BiddingKeypad.svelte
      RoundProgressStrip.svelte (also the trump editor)
      KeymapOverlay.svelte
      Toast.svelte
    stores/
      session.ts            current SessionSnapshot
      toast.ts              transient notifications
      trumpEditing.ts       global flag claimed by the trump editor
```

See [gui-development-plan.md](gui-development-plan.md) for the full session-by-session record.
