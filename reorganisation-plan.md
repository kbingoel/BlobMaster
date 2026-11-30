# Reorganisation: one repo, two machines

Status, 2026-11-30: migration done on the laptop; the GUI is on `master`, ported to gen 2. The clean-ups are done too (§6). What's left is the human playtest (§5) and one archive decision (`C:\Github\BlobMaster-gen1-old\`).

## 1. Summary

- **One repo, one `master`, GitHub as the hub.** The Windows laptop codes, builds the engine, CLI and GUI, playtests and deploys. The Ubuntu box (`ssh am5`, RTX 4060) trains and holds the run directories.
- **The GUI is no longer a separate branch.** It was a git *worktree* of the old laptop clone (`C:\Github\BlobMaster-gui`, branch `gui`), built on gen-1 engine APIs. It is now `blob-gui/` on `master`, ported to the gen-2 model directory and search API, with its history merged in.
- **The laptop is on the gen-2 history.** The old clone predated the 2026-10-05 history rewrite (gen-2.md §9). It is archived intact in `C:\Github\BlobMaster-gen1-old\`; `C:\Github\BlobMaster` now tracks `origin/master`, like am5.
- **The model to test is `models/gen2-2026-10-09`.** On the laptop it reproduces am5's bench exactly (§4), so the next step is people playing it (§5).

## 2. Machine roles

| | Windows laptop | Ubuntu box (`am5`) |
|---|---|---|
| Path | `C:\Github\BlobMaster` | `~/Documents/Github/BlobMaster` |
| Builds | `blob-engine`, `blob-bin`, `blob-gui` | everything; `blob-nn` / `blob-train` need libtorch + CUDA |
| Does | code, tests, GUI, benches of committed models, playtests, packaging | pretrain / train runs, long benches, exploiter/league chains |
| Holds | committed models (`models/`) | `checkpoints/` (git-ignored weights, run dirs) |
| Toolchain | Rust stable 1.100, bun 1.3, node 22 | Rust stable 1.100, `.venv` (AGENTS.md, Runtime environment) |

Rules:
- Pull before working, push after, on either machine.
- A model for play or the GUI is copied into `models/<name>/` and committed (models/README.md). Other files move with `scp am5:<path> .` over Tailscale.
- Start long runs from the laptop: `ssh am5`, then `setsid nohup ... &` (AGENTS.md, Training), so a closed laptop doesn't stop them. Editing training code from the laptop works well over VS Code Remote-SSH.
- A bare `cargo build` / `cargo test` builds only `blob-engine` and `blob-bin` (`default-members`), the crates that build on both machines. Everything else takes `-p`.
- `.gitattributes` keeps every text file LF on both machines (`core.autocrlf=true` on the laptop used to show CRLF-only changes).

## 3. What was done on 2026-11-30

On the laptop:
1. **Archived the old clone, nothing deleted.** Everything in it was moved to `C:\Github\BlobMaster-gen1-old\`: the gen-1 working tree, `checkpoints/` (1.9 GB, gen-1 model files that the rewritten history no longer has), `logs/`, the stray `blob-gui/` build folder, the worktree `BlobMaster-gui/` (with `node_modules`), and a full mirror of the old `.git` (3.7 GB pack; every branch, so `git -C C:\Github\BlobMaster-gen1-old log JAX` works). The `JAX` branch, the one thing nowhere else (GitHub deleted it), is also saved as `JAX-branch.bundle`.
2. **Switched `C:\Github\BlobMaster` to the gen-2 history** in place (`.git` and `venv/` were locked by VS Code, so a rename-and-reclone wasn't possible): `master` = `origin/master` = am5's `d8285eb`.
3. **Checked gen 2 on Windows:** `cargo build --release -p blob-bin` builds (ort CPU, `download-binaries`), and the bench reproduces am5 exactly (§4).
4. **Merged the GUI:** `git merge -s ours origin/gui`, then only `blob-gui/` (and its plan, now `blob-gui/gui-development-plan.md`) taken from the branch, so `git log -- blob-gui` shows its history while the gen-1 engine stays out.
5. **Ported the GUI to gen 2** (Phase 8's first item, gen-2.md §6):
   - a model is a directory (`OnnxPolicy` / `OnnxValue`, layout-checked); the setup screen lists `models/` and `checkpoints/` and picks folders;
   - suggestions (`blob-gui/src-tauri/src/ai.rs`): P alone by default (`greedy_action`, like `blobmaster play --bot network`), search optional (`mcts_search`, `search_action`), rule bot 2 without a model; per move P's probability, my expected points and the margin over the table from V on bid-weighted sampled deals; all from the public state (opponents' hands unknown);
   - suggestions run off the UI thread; the model survives new games (it was dropped by `new_game` before);
   - undo is real: it replays the event log (it used to only pop the log);
   - tests: `cargo test -p blob-gui` (8 tests; a whole round with the real model through the GUI's hidden-hands view, in debug), `bun run check` clean.
6. **Workspace:** `blob-gui/src-tauri` is a member; `default-members` = engine + bin; `.gitattributes`; the laptop's Rust updated 1.90 → 1.100 (Tauri needs ≥ 1.92; am5 was already on 1.100). Cargo.lock: Tauri held at 2.11 with its build-time crates at 2.6.3 (their 2.8 releases break `tauri` 2.11); the Linux GTK crates in the lock pin `toml` to 0.8.2 for every crate (it was 0.8.23; the old `gui` branch had the same).
7. **`ort` without `copy-dylibs`:** under the new Rust's build-dir layout, ort-sys rc.12 copied `DirectML.dll` to the wrong directory and the Windows debug build panicked. The prebuilt ONNX Runtime links statically on both machines, so the feature did nothing (a release `blobmaster.exe` benches alone in an empty folder).

Verified on both machines after the push (`66f0021`): laptop `cargo test -p blob-engine -p blob-bin -p blob-gui` (335 + 50 + 8, model tests on), `bun run check`, the GUI launches (`bun run tauri dev`); am5 `git pull`, `cargo build --release -p blob-bin -p blob-train`, `cargo test --release -p blob-train` (7, config schema with `toml` 0.8.2), `cargo test -p blob-engine -p blob-bin`, a 64-deal bench (+11.8 ± 2.1).

## 4. Is the model strong enough? Measured so far

On the laptop, `blobmaster bench models/gen2-2026-10-09 --mode network --opponent rulebot2 --deals 512`:

| | Laptop (2026-11-30) | am5 (2026-10-09) |
|---|---|---|
| Points per game vs four rule bot 2s | **+11.6 ± 0.7** | +11.6 ± 0.7 |
| Win share (fair 0.20) | 0.363 | 0.36 |
| Wall time | 534 s | — |

Same numbers on the same deals: ONNX Runtime on Windows plays the model exactly as on Linux. Against the rule bot it scores +24.8 ± 1.7, and +5.8 ± 0.9 against rule bot 2r (models/README.md). G5's measured parts pass; **what's open is the human playtest**.

## 5. Next steps

1. **Terminal playtest (now, laptop).** `cargo build --release -p blob-bin`, then `./target/release/blobmaster play --model models/gen2-2026-10-09 --bot network`: full 5-player 7-card games, you against four copies of the model (or mix in rule bots). Log your score against theirs and your bids made. Pass mark set beforehand: over ~5 games the model finishes clearly above you on average and "feels strong" (few bids it obviously shouldn't make, no blunders a club player sees). Five games have a wide CI; this is a sanity check, not a measurement.
2. **Real-table playtest with the GUI (now, laptop).** `cd blob-gui && bun install && bun run tauri dev`; pick `models/gen2-2026-10-09` on the setup screen, enter your hand and every card played. The overlay shows P's choice; try search (setup → Advanced → search ×100) on a few hands to see whether it disagrees. Note every suggestion that looks wrong, with the round saved (sessions are in `~/.blobmaster/sessions/`) so it can be replayed.
3. **Decision.**
   - *Strong enough:* package the GUI (Phase 8: Windows installer with the play model bundled as a Tauri resource, so `models/` isn't needed beside the exe), then Phase 7 (other table sizes) as an am5 job.
   - *Not strong enough* (or to use the idle GPU meanwhile): launch the ready ~70-h chain on am5 (`checkpoints/chain-2026-10-09.sh`, gen-2.md §6 Phase 5, day 4). It needs nothing from the laptop and gives exploitability numbers and maybe a stronger league model. Check `nvidia-smi` first (2.8 GB was resident on 2026-11-30, the desktop session) and free disk (32 GB; `target/` takes 16 GB of it).

## 6. Clean-ups

### Done 2026-11-30 (second pass, on the laptop)

- **Old history pruned.** `.git` went **3.7 GB → 69 MB** with `git branch -D JAX gui && git reflog expire --expire=now --all && git gc --prune=now`; `fsck --connectivity-only` is clean and all five test binaries still pass (335 engine + 50 bin + 8 gui). Before deleting, both tips were checked against the mirror in `C:\Github\BlobMaster-gen1-old\.git` (local `gui` = `430fb87`, `JAX` = `7202875` — both present there) and `JAX` against `JAX-branch.bundle` (`7202875`). The three tags are ancestors of `master`, so `gc` kept them.
  - It settles at **69 MB, not the 31 MB** of the 2026-10-05 rewrite. Of the extra 38 MB, about 27 MB is three `blobmaster` ELF binaries committed after the rewrite and about 9.5 MB the committed play model (`models/gen2-2026-10-09`), which postdates it too (below).
- **`gui` deleted on GitHub** (`git push origin --delete gui`), kept as tag `gui-gen1-final` = `38ca32e`. `origin/gui` pruned on both machines.
- **Gen-1 `venv/` deleted on the laptop:** 5.33 GB, 51 031 files, `torch 2.5.1+cu121` + torchvision/torchaudio + numpy 2.3.3. The directory refused to rename while VS Code ran (a handle on the directory itself), so `rm -rf` took its contents and the tree with them. Disk went 7.5 GB → 13 GB free; gen 2 on the laptop needs no Python.
- **am5 tidied:** `git tag gpu-server-experiment feature/gpu-server-experiment` (`804f9f8`), then deleted that branch and the merged local `gui`, and pruned `origin/gui`.

### Still open

- **`C:\Github\BlobMaster-gen1-old\`** (≈ 6 GB with the mirrored `.git`): keep it until you're sure nothing in gen-1's `checkpoints/` is wanted, then zip it to external storage or delete it. Gen 2 treats gen-1 models as evidence only (gen-2.md Appendix A reproduces them from am5's archive).
- **81 MB of committed ELF binaries.** `checkpoints/rl-2026-10-06/bench/day2/blobmaster-{r,q,frozen}` are three 26–27 MB `blobmaster` build artefacts, added 2026-10-08 in `570e9e1` (`file`: ELF 64-bit). They are 81 of the 92 MB that `checkpoints/` tracks and, at ~8.9 MB each compressed, about 27 MB of the 69 MB pack. `git rm` would stop future duplication but not shrink history — that needs a second `git filter-repo --invert-paths` rewrite, i.e. a re-clone on both machines. Worth doing only next to another rewrite; `.gitignore` now refuses `checkpoints/**/blobmaster*` so no more get added.
- **The laptop is at 98% disk** (13 GB free of 476 GB), and `target/` is **27 GB** of it (65 012 files, debug + release + flycheck for five crates). `cargo clean` recovers it; the Tauri release/debug graph is the slow part to rebuild, so prefer `cargo clean -p blob-nn -p blob-train` first.
- **rust-analyzer on the laptop** checks the whole workspace, which runs `torch-sys`'s build script (a CPU libtorch download, once). Harmless, but if it gets in the way, open only the crate you work on, or set `"rust-analyzer.check.workspace": false` in the VS Code settings.
- **Search in the GUI:** search adds nothing at this model's strength (−0.0 ± 0.6 vs P), so it's off by default but kept: it costs nothing, and a stronger or different model may change that.
- **`blob-engine` declares an unused `tracing` dependency** (`blob-engine/Cargo.toml:12`; `cargo build -p blob-engine` warns on every build). Nothing in `blob-engine/src` imports it — dropping it takes a crate out of the graph. Left in place because the engine may want logging when runs are diagnosed.
- **`checkpoints/` is tracked in git** (1 620 files, 92 MB): `*.toml`, `*.sh`, bench `*.csv`/`*.txt`, and `models/step-NNNNNN/model` for a few runs. That was deliberate (the bench tables are the evidence behind gen-2.md §6) but it makes every clone 69 MB. Moving the CSV/TXT tables under `docs/` and git-ignoring the rest of `checkpoints/` would be tidier.
