//! Tauri command surface. Every entry point the frontend can reach lives
//! here; the game logic is in `session.rs` and the model and suggestions
//! in `ai.rs`.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use blob_engine::round::{cards_dealt_for_round, total_rounds, trump_for_round};
use blob_engine::state::{GamePhase as EnginePhase, MAX_PLAYERS};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use tauri::State;

use crate::ai::{self, GuiModel};
use crate::session::{GameSession, PersistedSession, MAX_TRUMP_VALUE};
use crate::types::{
    AiSuggestion, AppSettings, EngineSettings, GameConfig, GameEvent, GuiError, GuiResult,
    ModelInfo, RoundScoreRow, RoundStructureEntry, RoundSummary, SavedSessionInfo,
    SessionSnapshot, TrumpOverrideEntry,
};

/// `tauri::State` payload. The model lives beside the session so it
/// survives `new_game` and `load_session`; each session holds a clone of
/// the `Arc`. `Mutex` is fine for a single-user GUI — every command takes
/// the lock for one call (suggestions release it before computing).
#[derive(Default)]
pub struct AppState {
    pub session: Mutex<Option<GameSession>>,
    pub model: Mutex<Option<Arc<GuiModel>>>,
}

// ---- helpers -------------------------------------------------------------

fn with_session<R>(
    state: &State<'_, AppState>,
    f: impl FnOnce(&mut GameSession) -> GuiResult<R>,
) -> GuiResult<R> {
    let mut guard = state.session.lock().expect("session mutex poisoned");
    let session = guard.as_mut().ok_or(GuiError::NoSession)?;
    f(session)
}

/// Apply one game event and return the new snapshot.
fn apply(state: &State<'_, AppState>, event: GameEvent) -> GuiResult<SessionSnapshot> {
    with_session(state, |session| {
        session.apply_event(event)?;
        Ok(session.snapshot())
    })
}

/// Install `session` as the live one, with the app's model.
fn install_session(state: &State<'_, AppState>, mut session: GameSession) -> SessionSnapshot {
    session.model = state.model.lock().expect("model mutex poisoned").clone();
    let snap = session.snapshot();
    *state.session.lock().expect("session mutex poisoned") = Some(session);
    snap
}

fn rng_for(settings: &EngineSettings) -> Xoshiro256PlusPlus {
    match settings.deterministic_seed {
        Some(seed) => Xoshiro256PlusPlus::seed_from_u64(seed),
        None => Xoshiro256PlusPlus::from_entropy(),
    }
}

/// The repo root: the current directory if it has `models/` or
/// `checkpoints/`, else two levels above this crate (`bun tauri dev` runs
/// from `blob-gui/src-tauri`).
fn repo_root() -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    if cwd.join("models").is_dir() || cwd.join("checkpoints").is_dir() {
        return cwd;
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest.parent().and_then(|p| p.parent()).map(PathBuf::from).unwrap_or(cwd)
}

fn modified_unix_secs(meta: &std::fs::Metadata) -> Option<u64> {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
}

/// `~/.blobmaster/`. Created on first write.
fn config_dir() -> GuiResult<PathBuf> {
    let base = dirs::home_dir()
        .ok_or_else(|| GuiError::Io("could not resolve user home directory".into()))?;
    Ok(base.join(".blobmaster"))
}

fn settings_path() -> GuiResult<PathBuf> {
    Ok(config_dir()?.join("settings.json"))
}

fn recents_path() -> GuiResult<PathBuf> {
    Ok(config_dir()?.join("recents.json"))
}

fn sessions_dir() -> GuiResult<PathBuf> {
    Ok(config_dir()?.join("sessions"))
}

/// Read the recents list (most-recent first).
fn read_recents() -> Vec<PathBuf> {
    let Ok(p) = recents_path() else { return Vec::new() };
    let Ok(buf) = std::fs::read_to_string(&p) else { return Vec::new() };
    serde_json::from_str::<Vec<PathBuf>>(&buf).unwrap_or_default()
}

fn write_recents(paths: &[PathBuf]) -> GuiResult<()> {
    let dir = config_dir()?;
    std::fs::create_dir_all(&dir)?;
    let p = recents_path()?;
    let buf = serde_json::to_string_pretty(paths)
        .map_err(|e| GuiError::Io(format!("serialize recents: {e}")))?;
    std::fs::write(&p, buf)?;
    Ok(())
}

/// Cap the recents list at this many entries. The setup screen only shows
/// a handful, and the file is meant to stay human-skimmable.
const RECENTS_CAP: usize = 10;

fn push_recent(path: PathBuf) -> GuiResult<()> {
    let mut paths = read_recents();
    paths.retain(|p| p != &path);
    paths.insert(0, path);
    paths.truncate(RECENTS_CAP);
    write_recents(&paths)
}

// ---- commands ------------------------------------------------------------

#[tauri::command]
#[specta::specta]
pub fn engine_version() -> String {
    format!(
        "blob-engine {} — encoder {} — {} cards · {} suits · max {} dealt",
        env!("CARGO_PKG_VERSION"),
        blob_engine::encoder::LAYOUT_ID,
        blob_engine::NUM_CARDS,
        blob_engine::NUM_SUITS,
        blob_engine::MAX_CARDS_DEALT,
    )
}

/// Model directories in the repo's `models/` (the committed play models)
/// and `checkpoints/` (run outputs, on the training machine): `models/`
/// first, then newest first.
#[tauri::command]
#[specta::specta]
pub fn list_models() -> GuiResult<Vec<ModelInfo>> {
    let root = repo_root();
    let mut committed = Vec::new();
    ai::find_models(&root.join("models"), 2, &mut committed);
    let mut runs = Vec::new();
    ai::find_models(&root.join("checkpoints"), 4, &mut runs);
    for list in [&mut committed, &mut runs] {
        list.sort_by(|a, b| b.modified_unix_secs.cmp(&a.modified_unix_secs));
    }
    committed.extend(runs);
    Ok(committed)
}

/// Recently loaded models, most-recent first. Entries that are no longer
/// model directories (deleted, or gen-1 `.onnx` files) are dropped.
#[tauri::command]
#[specta::specta]
pub fn list_recent_models() -> GuiResult<Vec<ModelInfo>> {
    Ok(read_recents().iter().filter_map(|p| ai::model_info(p)).collect())
}

/// Promote `path` to the head of the recents list. Idempotent.
#[tauri::command]
#[specta::specta]
pub fn add_recent_model(path: PathBuf) -> GuiResult<Vec<ModelInfo>> {
    let dir = ai::resolve_model_dir(&path).unwrap_or(path);
    push_recent(dir)?;
    list_recent_models()
}

/// Load a model directory (or the directory of a picked `.onnx` file).
/// It becomes the app's model, installed on the live session too, and
/// heads the recents list.
///
/// Async and off the window thread: an ONNX load reads ~10 MB and builds two
/// sessions, which is seconds of IO. Sync commands run on the main thread.
#[tauri::command]
#[specta::specta]
pub async fn load_model(state: State<'_, AppState>, path: PathBuf) -> GuiResult<ModelInfo> {
    let model = tauri::async_runtime::spawn_blocking(move || ai::load_model(&path))
        .await
        .map_err(|e| GuiError::Internal(format!("model load task failed: {e}")))??;
    let model = Arc::new(model);
    let info = model.info.clone();
    *state.model.lock().expect("model mutex poisoned") = Some(model.clone());
    if let Some(session) = state.session.lock().expect("session mutex poisoned").as_mut() {
        session.model = Some(model);
    }
    // Best-effort: failing to write recents shouldn't block play.
    let _ = push_recent(info.path.clone());
    Ok(info)
}

/// Drop the loaded model: suggestions fall back to rule bot 2.
#[tauri::command]
#[specta::specta]
pub fn unload_model(state: State<'_, AppState>) -> GuiResult<()> {
    *state.model.lock().expect("model mutex poisoned") = None;
    if let Some(session) = state.session.lock().expect("session mutex poisoned").as_mut() {
        session.model = None;
    }
    Ok(())
}

/// Initialize a fresh game from the setup screen and replace any prior
/// session. Returns the initial snapshot (Bidding phase, no hands known).
#[tauri::command]
#[specta::specta]
pub fn new_game(state: State<'_, AppState>, config: GameConfig) -> GuiResult<SessionSnapshot> {
    let mut session = GameSession::from_config(config)?;
    session.apply_trump_override(session.state.round_idx);
    Ok(install_session(&state, session))
}

/// Record the human's hand for the current round (count == cards dealt).
/// Other seats stay empty: the belief sampler deals them at AI time.
#[tauri::command]
#[specta::specta]
pub fn set_human_hand(state: State<'_, AppState>, cards: Vec<u8>) -> GuiResult<SessionSnapshot> {
    apply(&state, GameEvent::SetHumanHand { cards })
}

/// Submit the active player's bid.
#[tauri::command]
#[specta::specta]
pub fn submit_bid(state: State<'_, AppState>, seat: u8, bid: u8) -> GuiResult<SessionSnapshot> {
    apply(&state, GameEvent::Bid { seat, bid })
}

/// Record a card played by `seat` (see `GameSession::play`).
#[tauri::command]
#[specta::specta]
pub fn record_card_played(
    state: State<'_, AppState>,
    seat: u8,
    card: u8,
) -> GuiResult<SessionSnapshot> {
    apply(&state, GameEvent::Play { seat, card })
}

/// A suggestion for the human's current decision (`ai::suggest`): P
/// alone by default, search when `mcts_simulations > 0`, rule bot 2
/// without a model. The session is copied out and the lock released, and
/// the work runs on a blocking thread, so the window never freezes during
/// a search.
#[tauri::command]
#[specta::specta]
pub async fn request_ai_suggestion(state: State<'_, AppState>) -> GuiResult<AiSuggestion> {
    let (game, model, settings) = with_session(&state, |session| {
        let phase = session.state.phase();
        if !matches!(phase, EnginePhase::Bidding | EnginePhase::Playing) {
            return Err(GuiError::WrongPhase(format!("AI suggestion not available in phase {phase:?}")));
        }
        if session.state.current_player != session.human_seat {
            return Err(GuiError::IllegalAction("suggestions are for your own turn".into()));
        }
        if session.human_hand == 0 && session.state.cards_dealt > 0 && phase == EnginePhase::Bidding {
            return Err(GuiError::IllegalAction("enter your hand first".into()));
        }
        Ok((session.state, session.model.clone(), session.engine_settings))
    })?;
    tauri::async_runtime::spawn_blocking(move || {
        let mut rng = rng_for(&settings);
        ai::suggest(&game, model.as_deref(), &settings, &mut rng)
    })
    .await
    .map_err(|e| GuiError::Internal(format!("suggestion task failed: {e}")))?
}

#[tauri::command]
#[specta::specta]
pub fn update_engine_settings(
    state: State<'_, AppState>,
    settings: EngineSettings,
) -> GuiResult<()> {
    with_session(&state, |session| {
        session.engine_settings = settings;
        Ok(())
    })
}

/// Undo the last event (hand entry, bid, card or round advance): the game
/// is replayed from its start without it (`GameSession::undo`).
#[tauri::command]
#[specta::specta]
pub fn undo_last_event(state: State<'_, AppState>) -> GuiResult<SessionSnapshot> {
    with_session(&state, |session| {
        session.undo()?;
        Ok(session.snapshot())
    })
}

/// Compute the round-end summary for the just-finished round.
///
/// Must be called while the engine is in the `Scoring` phase — i.e. after
/// the last `apply_play` but before `advance_round`. Pure: does not mutate
/// state or commit scores.
#[tauri::command]
#[specta::specta]
pub fn round_summary(state: State<'_, AppState>) -> GuiResult<RoundSummary> {
    with_session(&state, |session| {
        let phase = session.state.phase();
        // We allow Complete here too, so the end-of-game screen can show
        // the final round's breakdown (cumulative_after == cumulative_scores).
        let np = session.state.num_players as usize;
        let mut rows = Vec::with_capacity(np);
        for seat in 0..np {
            let bid = session.state.bids[seat];
            let tricks = session.state.tricks_won[seat];
            let round_score = if bid == tricks { 10 + bid } else { 0 };
            // In Scoring the engine has not yet folded the round into
            // cumulative_scores; in Complete it has. Compute the "after"
            // value from whichever side of advance_round we're sitting on.
            let cumulative_after = match phase {
                EnginePhase::Scoring => session.state.cumulative_scores[seat] + round_score as u16,
                _ => session.state.cumulative_scores[seat],
            };
            rows.push(RoundScoreRow {
                seat: seat as u8,
                bid,
                tricks_won: tricks,
                round_score,
                cumulative_after,
            });
        }
        let total = total_rounds(session.state.start_cards, session.state.num_players);
        let is_final_round = session.state.round_idx + 1 >= total;
        Ok(RoundSummary {
            round_idx: session.state.round_idx,
            cards_dealt: session.state.cards_dealt,
            trump_suit: session.state.trump_suit,
            dealer: session.state.dealer,
            player_names: session.player_names.clone(),
            rows,
            is_final_round,
        })
    })
}

/// Score the just-finished round and either deal the next round (Bidding
/// phase) or transition to `Complete` (see `GameSession::advance_round`).
/// The human enters their hand again for the new round.
#[tauri::command]
#[specta::specta]
pub fn advance_round(state: State<'_, AppState>) -> GuiResult<SessionSnapshot> {
    apply(&state, GameEvent::AdvanceRound)
}

/// Deterministic round structure for the current game. Used to render the
/// persistent round-progress strip — one entry per round in play order.
/// `trump_suit` is the user override when one has been set via
/// [`set_trump_overrides`], otherwise the engine's default rotation.
#[tauri::command]
#[specta::specta]
pub fn round_structure(state: State<'_, AppState>) -> GuiResult<Vec<RoundStructureEntry>> {
    with_session(&state, |session| {
        let total = total_rounds(session.state.start_cards, session.state.num_players);
        let mut out = Vec::with_capacity(total as usize);
        for r in 0..total {
            let override_for_r = session
                .trump_overrides
                .get(r as usize)
                .copied()
                .flatten();
            let (trump_suit, overridden) = match override_for_r {
                Some(t) => (t, true),
                None => (trump_for_round(r as u32), false),
            };
            out.push(RoundStructureEntry {
                round_idx: r,
                cards_dealt: cards_dealt_for_round(r, session.state.start_cards, session.state.num_players),
                trump_suit,
                trump_overridden: overridden,
            });
        }
        Ok(out)
    })
}

/// Replace one or more entries in the per-round trump-override table.
///
/// Each entry's `round_idx` must be the current round or a future round —
/// past rounds are immutable since their trump has already shaped the
/// scoring. Each `trump` value is 0..=3 for the four suits or 4 for
/// no-trump (matches `blob_engine::round::NO_TRUMP`).
///
/// On success the current round's override (if any) is applied to
/// `state.trump_suit` immediately so the play screen reflects the change
/// without waiting for an `advance_round`.
#[tauri::command]
#[specta::specta]
pub fn set_trump_overrides(
    state: State<'_, AppState>,
    overrides: Vec<TrumpOverrideEntry>,
) -> GuiResult<SessionSnapshot> {
    with_session(&state, |session| {
        let total = total_rounds(session.state.start_cards, session.state.num_players);
        let current = session.state.round_idx;
        for entry in &overrides {
            if entry.round_idx >= total {
                return Err(GuiError::InvalidConfig(format!(
                    "trump override round_idx {} out of range (0..{})",
                    entry.round_idx, total
                )));
            }
            if entry.round_idx < current {
                return Err(GuiError::IllegalAction(format!(
                    "round {} is in the past — only present and future rounds can be edited",
                    entry.round_idx + 1
                )));
            }
            if entry.trump > MAX_TRUMP_VALUE {
                return Err(GuiError::InvalidConfig(format!(
                    "trump value {} out of range (0..={})",
                    entry.trump, MAX_TRUMP_VALUE
                )));
            }
        }
        if session.trump_overrides.len() != total as usize {
            session.trump_overrides.resize(total as usize, None);
        }
        for entry in overrides {
            session.trump_overrides[entry.round_idx as usize] = Some(entry.trump);
        }
        // The current round may have just changed — apply the override so
        // the BlobState reflects what the strip will display.
        session.apply_trump_override(session.state.round_idx);
        Ok(session.snapshot())
    })
}

/// Persist the current session to `~/.blobmaster/sessions/<timestamp>.json`.
/// Returns the resolved path so the frontend can show a "saved to …" toast.
///
/// Uses the Unix-epoch time for the filename. Sessions are append-only —
/// there's no in-place overwrite across launches; resuming from one and
/// saving again writes a new file. Milliseconds, so two saves in the same
/// second (autosave plus a manual Save) don't collide.
#[tauri::command]
#[specta::specta]
pub fn save_session(state: State<'_, AppState>) -> GuiResult<PathBuf> {
    with_session(&state, |session| {
        let dir = sessions_dir()?;
        std::fs::create_dir_all(&dir)?;
        let stamp = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map(|d| (d.as_secs(), d.subsec_millis()))
            .unwrap_or((0, 0));
        let path = dir.join(format!("{}-{:03}.json", stamp.0, stamp.1));
        let persisted = session.to_persisted();
        let buf = serde_json::to_string_pretty(&persisted)
            .map_err(|e| GuiError::Io(format!("serialize session: {e}")))?;
        std::fs::write(&path, buf)?;
        Ok(path)
    })
}

/// Restore a session from disk, replacing any in-memory session. The
/// returned snapshot is the standard `SessionSnapshot` — the frontend
/// routes based on `phase` (Bidding → /hand-entry if no human hand yet,
/// otherwise /play; Scoring → /round-summary; Complete → /end).
#[tauri::command]
#[specta::specta]
pub fn load_session(state: State<'_, AppState>, path: PathBuf) -> GuiResult<SessionSnapshot> {
    let buf = std::fs::read_to_string(&path)
        .map_err(|e| GuiError::SessionNotFound(format!("{}: {e}", path.display())))?;
    let persisted: PersistedSession = serde_json::from_str(&buf)
        .map_err(|e| GuiError::Io(format!("parse session {}: {e}", path.display())))?;
    let session = GameSession::from_persisted(persisted)?;
    Ok(install_session(&state, session))
}

/// List saved sessions, newest first. Each entry parses the file header to
/// surface enough metadata for the Resume list (player count, round, leader).
/// Files that fail to parse are silently skipped.
#[tauri::command]
#[specta::specta]
pub fn list_sessions() -> GuiResult<Vec<SavedSessionInfo>> {
    let dir = sessions_dir()?;
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for entry in std::fs::read_dir(&dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let Ok(buf) = std::fs::read_to_string(&path) else { continue };
        let Ok(p) = serde_json::from_str::<PersistedSession>(&buf) else { continue };
        // A hand-edited file must not index past the fixed-size arrays. Only
        // the counts are checked here; `load_session` validates the rest.
        if !(2..=MAX_PLAYERS as u8).contains(&p.state.num_players) {
            continue;
        }
        let saved_unix_secs = std::fs::metadata(&path)
            .ok()
            .and_then(|m| modified_unix_secs(&m));
        let np = p.state.num_players as usize;
        let total = total_rounds(p.state.start_cards, p.state.num_players);
        // Leader: highest cumulative score, ties go to lowest seat for
        // deterministic display. None if the entire scoreboard is 0.
        let (leader_name, leader_score) = {
            let mut best: Option<(usize, u16)> = None;
            for s in 0..np {
                let sc = p.state.cumulative_scores[s];
                match best {
                    Some((_, b)) if sc <= b => {}
                    _ => best = Some((s, sc)),
                }
            }
            match best {
                Some((s, sc)) if sc > 0 => (
                    p.player_names.get(s).cloned(),
                    sc,
                ),
                _ => (None, 0),
            }
        };
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_string();
        out.push(SavedSessionInfo {
            path: path.clone(),
            file_name,
            saved_unix_secs,
            num_players: p.state.num_players,
            start_cards: p.state.start_cards,
            round_idx: p.state.round_idx,
            total_rounds: total,
            phase: p.state.phase().into(),
            leader_name,
            leader_score,
            player_names: p.player_names,
        });
    }
    out.sort_by(|a, b| b.saved_unix_secs.cmp(&a.saved_unix_secs));
    Ok(out)
}

/// Delete a saved-session file. Used by the setup screen's Resume list to
/// prune dead entries; missing files are treated as success.
#[tauri::command]
#[specta::specta]
pub fn delete_session(path: PathBuf) -> GuiResult<()> {
    match std::fs::remove_file(&path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(GuiError::Io(format!("delete {}: {e}", path.display()))),
    }
}

/// Serialize the in-memory session as JSON and write it to `path`. Used by
/// the end-of-game "Export log" affordance — the frontend collects `path`
/// from a Save dialog and hands it off here so the file write happens
/// in-process (no JS-side `fs` plugin required).
#[tauri::command]
#[specta::specta]
pub fn export_session_log(state: State<'_, AppState>, path: PathBuf) -> GuiResult<PathBuf> {
    with_session(&state, |session| {
        let persisted = session.to_persisted();
        let buf = serde_json::to_string_pretty(&persisted)
            .map_err(|e| GuiError::Io(format!("serialize session: {e}")))?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(&path, buf)?;
        Ok(path.clone())
    })
}

/// Load persisted setup-screen form values from
/// `~/.blobmaster/settings.json`. Missing or corrupt files yield
/// [`AppSettings::default`] without erroring — first launch is the common
/// case.
#[tauri::command]
#[specta::specta]
pub fn load_app_settings() -> GuiResult<AppSettings> {
    let p = settings_path()?;
    let Ok(buf) = std::fs::read_to_string(&p) else {
        return Ok(AppSettings::default());
    };
    Ok(serde_json::from_str(&buf).unwrap_or_default())
}

/// Persist setup-screen form values. Creates `~/.blobmaster/` on first
/// write.
#[tauri::command]
#[specta::specta]
pub fn save_app_settings(settings: AppSettings) -> GuiResult<()> {
    let dir = config_dir()?;
    std::fs::create_dir_all(&dir)?;
    let p = settings_path()?;
    let buf = serde_json::to_string_pretty(&settings)
        .map_err(|e| GuiError::Io(format!("serialize settings: {e}")))?;
    std::fs::write(&p, buf)?;
    Ok(())
}
