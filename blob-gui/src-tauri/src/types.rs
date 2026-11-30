//! Serde + specta types crossing the Tauri IPC bridge.
//!
//! Every type here is the wire format between the Rust core and the SvelteKit
//! frontend. Card encoding is `card_index = suit * 13 + rank` (♠=0 ♥=1 ♣=2 ♦=3,
//! ranks 2=0 … A=12) — same as `blob_engine::card`. Bitmask types from the
//! engine (legal-plays `u64`, legal-bids `u16`) are flattened to `Vec<u8>` of
//! card / bid indices on the way out, so the frontend never juggles BigInts.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use specta::Type;

use blob_engine::state::GamePhase as EnginePhase;

/// IPC mirror of `blob_engine::state::GamePhase`. Wrapped here so we can
/// derive `specta::Type` (the engine crate has no specta dependency).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(rename_all = "kebab-case")]
pub enum GamePhase {
    Bidding,
    Playing,
    Scoring,
    Complete,
}

impl From<EnginePhase> for GamePhase {
    fn from(p: EnginePhase) -> Self {
        match p {
            EnginePhase::Bidding => GamePhase::Bidding,
            EnginePhase::Playing => GamePhase::Playing,
            EnginePhase::Scoring => GamePhase::Scoring,
            EnginePhase::Complete => GamePhase::Complete,
        }
    }
}

// ---- configuration -------------------------------------------------------

/// Trump policy for the game. `AutoRotate` follows
/// [`blob_engine::round::trump_for_round`] (the engine's default cycle);
/// the four fixed-suit variants and `NoTrump` are surfaced for completeness
/// but require an engine extension to take effect — for Session 9.2 they are
/// accepted by `new_game` and recorded on the session, but the engine
/// continues to use auto-rotate. Wiring the override is a follow-up.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(rename_all = "kebab-case")]
pub enum TrumpMode {
    AutoRotate,
    Spades,
    Hearts,
    Clubs,
    Diamonds,
    NoTrump,
}

impl Default for TrumpMode {
    fn default() -> Self {
        TrumpMode::AutoRotate
    }
}

/// Pre-game configuration (the form on `/setup`).
#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct GameConfig {
    /// 4..=7 in the GUI; engine accepts 3..=8.
    pub num_players: u8,
    /// Cards per player in the first round (`C` in plan-speak).
    pub start_cards: u8,
    /// Seat the human occupies. 0..num_players.
    pub human_seat: u8,
    /// Initial dealer seat. 0..num_players.
    pub dealer: u8,
    /// Per-seat display names. Length must equal `num_players`.
    pub player_names: Vec<String>,
    /// Trump policy. See [`TrumpMode`].
    pub trump_mode: TrumpMode,
}

/// Engine-side knobs that change between calls but live for the session.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Type)]
pub struct EngineSettings {
    /// Temperature applied to the displayed policy (0.0–2.0): `p^(1/T)`,
    /// renormalized. 1.0 = P as it is. Never changes the recommendation.
    pub temperature: f32,
    /// Search simulations per sampled deal for card plays. 0 = P alone
    /// (the default: the play model is past what search improves on,
    /// models/README.md). With search on, bids use the engine's default
    /// bid budget (20 deals × 25).
    pub mcts_simulations: u32,
    /// Sampled deals: per play search, and for the value estimates (V on
    /// each deal; at most 32).
    pub determinization_samples: u8,
    /// Optional fixed seed — `None` means time-seeded each call.
    pub deterministic_seed: Option<u64>,
    /// Display mode for inline AI eval (cycled by `E`).
    pub eval_display: EvalDisplay,
    /// Render the primary eval annotation on the right CardGrid's legal
    /// cells too (Session 9.7 secondary surface). Off by default to keep
    /// the 52-cell grid uncluttered.
    #[serde(default)]
    pub show_grid_eval: bool,
}

impl Default for EngineSettings {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            mcts_simulations: 0,
            determinization_samples: 8,
            deterministic_seed: None,
            eval_display: EvalDisplay::ExpectedPoints,
            show_grid_eval: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(rename_all = "kebab-case")]
pub enum EvalDisplay {
    /// My expected points this round after the move (V on sampled deals).
    #[serde(alias = "win-rate")]
    ExpectedPoints,
    /// P's probability.
    Policy,
    /// Search visits (search on only).
    MctsVisits,
    /// My expected margin over the table's mean, in points: search's value
    /// when search ran, V's otherwise.
    #[serde(alias = "value")]
    Margin,
    Off,
}

// ---- model ---------------------------------------------------------------

/// A gen-2 model directory (`policy.onnx`, `value.onnx`, `meta.json`;
/// gen-2.md §5.3), discovered or loaded.
#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct ModelInfo {
    /// The model directory.
    pub path: PathBuf,
    /// Display name: the directory's name, or `<run>/step-N` for a run's
    /// `models/step-N/model`.
    pub file_name: String,
    /// `policy.onnx` + `value.onnx`.
    pub size_bytes: u64,
    /// `policy.onnx`'s last-modified time, Unix seconds.
    pub modified_unix_secs: Option<u64>,
    /// `value.onnx` is present (needed for search and the value estimates).
    pub has_value: bool,
    /// `meta.json`'s `layout_id` (e.g. `layout-4`).
    pub layout_id: Option<String>,
    /// `meta.json`'s `learner_step`.
    pub learner_step: Option<u64>,
}

// ---- snapshot ------------------------------------------------------------

/// Frontend-facing view of a `GameSession`. Authoritative state lives in
/// Rust — this struct is rebuilt on every state-mutating command and the
/// frontend treats it as immutable for rendering.
///
/// Bid/play masks (`legal_bids`, `legal_plays`) are pre-flattened to
/// card/bid index lists. `legal_bids` is populated only when the human is
/// bidding. `legal_plays` is populated whenever a card is owed, including
/// opponents' turns: the engine's strict mask covers the human's own hand,
/// while an opponent's is the permissive one — not yet played and not in
/// the human's hand — because their hand is unknown and the user, who can
/// see the table, is the source of truth for what they played.
#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct SessionSnapshot {
    // --- meta ---
    pub phase: GamePhase,
    pub num_players: u8,
    pub cards_dealt: u8,
    pub start_cards: u8,
    pub round_idx: u8,
    /// Total rounds in this game (derived from `start_cards` + `num_players`).
    pub total_rounds: u8,
    pub trump_suit: u8,
    pub dealer: u8,
    pub current_player: u8,
    pub trick_leader: u8,

    // --- per-player ---
    /// `bids[i] = Some(b)` once seat `i` has bid this round, else `None`.
    pub bids: Vec<Option<u8>>,
    pub tricks_won: Vec<u8>,
    pub cumulative_scores: Vec<u16>,
    pub player_names: Vec<String>,

    // --- human view ---
    pub human_seat: u8,
    /// Card indices currently in the human's hand (sorted ascending).
    pub human_hand: Vec<u8>,

    // --- trick state ---
    pub trick_in_progress: Vec<TrickPlay>,
    /// Completed tricks for the **current round only**.
    pub trick_history: Vec<CompletedTrick>,

    // --- legality (only populated when current_player == human_seat) ---
    pub legal_bids: Option<Vec<u8>>,
    pub legal_plays: Option<Vec<u8>>,
    /// Dealer's forbidden bid value when currently at the dealer's turn,
    /// per [`blob_engine::bidding::forbidden_bid`].
    pub forbidden_bid: Option<u8>,

    // --- bookkeeping ---
    pub event_log_len: u32,
    pub model_loaded: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, Type)]
pub struct TrickPlay {
    pub seat: u8,
    pub card: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct CompletedTrick {
    pub leader: u8,
    pub winner: u8,
    pub suit_led: u8,
    /// In play order, length == num_players.
    pub plays: Vec<TrickPlay>,
}

// ---- AI suggestion -------------------------------------------------------

/// Per-card eval annotation rendered on the bottom-left magnified hand and,
/// optionally, on the right CardGrid. Values are `None` without a value
/// net (no model, or a model directory without `value.onnx`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Type)]
pub struct CardEval {
    pub card: u8,
    /// P's probability ∈ [0, 1] over the legal cards (temperature applied).
    pub policy: f32,
    /// Search visits for this card. 0 when search is off.
    pub mcts_visits: u32,
    /// My expected margin over the table's mean after this card, in points.
    pub margin: Option<f32>,
    /// My expected points this round after this card.
    pub expected_points: Option<f32>,
}

/// [`CardEval`] for a bid.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Type)]
pub struct BidEval {
    pub bid: u8,
    pub policy: f32,
    pub mcts_visits: u32,
    pub margin: Option<f32>,
    pub expected_points: Option<f32>,
}

/// Reply from `request_ai_suggestion`. Either bidding or playing.
#[derive(Debug, Clone, Serialize, Deserialize, Type)]
#[serde(tag = "phase", rename_all = "kebab-case")]
pub enum AiSuggestion {
    Bidding {
        /// P's probability of bid `b`, `b` ∈ 0..=cards_dealt (illegal = 0).
        policy: Vec<f32>,
        /// One entry per legal bid.
        per_bid: Vec<BidEval>,
        recommended_bid: u8,
        /// My expected points this round, before bidding (V).
        value_estimate: Option<f32>,
        sims_completed: u32,
        /// What made the suggestion, e.g. `network (P alone)`, `search 20x25`.
        source: String,
    },
    Playing {
        per_card: Vec<CardEval>,
        recommended_card: u8,
        /// My expected points this round, now (V).
        value_estimate: Option<f32>,
        sims_completed: u32,
        source: String,
    },
}

// ---- persisted app settings ---------------------------------------------

/// One row of the players list. Order in `AppSettings.players` is play
/// order — the row at index 0 plays first in trick 1 and bids first; the
/// last row is implicitly the dealer (bids last, deals the next round).
#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct PlayerConfig {
    pub name: String,
    /// Exactly one row in the list has this set. Marks the human seat for
    /// the GUI so AI suggestions and hand entry know which seat is yours.
    pub is_human: bool,
}

/// Form values persisted to `~/.blobmaster/settings.json` so the setup
/// screen survives across launches.
///
/// The players list is the single source of truth for seating: its length
/// is `num_players`, its order is play order, and the last entry is the
/// dealer. The "D" affordance in the UI re-orders the list so the chosen
/// dealer ends up at the bottom; the engine then computes first-to-play =
/// `(dealer + 1) % n` which is always seat 0 (the top row).
#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct AppSettings {
    pub start_cards: u8,
    pub trump_mode: TrumpMode,
    /// 4..=7 entries. Position = seat index for the engine.
    pub players: Vec<PlayerConfig>,
    pub engine_settings: EngineSettings,
    /// Path of the most recently loaded model, if any. The setup screen
    /// pre-selects it on launch (and silently ignores it if the file is
    /// gone).
    pub last_model_path: Option<PathBuf>,
}

impl Default for AppSettings {
    fn default() -> Self {
        let players = vec![
            PlayerConfig { name: "You".into(), is_human: true },
            PlayerConfig { name: "P1".into(), is_human: false },
            PlayerConfig { name: "P2".into(), is_human: false },
            PlayerConfig { name: "P3".into(), is_human: false },
            PlayerConfig { name: "P4".into(), is_human: false },
        ];
        Self {
            start_cards: 7,
            trump_mode: TrumpMode::AutoRotate,
            players,
            engine_settings: EngineSettings::default(),
            last_model_path: None,
        }
    }
}

// ---- round summary / saved sessions --------------------------------------

/// Per-player row on the round-end screen. Computed from a `Scoring`-phase
/// session before `advance_round` is called, so `cumulative_after` shows
/// what the cumulative score will be once the round is committed.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Type)]
pub struct RoundScoreRow {
    pub seat: u8,
    pub bid: u8,
    pub tricks_won: u8,
    /// `10 + bid` if `tricks_won == bid`, else `0`.
    pub round_score: u8,
    /// Cumulative score after this round is committed.
    pub cumulative_after: u16,
}

/// Round-end summary, returned by `round_summary` while the engine is in
/// the `Scoring` phase.
#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct RoundSummary {
    pub round_idx: u8,
    pub cards_dealt: u8,
    pub trump_suit: u8,
    pub dealer: u8,
    pub player_names: Vec<String>,
    pub rows: Vec<RoundScoreRow>,
    /// `true` once the round just scored is the last round of the game.
    pub is_final_round: bool,
}

/// One entry per round on the persistent round-progress strip. `trump_suit`
/// is the *effective* trump — the user override if one is set on the
/// session, otherwise the engine's default cycle.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Type)]
pub struct RoundStructureEntry {
    pub round_idx: u8,
    pub cards_dealt: u8,
    pub trump_suit: u8,
    /// `true` iff the trump for this round has been manually overridden via
    /// `set_trump_overrides` (so the strip can mark it visually).
    pub trump_overridden: bool,
}

/// One row in a `set_trump_overrides` payload. `trump` is 0..=3 for the
/// four suits or 4 for no-trump (matching `blob_engine::round::NO_TRUMP`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Type)]
pub struct TrumpOverrideEntry {
    pub round_idx: u8,
    pub trump: u8,
}

/// Header for a saved session file, returned by `list_sessions` so the
/// setup screen can render the Resume list without deserializing the full
/// payload of every file.
#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct SavedSessionInfo {
    pub path: PathBuf,
    pub file_name: String,
    pub saved_unix_secs: Option<u64>,
    pub num_players: u8,
    pub start_cards: u8,
    pub round_idx: u8,
    pub total_rounds: u8,
    pub phase: GamePhase,
    /// Name of the seat with the highest cumulative score; `None` for an
    /// all-zero scoreboard (round 0 not yet scored).
    pub leader_name: Option<String>,
    pub leader_score: u16,
    pub player_names: Vec<String>,
}

// ---- event log -----------------------------------------------------------

/// Reversible session-level event. Kept on `GameSession.event_log` to power
/// `undo_last_event` (Session 9.2 stub) and saved with the session.
#[derive(Debug, Clone, Serialize, Deserialize, Type)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum GameEvent {
    SetHumanHand { cards: Vec<u8> },
    Bid { seat: u8, bid: u8 },
    Play { seat: u8, card: u8 },
    AdvanceRound,
}

// ---- error ---------------------------------------------------------------

/// Tagged error type crossing the bridge. `anyhow::Error` is intentionally
/// not used: the frontend needs to discriminate on `kind`.
#[derive(Debug, Clone, thiserror::Error, Serialize, Deserialize, Type)]
#[serde(tag = "kind", content = "message", rename_all = "kebab-case")]
pub enum GuiError {
    #[error("no game session has been started")]
    NoSession,
    #[error("game configuration is invalid: {0}")]
    InvalidConfig(String),
    #[error("model has not been loaded")]
    ModelNotLoaded,
    #[error("failed to load model: {0}")]
    ModelLoadFailed(String),
    #[error("illegal action for current state: {0}")]
    IllegalAction(String),
    #[error("unexpected game phase: {0}")]
    WrongPhase(String),
    #[error("filesystem error: {0}")]
    Io(String),
    #[error("session file not found: {0}")]
    SessionNotFound(String),
    #[error("not yet implemented: {0}")]
    NotImplemented(String),
    #[error("internal error: {0}")]
    Internal(String),
}

impl From<std::io::Error> for GuiError {
    fn from(e: std::io::Error) -> Self {
        GuiError::Io(e.to_string())
    }
}

pub type GuiResult<T> = std::result::Result<T, GuiError>;
