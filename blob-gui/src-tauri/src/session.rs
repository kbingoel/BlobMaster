//! `GameSession` — the GUI-side wrapper around `BlobState`.
//!
//! Authoritative game state lives here and is mutated only by Rust commands.
//! The frontend receives serialized [`SessionSnapshot`]s and never mutates
//! locally. Per-session bookkeeping that the engine doesn't track lives on
//! `GameSession`: human seat, model handle, engine knobs, event log for undo.

use std::sync::Arc;

use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};

use blob_engine::bidding::{apply_bid, forbidden_bid, legal_bids};
use blob_engine::card::NUM_CARDS;
use blob_engine::game::advance_round as engine_advance_round;
use blob_engine::playing::{apply_play, legal_plays};
use blob_engine::round::total_rounds;
use blob_engine::state::{BlobState, GamePhase as EnginePhase, MAX_PLAYERS};

use crate::ai::GuiModel;

/// Trump suits 0..=3 (♠♥♣♦) plus 4 = no-trump.
pub const MAX_TRUMP_VALUE: u8 = 4;

use crate::types::{
    CompletedTrick, EngineSettings, GameConfig, GameEvent, GuiError, GuiResult,
    SessionSnapshot, TrickPlay, TrumpMode,
};

/// On-disk shape of a [`GameSession`]. Mirrors the live struct minus the
/// non-serializable `evaluator`. Versioned so future format changes can be
/// handled gracefully — bump on any breaking schema change.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersistedSession {
    pub version: u32,
    pub state: BlobState,
    pub config: GameConfig,
    pub human_seat: u8,
    pub human_hand: u64,
    pub trump_mode: TrumpMode,
    pub player_names: Vec<String>,
    pub engine_settings: EngineSettings,
    pub event_log: Vec<GameEvent>,
    pub bid_placed: [bool; MAX_PLAYERS],
    /// Per-round manual trump override. `Some(t)` replaces the engine's
    /// auto-rotated trump for that round; `None` falls through to the
    /// default cycle. Length matches `total_rounds(start_cards, num_players)`.
    /// Defaulted on load for backward compatibility with v1 files.
    #[serde(default)]
    pub trump_overrides: Vec<Option<u8>>,
}

const PERSISTED_SESSION_VERSION: u32 = 1;

/// Live session held in `tauri::State<Mutex<Option<GameSession>>>`.
pub struct GameSession {
    pub state: BlobState,
    pub config: GameConfig,
    pub human_seat: u8,
    /// Bitmask of cards the human has declared they hold this round. Same
    /// encoding as `BlobState.hands[i]`. Mirrors `state.hands[human_seat]`
    /// once `set_human_hand` has been called for the round.
    pub human_hand: u64,
    pub trump_mode: TrumpMode,
    pub player_names: Vec<String>,
    /// The loaded model, shared with `AppState` so it survives new games.
    pub model: Option<Arc<GuiModel>>,
    pub engine_settings: EngineSettings,
    pub event_log: Vec<GameEvent>,
    /// Tracks which seats have placed their bid this round (in dealer-order
    /// from `dealer + 1`). `BlobState.bids` zero-initializes so we can't
    /// tell "bid 0" from "not yet bid" without this side-channel.
    pub bid_placed: [bool; MAX_PLAYERS],
    /// Per-round manual trump override; see [`PersistedSession::trump_overrides`].
    pub trump_overrides: Vec<Option<u8>>,
}

impl GameSession {
    pub fn from_config(config: GameConfig) -> GuiResult<Self> {
        validate_config(&config)?;
        let mut state = blob_engine::game::new_game(config.num_players, config.start_cards)
            .map_err(|e| GuiError::InvalidConfig(format!("{e:?}")))?;
        // GUI-configurable starting dealer (engine defaults to seat 0).
        state.dealer = config.dealer;
        state.current_player = (config.dealer + 1) % config.num_players;
        state.trick_leader = state.current_player;
        let total = total_rounds(state.start_cards, state.num_players) as usize;
        Ok(Self {
            state,
            human_seat: config.human_seat,
            human_hand: 0,
            trump_mode: config.trump_mode,
            player_names: config.player_names.clone(),
            config,
            model: None,
            engine_settings: EngineSettings::default(),
            event_log: Vec::new(),
            bid_placed: [false; MAX_PLAYERS],
            trump_overrides: vec![None; total],
        })
    }

    /// Snapshot used by `save_session`. Drops the loaded model — model
    /// selection is per-launch and the user re-picks on resume.
    pub fn to_persisted(&self) -> PersistedSession {
        PersistedSession {
            version: PERSISTED_SESSION_VERSION,
            state: self.state,
            config: self.config.clone(),
            human_seat: self.human_seat,
            human_hand: self.human_hand,
            trump_mode: self.trump_mode,
            player_names: self.player_names.clone(),
            engine_settings: self.engine_settings,
            event_log: self.event_log.clone(),
            bid_placed: self.bid_placed,
            trump_overrides: self.trump_overrides.clone(),
        }
    }

    /// Inverse of `to_persisted`. The model is left empty — the caller
    /// installs the app's model, if one is loaded.
    pub fn from_persisted(p: PersistedSession) -> GuiResult<Self> {
        if p.version != PERSISTED_SESSION_VERSION {
            return Err(GuiError::InvalidConfig(format!(
                "session file version {} not supported (expected {})",
                p.version, PERSISTED_SESSION_VERSION
            )));
        }
        // A saved file is user-writable and `list_sessions` reads every file
        // in the directory at launch, so re-validate everything `snapshot()`
        // and the Resume list later index by: a hand-edited or version-skewed
        // file must be a clean error, not a panic or a modulo by zero.
        validate_config(&p.config)?;
        let s = &p.state;
        if s.num_players != p.config.num_players || s.start_cards != p.config.start_cards {
            return Err(GuiError::InvalidConfig(format!(
                "state is {} players x {} cards, config is {} x {}",
                s.num_players, s.start_cards, p.config.num_players, p.config.start_cards
            )));
        }
        let np = s.num_players as usize;
        for (what, seat) in [
            ("human_seat", p.human_seat),
            ("dealer", s.dealer),
            ("current_player", s.current_player),
            ("trick_leader", s.trick_leader),
        ] {
            if seat as usize >= np {
                return Err(GuiError::InvalidConfig(format!(
                    "{what} {seat} out of range for {np} players"
                )));
            }
        }
        if s.trick_cards_played as usize > np || s.tricks_completed > s.start_cards {
            return Err(GuiError::InvalidConfig(format!(
                "inconsistent trick counters: {} cards in play, {} tricks done",
                s.trick_cards_played, s.tricks_completed
            )));
        }
        if s.trick_history.iter().any(|r| r.num_played as usize > np) {
            return Err(GuiError::InvalidConfig(
                "a recorded trick holds more cards than there are players".into(),
            ));
        }
        let total = total_rounds(s.start_cards, s.num_players) as usize;
        if s.round_idx as usize >= total {
            return Err(GuiError::InvalidConfig(format!(
                "round_idx {} out of range for {total} rounds",
                s.round_idx
            )));
        }
        if p.player_names.len() != np {
            return Err(GuiError::InvalidConfig(format!(
                "player_names length {} != num_players {np}",
                p.player_names.len()
            )));
        }
        let mut trump_overrides = p.trump_overrides;
        // Older save files have no overrides field; serde defaults it to an
        // empty Vec. Pad to the right length so index access is always safe.
        if trump_overrides.len() != total {
            trump_overrides.resize(total, None);
        }
        Ok(Self {
            state: p.state,
            config: p.config,
            human_seat: p.human_seat,
            human_hand: p.human_hand,
            trump_mode: p.trump_mode,
            player_names: p.player_names,
            model: None,
            engine_settings: p.engine_settings,
            event_log: p.event_log,
            bid_placed: p.bid_placed,
            trump_overrides,
        })
    }

    /// Apply the override (if any) for the given round to `state.trump_suit`.
    /// Used after `new_game`, `start_round`, and `advance_round` so the
    /// engine's auto-rotated default never leaks past a user-set value.
    pub fn apply_trump_override(&mut self, round_idx: u8) {
        if let Some(Some(t)) = self.trump_overrides.get(round_idx as usize) {
            self.state.trump_suit = *t;
        }
    }

    pub fn snapshot(&self) -> SessionSnapshot {
        let np = self.state.num_players as usize;
        let phase = self.state.phase();

        let bids = (0..np)
            .map(|i| {
                if self.bid_placed[i] {
                    Some(self.state.bids[i])
                } else {
                    None
                }
            })
            .collect();

        let trick_in_progress = (0..self.state.trick_cards_played as usize)
            .map(|i| TrickPlay {
                seat: (self.state.trick_leader + i as u8) % self.state.num_players,
                card: self.state.trick_play_order[i],
            })
            .collect();

        let trick_history = (0..self.state.tricks_completed as usize)
            .map(|t| {
                let rec = &self.state.trick_history[t];
                let plays = (0..rec.num_played as usize)
                    .map(|i| TrickPlay {
                        seat: rec.cards[i].0,
                        card: rec.cards[i].1,
                    })
                    .collect();
                CompletedTrick {
                    leader: rec.cards[0].0,
                    winner: rec.winner,
                    suit_led: rec.suit_led,
                    plays,
                }
            })
            .collect();

        let human_active = self.state.current_player == self.human_seat;
        let legal_bids_vec = if human_active && phase == EnginePhase::Bidding {
            Some(mask_to_indices_u16(legal_bids(&self.state)))
        } else {
            None
        };
        let legal_plays_vec = if phase == EnginePhase::Playing {
            let mask = if human_active {
                legal_plays(&self.state)
            } else {
                opponent_legal_mask(&self.state, self.human_hand)
            };
            Some(mask_to_indices_u64(mask))
        } else {
            None
        };
        let forbidden = if phase == EnginePhase::Bidding
            && self.state.current_player == self.state.dealer
        {
            forbidden_bid(&self.state)
        } else {
            None
        };

        SessionSnapshot {
            phase: phase.into(),
            num_players: self.state.num_players,
            cards_dealt: self.state.cards_dealt,
            start_cards: self.state.start_cards,
            round_idx: self.state.round_idx,
            total_rounds: total_rounds(self.state.start_cards, self.state.num_players),
            trump_suit: self.state.trump_suit,
            dealer: self.state.dealer,
            current_player: self.state.current_player,
            trick_leader: self.state.trick_leader,
            bids,
            tricks_won: self.state.tricks_won[..np].to_vec(),
            cumulative_scores: self.state.cumulative_scores[..np].to_vec(),
            player_names: self.player_names.clone(),
            human_seat: self.human_seat,
            human_hand: hand_to_indices(self.human_hand),
            trick_in_progress,
            trick_history,
            legal_bids: legal_bids_vec,
            legal_plays: legal_plays_vec,
            forbidden_bid: forbidden,
            event_log_len: self.event_log.len() as u32,
            model_loaded: self.model.is_some(),
        }
    }

    // ---- actions -------------------------------------------------------
    //
    // Every state change goes through `apply_event`, so the event log can
    // replay the game: undo is "drop the last event, replay the rest".

    /// Validate and apply one event, then append it to the log.
    pub fn apply_event(&mut self, event: GameEvent) -> GuiResult<()> {
        match &event {
            GameEvent::SetHumanHand { cards } => self.set_human_hand(cards)?,
            GameEvent::Bid { seat, bid } => self.bid(*seat, *bid)?,
            GameEvent::Play { seat, card } => self.play(*seat, *card)?,
            GameEvent::AdvanceRound => self.advance_round()?,
        }
        self.event_log.push(event);
        Ok(())
    }

    /// Undo the last event: rebuild the session from its config and replay
    /// the log without it. Trump overrides, names, settings and the model
    /// are kept as they are now.
    pub fn undo(&mut self) -> GuiResult<()> {
        if self.event_log.is_empty() {
            return Err(GuiError::IllegalAction("nothing to undo".into()));
        }
        // Build the rebuilt session first and commit only once it is whole:
        // taking the log or the overrides out up front would leave the
        // session unusable if the replay failed half-way.
        let mut events = self.event_log.clone();
        events.pop();
        let mut fresh = GameSession::from_config(self.config.clone())?;
        fresh.player_names = self.player_names.clone();
        fresh.trump_overrides = self.trump_overrides.clone();
        fresh.apply_trump_override(fresh.state.round_idx);
        for e in events {
            fresh.apply_event(e).map_err(|e| GuiError::Internal(format!("replaying the event log: {e}")))?;
        }
        fresh.model = self.model.take();
        fresh.engine_settings = self.engine_settings;
        *self = fresh;
        Ok(())
    }

    fn set_human_hand(&mut self, cards: &[u8]) -> GuiResult<()> {
        if self.state.phase() != EnginePhase::Bidding {
            return Err(GuiError::WrongPhase("the hand is entered before the bids".into()));
        }
        let cards_dealt = self.state.cards_dealt as usize;
        if cards.len() != cards_dealt {
            return Err(GuiError::InvalidConfig(format!(
                "expected {cards_dealt} cards, got {}",
                cards.len()
            )));
        }
        let mask = indices_to_hand(cards)?;
        self.human_hand = mask;
        // Other seats stay empty: the belief sampler deals them at AI time.
        self.state.hands[self.human_seat as usize] = mask;
        Ok(())
    }

    fn bid(&mut self, seat: u8, bid: u8) -> GuiResult<()> {
        if self.state.phase() != EnginePhase::Bidding {
            return Err(GuiError::WrongPhase(format!("phase is {:?}, not Bidding", self.state.phase())));
        }
        if seat != self.state.current_player {
            return Err(GuiError::IllegalAction(format!(
                "seat {seat} bid out of turn (current={})",
                self.state.current_player
            )));
        }
        let mask = legal_bids(&self.state);
        if bid >= 16 || (mask >> bid) & 1 == 0 {
            return Err(GuiError::IllegalAction(format!("bid {bid} not in legal mask {mask:b}")));
        }
        apply_bid(&mut self.state, bid);
        self.bid_placed[seat as usize] = true;
        Ok(())
    }

    /// Record a card played by `seat`. For the human the engine's legal
    /// mask is authoritative. For opponents we don't know the hand: the
    /// card is checked against public knowledge (not played, not mine),
    /// then put in their otherwise empty hand so `apply_play` runs its trick
    /// bookkeeping unchanged.
    fn play(&mut self, seat: u8, card: u8) -> GuiResult<()> {
        if self.state.phase() != EnginePhase::Playing {
            return Err(GuiError::WrongPhase(format!("phase is {:?}, not Playing", self.state.phase())));
        }
        if seat != self.state.current_player {
            return Err(GuiError::IllegalAction(format!(
                "seat {seat} played out of turn (current={})",
                self.state.current_player
            )));
        }
        if card >= NUM_CARDS {
            return Err(GuiError::IllegalAction(format!("card index {card} out of range (0..{NUM_CARDS})")));
        }
        let bit = 1u64 << card;
        if self.state.played_this_round & bit != 0 {
            return Err(GuiError::IllegalAction(format!("card {card} already played this round")));
        }
        if seat == self.human_seat {
            if self.human_hand & bit == 0 {
                return Err(GuiError::IllegalAction(format!("card {card} not in your hand")));
            }
            if (legal_plays(&self.state) >> card) & 1 == 0 {
                return Err(GuiError::IllegalAction(format!("card {card} fails follow-suit")));
            }
        } else {
            if self.human_hand & bit != 0 {
                return Err(GuiError::IllegalAction(format!("card {card} is in your hand")));
            }
            self.state.hands[seat as usize] = bit;
        }
        apply_play(&mut self.state, card);
        if seat == self.human_seat {
            self.human_hand &= !bit;
        }
        Ok(())
    }

    /// Score the finished round and deal the next (or finish the game).
    /// The engine deals every seat's cards; they are wiped, since the table
    /// is the source of truth: the human enters their hand again, and the
    /// other seats stay unknown. The dealt cards don't matter, so the deal
    /// uses a fixed seed (replays stay deterministic).
    fn advance_round(&mut self) -> GuiResult<()> {
        if self.state.phase() != EnginePhase::Scoring {
            return Err(GuiError::WrongPhase(format!(
                "advance_round requires Scoring, got {:?}",
                self.state.phase()
            )));
        }
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0);
        engine_advance_round(&mut self.state, &mut rng);
        self.apply_trump_override(self.state.round_idx);
        self.state.hands = [0; MAX_PLAYERS];
        self.human_hand = 0;
        self.bid_placed = [false; MAX_PLAYERS];
        Ok(())
    }
}

fn validate_config(c: &GameConfig) -> GuiResult<()> {
    if !(2..=8).contains(&c.num_players) {
        return Err(GuiError::InvalidConfig(format!(
            "num_players {} out of range",
            c.num_players
        )));
    }
    if c.start_cards == 0 || c.start_cards > 13 {
        return Err(GuiError::InvalidConfig(format!(
            "start_cards {} out of range (1..=13)",
            c.start_cards
        )));
    }
    let total = c.num_players as usize * c.start_cards as usize;
    if total > NUM_CARDS as usize {
        return Err(GuiError::InvalidConfig(format!(
            "num_players × start_cards = {total} exceeds 52"
        )));
    }
    if c.human_seat >= c.num_players {
        return Err(GuiError::InvalidConfig(format!(
            "human_seat {} out of range",
            c.human_seat
        )));
    }
    if c.dealer >= c.num_players {
        return Err(GuiError::InvalidConfig(format!(
            "dealer {} out of range",
            c.dealer
        )));
    }
    if c.player_names.len() != c.num_players as usize {
        return Err(GuiError::InvalidConfig(format!(
            "player_names length {} != num_players {}",
            c.player_names.len(),
            c.num_players
        )));
    }
    Ok(())
}

/// Opponent legality from the GUI's public-knowledge perspective. We don't
/// know the opponent's hand, so any card not yet played and not in the
/// human's hand is potentially in theirs. The engine's strict
/// follow-suit mask isn't reachable without belief sampling — and the
/// user (who can see the table) is the source of truth for the opponent's
/// actual play. We surface the permissive mask and trust the click.
fn opponent_legal_mask(s: &BlobState, human_hand: u64) -> u64 {
    let all = (1u64 << NUM_CARDS) - 1;
    all & !s.played_this_round & !human_hand
}

fn mask_to_indices_u16(mask: u16) -> Vec<u8> {
    (0..16u8).filter(|i| (mask >> i) & 1 == 1).collect()
}

fn mask_to_indices_u64(mask: u64) -> Vec<u8> {
    (0..64u8).filter(|i| (mask >> i) & 1 == 1).collect()
}

pub(crate) fn hand_to_indices(mask: u64) -> Vec<u8> {
    (0..NUM_CARDS).filter(|i| (mask >> i) & 1 == 1).collect()
}

pub(crate) fn indices_to_hand(cards: &[u8]) -> GuiResult<u64> {
    let mut mask: u64 = 0;
    for &c in cards {
        if c >= NUM_CARDS {
            return Err(GuiError::InvalidConfig(format!(
                "card index {c} out of range (0..52)"
            )));
        }
        let bit = 1u64 << c;
        if mask & bit != 0 {
            return Err(GuiError::InvalidConfig(format!(
                "duplicate card index {c}"
            )));
        }
        mask |= bit;
    }
    Ok(mask)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::TrumpMode;
    use blob_engine::rule_bot_2::rule_bot_2_action;

    fn config() -> GameConfig {
        GameConfig {
            num_players: 5,
            start_cards: 7,
            human_seat: 1,
            dealer: 4,
            player_names: (0..5).map(|i| format!("P{i}")).collect(),
            trump_mode: TrumpMode::AutoRotate,
        }
    }

    /// Play one full round through the session as the GUI would: the
    /// human's hand entered, opponents' cards revealed as they are played.
    fn play_round(s: &mut GameSession, truth: &mut BlobState) {
        let human = s.human_seat;
        s.apply_event(GameEvent::SetHumanHand { cards: hand_to_indices(truth.hands[human as usize]) }).unwrap();
        while matches!(truth.phase(), EnginePhase::Bidding | EnginePhase::Playing) {
            let seat = truth.current_player;
            let a = rule_bot_2_action(truth);
            let ev = if truth.phase() == EnginePhase::Bidding {
                apply_bid(truth, a);
                GameEvent::Bid { seat, bid: a }
            } else {
                apply_play(truth, a);
                GameEvent::Play { seat, card: a }
            };
            s.apply_event(ev).unwrap();
        }
    }

    fn dealt(s: &GameSession, seed: u64) -> BlobState {
        let mut t = s.state;
        blob_engine::dealing::deal(&mut t, &mut Xoshiro256PlusPlus::seed_from_u64(seed));
        t
    }

    #[test]
    fn a_round_scores_like_the_engine_and_advances() {
        let mut s = GameSession::from_config(config()).unwrap();
        let mut truth = dealt(&s, 9);
        play_round(&mut s, &mut truth);
        assert_eq!(s.state.phase(), EnginePhase::Scoring);
        assert_eq!(s.state.tricks_won, truth.tricks_won);
        assert_eq!(s.state.bids, truth.bids);
        s.apply_event(GameEvent::AdvanceRound).unwrap();
        assert_eq!(s.state.phase(), EnginePhase::Bidding);
        assert_eq!(s.state.round_idx, 1);
        assert_eq!(s.state.hands, [0; MAX_PLAYERS]);
        assert_eq!(s.human_hand, 0);
    }

    #[test]
    fn undo_replays_to_the_previous_state() {
        let mut s = GameSession::from_config(config()).unwrap();
        s.trump_overrides[1] = Some(4);
        let mut truth = dealt(&s, 11);
        play_round(&mut s, &mut truth);
        s.apply_event(GameEvent::AdvanceRound).unwrap();
        let after_advance = (s.state, s.human_hand, s.bid_placed);
        assert_eq!(s.state.trump_suit, 4, "override applied on advance");

        // Undo every step back to the start, checking each against a
        // session that never took it.
        let log = s.event_log.clone();
        for keep in (0..log.len()).rev() {
            s.undo().unwrap();
            let mut fresh = GameSession::from_config(config()).unwrap();
            fresh.trump_overrides = s.trump_overrides.clone();
            for e in &log[..keep] {
                fresh.apply_event(e.clone()).unwrap();
            }
            assert_eq!(s.state, fresh.state, "after undoing to {keep} events");
            assert_eq!(s.human_hand, fresh.human_hand);
            assert_eq!(s.bid_placed, fresh.bid_placed);
            assert_eq!(s.event_log.len(), keep);
        }
        assert!(s.undo().is_err(), "nothing left to undo");
        assert_eq!(s.trump_overrides[1], Some(4), "overrides survive undo");

        // And forward again lands on the same state.
        for e in log {
            s.apply_event(e).unwrap();
        }
        assert_eq!((s.state, s.human_hand, s.bid_placed), after_advance);
    }

    #[test]
    fn a_saved_session_round_trips() {
        let mut s = GameSession::from_config(config()).unwrap();
        s.trump_overrides[1] = Some(3);
        let mut truth = dealt(&s, 17);
        play_round(&mut s, &mut truth);
        s.apply_event(GameEvent::AdvanceRound).unwrap();
        assert_eq!(s.state.trump_suit, 3, "override applied on advance");

        let json = serde_json::to_string(&s.to_persisted()).unwrap();
        let back = GameSession::from_persisted(serde_json::from_str(&json).unwrap()).unwrap();
        assert_eq!(serde_json::to_string(&back.to_persisted()).unwrap(), json);
        assert_eq!(back.state, s.state);
        assert_eq!(back.human_hand, s.human_hand);
        assert_eq!(back.bid_placed, s.bid_placed);
        assert_eq!(back.trump_overrides, s.trump_overrides);
        assert_eq!(back.event_log.len(), s.event_log.len());
        assert!(back.model.is_none(), "the model is not persisted");
        assert_eq!(
            serde_json::to_value(back.snapshot()).unwrap(),
            serde_json::to_value(s.snapshot()).unwrap(),
            "the frontend sees the same table"
        );

        // And the restored session keeps playing from where it stopped.
        let mut truth = dealt(&back, 23);
        let mut resumed = back;
        play_round(&mut resumed, &mut truth);
        assert_eq!(resumed.state.phase(), EnginePhase::Scoring);
    }

    #[test]
    fn a_tampered_session_file_is_rejected() {
        let mut s = GameSession::from_config(config()).unwrap();
        let mut truth = dealt(&s, 5);
        play_round(&mut s, &mut truth);
        let good = s.to_persisted();

        let mut too_many_players = good.clone();
        too_many_players.state.num_players = 9; // past the fixed-size arrays
        too_many_players.state.dealer = 9;
        too_many_players.state.current_player = 9;
        assert!(GameSession::from_persisted(too_many_players).is_err());

        let mut past_the_end = good.clone();
        past_the_end.state.round_idx = 200;
        assert!(GameSession::from_persisted(past_the_end).is_err());

        let mut seat_off_the_table = good.clone();
        seat_off_the_table.human_seat = 7; // five players
        assert!(GameSession::from_persisted(seat_off_the_table).is_err());

        let mut state_disagrees_with_config = good.clone();
        state_disagrees_with_config.state.start_cards = 13;
        assert!(GameSession::from_persisted(state_disagrees_with_config).is_err());

        let mut impossible_trick = good.clone();
        impossible_trick.state.trick_history[0].num_played = 9;
        assert!(GameSession::from_persisted(impossible_trick).is_err());

        assert!(GameSession::from_persisted(good).is_ok(), "the file we wrote is fine");
    }

    #[test]
    fn rejected_events_change_nothing() {
        let mut s = GameSession::from_config(config()).unwrap();
        let before = s.state;
        assert!(s.apply_event(GameEvent::Bid { seat: 3, bid: 0 }).is_err(), "out of turn");
        assert!(s.apply_event(GameEvent::Bid { seat: 0, bid: 20 }).is_err(), "bid out of range");
        assert!(s.apply_event(GameEvent::SetHumanHand { cards: vec![1, 2] }).is_err(), "wrong count");
        assert_eq!(s.state, before);
        assert!(s.event_log.is_empty());
    }
}
