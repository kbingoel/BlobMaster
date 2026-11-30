//! Gen-2 model loading and move suggestions for the GUI.
//!
//! A model is a directory (`policy.onnx`, `value.onnx`, `meta.json`;
//! gen-2.md §5.3, models/README.md). P alone is the default copilot: the
//! play model is past what our search improves on (models/README.md), and
//! P answers in about a millisecond. Search (P + V, `mcts_search`) is
//! optional, through `EngineSettings::mcts_simulations > 0`.
//!
//! The GUI never knows the opponents' cards: their hands in the session's
//! `BlobState` are empty. That is fine for everything here. P reads only
//! the seat to move's own cards, and `belief::sample_deals` (used by
//! search and by the value estimates below) deals the unseen cards from
//! the public state: the deck minus my hand minus the cards played,
//! consistent with the voids shown, weighted by the bids made.
//!
//! Values come from V on sampled deals: each legal move is applied on
//! every deal and V (or the exact score, if the round ends) gives every
//! seat's expected ŝ. They are shown in points: my expected points this
//! round, and the margin over the table's mean (`u_s · (10 + cards)`, the
//! quantity search maximizes; gen-2.md §5.1).
//!
//! Nothing in this module touches Tauri, so it can be tested directly.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use blob_engine::bench::{greedy_action, search_action};
use blob_engine::belief::{sample_deals, BidWeighting};
use blob_engine::bidding::{apply_bid, legal_bids};
use blob_engine::encoder::hand_card_indices;
use blob_engine::evaluator::{PolicyEvaluator, ValueEvaluator};
use blob_engine::mcts::{mcts_search, MctsConfig, SearchBudget};
use blob_engine::onnx::{OnnxPolicy, OnnxValue, POLICY_FILE, VALUE_FILE};
use blob_engine::playing::{apply_play, legal_plays};
use blob_engine::rule_bot_2::rule_bot_2_action;
use blob_engine::scoring::{normalized_scores, round_points, score_scale, utilities, DEFAULT_LAMBDA};
use blob_engine::state::{BlobState, GamePhase, MAX_PLAYERS};
use rand::Rng;
use serde::Deserialize;

use crate::types::{AiSuggestion, BidEval, CardEval, EngineSettings, GuiError, GuiResult, ModelInfo};

/// Most sampled deals the value estimates use, whatever the settings say.
const MAX_VALUE_DEALS: usize = 32;

/// A loaded model directory. V is optional: without it the GUI shows P's
/// policy only and search is off.
pub struct GuiModel {
    pub info: ModelInfo,
    pub policy: OnnxPolicy,
    pub value: Option<OnnxValue>,
}

impl std::fmt::Debug for GuiModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GuiModel").field("info", &self.info).finish_non_exhaustive()
    }
}

/// The subset of `meta.json` the GUI shows.
#[derive(Debug, Default, Deserialize)]
struct ModelMeta {
    layout_id: Option<String>,
    learner_step: Option<u64>,
}

/// The model directory `path` names: the directory itself, or the
/// directory holding a picked `.onnx` file.
pub fn resolve_model_dir(path: &Path) -> Option<PathBuf> {
    let dir = if path.is_file() { path.parent()?.to_path_buf() } else { path.to_path_buf() };
    dir.join(POLICY_FILE).is_file().then_some(dir)
}

/// Display name of a model directory. Run directories end in `.../model`
/// (`checkpoints/<run>/model`, `checkpoints/<run>/models/step-N/model`),
/// so for those the parent's name says more.
fn display_name(dir: &Path) -> String {
    let name = |p: &Path| p.file_name().and_then(|s| s.to_str()).unwrap_or_default().to_string();
    if name(dir) == "model" {
        if let Some(parent) = dir.parent() {
            let step = name(parent);
            if step.starts_with("step-") {
                if let Some(run) = parent.parent().and_then(Path::parent) {
                    return format!("{}/{step}", name(run));
                }
            }
            return step;
        }
    }
    name(dir)
}

fn modified_unix_secs(meta: &std::fs::Metadata) -> Option<u64> {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
}

/// Describe the model directory at (or holding) `path`, without loading
/// it. `None` if there is no `policy.onnx` there.
pub fn model_info(path: &Path) -> Option<ModelInfo> {
    let dir = resolve_model_dir(path)?;
    let policy_meta = std::fs::metadata(dir.join(POLICY_FILE)).ok()?;
    let value_meta = std::fs::metadata(dir.join(VALUE_FILE)).ok();
    let meta: ModelMeta = std::fs::read_to_string(dir.join("meta.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    Some(ModelInfo {
        file_name: display_name(&dir),
        size_bytes: policy_meta.len() + value_meta.as_ref().map_or(0, |m| m.len()),
        modified_unix_secs: modified_unix_secs(&policy_meta),
        has_value: value_meta.is_some(),
        layout_id: meta.layout_id,
        learner_step: meta.learner_step,
        path: dir,
    })
}

/// Load the model directory at (or holding) `path`. Both networks check
/// the encoder layout they were exported with (`OnnxPolicy` / `OnnxValue`
/// refuse any other), so a model from another layout fails here, loudly.
pub fn load_model(path: &Path) -> GuiResult<GuiModel> {
    let info = model_info(path).ok_or_else(|| {
        GuiError::ModelLoadFailed(format!(
            "{} is not a model directory (no {POLICY_FILE}); gen-1 single-file models no longer load",
            path.display()
        ))
    })?;
    let policy = OnnxPolicy::from_dir(&info.path)
        .map_err(|e| GuiError::ModelLoadFailed(format!("{POLICY_FILE}: {e}")))?;
    let value = if info.has_value {
        Some(
            OnnxValue::from_dir(&info.path)
                .map_err(|e| GuiError::ModelLoadFailed(format!("{VALUE_FILE}: {e}")))?,
        )
    } else {
        None
    };
    Ok(GuiModel { info, policy, value })
}

/// Every model directory under `root`, at most `depth` levels down.
/// Replay and bench directories are skipped (they hold thousands of files
/// in a run directory and never a model).
pub fn find_models(root: &Path, depth: u32, out: &mut Vec<ModelInfo>) {
    if let Some(info) = model_info(root) {
        out.push(info);
        return;
    }
    if depth == 0 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(root) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        let skip = matches!(
            path.file_name().and_then(|s| s.to_str()),
            Some("replay" | "replay-v" | "replay-pi" | "bench" | "plots" | "checkpoint")
        );
        if path.is_dir() && !skip {
            find_models(&path, depth - 1, out);
        }
    }
}

// ---- suggestions ---------------------------------------------------------

/// One legal action of the decision, with everything shown for it.
struct ActionEval {
    action: u8,
    policy: f32,
    visits: u32,
    margin: Option<f32>,
    expected_points: Option<f32>,
}

/// `p^(1/T)` renormalized over the entries; T ≤ 0.01 is a one-hot on the
/// largest (ties to the first). Changes only what is displayed.
fn apply_temperature(p: &mut [f32], t: f32) {
    if (t - 1.0).abs() < 1e-6 {
        return;
    }
    if t <= 0.01 {
        let best = p
            .iter()
            .enumerate()
            .fold(None, |best: Option<(usize, f32)>, (i, &v)| match best {
                Some((_, b)) if v <= b => best,
                _ => Some((i, v)),
            })
            .map(|(i, _)| i);
        for (i, v) in p.iter_mut().enumerate() {
            *v = if Some(i) == best { 1.0 } else { 0.0 };
        }
        return;
    }
    let mut sum = 0.0;
    for v in p.iter_mut() {
        *v = if *v > 0.0 { v.powf(1.0 / t) } else { 0.0 };
        sum += *v;
    }
    if sum > 0.0 {
        for v in p.iter_mut() {
            *v /= sum;
        }
    }
}

/// The legal actions of `state`, in the policy's index order: bids 0..14,
/// or hand cards in `hand_card_indices` order. Returns (action, index).
fn legal_actions(state: &BlobState) -> Vec<(u8, usize)> {
    match state.phase() {
        GamePhase::Bidding => {
            let mask = legal_bids(state);
            (0..=state.cards_dealt).filter(|b| (mask >> b) & 1 == 1).map(|b| (b, b as usize)).collect()
        }
        GamePhase::Playing => {
            let mask = legal_plays(state);
            hand_card_indices(state, state.current_player)
                .into_iter()
                .enumerate()
                .filter(|(_, c)| (mask >> c) & 1 == 1)
                .map(|(i, c)| (c, i))
                .collect()
        }
        _ => Vec::new(),
    }
}

fn apply_action(state: &mut BlobState, action: u8) {
    match state.phase() {
        GamePhase::Bidding => apply_bid(state, action),
        GamePhase::Playing => apply_play(state, action),
        _ => unreachable!("no action in a finished round"),
    }
}

/// Every seat's ŝ for each state: exact for a finished round, V otherwise.
fn s_hats(states: &[BlobState], value: &OnnxValue) -> Vec<[f32; MAX_PLAYERS]> {
    let open: Vec<&BlobState> = states
        .iter()
        .filter(|s| matches!(s.phase(), GamePhase::Bidding | GamePhase::Playing))
        .collect();
    let mut v = value.values_batch(&open).into_iter();
    states
        .iter()
        .map(|s| match s.phase() {
            GamePhase::Bidding | GamePhase::Playing => v.next().expect("one value per open state"),
            _ => normalized_scores(&round_points(s), s.cards_dealt),
        })
        .collect()
}

/// My expected points and my margin over the table's mean, in points, for
/// the state now and after each of `actions`, averaged over `deals`.
/// Returns (now, per action), each `(expected points, margin)`.
fn value_estimates(
    state: &BlobState,
    actions: &[(u8, usize)],
    deals: &[BlobState],
    value: &OnnxValue,
) -> ((f32, f32), Vec<(f32, f32)>) {
    let me = state.current_player as usize;
    let np = state.num_players;
    let scale = score_scale(state.cards_dealt);
    let mean = |hats: &[[f32; MAX_PLAYERS]]| {
        let n = hats.len().max(1) as f32;
        let (mut pts, mut margin) = (0.0, 0.0);
        for h in hats {
            pts += h[me];
            margin += utilities(h, np, DEFAULT_LAMBDA)[me];
        }
        (pts / n * scale, margin / n * scale)
    };

    // One batch: the deals as they are, then each action on every deal.
    let mut states: Vec<BlobState> = deals.to_vec();
    for &(a, _) in actions {
        for d in deals {
            let mut s = *d;
            apply_action(&mut s, a);
            states.push(s);
        }
    }
    let hats = s_hats(&states, value);
    let now = mean(&hats[..deals.len()]);
    let per_action = hats[deals.len()..].chunks(deals.len().max(1)).map(mean).collect();
    (now, per_action)
}

/// A suggestion for `state.current_player`, the human. The caller checks
/// the phase and the turn.
pub fn suggest<R: Rng>(
    state: &BlobState,
    model: Option<&GuiModel>,
    settings: &EngineSettings,
    rng: &mut R,
) -> GuiResult<AiSuggestion> {
    let phase = state.phase();
    if !matches!(phase, GamePhase::Bidding | GamePhase::Playing) {
        return Err(GuiError::WrongPhase(format!("no suggestion in phase {phase:?}")));
    }
    let actions = legal_actions(state);
    if actions.is_empty() {
        return Err(GuiError::IllegalAction("no legal action (is your hand entered?)".into()));
    }

    let mut evals: Vec<ActionEval>;
    let recommended: u8;
    let mut value_estimate = None;
    let mut sims_completed = 0;
    let source: String;

    match model {
        None => {
            // No model: rule bot 2's move (it reads only my own cards).
            recommended = rule_bot_2_action(state);
            evals = actions
                .iter()
                .map(|&(a, _)| ActionEval {
                    action: a,
                    policy: if a == recommended { 1.0 } else { 0.0 },
                    visits: 0,
                    margin: None,
                    expected_points: None,
                })
                .collect();
            source = "rule bot 2 (no model loaded)".into();
        }
        Some(m) => {
            let raw = m.policy.policy(state);
            let mut shown: Vec<f32> = actions.iter().map(|&(_, i)| raw.get(i).copied().unwrap_or(0.0)).collect();
            apply_temperature(&mut shown, settings.temperature);
            evals = actions
                .iter()
                .zip(&shown)
                .map(|(&(a, _), &p)| ActionEval { action: a, policy: p, visits: 0, margin: None, expected_points: None })
                .collect();

            let deals_n = (settings.determinization_samples.max(1) as usize).min(MAX_VALUE_DEALS);
            let search = settings.mcts_simulations > 0 && m.value.is_some() && actions.len() > 1;
            if let (true, Some(v)) = (search, m.value.as_ref()) {
                let cfg = MctsConfig {
                    play_budget: SearchBudget::new(deals_n as u32, settings.mcts_simulations),
                    ..MctsConfig::default()
                };
                let r = mcts_search(state, &m.policy, v, &cfg, rng, 0);
                recommended = search_action(state, &r);
                sims_completed = r.total_visits;
                let scale = score_scale(state.cards_dealt);
                for (e, &(_, i)) in evals.iter_mut().zip(&actions) {
                    let share = r.policy_target.get(i).copied().unwrap_or(0.0);
                    e.visits = (share * r.total_visits as f32).round() as u32;
                    e.margin = r.action_values.get(i).map(|q| q * scale);
                }
                let budget = if phase == GamePhase::Bidding { cfg.bid_budget } else { cfg.play_budget };
                source = format!("search {budget}");
            } else {
                recommended = greedy_action(state, &raw);
                source = "network (P alone)".into();
            }

            if let Some(v) = m.value.as_ref() {
                let me = state.current_player;
                let deals = sample_deals(state, me, &m.policy, deals_n, BidWeighting::default(), rng);
                let (now, per) = value_estimates(state, &actions, &deals, v);
                value_estimate = Some(now.0);
                for (e, (pts, margin)) in evals.iter_mut().zip(per) {
                    e.expected_points = Some(pts);
                    // Search's own values win when it ran.
                    e.margin.get_or_insert(margin);
                }
            }
        }
    }

    Ok(match phase {
        GamePhase::Bidding => {
            let mut policy = vec![0.0; state.cards_dealt as usize + 1];
            for e in &evals {
                policy[e.action as usize] = e.policy;
            }
            AiSuggestion::Bidding {
                policy,
                per_bid: evals
                    .iter()
                    .map(|e| BidEval {
                        bid: e.action,
                        policy: e.policy,
                        mcts_visits: e.visits,
                        margin: e.margin,
                        expected_points: e.expected_points,
                    })
                    .collect(),
                recommended_bid: recommended,
                value_estimate,
                sims_completed,
                source,
            }
        }
        _ => {
            let mut per_card: Vec<CardEval> = evals
                .iter()
                .map(|e| CardEval {
                    card: e.action,
                    policy: e.policy,
                    mcts_visits: e.visits,
                    margin: e.margin,
                    expected_points: e.expected_points,
                })
                .collect();
            per_card.sort_by_key(|e| e.card);
            AiSuggestion::Playing { per_card, recommended_card: recommended, value_estimate, sims_completed, source }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use blob_engine::game::new_game;
    use rand::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;

    /// The repo's play model, if present.
    fn play_model() -> Option<GuiModel> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/gen2-2026-10-09");
        dir.is_dir().then(|| load_model(&dir).expect("play model loads"))
    }

    /// A 5-player, 7-card game state as the GUI holds it: the human's hand
    /// entered, every other hand empty.
    fn gui_state(human: u8) -> BlobState {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
        let mut s = new_game(5, 7).unwrap();
        blob_engine::dealing::start_round(&mut s, &mut rng);
        for p in 0..5 {
            if p != human as usize {
                s.hands[p] = 0;
            }
        }
        s
    }

    #[test]
    fn temperature_reshapes_and_one_hots() {
        let mut p = vec![0.2, 0.8];
        apply_temperature(&mut p, 0.5);
        assert!((p[0] - 0.04 / 0.68).abs() < 1e-5);
        let mut q = vec![0.3, 0.3, 0.4];
        apply_temperature(&mut q, 0.0);
        assert_eq!(q, vec![0.0, 0.0, 1.0]);
    }

    #[test]
    fn display_names_of_run_directories() {
        assert_eq!(display_name(Path::new("models/gen2-2026-10-09")), "gen2-2026-10-09");
        assert_eq!(display_name(Path::new("checkpoints/pi-a/model")), "pi-a");
        assert_eq!(display_name(Path::new("checkpoints/pi-a/models/step-000400/model")), "pi-a/step-000400");
    }

    #[test]
    fn no_model_falls_back_to_rule_bot_2() {
        let s = gui_state(1);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(2);
        let r = suggest(&s, None, &EngineSettings::default(), &mut rng).unwrap();
        let AiSuggestion::Bidding { recommended_bid, per_bid, value_estimate, .. } = r else { panic!() };
        assert!((legal_bids(&s) >> recommended_bid) & 1 == 1);
        assert!(per_bid.iter().any(|b| b.bid == recommended_bid && b.policy == 1.0));
        assert!(value_estimate.is_none());
    }

    /// The whole round through the GUI's view, with the real model: P alone
    /// for the human's decisions and values from V on sampled deals; the
    /// opponents' cards are revealed only as they are played. Runs in the
    /// debug profile, so the engine's debug assertions see the empty hands.
    #[test]
    fn play_model_suggests_through_a_round_with_hidden_hands() {
        let Some(model) = play_model() else { return };
        let human = 1u8;
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(3);
        let mut truth = new_game(5, 7).unwrap();
        blob_engine::dealing::start_round(&mut truth, &mut rng);
        let mut gui = truth;
        for p in 0..5 {
            if p != human as usize {
                gui.hands[p] = 0;
            }
        }
        let settings = EngineSettings::default();
        while matches!(truth.phase(), GamePhase::Bidding | GamePhase::Playing) {
            let seat = truth.current_player;
            let action = if seat == human {
                let r = suggest(&gui, Some(&model), &settings, &mut rng).unwrap();
                let (rec, pts) = match &r {
                    AiSuggestion::Bidding { recommended_bid, value_estimate, per_bid, .. } => {
                        assert!(per_bid.iter().all(|b| b.expected_points.is_some() && b.margin.is_some()));
                        (*recommended_bid, *value_estimate)
                    }
                    AiSuggestion::Playing { recommended_card, value_estimate, per_card, .. } => {
                        assert!((per_card.iter().map(|c| c.policy).sum::<f32>() - 1.0).abs() < 1e-3);
                        (*recommended_card, *value_estimate)
                    }
                };
                let pts = pts.unwrap();
                assert!((0.0..=17.0).contains(&pts), "expected points {pts}");
                rec
            } else {
                rule_bot_2_action(&truth)
            };
            // Mirror the GUI: an opponent's card is put in its empty hand
            // just before it is played (`record_card_played`).
            if truth.phase() == GamePhase::Playing && seat != human {
                gui.hands[seat as usize] = 1u64 << action;
            }
            apply_action(&mut truth, action);
            apply_action(&mut gui, action);
        }
    }

    #[test]
    fn play_model_search_runs_on_hidden_hands() {
        let Some(model) = play_model() else { return };
        let s = gui_state(1);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(4);
        let settings = EngineSettings { mcts_simulations: 10, determinization_samples: 2, ..EngineSettings::default() };
        let r = suggest(&s, Some(&model), &settings, &mut rng).unwrap();
        let AiSuggestion::Bidding { sims_completed, source, .. } = r else { panic!() };
        assert!(sims_completed > 0, "{source}");
        assert!(source.starts_with("search"));
    }
}
