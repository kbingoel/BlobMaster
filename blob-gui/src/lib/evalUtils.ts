import type { CardEval, EvalDisplay } from '$lib/api';

/**
 * Cycle order for the `E` keyboard shortcut. `Off` is the last stop —
 * pressing `E` from `Off` returns to expected points.
 */
export const EVAL_CYCLE: EvalDisplay[] = ['expected-points', 'policy', 'mcts-visits', 'margin', 'off'];

export function cycleEvalDisplay(current: EvalDisplay): EvalDisplay {
	const i = EVAL_CYCLE.indexOf(current);
	return EVAL_CYCLE[(i + 1) % EVAL_CYCLE.length];
}

export function evalDisplayLabel(d: EvalDisplay): string {
	switch (d) {
		case 'expected-points':
			return 'exp. points';
		case 'policy':
			return 'policy';
		case 'mcts-visits':
			return 'visits';
		case 'margin':
			return 'margin';
		case 'off':
			return 'off';
	}
}

/** Points with one decimal; `—` when the model has no value net. */
export function fmtPoints(v: number | null, signed = false): string {
	if (v === null) return '—';
	return (signed && v >= 0 ? '+' : '') + v.toFixed(1);
}

/**
 * Renders the primary metric for an eval entry under the chosen display
 * mode. Returns `'—'` when the metric is unavailable (visits with search
 * off, values without a value net).
 */
export function primaryMetric(entry: CardEval, mode: EvalDisplay): string {
	switch (mode) {
		case 'expected-points':
			return fmtPoints(entry.expected_points);
		case 'policy':
			return `${Math.round(entry.policy * 100)}%`;
		case 'mcts-visits':
			return entry.mcts_visits > 0 ? `${entry.mcts_visits}` : '—';
		case 'margin':
			return fmtPoints(entry.margin, true);
		case 'off':
			return '';
	}
}

/**
 * Secondary metric — policy under the value modes, expected points under
 * policy. Prefixed with a glyph to disambiguate from the primary line.
 */
export function secondaryMetric(entry: CardEval, mode: EvalDisplay): string {
	switch (mode) {
		case 'expected-points':
			return `π ${Math.round(entry.policy * 100)}%`;
		case 'policy':
			return entry.expected_points === null ? '' : `${fmtPoints(entry.expected_points)} pts`;
		case 'mcts-visits':
			return `π ${Math.round(entry.policy * 100)}%`;
		case 'margin':
			return entry.mcts_visits > 0 ? `${entry.mcts_visits}n` : `π ${Math.round(entry.policy * 100)}%`;
		case 'off':
			return '';
	}
}

/**
 * Background tint for a hand card by its expected points within the legal
 * subset (P's probability when the model has no value net). Green→red:
 * best brightest green, worst brightest red, intermediate values blend.
 */
export function evalTint(entry: CardEval, all: CardEval[]): string {
	if (all.length <= 1) return 'transparent';
	const score = (e: CardEval) => e.expected_points ?? e.policy;
	const rates = all.map(score);
	const min = Math.min(...rates);
	const max = Math.max(...rates);
	if (max - min < 1e-4) return 'transparent';
	const t = (score(entry) - min) / (max - min); // 0 = worst, 1 = best
	// Red (#fecaca) → neutral (#fffbeb) → green (#bbf7d0).
	if (t < 0.5) {
		const u = t * 2;
		const r = Math.round(254 + (255 - 254) * u);
		const g = Math.round(202 + (251 - 202) * u);
		const b = Math.round(202 + (235 - 202) * u);
		return `rgb(${r}, ${g}, ${b})`;
	}
	const u = (t - 0.5) * 2;
	const r = Math.round(255 + (187 - 255) * u);
	const g = Math.round(251 + (247 - 251) * u);
	const b = Math.round(235 + (208 - 235) * u);
	return `rgb(${r}, ${g}, ${b})`;
}
