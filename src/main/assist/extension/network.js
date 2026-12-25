// The network in this browser: the exported readout (`export_onnx.py`) on onnxruntime-web, one thread, no GPU.
export const OUTPUT_NAMES = ['logp', 'win_prob', 'intent_p', 'intent_live', 'intent_cand', 'species_pi', 'slot_is_hyp', 'slot_species',
	'slot_pi', 'other_mass', 'seat_nums', 'seat_live', 'seat_revealed', 'move_p', 'item_p', 'nature_p', 'spread'];

/** `loadNetwork(ort module, .onnx bytes)` -> async (frame) => named arrays. */
export async function loadNetwork(ort, bytes) {
	const s = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'disabled' });
	const missing = OUTPUT_NAMES.filter((n) => !s.outputNames.includes(n));
	if (missing.length) throw new Error(`the downloaded model lacks ${missing.join(', ')}`);
	return async (frame) => {
		const r = await s.run({
			observation: new ort.Tensor('float32', frame.row, [1, frame.row.length]),
			action_mask: new ort.Tensor('float32', Float32Array.from(frame.mask), [1, frame.mask.length]),
		});
		return Object.fromEntries(OUTPUT_NAMES.map((n) => [n, r[n].data]));
	};
}
