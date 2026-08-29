import { flattenTrainingState, OBSERVATION_SCHEMA_VERSION } from "./features.js";

const ACTION_SPACES = Object.freeze({
	bucket7: [
		["coast", {}],
		["throttle", { up: true }],
		["throttle_left", { up: true, left: true }],
		["throttle_right", { up: true, right: true }],
		["brake", { down: true }],
		["brake_left", { down: true, left: true }],
		["brake_right", { down: true, right: true }]
	],
	bucket9: [
		["coast", {}],
		["throttle", { up: true }],
		["throttle_left", { up: true, left: true }],
		["throttle_right", { up: true, right: true }],
		["brake", { down: true }],
		["brake_left", { down: true, left: true }],
		["brake_right", { down: true, right: true }],
		["left", { left: true }],
		["right", { right: true }]
	]
});

function normalizeControls(controls = {}) {
	return {
		up: true === controls.up,
		right: true === controls.right,
		down: true === controls.down,
		left: true === controls.left
	};
}

async function loadOnnxRuntime() {
	if (globalThis.ort && globalThis.ort.InferenceSession) return globalThis.ort;
	return import("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.min.mjs");
}

export class OnnxPolicyRuntime {
	constructor(options = {}) {
		this.modelUrl = options.modelUrl || "/training/checkpoints/best-policy.onnx";
		this.actionSpaceName = options.actionSpace in ACTION_SPACES ? options.actionSpace : "bucket9";
		this.actionSpace = ACTION_SPACES[this.actionSpaceName];
		this.session = null;
		this.ort = null;
		this.observationSize = 0;
	}

	async load() {
		this.ort = await loadOnnxRuntime();
		this.session = await this.ort.InferenceSession.create(this.modelUrl, {
			executionProviders: ["wasm"],
			graphOptimizationLevel: "all"
		});
		return this;
	}

	async act(state) {
		if (!this.session || !this.ort) throw new Error("ONNX policy has not finished loading");
		const observation = flattenTrainingState(state);
		this.observationSize = observation.length;
		const inputName = this.session.inputNames[0] || "observation";
		const feeds = {
			[inputName]: new this.ort.Tensor("float32", Float32Array.from(observation), [1, observation.length])
		};
		const outputs = await this.session.run(feeds);
		const outputName = this.session.outputNames[0] || "logits";
		const logits = Array.from(outputs[outputName].data);
		if (logits.length !== this.actionSpace.length) {
			throw new Error(`Policy returned ${logits.length} actions for ${this.actionSpaceName}, expected ${this.actionSpace.length}`);
		}
		let actionIndex = 0;
		for (let index = 1; index < logits.length; index += 1) {
			if (logits[index] > logits[actionIndex]) actionIndex = index;
		}
		const [label, controls] = this.actionSpace[actionIndex];
		return {
			actionIndex,
			label,
			controls: normalizeControls(controls),
			logits,
			observationSize: observation.length,
			observationSchema: OBSERVATION_SCHEMA_VERSION
		};
	}
}

export async function createOnnxPolicyRuntime(options = {}) {
	const runtime = new OnnxPolicyRuntime(options);
	return runtime.load();
}
