const dashboardState = {
	status: null,
	connection: "connecting",
	focus: "all",
	dashboardUrl: null,
	layers: {
		heat: true,
		best: true,
		live: true
	}
};

const summaryGrid = document.getElementById("summaryGrid");
const workersGrid = document.getElementById("workersGrid");
const workersHint = document.getElementById("workersHint");
const connectionState = document.getElementById("connectionState");
const dashboardTarget = document.getElementById("dashboardTarget");
const wsLabel = document.getElementById("wsLabel");
const focusAllButton = document.getElementById("focusAll");
const focusBestButton = document.getElementById("focusBest");
const returnsChart = document.getElementById("returnsChart");
const lapChart = document.getElementById("lapChart");
const lapChartTitle = document.getElementById("lapChartTitle");
const lapChartNote = document.getElementById("lapChartNote");
const lossChart = document.getElementById("lossChart");
const entropyChart = document.getElementById("entropyChart");
const trackMap = document.getElementById("trackMap");
const mapStatus = document.getElementById("mapStatus");
const toggleHeatButton = document.getElementById("toggleHeat");
const toggleBestButton = document.getElementById("toggleBest");
const toggleLiveButton = document.getElementById("toggleLive");

function formatProgressSource(source) {
	return {
		"checkpoint-exploration": "Exploring 3D",
		"learned-checkpoint-leg": "Learned leg",
		"learned-3d-route": "Learned full route",
		"configured-3d-route": "Saved route"
	}[source] || "Exploring 3D";
}

const summaryFields = [
	["Track", status => status.trackName || "Track"],
	["Observation", status => {
		if ("vision" === status.observationMode || "hybrid" === status.observationMode) {
			const mode = "hybrid" === status.observationMode ? "Vision + speed" : "Vision only";
			return `${mode} · ${status.visionWidth || "?"}×${status.visionHeight || "?"}×${status.visionMemoryFrames || 1}`;
		}
		return "Inputs only";
	}],
	["Workers", status => `${status.connectedWorkers}/${status.targetWorkers}`],
	["Laps", status => `${status.finishedRuns || 0}`],
	["Best Lap", status => Number.isFinite(status.bestLapTime) ? `${Number(status.bestLapTime).toFixed(2)} s` : "-"],
	["Best CP", status => {
		const total = Math.max(Number(status.totalCheckpoints || 0), 0);
		const best = Math.max(Number(status.bestCheckpoint || 0), 0);
		return total > 0 ? `${best}/${total}` : `${best}`;
	}],
	["Steps/s", status => Number(status.stepsPerSecond || 0).toFixed(1)],
	["Rollout", status => `${status.rolloutFill}/${status.rolloutTarget}`],
	["Updates", status => `${status.updates}`],
	["Policy", status => `v${Number(status.policyVersion || 0)}`],
	["Route Guide", status => formatProgressSource(status.progressSource)],
	["Best Return", status => Number(status.bestEpisodeReturn || 0).toFixed(2)],
	["Mean Return", status => Number(status.meanEpisodeReturn || 0).toFixed(2)],
	["Eval Return", status => Number.isFinite(status.evaluationMeanReturn) ? Number(status.evaluationMeanReturn).toFixed(2) : "-"],
	["Approx KL", status => Number(status.approxKl || 0).toFixed(4)],
	["Time Scale", status => `${Number(status.timeScale || 1).toFixed(2)}x`]
];

function getSocketUrl() {
	const url = new URL(window.location.href);
	const explicit = url.searchParams.get("ws");
	if (explicit) return explicit;
	const protocol = "https:" === window.location.protocol ? "wss:" : "ws:";
	const port = window.location.port ? String(Math.max(Number(window.location.port) - 1, 1)) : "8765";
	return `${protocol}//${window.location.hostname}:${port}`;
}

function getInitialFocus() {
	try {
		const url = new URL(window.location.href);
		return "best" === url.searchParams.get("focus") ? "best" : "all";
	} catch (error) {
		return "all";
	}
}

function formatResetReason(reason) {
	return "string" == typeof reason && reason.length > 0 ? reason : "-";
}

function runningMinimum(values) {
	let best = Infinity;
	return values.map((value => {
		best = Math.min(best, value);
		return best;
	}));
}

function setConnectionState(state, label) {
	dashboardState.connection = state;
	connectionState.textContent = label;
	connectionState.className = "state-" + ("connected" === state ? "connected" : "error" === state ? "error" : "muted");
}

function drawLineChart(canvas, series, options = {}) {
	const width = canvas.clientWidth;
	const height = canvas.clientHeight;
	const pixelRatio = window.devicePixelRatio || 1;
	canvas.width = Math.max(1, Math.floor(width * pixelRatio));
	canvas.height = Math.max(1, Math.floor(height * pixelRatio));
	const ctx = canvas.getContext("2d");
	ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
	ctx.clearRect(0, 0, width, height);

	const allValues = series.flatMap(item => item.values).filter(Number.isFinite);
	if (allValues.length === 0) {
		ctx.fillStyle = "rgba(243, 247, 251, 0.56)";
		ctx.font = '16px "Avenir Next", sans-serif';
		ctx.fillText("Waiting for data", 18, height / 2);
		return;
	}

	const minValue = Number.isFinite(options.min) ? options.min : Math.min(...allValues);
	const maxValue = Number.isFinite(options.max) ? options.max : Math.max(...allValues);
	const span = Math.max(maxValue - minValue, 1e-6);
	const padding = { top: 14, right: 16, bottom: 22, left: 16 };
	const chartWidth = Math.max(width - padding.left - padding.right, 1);
	const chartHeight = Math.max(height - padding.top - padding.bottom, 1);

	ctx.strokeStyle = "rgba(255, 255, 255, 0.08)";
	ctx.lineWidth = 1;
	for (let row = 0; row < 4; row += 1) {
		const y = padding.top + chartHeight * row / 3;
		ctx.beginPath();
		ctx.moveTo(padding.left, y);
		ctx.lineTo(width - padding.right, y);
		ctx.stroke();
	}

	ctx.fillStyle = "rgba(243, 247, 251, 0.56)";
	ctx.font = '12px "Avenir Next", sans-serif';
	ctx.fillText(maxValue.toFixed(2), padding.left, 12);
	ctx.fillText(minValue.toFixed(2), padding.left, height - 6);

	for (const item of series) {
		const values = item.values.filter(Number.isFinite);
		if (values.length === 0) continue;
		ctx.strokeStyle = item.color;
		ctx.lineWidth = 2;
		ctx.beginPath();
		values.forEach((value, index) => {
			const x = padding.left + chartWidth * (values.length <= 1 ? 0.5 : index / (values.length - 1));
			const y = padding.top + chartHeight * (1 - (value - minValue) / span);
			0 === index ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
		});
		ctx.stroke();
	}
}

function renderSummary(status) {
	summaryGrid.innerHTML = "";
	summaryFields.forEach(([label, resolver]) => {
		const card = document.createElement("article");
		card.className = "summary-card";
		const title = document.createElement("p");
		title.textContent = label;
		const value = document.createElement("strong");
		value.textContent = resolver(status);
		card.appendChild(title);
		card.appendChild(value);
		summaryGrid.appendChild(card);
	});
}

function renderWorkers(status) {
	const workers = Array.isArray(status.workers) ? [...status.workers] : [];
	const bestWorkerId = status.bestWorkerId;
	const missingWorkers = Math.max(Number(status.targetWorkers || 0) - workers.length, 0);
	workersHint.textContent = workers.length > 0 ? `${workers.length} worker${1 === workers.length ? "" : "s"} connected${missingWorkers > 0 ? `, ${missingWorkers} missing` : ""}` : "Waiting for workers";
	workersGrid.innerHTML = "";

	if ("best" === dashboardState.focus && bestWorkerId) {
		const match = workers.find(worker => worker.workerId === bestWorkerId);
		match && workers.splice(0, workers.length, match);
	}

	if (0 === workers.length) return;

	workers.forEach(worker => {
		const card = document.createElement("article");
		card.className = "worker-card" + (worker.workerId === bestWorkerId ? " best" : "");
		const head = document.createElement("div");
		head.className = "worker-head";
		const title = document.createElement("h3");
		title.textContent = worker.workerId;
		const badge = document.createElement("p");
		badge.textContent = worker.workerId === bestWorkerId ? "Best" : `Ep ${worker.episode}`;
		head.appendChild(title);
		head.appendChild(badge);
		card.appendChild(head);

		[
			["Action", worker.action],
			["Checkpoint", `${worker.checkpointIndex}/${worker.totalCheckpoints}`],
			["Route Guide", formatProgressSource(worker.progressSource)],
			["Episode Return", Number(worker.episodeReturn || 0).toFixed(2)],
			["Best Return", Number(worker.bestReturn || 0).toFixed(2)],
			["Run Time", `${Number(worker.timeSeconds || 0).toFixed(1)} s`],
			["Reset", formatResetReason(worker.lastResetReason)]
		].forEach(([label, value]) => {
			const row = document.createElement("div");
			row.className = "worker-row";
			const left = document.createElement("span");
			left.textContent = label;
			const right = document.createElement("strong");
			right.textContent = value;
			row.appendChild(left);
			row.appendChild(right);
			card.appendChild(row);
		});

		workersGrid.appendChild(card);
	});
}

function renderCharts(status) {
	drawLineChart(returnsChart, [
		{ values: status.episodeHistory || [], color: "#8ce0b6" },
		{ values: status.bestHistory || [], color: "#ffcc72" },
		{ values: status.meanHistory || [], color: "#76b8ff" }
	]);

	const lapTimes = Array.isArray(status.lapTimeHistory) ? status.lapTimeHistory.filter(Number.isFinite) : [];
	if (lapTimes.length > 0) {
		lapChartTitle.textContent = "Lap Times";
		lapChartNote.textContent = `${lapTimes.length} finished run${1 === lapTimes.length ? "" : "s"} | lower is better`;
		drawLineChart(lapChart, [
			{ values: lapTimes, color: "#ffcc72" },
			{ values: runningMinimum(lapTimes), color: "#8ce0b6" }
		], {
			min: 0
		});
	} else {
		const checkpoints = Array.isArray(status.checkpointHistory) ? status.checkpointHistory.filter(Number.isFinite) : [];
		const totalCheckpoints = Math.max(Number(status.totalCheckpoints || 0), 0);
		lapChartTitle.textContent = "Checkpoint Reach";
		lapChartNote.textContent = totalCheckpoints > 0 ? `Episode checkpoint counts until first finish (${totalCheckpoints} total)` : "Episode checkpoint counts until first finish";
		drawLineChart(lapChart, [
			{ values: checkpoints, color: "#76b8ff" }
		], {
			min: 0,
			max: totalCheckpoints > 0 ? totalCheckpoints : void 0
		});
	}

	drawLineChart(lossChart, [
		{ values: status.policyLossHistory || [], color: "#8ce0b6" },
		{ values: status.valueLossHistory || [], color: "#ff9d9d" }
	]);

	drawLineChart(entropyChart, [
		{ values: status.entropyHistory || [], color: "#76b8ff" }
	]);
}

function detectorCenter(detector) {
	return detector && "object" === typeof detector && detector.center && "object" === typeof detector.center ? detector.center : null;
}

function drawTrackMap(status) {
	const width = Math.max(trackMap.clientWidth, 1);
	const height = Math.max(trackMap.clientHeight, 1);
	const pixelRatio = window.devicePixelRatio || 1;
	trackMap.width = Math.floor(width * pixelRatio);
	trackMap.height = Math.floor(height * pixelRatio);
	const context = trackMap.getContext("2d");
	context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
	context.clearRect(0, 0, width, height);

	const spatial = status.spatial && "object" === typeof status.spatial ? status.spatial : null;
	const bounds = spatial && spatial.bounds;
	if (!bounds || ![bounds.minX, bounds.maxX, bounds.minZ, bounds.maxZ].every(Number.isFinite)) {
		mapStatus.textContent = "Waiting for trajectory data";
		context.fillStyle = "rgba(243, 247, 251, 0.56)";
		context.font = '18px "Avenir Next", sans-serif';
		context.fillText("The map appears after the first worker state arrives", 24, height / 2);
		return;
	}

	const padding = 28;
	const spanX = Math.max(bounds.maxX - bounds.minX, 1);
	const spanZ = Math.max(bounds.maxZ - bounds.minZ, 1);
	const scale = Math.min((width - 2 * padding) / spanX, (height - 2 * padding) / spanZ);
	const contentWidth = spanX * scale;
	const contentHeight = spanZ * scale;
	const offsetX = (width - contentWidth) / 2;
	const offsetY = (height - contentHeight) / 2;
	const project = point => ({
		x: offsetX + (Number(point.x) - bounds.minX) * scale,
		y: offsetY + (bounds.maxZ - Number(point.z)) * scale
	});

	context.fillStyle = "rgba(11, 15, 31, 0.72)";
	context.fillRect(offsetX, offsetY, contentWidth, contentHeight);
	context.strokeStyle = "rgba(255, 255, 255, 0.07)";
	context.lineWidth = 1;
	for (let index = 1; index < 8; index += 1) {
		const x = offsetX + contentWidth * index / 8;
		const y = offsetY + contentHeight * index / 8;
		context.beginPath();
		context.moveTo(x, offsetY);
		context.lineTo(x, offsetY + contentHeight);
		context.stroke();
		context.beginPath();
		context.moveTo(offsetX, y);
		context.lineTo(offsetX + contentWidth, y);
		context.stroke();
	}

	const heatmap = spatial.heatmap || {};
	const heatSize = Number(heatmap.size) || 0;
	const heatCells = Array.isArray(heatmap.cells) ? heatmap.cells : [];
	const heatMax = Math.max(Number(heatmap.max) || 0, 1);
	if (dashboardState.layers.heat && heatSize > 0 && heatCells.length >= heatSize * heatSize) {
		const cellWidth = contentWidth / heatSize;
		const cellHeight = contentHeight / heatSize;
		for (let row = 0; row < heatSize; row += 1) {
			for (let column = 0; column < heatSize; column += 1) {
				const count = Number(heatCells[row * heatSize + column]) || 0;
				if (count <= 0) continue;
				const intensity = Math.log1p(count) / Math.log1p(heatMax);
				const hue = 205 - 155 * intensity;
				context.fillStyle = `hsla(${hue}, 96%, ${48 + 14 * intensity}%, ${0.1 + 0.62 * intensity})`;
				context.fillRect(
					offsetX + column * cellWidth,
					offsetY + contentHeight - (row + 1) * cellHeight,
					cellWidth + 0.6,
					cellHeight + 0.6
				);
			}
		}
	}

	const drawLine = (points, color, lineWidth, alpha = 1) => {
		if (!Array.isArray(points) || points.length < 2) return;
		context.save();
		context.globalAlpha = alpha;
		context.strokeStyle = color;
		context.lineWidth = lineWidth;
		context.lineJoin = "round";
		context.lineCap = "round";
		context.beginPath();
		points.forEach((point, index) => {
			const projected = project(point);
			0 === index ? context.moveTo(projected.x, projected.y) : context.lineTo(projected.x, projected.y);
		});
		context.stroke();
		context.restore();
	};

	const bestLines = Array.isArray(spatial.bestLines) ? spatial.bestLines : [];
	const routeGuidance = Array.isArray(spatial.routeGuidance) ? spatial.routeGuidance : [];
	if (dashboardState.layers.best) {
		context.setLineDash([10, 6]);
		routeGuidance.forEach(reference => drawLine(reference.points, "#8ce0b6", 3, 0.86));
		context.setLineDash([]);
	}
	if (dashboardState.layers.best) {
		[...bestLines].reverse().forEach((line, reverseIndex) => {
			const rank = bestLines.length - reverseIndex - 1;
			drawLine(line.points, 0 === rank ? "#ffdf7d" : "#ff9f68", 0 === rank ? 4.5 : 2.2, 0 === rank ? 0.96 : 0.38);
		});
	}

	const liveLines = Array.isArray(spatial.liveTrajectories) ? spatial.liveTrajectories : [];
	if (dashboardState.layers.live) {
		liveLines.forEach(line => {
			if ("best" === dashboardState.focus && status.bestWorkerId && line.workerId !== status.bestWorkerId) return;
			drawLine(line.points, line.isBest ? "#f8f4dc" : "#7ebdff", line.isBest ? 3.6 : 2, line.isBest ? 1 : 0.62);
		});
	}

	const track = spatial.track && "object" === typeof spatial.track ? spatial.track : {};
	const checkpointGroups = Array.isArray(track.checkpoints) ? track.checkpoints : [];
	const finishDetectors = Array.isArray(track.finishDetectors) ? track.finishDetectors : [];
	const detectors = checkpointGroups.flatMap(group => Array.isArray(group) ? group : [group]).concat(finishDetectors);
	const routePoints = [];
	track.start && track.start.position && routePoints.push(track.start.position);
	checkpointGroups
		.flatMap(group => Array.isArray(group) ? group : [group])
		.filter(detector => detectorCenter(detector))
		.sort((left, right) => Number(left.checkpointOrder || 0) - Number(right.checkpointOrder || 0))
		.forEach(detector => routePoints.push(detector.center));
	finishDetectors.forEach(detector => detectorCenter(detector) && routePoints.push(detector.center));
	context.setLineDash([7, 7]);
	drawLine(routePoints, "rgba(226, 235, 255, 0.42)", 1.5, 1);
	context.setLineDash([]);
	detectors.forEach((detector, index) => {
		const center = detectorCenter(detector);
		if (!center) return;
		const point = project(center);
		const sizeX = Math.max(Math.abs(Number(detector.size && detector.size.x) || 0) * scale, 3);
		const sizeZ = Math.max(Math.abs(Number(detector.size && detector.size.z) || 0) * scale, 3);
		context.save();
		context.translate(point.x, point.y);
		context.rotate(-(Number(detector.rotation) || 0));
		context.strokeStyle = index >= detectors.length - finishDetectors.length ? "#7ef0a4" : "rgba(225, 235, 255, 0.56)";
		context.lineWidth = 1.5;
		context.strokeRect(-sizeX / 2, -sizeZ / 2, sizeX, sizeZ);
		context.restore();
	});

	const startPosition = track.start && track.start.position;
	if (startPosition && Number.isFinite(Number(startPosition.x)) && Number.isFinite(Number(startPosition.z))) {
		const point = project(startPosition);
		context.fillStyle = "#7ef0a4";
		context.beginPath();
		context.arc(point.x, point.y, 5, 0, Math.PI * 2);
		context.fill();
	}

	const visits = Array.isArray(heatCells) ? heatCells.reduce((sum, value) => sum + (Number(value) || 0), 0) : 0;
	mapStatus.textContent = `${visits.toLocaleString()} sampled positions · ${bestLines.length} ranked lines · ${routeGuidance.length} route guides · ${liveLines.length} live`;
}

function render() {
	const status = dashboardState.status;
	if (!status) return;
	const observation = "hybrid" === status.observationMode ? "vision + speed" : "vision" === status.observationMode ? "vision" : "inputs";
	dashboardTarget.textContent = `${status.trackName || "Track"} | ${observation} | ${status.actionSpace || "bucket9"} | ${Number(status.timeScale || 1).toFixed(2)}x`;
	renderSummary(status);
	drawTrackMap(status);
	renderCharts(status);
	renderWorkers(status);
}

function handleMessage(raw) {
	let message;
	try {
		message = JSON.parse(raw);
	} catch (error) {
		return;
	}
	if (!message || "object" != typeof message) return;
	if ("dashboard_hello" === message.type) {
		dashboardState.dashboardUrl = message.dashboardUrl || null;
	} else if ("dashboard_status" === message.type && message.status) {
		dashboardState.status = message.status;
		if (!dashboardState.focus || "best" !== dashboardState.focus && "all" !== dashboardState.focus) {
			dashboardState.focus = message.status.dashboardFocus || "all";
		}
		render();
	}
}

function connect() {
	const socketUrl = getSocketUrl();
	wsLabel.textContent = socketUrl;
	wsLabel.href = socketUrl;
	try {
		const socket = new WebSocket(socketUrl);
		socket.addEventListener("open", () => {
			setConnectionState("connected", "Connected");
			socket.send(JSON.stringify({ type: "dashboard_hello" }));
		});
		socket.addEventListener("message", event => {
			handleMessage(event.data);
		});
		socket.addEventListener("close", () => {
			setConnectionState("error", "Retrying");
			window.setTimeout(connect, 1200);
		});
		socket.addEventListener("error", () => {
			setConnectionState("error", "Socket Error");
		});
	} catch (error) {
		setConnectionState("error", "Connect Failed");
		window.setTimeout(connect, 1200);
	}
}

function setFocus(focus) {
	dashboardState.focus = focus;
	focusAllButton.classList.toggle("selected", "all" === focus);
	focusBestButton.classList.toggle("selected", "best" === focus);
	render();
}

focusAllButton.addEventListener("click", () => setFocus("all"));
focusBestButton.addEventListener("click", () => setFocus("best"));
function bindLayerToggle(button, layer) {
	button.addEventListener("click", () => {
		dashboardState.layers[layer] = !dashboardState.layers[layer];
		button.classList.toggle("selected", dashboardState.layers[layer]);
		render();
	});
}
bindLayerToggle(toggleHeatButton, "heat");
bindLayerToggle(toggleBestButton, "best");
bindLayerToggle(toggleLiveButton, "live");
window.addEventListener("resize", render);

setFocus(getInitialFocus());
connect();
