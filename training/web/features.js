export const OBSERVATION_SCHEMA_VERSION = "polytrack-state-v2";

function clamp(value, minimum, maximum) {
	return Math.max(minimum, Math.min(maximum, Number(value) || 0));
}

function inverseQuaternion(quaternion = {}) {
	return {
		x: -(Number(quaternion.x) || 0),
		y: -(Number(quaternion.y) || 0),
		z: -(Number(quaternion.z) || 0),
		w: Number(quaternion.w) || 1
	};
}

function rotateVector(vector = {}, quaternion = {}) {
	const vx = Number(vector.x) || 0;
	const vy = Number(vector.y) || 0;
	const vz = Number(vector.z) || 0;
	const qx = Number(quaternion.x) || 0;
	const qy = Number(quaternion.y) || 0;
	const qz = Number(quaternion.z) || 0;
	const qw = Number(quaternion.w) || 1;
	const ix = qw * vx + qy * vz - qz * vy;
	const iy = qw * vy + qz * vx - qx * vz;
	const iz = qw * vz + qx * vy - qy * vx;
	const iw = -qx * vx - qy * vy - qz * vz;
	return {
		x: ix * qw + iw * -qx + iy * -qz - iz * -qy,
		y: iy * qw + iw * -qy + iz * -qx - ix * -qz,
		z: iz * qw + iw * -qz + ix * -qy - iy * -qx
	};
}

function averageDetectorCenter(detectors) {
	const centers = Array.isArray(detectors) ? detectors.map(detector => detector && detector.center).filter(Boolean) : [];
	if (0 === centers.length) return null;
	return {
		x: centers.reduce((sum, center) => sum + (Number(center.x) || 0), 0) / centers.length,
		y: centers.reduce((sum, center) => sum + (Number(center.y) || 0), 0) / centers.length,
		z: centers.reduce((sum, center) => sum + (Number(center.z) || 0), 0) / centers.length
	};
}

function localTarget(state, inverse) {
	const position = state.position || {};
	const target = averageDetectorCenter(state.nextCheckpointDetectors) || averageDetectorCenter(state.finishDetectors);
	if (!target) return { x: 0, y: 0, z: 0 };
	return rotateVector({
		x: (Number(target.x) || 0) - (Number(position.x) || 0),
		y: (Number(target.y) || 0) - (Number(position.y) || 0),
		z: (Number(target.z) || 0) - (Number(position.z) || 0)
	}, inverse);
}

function nearestDetector(state) {
	let detectors = Array.isArray(state.nextCheckpointDetectors) ? state.nextCheckpointDetectors : [];
	if (0 === detectors.length) detectors = Array.isArray(state.finishDetectors) ? state.finishDetectors : [];
	const position = state.position || {};
	return detectors.filter(detector => detector && detector.center).reduce((nearest, detector) => {
		const dx = (Number(detector.center.x) || 0) - (Number(position.x) || 0);
		const dz = (Number(detector.center.z) || 0) - (Number(position.z) || 0);
		const distanceSquared = dx * dx + dz * dz;
		return null === nearest || distanceSquared < nearest.distanceSquared ? { detector, distanceSquared } : nearest;
	}, null);
}

function laneFeatures(state) {
	const nearest = nearestDetector(state);
	if (!nearest) return [0, 0];
	const detector = nearest.detector;
	const center = detector.center || {};
	const size = detector.size || {};
	const position = state.position || {};
	const sizeX = Math.abs(Number(size.x) || 0);
	const sizeZ = Math.abs(Number(size.z) || 0);
	const widthUsesX = sizeX >= sizeZ;
	const halfWidth = Math.max((widthUsesX ? sizeX : sizeZ) * 0.5, 1);
	const laneOffset = (widthUsesX
		? (Number(position.x) || 0) - (Number(center.x) || 0)
		: (Number(position.z) || 0) - (Number(center.z) || 0)) / halfWidth;
	const forward = rotateVector({ x: 0, y: 0, z: 1 }, state.quaternion || {});
	const gateAlignment = Math.abs(widthUsesX ? forward.z : forward.x);
	return [laneOffset, clamp(gateAlignment, 0, 1)];
}

export function flattenTrainingState(state = {}) {
	const quaternion = state.quaternion || { x: 0, y: 0, z: 0, w: 1 };
	const inverse = inverseQuaternion(quaternion);
	const localVelocity = rotateVector(state.linearVelocity || {}, inverse);
	const target = localTarget(state, inverse);
	const sensors = Array.isArray(state.sensors) ? state.sensors : [];
	const sensorFeatures = sensors.map(sensor => clamp(Number.isFinite(sensor && sensor.normalizedDistance) ? sensor.normalizedDistance : 1, 0, 1)).reverse();
	const wheels = (Array.isArray(state.wheelState) ? state.wheelState.slice(0, 4) : []).map(wheel => wheel || {});
	while (wheels.length < 4) wheels.push({});
	const controls = state.controls && state.controls.applied || {};
	const checkpointDistance = Number.isFinite(state.distanceToCurrentCheckpoint) ? Number(state.distanceToCurrentCheckpoint) : 0;
	const finishDistance = Number.isFinite(state.distanceToFinish) ? Number(state.distanceToFinish) : 0;
	const [laneOffset, gateAlignment] = laneFeatures(state);
	const mirroredLaneOffset = -laneOffset;
	return sensorFeatures.concat([
		clamp((Number(state.speedKmh) || 0) / 300, -2, 2),
		clamp(-localVelocity.x / 120, -2, 2),
		clamp(localVelocity.y / 80, -2, 2),
		clamp(localVelocity.z / 120, -2, 2),
		clamp(-target.x / 160, -2, 2),
		clamp(target.y / 80, -2, 2),
		clamp(target.z / 160, -2, 2),
		clamp((Number(state.heightAboveGround) || 0) / 8, 0, 2),
		clamp(checkpointDistance / 250, 0, 2),
		clamp(finishDistance / 350, 0, 2),
		(Number(state.checkpointIndex) || 0) / Math.max(Number(state.totalCheckpoints) || 1, 1),
		clamp(mirroredLaneOffset, -2, 2),
		clamp(Math.abs(mirroredLaneOffset), 0, 2),
		gateAlignment,
		true === state.started ? 1 : 0,
		true === state.finished ? 1 : 0
	], wheels.map(wheel => true === wheel.inContact ? 1 : 0), wheels.map(wheel => clamp(wheel.skidInfo, 0, 1.5) / 1.5), [
		true === controls.up ? 1 : 0,
		true === controls.right ? 1 : 0,
		true === controls.down ? 1 : 0,
		true === controls.left ? 1 : 0
	]);
}
