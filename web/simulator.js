const refs = {
  bodyHeightInput: document.getElementById("bodyHeightInput"),
  interactionStatus: document.getElementById("interactionStatus"),
  keyframeList: document.getElementById("keyframeList"),
  addKeyframeButton: document.getElementById("addKeyframeButton"),
  deleteKeyframeButton: document.getElementById("deleteKeyframeButton"),
  selectedKeyframeTimeInput: document.getElementById("selectedKeyframeTimeInput"),
  selectionLabel: document.getElementById("selectionLabel"),
  currentTimeLabel: document.getElementById("currentTimeLabel"),
  viewportCanvas: document.getElementById("viewportCanvas"),
  viewportShell: document.getElementById("viewportShell"),
  angleSummary: document.getElementById("angleSummary"),
  angularVelocitySummary: document.getElementById("angularVelocitySummary"),
  linearSpeedSummary: document.getElementById("linearSpeedSummary"),
  accelerationSummary: document.getElementById("accelerationSummary"),
  angleChart: document.getElementById("angleChart"),
  velocityChart: document.getElementById("velocityChart"),
  speedChart: document.getElementById("speedChart"),
  angleChartLabel: document.getElementById("angleChartLabel"),
  velocityChartLabel: document.getElementById("velocityChartLabel"),
  speedChartLabel: document.getElementById("speedChartLabel"),
  playButton: document.getElementById("playButton"),
  pauseButton: document.getElementById("pauseButton"),
  stopButton: document.getElementById("stopButton"),
  timelineSlider: document.getElementById("timelineSlider"),
  timelineMarkers: document.getElementById("timelineMarkers"),
  timelineReadout: document.getElementById("timelineReadout"),
  workspaceShell: document.getElementById("workspaceShell"),
  leftDivider: document.getElementById("leftDivider"),
  centerDivider: document.getElementById("centerDivider"),
  bottomDivider: document.getElementById("bottomDivider"),
  leftSizeReadout: document.getElementById("leftSizeReadout"),
  centerSizeReadout: document.getElementById("centerSizeReadout"),
  rightSizeReadout: document.getElementById("rightSizeReadout"),
  bottomSizeReadout: document.getElementById("bottomSizeReadout"),
};

const selectionMap = {
  shank: {
    type: "segment",
    id: "shank",
    label: "Lower Leg",
    analyticsSegment: "shank",
  },
  foot: {
    type: "segment",
    id: "foot",
    label: "Foot",
    analyticsSegment: "foot",
  },
  toes: {
    type: "segment",
    id: "toes",
    label: "Toes",
    analyticsSegment: "toes",
  },
  knee: {
    type: "joint",
    id: "knee",
    label: "Knee Joint",
    analyticsSegment: "shank",
  },
  ankle: {
    type: "joint",
    id: "ankle",
    label: "Ankle Joint",
    analyticsSegment: "foot",
  },
  toe_insertion: {
    type: "joint",
    id: "toe_insertion",
    label: "Toe Insertion Joint",
    analyticsSegment: "toes",
  },
  heel: {
    type: "joint",
    id: "heel",
    label: "Heel Vertex",
    analyticsSegment: "foot",
  },
  toe_tip: {
    type: "joint",
    id: "toe_tip",
    label: "Toe Tip",
    analyticsSegment: "toes",
  },
};

const chartDescriptors = [
  {
    canvas: refs.angleChart,
    metric: "angle",
    labelTarget: refs.angleChartLabel,
    unit: "deg",
    color: "#0f766e",
  },
  {
    canvas: refs.velocityChart,
    metric: "angularVelocity",
    labelTarget: refs.velocityChartLabel,
    unit: "deg/s",
    color: "#155e75",
  },
  {
    canvas: refs.speedChart,
    metric: "linearSpeed",
    labelTarget: refs.speedChartLabel,
    unit: "px/s",
    color: "#b45309",
  },
];

const state = {
  config: null,
  keyframes: [],
  selectedKeyframeId: null,
  currentTime: 0,
  currentPose: null,
  bodyHeightCm: 175,
  selectedTarget: selectionMap.shank,
  analytics: null,
  isPlaying: false,
  playbackHandle: 0,
  lastFrameTimestamp: 0,
  dragging: null,
  nextKeyframeId: 4,
};

const layoutStorageKeys = {
  left: "biomech-left-pane-width",
  center: "biomech-center-pane-width",
  bottom: "biomech-bottom-pane-height",
};

function clamp(value, minimum, maximum) {
  return Math.min(Math.max(value, minimum), maximum);
}

function lerp(start, end, amount) {
  return start + (end - start) * amount;
}

function catmullRom(p0, p1, p2, p3, t) {
  const t2 = t * t;
  const t3 = t2 * t;
  return 0.5 * (
    (2 * p1)
    + (-p0 + p2) * t
    + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
    + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
  );
}

function wrapAngle(angle) {
  let wrapped = angle;
  while (wrapped > 180) {
    wrapped -= 360;
  }
  while (wrapped < -180) {
    wrapped += 360;
  }
  return wrapped;
}

function unwrapAngleRelative(angle, reference) {
  let unwrapped = angle;
  while (unwrapped - reference > 180) {
    unwrapped -= 360;
  }
  while (unwrapped - reference < -180) {
    unwrapped += 360;
  }
  return unwrapped;
}

function catmullRomAngle(a0, a1, a2, a3, t) {
  const p1 = a1;
  const p0 = unwrapAngleRelative(a0, p1);
  const p2 = unwrapAngleRelative(a2, p1);
  const p3 = unwrapAngleRelative(a3, p2);
  return wrapAngle(catmullRom(p0, p1, p2, p3, t));
}

function deepClonePose(pose) {
  return {
    knee_x: pose.knee_x,
    knee_y: pose.knee_y,
    knee_flexion_deg: pose.knee_flexion_deg,
    ankle_flexion_deg: pose.ankle_flexion_deg,
    toe_flexion_deg: pose.toe_flexion_deg,
  };
}

function toRadians(degrees) {
  return degrees * Math.PI / 180;
}

function toDegrees(radians) {
  return radians * 180 / Math.PI;
}

function vecFromAngle(degrees, length) {
  const radians = toRadians(degrees);
  return {
    x: Math.cos(radians) * length,
    y: Math.sin(radians) * length,
  };
}

function rotatePoint(point, degrees) {
  const radians = toRadians(degrees);
  const cosValue = Math.cos(radians);
  const sinValue = Math.sin(radians);
  return {
    x: point.x * cosValue - point.y * sinValue,
    y: point.x * sinValue + point.y * cosValue,
  };
}

function addPoint(a, b) {
  return { x: a.x + b.x, y: a.y + b.y };
}

function subtractPoint(a, b) {
  return { x: a.x - b.x, y: a.y - b.y };
}

function pointDistance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function pointLength(point) {
  return Math.hypot(point.x, point.y);
}

function angleBetweenVectors(a, b) {
  const cross = a.x * b.y - a.y * b.x;
  const dot = a.x * b.x + a.y * b.y;
  return toDegrees(Math.atan2(cross, dot));
}

function lineDistance(point, start, end) {
  const delta = subtractPoint(end, start);
  const lengthSquared = delta.x * delta.x + delta.y * delta.y;
  if (lengthSquared === 0) {
    return pointDistance(point, start);
  }
  const projection = clamp(
    ((point.x - start.x) * delta.x + (point.y - start.y) * delta.y) / lengthSquared,
    0,
    1
  );
  const closest = {
    x: start.x + delta.x * projection,
    y: start.y + delta.y * projection,
  };
  return pointDistance(point, closest);
}

function pointInTriangle(point, a, b, c) {
  const sign = (p1, p2, p3) => (
    (p1.x - p3.x) * (p2.y - p3.y) - (p2.x - p3.x) * (p1.y - p3.y)
  );
  const d1 = sign(point, a, b);
  const d2 = sign(point, b, c);
  const d3 = sign(point, c, a);
  const hasNegative = d1 < 0 || d2 < 0 || d3 < 0;
  const hasPositive = d1 > 0 || d2 > 0 || d3 > 0;
  return !(hasNegative && hasPositive);
}

function getConfigValue(path, fallback) {
  return path ?? fallback;
}

function getPlaybackDuration() {
  if (state.keyframes.length === 0) {
    return 0;
  }
  return state.keyframes[state.keyframes.length - 1].time;
}

function getPlaybackSettings() {
  return state.config.sampling;
}

function getSelectedKeyframe() {
  return state.keyframes.find((keyframe) => keyframe.id === state.selectedKeyframeId) || null;
}

function sortKeyframes() {
  state.keyframes.sort((left, right) => left.time - right.time);
}

function nextMilestoneLabel() {
  return `Milestone ${state.nextKeyframeId}`;
}

function makeUniqueTime(desiredTime, excludedId = null) {
  let candidate = Math.max(0, Number(desiredTime.toFixed(2)));
  const step = 0.05;
  while (state.keyframes.some((keyframe) => keyframe.id !== excludedId && Math.abs(keyframe.time - candidate) < 0.001)) {
    candidate = Number((candidate + step).toFixed(2));
  }
  return candidate;
}

function buildDimensions() {
  const anthropometrics = state.config.anthropometrics;
  const bodyHeightCm = state.bodyHeightCm;
  const lowerLegCm = bodyHeightCm * anthropometrics.lower_leg_ratio;
  const footLengthCm = bodyHeightCm * anthropometrics.foot_length_ratio;
  const toeLengthCm = bodyHeightCm * anthropometrics.toe_length_ratio;
  const shellRect = refs.viewportShell.getBoundingClientRect();
  const usableHeight = Math.max(shellRect.height || 460, 460);
  const pixelsPerCm = clamp((usableHeight * 0.48) / lowerLegCm, 3.6, 7.0);
  const lowerLegPx = lowerLegCm * pixelsPerCm;
  const footLengthPx = footLengthCm * pixelsPerCm;
  const toeLengthPx = toeLengthCm * pixelsPerCm;
  const footDepthPx = footLengthPx * anthropometrics.foot_depth_ratio;
  const heelBackPx = footLengthPx * anthropometrics.heel_back_ratio;
  const toeForwardPx = Math.max(footLengthPx * 0.36, Math.sqrt(Math.max(
    footLengthPx * footLengthPx - footDepthPx * footDepthPx,
    footLengthPx * footLengthPx * 0.55
  )) - heelBackPx);
  return {
    bodyHeightCm,
    pixelsPerCm,
    lowerLegPx,
    footLengthPx,
    toeLengthPx,
    footDepthPx,
    heelBackPx,
    toeForwardPx,
    baseShankAngleDeg: anthropometrics.base_shank_angle_deg,
  };
}

function getChainRootPoseKeys() {
  return {
    xKey: "knee_x",
    yKey: "knee_y",
  };
}

function getChainRootPoint(pose) {
  const keys = getChainRootPoseKeys();
  return {
    x: pose[keys.xKey],
    y: pose[keys.yKey],
  };
}

function translatePoseBy(pose, deltaX, deltaY, dims = buildDimensions()) {
  const keys = getChainRootPoseKeys();
  pose[keys.xKey] += deltaX;
  pose[keys.yKey] += deltaY;
  return resolvePoseAgainstFloor(pose, dims);
}

function getFloorY() {
  const shellRect = refs.viewportShell.getBoundingClientRect();
  const viewportHeight = Math.max(shellRect.height || 460, 460);
  return viewportHeight * (state.config.environment?.floor_height_ratio || 0.82);
}

function getFloorPenetration(point, floorY) {
  return Math.max(point.y - floorY, 0);
}

function getModelFloorState(model, floorY) {
  const toeTip = getFloorPenetration(model.points.toeTip, floorY);
  const toeInsertion = getFloorPenetration(model.points.toeInsertion, floorY);
  const heel = getFloorPenetration(model.points.heel, floorY);
  const ankle = getFloorPenetration(model.points.ankle, floorY);
  const knee = getFloorPenetration(model.points.knee, floorY);
  return {
    toeTip,
    toeInsertion,
    heel,
    ankle,
    knee,
    max: Math.max(toeTip, toeInsertion, heel, ankle, knee),
  };
}

function chooseBestJointAdjustment(pose, dims, jointKey, floorY, scoreBuilder) {
  const stepSizes = [2.0, 1.0, 0.35];
  const currentScore = scoreBuilder(poseToModel(pose, dims), floorY);
  let bestDelta = 0;
  let bestScore = currentScore;

  stepSizes.forEach((stepSize) => {
    [-stepSize, stepSize].forEach((delta) => {
      const candidatePose = deepClonePose(pose);
      candidatePose[jointKey] += delta;
      const candidateScore = scoreBuilder(poseToModel(candidatePose, dims), floorY);
      if (candidateScore + 1e-6 < bestScore) {
        bestScore = candidateScore;
        bestDelta = delta;
      }
    });
  });

  return bestDelta;
}

function resolvePoseAgainstFloor(pose, dims = buildDimensions()) {
  const floorY = getFloorY();
  const tolerance = 0.05;

  for (let iteration = 0; iteration < 36; iteration += 1) {
    const currentModel = poseToModel(pose, dims);
    const floorState = getModelFloorState(currentModel, floorY);
    if (floorState.max <= tolerance) {
      return pose;
    }

    if (floorState.toeTip > tolerance) {
      const toeDelta = chooseBestJointAdjustment(
        pose,
        dims,
        "toe_flexion_deg",
        floorY,
        (candidateModel, currentFloorY) => getModelFloorState(candidateModel, currentFloorY).toeTip
      );
      if (toeDelta !== 0) {
        pose.toe_flexion_deg += toeDelta;
        continue;
      }
    }

    if (Math.max(floorState.toeInsertion, floorState.heel, floorState.toeTip) > tolerance) {
      const ankleDelta = chooseBestJointAdjustment(
        pose,
        dims,
        "ankle_flexion_deg",
        floorY,
        (candidateModel, currentFloorY) => {
          const candidateFloorState = getModelFloorState(candidateModel, currentFloorY);
          return candidateFloorState.toeTip + candidateFloorState.toeInsertion + candidateFloorState.heel;
        }
      );
      if (ankleDelta !== 0) {
        pose.ankle_flexion_deg += ankleDelta;
        continue;
      }
    }

    if (floorState.max > tolerance) {
      const kneeDelta = chooseBestJointAdjustment(
        pose,
        dims,
        "knee_flexion_deg",
        floorY,
        (candidateModel, currentFloorY) => getModelFloorState(candidateModel, currentFloorY).max
      );
      if (kneeDelta !== 0) {
        pose.knee_flexion_deg += kneeDelta;
        continue;
      }
    }

    break;
  }

  const resolvedModel = poseToModel(pose, dims);
  const resolvedFloorState = getModelFloorState(resolvedModel, floorY);
  if (resolvedFloorState.max > tolerance) {
    pose.knee_y -= resolvedFloorState.max;
  }
  return pose;
}

function poseToModel(pose, dims) {
  const knee = { x: pose.knee_x, y: pose.knee_y };
  const shankAngle = dims.baseShankAngleDeg + pose.knee_flexion_deg;
  const ankle = addPoint(knee, vecFromAngle(shankAngle, dims.lowerLegPx));
  const footAngle = shankAngle + pose.ankle_flexion_deg;
  const toeInsertion = addPoint(ankle, rotatePoint({ x: dims.toeForwardPx, y: 0 }, footAngle));
  const heel = addPoint(ankle, rotatePoint({ x: -dims.heelBackPx, y: dims.footDepthPx }, footAngle));
  const toeAngle = footAngle + pose.toe_flexion_deg;
  const toeTip = addPoint(toeInsertion, vecFromAngle(toeAngle, dims.toeLengthPx));
  return {
    points: {
      knee,
      ankle,
      toeInsertion,
      heel,
      toeTip,
    },
    segments: {
      shank: {
        start: knee,
        end: ankle,
        angle: shankAngle,
        center: {
          x: (knee.x + ankle.x) / 2,
          y: (knee.y + ankle.y) / 2,
        },
      },
      foot: {
        polygon: [toeInsertion, ankle, heel],
        angle: footAngle,
        center: {
          x: (toeInsertion.x + ankle.x + heel.x) / 3,
          y: (toeInsertion.y + ankle.y + heel.y) / 3,
        },
      },
      toes: {
        start: toeInsertion,
        end: toeTip,
        angle: toeAngle,
        center: {
          x: (toeInsertion.x + toeTip.x) / 2,
          y: (toeInsertion.y + toeTip.y) / 2,
        },
      },
    },
  };
}

function resizeCanvasToDisplaySize(canvas) {
  const bounds = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const nextWidth = Math.max(1, Math.round(bounds.width * dpr));
  const nextHeight = Math.max(1, Math.round(bounds.height * dpr));
  if (canvas.width !== nextWidth || canvas.height !== nextHeight) {
    canvas.width = nextWidth;
    canvas.height = nextHeight;
  }
  const context = canvas.getContext("2d");
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
  return {
    context,
    width: bounds.width,
    height: bounds.height,
  };
}

function getTimelinePose(timeSeconds) {
  if (state.keyframes.length === 0) {
    return null;
  }
  if (state.keyframes.length === 1) {
    return resolvePoseAgainstFloor(deepClonePose(state.keyframes[0].pose));
  }
  const clampedTime = clamp(timeSeconds, 0, getPlaybackDuration());
  if (clampedTime <= state.keyframes[0].time) {
    return resolvePoseAgainstFloor(deepClonePose(state.keyframes[0].pose));
  }
  const lastKeyframe = state.keyframes[state.keyframes.length - 1];
  if (clampedTime >= lastKeyframe.time) {
    return resolvePoseAgainstFloor(deepClonePose(lastKeyframe.pose));
  }

  let index = 0;
  for (let cursor = 0; cursor < state.keyframes.length - 1; cursor += 1) {
    if (clampedTime >= state.keyframes[cursor].time && clampedTime <= state.keyframes[cursor + 1].time) {
      index = cursor;
      break;
    }
  }

  const current = state.keyframes[index];
  const next = state.keyframes[index + 1];
  const previous = state.keyframes[Math.max(0, index - 1)];
  const afterNext = state.keyframes[Math.min(state.keyframes.length - 1, index + 2)];
  const span = Math.max(next.time - current.time, 0.0001);
  const localT = (clampedTime - current.time) / span;

  return resolvePoseAgainstFloor({
    knee_x: catmullRom(previous.pose.knee_x, current.pose.knee_x, next.pose.knee_x, afterNext.pose.knee_x, localT),
    knee_y: catmullRom(previous.pose.knee_y, current.pose.knee_y, next.pose.knee_y, afterNext.pose.knee_y, localT),
    knee_flexion_deg: catmullRomAngle(previous.pose.knee_flexion_deg, current.pose.knee_flexion_deg, next.pose.knee_flexion_deg, afterNext.pose.knee_flexion_deg, localT),
    ankle_flexion_deg: catmullRomAngle(previous.pose.ankle_flexion_deg, current.pose.ankle_flexion_deg, next.pose.ankle_flexion_deg, afterNext.pose.ankle_flexion_deg, localT),
    toe_flexion_deg: catmullRomAngle(previous.pose.toe_flexion_deg, current.pose.toe_flexion_deg, next.pose.toe_flexion_deg, afterNext.pose.toe_flexion_deg, localT),
  });
}

function buildPoseSamples() {
  const duration = Math.max(getPlaybackDuration(), 0.001);
  const sampleCount = Math.max(getPlaybackSettings().plot_samples, 2);
  const dimensions = buildDimensions();
  const samples = [];
  for (let index = 0; index < sampleCount; index += 1) {
    const time = (duration * index) / (sampleCount - 1);
    const pose = getTimelinePose(time);
    const model = poseToModel(pose, dimensions);
    samples.push({
      time,
      pose,
      model,
    });
  }
  return { duration, samples, dimensions };
}

function buildAnalytics() {
  const { duration, samples } = buildPoseSamples();
  const segmentSeries = {
    shank: [],
    foot: [],
    toes: [],
  };

  samples.forEach((sample) => {
    Object.entries(sample.model.segments).forEach(([name, segment]) => {
      segmentSeries[name].push({
        time: sample.time,
        angle: segment.angle,
        centerX: segment.center.x,
        centerY: segment.center.y,
      });
    });
  });

  Object.keys(segmentSeries).forEach((segmentName) => {
    const series = segmentSeries[segmentName];
    const unwrappedAngles = [];
    series.forEach((entry, index) => {
      if (index === 0) {
        unwrappedAngles.push(entry.angle);
        return;
      }
      unwrappedAngles.push(unwrapAngleRelative(entry.angle, unwrappedAngles[index - 1]));
    });

    series.forEach((entry, index) => {
      const previous = series[Math.max(index - 1, 0)];
      const next = series[Math.min(index + 1, series.length - 1)];
      const dt = Math.max(next.time - previous.time, 1e-4);
      const deltaX = next.centerX - previous.centerX;
      const deltaY = next.centerY - previous.centerY;
      const speed = Math.hypot(deltaX, deltaY) / dt;
      const angularVelocity = (unwrappedAngles[Math.min(index + 1, unwrappedAngles.length - 1)] - unwrappedAngles[Math.max(index - 1, 0)]) / dt;
      entry.linearSpeed = speed;
      entry.angularVelocity = angularVelocity;
    });

    series.forEach((entry, index) => {
      const previous = series[Math.max(index - 1, 0)];
      const next = series[Math.min(index + 1, series.length - 1)];
      const dt = Math.max(next.time - previous.time, 1e-4);
      entry.acceleration = (next.linearSpeed - previous.linearSpeed) / dt;
    });
  });

  return {
    duration,
    samples,
    segmentSeries,
  };
}

function pickSeriesAtTime(series, timeSeconds) {
  if (!series || series.length === 0) {
    return null;
  }
  if (timeSeconds <= series[0].time) {
    return series[0];
  }
  if (timeSeconds >= series[series.length - 1].time) {
    return series[series.length - 1];
  }
  let index = 0;
  while (index < series.length - 1 && series[index + 1].time < timeSeconds) {
    index += 1;
  }
  const current = series[index];
  const next = series[index + 1];
  const localT = (timeSeconds - current.time) / Math.max(next.time - current.time, 1e-4);
  return {
    time: lerp(current.time, next.time, localT),
    angle: lerp(current.angle, next.angle, localT),
    angularVelocity: lerp(current.angularVelocity, next.angularVelocity, localT),
    linearSpeed: lerp(current.linearSpeed, next.linearSpeed, localT),
    acceleration: lerp(current.acceleration, next.acceleration, localT),
  };
}

function drawViewport() {
  const { context, width, height } = resizeCanvasToDisplaySize(refs.viewportCanvas);
  const dimensions = buildDimensions();
  const model = poseToModel(state.currentPose, dimensions);
  const selected = state.selectedTarget.id;
  const floorY = getFloorY();

  context.clearRect(0, 0, width, height);

  const gradient = context.createLinearGradient(0, 0, 0, height);
  gradient.addColorStop(0, "rgba(255,255,255,0.72)");
  gradient.addColorStop(1, "rgba(236,223,194,0.74)");
  context.fillStyle = gradient;
  context.fillRect(0, 0, width, height);

  context.strokeStyle = "rgba(65,53,30,0.08)";
  context.lineWidth = 1;
  for (let x = 0; x <= width; x += 40) {
    context.beginPath();
    context.moveTo(x, 0);
    context.lineTo(x, height);
    context.stroke();
  }
  for (let y = 0; y <= height; y += 40) {
    context.beginPath();
    context.moveTo(0, y);
    context.lineTo(width, y);
    context.stroke();
  }

  context.fillStyle = "rgba(170, 136, 94, 0.12)";
  context.fillRect(0, floorY, width, Math.max(0, height - floorY));
  context.beginPath();
  context.moveTo(0, floorY);
  context.lineTo(width, floorY);
  context.strokeStyle = "rgba(90, 66, 38, 0.6)";
  context.lineWidth = 3;
  context.stroke();

  state.keyframes.forEach((keyframe) => {
    if (keyframe.id === state.selectedKeyframeId) {
      return;
    }
    const ghostPose = resolvePoseAgainstFloor(deepClonePose(keyframe.pose), dimensions);
    const ghostModel = poseToModel(ghostPose, dimensions);

    context.save();
    context.globalAlpha = 0.22;
    context.lineJoin = "round";
    context.lineCap = "round";

    context.beginPath();
    context.moveTo(ghostModel.segments.foot.polygon[0].x, ghostModel.segments.foot.polygon[0].y);
    ghostModel.segments.foot.polygon.slice(1).forEach((point) => context.lineTo(point.x, point.y));
    context.closePath();
    context.fillStyle = "rgba(100, 116, 139, 0.28)";
    context.strokeStyle = "rgba(71, 85, 105, 0.7)";
    context.lineWidth = 2;
    context.fill();
    context.stroke();

    context.beginPath();
    context.moveTo(ghostModel.points.knee.x, ghostModel.points.knee.y);
    context.lineTo(ghostModel.points.ankle.x, ghostModel.points.ankle.y);
    context.strokeStyle = "rgba(71, 85, 105, 0.82)";
    context.lineWidth = 4;
    context.stroke();

    context.beginPath();
    context.moveTo(ghostModel.points.toeInsertion.x, ghostModel.points.toeInsertion.y);
    context.lineTo(ghostModel.points.toeTip.x, ghostModel.points.toeTip.y);
    context.strokeStyle = "rgba(120, 113, 108, 0.88)";
    context.lineWidth = 3;
    context.stroke();

    [ghostModel.points.knee, ghostModel.points.ankle, ghostModel.points.toeInsertion, ghostModel.points.heel, ghostModel.points.toeTip].forEach((jointPoint) => {
      context.beginPath();
      context.arc(jointPoint.x, jointPoint.y, 4.5, 0, Math.PI * 2);
      context.fillStyle = "rgba(71, 85, 105, 0.85)";
      context.fill();
    });

    context.restore();
  });

  context.save();
  context.lineJoin = "round";
  context.lineCap = "round";

  const footPolygon = model.segments.foot.polygon;
  context.beginPath();
  context.moveTo(footPolygon[0].x, footPolygon[0].y);
  footPolygon.slice(1).forEach((point) => context.lineTo(point.x, point.y));
  context.closePath();
  context.fillStyle = selected === "foot" || selected === "ankle" || selected === "heel"
    ? "rgba(21, 94, 117, 0.28)"
    : "rgba(21, 94, 117, 0.18)";
  context.strokeStyle = selected === "foot" || selected === "ankle" || selected === "heel"
    ? "#155e75"
    : "rgba(21, 94, 117, 0.72)";
  context.lineWidth = 4;
  context.fill();
  context.stroke();

  context.strokeStyle = selected === "shank" || selected === "knee" ? "#0f766e" : "#334155";
  context.lineWidth = selected === "shank" || selected === "knee" ? 7 : 5;
  context.beginPath();
  context.moveTo(model.points.knee.x, model.points.knee.y);
  context.lineTo(model.points.ankle.x, model.points.ankle.y);
  context.stroke();

  context.strokeStyle = selected === "toes" || selected === "toe_insertion" || selected === "toe_tip"
    ? "#b45309"
    : "#92400e";
  context.lineWidth = selected === "toes" || selected === "toe_insertion" || selected === "toe_tip" ? 6 : 4;
  context.beginPath();
  context.moveTo(model.points.toeInsertion.x, model.points.toeInsertion.y);
  context.lineTo(model.points.toeTip.x, model.points.toeTip.y);
  context.stroke();

  const joints = [
    { id: "knee", point: model.points.knee, color: "#0f766e" },
    { id: "ankle", point: model.points.ankle, color: "#155e75" },
    { id: "toe_insertion", point: model.points.toeInsertion, color: "#b45309" },
    { id: "heel", point: model.points.heel, color: "#7c3a00" },
    { id: "toe_tip", point: model.points.toeTip, color: "#b45309" },
  ];

  joints.forEach((joint) => {
    context.beginPath();
    context.arc(joint.point.x, joint.point.y, state.selectedTarget.id === joint.id ? 10 : 7, 0, Math.PI * 2);
    context.fillStyle = joint.color;
    context.fill();
    context.lineWidth = 2;
    context.strokeStyle = "rgba(255,255,255,0.92)";
    context.stroke();
  });

  Object.values(model.segments).forEach((segment) => {
    context.beginPath();
    context.arc(segment.center.x, segment.center.y, 4, 0, Math.PI * 2);
    context.fillStyle = "rgba(15,118,110,0.85)";
    context.fill();
  });

  context.restore();
}

function formatValue(value, unit) {
  return `${value.toFixed(1)} ${unit}`;
}

function updateAnalyticsPanel() {
  const analyticsSegment = state.selectedTarget.analyticsSegment;
  const series = state.analytics.segmentSeries[analyticsSegment];
  const currentMetrics = pickSeriesAtTime(series, state.currentTime);
  refs.selectionLabel.textContent = state.selectedTarget.label;
  refs.angleSummary.textContent = formatValue(currentMetrics.angle, "deg");
  refs.angularVelocitySummary.textContent = formatValue(currentMetrics.angularVelocity, "deg/s");
  refs.linearSpeedSummary.textContent = formatValue(currentMetrics.linearSpeed, "px/s");
  refs.accelerationSummary.textContent = formatValue(currentMetrics.acceleration, "px/s^2");
}

function drawLineChart(descriptor, series) {
  const { context, width, height } = resizeCanvasToDisplaySize(descriptor.canvas);
  const padding = { top: 16, right: 16, bottom: 24, left: 42 };
  const plotWidth = Math.max(1, width - padding.left - padding.right);
  const plotHeight = Math.max(1, height - padding.top - padding.bottom);
  const values = series.map((entry) => entry[descriptor.metric]);
  const minimum = Math.min(...values);
  const maximum = Math.max(...values);
  const range = Math.max(maximum - minimum, 1);
  const duration = Math.max(state.analytics.duration, 0.001);

  context.clearRect(0, 0, width, height);
  context.fillStyle = "rgba(255,255,255,0.78)";
  context.fillRect(0, 0, width, height);

  context.strokeStyle = "rgba(65,53,30,0.08)";
  context.lineWidth = 1;
  for (let row = 0; row <= 4; row += 1) {
    const y = padding.top + (plotHeight * row) / 4;
    context.beginPath();
    context.moveTo(padding.left, y);
    context.lineTo(width - padding.right, y);
    context.stroke();
  }

  context.beginPath();
  series.forEach((entry, index) => {
    const x = padding.left + (entry.time / duration) * plotWidth;
    const y = padding.top + plotHeight - ((entry[descriptor.metric] - minimum) / range) * plotHeight;
    if (index === 0) {
      context.moveTo(x, y);
    } else {
      context.lineTo(x, y);
    }
  });
  context.strokeStyle = descriptor.color;
  context.lineWidth = 2.5;
  context.stroke();

  const currentX = padding.left + (state.currentTime / duration) * plotWidth;
  context.beginPath();
  context.moveTo(currentX, padding.top);
  context.lineTo(currentX, height - padding.bottom);
  context.strokeStyle = "rgba(180, 35, 24, 0.92)";
  context.lineWidth = 2;
  context.stroke();

  context.fillStyle = "#6a6158";
  context.font = '11px "Avenir Next", "Segoe UI", sans-serif';
  context.fillText(`${maximum.toFixed(1)} ${descriptor.unit}`, 6, padding.top + 10);
  context.fillText(`${minimum.toFixed(1)} ${descriptor.unit}`, 6, height - padding.bottom);
  context.fillText("0 s", padding.left, height - 6);
  context.fillText(`${duration.toFixed(2)} s`, width - padding.right - 42, height - 6);

  descriptor.labelTarget.textContent = `${state.selectedTarget.label} ${descriptor.metric === "angle" ? "orientation" : descriptor.metric === "angularVelocity" ? "rotation rate" : "center-of-mass speed"}`;
}

function drawCharts() {
  const series = state.analytics.segmentSeries[state.selectedTarget.analyticsSegment];
  chartDescriptors.forEach((descriptor) => drawLineChart(descriptor, series));
}

function renderKeyframeList() {
  refs.keyframeList.innerHTML = "";
  state.keyframes.forEach((keyframe) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `keyframe-item${keyframe.id === state.selectedKeyframeId ? " is-selected" : ""}`;
    button.addEventListener("click", () => selectKeyframe(keyframe.id, true));
    button.innerHTML = `
      <header>
        <strong>${keyframe.label}</strong>
        <small>${keyframe.time.toFixed(2)} s</small>
      </header>
      <small>Knee ${keyframe.pose.knee_flexion_deg.toFixed(1)} deg | Ankle ${keyframe.pose.ankle_flexion_deg.toFixed(1)} deg | Toe ${keyframe.pose.toe_flexion_deg.toFixed(1)} deg</small>
    `;
    refs.keyframeList.appendChild(button);
  });
}

function renderTimelineMarkers() {
  refs.timelineMarkers.innerHTML = "";
  const duration = Math.max(getPlaybackDuration(), 0.001);
  state.keyframes.forEach((keyframe) => {
    const marker = document.createElement("button");
    marker.type = "button";
    marker.className = "timeline-marker";
    marker.style.left = `${(keyframe.time / duration) * 100}%`;
    marker.title = `${keyframe.label} (${keyframe.time.toFixed(2)} s)`;
    marker.addEventListener("click", () => selectKeyframe(keyframe.id, true));
    refs.timelineMarkers.appendChild(marker);
  });
}

function updatePlaybackUi() {
  const duration = Math.max(getPlaybackDuration(), 0.001);
  refs.timelineSlider.max = `${duration}`;
  refs.timelineSlider.value = `${clamp(state.currentTime, 0, duration)}`;
  refs.timelineReadout.textContent = `${state.currentTime.toFixed(2)} s / ${duration.toFixed(2)} s`;
  refs.currentTimeLabel.textContent = `${state.currentTime.toFixed(2)} s`;
  refs.selectedKeyframeTimeInput.value = getSelectedKeyframe()?.time.toFixed(2) || "0.00";
  refs.deleteKeyframeButton.disabled = state.keyframes.length <= 1;
}

function updateInteractionStatus(message) {
  refs.interactionStatus.textContent = message;
}

function renderAll() {
  updatePlaybackUi();
  renderTimelineMarkers();
  renderKeyframeList();
  drawViewport();
  updateAnalyticsPanel();
  drawCharts();
  updateLayoutReadouts();
}

function recalculateState() {
  state.analytics = buildAnalytics();
  state.currentPose = getTimelinePose(state.currentTime);
}

function sortAndRefresh() {
  sortKeyframes();
  state.currentTime = clamp(state.currentTime, 0, getPlaybackDuration());
  recalculateState();
  renderAll();
}

function selectKeyframe(keyframeId, snapTime) {
  state.selectedKeyframeId = keyframeId;
  const selected = getSelectedKeyframe();
  if (!selected) {
    return;
  }
  if (snapTime) {
    state.currentTime = selected.time;
    state.currentPose = deepClonePose(selected.pose);
  }
  updateInteractionStatus(`Selected ${selected.label}`);
  recalculateState();
  renderAll();
}

function commitCurrentPoseToSelectedKeyframe() {
  const selected = getSelectedKeyframe();
  if (!selected || !state.currentPose) {
    return;
  }
  selected.pose = deepClonePose(state.currentPose);
  selected.time = Number.parseFloat(refs.selectedKeyframeTimeInput.value || `${selected.time}`) || selected.time;
  sortAndRefresh();
}

function ensureSelectedMilestone() {
  if (!getSelectedKeyframe() && state.keyframes.length > 0) {
    state.selectedKeyframeId = state.keyframes[0].id;
  }
  const selected = getSelectedKeyframe();
  if (selected) {
    state.currentTime = selected.time;
    state.currentPose = deepClonePose(selected.pose);
  }
}

function addMilestone() {
  const sourcePose = state.currentPose || getTimelinePose(state.currentTime);
  const nextKeyframe = {
    id: `kf-${state.nextKeyframeId}`,
    label: nextMilestoneLabel(),
    time: makeUniqueTime(state.currentTime),
    pose: deepClonePose(sourcePose),
  };
  state.nextKeyframeId += 1;
  state.keyframes.push(nextKeyframe);
  state.selectedKeyframeId = nextKeyframe.id;
  sortAndRefresh();
  updateInteractionStatus(`Added ${nextKeyframe.label}`);
}

function deleteSelectedMilestone() {
  if (state.keyframes.length <= 1) {
    return;
  }
  const currentIndex = state.keyframes.findIndex((keyframe) => keyframe.id === state.selectedKeyframeId);
  if (currentIndex < 0) {
    return;
  }
  const removed = state.keyframes[currentIndex];
  state.keyframes.splice(currentIndex, 1);
  const nextIndex = Math.max(0, Math.min(currentIndex, state.keyframes.length - 1));
  state.selectedKeyframeId = state.keyframes[nextIndex].id;
  ensureSelectedMilestone();
  sortAndRefresh();
  updateInteractionStatus(`Deleted ${removed.label}`);
}

function setCurrentTime(nextTime) {
  state.currentTime = clamp(nextTime, 0, getPlaybackDuration());
  state.currentPose = getTimelinePose(state.currentTime);
  renderAll();
}

function stopPlayback() {
  state.isPlaying = false;
  if (state.playbackHandle) {
    cancelAnimationFrame(state.playbackHandle);
    state.playbackHandle = 0;
  }
  state.lastFrameTimestamp = 0;
}

function playbackStep(timestamp) {
  if (!state.isPlaying) {
    return;
  }
  if (!state.lastFrameTimestamp) {
    state.lastFrameTimestamp = timestamp;
  }
  const deltaSeconds = (timestamp - state.lastFrameTimestamp) / 1000;
  state.lastFrameTimestamp = timestamp;
  const nextTime = state.currentTime + deltaSeconds;
  if (nextTime >= getPlaybackDuration()) {
    setCurrentTime(getPlaybackDuration());
    stopPlayback();
    updateInteractionStatus("Playback reached the final milestone");
    return;
  }
  setCurrentTime(nextTime);
  state.playbackHandle = requestAnimationFrame(playbackStep);
}

function playPlayback() {
  if (state.currentTime >= getPlaybackDuration()) {
    state.currentTime = 0;
  }
  state.isPlaying = true;
  state.lastFrameTimestamp = 0;
  state.playbackHandle = requestAnimationFrame(playbackStep);
  updateInteractionStatus("Playback running");
}

function numericCssValue(name, fallbackValue) {
  const value = parseFloat(getComputedStyle(refs.workspaceShell).getPropertyValue(name));
  return Number.isFinite(value) ? value : fallbackValue;
}

function isCompactLayout() {
  return window.innerWidth <= 1100;
}

function updateLayoutReadouts() {
  const bounds = refs.workspaceShell.getBoundingClientRect();
  const leftWidth = numericCssValue("--left-pane-width", 320);
  const centerWidth = numericCssValue("--center-pane-width", 520);
  const bottomHeight = numericCssValue("--bottom-pane-height", 248);
  const rightWidth = Math.max(0, bounds.width - leftWidth - centerWidth - 24);
  refs.leftSizeReadout.textContent = `${Math.round(leftWidth)} px`;
  refs.centerSizeReadout.textContent = `${Math.round(centerWidth)} px`;
  refs.rightSizeReadout.textContent = `${Math.round(rightWidth)} px`;
  refs.bottomSizeReadout.textContent = `${Math.round(bottomHeight)} px`;
}

function leftWidthBounds() {
  const bounds = refs.workspaceShell.getBoundingClientRect();
  return {
    minimum: 260,
    maximum: Math.max(260, bounds.width - 340 - 320 - 24),
  };
}

function centerWidthBounds(leftWidth) {
  const bounds = refs.workspaceShell.getBoundingClientRect();
  return {
    minimum: 340,
    maximum: Math.max(340, bounds.width - leftWidth - 320 - 24),
  };
}

function bottomHeightBounds() {
  const bounds = refs.workspaceShell.getBoundingClientRect();
  return {
    minimum: 190,
    maximum: Math.max(190, bounds.height - 240 - 12),
  };
}

function applyLeftWidth(widthValue, persist) {
  if (isCompactLayout()) {
    refs.workspaceShell.style.removeProperty("--left-pane-width");
    updateLayoutReadouts();
    return;
  }
  const bounds = leftWidthBounds();
  const nextWidth = clamp(widthValue, bounds.minimum, bounds.maximum);
  refs.workspaceShell.style.setProperty("--left-pane-width", `${Math.round(nextWidth)}px`);
  const centerBounds = centerWidthBounds(nextWidth);
  const currentCenter = numericCssValue("--center-pane-width", 520);
  if (currentCenter > centerBounds.maximum) {
    refs.workspaceShell.style.setProperty("--center-pane-width", `${Math.round(centerBounds.maximum)}px`);
  }
  if (persist) {
    window.localStorage.setItem(layoutStorageKeys.left, `${Math.round(nextWidth)}`);
  }
  renderAll();
}

function applyCenterWidth(widthValue, persist) {
  if (isCompactLayout()) {
    refs.workspaceShell.style.removeProperty("--center-pane-width");
    updateLayoutReadouts();
    return;
  }
  const leftWidth = numericCssValue("--left-pane-width", 320);
  const bounds = centerWidthBounds(leftWidth);
  const nextWidth = clamp(widthValue, bounds.minimum, bounds.maximum);
  refs.workspaceShell.style.setProperty("--center-pane-width", `${Math.round(nextWidth)}px`);
  if (persist) {
    window.localStorage.setItem(layoutStorageKeys.center, `${Math.round(nextWidth)}`);
  }
  renderAll();
}

function applyBottomHeight(heightValue, persist) {
  if (isCompactLayout()) {
    refs.workspaceShell.style.removeProperty("--bottom-pane-height");
    updateLayoutReadouts();
    return;
  }
  const bounds = bottomHeightBounds();
  const nextHeight = clamp(heightValue, bounds.minimum, bounds.maximum);
  refs.workspaceShell.style.setProperty("--bottom-pane-height", `${Math.round(nextHeight)}px`);
  if (persist) {
    window.localStorage.setItem(layoutStorageKeys.bottom, `${Math.round(nextHeight)}`);
  }
  renderAll();
}

function restoreLayout() {
  if (isCompactLayout()) {
    refs.workspaceShell.style.removeProperty("--left-pane-width");
    refs.workspaceShell.style.removeProperty("--center-pane-width");
    refs.workspaceShell.style.removeProperty("--bottom-pane-height");
    renderAll();
    return;
  }
  applyLeftWidth(Number.parseFloat(window.localStorage.getItem(layoutStorageKeys.left) || "320"), false);
  applyCenterWidth(Number.parseFloat(window.localStorage.getItem(layoutStorageKeys.center) || "520"), false);
  applyBottomHeight(Number.parseFloat(window.localStorage.getItem(layoutStorageKeys.bottom) || "248"), false);
  renderAll();
}

function attachDivider(divider, mode) {
  let dragging = false;
  const stop = () => {
    if (!dragging) {
      return;
    }
    dragging = false;
    divider.classList.remove("is-dragging");
    if (mode === "left") {
      applyLeftWidth(numericCssValue("--left-pane-width", 320), true);
    } else if (mode === "center") {
      applyCenterWidth(numericCssValue("--center-pane-width", 520), true);
    } else {
      applyBottomHeight(numericCssValue("--bottom-pane-height", 248), true);
    }
  };
  divider.addEventListener("pointerdown", (event) => {
    if (isCompactLayout()) {
      return;
    }
    dragging = true;
    divider.classList.add("is-dragging");
    divider.setPointerCapture?.(event.pointerId);
  });
  window.addEventListener("pointermove", (event) => {
    if (!dragging) {
      return;
    }
    const bounds = refs.workspaceShell.getBoundingClientRect();
    if (mode === "left") {
      applyLeftWidth(event.clientX - bounds.left, false);
      return;
    }
    if (mode === "center") {
      const leftWidth = numericCssValue("--left-pane-width", 320);
      applyCenterWidth(event.clientX - bounds.left - leftWidth - 12, false);
      return;
    }
    applyBottomHeight(bounds.bottom - event.clientY, false);
  });
  window.addEventListener("pointerup", stop);
  window.addEventListener("pointercancel", stop);
}

function canvasPointFromEvent(event) {
  const bounds = refs.viewportCanvas.getBoundingClientRect();
  return {
    x: event.clientX - bounds.left,
    y: event.clientY - bounds.top,
  };
}

function hitTest(point) {
  const model = poseToModel(state.currentPose, buildDimensions());
  const hitRadius = 14;
  const jointEntries = [
    ["knee", model.points.knee],
    ["ankle", model.points.ankle],
    ["toe_insertion", model.points.toeInsertion],
    ["heel", model.points.heel],
    ["toe_tip", model.points.toeTip],
  ];
  for (const [name, jointPoint] of jointEntries) {
    if (pointDistance(point, jointPoint) <= hitRadius) {
      return selectionMap[name];
    }
  }
  if (pointInTriangle(point, ...model.segments.foot.polygon)
    || lineDistance(point, model.points.toeInsertion, model.points.ankle) < 12
    || lineDistance(point, model.points.ankle, model.points.heel) < 12
    || lineDistance(point, model.points.heel, model.points.toeInsertion) < 12) {
    return selectionMap.foot;
  }
  if (lineDistance(point, model.points.knee, model.points.ankle) < 12) {
    return selectionMap.shank;
  }
  if (lineDistance(point, model.points.toeInsertion, model.points.toeTip) < 12) {
    return selectionMap.toes;
  }
  return null;
}

function getJointPoint(model, jointName) {
  if (jointName === "knee_flexion_deg") {
    return model.points.knee;
  }
  if (jointName === "ankle_flexion_deg") {
    return model.points.ankle;
  }
  return model.points.toeInsertion;
}

function getEffectorPoint(model, effectorName) {
  if (effectorName === "ankle") {
    return model.points.ankle;
  }
  if (effectorName === "heel") {
    return model.points.heel;
  }
  if (effectorName === "toe_insertion") {
    return model.points.toeInsertion;
  }
  return model.points.toeTip;
}

function solveIkForTarget(effectorName, jointChain, targetPoint) {
  const iterations = state.config.sampling.ik_iterations;
  const dimensions = buildDimensions();
  for (let iteration = 0; iteration < iterations; iteration += 1) {
    for (const jointName of jointChain) {
      const model = poseToModel(state.currentPose, dimensions);
      const jointPoint = getJointPoint(model, jointName);
      const effectorPoint = getEffectorPoint(model, effectorName);
      const currentVector = subtractPoint(effectorPoint, jointPoint);
      const targetVector = subtractPoint(targetPoint, jointPoint);
      if (pointLength(currentVector) < 1e-6 || pointLength(targetVector) < 1e-6) {
        continue;
      }
      const angleDelta = angleBetweenVectors(currentVector, targetVector);
      state.currentPose[jointName] += angleDelta;
      resolvePoseAgainstFloor(state.currentPose, dimensions);
    }
    const updatedModel = poseToModel(state.currentPose, dimensions);
    if (pointDistance(getEffectorPoint(updatedModel, effectorName), targetPoint) < 0.9) {
      break;
    }
  }
  const finalModel = poseToModel(state.currentPose, dimensions);
  const finalEffector = getEffectorPoint(finalModel, effectorName);
  translatePoseBy(
    state.currentPose,
    targetPoint.x - finalEffector.x,
    targetPoint.y - finalEffector.y,
    dimensions
  );
}

function startDrag(selection, point) {
  stopPlayback();
  ensureSelectedMilestone();
  updateInteractionStatus(`Dragging ${selection.label}`);
  const rootPoint = getChainRootPoint(state.currentPose);
  const mode = selection.type === "segment" || selection.id === "knee"
    ? "translate"
    : "ik";
  state.dragging = {
    mode,
    selection,
    pointerOffset: subtractPoint(rootPoint, point),
  };
}

function updateDrag(point) {
  if (!state.dragging) {
    return;
  }
  const dimensions = buildDimensions();
  if (state.dragging.mode === "translate") {
    const targetRoot = addPoint(point, state.dragging.pointerOffset);
    const currentRoot = getChainRootPoint(state.currentPose);
    translatePoseBy(
      state.currentPose,
      targetRoot.x - currentRoot.x,
      targetRoot.y - currentRoot.y,
      dimensions
    );
  } else if (state.dragging.selection.id === "ankle") {
    solveIkForTarget("ankle", ["knee_flexion_deg"], point);
  } else if (state.dragging.selection.id === "heel") {
    solveIkForTarget("heel", ["ankle_flexion_deg", "knee_flexion_deg"], point);
  } else if (state.dragging.selection.id === "toe_insertion") {
    solveIkForTarget("toe_insertion", ["ankle_flexion_deg", "knee_flexion_deg"], point);
  } else if (state.dragging.selection.id === "toe_tip") {
    solveIkForTarget("toe_tip", ["toe_flexion_deg", "ankle_flexion_deg", "knee_flexion_deg"], point);
  }
  commitCurrentPoseToSelectedKeyframe();
}

function bindEvents() {
  refs.addKeyframeButton.addEventListener("click", addMilestone);
  refs.deleteKeyframeButton.addEventListener("click", deleteSelectedMilestone);
  refs.selectedKeyframeTimeInput.addEventListener("change", () => {
    const selected = getSelectedKeyframe();
    if (!selected) {
      return;
    }
    selected.time = makeUniqueTime(
      clamp(Number.parseFloat(refs.selectedKeyframeTimeInput.value || `${selected.time}`), 0, 999),
      selected.id
    );
    state.currentTime = selected.time;
    sortAndRefresh();
    updateInteractionStatus(`Updated ${selected.label} time`);
  });

  refs.bodyHeightInput.addEventListener("change", () => {
    state.bodyHeightCm = clamp(Number.parseFloat(refs.bodyHeightInput.value || `${state.bodyHeightCm}`), 120, 230);
    refs.bodyHeightInput.value = state.bodyHeightCm.toFixed(1);
    recalculateState();
    renderAll();
    updateInteractionStatus("Updated anthropometric scaling");
  });

  refs.timelineSlider.addEventListener("input", () => {
    stopPlayback();
    setCurrentTime(Number.parseFloat(refs.timelineSlider.value || "0"));
    updateInteractionStatus("Timeline scrubbed");
  });

  refs.playButton.addEventListener("click", playPlayback);
  refs.pauseButton.addEventListener("click", () => {
    stopPlayback();
    updateInteractionStatus("Playback paused");
  });
  refs.stopButton.addEventListener("click", () => {
    stopPlayback();
    setCurrentTime(0);
    updateInteractionStatus("Playback stopped");
  });

  refs.viewportCanvas.addEventListener("contextmenu", (event) => event.preventDefault());
  refs.viewportCanvas.addEventListener("pointerdown", (event) => {
    const point = canvasPointFromEvent(event);
    const hit = hitTest(point);
    if (event.button === 0 && hit) {
      startDrag(hit, point);
      refs.viewportCanvas.setPointerCapture?.(event.pointerId);
      return;
    }
    if (event.button === 2 && hit) {
      state.selectedTarget = hit;
      updateInteractionStatus(`Selected ${hit.label}`);
      renderAll();
      event.preventDefault();
    }
  });

  window.addEventListener("pointermove", (event) => {
    if (!state.dragging) {
      return;
    }
    updateDrag(canvasPointFromEvent(event));
  });

  window.addEventListener("pointerup", () => {
    if (!state.dragging) {
      return;
    }
    updateInteractionStatus(`Saved pose into ${getSelectedKeyframe()?.label || "milestone"}`);
    state.dragging = null;
  });

  window.addEventListener("resize", restoreLayout);

  attachDivider(refs.leftDivider, "left");
  attachDivider(refs.centerDivider, "center");
  attachDivider(refs.bottomDivider, "bottom");
}

async function init() {
  const response = await fetch("/api/app-config");
  state.config = await response.json();
  state.bodyHeightCm = state.config.anthropometrics.default_body_height_cm;
  refs.bodyHeightInput.value = state.bodyHeightCm.toFixed(1);

  state.keyframes = state.config.defaults.keyframes.map((keyframe) => ({
    id: keyframe.id,
    label: keyframe.label,
    time: keyframe.time,
    pose: deepClonePose(keyframe.pose),
  }));

  const lastId = state.keyframes[state.keyframes.length - 1]?.id || "kf-0";
  state.nextKeyframeId = Number.parseInt(lastId.split("-")[1] || "0", 10) + 1;
  state.selectedTarget = selectionMap[state.config.defaults.selected_segment] || selectionMap.shank;
  state.selectedKeyframeId = state.keyframes[0]?.id || null;
  ensureSelectedMilestone();
  bindEvents();
  recalculateState();
  restoreLayout();
  renderAll();
}

init().catch((error) => {
  console.error(error);
  updateInteractionStatus("Initialization failed");
});
