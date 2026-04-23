from __future__ import annotations


def render_app_page() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>2D Lower-Extremity Biomechanics Simulator</title>
  <link rel="stylesheet" href="/web/simulator.css">
</head>
<body>
  <div class="app-shell">
    <header class="app-header">
      <div class="header-copy">
        <span class="eyebrow">Interactive Laboratory</span>
        <h1>2D Lower-Extremity Biomechanics Simulator</h1>
        <p>Keyframe-driven posing, constrained inverse kinematics, and live lower-extremity analytics for the toes, foot, and lower leg.</p>
      </div>
      <div class="header-actions">
        <label class="height-field" for="bodyHeightInput">
          <span>Body Height</span>
          <input id="bodyHeightInput" type="number" min="120" max="230" step="0.5">
          <small>cm</small>
        </label>
        <div class="status-pill" id="interactionStatus">Ready</div>
      </div>
    </header>

    <main class="workspace" id="workspaceShell">
      <section class="panel left-panel">
        <div class="panel-header">
          <div>
            <h2>Time Milestones</h2>
            <p>Add, select, and edit keyframes that drive the interpolated motion.</p>
          </div>
        </div>
        <div class="panel-body">
          <div class="toolbar-grid">
            <button id="addKeyframeButton" type="button">Add Milestone</button>
            <button id="deleteKeyframeButton" type="button">Delete Selected</button>
          </div>

          <label class="field" for="selectedKeyframeTimeInput">
            <span>Selected Milestone Time</span>
            <input id="selectedKeyframeTimeInput" type="number" min="0" step="0.05">
          </label>

          <div class="keyframe-list" id="keyframeList"></div>

          <div class="instruction-card">
            <h3>Interaction</h3>
            <ul>
              <li>Left-click and drag to move the model or pose the chain.</li>
              <li>Right-click a segment or joint to select it for analytics plotting.</li>
              <li>Saved milestones are shown as ghost shadows in the viewport while you pose the current one.</li>
              <li>Edits are saved into the selected milestone immediately.</li>
            </ul>
          </div>
        </div>
      </section>

      <div class="divider divider-vertical divider-left" id="leftDivider" aria-hidden="true"></div>

      <section class="panel center-panel">
        <div class="panel-header">
          <div>
            <h2>Viewport</h2>
            <p>Rigid-body anatomical model with constrained lower-extremity posing.</p>
          </div>
          <div class="panel-header-meta">
            <div class="meta-pill">Selection <strong id="selectionLabel">Lower Leg</strong></div>
            <div class="meta-pill">Time <strong id="currentTimeLabel">0.00 s</strong></div>
          </div>
        </div>
        <div class="panel-body viewport-body">
          <div class="viewport-readouts">
            <div class="stat-chip">Left <strong id="leftSizeReadout">0 px</strong></div>
            <div class="stat-chip">Center <strong id="centerSizeReadout">0 px</strong></div>
            <div class="stat-chip">Right <strong id="rightSizeReadout">0 px</strong></div>
          </div>
          <div class="canvas-shell" id="viewportShell">
            <canvas id="viewportCanvas"></canvas>
          </div>
        </div>
      </section>

      <div class="divider divider-vertical divider-center" id="centerDivider" aria-hidden="true"></div>

      <section class="panel right-panel">
        <div class="panel-header">
          <div>
            <h2>Analytics</h2>
            <p>Real-time kinematic and kinetic proxies for the selected structure.</p>
          </div>
        </div>
        <div class="panel-body analytics-body">
          <div class="summary-grid" id="summaryGrid">
            <div class="summary-card">
              <small>Angle</small>
              <strong id="angleSummary">0.0 deg</strong>
            </div>
            <div class="summary-card">
              <small>Angular Velocity</small>
              <strong id="angularVelocitySummary">0.0 deg/s</strong>
            </div>
            <div class="summary-card">
              <small>Linear Speed</small>
              <strong id="linearSpeedSummary">0.0 px/s</strong>
            </div>
            <div class="summary-card">
              <small>Acceleration</small>
              <strong id="accelerationSummary">0.0 px/s^2</strong>
            </div>
          </div>

          <div class="chart-card">
            <div class="chart-header">
              <h3>Angle</h3>
              <span id="angleChartLabel">Orientation</span>
            </div>
            <canvas class="metric-chart" id="angleChart"></canvas>
          </div>

          <div class="chart-card">
            <div class="chart-header">
              <h3>Angular Velocity</h3>
              <span id="velocityChartLabel">First derivative</span>
            </div>
            <canvas class="metric-chart" id="velocityChart"></canvas>
          </div>

          <div class="chart-card">
            <div class="chart-header">
              <h3>Linear Speed</h3>
              <span id="speedChartLabel">Center of mass speed</span>
            </div>
            <canvas class="metric-chart" id="speedChart"></canvas>
          </div>
        </div>
      </section>

      <div class="divider divider-horizontal divider-bottom" id="bottomDivider" aria-hidden="true"></div>

      <section class="panel bottom-panel">
        <div class="panel-header">
          <div>
            <h2>Playback</h2>
            <p>Scrub the motion and play the Catmull-Rom interpolated animation between milestones.</p>
          </div>
        </div>
        <div class="panel-body">
          <div class="playback-toolbar">
            <button id="playButton" type="button">Play</button>
            <button id="pauseButton" type="button">Pause</button>
            <button id="stopButton" type="button">Stop</button>
            <div class="stat-chip">Bottom <strong id="bottomSizeReadout">0 px</strong></div>
            <div class="timeline-readout" id="timelineReadout">0.00 s / 0.00 s</div>
          </div>

          <div class="timeline-shell">
            <input id="timelineSlider" class="timeline-slider" type="range" min="0" max="1" step="0.001" value="0">
            <div class="timeline-markers" id="timelineMarkers"></div>
          </div>

          <div class="instruction-grid">
            <div class="instruction-card">
              <h3>Model Constraints</h3>
              <p>Lower leg, foot, and toes are rigid segments. The floor is enforced as a hard non-penetration boundary, while the chain itself remains otherwise free.</p>
            </div>
            <div class="instruction-card">
              <h3>Plot Logic</h3>
              <p>Charts update continuously using angle trajectories, angular velocity, linear speed, and derived acceleration from the interpolated pose sequence.</p>
            </div>
          </div>
        </div>
      </section>
    </main>
  </div>

  <script type="module" src="/web/simulator.js"></script>
</body>
</html>"""
