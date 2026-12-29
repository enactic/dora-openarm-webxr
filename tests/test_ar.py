# Copyright 2026 Enactic, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run static/ar.js in Node.js against a fake XR session."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

AR_JS = Path(__file__).parents[1] / "src" / "dora_openarm_webxr" / "static" / "ar.js"

# GitHub's runners have Node.js, so a missing one there is a failure
# rather than a silently skipped test.
pytestmark = pytest.mark.skipif(
    shutil.which("node") is None and "CI" not in os.environ,
    reason="Node.js is required",
)

# ar.js only imports these, so replacing them leaves ar.js itself as is.
STUBS = {
    "package.json": '{"type": "module"}',
    "connection.js": """
export const frames = [];
export const connect = async () => ({
  calibration: { enabled: false },
  configuration: { view: "none", session: { mode: "immersive-ar" } },
  tracks: {},
  onCalibrationResult() {},
  onClose() {},
  sendControl() {},
  sendFrame: (frame) => frames.push(frame),
});
""",
    "instructions.js": "export const createInstructionPanel = () => null;",
    "panel.js": "export const createCameraPanel = () => null;",
    "stereo.js": "export const createStereoPanel = () => null;",
}

# Starts a session, runs two XR frames and prints what ar.js sent. Two,
# because an error in a frame stops ar.js from requesting the next one.
DRIVER = """
import { frames } from "./connection.js";

const { profiles, buttonCount } = JSON.parse(process.argv[2]);
const source = (handedness) => ({
  handedness,
  profiles,
  targetRaySpace: {},
  gamepad: {
    mapping: "xr-standard",
    axes: [0, 0, 0.5, -0.5],
    buttons: Array.from({ length: buttonCount }, (_, i) => ({
      pressed: i === 4,
      value: i === 0 ? 0.75 : i === 1 ? 0.25 : 0,
    })),
  },
});
const transform = {
  position: { x: 0, y: 0, z: 0 },
  orientation: { x: 0, y: 0, z: 0, w: 1 },
};
const xrFrame = {
  getPose: () => ({ transform }),
  getViewerPose: () => ({ transform }),
};
const callbacks = [];
const session = {
  inputSources: [source("right"), source("left")],
  addEventListener() {},
  updateRenderState() {},
  requestReferenceSpace: async () => ({}),
  requestAnimationFrame: (callback) => callbacks.push(callback),
};
let start = null;
const element = {
  addEventListener: (_, listener) => {
    start = listener;
  },
};
globalThis.document = {
  createElement: () => ({ getContext: () => ({}) }),
  getElementById: () => element,
};
globalThis.XRWebGLLayer = class {};
Object.defineProperty(globalThis, "navigator", {
  value: {
    xr: {
      isSessionSupported: async () => true,
      requestSession: async () => session,
    },
  },
});

const settle = () => new Promise((resolve) => setTimeout(resolve));
await import("./ar.js");
await settle();
start();
await settle();
for (let time = 0; time < 2; time++) {
  callbacks.shift()(time, xrFrame);
}
console.log(JSON.stringify(frames));
"""

BUTTONS = {"button_a", "button_b", "button_x", "button_y"}
ANALOG = {"trigger_right", "trigger_left", "grip_right", "grip_left"}
GENERIC = "generic-trigger-squeeze-thumbstick"


def _send_frame(tmp_path, profiles, button_count):
    """Return the frame ar.js sends for a pair of such controllers."""
    for name, content in STUBS.items():
        (tmp_path / name).write_text(content)
    (tmp_path / "driver.js").write_text(DRIVER)
    shutil.copy(AR_JS, tmp_path / "ar.js")
    controller = json.dumps({"profiles": profiles, "buttonCount": button_count})
    result = subprocess.run(
        ["node", "driver.js", controller],
        cwd=tmp_path,
        capture_output=True,
        check=False,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    frames = json.loads(result.stdout)
    assert len(frames) == 2
    return frames[-1]


@pytest.mark.parametrize(
    "profiles",
    [
        # The known names are enough by themselves.
        ["pico-4u"],
        ["meta-quest-touch-plus"],
        ["oculus-touch-v3"],
        # The others are recognized by the generic profile they fall back to.
        ["oculus-touch", GENERIC],
        ["some-future-controller", GENERIC],
    ],
)
def test_controller(tmp_path, profiles):
    frame = _send_frame(tmp_path, profiles, 7)
    assert (ANALOG | BUTTONS) <= frame.keys()
    assert frame["trigger_right"] == 0.75
    assert frame["grip_left"] == 0.25
    assert (frame["button_a"], frame["button_b"]) == (True, False)
    assert (frame["button_x"], frame["button_y"]) == (True, False)


@pytest.mark.parametrize(
    "profiles, button_count",
    [
        # Bare hands on Quest: xr-standard too, but the buttons are gestures.
        (["oculus-hand", "generic-hand", "generic-hand-select"], 10),
        # Bare hands on Chromium.
        (
            ["generic-hand-select-grasp", "generic-hand", "generic-trigger-squeeze"],
            6,
        ),
        # The generic layout alone does not promise A/B and X/Y.
        ([GENERIC], 4),
    ],
)
def test_not_a_known_layout(tmp_path, profiles, button_count):
    # Without a trigger the node keeps the arm still.
    frame = _send_frame(tmp_path, profiles, button_count)
    assert "pose_right" in frame
    assert not (ANALOG | BUTTONS) & frame.keys()
