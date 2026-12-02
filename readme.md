# Limbus Gesture Arena
## Project Idea, Technical Specification & Implementation Roadmap

## 1. Project Overview

### 1.1 Project Idea

**Limbus Gesture Arena** is a real-time, two-player gesture-controlled combat game inspired by the visual style of *Limbus Company*.

The application uses a camera to capture players' hand movements and recognizes specific hand gestures through computer vision. Each player controls one character using gestures, with different gestures triggering different combat actions.

The game screen is divided into two sides:
- Player 1 controls the character on the left.
- Player 2 controls the character on the right.
- Each player uses one hand in front of the camera to control their character.
- Both players can interact and fight in real time.

The project combines:
1. Computer vision and real-time hand tracking.
2. Static hand gesture recognition.
3. Character animation and 2D game rendering.
4. Real-time combat mechanics.
5. An interactive game interface.

The primary objective is to build a functional and visually appealing game that demonstrates how computer vision can be integrated into an interactive application.

### 1.2 Core Gameplay

Each player has five gesture-controlled actions:

| Hand Gesture | Game Action | Behavior |
|---|---|---|
| One finger extended | Skill 1 | Trigger the first skill |
| Two fingers extended | Skill 2 | Trigger the second skill |
| Three fingers extended | Skill 3 | Trigger the third skill |
| Closed fist | Evade | Temporarily avoid incoming attacks |
| Open palm (five fingers) | Guard | Enter a defensive state while holding the gesture |

The three skills are offensive actions. When triggered, they play their corresponding character animation and deal damage to the opponent.

Evade provides temporary invulnerability or damage avoidance for a short period.

Guard is a sustained defensive action. The character remains in the guard state while the player maintains an open-palm gesture. Guard reduces incoming damage.

There is no requirement for a separate basic attack. The three skills are the primary offensive actions.

### 1.3 Game Objective

Both players start with a fixed amount of HP.

Players use their gestures to attack, defend, and evade. Each skill has its own damage value and cooldown.

The game ends when either player's HP reaches zero. A victory or defeat screen should be displayed, with an option to restart the match.

---

## 2. Character Assets

### 2.1 Available Resources

I already have extracted character assets from Limbus Company.

There are two playable characters. Each character has the following assets:

| Asset | Format | Purpose |
|---|---|---|
| idle | GIF | Default idle animation |
| skill1 | GIF | First skill animation |
| skill2 | GIF | Second skill animation |
| skill3 | GIF | Third skill animation |
| evade | PNG | Static evade image |
| guard | PNG | Static guard image |
| move | PNG | Static movement image |

All assets have transparent backgrounds.

Each character has an independent set of these resources.

### 2.2 Asset Requirements

The implementation should:
- Load GIF animations and play them with their original frame timing as closely as possible.
- Preserve transparency when rendering GIF and PNG assets.
- Support different image dimensions and animation frame counts.
- Scale character assets consistently for the game window.
- Support horizontal flipping so that the two characters can face each other.
- Avoid stretching or distorting character proportions.
- Handle animation transitions without visual glitches.

The GIF animations should be loaded and cached rather than repeatedly read from disk during gameplay.

The implementation must also correctly handle GIF frame composition and transparency. Some GIFs may store partial frame updates rather than complete independent frames.

### 2.3 Character Animation States

Each character should support the following states:

- `IDLE`
- `SKILL1`
- `SKILL2`
- `SKILL3`
- `EVADE`
- `GUARD`
- `MOVE`
- `DEFEATED`

Animation behavior:

| State | Animation Behavior |
|---|---|
| IDLE | Loop continuously |
| SKILL1 | Play once, then return to IDLE |
| SKILL2 | Play once, then return to IDLE |
| SKILL3 | Play once, then return to IDLE |
| EVADE | Display evade image for a short duration, then return to IDLE |
| GUARD | Display guard image continuously while guarding |
| MOVE | Display movement image during a movement action |
| DEFEATED | Display a final defeated state or stop normal actions |

Skill animations should not restart repeatedly while the same gesture is being held.

The animation controller should prevent incompatible actions from interrupting an animation unnecessarily. For example, a new skill should not restart the currently playing skill animation.

Evade may have higher priority than normal skill actions, depending on the combat logic.

---

## 3. Computer Vision and Gesture Recognition

### 3.1 Camera Input

The application should use a live camera feed to detect players' hands.

The camera should support two hands simultaneously:
- The hand on the left side of the camera view belongs to Player 1.
- The hand on the right side belongs to Player 2.

Each player controls one character with one hand.

The application should display a small camera preview or an independent vision window showing the detected hands and recognized gestures.

### 3.2 Hand Tracking

The hand tracking module should:
1. Capture frames from the camera.
2. Detect up to two hands simultaneously.
3. Extract hand landmarks.
4. Determine which player each hand belongs to.
5. Pass the landmark information to the gesture recognition module.

A hand tracking solution such as MediaPipe Hands is recommended, but alternatives are acceptable if they provide reliable real-time hand landmark detection.

### 3.3 Player Assignment

Player assignment should be based on the horizontal position of the wrist landmark.

- Left-side hand → Player 1.
- Right-side hand → Player 2.

The system should avoid frequent player switching when a hand is close to the center boundary.

A small buffer zone around the center of the camera view can help stabilize player assignment.

If only one hand is detected, the corresponding player should remain controllable while the other player stays idle.

If a hand disappears temporarily, the game should not generate unintended actions.

### 3.4 Gesture Recognition

The gesture recognition module should classify the following five gestures:

**Gesture 1: One Finger**
- Index finger extended.
- Other fingers folded.
- Trigger Skill 1.

**Gesture 2: Two Fingers**
- Index and middle fingers extended.
- Other fingers folded.
- Trigger Skill 2.

**Gesture 3: Three Fingers**
- Index, middle, and ring fingers extended.
- Other fingers folded.
- Trigger Skill 3.

**Gesture 4: Closed Fist**
- All fingers folded.
- Trigger Evade.

**Gesture 5: Open Palm**
- All five fingers extended.
- Enter Guard state.

The implementation should not rely exclusively on a simple comparison of landmark y-coordinates, because hand orientation and camera angle can affect recognition.

Use landmark geometry, relative distances, joint angles, or another suitable method to make gesture recognition more robust.

### 3.5 Gesture Stabilization and Action Triggering

The system must prevent accidental repeated actions caused by noisy hand tracking.

Recommended approach:

1. Recognize a candidate gesture in each frame.
2. Confirm the gesture only after it remains stable for approximately 3–5 consecutive frames.
3. Trigger the corresponding action.
4. Require the player to release the gesture or return to a neutral state before triggering another action of the same type.

For offensive skills and evade, use a trigger-once mechanism rather than continuously triggering actions while a gesture is held.

For Guard, use a continuous state:
- Open palm detected and confirmed → Enter Guard.
- Open palm no longer detected → Exit Guard.

The implementation should distinguish between:
- Gesture recognition.
- Gesture confirmation.
- Action triggering.
- Action cooldown or release.

---

## 4. Combat System

### 4.1 Basic Rules

Both players start with the same maximum HP.

The combat system should manage:
- Player HP.
- Skill damage.
- Skill cooldowns.
- Guard damage reduction.
- Evade duration and invulnerability.
- Match state and victory conditions.

Suggested initial configuration:

| Parameter | Example Value |
|---|---:|
| Maximum HP | 100 |
| Skill 1 Damage | 15 |
| Skill 2 Damage | 25 |
| Skill 3 Damage | 35 |
| Guard Damage Reduction | 70% |
| Evade Duration | 0.6 seconds |

These are initial testing values and should be configurable.

Each skill should have its own cooldown. Suggested initial cooldowns:

| Action | Example Cooldown |
|---|---:|
| Skill 1 | 1.0 seconds |
| Skill 2 | 2.0 seconds |
| Skill 3 | 4.0 seconds |
| Evade | 2.0 seconds |

All timing and damage parameters should be centralized in a configuration file rather than hardcoded throughout the game logic.

### 4.2 Attack Logic

When a player successfully triggers a skill:

1. Check whether the player is alive.
2. Check whether the skill is available and not on cooldown.
3. Play the corresponding skill animation.
4. Calculate the damage.
5. Apply the damage to the opponent, considering their current defensive state.
6. Update the opponent's HP.
7. Start the skill cooldown.

For the initial version, attacks can be treated as automatically hitting the opponent. Complex hitboxes, collision detection, and projectile mechanics are not necessary.

### 4.3 Guard Logic

When a player maintains an open palm:
- The character enters the GUARD state.
- Incoming damage is reduced according to the configured reduction percentage.
- The character returns to IDLE when the player releases the gesture.

Guard should not prevent the player from receiving all damage.

### 4.4 Evade Logic

When a player makes a closed fist:
- Trigger the EVADE action if it is available.
- Play the evade image for a short duration.
- Temporarily activate an invulnerability window.
- Incoming attacks during this window should be ignored.
- After the evade duration, return to IDLE.

The evade cooldown should prevent repeated evades from being triggered continuously.

### 4.5 Victory Condition

When a player's HP reaches zero:
- Set their state to DEFEATED.
- Stop accepting their combat actions.
- Display the winner.
- Provide a restart button.

The game should have clear states such as:

- `MENU`
- `PLAYING`
- `GAME_OVER`

---

## 5. User Interface and Visual Design

The game should have a clear 2D battle interface inspired by Limbus Company's visual style.

### 5.1 Main Battle Screen

The screen should contain:

- Player 1 character on the left.
- Player 2 character on the right.
- HP bars for both players.
- Character names or player labels.
- Skill cooldown indicators.
- Visual feedback when a skill is triggered.
- A clear indication of the current defensive state.

The characters should face each other.

The camera preview should be displayed separately or in a small area of the main interface, rather than taking up most of the game screen.

### 5.2 Start and End Screens

The application should provide:

**Start Screen**
- Game title.
- Start button.
- Basic gesture instructions.
- Character selection if practical.

**Game Over Screen**
- Winner announcement.
- Final HP or match result.
- Restart button.

A simple but consistent visual style is preferable to a complicated interface that takes too much time to implement.

### 5.3 Debug Interface

During development, provide a debug mode that displays:
- Detected hand landmarks.
- Player assignment.
- Recognized gesture.
- Gesture confidence or stability status, if available.
- Current character state.
- Skill cooldown information.

This will make it easier to identify problems with gesture recognition and game logic.

Keyboard controls may also be implemented as a fallback for testing. However, the main gameplay must use camera-based gesture recognition.

---

## 6. Recommended Technology Stack

The course does not restrict programming languages or libraries. The implementation agent can choose the most suitable technology stack.

The following is my recommended option:

| Component | Recommended Technology | Purpose |
|---|---|---|
| Programming Language | Python | Main application logic |
| Computer Vision | OpenCV | Camera input and image processing |
| Hand Tracking | MediaPipe | Real-time hand landmark detection |
| Game Rendering | Pygame | 2D game window and rendering |
| Image Processing | Pillow | GIF decoding and image handling |
| Numerical Operations | NumPy | Landmark calculations and geometry |

This combination is recommended because it provides a relatively straightforward way to integrate computer vision, hand tracking, image processing, and 2D game rendering.

However, the agent may consider other options:

- JavaScript with MediaPipe and HTML5 Canvas.
- Unity with an appropriate hand tracking integration.
- Other Python game frameworks.

The final technology choice should prioritize:
1. Reliable real-time camera processing.
2. Stable hand tracking.
3. Easy GIF and transparent PNG rendering.
4. Smooth animation playback.
5. Reasonable development complexity.
6. A clear and maintainable code structure.

Avoid introducing unnecessary frameworks or complex dependencies.

---

## 7. Proposed Software Architecture

The application should be modular. Computer vision, gesture recognition, character animation, combat logic, and UI should be separated.

A possible architecture is:

```text
LimbusGestureArena/
│
├── main.py
│
├── vision/
│   ├── camera.py
│   ├── hand_detector.py
│   ├── gesture_recognizer.py
│   └── player_assignment.py
│
├── game/
│   ├── game_controller.py
│   ├── battle_system.py
│   ├── character.py
│   ├── animation_controller.py
│   └── game_state.py
│
├── ui/
│   ├── battle_ui.py
│   ├── menu.py
│   └── debug_ui.py
│
├── assets/
│   └── characters/
│       ├── character_a/
│       │   ├── idle.gif
│       │   ├── skill1.gif
│       │   ├── skill2.gif
│       │   ├── skill3.gif
│       │   ├── evade.png
│       │   ├── guard.png
│       │   └── move.png
│       │
│       └── character_b/
│           ├── idle.gif
│           ├── skill1.gif
│           ├── skill2.gif
│           ├── skill3.gif
│           ├── evade.png
│           ├── guard.png
│           └── move.png
│
├── config/
│   └── settings.py
│
├── requirements.txt
└── README.md
```

This is a suggested structure. The agent may modify it if another architecture is more appropriate.

Important design requirements:
- Both characters should use the same Character class.
- Character-specific assets and combat parameters should be configurable.
- The animation controller should be independent of the combat system.
- The gesture recognizer should output structured gesture events rather than directly modifying game objects.
- The game controller should coordinate input, combat, animation, and rendering.
- Avoid putting the entire application into one large Python file.

---

## 8. Implementation Roadmap

The project should be implemented incrementally. Each stage must produce a working result before moving to the next stage.

### Phase 1: Project Setup and Asset Inspection

**Goal:** Verify that the available character assets can be loaded and rendered correctly.

Tasks:
1. Inspect the existing asset directories.
2. Identify all GIF and PNG files for both characters.
3. Check image dimensions, frame counts, frame durations, and transparency.
4. Implement a GIF loading utility.
5. Implement a static PNG loading utility.
6. Test scaling and horizontal flipping.
7. Build a basic animation preview window.

The preview window should allow keyboard switching:

| Key | Action |
|---|---|
| 1 | Idle |
| 2 | Skill 1 |
| 3 | Skill 2 |
| 4 | Skill 3 |
| G | Guard |
| E | Evade |
| M | Move |

Display both characters in the same window if possible.

**Deliverable:** A working character animation previewer.

**Acceptance Criteria:**
- All character assets load successfully.
- GIF animations play at reasonable speeds.
- Transparent backgrounds are preserved.
- Static images render correctly.
- Characters can be scaled and flipped.
- Switching between animations does not cause major visual glitches.

Do not implement the camera or combat system yet.

### Phase 2: Camera and Hand Tracking

**Goal:** Detect two hands in real time.

Tasks:
1. Initialize the camera.
2. Capture video frames.
3. Integrate a hand tracking solution.
4. Detect up to two hands simultaneously.
5. Extract hand landmarks.
6. Display landmarks and hand tracking results.
7. Assign hands to Player 1 and Player 2 based on horizontal position.

**Deliverable:** A real-time camera and hand tracking demo.

**Acceptance Criteria:**
- The camera runs continuously.
- Both hands can be detected simultaneously.
- The left and right hands are assigned consistently.
- Temporary tracking loss does not crash the application.
- The camera frame rate is sufficient for responsive interaction.

### Phase 3: Gesture Recognition

**Goal:** Recognize the five required gestures reliably.

Tasks:
1. Implement finger extension detection.
2. Classify one-finger, two-finger, three-finger, closed-fist, and open-palm gestures.
3. Add multi-frame gesture stabilization.
4. Implement gesture release detection.
5. Add action triggering and cooldown/debounce logic.
6. Display the recognized gesture for each player.

**Deliverable:** A gesture recognition demo for two players.

**Acceptance Criteria:**
- All five gestures can be recognized.
- Each player's gestures are processed independently.
- A held skill gesture does not repeatedly trigger the skill.
- Guard remains active while the open palm is held.
- Gesture transitions do not frequently generate false actions.

### Phase 4: Character Animation System

**Goal:** Connect gesture events to character animations.

Tasks:
1. Implement a reusable Character class.
2. Implement an animation state controller.
3. Connect gesture events to the corresponding character actions.
4. Implement animation completion and state transitions.
5. Implement guard and evade states.
6. Support two characters simultaneously.

**Deliverable:** Two characters whose animations respond to real-time gestures.

**Acceptance Criteria:**
- Each gesture triggers the correct character action.
- Both characters can act independently.
- Skill animations play once and return to idle.
- Guard remains active while the gesture is maintained.
- Evade returns to idle after its duration.
- Incompatible animation transitions are handled correctly.

### Phase 5: Combat System

**Goal:** Implement the actual two-player combat mechanics.

Tasks:
1. Add player HP.
2. Implement skill damage.
3. Implement skill cooldowns.
4. Implement guard damage reduction.
5. Implement evade invulnerability.
6. Add victory and defeat conditions.
7. Add match restart functionality.

**Deliverable:** A playable two-player gesture-controlled combat prototype.

**Acceptance Criteria:**
- Skills deal damage to the opponent.
- Cooldowns work correctly.
- Guard reduces incoming damage.
- Evade prevents damage during its active window.
- HP updates correctly.
- The match ends when a player's HP reaches zero.
- Players can restart a match.

### Phase 6: Game UI and Integration

**Goal:** Integrate all components into a complete application.

Tasks:
1. Implement the start screen.
2. Implement the main battle interface.
3. Add HP bars and cooldown indicators.
4. Add character labels and action feedback.
5. Add game-over and restart screens.
6. Integrate the camera preview or debug window.
7. Improve layout, scaling, and visual consistency.

**Deliverable:** A complete interactive game.

### Phase 7: Testing and Finalization

**Goal:** Ensure the application is stable and ready for demonstration.

Tasks:
1. Test different hand positions and camera angles.
2. Test both players performing gestures simultaneously.
3. Test rapid gesture transitions.
4. Test temporary hand tracking loss.
5. Test animation transitions and cooldowns.
6. Test game restart behavior.
7. Optimize rendering and camera performance.
8. Document installation and execution instructions.
9. Record a demonstration video.

**Deliverable:** Final source code, resources, documentation, and demonstration video.

---

## 9. Development Priorities and Scope Control

The project should prioritize a complete and stable core experience over excessive visual complexity.

### Must-Have Features

- Real-time camera input.
- Two-hand detection.
- Independent control for two players.
- Five gesture categories.
- Character GIF and PNG animation rendering.
- Three offensive skills.
- Guard and evade mechanics.
- HP and cooldown system.
- Victory and restart functionality.
- A functional game interface.

### Optional Features

Only consider these after the core gameplay works:

- Character selection.
- Different combat attributes for different characters.
- More sophisticated movement.
- Sound effects and background music.
- Additional visual effects.
- More advanced combat animations.
- Match statistics.

Do not spend significant development time searching for or creating additional visual effects. The currently available character assets are sufficient for the initial implementation.

The `MOVE` asset can be incorporated as a simple movement or transition animation if appropriate, but it is not essential to the core gesture-control mechanics.

Avoid implementing complicated collision detection, networking, multiplayer over the internet, or advanced physics unless the basic game is already complete.

---

## 10. Expected Final Deliverables

The final project should include:

1. **Runnable Application**
   - A complete two-player gesture-controlled game.
   - Camera-based gesture recognition.
   - Character animations and combat mechanics.

2. **Source Code**
   - Modular and readable source code.
   - Dependencies and installation instructions.
   - Configuration files for combat parameters and asset paths.

3. **Project Documentation**
   - Project overview and objectives.
   - Main application features.
   - Instructions for using the application.
   - Technical implementation details.
   - Explanation of the computer vision and gesture recognition methods.
   - Known limitations.

4. **Demonstration Video**
   - Show the application running.
   - Demonstrate the five gestures.
   - Show both players interacting.
   - Demonstrate combat, HP updates, and victory conditions.

---

## 11. Instructions to the Coding Agent

Please act as the primary software engineer responsible for implementing this project.

Before writing the full application:

1. Inspect the available project workspace and character asset directories.
2. Identify the actual asset filenames, formats, dimensions, and animation properties.
3. Evaluate the most suitable technology stack. The course does not impose any language or library restrictions.
4. Propose a practical architecture and implementation plan.
5. Identify potential technical risks, especially GIF animation handling, real-time hand tracking, and gesture stability.

Then implement the project incrementally according to the roadmap.

**Important implementation requirements:**

- Do not assume asset filenames or paths without inspecting the actual files.
- Do not replace the provided character assets with placeholder characters unless necessary for an isolated test.
- Do not skip the animation preview stage.
- Do not implement all modules in one large file.
- Keep computer vision, gesture recognition, animation, combat logic, and UI modular.
- Make the main application runnable at every major development milestone.
- Provide clear instructions for installing dependencies and running the application.
- Use keyboard-based debug controls where useful, but do not treat keyboard input as a replacement for the required gesture recognition.
- If a technical issue requires changing the proposed architecture, explain the reason before making substantial changes.
- Prioritize a working end-to-end prototype before optional features.

**The first task is to inspect the assets and implement Phase 1: Project Setup and Asset Inspection. Do not immediately start implementing the entire game.**

## Phase 1 Implementation Status

The preview loads both characters from `preprocessed_assets/character_a` and `preprocessed_assets/character_b`. The preprocessing scale for each character is calculated from its Idle GIF's first-frame body height and shared by all its actions. `CharacterRenderer` scales each action's visible bounds proportionally to a configurable 400-pixel character height. Character A's Guard uses a 1.2 scale factor, and its Skill 1 and Skill 3 use 1.5; Move uses a 0.87 scale factor to account for its forward-leaning pose. The renderer expands the shared transparent canvas as needed while preserving the bottom-center ground anchor. The canvas uses separate configurable top/bottom padding; optional per-state offsets and scale factors are supported. GIF frames in a clip are normalized from the clip's union bounding box to avoid per-frame scaling jitter. The preview has clickable action buttons as well as keyboard controls. Skill animations and Evade return to Idle when their preview finishes; Guard and Move remain visible until another state is selected. Press `F` to flip the character horizontally.

The asset inspection command checks and reports every supplied image for both characters:

```powershell
python -m pip install -r requirements.txt
python inspect_assets.py
```

Start the character preview with:

```powershell
python main.py
```

Preview controls: switch between characters A and B with `C` or the on-screen `Switch [C]` button. Each character has one Skill 3 animation. Click an on-screen action button or press `1` Idle, `2` Skill 1, `3` Skill 2, `4` Skill 3, `G` Guard, `E` Evade, or `M` Move. Press `F` or click the on-screen `Flip [F]` button to toggle horizontal mirroring; the facing label and button highlight show the current direction. Press `Esc` to quit. Guard and Move use their static PNGs until another state is selected; Evade uses its static PNG for 0.6 seconds, then returns to Idle.

Run the focused asset-loader checks with `python -m pytest -q`. The camera, hand tracking, gesture recognition, and combat system are intentionally not part of Phase 1.

## Phase 2 Implementation Status

The camera hand-tracking demo uses OpenCV to capture and mirror the live camera feed and MediaPipe Hands to detect up to two hands. It draws each detected hand's landmarks and connections, reports Player 1 / Player 2 status and capture FPS, and assigns two hands by horizontal position. A single hand is assigned using a center buffer and keeps its most recent player assignment while it is inside that buffer. Missing hand detections produce an empty result without interrupting the camera loop. Press `Q` or `Esc` to quit.

Install the camera and hand-tracking dependencies with:

```powershell
python -m pip install -r requirements.txt
```

Start the live demo with:

```powershell
python camera_demo.py
```

If the default camera cannot be opened, select another device index with `python camera_demo.py --camera-index 1`. The existing `python main.py` command continues to launch the Phase 1 animation preview. Run the tests with `python -m pytest -q`.

The camera tracking demo and player assignment tests are implemented. Gesture recognition and combat are still planned for later phases; physical camera availability and live detection performance depend on the machine running the demo.

## Phase 3 Implementation Status

`gesture_recognition.py` classifies the five required gestures from 21 hand landmarks using joint angles and fingertip straightness ratios, so finger-extension checks do not depend on the hand pointing upward and a straight PIP joint with a curled fingertip is not counted as extended. The thumb also needs to extend away from the index-finger base; this lets a closed fist with its thumb laid across the palm register as Evade without confusing it with a thumbs-up. Unsupported or incomplete landmark shapes are treated as neutral. Recognition is stabilized over four consecutive frames, while gesture release (including a temporarily missing hand) is confirmed over three frames. Each player has independent stable state and action cooldowns. Skill and Evade actions emit a single trigger on gesture entry; holding the gesture does not repeat it. Guard stays active while the stabilized open-palm gesture remains held.

The camera demo displays each player's stabilized gesture, Guard-active state, whether a skill/Evade entry triggered or was blocked by its cooldown, and a raw `T I M R P` finger-extension diagnostic (`1` means extended). Default cooldowns are one second for each skill and 0.75 seconds for Evade; `GestureController` allows these values and frame thresholds to be configured. Run the existing two-player demo with `python camera_demo.py`; the camera and dependency setup from Phase 2 remain unchanged. Run all checks with `python -m pytest -q`.

The classifier, per-player stabilization, release handling, and debounced action events are implemented and covered by tests. Gesture recognition has been validated with synthetic landmark poses; recognition accuracy and transition stability still need to be evaluated with real hands and the target camera. Character animations and combat effects remain for later phases.

## Phase 4 Implementation Status

The reusable `Character` controller in `character.py` owns animation state, advances GIF frames using their stored frame durations, returns completed skills to Idle, keeps Guard active until a stabilized Guard release, and displays the Evade sprite for 0.6 seconds. Skills and Evade are triggered only by accepted gesture-entry events. A one-shot animation is not restarted or interrupted by another skill; Guard input received during a one-shot is remembered and becomes active when that animation finishes.

Run the two-character gesture demo with:

```powershell
python character_demo.py
```

Player 1's left-side hand controls Character A, and Player 2's right-side hand controls Character B. The camera feed and landmark overlays appear in a separate window, while the Pygame window displays both characters and their independent animation and gesture states. Character B faces left. When two or more hands are detected, a non-blocking warning is shown and the demo continues; only the leftmost and rightmost hands are assigned when extra hands are present. Use `Q` or `Esc` to quit. For animation checks without a camera, `python main.py` still opens the asset preview; its number, `G`, `E`, and `M` keys are debug controls, not a replacement for gesture input.

Debug input is available independently: Player 1 uses `1` Idle, `2`-`4` Skills, `G` Guard, `E` Evade, and `M` Move; Player 2 uses numpad `1` Idle, numpad `2`-`4` Skills, numpad `5` Guard, numpad `6` Evade, and numpad `7` Move. Gesture recognition for both players is stabilized and cooldown-controlled independently. Both players' animation routing and independent debug controls are covered by tests. Combat effects remain part of a later phase.

### Offline Asset Preprocessing

To create normalized copies of all character PNG and GIF files without changing the source assets:

```powershell
python preprocess_assets.py
```

By default, the script writes processed assets under `preprocessed_assets/` and creates `preprocessed_assets/preprocessing_preview.png`. It estimates body bounds by removing thin alpha-mask details such as weapon tips. Each character uses one uniform scale for every PNG and GIF, calibrated from its Idle GIF's frame-0 body height; every action preserves that shared scale. To reprocess only one character and reuse the other character's existing outputs in the preview, run:

```powershell
python preprocess_assets.py --characters character_a
```

When a character is not selected, its existing processed copies are reused in the comparison preview. GIF frames are fully decoded and retain their timing and transparency. The preview shows each GIF's first frame and aligns estimated body-foot anchors; labels include measured body height and the applied scale.

Options: `--target-height 400`, `--asset-root PATH`, and `--output-root PATH`. The script rejects output directories that overlap the source asset directory.

At the end of each phase, report:
- What has been implemented.
- Which files have been created or modified.
- How to run and test the current version.
- Which acceptance criteria have been satisfied.
- What remains to be completed.
