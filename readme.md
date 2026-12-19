# Limbus Gesture Arena

Limbus Gesture Arena is a small two-player game controlled with hand gestures. It uses a webcam to track both players' hands, then plays character animations as the players choose and resolve actions.

The project also includes a tool for extracting effects from gameplay footage and compositing them onto character skill GIFs.

## Run the game

Install the packages listed in `requirements.txt`:

```powershell
python -m pip install -r requirements.txt
```

Start the five-slot battle demo:

```powershell
python battle_demo.py
```

`battle_demo.py` is the main game entry point. The game needs a webcam and the processed character images in `preprocessed_assets/character_a` and `preprocessed_assets/character_b`.

To use a different camera, pass its device index. Lower starting HP makes a short demo easier to record:

```powershell
python battle_demo.py --camera-index 1
python battle_demo.py --demo-hp 30
```

By default, the game is in dual-player mode. The hand on the left side of the camera image controls Player 1; the hand on the right controls Player 2. To use one hand and switch the controlled player with Tab:

```powershell
python battle_demo.py --input-mode single
```

## Gestures and battle rules

| Gesture | Action |
|---|---|
| Index finger extended; other three fingers folded | Skill 1 |
| Index and middle fingers extended | Skill 2 |
| Index, middle, and ring fingers extended | Skill 3 |
| Closed fist | Evade |
| Open hand | Guard |

For Skill 1, the thumb is ignored. This lets the gesture work when the thumb is not fully folded.

At the start of each round, each player gets five skill candidates. The chance of drawing Skill 1, 2, or 3 is 60%, 25%, or 15%. Selecting a skill uses one matching candidate. Evade and Guard also take up a slot, but do not use a skill candidate.

Both players share a 30-second planning period. Actions are resolved in slot order. Skills deal 1, 2, and 10 damage respectively. When two skills meet, equal skills have an even chance to win; higher skills have better odds. Evade has a 100% chance to avoid Skill 1, 40% against Skill 2, and 10% against Skill 3. Guard absorbs up to 2 damage in that slot.

During the game:

- Press **Enter** or **Space** to finish planning early. Unfilled slots stay empty.
- Press **R** after a match ends to start again.
- Press **Q** or **Esc** to quit.
- For keyboard testing in dual mode, **1**, **2**, **3** select Player 1's skills; **Numpad 1**, **2**, **3** select Player 2's skills.

## Other demos

The animation preview can be started without a camera:

```powershell
python main.py
```

It lets you check the character animations and flip the preview with **F**. For the live hand-tracking demo without the battle rules:

```powershell
python camera_demo.py
```

The isolated Skill 1 diagnostic page shows the index-finger measurements and why a pose was rejected:

```powershell
python -m skill1_gesture_test.test_page
```

## Effect extraction

`effect_extractor.py` is an offline tool; it is not needed to run the game. It compares video frames with a pre-action background, filters changed pixels, aligns candidate effect frames to a character GIF, and writes an effect GIF, a merged preview, and an extraction report.

Run it first without a time range to create contact sheets:

```powershell
python effect_extractor.py --gif "path\to\skill.gif" --video "path\to\gameplay.mp4" --output-dir "effect_work"
```

After checking the contact sheets, provide the action's start and end times:

```powershell
python effect_extractor.py --gif "path\to\skill.gif" --video "path\to\gameplay.mp4" --output-dir "effect_work" --start-sec 2.4 --end-sec 4.1
```

For difficult clips, the tool accepts a video region (`--video-roi`), GIF/video timing anchors (`--timeline-anchor`), per-action thresholds, effect-free GIF intervals (`--gif-effect-gap-ms`), and a mirror point (`--mirror-video-from-gif-ms`). The anchors and thresholds need to be checked against the source footage. Camera movement, cuts, and nearby characters can leave unwanted pixels in the extracted layer; this tool does not perform semantic person segmentation.

## Tests

Run the test suite from the project directory:

```powershell
python -m pytest -q
```
