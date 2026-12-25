# CFOP Coach

A browser app that times your Rubik's cube solves with your webcam, tracks your moves, and reviews each CFOP stage
(cross → F2L pairs → 2-look OLL → 2-look PLL), suggesting shorter solutions where you lost moves.

```bash
npm install
npm run dev      # open the printed localhost URL in Chrome
npm test         # unit tests (cube model, solvers, analysis, simulated tracker)
```

Open `http://localhost:5173/?demo` to see the review screen with a made-up solve; no camera needed.

## Flow

1. **Scramble.** Shows a random 21-move scramble (held white on the bottom, green in front — change `SCRAMBLE_HOLD` in `src/cube/scramble.ts` to use another hold) and what the cube should
   look like afterwards. You can also paste your own.
2. **Verify.** Hold each face up anywhere in view; the purple grid locks onto it (or use the fixed center grid).
   Keep it steady for about half a second and it's **captured automatically**, then turn the cube to the next face as
   the instructions say. A face is only auto-captured when its center is the color asked for and it doesn't look like
   a face already captured; red/orange and white/yellow, easily confused before calibration, are told apart relative
   to whichever of the pair was captured first. Space or Capture still works, and auto-capture can be turned off. The
   scan doesn't depend on how each face was turned: a face captured sideways or upside down is turned to whichever of
   its four rotations best fits the scramble (keeping it as captured on a tie), and the review says which faces were
   turned. The scan is checked for a valid cube
   and compared sticker by sticker with the scramble; click any misread sticker to fix it. The scan also calibrates the
   sticker colors for move tracking.
3. **Solve.** Two start/stop modes, both stackmat-style:
   - **Hands anywhere** (default): rest both hands still wherever is comfortable until the clock turns green, lift
     to start, and put your hands back where they rested to stop.
   - **Pads**: two pads on the camera view; drag them anywhere and resize them with the corner dot (remembered).
   The space bar also works: hold and release to start, press any key to stop.
4. **Review.** Your solve is split into stages. For each stage you see your moves and time, a better solution, why it
   is better, and a 3D replay of both (powered by [cubing.js](https://js.cubing.net/cubing/)).

## How the review works

- **Cross.** An exact solver (full 24⁴ lookup table) gives the optimal cross. It also checks whether another color's cross
  was shorter, as a color-neutrality hint.
- **F2L.** For the pair you inserted, a search finds the shortest insertion that keeps the cross and the solved pairs
  intact. It is shown from the "slot at front-right" angle and ranked toward R/U-style algorithms. It also tells you
  when a different pair was cheaper at that point.
- **OLL / PLL.** The beginner 2-look algorithm sets: edges (line, L, dot), corners (Sune, Antisune, H, Pi,
  Headlights, T, Bowtie), corner permutation (T-perm, Y-perm), and edge permutation (Ua, Ub, H, Z). The case is
  recognized by simulation, with AUFs.
- An **example full CFOP solve** of the scramble is included.

## Move tracking: be aware

- **Camera (experimental).** A webcam only sees the faces pointed at it, and hands cover stickers, so moves can't be
  read directly. Two signals are combined:
  - **Motion cues** (`src/vision/motion.ts`): frame to frame, which stickers change. Each layer has its own pattern
    on the faces in view (U: the front's top row, the sides' top rows and the whole top face but its center; R: the
    right column; F: every front sticker but the center; y: everything), derived from the move permutations. A burst
    of motion is split into turns afterwards (best segmentation over the whole burst), and each turn tells the tracker
    which layer moved even when no colors could be read. Stickers under a finger (MediaPipe hand landmarks) are left
    out of both signals, and a face grid that jumps between frames isn't counted as motion.
  - **Readings** whenever the cube is still, each sticker voted over the last 3 frames. Between two quick turns, the
    stickers the second turn isn't moving already show how far the first went (R vs R' vs R2).

  The tracker keeps up to 600 guesses of the cube's state between readings; when a reading fits none of them, it
  replays the motion since the last good reading with a much wider search. Moves no motion accounts for cost extra,
  so a misread sticker no longer gets "explained" by invented moves. In simulation (fingers, misreads, blur, sides
  seen 60% of the time), a ~3 TPS solve at 30 fps is followed start to finish 8/8 times (the previous still-frame
  tracker: 0/8, losing track in the first 10%); at ~5 TPS with turns running into each other it follows about half
  of each solve. It still needs one face roughly toward the camera and even lighting.

  The review replays the whole solve in 3D on its real clock, rotations included, beside the camera recording.
  **Download tracking data** there saves what the tracker saw; `LOG=solve.json MOVES="what you did" npm run replay`
  replays it offline and says where it went wrong. `VIDEO=clip.mp4 FROM=2 TO=7 npm run replay-video` runs the whole
  pipeline on any video (needs ffmpeg).
- **Smart cube.** "Connect smart cube" uses Web Bluetooth through cubing.js (GAN, Giiker, and similar cubes, in Chrome).
  This gives exact move tracking.
- **Off.** Type your solution after the solve, like a cstimer reconstruction.

## Face detection

Faces are found by shape with [OpenCV.js](https://docs.opencv.org/4.x/d5/d10/tutorial_js_root.html), with the
cube's center colors used only to choose between faces and to orient the grid:

1. **Sticker candidates** come from two sources: edge outlines (any cube body) and blobs brighter than their
   surroundings (stickers on black plastic; flat backgrounds drop out). Kept outlines are compact and convex; squashed
   ones are allowed, since a face seen at an angle has flattened stickers.
2. **Each face separately.** Every sticker with two roughly perpendicular neighbours proposes a grid from its own
   neighbours, so the grid describes that sticker's face rather than the one next to it. Grid members must look like
   the seed (similar size and shape), and a 3×3 placement that would cover a sticker that doesn't fit it has slid
   onto another face. The best face is taken, its stickers removed, and the search repeated, so up to 3 visible
   faces are found. Hidden stickers (fingers, glare) are filled in from the fit; at least 5 of 9 must be visible.
3. **Centers pick and orient the face.** When part of a face is hidden, or two faces line up, the true placement can
   be one row or column over, and shape alone can't always tell. Centers never move, so during the scan the
   scramble says which center color should face the camera and which colors belong on each side. The scan picks
   the face (or runner-up placement) whose center best matches, and if a neighbouring face is visible, turns the grid
   so that face is on the side it belongs. Colors aren't calibrated yet, so centers already captured are used as
   references where possible, and a side is only trusted when one color is clearly nearest.

Frames are processed at 960 px wide on the scan screen (720 px while solving); stickers of a cube at arm's length
are too small at lower resolutions.

Results with `npm run detect`:

| Frames | Face found | Correct grid | With the center hint |
| --- | --- | --- | --- |
| 30 real webcam frames (solved cube, many angles and fingers) | 27 | 24 | 26 |
| 24 rendered frames | 24 | 24 | 24 |
| 60 hard rendered frames (steep angles, clutter, finger-like blobs) | 60 | 57 | 58 |

On the real frames, "correct" allows up to two stickers covered by fingers; those read as skin and need fixing on the
review screen (or move your fingers to the edges). The 3 real frames with no face had half the face covered or heavy
motion blur. OpenCV.js is about 10 MB and loads in the background the first time the scan or solve screen opens.

**Tuning on your own camera.** Use **Save frame** on the scan or solve screen to download what the camera sees.
Then:

```bash
mkdir frames && mv ~/Downloads/cube-*.png frames/
npm run detect          # writes annotated copies to frames/out/
SOLVED=1 DETECT_W=960 npm run detect   # frames of a solved cube: checks each face reads as one color
```

In the annotated copies, magenta dots are sticker candidates, the purple outline is the fitted face, and black dots
are the 9 sampling points.

## Layout

- `src/cube/model.ts`: facelet cube model; all moves (faces, wide, slices, rotations) derived from 3D geometry
- `src/cube/solver.ts`: cross / F2L searches, 2-look OLL/PLL tables
- `src/cube/analysis.ts`: stage segmentation, suggestions, tips
- `src/vision/`: OpenCV face detector (`stickers.ts`), color classification, color-based fallback finder, MediaPipe
  hands, start/stop logic, move tracker
- `src/ui/`: React screens
