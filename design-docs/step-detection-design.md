# Step Detection & Beat Accuracy Design

## Overview

**Goal**: Automatically detect when dancers step in a salsa video and calculate how accurately they step on beat.

**Business Value**: Users upload practice videos and get objective feedback on their timing accuracy. This helps them identify if they're consistently early/late or stepping on wrong beats.

**End-to-End Flow**:
1. User uploads salsa dance video
2. Backend detects beats in the audio (already implemented with librosa)
3. Backend detects foot positions in each video frame (MMPose / RTMW-x)
4. System identifies when steps occur (foot velocity analysis)
5. Steps are compared to beat timings to calculate accuracy score
6. Visual feedback shows foot highlights + accuracy metrics

---

## Technical Architecture

### Current State
- **Frontend**: React + Vite, renders video with `<video>` element
- **Backend**: FastAPI + librosa for beat detection
- **Beat Data Format**:
  ```json
  {
    "bpm": 180,
    "beats": [
      { "time": 0.334, "count": 1, "confidence": 0.9 },
      { "time": 0.667, "count": 2, "confidence": 0.88 }
    ]
  }
  ```

### Proposed Changes
- **Video Rendering**: Keep `<video>` element; layer a transparent `<canvas>` on top via CSS absolute positioning for overlay drawing
- **Pose Estimation**: Backend pose detection using MMPose + RTMW-x (133 keypoints including heel and toe tips); frontend receives keypoints as JSON and draws overlays only
- **Step Detection**: Calculate foot velocity per frame to identify step events
- **New Data Format**: Step events with timestamps that align with beat data

---

## Implementation Phases

### Phase 1: Foot Detection & Visualization

**Goal**: Upload a video and see persistent foot highlights on every dancer throughout the entire video — always on, not step-triggered. This lets you verify tracking quality before adding any step detection logic.

**Deliverables**:
- [ ] Add a new `/api/pose` endpoint to the FastAPI backend that accepts a video file and returns per-frame keypoints using MMPose + RTMW-x
- [ ] Add a transparent `<canvas>` absolutely positioned over the existing `<video>` in `VideoPlayer.jsx`
- [ ] Frontend receives keypoints JSON from backend and draws glowing highlights on foot keypoints (ankle + heel + toe) on the canvas overlay, every frame, for the full duration of the video
- [ ] Maintain existing VideoPlayer interface (props, video controls, currentTime access)

**Success Criteria**:
- ✅ Upload a salsa video and see foot highlights on every dancer for the entire video
- ✅ Highlights follow feet accurately when dancer moves
- ✅ Highlights are visible when scrubbing, pausing, or playing
- ✅ Video playback is smooth (no lag or frame drops)
- ✅ Beat counter component below video still works correctly

**Verification Steps**:
1. Upload a video with 1-2 dancers
2. Confirm highlights appear on both feet of each person from the first frame
3. Play the full video and verify highlights track feet throughout
4. Scrub to random timestamps and confirm highlights are correctly positioned
5. Verify existing beat counter stays synchronized

**Technical Decisions**:
- **Library**: MMPose + RTMW-x — first open-source model to exceed 70 mAP on COCO-Wholebody; provides 133 keypoints per person including ankle, heel, and individual toe tips (vs 17 keypoints in standard COCO models)
- **Processing**: Backend processes the full video file upfront before playback; frontend renders overlays from pre-computed keypoints JSON in sync with `video.currentTime`
- **Keypoints used**: Left/right ankle (27, 28), heel (29, 30), and foot index (31, 32) from the 133-keypoint wholebody skeleton
- **Canvas Size**: Match video's rendered display size (not intrinsic resolution); recalculate on resize
- **Performance Target**: Processing completes before user presses play; overlay rendering at native video framerate

**Dependencies**: None (builds on existing video upload)

---

### Phase 2: Foot Velocity Calculation

**Goal**: Calculate velocity for each detected foot to identify movement patterns.

**Deliverables**:
- [ ] Track foot position history (last N frames)
- [ ] Calculate velocity vector for each foot at each frame
- [ ] Store velocity data alongside pose keypoints
- [ ] Add debug visualization: display velocity magnitude as number or color gradient

**Success Criteria**:
- ✅ Velocity values update in real-time as video plays
- ✅ High velocity when foot is moving through air
- ✅ Low velocity (~0) when foot is planted on ground
- ✅ Velocity calculation accounts for video frame rate

**Verification Steps**:
1. Play video and watch velocity values/colors
2. Confirm velocity is HIGH during swing phase (foot in air)
3. Confirm velocity drops to NEAR-ZERO when foot lands
4. Test with videos at different frame rates (30fps vs 60fps)
5. Verify velocity units are consistent (pixels/second or similar)

**Technical Decisions**:
- **Window Size**: Calculate velocity over last 3-5 frames (balance smoothness vs responsiveness)
- **Units**: Pixels per second normalized by canvas size
- **Smoothing**: Apply simple moving average to reduce noise

**Dependencies**: Phase 1 must be complete (foot positions available)

---

### Phase 3: Step Event Detection

**Goal**: Identify discrete "step" events from continuous velocity data.

**Deliverables**:
- [ ] Define step detection algorithm (e.g., velocity threshold crossing)
- [ ] Detect when foot velocity drops below threshold (step starts)
- [ ] Detect when foot velocity rises above threshold (step ends)
- [ ] Generate timestamped step events: `{ foot: "left"|"right", startTime: 0.334, endTime: 0.667 }`
- [ ] Store step events in state for later comparison with beats

**Success Criteria**:
- ✅ Each physical step generates exactly one step event
- ✅ Step start time aligns with when foot contacts ground (visually verified)
- ✅ Step end time aligns with when foot lifts off ground
- ✅ No false positives (foot wiggle while planted shouldn't trigger new step)
- ✅ No missed steps (all visible steps are detected)

**Verification Steps**:
1. Play video and watch console logs of detected step events
2. Manually count steps in a 10-second clip
3. Confirm detected step count matches manual count
4. Verify step timestamps by pausing video at reported times
5. Test with different dance styles (quick vs slow footwork)

**Technical Decisions**:
- **Threshold**: Velocity < 10 pixels/sec = step (tune experimentally)
- **Debouncing**: Ignore velocity fluctuations within 100ms of last event
- **Minimum Step Duration**: Require 50ms minimum plant time to count as a step

**Data Format**:
```json
{
  "steps": [
    {
      "dancer": "person_0",
      "foot": "left",
      "startTime": 0.334,
      "endTime": 0.567,
      "position": { "x": 245, "y": 680 }
    }
  ]
}
```

**Dependencies**: Phase 2 must be complete (velocity data available)

---

### Phase 4: Step Highlighting Visualization

**Goal**: Switch from always-on foot highlights (Phase 1) to step-triggered highlights — feet light up on ground contact and go dark when lifted.

**Deliverables**:
- [ ] Replace always-on highlights with step-event-driven highlights: highlight active only during `startTime → endTime` of each step event
- [ ] Use distinct visual for left vs right foot (different colors or labels)
- [ ] Add legend showing what colors mean

**Success Criteria**:
- ✅ Highlight appears when foot lands, disappears when foot lifts
- ✅ Highlight follows foot position during the step
- ✅ Visual is clear and doesn't obscure the dancer
- ✅ Works for multiple dancers simultaneously

**Verification Steps**:
1. Play video and confirm highlights appear only on ground contact
2. Verify highlights disappear when foot lifts
3. Check that left and right feet have distinct visuals
4. Test with video of two dancers to ensure all steps are highlighted
5. Confirm highlights don't interfere with viewing the dance

**Technical Decisions**:
- **Highlight Style**: Glowing circle (larger radius than detection dot) + semi-transparent fill
- **Colors**: Left foot = green, right foot = blue
- **Size**: 2x the detection keypoint size

**Dependencies**: Phase 3 must be complete (step events detected)

---

### Phase 5: Dancer Filtering (Multi-Person Videos)

**Goal**: When multiple people are in frame, identify and track only the active dancer(s).

**Deliverables**:
- [ ] Detect all people in frame with pose estimation
- [ ] Calculate movement score for each person (total velocity over time window)
- [ ] Rank people by movement score
- [ ] Track only top 1-2 people (configurable)
- [ ] Add UI toggle to switch between tracked dancers

**Success Criteria**:
- ✅ In a video with dancer + stationary instructor, only dancer's steps are detected
- ✅ In a partner dance video, both partners' steps are detected
- ✅ Bystanders/audience members are ignored
- ✅ User can manually override auto-selection if needed

**Verification Steps**:
1. Upload video with 3+ people (1-2 dancing, others stationary)
2. Confirm only dancers are highlighted
3. Verify step detection only runs on selected dancers
4. Test manual override to switch tracked person
5. Ensure tracking is stable (doesn't jump between people mid-video)

**Technical Decisions**:
- **Movement Score**: Sum of all keypoint velocities over 5-second window
- **Auto-Select**: Track top 2 people by movement score
- **Re-evaluation**: Recalculate movement scores every 2 seconds
- **UI Control**: Dropdown to select which detected people to track

**Dependencies**: Phase 3 must be complete (need stable step detection to test filtering)

---

### Phase 6: Beat-Step Alignment & Accuracy Calculation

**Goal**: Compare detected step timings to beat timings and calculate accuracy score.

**Deliverables**:
- [ ] For each detected step, find nearest beat in beat grid
- [ ] Calculate time delta: `stepTime - nearestBeatTime`
- [ ] Classify step as "on beat" (±100ms window), "early", or "late"
- [ ] Generate overall accuracy score (% steps on beat)
- [ ] Generate per-count accuracy (how accurate on 1 vs 2 vs 3, etc.)
- [ ] Display accuracy metrics in UI (percentage + bar chart)

**Success Criteria**:
- ✅ Steps within ±100ms of beat are marked as accurate
- ✅ Overall accuracy percentage is displayed (e.g., "78% on beat")
- ✅ Per-count breakdown shows which beats user struggles with (e.g., "Beat 2: 60% accurate")
- ✅ Visual feedback during playback (green = on beat, yellow = close, red = off beat)
- ✅ Accuracy calculation accounts for salsa On2 timing (break on 2 and 6)

**Verification Steps**:
1. Upload a video where you know you stepped on beat
2. Confirm accuracy score is high (>90%)
3. Upload a video where you intentionally step off-beat
4. Confirm accuracy score drops and shows which beats were missed
5. Verify per-count breakdown matches your perception of which beats you struggled with
6. Test with multiple videos to ensure consistency

**Technical Decisions**:
- **On-Beat Window**: ±100ms tolerance (tune based on testing)
- **Scoring Formula**: `accuracy = (steps_on_beat / total_steps) * 100`
- **Per-Count Aggregation**: Group steps by nearest beat count (1-8) and calculate accuracy for each
- **Salsa On2 Context**: Expect break steps on beats 2 and 6 (optional: flag if breaks are off)

**Data Format**:
```json
{
  "accuracy": {
    "overall": 78.5,
    "by_count": {
      "1": 85.0,
      "2": 70.0,
      "3": 80.0,
      "4": 75.0,
      "5": 90.0,
      "6": 65.0,
      "7": 85.0,
      "8": 78.0
    },
    "step_details": [
      {
        "stepTime": 0.334,
        "nearestBeat": 0.334,
        "delta": 0.0,
        "onBeat": true,
        "count": 1
      }
    ]
  }
}
```

**Dependencies**: Phase 3 (step detection) + existing beat detection must both work

---

## Open Questions & Future Work

### To Decide Before Implementation
1. **Client-side vs Backend Processing**: **Decided — backend.**
   - Accuracy is the priority; RTMW-x requires Python/PyTorch and cannot run in a browser
   - Video is already uploaded to the backend for beat detection, so no additional upload cost
   - Frontend does zero ML — it only renders pre-computed keypoints from the API response

2. **Velocity Threshold Tuning**: What velocity value constitutes a "step"?
   - Will likely need experimentation with real videos
   - May vary by video resolution, camera distance, dancer speed
   - Consider making it user-configurable

3. **Frame Rate Handling**: How to handle videos at different frame rates?
   - Normalize velocity calculations by actual FPS
   - May need to interpolate if video is <30fps

### Future Enhancements (Post-Phase 6)
- **Step Type Classification**: Detect tap vs full step vs slide
- **Break Step Validation**: Automatically verify break steps happen on beats 2 & 6
- **Historical Tracking**: Save accuracy scores over time to show improvement
- **Comparison Mode**: Upload reference video of instructor and compare your timing
- **Audio Stem Separation**: Use Demucs to isolate percussion for better beat detection (if needed)

---

## Testing Strategy

### Per-Phase Testing
Each phase has verification steps listed above. Complete all verification steps before moving to next phase.

### Integration Testing (After Phase 6)
1. **End-to-End Test**: Upload video → get beat grid → detect steps → see accuracy score
2. **Edge Cases**:
   - Video with no dancers (should show 0 steps)
   - Video with stationary dancers (should detect few/no steps)
   - Very fast footwork (cha-cha-cha)
   - Dancer partially out of frame
   - Low-quality video (dark lighting, motion blur)
3. **Performance Test**:
   - 1080p video, 60fps, 3 minutes long
   - Should maintain smooth playback
   - Memory usage should stay stable

### Acceptance Criteria (Full Feature)
- ✅ Upload salsa dance video
- ✅ See beat counter (1-8) synchronized with music
- ✅ See foot highlights when steps are detected
- ✅ View accuracy score showing % of steps on beat
- ✅ Identify which beats (1-8) need improvement
- ✅ All processing completes within 30 seconds for 3-minute video

---

## Migration Path

### Existing Code Impact
- **VideoPlayer.jsx**: Additive change — wrap video in a relative-positioned container, add canvas sibling on top
- **App.jsx**: Add step data state alongside beat data
- **BeatCounter.jsx**: No changes (continues to work with existing beat grid)

### Backward Compatibility
- Keep existing beat grid format unchanged
- Step detection is additive (doesn't break existing beat counting feature)
- Can toggle step detection on/off if needed

---

## References
- MMPose GitHub: https://github.com/open-mmlab/mmpose
- RTMW paper (wholebody model): https://arxiv.org/html/2407.08634v1
- Salsa On2 timing: https://www.salsanewyork.com/on2-salsa/
