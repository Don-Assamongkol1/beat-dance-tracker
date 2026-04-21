# Potential Optimizations: Dancer Identification Pipeline

Improvements ranked roughly by impact-to-effort ratio.

---

## 1. Upgrade OSNet x0_25 → OSNet x1_0

**Pipeline step:** Appearance embedding extraction (`extract_embedding`)

**Impact: Medium.** x0_25 is the smallest/fastest OSNet variant. x1_0 is 4x larger and produces significantly more discriminative embeddings. One-line change in `get_reid_extractor`. The tradeoff is slower inference per frame, but since we're already running at 10fps on CPU, it's likely acceptable.

---

## 2. Rolling EMA Embedding Instead of Frozen Calibration Mean

**Pipeline step:** Replaces the fixed 5-second calibration mean with a continuously updated average.

**Impact: High.** The dancer's reference fingerprint is currently locked after 5 seconds. If calibration happened to capture bad frames (occlusion, unusual angle, bad lighting), that reference is stuck for the whole video. An exponential moving average (EMA) would continuously nudge the reference toward recent high-quality detections, so the system adapts over time. Highest-leverage change.

---

## 3. Weight Calibration by Pose Confidence, Not Just Bounding Box Area

**Pipeline step:** Calibration phase — how we select and score frames when building the mean embedding.

**Impact: Medium.** We currently rank dancers purely by average bbox area. A better signal is `bbox_area × mean_keypoint_confidence`. RTMW gives a confidence score per keypoint, so cleanly detected frames contribute more to the mean embedding than frames where the person was half-occluded. Makes the reference fingerprint more reliable from the start.

---

## 4. Add Pose Keypoint Distance as a Third Matching Signal

**Pipeline step:** `match_detections` (Layer 1 Hungarian matching)

**Impact: Low–Medium.** The cost matrix is currently 60% IoU + 40% embedding distance. Adding a third term — L2 distance between skeleton keypoints across frames — provides a signal complementary to both. Especially useful during crossovers where IoU breaks: two dancers who have just crossed will have very different skeleton positions even if their bounding boxes overlap. Weight it low (~0.1, redistributing the existing weights) so it acts as a tiebreaker rather than a dominant signal.

---

## 5. Pose2ID — Use Pose Structure Directly in the Embedding

**Pipeline step:** Replaces or augments appearance embedding extraction.

**Impact: High, but uncertain.** Pose2ID (CVPR 2025) combines pose keypoints with appearance features to produce embeddings that encode both what someone looks like and how they're positioned. Since we already have full RTMW skeletons, we could feed both the image crop and the keypoints into a combined embedding. Two people in similar clothing (common in salsa — black pants, dress shirts) who have different body proportions or are in different poses become more distinguishable. Uncertain because it's very new and requires more integration work.

---

## 6. ByteTrack Instead of Vanilla Hungarian Matching

**Pipeline step:** Replaces Layer 1 tracking entirely.

**Impact: Low for our specific case.** ByteTrack's key innovation is using low-confidence detections (partially occluded people) rather than discarding them. The DanceTrack benchmark shows it significantly outperforms DeepSORT on dance videos. However, our Layer 1 tracker is only load-bearing during the 5-second calibration window — after that, Layer 2 re-ID takes over and ignores it. A better tracker mostly helps produce a cleaner calibration mean, which is useful but not transformative on its own.

---

## Suggested Order of Implementation

1. **#2 + #3 together** — both target the same root problem (reference fingerprint isn't representative enough) and the code changes are small
2. **#1** — literally a one-line change in `get_reid_extractor`
3. **#4** — small addition to the Hungarian cost matrix
4. **#5** — higher effort, revisit if problems persist after the above
5. **#6** — low priority given our pipeline architecture
