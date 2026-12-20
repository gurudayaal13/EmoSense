import type { FacePrediction } from "./emotion-api";

export const MAX_CONSECUTIVE_MISSES = 2;

export type TrackedFace = {
  id: number;
  bbox: FacePrediction["bbox"];
  missedFrames: number;
};

export type DisplayFace = Pick<FacePrediction, "bbox"> &
  Partial<Pick<FacePrediction, "label" | "confidence">> & {
    id: number;
  };

type MatchCandidate = {
  trackIndex: number;
  detectionIndex: number;
  score: number;
};

function intersectionOverUnion(
  first: FacePrediction["bbox"],
  second: FacePrediction["bbox"],
) {
  const left = Math.max(first.x, second.x);
  const top = Math.max(first.y, second.y);
  const right = Math.min(first.x + first.width, second.x + second.width);
  const bottom = Math.min(first.y + first.height, second.y + second.height);
  const intersection = Math.max(0, right - left) * Math.max(0, bottom - top);
  const union =
    first.width * first.height + second.width * second.height - intersection;

  return union > 0 ? intersection / union : 0;
}

function matchScore(
  trackedBox: FacePrediction["bbox"],
  detectedBox: FacePrediction["bbox"],
) {
  const trackedCenterX = trackedBox.x + trackedBox.width / 2;
  const trackedCenterY = trackedBox.y + trackedBox.height / 2;
  const detectedCenterX = detectedBox.x + detectedBox.width / 2;
  const detectedCenterY = detectedBox.y + detectedBox.height / 2;
  const centerDistance = Math.hypot(
    trackedCenterX - detectedCenterX,
    trackedCenterY - detectedCenterY,
  );
  const scale = Math.max(
    trackedBox.width,
    trackedBox.height,
    detectedBox.width,
    detectedBox.height,
  );
  const overlap = intersectionOverUnion(trackedBox, detectedBox);

  if (overlap < 0.05 && centerDistance > scale * 0.75) {
    return null;
  }

  return centerDistance / scale + (1 - overlap);
}

export function updateFaceTracks(
  currentTracks: TrackedFace[],
  detections: FacePrediction[],
  nextId: number,
) {
  const candidates: MatchCandidate[] = [];

  currentTracks.forEach((track, trackIndex) => {
    detections.forEach((detection, detectionIndex) => {
      const score = matchScore(track.bbox, detection.bbox);
      if (score !== null) {
        candidates.push({ trackIndex, detectionIndex, score });
      }
    });
  });
  candidates.sort(
    (first, second) =>
      first.score - second.score ||
      first.trackIndex - second.trackIndex ||
      first.detectionIndex - second.detectionIndex,
  );

  const detectionTrackIds: Array<number | undefined> = new Array(detections.length);
  const trackDetectionIndexes: Array<number | undefined> = new Array(
    currentTracks.length,
  );
  const matchedTrackIndexes = new Set<number>();
  const matchedDetectionIndexes = new Set<number>();
  for (const candidate of candidates) {
    if (
      matchedTrackIndexes.has(candidate.trackIndex) ||
      matchedDetectionIndexes.has(candidate.detectionIndex)
    ) {
      continue;
    }

    const track = currentTracks[candidate.trackIndex];
    detectionTrackIds[candidate.detectionIndex] = track.id;
    trackDetectionIndexes[candidate.trackIndex] = candidate.detectionIndex;
    matchedTrackIndexes.add(candidate.trackIndex);
    matchedDetectionIndexes.add(candidate.detectionIndex);
  }

  const tracks: TrackedFace[] = [];
  const missedFaces: DisplayFace[] = [];
  currentTracks.forEach((track, trackIndex) => {
    const detectionIndex = trackDetectionIndexes[trackIndex];

    if (detectionIndex !== undefined) {
      tracks.push({
        id: track.id,
        bbox: detections[detectionIndex].bbox,
        missedFrames: 0,
      });
      return;
    }

    const missedFrames = track.missedFrames + 1;
    if (missedFrames < MAX_CONSECUTIVE_MISSES) {
      tracks.push({ ...track, missedFrames });
      missedFaces.push({ id: track.id, bbox: track.bbox });
    }
  });

  detections.forEach((_detection, detectionIndex) => {
    if (detectionTrackIds[detectionIndex] === undefined) {
      const id = nextId;
      nextId += 1;
      detectionTrackIds[detectionIndex] = id;
      tracks.push({
        id,
        bbox: detections[detectionIndex].bbox,
        missedFrames: 0,
      });
    }
  });

  const displayFaces: DisplayFace[] = detections.map((detection, detectionIndex) => ({
    ...detection,
    id: detectionTrackIds[detectionIndex]!,
  }));

  return { tracks, displayFaces: [...displayFaces, ...missedFaces], nextId };
}
