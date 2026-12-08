/**
 * SETU — Facial Expression Meaning-Shift 84-D Geometry & Blendshape Feature Extractor.
 *
 * Parity mirror of `training/features/facial_geometry.py`:
 *   - [0..52)  : Symmetrized MediaPipe FaceLandmarker 52 ARKit blendshapes
 *   - [52..84) : 32 normalized, roll-stabilized, mirror-invariant FACS geometric ratios
 */

import type { FacialIntentType, LandmarkPoint } from '../types';

export const FACIAL_INTENT_CLASSES: readonly FacialIntentType[] = [
  'neutral',
  'question_surprise',
  'happy_polite',
  'angry_negation',
  'distress_pain',
  'sad_unwell',
] as const;

export const FACIAL_INTENT_META: Record<
  FacialIntentType,
  { label: string; shortLabel: string; meaning: string }
> = {
  neutral: { label: 'Neutral', shortLabel: 'Neutral', meaning: 'Literal statement' },
  question_surprise: { label: 'Question / Surprise', shortLabel: 'Question', meaning: 'Yes/No question inversion' },
  happy_polite: { label: 'Polite / Smile', shortLabel: 'Polite', meaning: 'Warm polite request' },
  angry_negation: { label: 'Stern / Firm', shortLabel: 'Firm', meaning: 'Firm emphatic tone' },
  distress_pain: { label: 'Urgent / Distress', shortLabel: 'Urgent', meaning: 'High urgency escalation' },
  sad_unwell: { label: 'Sad / Soft', shortLabel: 'Sad', meaning: 'Gentle sad tone' },
};

export const BLENDSHAPE_DIM = 52;
export const FACIAL_GEOM_DIM = 32;
export const FACIAL_FEATURE_DIM = BLENDSHAPE_DIM + FACIAL_GEOM_DIM;

export const MEDIAPIPE_BLENDSHAPE_NAMES: readonly string[] = [
  '_neutral',
  'browDownLeft',
  'browDownRight',
  'browInnerUp',
  'browOuterUpLeft',
  'browOuterUpRight',
  'cheekPuff',
  'cheekSquintLeft',
  'cheekSquintRight',
  'eyeBlinkLeft',
  'eyeBlinkRight',
  'eyeLookDownLeft',
  'eyeLookDownRight',
  'eyeLookInLeft',
  'eyeLookInRight',
  'eyeLookOutLeft',
  'eyeLookOutRight',
  'eyeLookUpLeft',
  'eyeLookUpRight',
  'eyeSquintLeft',
  'eyeSquintRight',
  'eyeWideLeft',
  'eyeWideRight',
  'jawForward',
  'jawLeft',
  'jawOpen',
  'jawRight',
  'mouthClose',
  'mouthDimpleLeft',
  'mouthDimpleRight',
  'mouthFrownLeft',
  'mouthFrownRight',
  'mouthFunnel',
  'mouthLeft',
  'mouthLowerDownLeft',
  'mouthLowerDownRight',
  'mouthPressLeft',
  'mouthPressRight',
  'mouthPucker',
  'mouthRight',
  'mouthRollLower',
  'mouthRollUpper',
  'mouthShrugLower',
  'mouthShrugUpper',
  'mouthSmileLeft',
  'mouthSmileRight',
  'mouthStretchLeft',
  'mouthStretchRight',
  'mouthUpperUpLeft',
  'mouthUpperUpRight',
  'noseSneerLeft',
  'noseSneerRight',
];

const BLENDSHAPE_INDEX = new Map<string, number>(
  MEDIAPIPE_BLENDSHAPE_NAMES.map((name, idx) => [name, idx])
);

const BLENDSHAPE_LR_PAIRS: Array<[number, number]> = MEDIAPIPE_BLENDSHAPE_NAMES.flatMap((name, lIdx) => {
  if (!name.endsWith('Left')) return [];
  const rIdx = BLENDSHAPE_INDEX.get(`${name.slice(0, -4)}Right`);
  return rIdx !== undefined ? [[lIdx, rIdx]] : [];
});

export interface BlendshapeCategoryInput {
  categoryName?: string;
  score?: number;
}

export function parseBlendshapeScores(
  categories?: BlendshapeCategoryInput[] | Record<string, number> | null
): Float32Array {
  const vec = new Float32Array(BLENDSHAPE_DIM);
  if (!categories) return vec;

  if (Array.isArray(categories)) {
    for (const cat of categories) {
      if (!cat?.categoryName) continue;
      const idx = BLENDSHAPE_INDEX.get(cat.categoryName);
      if (idx !== undefined && typeof cat.score === 'number') {
        vec[idx] = cat.score;
      }
    }
  } else {
    for (const [name, score] of Object.entries(categories)) {
      const idx = BLENDSHAPE_INDEX.get(name);
      if (idx !== undefined && typeof score === 'number') {
        vec[idx] = score;
      }
    }
  }

  for (const [lIdx, rIdx] of BLENDSHAPE_LR_PAIRS) {
    const lv = vec[lIdx];
    const rv = vec[rIdx];
    vec[lIdx] = 0.5 * (lv + rv);
    vec[rIdx] = Math.abs(lv - rv);
  }
  return vec;
}

export function extractFacialGeometry32d(landmarks?: LandmarkPoint[] | null): Float32Array {
  const out = new Float32Array(FACIAL_GEOM_DIM);
  if (!landmarks || landmarks.length < 400) return out;

  const eyeL = landmarks[33];
  const eyeR = landmarks[263];
  const dx = eyeR.x - eyeL.x;
  const dy = eyeR.y - eyeL.y;
  const iod = Math.hypot(dx, dy);
  if (iod < 1e-4) return out;

  const anchor = landmarks[168];
  const flippedX = dx < 0.0;
  const theta = flippedX ? -Math.atan2(dy, -dx) : -Math.atan2(dy, dx);
  const cosT = Math.cos(theta);
  const sinT = Math.sin(theta);

  const rx = new Float32Array(landmarks.length);
  const ry = new Float32Array(landmarks.length);
  const rz = new Float32Array(landmarks.length);

  for (let i = 0; i < landmarks.length; i++) {
    const px = (landmarks[i].x - anchor.x) / iod;
    const py = (landmarks[i].y - anchor.y) / iod;
    const sx = flippedX ? -px : px;
    rx[i] = sx * cosT - py * sinT;
    ry[i] = sx * sinT + py * cosT;
    rz[i] = ((landmarks[i].z ?? 0) - (anchor.z ?? 0)) / iod;
  }

  const dist = (a: number, b: number) => Math.hypot(rx[a] - rx[b], ry[a] - ry[b]);
  const sym = (l: number, r: number): [number, number] => [0.5 * (l + r), Math.abs(l - r)];

  const [inMean, inDiff] = sym(ry[133] - ry[55], ry[362] - ry[285]);
  const [midMean, midDiff] = sym(ry[159] - ry[105], ry[386] - ry[334]);
  const [outMean, outDiff] = sym(ry[33] - ry[70], ry[263] - ry[300]);
  const [apMean, apDiff] = sym(ry[145] - ry[159], ry[374] - ry[386]);

  const browSlopeMean = 0.5 * ((ry[55] - ry[70]) + (ry[285] - ry[300]));
  const browMidToNose = ry[6] - 0.5 * (ry[105] + ry[334]);

  const lipMidY = 0.5 * (ry[13] + ry[14]);
  const [ceMean, ceDiff] = sym(lipMidY - ry[61], lipMidY - ry[291]);
  const [stMean, stDiff] = sym(dist(61, 116), dist(291, 345));

  const mouthW = dist(61, 291);
  const mouthOpen = dist(13, 14);
  const faceH = Math.max(Math.abs(ry[152] - ry[10]), 0.25);
  const eyeMidX = 0.5 * (rx[33] + rx[263]);
  const eyeMidY = 0.5 * (ry[33] + ry[263]);
  const cheekRaise = 0.5 * ((ry[145] - ry[116]) + (ry[374] - ry[345]));

  out[0] = inMean;
  out[1] = inDiff;
  out[2] = midMean;
  out[3] = midDiff;
  out[4] = outMean;
  out[5] = outDiff;
  out[6] = dist(55, 285);
  out[7] = dist(70, 300);
  out[8] = apMean;
  out[9] = apDiff;
  out[10] = browSlopeMean;
  out[11] = browMidToNose;
  out[12] = dist(168, 1);
  out[13] = dist(49, 279);
  out[14] = ry[0] - ry[1];
  out[15] = cheekRaise;
  out[16] = mouthW;
  out[17] = dist(0, 17);
  out[18] = mouthOpen;
  out[19] = mouthOpen / Math.max(mouthW, 0.05);
  out[20] = ceMean;
  out[21] = ceDiff;
  out[22] = stMean;
  out[23] = stDiff;
  out[24] = dist(0, 13);
  out[25] = dist(14, 17);
  out[26] = ry[152] - ry[0];
  out[27] = rz[152] - rz[168];
  out[28] = Math.abs(rx[1] - eyeMidX);
  out[29] = (ry[1] - eyeMidY) / faceH;
  out[30] = Math.abs(rz[33] - rz[263]);
  out[31] = 1.0;

  return out;
}

export function extractFacial84d(
  landmarks?: LandmarkPoint[] | null,
  blendshapes?: BlendshapeCategoryInput[] | Record<string, number> | null
): Float32Array {
  const bs = parseBlendshapeScores(blendshapes);
  const geom = extractFacialGeometry32d(landmarks);
  const out = new Float32Array(FACIAL_FEATURE_DIM);
  out.set(bs, 0);
  out.set(geom, BLENDSHAPE_DIM);
  return out;
}

export function describeFacialCues(vec84d: Float32Array, intent: FacialIntentType): string {
  const browUp = Math.max(vec84d[3] ?? 0, vec84d[4] ?? 0);
  const browDn = vec84d[1] ?? 0;
  const eyeWide = vec84d[21] ?? 0;
  const smile = vec84d[44] ?? 0;
  const frown = vec84d[30] ?? 0;
  const jaw = vec84d[25] ?? 0;

  if (intent === 'question_surprise') {
    return browUp >= 0.18 || eyeWide >= 0.06
      ? 'Raised eyebrows + widened eyes -> Question'
      : 'Surprised expression -> Question';
  }
  if (intent === 'happy_polite') {
    return smile >= 0.25 ? 'Warm smile -> Polite request' : 'Pleasant tone -> Polite request';
  }
  if (intent === 'angry_negation') {
    return browDn >= 0.18 ? 'Furrowed brows -> Firm negation' : 'Stern brow -> Negation';
  }
  if (intent === 'distress_pain') {
    return jaw >= 0.14 || eyeWide >= 0.08 ? 'Tense wide gaze -> Urgent distress' : 'Urgent strain -> Escalation';
  }
  if (intent === 'sad_unwell') {
    return frown >= 0.04 ? 'Downturned mouth -> Apology / Unwell' : 'Subdued expression -> Unwell';
  }
  return 'Resting neutral face -> Literal translation';
}
