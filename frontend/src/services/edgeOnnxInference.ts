import { FaceLandmarker, FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import * as ort from 'onnxruntime-web/wasm';
import type { FacialIntentType, FacialMeaningMode, LandmarkPoint, RecognitionPayload } from '../types';
import {
  describeFacialCues,
  extractFacial84d,
  FACIAL_FEATURE_DIM,
  FACIAL_INTENT_CLASSES,
  FACIAL_INTENT_META,
} from '../utils/facialGeometry';

export type EdgeModelKey =
  | 'setu_graph_static_36class'
  | 'setu_unified_static_moe'
  | 'realsign_static_36class'
  | 'realsign_multisigner'
  | 'isl_numerals';

interface EdgeModelMeta {
  url: string;
  classes: readonly string[];
  displayName: string;
}

export const EDGE_MODELS: Record<EdgeModelKey, EdgeModelMeta> = {
  setu_graph_static_36class: {
    url: '/models/setu_graph_static_36class.onnx',
    classes: [
      'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
      'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
      '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    ],
    displayName: 'Unified Graph v3 + SO(3) Edge ONNX (A-Z, 0-9)',
  },
  setu_unified_static_moe: {
    url: '/models/setu_unified_static_moe.onnx',
    classes: [
      'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
      'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
      '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    ],
    displayName: 'Unified Merged Static MoE ONNX (A-Z, 0-9)',
  },
  realsign_static_36class: {
    url: '/models/realsign_static_36class.onnx',
    classes: [
      'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
      'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
      '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    ],
    displayName: 'Unified Static Edge ONNX (A-Z, 0-9)',
  },
  realsign_multisigner: {
    url: '/models/realsign_multisigner.onnx',
    classes: [
      'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
      'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
    ],
    displayName: 'RealSign Edge ONNX (A-Z)',
  },
  isl_numerals: {
    url: '/models/isl_numerals.onnx',
    classes: ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'],
    displayName: 'ISL Numerals Edge ONNX (0-9)',
  },
};

const PALM_BONE_DEADZONE_RAD = 0.08;
const PITCH_ALIGNMENT_FACTOR = 0.5;
const TEMPERATURE = 0.75;

/** Mirrors `training/features/geometry.py:normalize_wrist_coordinates` for 1-hand 21x3 input. */
export function normalizeWristCoordinates(
  pts: ReadonlyArray<{ x: number; y: number; z?: number }>
): Float32Array {
  const out = new Float32Array(63);
  if (pts.length < 21) return out;

  const wx = pts[0].x;
  const wy = pts[0].y;
  const wz = pts[0].z ?? 0;

  const translated = new Float32Array(63);
  for (let i = 0; i < 21; i++) {
    translated[i * 3] = pts[i].x - wx;
    translated[i * 3 + 1] = pts[i].y - wy;
    translated[i * 3 + 2] = (pts[i].z ?? 0) - wz;
  }

  const m9x = translated[9 * 3];
  const m9y = translated[9 * 3 + 1];
  const m9z = translated[9 * 3 + 2];
  const palmScale = Math.hypot(m9x, m9y, m9z);
  if (palmScale < 1e-6) return out;

  for (let i = 0; i < 63; i++) {
    translated[i] /= palmScale;
  }

  // Step A: 2D in-plane roll alignment (point 9 -> (0, -1, z))
  const vx = translated[9 * 3];
  const vy = translated[9 * 3 + 1];
  const normXY = Math.hypot(vx, vy);
  if (normXY > 1e-6) {
    const theta = Math.atan2(-vx, -vy);
    const cosT = Math.cos(theta);
    const sinT = Math.sin(theta);
    for (let i = 0; i < 21; i++) {
      const x = translated[i * 3];
      const y = translated[i * 3 + 1];
      translated[i * 3] = x * cosT - y * sinT;
      translated[i * 3 + 1] = x * sinT + y * cosT;
    }
  }

  // Step B: dampened out-of-plane pitch alignment (Y-Z)
  const y9 = translated[9 * 3 + 1];
  const z9 = translated[9 * 3 + 2];
  const normYZ = Math.hypot(y9, z9);
  if (normYZ > 1e-6 && Math.abs(z9) > 1e-6) {
    const rawPhi = Math.atan2(z9, -y9);
    const absPhi = Math.abs(rawPhi);
    const phi =
      absPhi <= PALM_BONE_DEADZONE_RAD
        ? 0
        : Math.sign(rawPhi) * (absPhi - PALM_BONE_DEADZONE_RAD) * PITCH_ALIGNMENT_FACTOR;
    if (phi !== 0) {
      const cosP = Math.cos(phi);
      const sinP = Math.sin(phi);
      for (let i = 0; i < 21; i++) {
        const y = translated[i * 3 + 1];
        const z = translated[i * 3 + 2];
        translated[i * 3 + 1] = y * cosP - z * sinP;
        translated[i * 3 + 2] = y * sinP + z * cosP;
      }
    }
  }

  // Canonical exact anchor guarantees
  translated[0] = 0;
  translated[1] = 0;
  translated[2] = 0;
  translated[9 * 3] = 0;
  translated[9 * 3 + 1] = -1;
  translated[9 * 3 + 2] = 0;

  return translated;
}

const HAND_PARENTS_21 = [
  0, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19,
] as const;

const FINGER_JOINT_TRIPLETS_15: ReadonlyArray<readonly [number, number, number]> = [
  [0, 1, 2], [1, 2, 3], [2, 3, 4],
  [0, 5, 6], [5, 6, 7], [6, 7, 8],
  [0, 9, 10], [9, 10, 11], [10, 11, 12],
  [0, 13, 14], [13, 14, 15], [14, 15, 16],
  [0, 17, 18], [17, 18, 19], [18, 19, 20],
];

const TIP_INDICES = [4, 8, 12, 16, 20] as const;

function normVec3(x: number, y: number, z: number): [number, number, number] {
  const n = Math.hypot(x, y, z);
  if (n < 1e-6 || !Number.isFinite(n)) return [0, 0, 0];
  return [x / n, y / n, z / n];
}

function mirrorSingleLeftScene(
  pts: ReadonlyArray<{ x: number; y: number; z?: number }>
): Array<{ x: number; y: number; z: number }> {
  const pivotX = pts[0].x;
  return pts.map((p) => ({
    x: 2.0 * pivotX - p.x,
    y: p.y,
    z: p.z ?? 0,
  }));
}

function writeGraphV3HandBlock(
  pts: ReadonlyArray<{ x: number; y: number; z?: number }>,
  isLeftHand: boolean,
  nodeOffset: number,
  torsoOrigin: readonly [number, number, number],
  torsoScale: number,
  nodes: Float32Array,
  gvec: Float32Array
): void {
  const wx = pts[0].x;
  const wy = pts[0].y;
  const wz = pts[0].z ?? 0;
  const ix = pts[5].x;
  const iy = pts[5].y;
  const iz = pts[5].z ?? 0;
  const mx = pts[9].x;
  const my = pts[9].y;
  const mz = pts[9].z ?? 0;
  const px = pts[17].x;
  const py = pts[17].y;
  const pz = pts[17].z ?? 0;

  const palmScale = Math.hypot(mx - wx, my - wy, mz - wz);
  if (palmScale < 1e-6) return;

  const localNorm = normalizeWristCoordinates(pts);
  for (let i = 0; i < 21; i++) {
    const base = (nodeOffset + i) * 12;
    const pz0 = pts[i].z ?? 0;
    nodes[base] = (pts[i].x - torsoOrigin[0]) / torsoScale;
    nodes[base + 1] = (pts[i].y - torsoOrigin[1]) / torsoScale;
    nodes[base + 2] = (pz0 - torsoOrigin[2]) / torsoScale;

    nodes[base + 3] = localNorm[i * 3];
    nodes[base + 4] = localNorm[i * 3 + 1];
    nodes[base + 5] = localNorm[i * 3 + 2];

    const par = HAND_PARENTS_21[i];
    if (i === 0) {
      nodes[base + 6] = (mx - wx) / palmScale;
      nodes[base + 7] = (my - wy) / palmScale;
      nodes[base + 8] = (mz - wz) / palmScale;
    } else {
      nodes[base + 6] = (pts[i].x - pts[par].x) / palmScale;
      nodes[base + 7] = (pts[i].y - pts[par].y) / palmScale;
      nodes[base + 8] = (pz0 - (pts[par].z ?? 0)) / palmScale;
    }
  }

  const u = normVec3(mx - wx, my - wy, mz - wz);
  const s = normVec3(ix - px, iy - py, iz - pz);
  const ax = ix - wx;
  const ay = iy - wy;
  const az = iz - wz;
  const bx = px - wx;
  const by = py - wy;
  const bz = pz - wz;
  const rawCx = isLeftHand ? by * az - bz * ay : ay * bz - az * by;
  const rawCy = isLeftHand ? bz * ax - bx * az : az * bx - ax * bz;
  const rawCz = isLeftHand ? bx * ay - by * ax : ax * by - ay * bx;
  const nPalm = normVec3(rawCx, rawCy, rawCz);

  const orientBase = isLeftHand ? 9 : 0;
  gvec[orientBase] = u[0];
  gvec[orientBase + 1] = u[1];
  gvec[orientBase + 2] = u[2];
  gvec[orientBase + 3] = s[0];
  gvec[orientBase + 4] = s[1];
  gvec[orientBase + 5] = s[2];
  gvec[orientBase + 6] = nPalm[0];
  gvec[orientBase + 7] = nPalm[1];
  gvec[orientBase + 8] = nPalm[2];

  const angBase = isLeftHand ? 33 : 18;
  for (let k = 0; k < 15; k++) {
    const [ia, ib, ic] = FINGER_JOINT_TRIPLETS_15[k];
    const vax = pts[ia].x - pts[ib].x;
    const vay = pts[ia].y - pts[ib].y;
    const vaz = (pts[ia].z ?? 0) - (pts[ib].z ?? 0);
    const vcx = pts[ic].x - pts[ib].x;
    const vcy = pts[ic].y - pts[ib].y;
    const vcz = (pts[ic].z ?? 0) - (pts[ib].z ?? 0);
    const na = Math.hypot(vax, vay, vaz);
    const nc = Math.hypot(vcx, vcy, vcz);
    if (na >= 1e-7 && nc >= 1e-7) {
      const cosV = Math.max(-1, Math.min(1, (vax * vcx + vay * vcy + vaz * vcz) / (na * nc)));
      gvec[angBase + k] = Math.acos(cosV) / Math.PI;
    }
  }

  const thumbBase = isLeftHand ? 56 : 48;
  const adjBase = isLeftHand ? 60 : 52;
  const thumbTargets = [8, 12, 16, 20];
  const adjPairs: ReadonlyArray<readonly [number, number]> = [
    [4, 8],
    [8, 12],
    [12, 16],
    [16, 20],
  ];
  for (let k = 0; k < 4; k++) {
    const ti = thumbTargets[k];
    gvec[thumbBase + k] =
      Math.hypot(pts[ti].x - pts[4].x, pts[ti].y - pts[4].y, (pts[ti].z ?? 0) - (pts[4].z ?? 0)) / palmScale;
    const [a, b] = adjPairs[k];
    gvec[adjBase + k] =
      Math.hypot(pts[b].x - pts[a].x, pts[b].y - pts[a].y, (pts[b].z ?? 0) - (pts[a].z ?? 0)) / palmScale;
  }
}

/** Extracts packed 648-D SETU-Graph v3 tensor `[nodes(48x12), global(72)]` mirroring Python `extract_graph_v3_frame`. */
export function extractGraphV3Frame648d(
  hands: ReadonlyArray<{
    landmarks: ReadonlyArray<{ x: number; y: number; z?: number }>;
    handedness?: string;
  }>,
  canonicalizeSingleLeft = true
): Float32Array {
  const flat = new Float32Array(648);
  const nodes = flat.subarray(0, 576);
  const gvec = flat.subarray(576, 648);
  if (!hands.length) return flat;

  let leftPts: ReadonlyArray<{ x: number; y: number; z?: number }> | null = null;
  let rightPts: ReadonlyArray<{ x: number; y: number; z?: number }> | null = null;

  const validHands = hands.filter((h) => h.landmarks.length >= 21).slice(0, 2);
  if (
    validHands.length === 2 &&
    (validHands[0].handedness || '').trim().toLowerCase() ===
      (validHands[1].handedness || '').trim().toLowerCase()
  ) {
    const sorted = [...validHands].sort((a, b) => (a.landmarks[0].x ?? 0.5) - (b.landmarks[0].x ?? 0.5));
    rightPts = sorted[0].landmarks;
    leftPts = sorted[1].landmarks;
  } else {
    for (const hand of validHands) {
      const tag = (hand.handedness || '').trim().toLowerCase();
      if (tag === 'left' && !leftPts) {
        leftPts = hand.landmarks;
      } else if (tag === 'right' && !rightPts) {
        rightPts = hand.landmarks;
      } else if (!rightPts) {
        rightPts = hand.landmarks;
      } else if (!leftPts) {
        leftPts = hand.landmarks;
      }
    }
  }

  if (canonicalizeSingleLeft && leftPts && !rightPts) {
    rightPts = mirrorSingleLeftScene(leftPts);
    leftPts = null;
  }

  const palmLen = (p: ReadonlyArray<{ x: number; y: number; z?: number }> | null): number => {
    if (!p) return 0;
    return Math.hypot(p[9].x - p[0].x, p[9].y - p[0].y, (p[9].z ?? 0) - (p[0].z ?? 0));
  };
  const sr = palmLen(rightPts);
  const sl = palmLen(leftPts);
  const hasRh = rightPts !== null && sr >= 1e-6;
  const hasLh = leftPts !== null && sl >= 1e-6;
  if (!hasRh && !hasLh) return flat;

  let torsoOrigin: [number, number, number] = [0, 0, 0];
  if (hasRh && hasLh && rightPts && leftPts) {
    torsoOrigin = [
      0.5 * (rightPts[0].x + leftPts[0].x),
      0.5 * (rightPts[0].y + leftPts[0].y),
      0.5 * ((rightPts[0].z ?? 0) + (leftPts[0].z ?? 0)),
    ];
  } else if (hasRh && rightPts) {
    torsoOrigin = [rightPts[0].x, rightPts[0].y, rightPts[0].z ?? 0];
  } else if (hasLh && leftPts) {
    torsoOrigin = [leftPts[0].x, leftPts[0].y, leftPts[0].z ?? 0];
  }
  const torsoScale = Math.max(2.4 * Math.max(sr, sl), 1e-4);

  if (hasRh && rightPts) {
    writeGraphV3HandBlock(rightPts, false, 0, torsoOrigin, torsoScale, nodes, gvec);
  }
  if (hasLh && leftPts) {
    writeGraphV3HandBlock(leftPts, true, 21, torsoOrigin, torsoScale, nodes, gvec);
  }
  if (hasRh && hasLh && rightPts && leftPts) {
    const sRef = Math.max(sr, sl, 1e-6);
    gvec[64] = (rightPts[0].x - leftPts[0].x) / sRef;
    gvec[65] = (rightPts[0].y - leftPts[0].y) / sRef;
    gvec[66] = ((rightPts[0].z ?? 0) - (leftPts[0].z ?? 0)) / sRef;
    let minTipDist = Infinity;
    for (const ti of TIP_INDICES) {
      const tx = rightPts[ti].x;
      const ty = rightPts[ti].y;
      const tz = rightPts[ti].z ?? 0;
      for (let j = 0; j < 21; j++) {
        const d = Math.hypot(tx - leftPts[j].x, ty - leftPts[j].y, tz - (leftPts[j].z ?? 0)) / sRef;
        if (d < minTipDist) minTipDist = d;
      }
    }
    gvec[67] = Number.isFinite(minTipDist) ? minTipDist : 0;
  }

  gvec[68] = hasRh ? 1 : 0;
  gvec[69] = hasLh ? 1 : 0;
  gvec[70] = 0;
  gvec[71] = hasRh || hasLh ? 1 : 0;
  return flat;
}

/** Assembles 126-D vector [left_63, right_63] matching RealSign/YOLOv8/MLP convention. */
export function extractDualHand126d(
  hands: ReadonlyArray<{
    landmarks: ReadonlyArray<{ x: number; y: number; z?: number }>;
    handedness?: string;
  }>
): Float32Array {
  const vec = new Float32Array(126);
  if (!hands.length) return vec;

  let leftPts: ReadonlyArray<{ x: number; y: number; z?: number }> | null = null;
  let rightPts: ReadonlyArray<{ x: number; y: number; z?: number }> | null = null;

  const validHands = hands.filter((h) => h.landmarks.length >= 21).slice(0, 2);
  if (
    validHands.length === 2 &&
    (validHands[0].handedness || '').trim().toLowerCase() ===
      (validHands[1].handedness || '').trim().toLowerCase()
  ) {
    // Disambiguate colliding MediaPipe handedness labels consistently with backend ws_frame.py
    const sorted = [...validHands].sort((a, b) => (a.landmarks[0].x ?? 0.5) - (b.landmarks[0].x ?? 0.5));
    rightPts = sorted[0].landmarks;
    leftPts = sorted[1].landmarks;
  } else {
    for (const hand of validHands) {
      const tag = (hand.handedness || '').trim().toLowerCase();
      if (tag === 'left' && !leftPts) {
        leftPts = hand.landmarks;
      } else if (tag === 'right' && !rightPts) {
        rightPts = hand.landmarks;
      } else if (!rightPts) {
        rightPts = hand.landmarks;
      } else if (!leftPts) {
        leftPts = hand.landmarks;
      }
    }
  }

  if (leftPts && !rightPts) {
    // Mirror left hand across X into right canonical slot [63..126) for 1-hand invariance
    const normL = normalizeWristCoordinates(leftPts);
    for (let i = 0; i < 21; i++) {
      vec[63 + i * 3] = -normL[i * 3];
      vec[63 + i * 3 + 1] = normL[i * 3 + 1];
      vec[63 + i * 3 + 2] = normL[i * 3 + 2];
    }
  } else if (rightPts && !leftPts) {
    vec.set(normalizeWristCoordinates(rightPts), 63);
  } else if (leftPts && rightPts) {
    vec.set(normalizeWristCoordinates(leftPts), 0);
    vec.set(normalizeWristCoordinates(rightPts), 63);
  }

  return vec;
}

/** Returns true when no hand is detected or all wrists sit below the active rest threshold. */
export function isRestingPose(
  hands: ReadonlyArray<{ landmarks: ReadonlyArray<{ y: number }> }>,
  restY = 0.85
): boolean {
  if (!hands.length) return true;
  return hands.every((h) => !h.landmarks.length || h.landmarks[0].y >= restY);
}

/** Temperature-scaled softmax matching RealSign adapter calibration. */
/** Lightweight local ISL gloss-to-English rule fallback when offline in Edge ONNX mode. */
export function translateEdgeTokensLocally(tokens: string[]): string {
  const clean = tokens.map((t) => t.trim().toUpperCase()).filter(Boolean);
  if (clean.length === 0) return '';
  const joined = clean.join(' ');
  const idioms: Record<string, string> = {
    HELLO: 'Hello!',
    NAMASTE: 'Namaste!',
    'GOOD MORNING': 'Good morning!',
    GOOD_MORNING: 'Good morning!',
    GOOD_AFTERNOON: 'Good afternoon!',
    GOOD_NIGHT: 'Good night!',
    'GOOD NIGHT': 'Good night!',
    'THANK YOU': 'Thank you very much.',
    THANK_YOU: 'Thank you very much.',
    YOU_ARE_PERFECT: 'You are perfect!',
    GOOD_QUESTIONS: 'Good question!',
    'YOU NAME WHAT': 'What is your name?',
    'ME WATER WANT': 'I want some water.',
    'I WATER WANT': 'I want some water.',
    'I HELP NEED': 'I need help.',
    'DOCTOR WHERE': 'Where is the doctor?',
    'HOSPITAL WHERE': 'Where is the hospital?',
  };
  if (idioms[joined]) return idioms[joined];
  if (clean.length === 1) {
    return clean[0].replace(/_/g, ' ').toLowerCase().replace(/^./, (c) => c.toUpperCase()) + '.';
  }
  const hasNot = clean[clean.length - 1] === 'NOT' || clean[clean.length - 1] === 'NO';
  const core = (hasNot ? clean.slice(0, -1) : clean).map((t) => t.replace(/_/g, ' ').toLowerCase());
  if (core.length >= 2 && (core[core.length - 1] === 'want' || core[core.length - 1] === 'need')) {
    const verb = core[core.length - 1];
    const subj = core[0] === 'me' || core[0] === 'i' ? 'I' : core[0];
    const rest = core.slice(1, -1).join(' ');
    return `${subj === 'I' ? 'I' : subj[0].toUpperCase() + subj.slice(1)} ${hasNot ? 'do not ' : ''}${verb}${rest ? ` ${rest}` : ''}.`;
  }
  const raw = core.join(' ');
  return (hasNot ? `Not ${raw}` : raw[0].toUpperCase() + raw.slice(1)) + '.';
}

export function softmaxWithTemperature(logits: ArrayLike<number>, T = TEMPERATURE): number[] {
  const n = logits.length;
  if (n === 0) return [];
  const temp = T > 0 ? T : 1;
  let maxVal = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = logits[i] / temp;
    if (v > maxVal) maxVal = v;
  }
  const exps = new Array<number>(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(logits[i] / temp - maxVal);
    exps[i] = e;
    sum += e;
  }
  const denom = sum > 0 ? sum : 1;
  for (let i = 0; i < n; i++) {
    exps[i] /= denom;
  }
  return exps;
}

export function resolveEdgeModelKey(activeModel?: string): EdgeModelKey {
  if (activeModel === 'isl_numerals') return 'isl_numerals';
  if (activeModel === 'realsign') return 'realsign_multisigner';
  return 'setu_unified_static_moe';
}

let ortConfigured = false;
function configureOrtWasm() {
  if (ortConfigured) return;
  // Pass only the .wasm binary URL so onnxruntime-web/wasm uses its embedded JS glue
  // instead of dynamically importing /ort-wasm/*.mjs from Vite's /public directory.
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmPaths = {
    wasm: '/ort-wasm/ort-wasm-simd-threaded.wasm',
  };
  ortConfigured = true;
}

class EdgeOnnxEngine {
  private handLandmarker: HandLandmarker | null = null;
  private landmarkerInitPromise: Promise<HandLandmarker> | null = null;
  private faceLandmarker: FaceLandmarker | null = null;
  private faceLandmarkerInitPromise: Promise<FaceLandmarker | null> | null = null;
  private facialSession: ort.InferenceSession | null = null;
  private facialSessionPromise: Promise<ort.InferenceSession | null> | null = null;
  private conformerSession: ort.InferenceSession | null = null;
  private conformerSessionPromise: Promise<ort.InferenceSession | null> | null = null;
  private conformerVocab: string[] = [];
  private graphSeqBuffer: Float32Array[] = [];
  private prevWristPos: { x: number; y: number } | null = null;
  private peakEdgeKe = 0;
  private lastEdgeMotionMs = 0;
  private sessions = new Map<EdgeModelKey, ort.InferenceSession>();
  private sessionPromises = new Map<EdgeModelKey, Promise<ort.InferenceSession>>();
  private lastVideoTimestampMs = 0;
  private stableLabel = '';
  private stableStreak = 0;
  private lastEmittedLetter = '';
  private facialMeaningMode: FacialMeaningMode = 'auto';
  private facialManualOverride: FacialIntentType | null = null;
  private facialEmaProbs: Float32Array | null = null;
  private lockedFacialIntent: FacialIntentType | null = null;
  private lockedFacialConf = 0;
  private lockedFacialExpl = '';
  private facialCandidateIntent: FacialIntentType = 'neutral';
  private facialCandidateStreak = 0;

  async ensureHandLandmarker(): Promise<HandLandmarker> {
    if (this.handLandmarker) return this.handLandmarker;
    if (this.landmarkerInitPromise) return this.landmarkerInitPromise;

    this.landmarkerInitPromise = (async () => {
      const vision = await FilesetResolver.forVisionTasks('/mediapipe-wasm');
      try {
        this.handLandmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: '/tasks/hand_landmarker.task', delegate: 'GPU' },
          runningMode: 'VIDEO',
          numHands: 2,
          minHandDetectionConfidence: 0.45,
          minTrackingConfidence: 0.45,
        });
      } catch {
        this.handLandmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: '/tasks/hand_landmarker.task', delegate: 'CPU' },
          runningMode: 'VIDEO',
          numHands: 2,
          minHandDetectionConfidence: 0.45,
          minTrackingConfidence: 0.45,
        });
      }
      return this.handLandmarker;
    })();

    return this.landmarkerInitPromise;
  }

  async ensureSession(key: EdgeModelKey): Promise<ort.InferenceSession> {
    const cached = this.sessions.get(key);
    if (cached) return cached;
    const pending = this.sessionPromises.get(key);
    if (pending) return pending;

    const promise = (async () => {
      configureOrtWasm();
      const meta = EDGE_MODELS[key];
      const session = await ort.InferenceSession.create(meta.url, {
        executionProviders: ['wasm'],
      });
      this.sessions.set(key, session);
      return session;
    })();
    this.sessionPromises.set(key, promise);
    return promise;
  }

  private async ensureConformerBundle(): Promise<{
    session: ort.InferenceSession;
    vocab: string[];
  } | null> {
    if (this.conformerSession && this.conformerVocab.length > 0) {
      return { session: this.conformerSession, vocab: this.conformerVocab };
    }
    if (!this.conformerSessionPromise) {
      this.conformerSessionPromise = (async () => {
        try {
          configureOrtWasm();
          const [sess, vResp] = await Promise.all([
            ort.InferenceSession.create('/models/setu_unified_conformer_ctc.onnx', {
              executionProviders: ['wasm'],
            }),
            fetch('/models/setu_unified_conformer_ctc.vocab.json').then((r) => r.json()),
          ]);
          this.conformerSession = sess;
          this.conformerVocab = Array.isArray(vResp?.vocab) ? vResp.vocab : [];
          return sess;
        } catch {
          return null;
        }
      })();
    }
    const sess = await this.conformerSessionPromise;
    return sess && this.conformerVocab.length > 0 ? { session: sess, vocab: this.conformerVocab } : null;
  }

  async ensureFaceLandmarker(): Promise<FaceLandmarker | null> {
    if (this.faceLandmarker) return this.faceLandmarker;
    if (this.faceLandmarkerInitPromise) return this.faceLandmarkerInitPromise;

    this.faceLandmarkerInitPromise = (async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks('/mediapipe-wasm');
        try {
          this.faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: '/tasks/face_landmarker.task', delegate: 'GPU' },
            runningMode: 'VIDEO',
            numFaces: 1,
            minFaceDetectionConfidence: 0.35,
            minTrackingConfidence: 0.35,
            outputFaceBlendshapes: true,
          });
        } catch {
          this.faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: '/tasks/face_landmarker.task', delegate: 'CPU' },
            runningMode: 'VIDEO',
            numFaces: 1,
            minFaceDetectionConfidence: 0.35,
            minTrackingConfidence: 0.35,
            outputFaceBlendshapes: true,
          });
        }
        return this.faceLandmarker;
      } catch {
        return null;
      }
    })();

    return this.faceLandmarkerInitPromise;
  }

  async ensureFacialSession(): Promise<ort.InferenceSession | null> {
    if (this.facialSession) return this.facialSession;
    if (this.facialSessionPromise) return this.facialSessionPromise;

    this.facialSessionPromise = (async () => {
      try {
        configureOrtWasm();
        this.facialSession = await ort.InferenceSession.create('/models/facial_expression.onnx', {
          executionProviders: ['wasm'],
        });
        return this.facialSession;
      } catch {
        return null;
      }
    })();

    return this.facialSessionPromise;
  }

  setFacialMeaningMode(mode: FacialMeaningMode) {
    this.facialMeaningMode = mode;
    if (mode === 'literal') {
      this.lockedFacialIntent = null;
      this.lockedFacialConf = 0;
    }
  }

  overrideFacialIntent(intent: FacialIntentType | 'auto') {
    if (intent === 'auto') {
      this.facialManualOverride = null;
      this.lockedFacialIntent = null;
    } else {
      this.facialMeaningMode = 'auto';
      this.facialManualOverride = intent;
    }
  }

  resetFacialSentence() {
    this.lockedFacialIntent = null;
    this.lockedFacialConf = 0;
    this.lockedFacialExpl = '';
    this.facialCandidateIntent = 'neutral';
    this.facialCandidateStreak = 0;
    this.facialManualOverride = null;
  }

  private getFacialPayload(): Pick<
    RecognitionPayload,
    | 'facial_intent'
    | 'facial_intent_confidence'
    | 'facial_meaning_mode'
    | 'facial_probabilities'
    | 'facial_explanation'
    | 'facial_override_active'
  > {
    if (this.facialMeaningMode === 'literal') {
      return {
        facial_intent: 'neutral',
        facial_intent_confidence: 1,
        facial_meaning_mode: 'literal',
        facial_probabilities: { neutral: 1 },
        facial_explanation: 'Literal mode active (facial modifier off)',
        facial_override_active: false,
      };
    }
    if (this.facialManualOverride) {
      const m = this.facialManualOverride;
      return {
        facial_intent: m,
        facial_intent_confidence: 1,
        facial_meaning_mode: 'auto',
        facial_probabilities: { [m]: 1 },
        facial_explanation: `Manual selection: ${FACIAL_INTENT_META[m].meaning}`,
        facial_override_active: true,
      };
    }
    if (this.lockedFacialIntent) {
      const intent = this.lockedFacialIntent;
      return {
        facial_intent: intent,
        facial_intent_confidence: Number(this.lockedFacialConf.toFixed(4)),
        facial_meaning_mode: 'auto',
        facial_explanation: this.lockedFacialExpl || FACIAL_INTENT_META[intent].meaning,
        facial_override_active: false,
      };
    }
    if (this.facialEmaProbs) {
      let bestIdx = 0;
      for (let i = 1; i < FACIAL_INTENT_CLASSES.length; i++) {
        if ((this.facialEmaProbs[i] ?? 0) > (this.facialEmaProbs[bestIdx] ?? 0)) bestIdx = i;
      }
      const intent = FACIAL_INTENT_CLASSES[bestIdx];
      const probs: Partial<Record<FacialIntentType, number>> = {};
      FACIAL_INTENT_CLASSES.forEach((c, idx) => {
        probs[c] = Number((this.facialEmaProbs?.[idx] ?? 0).toFixed(4));
      });
      return {
        facial_intent: intent,
        facial_intent_confidence: Number((this.facialEmaProbs[bestIdx] ?? 0).toFixed(4)),
        facial_meaning_mode: 'auto',
        facial_probabilities: probs,
        facial_explanation: FACIAL_INTENT_META[intent].meaning,
        facial_override_active: false,
      };
    }
    return {
      facial_intent: 'neutral',
      facial_intent_confidence: 1,
      facial_meaning_mode: 'auto',
      facial_probabilities: { neutral: 1 },
      facial_explanation: 'Resting neutral face -> Literal translation',
      facial_override_active: false,
    };
  }

  private async updateEdgeFacialState(video: HTMLVideoElement, nowMs: number, handsActive: boolean) {
    if (!handsActive || this.facialMeaningMode === 'literal' || this.facialManualOverride) {
      return;
    }
    const [faceLm, faceSess] = await Promise.all([
      this.ensureFaceLandmarker(),
      this.ensureFacialSession(),
    ]);
    if (!faceLm || !faceSess) return;
    const faceRes = faceLm.detectForVideo(video, nowMs);
    const lms = faceRes.faceLandmarks?.[0];
    const bs = faceRes.faceBlendshapes?.[0]?.categories;
    if (!lms || lms.length < 400) return;

    const vec84d = extractFacial84d(
      lms.map((p) => ({ x: p.x, y: p.y, z: p.z ?? 0 })),
      bs ?? null
    );
    const tensor = new ort.Tensor('float32', vec84d, [1, FACIAL_FEATURE_DIM]);
    const outMap = await faceSess.run({ [faceSess.inputNames[0]]: tensor });
    const logits = outMap[faceSess.outputNames[0]].data as Float32Array | number[];
    const probs = softmaxWithTemperature(logits, 1.0);

    if (!this.facialEmaProbs) {
      this.facialEmaProbs = new Float32Array(probs);
    } else {
      for (let i = 0; i < FACIAL_INTENT_CLASSES.length; i++) {
        this.facialEmaProbs[i] = 0.35 * (probs[i] ?? 0) + 0.65 * this.facialEmaProbs[i];
      }
    }

    let bestIdx = 0;
    for (let i = 1; i < FACIAL_INTENT_CLASSES.length; i++) {
      if (this.facialEmaProbs[i] > this.facialEmaProbs[bestIdx]) bestIdx = i;
    }
    const topIntent = FACIAL_INTENT_CLASSES[bestIdx];
    const topConf = this.facialEmaProbs[bestIdx];
    if (topIntent !== 'neutral' && topConf >= 0.60) {
      if (topIntent === this.facialCandidateIntent) {
        this.facialCandidateStreak += 1;
      } else {
        this.facialCandidateIntent = topIntent;
        this.facialCandidateStreak = 1;
      }
      if (this.facialCandidateStreak >= 5 && (!this.lockedFacialIntent || topConf >= this.lockedFacialConf - 0.05)) {
        this.lockedFacialIntent = topIntent;
        this.lockedFacialConf = topConf;
        this.lockedFacialExpl = describeFacialCues(vec84d, topIntent);
      }
    } else if (topIntent === 'neutral') {
      this.facialCandidateStreak = 0;
    }
  }

  resetTracking() {
    this.stableLabel = '';
    this.stableStreak = 0;
    this.lastEmittedLetter = '';
    this.graphSeqBuffer = [];
    this.prevWristPos = null;
    this.peakEdgeKe = 0;
  }

  async predictVideoFrame(
    video: HTMLVideoElement,
    options: { activeModel?: string; confidenceThreshold?: number; restY?: number }
  ): Promise<RecognitionPayload> {
    const t0 = performance.now();
    const edgeKey = resolveEdgeModelKey(options.activeModel);
    const meta = EDGE_MODELS[edgeKey];
    const confThresh = options.confidenceThreshold ?? 0.55;
    const restY = options.restY ?? 0.85;

    const [landmarker, session] = await Promise.all([
      this.ensureHandLandmarker(),
      this.ensureSession(edgeKey),
    ]);

    const nowMs = Math.max(Math.floor(performance.now()), this.lastVideoTimestampMs + 1);
    this.lastVideoTimestampMs = nowMs;
    const mpRes = landmarker.detectForVideo(video, nowMs);

    const detectedHands: Array<{
      landmarks: LandmarkPoint[];
      handedness: string;
    }> = [];

    let leftHand: LandmarkPoint[] = [];
    let rightHand: LandmarkPoint[] = [];

    const count = mpRes.landmarks?.length ?? 0;
    for (let i = 0; i < count; i++) {
      const pts = mpRes.landmarks[i].map((p) => ({ x: p.x, y: p.y, z: p.z ?? 0 }));
      const tag = mpRes.handedness?.[i]?.[0]?.categoryName || (i === 0 ? 'Right' : 'Left');
      detectedHands.push({ landmarks: pts, handedness: tag });
      if (tag.toLowerCase() === 'left' && leftHand.length === 0) {
        leftHand = pts;
      } else if (rightHand.length === 0) {
        rightHand = pts;
      } else if (leftHand.length === 0) {
        leftHand = pts;
      }
    }

    const baseLandmarks = {
      left_hand: leftHand,
      right_hand: rightHand,
      pose: [] as LandmarkPoint[],
      face: [] as LandmarkPoint[],
    };

    if (detectedHands.length === 0) {
      this.resetTracking();
      return {
        type: 'prediction',
        active_model: options.activeModel || 'unified',
        unified_branch: options.activeModel === 'unified' || !options.activeModel ? 'idle' : null,
        inference_mode: 'edge_onnx',
        label: 'No Sign Detected',
        display_name: 'Edge ONNX • Ready',
        confidence: 0,
        is_known_sign: false,
        is_stable: false,
        hand_detected: false,
        landmarks: baseLandmarks,
        latency_ms: Number((performance.now() - t0).toFixed(1)),
        guidance: 'Show your signing hand clearly inside the frame',
        rest_y: restY,
        ...this.getFacialPayload(),
      };
    }

    if (isRestingPose(detectedHands, restY)) {
      this.resetTracking();
      return {
        type: 'prediction',
        active_model: options.activeModel || 'unified',
        unified_branch: options.activeModel === 'unified' || !options.activeModel ? 'idle' : null,
        inference_mode: 'edge_onnx',
        label: 'RESTING',
        display_name: 'Hands Resting',
        confidence: 0,
        is_known_sign: false,
        is_stable: false,
        hand_detected: true,
        hands_in_subtitle_zone: true,
        landmarks: baseLandmarks,
        latency_ms: Number((performance.now() - t0).toFixed(1)),
        guidance: 'Raise your hands into the active zone to sign',
        rest_y: restY,
        ...this.getFacialPayload(),
      };
    }

    const activeKey = edgeKey;
    const activeMeta = meta;
    const activeSession = session;

    const inputName = activeSession.inputNames[0];
    const outputName = activeSession.outputNames[0];
    const twoHandsWebcam = detectedHands.length >= 2;
    const frame648 =
      activeKey === 'setu_unified_static_moe' || activeKey === 'setu_graph_static_36class'
        ? extractGraphV3Frame648d(detectedHands, !twoHandsWebcam)
        : null;

    if (frame648 && edgeKey === 'setu_unified_static_moe') {
      const leadHand = rightHand.length === 21 ? rightHand : leftHand;
      const wPt = leadHand[0];
      const ke =
        wPt && this.prevWristPos
          ? Math.hypot(wPt.x - this.prevWristPos.x, wPt.y - this.prevWristPos.y) * 20
          : 0;
      if (wPt) this.prevWristPos = { x: wPt.x, y: wPt.y };
      if (ke > this.peakEdgeKe) this.peakEdgeKe = ke;
      if (ke >= 0.14) this.lastEdgeMotionMs = nowMs;
      this.graphSeqBuffer.push(frame648);
      if (this.graphSeqBuffer.length > 24) this.graphSeqBuffer.shift();

      const dynamicActive =
        this.graphSeqBuffer.length >= 10 &&
        this.peakEdgeKe >= 0.14 &&
        nowMs - this.lastEdgeMotionMs <= 500 &&
        (ke < 0.22 || this.graphSeqBuffer.length % 4 === 0);
      if (dynamicActive) {
        const bundle = await this.ensureConformerBundle();
        if (bundle) {
          const seqBuf = new Float32Array(24 * 648);
          const padCount = 24 - this.graphSeqBuffer.length;
          for (let t = 0; t < 24; t++) {
            const srcIdx = Math.max(0, t - padCount);
            const cur = this.graphSeqBuffer[srcIdx];
            seqBuf.set(cur, t * 648);
            if (t > 0) {
              const prev = this.graphSeqBuffer[Math.max(0, srcIdx - 1)];
              for (let n = 0; n < 48; n++) {
                const base = t * 648 + n * 12;
                const pBase = Math.max(0, t - 1) * 648 + n * 12;
                seqBuf[base + 9] = (cur[n * 12] - prev[n * 12]) * 20;
                seqBuf[base + 10] = (cur[n * 12 + 1] - prev[n * 12 + 1]) * 20;
                seqBuf[base + 11] = (cur[n * 12 + 2] - prev[n * 12 + 2]) * 20;
                void pBase;
              }
            }
          }
          const seqTensor = new ort.Tensor('float32', seqBuf, [1, 24, 648]);
          const [cRes] = await Promise.all([
            bundle.session.run({ x_flat: seqTensor }),
            this.updateEdgeFacialState(video, nowMs, true),
          ]);
          const ctcData = cRes.ctc_logits?.data as Float32Array | undefined;
          const stData = cRes.state_logits?.data as Float32Array | undefined;
          const V = bundle.vocab.length;
          if (ctcData && V > 1) {
            const agg = new Float32Array(V);
            let wSum = 0;
            for (let t = 0; t < 24; t++) {
              const row = ctcData.subarray(t * V, (t + 1) * V);
              const probsT = softmaxWithTemperature(row, 1.0);
              const dynW = stData ? Math.max(0.1, softmaxWithTemperature(stData.subarray(t * 3, (t + 1) * 3), 1.0)[2] ?? 0.3) : 0.5;
              const w = dynW * (1 - (probsT[0] ?? 1));
              wSum += w;
              for (let v = 1; v < V; v++) agg[v] += probsT[v] * w;
            }
            if (wSum > 1e-4) {
              let bestIdx = 1;
              for (let v = 1; v < V; v++) {
                agg[v] /= wSum;
                const tok = bundle.vocab[v];
                if (tok && tok.length > 1 && tok !== 'no_sign' && agg[v] > agg[bestIdx]) bestIdx = v;
              }
              const dynLabel = bundle.vocab[bestIdx] || '';
              const dynConf = Number((agg[bestIdx] ?? 0).toFixed(4));
              if (dynLabel.length > 1 && dynConf >= Math.max(0.38, confThresh * 0.8)) {
                this.peakEdgeKe = 0;
                return {
                  type: 'prediction',
                  active_model: options.activeModel || 'unified',
                  unified_branch: 'dynamic',
                  inference_mode: 'edge_onnx',
                  label: dynLabel,
                  display_name: dynLabel.toUpperCase().replace(/_/g, ' '),
                  confidence: dynConf,
                  is_known_sign: true,
                  is_stable: true,
                  hand_detected: true,
                  hands_in_subtitle_zone: false,
                  landmarks: baseLandmarks,
                  latency_ms: Number((performance.now() - t0).toFixed(1)),
                  guidance: `Edge Conformer ONNX: ${dynLabel}`,
                  rest_y: restY,
                  ...this.getFacialPayload(),
                };
              }
            }
          }
        }
      }
    }

    const tensor =
      activeKey === 'setu_graph_static_36class' && frame648
        ? new ort.Tensor('float32', frame648, [1, 648])
        : new ort.Tensor('float32', extractDualHand126d(detectedHands), [1, 126]);
    const [results] = await Promise.all([
      activeSession.run({ [inputName]: tensor }),
      this.updateEdgeFacialState(video, nowMs, true),
    ]);
    const facialPayload = this.getFacialPayload();
    const logits = results[outputName].data as Float32Array | number[];
    const adjustedLogits = Array.from(logits);
    if (activeKey === 'setu_graph_static_36class') {
      const domLogits = results[activeSession.outputNames[1]]?.data as Float32Array | number[] | undefined;
      if (domLogits && domLogits.length >= 2) {
        const dProbs = softmaxWithTemperature(domLogits, 1.0);
        const alphaP = dProbs[0] ?? 0.5;
        const digitP = dProbs[1] ?? 0.5;
        const maxAlpha = Math.max(...adjustedLogits.slice(0, 26));
        const maxDigit = Math.max(...adjustedLogits.slice(26, 36));
        const lockDigits = twoHandsWebcam && (alphaP >= 0.25 || maxAlpha > maxDigit);
        if (lockDigits) {
          for (let i = 26; i < 36; i++) adjustedLogits[i] = -1e9;
        } else {
          const aBias = Math.log(Math.max(alphaP, 1e-4)) * 0.25;
          const dBias = Math.log(Math.max(digitP, 1e-4)) * 0.25;
          for (let i = 0; i < 26; i++) adjustedLogits[i] += aBias;
          for (let i = 26; i < 36; i++) adjustedLogits[i] += dBias;
        }
      }
    } else if (activeKey === 'setu_unified_static_moe' && twoHandsWebcam && activeMeta.classes.length === 36) {
      // 2-hand anatomical lockout: mirror backend unified_static_moe (e.g. bimanual Q vs 1-hand 9)
      for (let i = 0; i < activeMeta.classes.length; i++) {
        if (/^[0-9]$/.test(activeMeta.classes[i])) {
          adjustedLogits[i] = -1e9;
        }
      }
    }
    const effectiveTemp =
      activeKey === 'setu_unified_static_moe' || activeKey === 'setu_graph_static_36class' ? 1.0 : TEMPERATURE;
    const probs = softmaxWithTemperature(adjustedLogits, effectiveTemp);

    const ranked = activeMeta.classes
      .map((label, idx) => ({ label, confidence: probs[idx] ?? 0 }))
      .sort((a, b) => b.confidence - a.confidence);

    const top1 = ranked[0] || { label: 'UNCERTAIN', confidence: 0 };
    const isKnown = top1.confidence >= confThresh;

    if (isKnown && top1.label === this.stableLabel) {
      this.stableStreak += 1;
    } else if (isKnown) {
      this.stableLabel = top1.label;
      this.stableStreak = 1;
    } else {
      this.stableLabel = '';
      this.stableStreak = 0;
    }

    const isStable = isKnown && this.stableStreak >= 3;
    const top3Tuples: [string, number][] = ranked
      .slice(0, 3)
      .map((c) => [c.label, Number(c.confidence.toFixed(4))]);

    const probabilities: Record<string, number> = {};
    for (const c of ranked.slice(0, 5)) {
      probabilities[c.label] = Number(c.confidence.toFixed(4));
    }

    const formattedLabel =
      top1.label.length === 1 && /^\d$/.test(top1.label)
        ? `NUMBER ${top1.label}`
        : top1.label.length === 1
        ? `LETTER ${top1.label}`
        : top1.label;

    return {
      type: 'prediction',
      active_model: options.activeModel || 'unified',
      unified_branch: options.activeModel === 'unified' || !options.activeModel ? 'static' : null,
      inference_mode: 'edge_onnx',
      label: isKnown ? top1.label : 'UNCERTAIN',
      display_name: isKnown ? formattedLabel : `${top1.label}? (${activeMeta.displayName})`,
      confidence: Number(top1.confidence.toFixed(4)),
      candidates: ranked.slice(0, 3),
      is_known_sign: isKnown,
      is_stable: isStable,
      streak_count: this.stableStreak,
      required_streak: 3,
      probabilities,
      realsign_prediction:
        activeKey === 'realsign_multisigner' ||
        activeKey === 'realsign_static_36class' ||
        activeKey === 'setu_unified_static_moe' ||
        activeKey === 'setu_graph_static_36class'
          ? {
              letter: top1.label,
              confidence: Number(top1.confidence.toFixed(4)),
              is_known_sign: isKnown,
              top_3: top3Tuples,
            }
          : undefined,
      hand_detected: true,
      hands_in_subtitle_zone: false,
      landmarks: baseLandmarks,
      latency_ms: Number((performance.now() - t0).toFixed(1)),
      guidance: isKnown
        ? `Edge ONNX: ${top1.label}`
        : 'Hold sign steady in clear lighting',
      rest_y: restY,
      ...facialPayload,
    };
  }

  consumeStableToken(payload: RecognitionPayload): string | null {
    if (!payload.is_stable || !payload.label || payload.label === 'UNCERTAIN' || payload.label === 'RESTING') {
      return null;
    }
    if (payload.label === this.lastEmittedLetter) {
      return null;
    }
    this.lastEmittedLetter = payload.label;
    return payload.label;
  }
}

export const edgeOnnxEngine = new EdgeOnnxEngine();
