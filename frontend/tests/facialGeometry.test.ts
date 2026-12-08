import { describe, expect, it } from 'vitest';
import {
  describeFacialCues,
  extractFacial84d,
  extractFacialGeometry32d,
  FACIAL_FEATURE_DIM,
  FACIAL_INTENT_CLASSES,
  parseBlendshapeScores,
} from '../src/utils/facialGeometry';

function makeMockFace(tilt = 0, scale = 1, mirrorX = false) {
  const pts = Array.from({ length: 468 }, (_, i) => ({
    x: 0.42 + ((i * 37) % 16) * 0.01,
    y: 0.32 + ((i * 53) % 24) * 0.01,
    z: ((i % 5) - 2) * 0.005,
  }));
  pts[33] = { x: 0.4, y: 0.4, z: 0 };
  pts[263] = { x: 0.6, y: 0.4, z: 0 };
  pts[168] = { x: 0.5, y: 0.4, z: 0 };
  pts[152] = { x: 0.5, y: 0.62, z: 0 };
  pts[10] = { x: 0.5, y: 0.25, z: 0 };

  const c = Math.cos(tilt);
  const s = Math.sin(tilt);
  return pts.map((p) => {
    const px = (p.x - 0.5) * scale;
    const py = (p.y - 0.5) * scale;
    const rx = 0.5 + (px * c - py * s);
    const ry = 0.5 + (px * s + py * c);
    return {
      x: mirrorX ? 1 - rx : rx,
      y: ry,
      z: p.z * scale,
    };
  });
}

describe('facialGeometry 84-D invariant extractor', () => {
  it('returns clean zero vectors when landmarks or blendshapes are absent', () => {
    const z = extractFacial84d(null, null);
    expect(z.length).toBe(FACIAL_FEATURE_DIM);
    expect(Array.from(z).every((v) => v === 0)).toBe(true);
  });

  it('symmetrizes lateral blendshapes into mirror-invariant pairs', () => {
    const a = parseBlendshapeScores([
      { categoryName: 'mouthSmileLeft', score: 0.8 },
      { categoryName: 'mouthSmileRight', score: 0.2 },
    ]);
    const b = parseBlendshapeScores({
      mouthSmileLeft: 0.2,
      mouthSmileRight: 0.8,
    });
    expect(a[44]).toBeCloseTo(0.5, 5);
    expect(a[45]).toBeCloseTo(0.6, 5);
    expect(b[44]).toBeCloseTo(0.5, 5);
    expect(b[45]).toBeCloseTo(0.6, 5);
  });

  it('maintains scale, roll, and X-mirror invariance on 32-D FACS geometry', () => {
    const base = extractFacialGeometry32d(makeMockFace(0, 1, false));
    const tilted = extractFacialGeometry32d(makeMockFace(0.22, 1.4, false));
    const mirrored = extractFacialGeometry32d(makeMockFace(0.22, 1.4, true));
    expect(base[31]).toBe(1);
    for (let i = 0; i < 28; i++) {
      expect(Math.abs(base[i] - tilted[i])).toBeLessThan(1e-4);
      expect(Math.abs(tilted[i] - mirrored[i])).toBeLessThan(1e-4);
    }
  });

  it('covers all 6 target classes with descriptive UI explanations', () => {
    expect(FACIAL_INTENT_CLASSES.length).toBe(6);
    const vec = extractFacial84d(makeMockFace(), { browInnerUp: 0.45, eyeWideLeft: 0.2, eyeWideRight: 0.2 });
    expect(vec.length).toBe(84);
    expect(describeFacialCues(vec, 'question_surprise')).toContain('Question');
  });
});
