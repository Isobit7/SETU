import { describe, expect, it } from 'vitest';
import { HUMAN_ISL_DATABASE } from '../src/data/islDatabase';
import {
  extractDualHand126d,
  extractGraphV3Frame648d,
  isRestingPose,
  normalizeWristCoordinates,
  resolveEdgeModelKey,
  softmaxWithTemperature,
  translateEdgeTokensLocally,
} from '../src/services/edgeOnnxInference';

function makeMockHand(dxOffset = 0, wristY = 0.5) {
  const pts = Array.from({ length: 21 }, (_, idx) => ({
    x: 0.5 + dxOffset + idx * 0.005,
    y: wristY - idx * 0.015,
    z: 0.01 * (idx % 3),
  }));
  pts[0] = { x: 0.5 + dxOffset, y: wristY, z: 0 };
  pts[9] = { x: 0.52 + dxOffset, y: wristY - 0.12, z: -0.02 };
  return pts;
}

describe('edgeOnnxInference geometry & calibration', () => {
  it('anchors wrist at origin and middle MCP at (0, -1, 0)', () => {
    const hand = makeMockHand(0, 0.55);
    const vec63 = normalizeWristCoordinates(hand);
    expect(vec63.length).toBe(63);
    expect(vec63[0]).toBe(0);
    expect(vec63[1]).toBe(0);
    expect(vec63[2]).toBe(0);
    expect(vec63[9 * 3]).toBe(0);
    expect(vec63[9 * 3 + 1]).toBe(-1);
    expect(vec63[9 * 3 + 2]).toBe(0);
  });

  it('mirrors single left-hand vector across X into canonical right slot [63..126)', () => {
    const hand = makeMockHand(0.1, 0.5);
    const rightOnly = extractDualHand126d([{ landmarks: hand, handedness: 'Right' }]);
    const leftOnly = extractDualHand126d([{ landmarks: hand, handedness: 'Left' }]);

    const leftSlotEnergy = Array.from(leftOnly.slice(0, 63)).reduce((s, v) => s + Math.abs(v), 0);
    expect(leftSlotEnergy).toBe(0);

    const xIdx = 63 + 8 * 3;
    expect(leftOnly[xIdx]).toBeCloseTo(-rightOnly[xIdx], 5);
    expect(leftOnly[xIdx + 1]).toBeCloseTo(rightOnly[xIdx + 1], 5);
  });

  it('respects resting-zone vertical threshold calibration', () => {
    const raised = [{ landmarks: makeMockHand(0, 0.45) }];
    const lowered = [{ landmarks: makeMockHand(0, 0.88) }];

    expect(isRestingPose(raised, 0.85)).toBe(false);
    expect(isRestingPose(lowered, 0.85)).toBe(true);
    expect(isRestingPose(lowered, 0.92)).toBe(false);
  });

  it('computes stable temperature softmax and resolves ONNX model keys', () => {
    const probs = softmaxWithTemperature([2.0, 0.5, -1.0], 0.75);
    const sum = probs.reduce((a, b) => a + b, 0);
    expect(sum).toBeCloseTo(1, 5);
    expect(probs[0]).toBeGreaterThan(probs[1]);
    expect(resolveEdgeModelKey('isl_numerals')).toBe('isl_numerals');
    expect(resolveEdgeModelKey('realsign')).toBe('realsign_multisigner');
    expect(resolveEdgeModelKey('dynamic_unified')).toBe('setu_unified_static_moe');
    expect(resolveEdgeModelKey('unified')).toBe('setu_unified_static_moe');
  });

  it('provides local Edge English translation fallback and covers digits + Amrita avatar signs', () => {
    expect(translateEdgeTokensLocally(['ME', 'WATER', 'WANT'])).toBe('I want some water.');
    expect(translateEdgeTokensLocally(['GOOD_MORNING'])).toBe('Good morning!');
    expect(translateEdgeTokensLocally(['I', 'TEA', 'WANT', 'NOT'])).toBe('I do not want tea.');
    for (const d of ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']) {
      expect(HUMAN_ISL_DATABASE[d]).toBeDefined();
    }
    for (const sign of ['MOTHER', 'FATHER', 'BROTHER', 'STUDENT', 'WORK', 'WRITE', 'YOU_ARE_PERFECT', 'GOOD_QUESTIONS']) {
      expect(HUMAN_ISL_DATABASE[sign]).toBeDefined();
    }
  });

  it('extracts valid 648-D SETU-Graph v3 tensor with camera orientation & single-left canonicalization', () => {
    const rhOnly = extractGraphV3Frame648d([{ landmarks: makeMockHand(0.1, 0.5), handedness: 'Right' }], true);
    const lhCanonical = extractGraphV3Frame648d([{ landmarks: makeMockHand(0.1, 0.5), handedness: 'Left' }], true);
    expect(rhOnly.length).toBe(648);
    expect(lhCanonical.length).toBe(648);
    // gvec[68]=has_rh=1, gvec[69]=has_lh=0, gvec[71]=has_camera_orientation=1
    expect(rhOnly[576 + 68]).toBe(1);
    expect(rhOnly[576 + 69]).toBe(0);
    expect(rhOnly[576 + 71]).toBe(1);
    expect(lhCanonical[576 + 68]).toBe(1);
    expect(lhCanonical[576 + 69]).toBe(0);

    const twoHands = extractGraphV3Frame648d(
      [
        { landmarks: makeMockHand(-0.12, 0.5), handedness: 'Right' },
        { landmarks: makeMockHand(0.12, 0.5), handedness: 'Left' },
      ],
      false
    );
    expect(twoHands[576 + 68]).toBe(1);
    expect(twoHands[576 + 69]).toBe(1);
    expect(twoHands[576 + 67]).toBeGreaterThan(0);
  });
});
