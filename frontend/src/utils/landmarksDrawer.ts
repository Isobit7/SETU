import type { LandmarkStyles } from '../types';

// Hand skeleton 21-point topology connections (MediaPipe Hands standard)
export const HAND_CONNECTIONS: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],        // Thumb
  [0, 5], [5, 6], [6, 7], [7, 8],        // Index
  [5, 9], [9, 10], [10, 11], [11, 12],   // Middle
  [9, 13], [13, 14], [14, 15], [15, 16], // Ring
  [13, 17], [17, 18], [18, 19], [19, 20],// Pinky
  [0, 17]                                // Palm base
];

/**
 * Draws clean hand skeleton connections and a minimal aesthetic square face framing box
 * (avoiding inner eyebrow curves, whiskers, or nose crosshairs).
 */
export function drawLandmarksOnCanvas(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  landmarks: {
    left_hand?: Array<{ x: number; y: number; z: number }>;
    right_hand?: Array<{ x: number; y: number; z: number }>;
    pose?: Array<{ x: number; y: number; z: number }>;
    face?: Array<{ x: number; y: number; z: number }>;
  },
  styles: LandmarkStyles,
  detectedObjects?: Array<{
    label: string;
    display_name: string;
    confidence: number;
    is_held: boolean;
    bbox: [number, number, number, number];
  }>,
  nmm?: {
    head_gesture?: string;
    is_question?: boolean;
  },
  showPointerCursor: boolean = false
) {
  ctx.clearRect(0, 0, width, height);

  const getPt = (p: { x: number; y: number }): [number, number] => {
    // When video is mirrored, flip X coordinate horizontally to match mirror preview
    const normX = styles.mirrored ? (1.0 - p.x) : p.x;
    return [normX * width, p.y * height];
  };

  // 0. Aesthetic 1:1 Square Face Framing Box (replaces inner eyebrow arcs & nose reticle)
  if (styles.showFace && landmarks.face && landmarks.face.length >= 10) {
    const facePts = landmarks.face;
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < facePts.length; i++) {
      const [fx, fy] = getPt(facePts[i]);
      if (fx < minX) minX = fx;
      if (fx > maxX) maxX = fx;
      if (fy < minY) minY = fy;
      if (fy > maxY) maxY = fy;
    }

    if (Number.isFinite(minX) && Number.isFinite(minY)) {
      const side = Math.max(56, Math.min(Math.max(maxX - minX, maxY - minY) * 1.18, Math.min(width, height) * 0.85));
      const half = side * 0.5;
      const cx = Math.min(Math.max((minX + maxX) * 0.5, half + 4), Math.max(half + 4, width - half - 4));
      const cy = Math.min(Math.max((minY + maxY) * 0.5, half + 4), Math.max(half + 4, height - half - 4));
      const x0 = cx - half;
      const y0 = cy - half;
      const x1 = x0 + side;
      const y1 = y0 + side;
      const corner = Math.min(20, Math.max(10, side * 0.14));
      const r = Math.min(8, corner * 0.45);

      const headGesture = nmm?.head_gesture || 'none';
      const accentStroke =
        headGesture === 'nod'
          ? 'rgba(52, 211, 153, 0.88)'
          : headGesture === 'shake'
          ? 'rgba(248, 113, 113, 0.88)'
          : nmm?.is_question
          ? 'rgba(251, 191, 36, 0.88)'
          : 'rgba(226, 232, 240, 0.72)';
      const hairlineStroke =
        headGesture === 'nod'
          ? 'rgba(52, 211, 153, 0.24)'
          : headGesture === 'shake'
          ? 'rgba(248, 113, 113, 0.24)'
          : nmm?.is_question
          ? 'rgba(251, 191, 36, 0.24)'
          : 'rgba(226, 232, 240, 0.18)';

      ctx.save();
      // Subtle translucent square border
      ctx.lineWidth = 1.0;
      ctx.strokeStyle = hairlineStroke;
      ctx.beginPath();
      if (typeof ctx.roundRect === 'function') {
        ctx.roundRect(x0, y0, side, side, r);
      } else {
        ctx.rect(x0, y0, side, side);
      }
      ctx.stroke();

      // Crisp rounded corner viewfinder brackets
      ctx.lineWidth = 2.0;
      ctx.strokeStyle = accentStroke;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      // Top-left
      ctx.moveTo(x0, y0 + corner);
      ctx.lineTo(x0, y0 + r);
      ctx.arcTo(x0, y0, x0 + r, y0, r);
      ctx.lineTo(x0 + corner, y0);
      // Top-right
      ctx.moveTo(x1 - corner, y0);
      ctx.lineTo(x1 - r, y0);
      ctx.arcTo(x1, y0, x1, y0 + r, r);
      ctx.lineTo(x1, y0 + corner);
      // Bottom-right
      ctx.moveTo(x1, y1 - corner);
      ctx.lineTo(x1, y1 - r);
      ctx.arcTo(x1, y1, x1 - r, y1, r);
      ctx.lineTo(x1 - corner, y1);
      // Bottom-left
      ctx.moveTo(x0 + corner, y1);
      ctx.lineTo(x0 + r, y1);
      ctx.arcTo(x0, y1, x0, y1 - r, r);
      ctx.lineTo(x0, y1 - corner);
      ctx.stroke();
      ctx.restore();
    }
  }

  // 1. Draw Left Hand (Vibrant Cyan / Sky Blue: #38bdf8)
  if (styles.showLeftHand && landmarks.left_hand && landmarks.left_hand.length > 0) {
    const pts = landmarks.left_hand;

    // Fast dual-pass neon glow (0ms GPU/CPU blur stall, replaces heavy shadowBlur)
    // Pass 1: Neon ambient glow underlay
    ctx.lineWidth = 3.0;
    ctx.strokeStyle = 'rgba(0, 240, 255, 0.22)';
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    for (const [s, e] of HAND_CONNECTIONS) {
      if (s < pts.length && e < pts.length) {
        const [x1, y1] = getPt(pts[s]);
        const [x2, y2] = getPt(pts[e]);
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
      }
    }
    ctx.stroke();

    // Pass 2: High-definition laser core
    ctx.lineWidth = 2.0;
    ctx.strokeStyle = '#38bdf8';
    ctx.beginPath();
    for (const [s, e] of HAND_CONNECTIONS) {
      if (s < pts.length && e < pts.length) {
        const [x1, y1] = getPt(pts[s]);
        const [x2, y2] = getPt(pts[e]);
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
      }
    }
    ctx.stroke();

    // Batched standard joints
    ctx.fillStyle = '#0284c7';
    ctx.beginPath();
    for (let i = 0; i < pts.length; i++) {
      if (![4, 8, 12, 16, 20].includes(i)) {
        const [px, py] = getPt(pts[i]);
        ctx.moveTo(px + 2.0, py);
        ctx.arc(px, py, 2.0, 0, 2 * Math.PI);
      }
    }
    ctx.fill();

    // Adaptive fingertip halos — shrink when tips are compressed (fist/B/D/P/Q/T signs)
    {
      const tipIndices = [4, 8, 12, 16, 20];
      // Compute minimum inter-tip distance to detect compressed hand poses
      let minTipDist = Infinity;
      for (let a = 0; a < tipIndices.length; a++) {
        for (let b = a + 1; b < tipIndices.length; b++) {
          const ia = tipIndices[a], ib = tipIndices[b];
          if (ia < pts.length && ib < pts.length) {
            const [ax, ay] = getPt(pts[ia]);
            const [bx, by] = getPt(pts[ib]);
            const d = Math.hypot(ax - bx, ay - by);
            if (d < minTipDist) minTipDist = d;
          }
        }
      }
      // If two tips are within 14px the hand is compressed — reduce halo to avoid blob
      const compressed = minTipDist < 14;
      const outerR = compressed ? 3.5 : 4.5;
      const innerR = compressed ? 2.5 : 3.0;

      ctx.fillStyle = 'rgba(56, 189, 248, 0.30)';
      ctx.beginPath();
      for (const i of tipIndices) {
        if (i < pts.length) {
          const [px, py] = getPt(pts[i]);
          ctx.moveTo(px + outerR, py);
          ctx.arc(px, py, outerR, 0, 2 * Math.PI);
        }
      }
      ctx.fill();

      ctx.fillStyle = '#7dd3fc';
      ctx.beginPath();
      for (const i of tipIndices) {
        if (i < pts.length) {
          const [px, py] = getPt(pts[i]);
          ctx.moveTo(px + innerR, py);
          ctx.arc(px, py, innerR, 0, 2 * Math.PI);
        }
      }
      ctx.fill();
    }
  }

  // 2. Draw Right Hand (Vibrant Emerald / Mint Green: #34d399)
  if (styles.showRightHand && landmarks.right_hand && landmarks.right_hand.length > 0) {
    const pts = landmarks.right_hand;

    // Fast dual-pass neon glow (0ms GPU/CPU blur stall, replaces heavy shadowBlur)
    // Pass 1: Neon ambient glow underlay
    ctx.lineWidth = 3.0;
    ctx.strokeStyle = 'rgba(16, 185, 129, 0.22)';
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    for (const [s, e] of HAND_CONNECTIONS) {
      if (s < pts.length && e < pts.length) {
        const [x1, y1] = getPt(pts[s]);
        const [x2, y2] = getPt(pts[e]);
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
      }
    }
    ctx.stroke();

    // Pass 2: High-definition laser core
    ctx.lineWidth = 2.0;
    ctx.strokeStyle = '#34d399';
    ctx.beginPath();
    for (const [s, e] of HAND_CONNECTIONS) {
      if (s < pts.length && e < pts.length) {
        const [x1, y1] = getPt(pts[s]);
        const [x2, y2] = getPt(pts[e]);
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
      }
    }
    ctx.stroke();

    // Batched standard joints
    ctx.fillStyle = '#059669';
    ctx.beginPath();
    for (let i = 0; i < pts.length; i++) {
      if (![4, 8, 12, 16, 20].includes(i)) {
        const [px, py] = getPt(pts[i]);
        ctx.moveTo(px + 2.0, py);
        ctx.arc(px, py, 2.0, 0, 2 * Math.PI);
      }
    }
    ctx.fill();

    // Adaptive fingertip halos — shrink when tips are compressed (fist/B/D/P/Q/T signs)
    {
      const tipIndices = [4, 8, 12, 16, 20];
      let minTipDist = Infinity;
      for (let a = 0; a < tipIndices.length; a++) {
        for (let b = a + 1; b < tipIndices.length; b++) {
          const ia = tipIndices[a], ib = tipIndices[b];
          if (ia < pts.length && ib < pts.length) {
            const [ax, ay] = getPt(pts[ia]);
            const [bx, by] = getPt(pts[ib]);
            const d = Math.hypot(ax - bx, ay - by);
            if (d < minTipDist) minTipDist = d;
          }
        }
      }
      const compressed = minTipDist < 14;
      const outerR = compressed ? 3.5 : 4.5;
      const innerR = compressed ? 2.5 : 3.0;

      ctx.fillStyle = 'rgba(52, 211, 153, 0.30)';
      ctx.beginPath();
      for (const i of tipIndices) {
        if (i < pts.length) {
          const [px, py] = getPt(pts[i]);
          ctx.moveTo(px + outerR, py);
          ctx.arc(px, py, outerR, 0, 2 * Math.PI);
        }
      }
      ctx.fill();

      ctx.fillStyle = '#a7f3d0';
      ctx.beginPath();
      for (const i of tipIndices) {
        if (i < pts.length) {
          const [px, py] = getPt(pts[i]);
          ctx.moveTo(px + innerR, py);
          ctx.arc(px, py, innerR, 0, 2 * Math.PI);
        }
      }
      ctx.fill();
    }
  }

  // 3. Inter-Hand Contact & Proximity Indicator (Crucial for B, D, P, Q, T Two-Handed ISL Gestures)
  if (
    styles.showLeftHand &&
    styles.showRightHand &&
    landmarks.left_hand &&
    landmarks.left_hand.length > 0 &&
    landmarks.right_hand &&
    landmarks.right_hand.length > 0
  ) {
    const leftPts = landmarks.left_hand;
    const rightPts = landmarks.right_hand;
    const CONTACT_DIST_PX = 32.0;
    const keyIndices = [0, 4, 8, 12, 16, 20]; // Wrists and fingertips

    for (const li of keyIndices) {
      if (li >= leftPts.length) continue;
      const [lx, ly] = getPt(leftPts[li]);

      for (const ri of keyIndices) {
        if (ri >= rightPts.length) continue;
        const [rx, ry] = getPt(rightPts[ri]);
        const dist = Math.hypot(lx - rx, ly - ry);

        if (dist <= CONTACT_DIST_PX) {
          const midX = (lx + rx) / 2;
          const midY = (ly + ry) / 2;

          // Glowing contact pulse indicator
          ctx.save();
          ctx.beginPath();
          ctx.arc(midX, midY, 8.0, 0, 2 * Math.PI);
          ctx.fillStyle = 'rgba(236, 72, 153, 0.45)'; // Vibrant Rose pulse
          ctx.fill();

          ctx.beginPath();
          ctx.arc(midX, midY, 3.5, 0, 2 * Math.PI);
          ctx.fillStyle = '#f43f5e';
          ctx.fill();

          // Delicate connecting bridge
          ctx.beginPath();
          ctx.setLineDash([3, 3]);
          ctx.lineWidth = 1.5;
          ctx.strokeStyle = '#f43f5e';
          ctx.moveTo(lx, ly);
          ctx.lineTo(rx, ry);
          ctx.stroke();
          ctx.restore();
        }
      }
    }
  }

  // 4. Fingertip Pointer Reticle (active when Left/Right disambiguation boxes are open)
  if (showPointerCursor) {
    const drawPointerRing = (handPts: Array<{ x: number; y: number }> | undefined, color: string) => {
      if (!handPts || handPts.length <= 8) return;
      const [fx, fy] = getPt(handPts[8]);
      ctx.save();
      ctx.beginPath();
      ctx.arc(fx, fy, 11.5, 0, 2 * Math.PI);
      ctx.lineWidth = 2.0;
      ctx.strokeStyle = color;
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(fx, fy, 4.5, 0, 2 * Math.PI);
      ctx.fillStyle = '#fef08a';
      ctx.fill();
      ctx.restore();
    };
    if (styles.showLeftHand) drawPointerRing(landmarks.left_hand, '#38bdf8');
    if (styles.showRightHand) drawPointerRing(landmarks.right_hand, '#34d399');
  }

  // 5. Detected Physical Objects Bounding Boxes (Show-and-Sign Multimodal Grounding)
  if (detectedObjects && detectedObjects.length > 0) {
    for (const obj of detectedObjects) {
      // Only draw bounding boxes for held objects actively participating in Show-and-Sign
      if (!obj.is_held || !obj.bbox || obj.bbox.length < 4) continue;
      const [ymin, xmin, ymax, xmax] = obj.bbox;

      // Coordinate mapping with mirror horizontal flip support
      const leftNorm = styles.mirrored ? (1.0 - xmax) : xmin;
      const rightNorm = styles.mirrored ? (1.0 - xmin) : xmax;
      const x1 = Math.max(0, leftNorm * width);
      const y1 = Math.max(0, ymin * height);
      const boxW = Math.min(width - x1, Math.max(20, (rightNorm - leftNorm) * width));
      const boxH = Math.min(height - y1, Math.max(20, (ymax - ymin) * height));

      const isHeld = obj.is_held;
      const strokeColor = isHeld ? '#f59e0b' : '#38bdf8'; // Amber Gold if held near hand, else Sky Cyan
      const bgColor = isHeld ? 'rgba(245, 158, 11, 0.12)' : 'rgba(56, 189, 248, 0.08)';

      ctx.save();
      // Bounding box outline
      ctx.lineWidth = isHeld ? 2.5 : 1.8;
      ctx.strokeStyle = strokeColor;
      ctx.fillStyle = bgColor;
      ctx.beginPath();
      ctx.roundRect(x1, y1, boxW, boxH, 8);
      ctx.fill();
      ctx.stroke();

      // Top label badge
      const tagText = `${obj.display_name} ${Math.round(obj.confidence * 100)}%${isHeld ? ' • HELD' : ''}`;
      ctx.font = '600 11px system-ui, -apple-system, sans-serif';
      const textMetrics = ctx.measureText(tagText);
      const badgeW = textMetrics.width + 14;
      const badgeH = 20;
      const badgeY = Math.max(2, y1 - badgeH - 2);

      ctx.fillStyle = strokeColor;
      ctx.beginPath();
      ctx.roundRect(x1, badgeY, badgeW, badgeH, 4);
      ctx.fill();

      ctx.fillStyle = '#0f172a';
      ctx.fillText(tagText, x1 + 7, badgeY + 14);
      ctx.restore();
    }
  }
}
