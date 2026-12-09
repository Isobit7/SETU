import React, { useState, useEffect, useRef, useCallback } from 'react';
import {
  Award,
  CheckCircle2,
  ChevronRight,
  RotateCcw,
  Target,
  Activity,
  Volume2,
  X,
  PlayCircle,
  PauseCircle,
  Shuffle,
  AlertCircle,
} from 'lucide-react';
import type { RecognitionPayload } from '../types';
import { Avatar3DViewer } from './Avatar3DViewer';

export interface PracticeStudioProps {
  currentResult: RecognitionPayload | null;
  onSpeak?: (text: string, lang?: string) => void;
  onClose?: () => void;
}

const ALPHABET_LIST = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('');

const ALPHABET_GUIDES: Record<string, { desc: string; tips: string; isTwoHanded?: boolean }> = {
  A: {
    desc: 'Dual-Hand ISL A: Form closed fists on both hands and press upright thumbs together at chest center.',
    tips: 'Keep both hands visible inside the camera frame.',
    isTwoHanded: true,
  },
  B: {
    desc: 'Dual-Hand ISL B: Curve both hands into thumb-index loops and bring fingertips together upright.',
    tips: 'Drag the 3D Hand Close-Up model to see both thumb-index rings clearly.',
    isTwoHanded: true,
  },
  C: {
    desc: 'Curve thumb and four fingers into an open semi-circular "C" arch facing sideways.',
    tips: 'Keep a clear curved opening between fingertips and thumb tip.',
  },
  D: {
    desc: 'Dual-Hand ISL D: Left index points straight up (stem); right index and thumb curve to enclose the D-bow.',
    tips: 'Hold both hands steady at chest height.',
    isTwoHanded: true,
  },
  E: {
    desc: 'Dual-Hand ISL E: Left index stands upright while right curved index hooks diagonally across top.',
    tips: 'Keep the remaining fingers curled.',
    isTwoHanded: true,
  },
  F: {
    desc: 'Dual-Hand ISL F: Place right index and middle fingers perpendicularly across left index and middle fingers.',
    tips: 'Rotate the 3D Hand Close-Up view to inspect the perpendicular crossing.',
    isTwoHanded: true,
  },
  G: {
    desc: 'Dual-Hand ISL G: Close both fists and stack your right fist on top of your left fist.',
    tips: 'Keep thumbs facing upward/inward cleanly.',
    isTwoHanded: true,
  },
  H: {
    desc: 'Dual-Hand ISL H: Hold left palm open facing upward and sweep right flat palm smoothly across it.',
    tips: 'Keep both open palms clearly visible.',
    isTwoHanded: true,
  },
  I: {
    desc: 'Form a closed fist with dominant hand and extend only the pinky straight up.',
    tips: 'Tuck thumb over folded index, middle, and ring fingers.',
  },
  J: {
    desc: 'Dual-Hand ISL J: Trace a curved J arc with right index finger down onto open left palm.',
    tips: 'Follow the 3D motion trail curve.',
    isTwoHanded: true,
  },
  K: {
    desc: 'Dual-Hand ISL K: Point left index straight upright; hook right index knuckle against mid-stem.',
    tips: 'Keep left index vertical as anchor.',
    isTwoHanded: true,
  },
  L: {
    desc: 'Extend index finger straight up and thumb outward at 90 degrees to form an "L".',
    tips: 'Form a crisp 90-degree corner.',
  },
  M: {
    desc: 'Dual-Hand ISL M: Lay three right fingers (index, middle, ring) diagonally across flat open left palm.',
    tips: 'Three fingers = M; two fingers = N.',
    isTwoHanded: true,
  },
  N: {
    desc: 'Dual-Hand ISL N: Lay two right fingers (index, middle) diagonally across flat open left palm.',
    tips: 'Only index & middle rest on the palm (contrast with M).',
    isTwoHanded: true,
  },
  O: {
    desc: 'Curve all fingertips smoothly to touch thumb tip, forming a hollow circle ("O").',
    tips: 'Fingertips meet thumb cleanly at center.',
  },
  P: {
    desc: 'Dual-Hand ISL P: Left index points straight up; right thumb-index loop touches left fingertip.',
    tips: 'Keep left index upright and steady.',
    isTwoHanded: true,
  },
  Q: {
    desc: 'Dual-Hand ISL Q: Form an O-ring with your left hand and hook right index into the base of the ring.',
    tips: 'Keep both hands clearly centered.',
    isTwoHanded: true,
  },
  R: {
    desc: 'Dual-Hand ISL R: Curl right index into a hook and place it inside your flat upward-facing left palm.',
    tips: 'Inspect the 3D Side angle to see the hooked index on palm.',
    isTwoHanded: true,
  },
  S: {
    desc: 'Dual-Hand ISL S: Form loose fists on both hands and interlock both pinky fingers cleanly.',
    tips: 'Hold fists level at chest height.',
    isTwoHanded: true,
  },
  T: {
    desc: 'Dual-Hand ISL T: Point left index straight up; place horizontal right index across top tip forming a T.',
    tips: 'Keep right index horizontal over left index tip.',
    isTwoHanded: true,
  },
  U: {
    desc: 'Extend index and middle fingers straight up pressed tightly together.',
    tips: 'Keep fingers touching together (contrast with spread V).',
  },
  V: {
    desc: 'Extend index and middle fingers straight up and spread wide apart into a sharp "V".',
    tips: 'Keep clear V separation between index and middle.',
  },
  W: {
    desc: 'Dual-Hand ISL W: Angle both open hands outward and interlock splayed fingers cleanly at chest center.',
    tips: 'Keep fingers visibly spread and interlaced.',
    isTwoHanded: true,
  },
  X: {
    desc: 'Dual-Hand ISL X: Extend both index fingers and cross them diagonally at center forming an X.',
    tips: 'Curl middle, ring, and pinky fingers inward.',
    isTwoHanded: true,
  },
  Y: {
    desc: 'Dual-Hand ISL Y: Spread left thumb and index wide; place right index into the web between them.',
    tips: 'Keep left palm open toward camera.',
    isTwoHanded: true,
  },
  Z: {
    desc: 'Dual-Hand ISL Z: Hold left flat palm upright and touch slanted right flat palm edge against it.',
    tips: 'Inspect the 3D Hand Close-Up to see the slanted contact.',
    isTwoHanded: true,
  },
};

const COMMON_SIGNS = [
  { id: 'hello', label: 'HELLO', desc: 'Raise dominant hand near temple and wave gently outward.' },
  { id: 'thank_you', label: 'THANK YOU', desc: 'Touch fingertips of flat hand to chin and move forward toward other person.' },
  { id: 'namaste', label: 'NAMASTE', desc: 'Join palms together in front of chest in traditional respectful gesture.' },
  { id: 'water', label: 'WATER', desc: 'Hold W-hand or cup gesture near mouth and tilt toward lips.' },
  { id: 'food', label: 'FOOD', desc: 'Bring fingertips together and tap lightly toward lips twice.' },
  { id: 'help', label: 'HELP', desc: 'Place closed fist with thumb up onto flat open palm of other hand.' },
];

let sharedAudioCtx: AudioContext | null = null;
const getAudioContext = (): AudioContext | null => {
  try {
    if (typeof window === 'undefined') return null;
    const AudioContextClass =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AudioContextClass) return null;
    if (!sharedAudioCtx || sharedAudioCtx.state === 'closed') {
      sharedAudioCtx = new AudioContextClass();
    }
    if (sharedAudioCtx.state === 'suspended') {
      void sharedAudioCtx.resume();
    }
    return sharedAudioCtx;
  } catch {
    return null;
  }
};

/** Synthesize a gentle celebratory chime using browser native Web Audio API */
const playSuccessChime = () => {
  try {
    const ctx = getAudioContext();
    if (!ctx) return;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(523.25, ctx.currentTime); // C5
    osc.frequency.exponentialRampToValueAtTime(659.25, ctx.currentTime + 0.12); // E5
    osc.frequency.exponentialRampToValueAtTime(783.99, ctx.currentTime + 0.25); // G5
    gain.gain.setValueAtTime(0.18, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.4);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.4);
  } catch {
    // AudioContext blocked or unsupported, fail silently
  }
};

const NUMERALS_LIST = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'];

export const PracticeStudio: React.FC<PracticeStudioProps> = ({
  currentResult,
  onSpeak,
  onClose,
}) => {
  const [mode, setMode] = useState<'alphabet' | 'phrases' | 'numerals'>('alphabet');
  const [viewerMode, setViewerMode] = useState<'hand_3d' | 'avatar'>('hand_3d');
  const [selectedTarget, setSelectedTarget] = useState<string>('A');
  const [streak, setStreak] = useState<number>(0);
  const [holdProgress, setHoldProgress] = useState<number>(0);
  const [isSuccess, setIsSuccess] = useState<boolean>(false);
  const [autoAdvance, setAutoAdvance] = useState<boolean>(true);
  const [isShuffle, setIsShuffle] = useState<boolean>(false);

  const autoAdvanceTimeoutRef = useRef<number | null>(null);

  const rawLabel = currentResult?.label || 'no_sign';
  const currentDetected = rawLabel.replace('_', ' ').toUpperCase();
  const currentConfidence = currentResult?.confidence || 0;

  // Flexible target match (letter "A" or "LETTER A" or phrase match)
  const isMatch = Boolean(
    currentResult?.is_known_sign &&
      (currentDetected === selectedTarget.toUpperCase() ||
        currentDetected === `LETTER ${selectedTarget.toUpperCase()}` ||
        rawLabel.toLowerCase() === selectedTarget.toLowerCase()) &&
      currentConfidence >= 0.45
  );

  // Hold timer: User must hold the correct sign steady for ~1.0s to score
  useEffect(() => {
    if (!isMatch || isSuccess) return;
    let progress = 0;
    const timer = window.setInterval(() => {
      progress = Math.min(100, progress + 20);
      setHoldProgress(progress);
      if (progress >= 100) {
        window.clearInterval(timer);
        setIsSuccess(true);
        setStreak((s) => s + 1);
        playSuccessChime();
        if (onSpeak) onSpeak(`Correct! That is ${selectedTarget}!`, 'en-IN');
      }
    }, 140);
    return () => {
      window.clearInterval(timer);
    };
  }, [isMatch, isSuccess, selectedTarget, onSpeak]);

  const handleNext = useCallback(() => {
    if (autoAdvanceTimeoutRef.current) {
      clearTimeout(autoAdvanceTimeoutRef.current);
      autoAdvanceTimeoutRef.current = null;
    }
    setIsSuccess(false);
    setHoldProgress(0);

    if (mode === 'alphabet' || mode === 'numerals') {
      const pool = mode === 'alphabet' ? ALPHABET_LIST : NUMERALS_LIST;
      if (isShuffle) {
        const nextItems = pool.filter((l) => l !== selectedTarget);
        const randomItem = nextItems[Math.floor(Math.random() * nextItems.length)];
        setSelectedTarget(randomItem);
      } else {
        const idx = pool.indexOf(selectedTarget);
        const nextIdx = (idx + 1) % pool.length;
        setSelectedTarget(pool[nextIdx]);
      }
    } else {
      if (isShuffle) {
        const nextSigns = COMMON_SIGNS.filter((s) => s.label !== selectedTarget);
        const randomSign = nextSigns[Math.floor(Math.random() * nextSigns.length)];
        setSelectedTarget(randomSign.label);
      } else {
        const idx = COMMON_SIGNS.findIndex((s) => s.label === selectedTarget);
        const nextIdx = (idx + 1) % COMMON_SIGNS.length;
        setSelectedTarget(COMMON_SIGNS[nextIdx].label);
      }
    }
  }, [mode, isShuffle, selectedTarget]);

  // Auto-advance trigger after success
  useEffect(() => {
    if (isSuccess && autoAdvance) {
      autoAdvanceTimeoutRef.current = window.setTimeout(() => {
        handleNext();
      }, 1200);
    }
    return () => {
      if (autoAdvanceTimeoutRef.current) {
        clearTimeout(autoAdvanceTimeoutRef.current);
      }
    };
  }, [isSuccess, autoAdvance, handleNext]);

  const displayHoldProgress = isSuccess ? 100 : isMatch ? holdProgress : 0;

  const handleReset = () => {
    setStreak(0);
    setIsSuccess(false);
    setHoldProgress(0);
  };

  const isDualHandedAlphabet =
    mode === 'alphabet' && Boolean(ALPHABET_GUIDES[selectedTarget]?.isTwoHanded);

  return (
    <div className={`practice-studio-card ${isSuccess ? 'practice-success-state' : ''}`}>
      {/* 1. Header Toolbar */}
      <div className="practice-header">
        <div className="practice-header-left">
          <div className="practice-icon-wrap" aria-hidden="true">
            <Target size={15} />
          </div>
          <div className="practice-title-group">
            <h3 className="practice-title">Practice Studio</h3>
          </div>
        </div>

        <div className="practice-header-right">
          <div className="practice-streak-pill" title="Consecutive matched signs">
            <Award size={13} />
            <span className="metric-value">Streak {streak}</span>
          </div>

          <button
            type="button"
            className="practice-mini-btn"
            onClick={handleReset}
            title="Reset streak to 0"
            aria-label="Reset streak"
          >
            <RotateCcw size={13} />
          </button>

          {onClose && (
            <button
              type="button"
              className="practice-mini-btn practice-close-btn"
              onClick={onClose}
              title="Return to live translator"
              aria-label="Close practice studio"
            >
              <X size={14} />
            </button>
          )}
        </div>
      </div>

      {/* 2. Mode Selector & Exercise Options */}
      <div className="practice-controls-strip">
        <div className="practice-mode-pills" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'alphabet'}
            className={`practice-tab-btn ${mode === 'alphabet' ? 'active' : ''}`}
            onClick={() => {
              setMode('alphabet');
              setSelectedTarget('A');
              setIsSuccess(false);
              setHoldProgress(0);
            }}
          >
            Alphabet (A–Z)
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'phrases'}
            className={`practice-tab-btn ${mode === 'phrases' ? 'active' : ''}`}
            onClick={() => {
              setMode('phrases');
              setSelectedTarget(COMMON_SIGNS[0].label);
              setIsSuccess(false);
              setHoldProgress(0);
            }}
          >
            Conversational Signs
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'numerals'}
            className={`practice-tab-btn ${mode === 'numerals' ? 'active' : ''}`}
            onClick={() => {
              setMode('numerals');
              setSelectedTarget('0');
              setIsSuccess(false);
              setHoldProgress(0);
            }}
          >
            Numbers (0–9)
          </button>
        </div>

        <div className="practice-toggles-group">
          {/* Auto-Next Toggle */}
          <button
            type="button"
            className={`practice-pill-toggle ${autoAdvance ? 'active' : ''}`}
            onClick={() => setAutoAdvance(!autoAdvance)}
            title="Auto-advance to next sign upon successful hold"
          >
            {autoAdvance ? <PlayCircle size={12} /> : <PauseCircle size={12} />}
            <span>Auto: {autoAdvance ? 'ON' : 'OFF'}</span>
          </button>

          {/* Shuffle Toggle */}
          <button
            type="button"
            className={`practice-pill-toggle ${isShuffle ? 'active' : ''}`}
            onClick={() => setIsShuffle(!isShuffle)}
            title="Shuffle sign sequence"
          >
            <Shuffle size={12} />
            <span>{isShuffle ? 'Random' : 'Linear'}</span>
          </button>
        </div>
      </div>

      {/* 3. Horizontal Target Selector Carousel */}
      <div className="practice-chips-scroll" role="radiogroup" aria-label="Select Target Sign">
        {mode === 'alphabet' || mode === 'numerals'
          ? (mode === 'alphabet' ? ALPHABET_LIST : NUMERALS_LIST).map((item) => (
              <button
                key={item}
                type="button"
                role="radio"
                aria-checked={selectedTarget === item}
                onClick={() => {
                  setSelectedTarget(item);
                  setIsSuccess(false);
                  setHoldProgress(0);
                }}
                className={`practice-chip ${selectedTarget === item ? 'active' : ''}`}
              >
                {item}
              </button>
            ))
          : COMMON_SIGNS.map((s) => (
              <button
                key={s.id}
                type="button"
                role="radio"
                aria-checked={selectedTarget === s.label}
                onClick={() => {
                  setSelectedTarget(s.label);
                  setIsSuccess(false);
                  setHoldProgress(0);
                }}
                className={`practice-chip phrase-chip ${selectedTarget === s.label ? 'active' : ''}`}
              >
                {s.label}
              </button>
            ))}
      </div>

      {/* 4. Target Challenge Details Card */}
      <div className="practice-challenge-card">
        <div className="challenge-card-header">
          <span className="challenge-label">Target Challenge</span>
          {isDualHandedAlphabet && (
            <span className="challenge-dual-badge">
              <AlertCircle size={11} />
              <span>Two Hands Required</span>
            </span>
          )}
        </div>

        <div className="challenge-target-name">
          {mode === 'alphabet'
            ? `Letter ${selectedTarget}`
            : mode === 'numerals'
            ? `Number ${selectedTarget}`
            : selectedTarget}
        </div>

        {/* Interactive 3D WebGL Hand Close-Up & Upper-Body Signer Switcher */}
        <div className="practice-model-switcher">
          <span className="practice-model-label">3D View:</span>
          <div className="practice-model-toggle-group">
            <button
              type="button"
              className={`practice-model-btn ${viewerMode === 'hand_3d' ? 'active' : ''}`}
              onClick={() => setViewerMode('hand_3d')}
            >
              3D Hand Close-Up
            </button>
            <button
              type="button"
              className={`practice-model-btn ${viewerMode === 'avatar' ? 'active' : ''}`}
              onClick={() => setViewerMode('avatar')}
            >
              3D Signer Avatar
            </button>
          </div>
        </div>

        <div className="practice-avatar-container">
          <Avatar3DViewer
            currentSign={selectedTarget}
            isTwoHanded={mode === 'alphabet' && isDualHandedAlphabet ? true : undefined}
            cameraPreset={viewerMode === 'hand_3d' ? 'hand_zoom' : 'front'}
            minHeight={290}
            enableHeadMovement={true}
          />
        </div>

        <p className="challenge-instruction">
          {mode === 'alphabet'
            ? ALPHABET_GUIDES[selectedTarget]?.desc || `Hold your hand in canonical ISL pose for "${selectedTarget}".`
            : mode === 'numerals'
            ? `Form single-hand ISL numeral "${selectedTarget}" clearly in front of the camera.`
            : COMMON_SIGNS.find((s) => s.label === selectedTarget)?.desc}
        </p>

        {mode === 'alphabet' && ALPHABET_GUIDES[selectedTarget]?.tips && (
          <div className="challenge-pro-tip">
            <strong>Pro Tip:</strong> {ALPHABET_GUIDES[selectedTarget].tips}
          </div>
        )}

        <div className="challenge-actions-row">
          {onSpeak && (
            <button
              type="button"
              className="practice-action-btn speak-btn"
              onClick={() => onSpeak(selectedTarget, 'en-IN')}
              title="Hear pronunciation"
            >
              <Volume2 size={13} />
              <span>Hear Sign</span>
            </button>
          )}

          <button
            type="button"
            className="practice-action-btn next-btn"
            onClick={handleNext}
            title="Skip to next sign"
          >
            <span>Next Sign</span>
            <ChevronRight size={14} />
          </button>
        </div>
      </div>

      {/* 5. Live AI Match Gauge & Verification Box */}
      <div className={`practice-feedback-card ${isSuccess ? 'success' : isMatch ? 'matching' : 'idle'}`}>
        <div className="feedback-header">
          <span className="feedback-label">Live Webcam Recognition</span>
          <span className="feedback-conf">
            {currentConfidence > 0 ? `${Math.round(currentConfidence * 100)}% Match` : 'Awaiting'}
          </span>
        </div>

        <div className="feedback-detected-value">
          {currentDetected !== 'NO SIGN' && currentDetected !== 'UNKNOWN' && currentDetected !== 'NO_SIGN' ? (
            <span className={isMatch ? 'text-emerald' : 'text-main'}>{currentDetected}</span>
          ) : (
            <span className="text-muted">Show hands to camera</span>
          )}
        </div>

        {/* Dynamic Hold Gauge Progress Bar */}
        <div className="practice-hold-bar" role="progressbar" aria-valuenow={displayHoldProgress} aria-valuemin={0} aria-valuemax={100}>
          <div
            className={`practice-hold-fill ${isSuccess ? 'completed' : isMatch ? 'filling' : 'empty'}`}
            style={{ width: `${displayHoldProgress}%` }}
          />
        </div>

        {/* Dynamic Status Text */}
        <div className="practice-status-hint">
          {isSuccess ? (
            <div className="status-success-banner">
              <CheckCircle2 size={15} className="text-emerald" />
              <span>Matched — Streak +1{autoAdvance ? ' · Advancing' : ''}</span>
            </div>
          ) : isMatch ? (
            <div className="status-matching-banner">
              <Activity size={14} className="text-primary" />
              <span className="metric-value">Hold steady to score ({displayHoldProgress}%)</span>
            </div>
          ) : (
            <span className="status-waiting-text">
              Hold the sign steady in camera view for 1 second
            </span>
          )}
        </div>
      </div>
    </div>
  );
};

export default PracticeStudio;
