import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Camera,
  Maximize2,
  Minimize2,
  RefreshCw,
  AlertCircle,
  Focus,
  BookOpen,
  Info,
  Layers,
  X,
  Moon,
} from 'lucide-react';
import type {
  ActiveModelType,
  BufferInsertionMode,
  CameraStatus,
  FacialIntentType,
  FramingFeedback,
  LandmarkStyles,
  RecognitionPayload,
  SubtitleSize,
} from '../types';
import { drawLandmarksOnCanvas } from '../utils/landmarksDrawer';
import { evaluateFraming } from '../utils/framingEvaluator';
import { VisualFramingGuide } from './VisualFramingGuide';
import { DisambiguationOverlay } from './DisambiguationOverlay';
import { ConceptPictogram } from './ConceptPictogram';

interface CameraWorkspaceProps {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  cameraStatus: CameraStatus;
  errorMessage: string | null;
  currentResult: RecognitionPayload | null;
  latestResultRef?: React.RefObject<RecognitionPayload | null>;
  activeModel?: ActiveModelType;
  landmarkStyles: LandmarkStyles;
  subtitleVisible?: boolean;
  subtitleSize?: SubtitleSize;
  bufferInsertionMode?: BufferInsertionMode;
  onStartCamera: () => void;
  onRetry: () => void;
  // Proactive Framing Guide & Gating
  showFramingGuide?: boolean;
  onToggleFramingGuide?: () => void;
  enforceFraming?: boolean;
  onToggleEnforceFraming?: () => void;
  onFramingChange?: (feedback: FramingFeedback) => void;
  onOpenVocabulary?: () => void;
  onResolveDisambiguation?: (label: string) => void;
  onAcceptPrediction?: (phrase: string) => void;
}

export const CameraWorkspace: React.FC<CameraWorkspaceProps> = ({
  videoRef,
  cameraStatus,
  errorMessage,
  currentResult,
  latestResultRef,
  activeModel = 'realsign',
  landmarkStyles,
  subtitleVisible = true,
  subtitleSize: _subtitleSize = 'medium',
  bufferInsertionMode: _bufferInsertionMode = 'auto',
  onStartCamera,
  onRetry,
  showFramingGuide,
  onToggleFramingGuide,
  enforceFraming: _enforceFraming,
  onToggleEnforceFraming: _onToggleEnforceFraming,
  onFramingChange,
  onOpenVocabulary,
  onResolveDisambiguation,
  onAcceptPrediction: _onAcceptPrediction,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [isFullscreen, setIsFullscreen] = useState<boolean>(false);
  const [showSignGuide, setShowSignGuide] = useState<boolean>(false);

  // Local state fallback if external handler isn't explicitly passed
  const [internalShowGuide, setInternalShowGuide] = useState<boolean>(false);

  const activeShowGuide = showFramingGuide !== undefined ? showFramingGuide : internalShowGuide;

  const handleToggleGuide = () => {
    if (onToggleFramingGuide) {
      onToggleFramingGuide();
    } else {
      setInternalShowGuide((prev) => !prev);
    }
  };

  const framingFeedback: FramingFeedback = useMemo(() => {
    if (cameraStatus !== 'detecting' && cameraStatus !== 'paused') {
      return {
        status: 'searching',
        message: 'Position yourself within the guide',
        isOptimal: false,
        score: 0,
        handsDetected: false,
      };
    }
    return evaluateFraming(currentResult?.landmarks, {
      mirrored: landmarkStyles.mirrored,
    });
  }, [cameraStatus, currentResult?.landmarks, landmarkStyles.mirrored]);

  // Real-time client-side guidance feedback computation (<0.02ms, zero lag)
  const { guidanceMessage, guidanceNeedsAdjustment } = useMemo(() => {
    if (currentResult?.lighting?.score !== undefined && currentResult.lighting.score < 0.38) {
      return {
        guidanceMessage: 'Low Light — Turn on front light',
        guidanceNeedsAdjustment: true,
      };
    }
    const raw = currentResult?.guidance || framingFeedback.message;
    if (
      !raw ||
      raw.includes('Position good') ||
      raw.includes('Framing Optimal') ||
      raw.includes('Ready to sign')
    ) {
      return {
        guidanceMessage: 'Optimal Framing (50–70 cm)',
        guidanceNeedsAdjustment: false,
      };
    }
    const hasHands = Boolean(currentResult?.hand_detected || framingFeedback.handsDetected);
    if (hasHands && (raw.includes('Tilt Camera Down') || raw.includes('Tilt camera down'))) {
      return {
        guidanceMessage: 'Optimal Framing (50–70 cm)',
        guidanceNeedsAdjustment: false,
      };
    }
    if (raw.includes('Too close') || raw.includes('step back') || raw.includes('Step back')) {
      return { guidanceMessage: 'Move Back (50–70 cm)', guidanceNeedsAdjustment: true };
    }
    if (raw.includes('Too far') || raw.includes('closer')) {
      return { guidanceMessage: 'Move Closer (50–70 cm)', guidanceNeedsAdjustment: true };
    }
    if (raw.includes('Camera too low') || raw.includes('Tilt Camera Up')) {
      return { guidanceMessage: 'Tilt Camera Up', guidanceNeedsAdjustment: true };
    }
    if (raw.includes('Camera too high') || raw.includes('Head too low')) {
      return { guidanceMessage: 'Tilt Camera Down', guidanceNeedsAdjustment: true };
    }
    if (raw.includes('Raise your hands') || raw.includes('Raise Hands')) {
      return { guidanceMessage: 'Raise Hands into View', guidanceNeedsAdjustment: true };
    }
    return {
      guidanceMessage: raw,
      guidanceNeedsAdjustment: !framingFeedback.isOptimal,
    };
  }, [currentResult, framingFeedback]);

  // Notify parent of framing changes only when state or guidance text actually transitions
  const lastSentFramingKeyRef = useRef<string>('');
  useEffect(() => {
    const key = `${framingFeedback.status}|${framingFeedback.isOptimal}|${framingFeedback.handsDetected}|${framingFeedback.message}`;
    if (key === lastSentFramingKeyRef.current) return;
    lastSentFramingKeyRef.current = key;
    onFramingChange?.(framingFeedback);
  }, [framingFeedback, onFramingChange]);

  // Toggle fullscreen
  const toggleFullscreen = async () => {
    if (!containerRef.current) return;
    if (!document.fullscreenElement) {
      try {
        await containerRef.current.requestFullscreen();
        setIsFullscreen(true);
      } catch (err) {
        console.warn('Fullscreen error:', err);
      }
    } else {
      if (document.exitFullscreen) {
        try {
          await document.exitFullscreen();
          setIsFullscreen(false);
        } catch (err) {
          console.warn('Exit fullscreen error:', err);
        }
      }
    }
  };

  useEffect(() => {
    const handleFsChange = () => {
      setIsFullscreen(!!document.fullscreenElement);
    };
    document.addEventListener('fullscreenchange', handleFsChange);
    return () => document.removeEventListener('fullscreenchange', handleFsChange);
  }, []);

  // Ref-decoupled 60 FPS landmark drawing loop with continuous client-side lerp for buttery-smooth tracking
  const currentResultRef = useRef<RecognitionPayload | null>(currentResult);
  const landmarkStylesRef = useRef<LandmarkStyles>(landmarkStyles);
  useEffect(() => {
    currentResultRef.current = currentResult;
    landmarkStylesRef.current = landmarkStyles;
  }, [currentResult, landmarkStyles]);
  const displayedLandmarksRef = useRef<{
    left_hand?: Array<{ x: number; y: number; z: number }>;
    right_hand?: Array<{ x: number; y: number; z: number }>;
    pose?: Array<{ x: number; y: number; z: number }>;
    face?: Array<{ x: number; y: number; z: number }>;
  }>({});

  useEffect(() => {
    let animId: number;
    const renderLoop = () => {
      const canvas = canvasRef.current;
      const video = videoRef.current;
      if (canvas && video && video.readyState >= 2) {
        const width = video.videoWidth > 0 ? video.videoWidth : 640;
        const height = video.videoHeight > 0 ? video.videoHeight : 480;

        if (canvas.width !== width || canvas.height !== height) {
          canvas.width = width;
          canvas.height = height;
        }

        const ctx = canvas.getContext('2d');
        const res = latestResultRef?.current ?? currentResultRef.current;
        if (ctx) {
          const targetLandmarks = res?.landmarks;
          const hasLandmarks = targetLandmarks && (
            (targetLandmarks.left_hand && targetLandmarks.left_hand.length > 0) ||
            (targetLandmarks.right_hand && targetLandmarks.right_hand.length > 0) ||
            (landmarkStylesRef.current.showFace && targetLandmarks.face && targetLandmarks.face.length > 0)
          );

          if (hasLandmarks || res?.detected_objects) {
            // Adaptive exponential lerp (0.72 provides instantaneous responsive follow with 0 micro-stutter)
            const lerpFactor = 0.72;
            const disp = displayedLandmarksRef.current;

            const updateGroup = (key: 'left_hand' | 'right_hand' | 'face') => {
              const target = targetLandmarks?.[key];
              if (target && target.length > 0) {
                if (!disp[key] || disp[key]!.length !== target.length) {
                  // Immediate snap on new landmark arrival
                  disp[key] = target.map((p) => ({ ...p }));
                } else {
                  const current = disp[key]!;
                  const len = Math.min(current.length, target.length);
                  for (let i = 0; i < len; i++) {
                    const t = target[i];
                    const c = current[i];
                    if (t && c) {
                      c.x += (t.x - c.x) * lerpFactor;
                      c.y += (t.y - c.y) * lerpFactor;
                      c.z += (t.z - c.z) * lerpFactor;
                    }
                  }
                }
              } else {
                disp[key] = undefined;
              }
            };

            updateGroup('left_hand');
            updateGroup('right_hand');
            updateGroup('face');

            drawLandmarksOnCanvas(
              ctx,
              width,
              height,
              disp,
              landmarkStylesRef.current,
              res?.detected_objects,
              res?.non_manual_markers
                ? {
                    head_gesture: res.head_gesture ?? res.non_manual_markers.head_gesture,
                    is_question: res.non_manual_markers.is_question,
                  }
                : undefined,
              Boolean(res?.disambiguation?.active)
            );
          } else {
            displayedLandmarksRef.current = {};
            ctx.clearRect(0, 0, width, height);
          }
        }
      }
      animId = requestAnimationFrame(renderLoop);
    };

    animId = requestAnimationFrame(renderLoop);
    return () => cancelAnimationFrame(animId);
  }, [videoRef]);

  // Determine hand tracking status
  const handDetected = currentResult?.hand_detected || false;

  // Fixed movie-style subtitle calculation
  const isKnown = currentResult?.is_known_sign || false;
  const label = currentResult?.label || 'no_sign';
  const confidencePercent = currentResult?.confidence
    ? Math.round(currentResult.confidence * 100)
    : 0;

  let subtitleText = 'Waiting for sign...';
  if (cameraStatus === 'paused') {
    subtitleText = 'Detection Paused';
  } else if (cameraStatus === 'detecting') {
    if (currentResult?.display_name && currentResult.display_name !== 'Awaiting Sign Input') {
      subtitleText = currentResult.display_name;
    } else if (isKnown && label !== 'no_sign' && label !== 'Awaiting Sign Input') {
      if (
        (currentResult?.active_model === 'realsign' ||
          currentResult?.active_model === 'isl_numerals' ||
          currentResult?.active_model === 'unified') &&
        label.length === 1
      ) {
        subtitleText = /^\d$/.test(label) ? `Number ${label}` : `Letter ${label.toUpperCase()}`;
      } else {
        subtitleText = label.replace('_', ' ').toUpperCase();
      }
    } else if (handDetected) {
      subtitleText = 'Holding sign...';
    } else {
      subtitleText = 'Show hands to translate';
    }
  }

  const guideModel = currentResult?.active_model || activeModel;
  const guideInfo = (() => {
    switch (guideModel) {
      case 'dynamic_unified':
      case 'amrita_phrase':
      case 'include_stream':
      case 'isl_dynamic_master_bilstm':
        return {
          title: 'Dynamic Vocabulary & Phrases (287 Signs)',
          hint: 'Perform full bimanual dynamic signs with natural fluid motion in the frame.',
          chips: ['HELLO', 'THANK YOU', 'GOOD MORNING', 'NAMASTE', 'HELP', 'WATER', 'FOOD', 'PLEASE'],
        };
      case 'unified':
        return {
          title: 'Unified (Normal A–Z + Dynamic Words)',
          hint: 'Hold hand steady for Letters (A–Z) and Numbers (0–9), or perform sweeping gestures for Dynamic Words seamlessly.',
          chips: ['HELLO', 'THANK YOU', 'NAMASTE', 'HELP', 'A–Z', '0–9'],
        };
      case 'realsign':
      default:
        return {
          title: 'Normal — Static Alphabet (A–Z)',
          hint: 'Authentic ISL fingerspelling. Letters B, D, P, Q, T require contact between both hands; A, C, L use one hand.',
          chips: ['A (Single)', 'B (Dual-Hand)', 'C', 'D (Dual-Hand)', 'L', 'P (Dual-Hand)', 'Q (Dual)', 'T (Dual)'],
        };
    }
  })();

  return (
    <div
      ref={containerRef}
      className={`camera-workspace-card ${isFullscreen ? 'fullscreen' : ''} ${cameraStatus === 'requesting' ? 'camera-initializing' : ''}`}
      id="camera-workspace"
    >
      {/* Minimal Unobtrusive Viewport Tools */}
      <div className="camera-header-overlay">
        <div className="camera-header-left">
          {cameraStatus === 'requesting' && (
            <div className="camera-readiness-pill status-starting" role="status">
              <span className="readiness-dot starting" aria-hidden="true" />
              <span>Starting Camera...</span>
            </div>
          )}
          {cameraStatus === 'detecting' && (
            <>
              <div
                className={`camera-readiness-pill ${guidanceNeedsAdjustment ? 'status-adjust' : 'status-live'}`}
                title="Real-time framing, distance, and lighting calibration"
                role="status"
                aria-live="polite"
              >
                <span
                  className={`readiness-dot ${guidanceNeedsAdjustment ? 'adjust' : 'live'}`}
                  aria-hidden="true"
                />
                <span>{guidanceMessage}</span>
              </div>

              {(() => {
                if (currentResult?.facial_meaning_mode === 'literal') return null;
                const intent = (currentResult?.facial_emotion?.intent || currentResult?.facial_intent) as
                  | FacialIntentType
                  | undefined;
                if (!intent) return null;
                const labelMap: Record<FacialIntentType, string> = {
                  neutral: 'Neutral',
                  happy_polite: 'Happy',
                  question_surprise: 'Surprise',
                  angry_negation: 'Angry',
                  distress_pain: 'Pain',
                  sad_unwell: 'Sad',
                };
                const rawConf =
                  currentResult?.facial_emotion?.confidence ?? currentResult?.facial_intent_confidence ?? 0;
                const confPct = Math.round(rawConf * 100);
                const tip =
                  currentResult?.facial_emotion?.explanation ||
                  currentResult?.facial_explanation ||
                  labelMap[intent];
                return (
                  <div
                    className={`emotion-status-pill emotion-${intent}`}
                    title={tip}
                    role="status"
                    aria-live="polite"
                    data-testid="emotion-badge"
                  >
                    <span className="emotion-dot" aria-hidden="true" />
                    <span>{labelMap[intent] || 'Neutral'}</span>
                    {confPct > 0 && <span className="emotion-conf">{confPct}%</span>}
                  </div>
                );
              })()}
            </>
          )}
          {cameraStatus === 'paused' && (
            <div className="camera-readiness-pill status-paused" role="status">
              <span className="readiness-dot paused" aria-hidden="true" />
              <span>Recognition Paused</span>
            </div>
          )}
        </div>

        <div className="right-tools">
          {/* Toggle Framing Guide Overlay */}
          <button
            className={`overlay-icon-btn ${activeShowGuide ? 'active-tool' : ''}`}
            onClick={handleToggleGuide}
            title={activeShowGuide ? 'Hide Framing Guide' : 'Show Framing Guide'}
            aria-label="Toggle visual framing guide overlay"
            aria-pressed={activeShowGuide}
          >
            <Focus size={15} />
          </button>

          {/* Toggle Reference Gesture Guide */}
          <button
            className={`overlay-icon-btn ${showSignGuide ? 'active-tool' : ''}`}
            onClick={() => setShowSignGuide((prev) => !prev)}
            title={showSignGuide ? 'Hide Sign Guide' : 'Show Sign Reference & Guidance'}
            aria-label="Toggle sign reference guide overlay"
            aria-pressed={showSignGuide}
          >
            <BookOpen size={15} />
          </button>

          <button
            className="overlay-icon-btn"
            onClick={toggleFullscreen}
            title={isFullscreen ? 'Exit Fullscreen' : 'Fullscreen Camera'}
            aria-label="Toggle fullscreen"
          >
            {isFullscreen ? <Minimize2 size={15} /> : <Maximize2 size={15} />}
          </button>
        </div>
      </div>

      {/* Video & Canvas Frame Area */}
      <div className="video-viewport">
        {/* Actual Live Video */}
        <video
          ref={videoRef}
          className={`live-video ${landmarkStyles.mirrored ? 'mirrored' : ''} ${cameraStatus === 'detecting' || cameraStatus === 'paused' ? 'active-stream' : ''}`}
          playsInline
          muted
          autoPlay
        />

        {/* Real Landmark Overlay Canvas (HANDS ONLY) */}
        <canvas
          ref={canvasRef}
          className="landmark-canvas"
          aria-label="Real MediaPipe Hand Landmark Visualization"
        />

        {/* Visual Framing Guide */}
        {(cameraStatus === 'detecting' || cameraStatus === 'paused') && activeShowGuide && (
          <VisualFramingGuide
            feedback={framingFeedback}
            visible={activeShowGuide}
            mirrored={landmarkStyles.mirrored}
          />
        )}



        {/* Real-Time Reference Gesture & Sign Assistance Card */}
        {showSignGuide && (
          <div className="reference-sign-guide-overlay" role="region" aria-label="Sign Language Reference Guide">
            <div className="guide-card-header">
              <div className="guide-card-title-group">
                <Info size={14} className="guide-sparkle-icon" />
                <span className="guide-card-title">{guideInfo.title}</span>
              </div>
              <button
                type="button"
                className="guide-card-close"
                onClick={() => setShowSignGuide(false)}
                aria-label="Close gesture guide"
              >
                <X size={13} />
              </button>
            </div>

            <div className="guide-card-body">
              <p className="guide-card-hint">{guideInfo.hint}</p>

              <div className="guide-sample-chips">
                {guideInfo.chips.map((chip) => (
                  <span key={chip} className="guide-chip">
                    {chip}
                  </span>
                ))}
              </div>

              {onOpenVocabulary && (
                <button
                  type="button"
                  className="guide-card-cta"
                  onClick={onOpenVocabulary}
                >
                  <BookOpen size={13} />
                  <span>Browse All Vocabulary & Tips</span>
                </button>
              )}
            </div>
          </div>
        )}

        {/* Idle / Permission / Error Backdrop */}
        <div
          className={`camera-backdrop-state ${cameraStatus === 'detecting' || cameraStatus === 'paused' ? 'backdrop-hidden' : 'backdrop-visible'}`}
          aria-hidden={cameraStatus === 'detecting' || cameraStatus === 'paused'}
        >
          {cameraStatus === 'requesting' && (
            <div className="state-message">
              <RefreshCw className="animate-spin" size={44} />
              <h3>Starting Camera...</h3>
              <p>Please click "Allow" in your browser prompt.</p>
            </div>
          )}

          {cameraStatus === 'permission_denied' && (
            <div className="state-message error">
              <AlertCircle className="text-danger" size={44} />
              <h3>Camera Permission Denied</h3>
              <p>SETU requires webcam access to track hand signs locally.</p>
              <button className="primary-btn" onClick={onRetry}>
                Retry Permission
              </button>
            </div>
          )}

          {(cameraStatus === 'idle' || cameraStatus === 'stopped') && (
            <div className="state-message standby-state-card">
              <div className="standby-aperture-visual" aria-hidden="true">
                <Camera size={26} strokeWidth={1.8} className="standby-camera-icon" />
              </div>

              <div className="standby-text-block">
                <h3 className="standby-title">Live Sign Language Recognition</h3>
                <p className="standby-desc">
                  Position your hands inside camera view to translate Indian Sign Language into English in real time.
                </p>
              </div>

              <button
                type="button"
                className="start-camera-cta-btn"
                onClick={onStartCamera}
                aria-label="Start Camera and Begin Live Sign Translation"
              >
                <Camera size={16} />
                <span>Start Camera</span>
              </button>
            </div>
          )}

          {cameraStatus === 'no_camera' && (
            <div className="state-message error" role="alert" aria-live="assertive">
              <AlertCircle className="text-danger" size={44} />
              <h3>No Camera Found</h3>
              <p>No webcam device was detected. Please connect a USB or built-in camera.</p>
              <button className="primary-btn" onClick={onRetry} aria-label="Retry detecting camera">
                <RefreshCw size={16} />
                <span>Scan for Camera</span>
              </button>
            </div>
          )}

          {cameraStatus === 'error' && (
            <div className="state-message error" role="alert" aria-live="assertive">
              <AlertCircle size={44} />
              <h3>Camera Error</h3>
              <p>{errorMessage || 'An error occurred while accessing the camera.'}</p>
              <button className="primary-btn" onClick={onRetry} aria-label="Retry camera initialization">
                <RefreshCw size={16} />
                <span>Retry</span>
              </button>
            </div>
          )}
        </div>

        {/* Show-and-Sign Multimodal Fused Text Banner */}
        {currentResult?.fused_multimodal_text && (
          <div className="show-and-sign-pill">
            <Layers size={14} className="sparkle-gold" />
            <span className="show-and-sign-label">Show-and-Sign:</span>
            <span className="show-and-sign-text">{currentResult.fused_multimodal_text}</span>
          </div>
        )}

        {/* Held Physical Objects Tags for Show-and-Sign (Only Active When Held) */}
        {currentResult?.detected_objects && currentResult.detected_objects.filter((o) => o.is_held).length > 0 && (
          <div className="detected-objects-bar">
            {currentResult.detected_objects.filter((o) => o.is_held).slice(0, 3).map((obj, idx) => (
              <span key={`${obj.label}-${idx}-${obj.confidence}`} className="object-chip held">
                <ConceptPictogram concept={obj.label || obj.display_name} size={13} />
                <span>{obj.display_name}</span>
                <span className="held-badge">Held</span>
              </span>
            ))}
          </div>
        )}

        {/* Low-Light Enhancement Chip */}
        {currentResult?.lighting?.enhanced && (
          <div className="low-light-chip" title="Adaptive CLAHE low-light enhancement active">
            <Moon size={12} />
            <span>Low-Light Boost</span>
          </div>
        )}

        {/* Low-Margin Sign Left/Right Disambiguation Boxes */}
        {currentResult?.disambiguation?.active && currentResult.disambiguation.options && (
          <DisambiguationOverlay
            active={currentResult.disambiguation.active}
            options={currentResult.disambiguation.options}
            hoveredHand={currentResult.disambiguation.hovered_hand}
            onSelect={(label) => onResolveDisambiguation?.(label)}
          />
        )}

        {/* Sleek Bottom Subtitle Prediction (Movie-Style, Non-Intrusive) */}
        {subtitleVisible && cameraStatus === 'detecting' && (isKnown || (currentResult?.display_name && (currentResult.display_name.includes('✓') || currentResult.display_name.includes('✕')))) && label !== 'no_sign' && label !== 'Awaiting Sign Input' && (
          <div className="center-camera-prediction" aria-live="polite" aria-atomic="true">
            <div className={`center-prediction-badge ${currentResult?.display_name?.includes('✓') ? 'confirmed-sign' : currentResult?.display_name?.includes('✕') ? 'undone-sign' : 'active-sign'}`}>
              <div className="center-sign-text">
                {subtitleText}
              </div>
              {confidencePercent > 0 && (
                <div className="center-sign-confidence metric-value">
                  {confidencePercent}% match
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
