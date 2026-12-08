import React, { useState, useEffect, useRef } from 'react';
import {
  X,
  Camera,
  SlidersHorizontal,
  Volume2,
  Type,
  Check,
  Play,
  BarChart3,
  ExternalLink,
  Target,
  RotateCcw,
} from 'lucide-react';
import type {
  ActiveModelType,
  BufferInsertionMode,
  DomainType,
  HeadSensitivityPreset,
  LandmarkGroups,
  LandmarkStyles,
  SubtitleSize,
} from '../types';
import {
  SUPPORTED_LANGUAGES,
  speakSequenceViaNeuralTTSOrBrowser,
  stopSharedTTSAudio,
} from '../hooks/useTTS';

export type SettingsCategory = 'camera' | 'recognition' | 'speech' | 'display' | 'evaluation';

interface SettingsModalProps {
  isOpen: boolean;
  onClose: () => void;
  // Recognition & Models
  activeModel?: ActiveModelType;
  onSwitchModel?: (model: ActiveModelType) => void;
  confidenceThreshold: number;
  setConfidenceThreshold: (val: number) => void;
  bufferInsertionMode?: BufferInsertionMode;
  onSetBufferInsertionMode?: (mode: BufferInsertionMode) => void;
  headSensitivity?: HeadSensitivityPreset;
  onSetHeadSensitivity?: (preset: HeadSensitivityPreset) => void;
  calibratedRestY?: number;
  onSetCalibration?: (restY: number, calibrateFace?: boolean) => void;
  currentLandmarks?: LandmarkGroups;
  activeDomain?: DomainType;
  onSetDomain?: (domain: DomainType) => void;
  onSendSetMirror?: (mirrored: boolean) => void;
  contextPriorEnabled?: boolean;
  onSetContextPrior?: (enabled: boolean) => void;
  facialMeaningMode?: 'auto' | 'literal';
  onSetFacialMeaningMode?: (mode: 'auto' | 'literal') => void;
  objectDetectionEnabled?: boolean;
  onToggleObjectDetection?: () => void;
  edgeOfflineMode?: boolean;
  onToggleEdgeOfflineMode?: () => void;
  feedbackConsent?: boolean;
  onToggleFeedbackConsent?: () => void;
  // Camera & Feed
  availableCameras?: MediaDeviceInfo[];
  selectedCameraId?: string;
  onSelectCamera?: (deviceId: string) => void;
  landmarkStyles: LandmarkStyles;
  setLandmarkStyles: React.Dispatch<React.SetStateAction<LandmarkStyles>>;
  // Speech & Audio
  autoSpeakEnabled?: boolean;
  onToggleAutoSpeak?: () => void;
  targetLanguage?: string;
  onSelectLanguage?: (lang: string) => void;
  availableVoices?: SpeechSynthesisVoice[];
  selectedVoice?: SpeechSynthesisVoice | null;
  onSelectVoice?: (voice: SpeechSynthesisVoice | null) => void;
  onTestSpeak?: (sampleText: string, langCode?: string) => void;
  isSpeaking?: boolean;
  // Display & Captions
  subtitleSize: SubtitleSize;
  setSubtitleSize: (size: SubtitleSize) => void;
  enforceFraming?: boolean;
  onToggleEnforceFraming?: () => void;
  showFramingGuide?: boolean;
  onToggleFramingGuide?: () => void;
  onOpenEvaluation?: () => void;
}

const SENSITIVITY_OPTIONS = [
  { value: 0.25, label: 'Fast (25%)', hint: 'Quick response for continuous fingerspelling' },
  { value: 0.35, label: 'Balanced (35%)', hint: 'Recommended for everyday signing' },
  { value: 0.50, label: 'Accurate (50%)', hint: 'Higher precision for formal signing' },
  { value: 0.70, label: 'Strict (70%)', hint: 'Requires deliberate, steady holds' },
];

export const SettingsModal: React.FC<SettingsModalProps> = ({
  isOpen,
  onClose,
  activeModel = 'realsign',
  onSwitchModel,
  confidenceThreshold,
  setConfidenceThreshold,
  bufferInsertionMode = 'head_nod',
  onSetBufferInsertionMode,
  headSensitivity = 'balanced',
  onSetHeadSensitivity,
  calibratedRestY = 0.85,
  onSetCalibration,
  currentLandmarks,
  activeDomain = 'general',
  onSetDomain,
  onSendSetMirror,
  contextPriorEnabled = true,
  onSetContextPrior,
  facialMeaningMode = 'auto',
  onSetFacialMeaningMode,
  objectDetectionEnabled = false,
  onToggleObjectDetection,
  edgeOfflineMode = false,
  onToggleEdgeOfflineMode,
  feedbackConsent = false,
  onToggleFeedbackConsent,
  availableCameras = [],
  selectedCameraId = '',
  onSelectCamera,
  landmarkStyles,
  setLandmarkStyles,
  autoSpeakEnabled = true,
  onToggleAutoSpeak,
  targetLanguage = 'en-IN',
  onSelectLanguage,
  onTestSpeak,
  isSpeaking = false,
  subtitleSize,
  setSubtitleSize,
  enforceFraming = false,
  onToggleEnforceFraming,
  showFramingGuide = false,
  onToggleFramingGuide,
  onOpenEvaluation,
}) => {
  const [activeCategory, setActiveCategory] = useState<SettingsCategory>('camera');
  const [testFeedback, setTestFeedback] = useState<string | null>(null);
  const [isTestingAll, setIsTestingAll] = useState<boolean>(false);
  const [calibratingSec, setCalibratingSec] = useState<number | null>(null);
  const [calibMessage, setCalibMessage] = useState<string | null>(null);
  const landmarksRef = useRef<LandmarkGroups | undefined>(currentLandmarks);
  const calibTimerRef = useRef<number | null>(null);

  useEffect(() => {
    landmarksRef.current = currentLandmarks;
  }, [currentLandmarks]);

  useEffect(() => {
    return () => {
      if (calibTimerRef.current) clearInterval(calibTimerRef.current);
    };
  }, []);

  const handleStartRestCalibration = () => {
    if (!onSetCalibration) return;
    if (calibTimerRef.current) clearInterval(calibTimerRef.current);

    const wristYSamples: number[] = [];
    let elapsedTicks = 0;
    const totalTicks = 25; // 5s @ 200ms
    setCalibMessage('Hold hands relaxed in your lap and keep a resting neutral face for 5s...');
    setCalibratingSec(5);

    calibTimerRef.current = window.setInterval(() => {
      elapsedTicks += 1;
      const lm = landmarksRef.current;
      const ys: number[] = [];
      if (lm?.left_hand?.length) ys.push(lm.left_hand[0].y);
      if (lm?.right_hand?.length) ys.push(lm.right_hand[0].y);
      if (ys.length > 0) {
        wristYSamples.push(ys.reduce((a, b) => a + b, 0) / ys.length);
      }

      const remaining = Math.max(0, Math.ceil((totalTicks - elapsedTicks) / 5));
      setCalibratingSec(remaining);

      if (elapsedTicks >= totalTicks) {
        if (calibTimerRef.current) clearInterval(calibTimerRef.current);
        calibTimerRef.current = null;
        setCalibratingSec(null);
        const hasFace = Boolean(lm?.face?.length);
        if (wristYSamples.length >= 3) {
          const meanY = wristYSamples.reduce((a, b) => a + b, 0) / wristYSamples.length;
          const tuned = Number(Math.max(0.55, Math.min(0.94, meanY - 0.04)).toFixed(3));
          onSetCalibration(tuned, hasFace);
          setCalibMessage(
            hasFace
              ? `Saved hand rest zone (${Math.round(tuned * 100)}%) & personal resting face baseline.`
              : `Saved personal resting zone threshold at ${Math.round(tuned * 100)}%.`
          );
        } else if (hasFace) {
          onSetCalibration(calibratedRestY, true);
          setCalibMessage('Locked personal neutral face baseline (no hands detected for wrist gate).');
        } else {
          setCalibMessage('No hands or face detected during 5s window. Turn camera on or adjust slider manually.');
        }
      }
    }, 200);
  };

  useEffect(() => {
    if (!isOpen) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  const testingSpeech = Boolean(isSpeaking || isTestingAll);

  const handleTestVoice = () => {
    if (!onTestSpeak) return;
    const samplePhrases: Record<string, string> = {
      'en-IN': 'Welcome to SETU. Sign language translation is active.',
      'hi-IN': 'सेतु में आपका स्वागत है। सांकेतिक भाषा अनुवाद तैयार है।',
      'ta-IN': 'சேதுவிற்கு வரவேற்கிறோம். சைகை மொழி மொழிபெயர்ப்பு தயாராக உள்ளது.',
      'te-IN': 'సేతుకు స్వాగతం. సైన్ లాంగ్వేజ్ అనువాదం సిద్ధంగా ఉంది.',
      'kn-IN': 'ಸೇತುವಿಗೆ ಸುಸ್ವಾಗತ. ಸಂಜ್ಞಾ ಭಾಷಾ ಅನುವಾದ ಸಿದ್ಧವಾಗಿದೆ.',
      'ml-IN': 'സേതുവിലേക്ക് സ്വാഗതം. ആംഗ്യഭാഷാ വിവർത്തനം തയ്യാറാണ്.',
    };
    const sample = samplePhrases[targetLanguage] || samplePhrases['en-IN'];
    onTestSpeak(sample, targetLanguage);
    setTestFeedback('Playing audio...');
    setTimeout(() => setTestFeedback(null), 2500);
  };

  const handleTestAllVoices = () => {
    const samplePhrases: Record<string, string> = {
      'en-IN': 'Welcome to SETU.',
      'hi-IN': 'सेतु में आपका स्वागत है।',
      'ta-IN': 'சேதுவிற்கு வரவேற்கிறோம்.',
      'te-IN': 'సేతుకు స్వాగతం.',
      'kn-IN': 'ಸೇತುವಿಗೆ ಸುಸ್ವಾಗತ.',
      'ml-IN': 'സേതുവിലേക്ക് സ്വാഗതം.',
    };
    if (testingSpeech) {
      stopSharedTTSAudio();
      if ('speechSynthesis' in window) {
        window.speechSynthesis.cancel();
      }
      setIsTestingAll(false);
      setTestFeedback(null);
      return;
    }
    const items = SUPPORTED_LANGUAGES.map((lang) => ({
      text: samplePhrases[lang.code] || 'Welcome to SETU.',
      language: lang.code,
      onItemStart: () => setTestFeedback(`Speaking ${lang.label}...`),
    }));
    void speakSequenceViaNeuralTTSOrBrowser(items, {
      onStart: () => setIsTestingAll(true),
      onEnd: () => {
        setIsTestingAll(false);
        setTestFeedback(null);
      },
    });
  };

  return (
    <div className="modal-backdrop" onClick={onClose} role="dialog" aria-modal="true" aria-labelledby="settings-title">
      <div className="modal-container standard-settings-modal" onClick={(e) => e.stopPropagation()}>
        {/* Header */}
        <div className="settings-modal-header">
          <div>
            <h2 id="settings-title" className="settings-modal-title">Settings</h2>
            <p className="settings-modal-subtitle">Manage preferences for video, recognition, speech, and captions.</p>
          </div>
          <button className="settings-close-btn" onClick={onClose} aria-label="Close settings">
            <X size={18} />
          </button>
        </div>

        {/* Categories Tab Navigation */}
        <div className="settings-tabs-bar" role="tablist" aria-label="Settings Categories">
          <button
            type="button"
            role="tab"
            aria-selected={activeCategory === 'camera'}
            className={`settings-tab-item ${activeCategory === 'camera' ? 'active' : ''}`}
            onClick={() => setActiveCategory('camera')}
          >
            <Camera size={15} />
            <span>Video & Camera</span>
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={activeCategory === 'recognition'}
            className={`settings-tab-item ${activeCategory === 'recognition' ? 'active' : ''}`}
            onClick={() => setActiveCategory('recognition')}
          >
            <SlidersHorizontal size={15} />
            <span>Recognition</span>
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={activeCategory === 'speech'}
            className={`settings-tab-item ${activeCategory === 'speech' ? 'active' : ''}`}
            onClick={() => setActiveCategory('speech')}
          >
            <Volume2 size={15} />
            <span>Speech & Audio</span>
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={activeCategory === 'display'}
            className={`settings-tab-item ${activeCategory === 'display' ? 'active' : ''}`}
            onClick={() => setActiveCategory('display')}
          >
            <Type size={15} />
            <span>Captions & Display</span>
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={activeCategory === 'evaluation'}
            className={`settings-tab-item ${activeCategory === 'evaluation' ? 'active' : ''}`}
            onClick={() => setActiveCategory('evaluation')}
          >
            <BarChart3 size={15} />
            <span>Evaluation & Benchmarks</span>
          </button>
        </div>

        {/* Settings Body */}
        <div className="settings-modal-content">
          {/* TAB 1: Video & Camera */}
          {activeCategory === 'camera' && (
            <div className="settings-pane" role="tabpanel">
              {/* Camera Selection */}
              {availableCameras.length > 0 && onSelectCamera && (
                <div className="setting-row">
                  <div className="setting-info">
                    <label htmlFor="camera-device-select" className="setting-label">Camera device</label>
                    <p className="setting-help">Select the video input source for hand and gesture tracking.</p>
                  </div>
                  <div className="setting-control">
                    <select
                      id="camera-device-select"
                      className="clean-select"
                      value={selectedCameraId}
                      onChange={(e) => onSelectCamera(e.target.value)}
                    >
                      {availableCameras.map((device, idx) => (
                        <option key={device.deviceId || idx} value={device.deviceId}>
                          {device.label || `Camera ${idx + 1}`}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
              )}

              {/* Mirror Video */}
              <div className="setting-row">
                <div className="setting-info">
                  <span className="setting-label">Mirror video feed</span>
                  <p className="setting-help">Flips the camera horizontally for natural hand-eye coordination.</p>
                </div>
                <div className="setting-control">
                  <label className="clean-switch">
                    <input
                      type="checkbox"
                      checked={landmarkStyles.mirrored}
                      onChange={(e) => {
                        const checked = e.target.checked;
                        setLandmarkStyles((prev) => ({ ...prev, mirrored: checked }));
                        onSendSetMirror?.(checked);
                      }}
                    />
                    <span className="clean-switch-track" />
                  </label>
                </div>
              </div>

              {/* Skeleton & Head Tracking Overlays */}
              <div className="setting-row">
                <div className="setting-info">
                  <span className="setting-label">Landmark overlays</span>
                  <p className="setting-help">Show 21-joint hand skeletons and minimal brow/nose head tracking guide.</p>
                </div>
                <div className="setting-control setting-checkboxes">
                  <label className="clean-checkbox-label">
                    <input
                      type="checkbox"
                      checked={landmarkStyles.showLeftHand}
                      onChange={(e) =>
                        setLandmarkStyles((prev) => ({ ...prev, showLeftHand: e.target.checked }))
                      }
                    />
                    <span>Left Hand</span>
                  </label>
                  <label className="clean-checkbox-label">
                    <input
                      type="checkbox"
                      checked={landmarkStyles.showRightHand}
                      onChange={(e) =>
                        setLandmarkStyles((prev) => ({ ...prev, showRightHand: e.target.checked }))
                      }
                    />
                    <span>Right Hand</span>
                  </label>
                  <label className="clean-checkbox-label">
                    <input
                      type="checkbox"
                      checked={Boolean(landmarkStyles.showFace)}
                      onChange={(e) =>
                        setLandmarkStyles((prev) => ({ ...prev, showFace: e.target.checked }))
                      }
                    />
                    <span>Face Frame</span>
                  </label>
                </div>
              </div>

              {/* Framing Guide */}
              {onToggleFramingGuide && (
                <div className="setting-row">
                  <div className="setting-info">
                    <span className="setting-label">Signing boundary guide</span>
                    <p className="setting-help">Displays a subtle outline on the video indicating optimal signing space.</p>
                  </div>
                  <div className="setting-control">
                    <label className="clean-switch">
                      <input
                        type="checkbox"
                        checked={showFramingGuide}
                        onChange={() => onToggleFramingGuide()}
                      />
                      <span className="clean-switch-track" />
                    </label>
                  </div>
                </div>
              )}

              {/* Enforce Framing */}
              {onToggleEnforceFraming && (
                <div className="setting-row">
                  <div className="setting-info">
                    <span className="setting-label">Require optimal framing</span>
                    <p className="setting-help">Pause sign recognition when hands or torso are out of the recommended area.</p>
                  </div>
                  <div className="setting-control">
                    <label className="clean-switch">
                      <input
                        type="checkbox"
                        checked={enforceFraming}
                        onChange={() => onToggleEnforceFraming()}
                      />
                      <span className="clean-switch-track" />
                    </label>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* TAB 2: Recognition */}
          {activeCategory === 'recognition' && (
            <div className="settings-pane" role="tabpanel">
              {/* Active Vocabulary */}
              {onSwitchModel && (
                <div className="setting-row">
                  <div className="setting-info">
                    <label htmlFor="model-vocab-select" className="setting-label">Active vocabulary</label>
                    <p className="setting-help">Select which gestures or characters the machine learning engine detects.</p>
                  </div>
                  <div className="setting-control">
                    <select
                      id="model-vocab-select"
                      className="clean-select"
                      value={activeModel}
                      onChange={(e) => onSwitchModel(e.target.value as ActiveModelType)}
                    >
                      <option value="realsign">Normal — Static Alphabet (A–Z)</option>
                      <option value="dynamic_unified">Dynamic (287 Signs &amp; Phrases)</option>
                      <option value="unified">Unified (Merged A–Z, 0–9 + Dynamic)</option>
                      <option value="isl_numerals">Numbers &amp; Currency (0–9, ₹)</option>
                    </select>
                  </div>
                </div>
              )}

              {onSetContextPrior && (
                <div className="setting-row">
                  <div className="setting-info">
                    <span className="setting-label">Static Context Prior (Homograph Arbitration)</span>
                    <p className="setting-help">Uses sequential letter vs. digit context to resolve ambiguous 1-hand pairs like O/0 and V/2.</p>
                  </div>
                  <label className="clean-switch">
                    <input
                      type="checkbox"
                      checked={contextPriorEnabled}
                      onChange={(e) => onSetContextPrior(e.target.checked)}
                    />
                    <span className="clean-switch-track" />
                  </label>
                </div>
              )}

              {onSetFacialMeaningMode && (
                <div className="setting-row vertical-layout">
                  <div className="setting-info">
                    <span className="setting-label">Facial Meaning Mode</span>
                    <p className="setting-help">Auto adapts punctuation and Indic/TTS tone from eyebrow &amp; mouth cues; Literal keeps exact glosses.</p>
                  </div>
                  <div className="segmented-control">
                    <button
                      type="button"
                      className={`segment-btn ${facialMeaningMode === 'auto' ? 'active' : ''}`}
                      onClick={() => onSetFacialMeaningMode('auto')}
                    >
                      <span>Auto (Expression-Aware)</span>
                    </button>
                    <button
                      type="button"
                      className={`segment-btn ${facialMeaningMode === 'literal' ? 'active' : ''}`}
                      onClick={() => onSetFacialMeaningMode('literal')}
                    >
                      <span>Literal Only</span>
                    </button>
                  </div>
                </div>
              )}

              {/* Confirmation Method */}
              <div className="setting-row vertical-layout">
                <div className="setting-info">
                  <span className="setting-label">Gesture confirmation method</span>
                  <p className="setting-help">Choose how signs are committed to your composed sentence.</p>
                </div>
                <div className="segmented-control">
                  <button
                    type="button"
                    className={`segment-btn ${bufferInsertionMode === 'head_nod' ? 'active' : ''}`}
                    onClick={() => onSetBufferInsertionMode?.('head_nod')}
                  >
                    <span>Head Nod (Recommended)</span>
                  </button>
                  <button
                    type="button"
                    className={`segment-btn ${bufferInsertionMode === 'auto' ? 'active' : ''}`}
                    onClick={() => onSetBufferInsertionMode?.('auto')}
                  >
                    <span>Immediate (Continuous)</span>
                  </button>
                </div>
                <p className="setting-footnote">
                  {bufferInsertionMode === 'head_nod'
                    ? 'Nod head up and down above threshold to insert the held letter/sign. Shake left-to-right to remove only the previous letter.'
                    : 'Signs automatically commit after being held steady for 2 consecutive video frames.'}
                </p>
              </div>

              {/* Head Movement Amplitude & Frequency Threshold */}
              {onSetHeadSensitivity && (
                <div className="setting-row vertical-layout">
                  <div className="setting-info">
                    <span className="setting-label">Head movement threshold</span>
                    <p className="setting-help">Prevents accidental head drift or casual nods from adding or deleting letters.</p>
                  </div>
                  <div className="segmented-control">
                    {(
                      [
                        ['relaxed', 'Relaxed (0.65 Hz)'],
                        ['balanced', 'Balanced (0.85 Hz)'],
                        ['strict', 'Strict (1.05 Hz)'],
                      ] as Array<[HeadSensitivityPreset, string]>
                    ).map(([presetId, label]) => (
                      <button
                        key={presetId}
                        type="button"
                        className={`segment-btn ${headSensitivity === presetId ? 'active' : ''}`}
                        onClick={() => onSetHeadSensitivity(presetId)}
                      >
                        <span>{label}</span>
                      </button>
                    ))}
                  </div>
                  <p className="setting-footnote">
                    {headSensitivity === 'strict'
                      ? 'High threshold (1.45x amplitude, 1.05 Hz): requires clear, brisk deliberate head nods or full twists.'
                      : headSensitivity === 'relaxed'
                      ? 'Gentle threshold (0.85x amplitude, 0.65 Hz): easier head nods while still blocking one-way turns.'
                      : 'Balanced threshold (1.15x amplitude, 0.85 Hz): ignores casual head drift and one-sided turns while committing clean nods.'}
                  </p>
                </div>
              )}

              {/* Detection Sensitivity */}
              <div className="setting-row vertical-layout">
                <div className="setting-info">
                  <div className="label-with-value">
                    <span className="setting-label">Detection sensitivity</span>
                    <span className="value-pill">{Math.round(confidenceThreshold * 100)}% Confidence</span>
                  </div>
                  <p className="setting-help">Adjust the balance between recognition responsiveness and filtering out noise.</p>
                </div>
                <div className="segmented-control grid-4">
                  {SENSITIVITY_OPTIONS.map((opt) => {
                    const isSelected = Math.abs(confidenceThreshold - opt.value) < 0.04;
                    return (
                      <button
                        key={opt.value}
                        type="button"
                        className={`segment-btn ${isSelected ? 'active' : ''}`}
                        onClick={() => setConfidenceThreshold(opt.value)}
                      >
                        <span>{opt.label}</span>
                      </button>
                    );
                  })}
                </div>
                <p className="setting-footnote">
                  {SENSITIVITY_OPTIONS.find((o) => Math.abs(confidenceThreshold - o.value) < 0.04)?.hint ||
                    'Custom confidence threshold.'}
                </p>
              </div>

              {/* Domain-Specific Context Packs (PROB-24) */}
              {onSetDomain && (
                <div className="setting-row vertical-layout">
                  <div className="setting-info">
                    <span className="setting-label">Context Domain Pack</span>
                    <p className="setting-help">Prioritizes relevant vocabulary suggestions during live signing.</p>
                  </div>
                  <div className="segmented-control">
                    {(['general', 'healthcare', 'banking'] as DomainType[]).map((dom) => (
                      <button
                        key={dom}
                        type="button"
                        className={`segment-btn ${activeDomain === dom ? 'active' : ''}`}
                        onClick={() => onSetDomain(dom)}
                      >
                        <span>{dom === 'general' ? 'General' : dom === 'healthcare' ? 'Healthcare' : 'Banking'}</span>
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {/* Show-and-Sign Objects, Edge ONNX & Active Learning Switches */}
              {(onToggleObjectDetection || onToggleEdgeOfflineMode || onToggleFeedbackConsent) && (
                <div className="setting-row vertical-layout">
                  {onToggleObjectDetection && (
                    <div className="setting-row" style={{ width: '100%', padding: '4px 0', borderBottom: 'none' }}>
                      <div className="setting-info">
                        <span className="setting-label">Show-and-Sign object fusion</span>
                        <p className="setting-help">Fuse held everyday objects (water bottle, phone, medicine) into signed phrases.</p>
                      </div>
                      <div className="setting-control">
                        <label className="clean-switch">
                          <input type="checkbox" checked={objectDetectionEnabled} onChange={onToggleObjectDetection} />
                          <span className="clean-switch-track" />
                        </label>
                      </div>
                    </div>
                  )}
                  {onToggleEdgeOfflineMode && (
                    <div className="setting-row" style={{ width: '100%', padding: '4px 0', borderBottom: 'none' }}>
                      <div className="setting-info">
                        <span className="setting-label">Force browser Edge ONNX mode</span>
                        <p className="setting-help">Run local WASM MediaPipe + ONNX Runtime weights completely offline inside your browser.</p>
                      </div>
                      <div className="setting-control">
                        <label className="clean-switch">
                          <input type="checkbox" checked={edgeOfflineMode} onChange={onToggleEdgeOfflineMode} />
                          <span className="clean-switch-track" />
                        </label>
                      </div>
                    </div>
                  )}
                  {onToggleFeedbackConsent && (
                    <div className="setting-row" style={{ width: '100%', padding: '4px 0', borderBottom: 'none' }}>
                      <div className="setting-info">
                        <span className="setting-label">Improve AI with corrections</span>
                        <p className="setting-help">Save corrected sign labels for active learning fine-tuning.</p>
                      </div>
                      <div className="setting-control">
                        <label className="clean-switch">
                          <input type="checkbox" checked={feedbackConsent} onChange={onToggleFeedbackConsent} />
                          <span className="clean-switch-track" />
                        </label>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* Personal Rest-Zone Calibration Wizard (PROB-19) */}
              {onSetCalibration && (
                <div className="setting-row vertical-layout">
                  <div className="setting-info">
                    <div className="label-with-value">
                      <span className="setting-label">Rest-Zone & Neutral Face Calibration Wizard</span>
                      <span className="value-pill">{Math.round(calibratedRestY * 100)}% Vertical Gate</span>
                    </div>
                    <p className="setting-help">Calibrates both your resting lap hand zone and personal resting neutral face baseline for 5s.</p>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap', width: '100%' }}>
                    <button
                      type="button"
                      className="segment-btn active"
                      onClick={handleStartRestCalibration}
                      disabled={calibratingSec !== null}
                      style={{ flex: '0 0 auto', padding: '8px 14px' }}
                    >
                      <Target size={14} />
                      <span>{calibratingSec !== null ? `Sampling hands (${calibratingSec}s)...` : 'Run 5s Calibration'}</span>
                    </button>
                    <input
                      type="range"
                      min={0.55}
                      max={0.95}
                      step={0.01}
                      value={calibratedRestY}
                      onChange={(e) => onSetCalibration(Number(e.target.value))}
                      aria-label="Rest zone vertical threshold"
                      style={{ flex: '1 1 140px' }}
                    />
                    <button
                      type="button"
                      className="segment-btn"
                      onClick={() => {
                        onSetCalibration(0.85);
                        setCalibMessage('Reset resting zone to default (85%).');
                      }}
                      title="Reset rest zone to 85%"
                      style={{ flex: '0 0 auto', padding: '8px 10px' }}
                    >
                      <RotateCcw size={13} />
                    </button>
                  </div>
                  {calibMessage && <p className="setting-footnote">{calibMessage}</p>}
                </div>
              )}
            </div>
          )}

          {/* TAB 3: Speech & Audio */}
          {activeCategory === 'speech' && (
            <div className="settings-pane" role="tabpanel">
              {/* Auto Speak */}
              <div className="setting-row">
                <div className="setting-info">
                  <span className="setting-label">Read signs aloud</span>
                  <p className="setting-help">Automatically speak translated sentences through your speakers.</p>
                </div>
                <div className="setting-control">
                  <label className="clean-switch">
                    <input
                      type="checkbox"
                      checked={autoSpeakEnabled}
                      onChange={() => onToggleAutoSpeak?.()}
                    />
                    <span className="clean-switch-track" />
                  </label>
                </div>
              </div>

              {/* Spoken Language */}
              {onSelectLanguage && (
                <div className="setting-row vertical-layout">
                  <div className="setting-info">
                    <span className="setting-label">Voice output language</span>
                    <p className="setting-help">Select the spoken language and dialect for speech synthesis.</p>
                  </div>
                  <div className="clean-lang-grid">
                    {SUPPORTED_LANGUAGES.map((lang) => {
                      const isSelected = targetLanguage === lang.code;
                      return (
                        <button
                          key={lang.code}
                          type="button"
                          className={`clean-lang-card ${isSelected ? 'active' : ''}`}
                          onClick={() => onSelectLanguage(lang.code)}
                        >
                          <div className="lang-card-main">
                            <span className="lang-native-text">{lang.nativeName}</span>
                            <span className="lang-label-text">{lang.label}</span>
                          </div>
                          {isSelected && <Check size={14} className="lang-check" />}
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Test Voice */}
              {onTestSpeak && (
                <div className="setting-row">
                  <div className="setting-info">
                    <span className="setting-label">Voice test</span>
                    <p className="setting-help">Play a sample audio snippet in the selected language.</p>
                  </div>
                  <div className="setting-control" style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                    <button
                      type="button"
                      className="clean-secondary-btn"
                      onClick={handleTestVoice}
                      disabled={testingSpeech}
                    >
                      <Play size={13} />
                      <span>{testFeedback || 'Listen to sample'}</span>
                    </button>
                    <button
                      type="button"
                      className="clean-secondary-btn"
                      onClick={handleTestAllVoices}
                    >
                      <Volume2 size={13} />
                      <span>{testingSpeech ? 'Stop all' : 'Speak all 6'}</span>
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* TAB 4: Captions & Display */}
          {activeCategory === 'display' && (
            <div className="settings-pane" role="tabpanel">
              {/* Subtitle Size */}
              <div className="setting-row">
                <div className="setting-info">
                  <span className="setting-label">Caption size</span>
                  <p className="setting-help">Text size of the live translated subtitle bar on video.</p>
                </div>
                <div className="setting-control">
                  <div className="segmented-control">
                    {(['small', 'medium', 'large'] as SubtitleSize[]).map((size) => (
                      <button
                        key={size}
                        type="button"
                        className={`segment-btn ${subtitleSize === size ? 'active' : ''}`}
                        onClick={() => setSubtitleSize(size)}
                      >
                        <span>{size.charAt(0).toUpperCase() + size.slice(1)}</span>
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* TAB 5: Evaluation & System Benchmarks */}
          {activeCategory === 'evaluation' && (
            <div className="settings-pane" role="tabpanel">
              <div className="setting-row">
                <div className="setting-info">
                  <span className="setting-label">Recognition Accuracy Baseline</span>
                  <p className="setting-help">Current verified model benchmark across ISL alphabets and phrase classifiers.</p>
                </div>
                <div className="setting-control" style={{ display: 'flex', flexDirection: 'column', gap: '8px', minWidth: '220px' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px' }}>
                    <span style={{ color: 'var(--color-text-secondary)' }}>RealSign 26-Class Alphabet (Held-Out)</span>
                    <strong className="metric-value" style={{ color: 'var(--color-emerald)' }}>95.5%</strong>
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px' }}>
                    <span style={{ color: 'var(--color-text-secondary)' }}>ISL Numerals & Currency</span>
                    <strong className="metric-value" style={{ color: 'var(--color-emerald)' }}>96.2%</strong>
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px' }}>
                    <span style={{ color: 'var(--color-text-secondary)' }}>Dynamic 53-Class Master</span>
                    <strong className="metric-value" style={{ color: 'var(--color-emerald)' }}>84.6% (98.1% Top-5)</strong>
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px' }}>
                    <span style={{ color: 'var(--color-text-secondary)' }}>Sequence BiLSTM (7-Class)</span>
                    <strong className="metric-value" style={{ color: 'var(--setu-accent-primary)' }}>91.7%</strong>
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px' }}>
                    <span style={{ color: 'var(--color-text-secondary)' }}>Facial Meaning ResMLP (6-Class)</span>
                    <strong className="metric-value" style={{ color: 'var(--setu-accent-primary)' }}>70.3% RAF-DB (61.9% All)</strong>
                  </div>
                </div>
              </div>

              <div className="setting-row">
                <div className="setting-info">
                  <span className="setting-label">Full Evaluation Workspace</span>
                  <p className="setting-help">Launch the full interactive diagnostic dashboard and confusion matrices.</p>
                </div>
                <div className="setting-control" style={{ display: 'flex', gap: '8px' }}>
                  <button
                    type="button"
                    className="clean-btn primary"
                    onClick={() => {
                      if (onOpenEvaluation) {
                        onOpenEvaluation();
                      }
                      onClose();
                    }}
                    style={{ display: 'inline-flex', alignItems: 'center', gap: '6px', padding: '6px 12px', borderRadius: '6px', background: 'var(--setu-accent-primary)', color: 'var(--color-primary-text)', fontWeight: 600, fontSize: '12px', border: 'none', cursor: 'pointer' }}
                  >
                    <BarChart3 size={14} />
                    <span>Launch Evaluation Dashboard</span>
                  </button>

                  <button
                    type="button"
                    className="clean-btn secondary"
                    onClick={() => window.open('docs/showcase/index.html', '_blank')}
                    style={{ display: 'inline-flex', alignItems: 'center', gap: '6px', padding: '6px 12px', borderRadius: '6px', background: 'var(--bg-surface-elevated)', color: 'var(--color-text-main)', border: '1px solid var(--border-subtle)', fontSize: '12px', cursor: 'pointer' }}
                  >
                    <ExternalLink size={14} />
                    <span>Factsheet</span>
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="settings-modal-footer">
          <button className="settings-done-btn" onClick={onClose}>
            Done
          </button>
        </div>
      </div>
    </div>
  );
};

export default SettingsModal;