import React, { useState, useRef, useEffect } from 'react';
import {
  Play,
  Pause,
  Square,
  SwitchCamera,
  Layers,
  Subtitles,
  FlipHorizontal,
  Type,
  BookOpen,
  Volume2,
  VolumeX,
  Focus,
  ChevronDown,
  Check,
  Hash,
  Target,
  Users,
  ScanFace,
  Camera,
  Cpu,
  PackageSearch,
} from 'lucide-react';
import type { ActiveModelType, BufferInsertionMode, CameraStatus, LandmarkStyles } from '../types';

interface CameraControlsProps {
  cameraStatus: CameraStatus;
  availableCameras: MediaDeviceInfo[];
  selectedCameraId: string;
  activeModel?: ActiveModelType;
  onSwitchModel?: (model: ActiveModelType) => void;
  confidenceThreshold?: number;
  onThresholdChange?: (val: number) => void;
  autoSpeak?: boolean;
  onToggleAutoSpeak?: () => void;
  landmarkStyles: LandmarkStyles;
  subtitleVisible: boolean;
  bufferInsertionMode?: BufferInsertionMode;
  onToggleBufferInsertionMode?: () => void;
  showFramingGuide?: boolean;
  onToggleFramingGuide?: () => void;
  enforceFraming?: boolean;
  onToggleEnforceFraming?: () => void;
  onStart?: () => void;
  onPause: () => void;
  onResume: () => void;
  onStop: () => void;
  onReset: () => void;
  onSwitchCamera: (deviceId: string) => void;
  onToggleLandmarks: () => void;
  onToggleFace?: () => void;
  onToggleMirror: () => void;
  onToggleSubtitles: () => void;
  onOpenIncludeModal?: () => void;
  onOpenRecordModal?: () => void;
  onOpenPractice?: () => void;
  onOpenConversation?: () => void;
  activeTab?: string;
  objectDetectionEnabled?: boolean;
  onToggleObjectDetection?: () => void;
  edgeOfflineMode?: boolean;
  onToggleEdgeOfflineMode?: () => void;
}

export const CameraControls: React.FC<CameraControlsProps> = ({
  cameraStatus,
  availableCameras,
  selectedCameraId,
  activeModel = 'realsign',
  onSwitchModel,
  confidenceThreshold: _confidenceThreshold,
  onThresholdChange: _onThresholdChange,
  autoSpeak = false,
  onToggleAutoSpeak,
  landmarkStyles,
  subtitleVisible,
  bufferInsertionMode = 'auto',
  onToggleBufferInsertionMode,
  showFramingGuide = true,
  onToggleFramingGuide,
  enforceFraming: _enforceFraming,
  onToggleEnforceFraming: _onToggleEnforceFraming,
  onStart,
  onPause,
  onResume,
  onStop,
  onReset: _onReset,
  onSwitchCamera,
  onToggleLandmarks,
  onToggleFace,
  onToggleMirror,
  onToggleSubtitles,
  onOpenPractice,
  onOpenConversation,
  activeTab = 'translator',
  objectDetectionEnabled = false,
  onToggleObjectDetection,
  edgeOfflineMode = false,
  onToggleEdgeOfflineMode,
}) => {
  const [isViewOptionsOpen, setIsViewOptionsOpen] = useState<boolean>(false);
  const [isModelDropdownOpen, setIsModelDropdownOpen] = useState<boolean>(false);

  const viewOptionsRef = useRef<HTMLDivElement | null>(null);
  const modelDropdownRef = useRef<HTMLDivElement | null>(null);

  const isDetecting = cameraStatus === 'detecting';
  const isPaused = cameraStatus === 'paused';
  const isActive = isDetecting || isPaused;
  const handsActive = landmarkStyles.showLeftHand || landmarkStyles.showRightHand;

  // Close popovers on click outside or escape
  useEffect(() => {
    const handleClickOutside = (e: MouseEvent) => {
      if (viewOptionsRef.current && !viewOptionsRef.current.contains(e.target as Node)) {
        setIsViewOptionsOpen(false);
      }
      if (modelDropdownRef.current && !modelDropdownRef.current.contains(e.target as Node)) {
        setIsModelDropdownOpen(false);
      }
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setIsViewOptionsOpen(false);
        setIsModelDropdownOpen(false);
      }
    };

    document.addEventListener('mousedown', handleClickOutside);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handleClickOutside);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, []);

  const getActiveModelDisplay = (model: ActiveModelType) => {
    switch (model) {
      case 'realsign':
        return { label: 'Normal (A–Z)', icon: Type, sub: 'Static English Fingerspelling' };
      case 'dynamic_unified':
      case 'amrita_phrase':
      case 'include_stream':
      case 'isl_dynamic_master_bilstm':
        return { label: 'Dynamic (287 Signs)', icon: BookOpen, sub: 'Standalone Dynamic Vocabulary & Phrases' };
      case 'unified':
        return { label: 'Unified (Merged)', icon: Layers, sub: 'Merged MoE A–Z, 0–9 + Dynamic' };
      case 'isl_numerals':
        return { label: 'Numbers (0–9 & ₹)', icon: Hash, sub: 'Counting & Currency' };
      default:
        return { label: 'Normal (A–Z)', icon: Type, sub: 'Static English Fingerspelling' };
    }
  };

  const activeDisplay = getActiveModelDisplay(activeModel);
  const ActiveIcon = activeDisplay.icon;

  return (
    <div className="camera-controls-wrapper">
      <div className="controls-bar minimalist-bar" role="toolbar" aria-label="Essential Camera Controls">
        {/* 1. Stream Control: Start (if idle) or Stop & Pause / Resume */}
        {isActive ? (
          <div className="control-group primary-stream-action">
            <button
              className="ctrl-btn stop-btn"
              onClick={onStop}
              title="Stop camera and recognition"
            >
              <Square size={14} />
              <span>Stop</span>
            </button>
            {isPaused ? (
              <button
                className="ctrl-btn resume-btn"
                onClick={onResume}
                title="Resume live detection"
              >
                <Play size={14} />
                <span>Resume</span>
              </button>
            ) : (
              <button
                className="ctrl-btn pause-btn"
                onClick={onPause}
                title="Pause live detection"
              >
                <Pause size={14} />
                <span>Pause</span>
              </button>
            )}
          </div>
        ) : (
          onStart ? (
            <button
              type="button"
              className="ctrl-btn primary-start-btn"
              onClick={onStart}
              title="Start camera recognition"
            >
              <Camera size={14} />
              <span>Start</span>
            </button>
          ) : (
            <div className="control-group camera-standby-indicator">
              <span className="standby-status-dot" />
              <span className="standby-status-text">Standby</span>
            </div>
          )
        )}

        {/* 2. Grouped Model Selector Dropdown (Replaces wide horizontal buttons) */}
        {onSwitchModel && (
          <div className="control-group model-selector-group" ref={modelDropdownRef}>
            <button
              type="button"
              className={`ctrl-btn model-selector-dropdown-trigger ${isModelDropdownOpen ? 'active' : ''}`}
              onClick={() => setIsModelDropdownOpen((prev) => !prev)}
              aria-expanded={isModelDropdownOpen}
              aria-haspopup="true"
              title="Click to switch sign language recognition model"
            >
              <ActiveIcon size={14} className="text-cyan" />
              <span className="model-dropdown-label">
                Mode: <strong className="model-current-name">{activeDisplay.label}</strong>
              </span>
              <ChevronDown size={12} className={`mode-chevron ${isModelDropdownOpen ? 'open' : ''}`} />
            </button>

            {isModelDropdownOpen && (
              <div className="model-dropdown-menu" role="menu">
                <div className="model-dropdown-header">Core Recognition Modes</div>

                <button
                  type="button"
                  role="menuitem"
                  className={`model-menu-item ${activeModel === 'realsign' ? 'selected' : ''}`}
                  onClick={() => {
                    onSwitchModel('realsign');
                    setIsModelDropdownOpen(false);
                  }}
                >
                  <Type size={14} className="menu-item-icon text-cyan" />
                  <div className="menu-item-text">
                    <span className="menu-item-title">Normal — Static Alphabet (A–Z)</span>
                    <span className="menu-item-desc">Default static fingerspelling for letters A–Z</span>
                  </div>
                  {activeModel === 'realsign' && <Check size={14} className="text-cyan menu-item-check" />}
                </button>

                <button
                  type="button"
                  role="menuitem"
                  className={`model-menu-item ${activeModel === 'dynamic_unified' || activeModel === 'amrita_phrase' || activeModel === 'include_stream' || activeModel === 'isl_dynamic_master_bilstm' ? 'selected' : ''}`}
                  onClick={() => {
                    onSwitchModel('dynamic_unified');
                    setIsModelDropdownOpen(false);
                  }}
                >
                  <BookOpen size={14} className="menu-item-icon text-violet" />
                  <div className="menu-item-text">
                    <span className="menu-item-title">Dynamic (287 Signs &amp; Phrases)</span>
                    <span className="menu-item-desc">Standalone dynamic gestures, words &amp; conversational phrases</span>
                  </div>
                  {(activeModel === 'dynamic_unified' || activeModel === 'amrita_phrase' || activeModel === 'include_stream' || activeModel === 'isl_dynamic_master_bilstm') && <Check size={14} className="text-cyan menu-item-check" />}
                </button>

                <button
                  type="button"
                  role="menuitem"
                  className={`model-menu-item ${activeModel === 'unified' ? 'selected' : ''}`}
                  onClick={() => {
                    onSwitchModel('unified');
                    setIsModelDropdownOpen(false);
                  }}
                >
                  <Layers size={14} className="menu-item-icon text-cyan" />
                  <div className="menu-item-text">
                    <span className="menu-item-title">Unified (Merged A–Z + 0–9 + Dynamic)</span>
                    <span className="menu-item-desc">Merged MoE experts + lift-hardened continuous routing</span>
                  </div>
                  {activeModel === 'unified' && <Check size={14} className="text-cyan menu-item-check" />}
                </button>

                {/* Additional Static Vocabularies */}
                <div className="model-dropdown-header">Additional Static Sets</div>

                <button
                  type="button"
                  role="menuitem"
                  className={`model-menu-item ${activeModel === 'isl_numerals' ? 'selected' : ''}`}
                  onClick={() => {
                    onSwitchModel('isl_numerals');
                    setIsModelDropdownOpen(false);
                  }}
                >
                  <Hash size={14} className="menu-item-icon text-emerald" />
                  <div className="menu-item-text">
                    <span className="menu-item-title">Numbers & Currency (0–9, ₹)</span>
                    <span className="menu-item-desc">Standard ISL counting digits and rupee currency</span>
                  </div>
                  {activeModel === 'isl_numerals' && <Check size={14} className="text-cyan menu-item-check" />}
                </button>
              </div>
            )}
          </div>
        )}

        {/* 2b. Head Movement Lock & Mode Shortcuts in Lower Panel */}
        <div className="control-group lower-panel-mode-shortcuts">
          {onToggleBufferInsertionMode && (
            <button
              type="button"
              className={`ctrl-btn head-lock-quick-btn ${bufferInsertionMode === 'head_nod' ? 'active' : ''}`}
              onClick={onToggleBufferInsertionMode}
              title={
                bufferInsertionMode === 'head_nod'
                  ? 'Head-Nod Confirm ON: Nod head down to add held sign; shake head sideways to undo'
                  : 'Click to enable Head-Nod Confirm (nod head down to commit signs, shake to undo)'
              }
            >
              <ScanFace size={14} />
              <span>{bufferInsertionMode === 'head_nod' ? 'Head Lock: On' : 'Head Lock'}</span>
            </button>
          )}

          {onOpenPractice && (
            <button
              type="button"
              className={`ctrl-btn mode-quick-btn ${activeTab === 'practice' ? 'active-practice' : ''}`}
              onClick={onOpenPractice}
              title={activeTab === 'practice' ? 'Close Practice Studio' : 'Launch Interactive Practice Studio'}
            >
              <Target size={14} />
              <span>Practice</span>
            </button>
          )}

          {onOpenConversation && (
            <button
              type="button"
              className={`ctrl-btn mode-quick-btn ${activeTab === 'conversation' ? 'active-conversation' : ''}`}
              onClick={onOpenConversation}
              title={activeTab === 'conversation' ? 'Back to Translator' : 'Launch Two-Way Conversation'}
            >
              <Users size={14} />
              <span>Conversation</span>
            </button>
          )}
        </div>

        {/* 3. Right Group: View Options Popover (Skeletons, Head Reticle, Mirror, Subtitles) */}
        <div className="control-group right-controls-group">
          <div className="view-options-wrapper" ref={viewOptionsRef}>
            <button
              type="button"
              className={`ctrl-btn options-toggle-btn ${isViewOptionsOpen ? 'active' : ''}`}
              onClick={() => setIsViewOptionsOpen((prev) => !prev)}
              title="Camera view overlays, head tracking, and mirror settings"
              aria-expanded={isViewOptionsOpen}
              aria-haspopup="true"
            >
              <Layers size={14} />
              <span>View</span>
              <ChevronDown size={12} className={`mode-chevron ${isViewOptionsOpen ? 'open' : ''}`} />
            </button>

            {isViewOptionsOpen && (
              <div className="view-options-popover" role="dialog" aria-label="Camera View Options">
                <div className="popover-header">
                  <span className="popover-title">View & Tracking Overlays</span>
                </div>

                <div className="popover-body">
                  {/* Hand Skeleton Toggle */}
                  <label className="popover-toggle-item">
                    <div className="popover-toggle-info">
                      <Layers size={14} className="text-muted" />
                      <span>Hand Landmarks</span>
                    </div>
                    <input
                      type="checkbox"
                      checked={handsActive}
                      onChange={onToggleLandmarks}
                      className="popover-checkbox"
                    />
                  </label>

                  {/* Head & Brow Posture Overlay Toggle */}
                  {onToggleFace && (
                    <label className="popover-toggle-item">
                      <div className="popover-toggle-info">
                        <ScanFace size={14} className="text-muted" />
                        <span>Face Frame</span>
                      </div>
                      <input
                        type="checkbox"
                        checked={Boolean(landmarkStyles.showFace)}
                        onChange={onToggleFace}
                        className="popover-checkbox"
                      />
                    </label>
                  )}

                  {/* Mirror Preview Toggle */}
                  <label className="popover-toggle-item">
                    <div className="popover-toggle-info">
                      <FlipHorizontal size={14} className="text-muted" />
                      <span>Mirror Preview</span>
                    </div>
                    <input
                      type="checkbox"
                      checked={landmarkStyles.mirrored}
                      onChange={onToggleMirror}
                      className="popover-checkbox"
                    />
                  </label>

                  {/* Subtitles Banner Toggle */}
                  <label className="popover-toggle-item">
                    <div className="popover-toggle-info">
                      <Subtitles size={14} className="text-muted" />
                      <span>Live Subtitles Banner</span>
                    </div>
                    <input
                      type="checkbox"
                      checked={subtitleVisible}
                      onChange={onToggleSubtitles}
                      className="popover-checkbox"
                    />
                  </label>

                  {/* Visual Framing Guide Toggle */}
                  {onToggleFramingGuide && (
                    <label className="popover-toggle-item">
                      <div className="popover-toggle-info">
                        <Focus size={14} className="text-muted" />
                        <span>Visual Framing Guide</span>
                      </div>
                      <input
                        type="checkbox"
                        checked={showFramingGuide}
                        onChange={onToggleFramingGuide}
                        className="popover-checkbox"
                      />
                    </label>
                  )}

                  {/* Auto-Speak Toggle */}
                  {onToggleAutoSpeak && (
                    <label className="popover-toggle-item">
                      <div className="popover-toggle-info">
                        {autoSpeak ? <Volume2 size={14} className="text-cyan" /> : <VolumeX size={14} className="text-muted" />}
                        <span>Auto-Speak Sentences</span>
                      </div>
                      <input
                        type="checkbox"
                        checked={autoSpeak}
                        onChange={onToggleAutoSpeak}
                        className="popover-checkbox"
                      />
                    </label>
                  )}

                  {/* Show-and-Sign Object Detection Toggle */}
                  {onToggleObjectDetection && (
                    <label className="popover-toggle-item">
                      <div className="popover-toggle-info">
                        <PackageSearch size={14} className={objectDetectionEnabled ? 'text-cyan' : 'text-muted'} />
                        <span>Show-and-Sign Objects</span>
                      </div>
                      <input
                        type="checkbox"
                        checked={objectDetectionEnabled}
                        onChange={onToggleObjectDetection}
                        className="popover-checkbox"
                      />
                    </label>
                  )}

                  {/* Offline Browser Edge ONNX Mode Toggle */}
                  {onToggleEdgeOfflineMode && (
                    <label className="popover-toggle-item">
                      <div className="popover-toggle-info">
                        <Cpu size={14} className={edgeOfflineMode ? 'text-cyan' : 'text-muted'} />
                        <span>Offline Edge ONNX Mode</span>
                      </div>
                      <input
                        type="checkbox"
                        checked={edgeOfflineMode}
                        onChange={onToggleEdgeOfflineMode}
                        className="popover-checkbox"
                      />
                    </label>
                  )}

                  {/* Camera Selection (if multiple devices present) */}
                  {availableCameras.length > 1 && (
                    <div className="popover-camera-select-row">
                      <div className="popover-toggle-info">
                        <SwitchCamera size={14} className="text-muted" />
                        <span>Camera Device</span>
                      </div>
                      <select
                        className="popover-select"
                        value={selectedCameraId}
                        onChange={(e) => onSwitchCamera(e.target.value)}
                        aria-label="Select Camera Device"
                      >
                        {availableCameras.map((device, idx) => (
                          <option key={device.deviceId} value={device.deviceId}>
                            {device.label || `Camera ${idx + 1}`}
                          </option>
                        ))}
                      </select>
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

export default CameraControls;
