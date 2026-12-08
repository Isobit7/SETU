import React, { Suspense, useRef, useState, useCallback, useEffect } from 'react';
import { TopNavbar } from './components/TopNavbar';
import { CameraWorkspace } from './components/CameraWorkspace';
import { CameraControls } from './components/CameraControls';
import { TranslationPanel } from './components/TranslationPanel';

// ponytail: lazy-load heavy route and modal components to keep main chunk lean
const AlphabetModal = React.lazy(() => import('./components/AlphabetModal').then(m => ({ default: m.AlphabetModal })));
const TextToSignWorkspace = React.lazy(() => import('./components/TextToSignWorkspace').then(m => ({ default: m.TextToSignWorkspace })));
const PracticeStudio = React.lazy(() => import('./components/PracticeStudio').then(m => ({ default: m.PracticeStudio })));
const ConversationStudio = React.lazy(() => import('./components/ConversationStudio').then(m => ({ default: m.ConversationStudio })));
const EvaluationDashboard = React.lazy(() => import('./components/EvaluationDashboard').then(m => ({ default: m.EvaluationDashboard })));
const VocabularyModal = React.lazy(() => import('./components/VocabularyModal').then(m => ({ default: m.VocabularyModal })));
const SettingsModal = React.lazy(() => import('./components/SettingsModal').then(m => ({ default: m.SettingsModal })));
const HistoryModal = React.lazy(() => import('./components/HistoryModal').then(m => ({ default: m.HistoryModal })));
const SavedModal = React.lazy(() => import('./components/SavedModal').then(m => ({ default: m.SavedModal })));
const HelpModal = React.lazy(() => import('./components/HelpModal').then(m => ({ default: m.HelpModal })));
const IncludeVideoModal = React.lazy(() => import('./components/IncludeVideoModal').then(m => ({ default: m.IncludeVideoModal })));
const RecordSignModal = React.lazy(() => import('./components/RecordSignModal').then(m => ({ default: m.RecordSignModal })));
import { useRecognitionStream } from './hooks/useRecognitionStream';
import { useTTS } from './hooks/useTTS';
import { useSentenceBuilder } from './hooks/useSentenceBuilder';
import type { BufferInsertionMode, FacialIntentType, FramingFeedback, HeadSensitivityPreset, LandmarkStyles, SubtitleSize } from './types';

export const App: React.FC = () => {
  const videoRef = useRef<HTMLVideoElement | null>(null);

  // URL query parameter helper for deep-linking
  const urlParams = typeof window !== 'undefined' ? new URLSearchParams(window.location.search) : null;
  const initialTab = urlParams?.get('tab') || 'translator';
  const initialModal = urlParams?.get('modal') || '';
  const initialDir = urlParams?.get('dir') === 'en-to-isl' ? 'en-to-isl' : 'isl-to-en';

  // 2-Way Translation Direction ('isl-to-en' or 'en-to-isl')
  const [translationDirection, setTranslationDirection] = useState<'isl-to-en' | 'en-to-isl'>(initialDir);

  // Active top navigation section
  const [activeTab, setActiveTab] = useState<string>(initialTab);

  // Modals
  const [isVocabModalOpen, setIsVocabModalOpen] = useState<boolean>(initialModal === 'vocab');
  const [contextPriorEnabled, setContextPriorEnabled] = useState<boolean>(true);
  const [isAlphabetModalOpen, setIsAlphabetModalOpen] = useState<boolean>(initialModal === 'alphabet');
  const [isSettingsModalOpen, setIsSettingsModalOpen] = useState<boolean>(initialModal === 'settings');
  const [isHistoryModalOpen, setIsHistoryModalOpen] = useState<boolean>(initialModal === 'history');
  const [isSavedModalOpen, setIsSavedModalOpen] = useState<boolean>(initialModal === 'saved');
  const [isHelpModalOpen, setIsHelpModalOpen] = useState<boolean>(initialModal === 'help');
  const [isIncludeModalOpen, setIsIncludeModalOpen] = useState<boolean>(initialModal === 'include');
  const [isRecordModalOpen, setIsRecordModalOpen] = useState<boolean>(initialModal === 'record');

  // Backend Health Poll
  const [backendReady, setBackendReady] = useState<boolean>(false);
  useEffect(() => {
    let isMounted = true;
    const checkHealth = async () => {
      try {
        const res = await fetch(`http://${window.location.hostname}:8000/health`);
        if (isMounted) setBackendReady(res.ok);
      } catch {
        if (isMounted) setBackendReady(false);
      }
    };
    checkHealth();
    const interval = setInterval(checkHealth, 8000);
    return () => {
      isMounted = false;
      clearInterval(interval);
    };
  }, []);

  // Subtitle & Overlay Preferences
  const [subtitleVisible, setSubtitleVisible] = useState<boolean>(true);
  const [subtitleSize, setSubtitleSize] = useState<SubtitleSize>('medium');
  const [confidenceThreshold, setConfidenceThreshold] = useState<number>(0.55);

  // Proactive Framing Guide & Recognition Gating State
  const [showFramingGuide, setShowFramingGuide] = useState<boolean>(false);
  const [enforceFraming, setEnforceFraming] = useState<boolean>(false);
  const [framingFeedback, setFramingFeedback] = useState<FramingFeedback>({
    status: 'searching',
    message: 'Ready to sign',
    isOptimal: true,
    score: 0,
    handsDetected: false,
  });

  const isFramingGated = enforceFraming && !framingFeedback.isOptimal;

  // Browser-Native Text-to-Speech (TTS) Hook
  const {
    isSpeaking,
    autoSpeakEnabled,
    availableVoices,
    selectedVoice,
    targetLanguage,
    setTargetLanguage,
    speak,
    stop,
    toggleAutoSpeak,
    setSelectedVoice,
  } = useTTS();

  // Decoupled Sentence Accumulator & Temporal Debouncer Hook
  const {
    sentence,
    setSentence,
    handlePredictionChange,
    handleClear: handleClearSentence,
    handleBackspace: handleBackspaceSentence,
  } = useSentenceBuilder({
    confidenceThreshold,
    autoSpeakEnabled,
    speak,
    stop,
    targetLanguage,
    onClearBackend: () => clearSentence(),
    onBackspaceBackend: () => backspaceSentence(),
  });

  // Filtered prediction callback: passes clean predictions to sentence builder
  const activeSpeechMetaRef = React.useRef<{ text: string; langCode: string; facialIntent: FacialIntentType }>({
    text: '',
    langCode: targetLanguage,
    facialIntent: 'neutral',
  });

  const handleActiveSpeechStateChange = useCallback(
    (meta: { text: string; langCode: string; facialIntent: FacialIntentType }) => {
      activeSpeechMetaRef.current = meta;
    },
    []
  );

  const handleFilteredPredictionChange = useCallback(
    (pred: any) => {
      handlePredictionChange(pred);
    },
    [handlePredictionChange]
  );

  // Hand + minimal Head/Brow NMM overlay styles
  const [landmarkStyles, setLandmarkStyles] = useState<LandmarkStyles>({
    showLeftHand: true,
    showRightHand: true,
    showFace: true,
    mirrored: true,
  });

  // Sentence Buffer Insertion Mode ('head_nod' strict default so stray letters don't enter buffer)
  const [bufferInsertionMode, setBufferInsertionMode] = useState<BufferInsertionMode>('head_nod');
  const [headSensitivity, setHeadSensitivity] = useState<HeadSensitivityPreset>('balanced');

  // Connect to Live Recognition Pipeline Hook
  const {
    cameraStatus,
    errorMessage,
    isBackendConnected,
    activeModel,
    switchModel,
    currentResult,
    latestResultRef,
    history,
    availableCameras,
    selectedCameraId,
    setSelectedCameraId,
    startCamera,
    stopCamera,
    pauseDetection,
    resumeDetection,
    resetSession,
    clearSentence,
    backspaceSentence,
    addSpaceSentence,
    clearHistory,
    resolveDisambiguation,
    acceptPrediction,
    setBufferMode,
    setHeadThresholdPreset,
    activeDomain,
    setDomain,
    objectDetectionEnabled,
    setObjectDetection,
    calibratedRestY,
    setCalibration,
    facialMeaningMode,
    setFacialMeaningMode,
    overrideFacialIntent,
    edgeOfflineMode,
    setEdgeOffline,
    feedbackConsent,
    setFeedbackConsent,
    toggleBookmarkHistory,
    sendSetMirror,
    sendSetContextPrior,
    submitCorrectionFeedback,
  } = useRecognitionStream({
    videoRef,
    confidenceThreshold,
    bufferInsertionMode,
    headSensitivity,
    onPredictionChange: handleFilteredPredictionChange,
    isFramingGated,
  });

  const handleResolveDisambiguationWithFeedback = useCallback(
    (selectedLabel: string) => {
      resolveDisambiguation(selectedLabel);
      if (feedbackConsent) {
        void submitCorrectionFeedback(selectedLabel, currentResult?.label);
      }
    },
    [resolveDisambiguation, feedbackConsent, submitCorrectionFeedback, currentResult?.label]
  );

  const handleSetBufferInsertionMode = useCallback(
    (mode: BufferInsertionMode) => {
      setBufferInsertionMode(mode);
      setBufferMode(mode);
    },
    [setBufferInsertionMode, setBufferMode]
  );

  const handleSetHeadSensitivity = useCallback(
    (preset: HeadSensitivityPreset) => {
      setHeadSensitivity(preset);
      setHeadThresholdPreset(preset);
    },
    [setHeadSensitivity, setHeadThresholdPreset]
  );

  // Toggle hand landmarks on/off together
  const handleToggleLandmarks = () => {
    const anyActive = landmarkStyles.showLeftHand || landmarkStyles.showRightHand;
    setLandmarkStyles((prev: LandmarkStyles) => ({
      ...prev,
      showLeftHand: !anyActive,
      showRightHand: !anyActive,
    }));
  };

  // Toggle minimal Head & Brow tracking reticle independently
  const handleToggleFace = () => {
    setLandmarkStyles((prev: LandmarkStyles) => ({
      ...prev,
      showFace: !prev.showFace,
    }));
  };

  const handleToggleMirror = () => {
    setLandmarkStyles((prev: LandmarkStyles) => {
      const nextMirrored = !prev.mirrored;
      sendSetMirror(nextMirrored);
      return {
        ...prev,
        mirrored: nextMirrored,
      };
    });
  };

  const handleNavSelect = (tab: string) => {
    if (tab === 'history') {
      setIsHistoryModalOpen(true);
    } else if (tab === 'saved') {
      setIsSavedModalOpen(true);
    } else if (tab === 'vocabulary') {
      setIsVocabModalOpen(true);
    } else if (tab === 'alphabet') {
      setIsAlphabetModalOpen(true);
    } else if (tab === 'settings') {
      setIsSettingsModalOpen(true);
    } else if (tab === 'help') {
      setIsHelpModalOpen(true);
    } else if (tab === 'include') {
      setIsIncludeModalOpen(true);
    } else {
      setActiveTab(tab);
    }
  };

  const handleResetSession = () => {
    stop();
    handleClearSentence();
    resetSession();
  };

  const handleAddSpaceSentence = useCallback(() => {
    addSpaceSentence();
    setSentence((prev) => (prev.length > 0 && !prev.endsWith(' ') ? prev + ' ' : prev));
  }, [addSpaceSentence, setSentence]);

  // Global assistive keyboard shortcuts (Space to separate words, Backspace to delete, S to speak)
  React.useEffect(() => {
    const handleGlobalKeyDown = (e: KeyboardEvent) => {
      const activeTag = (document.activeElement?.tagName || '').toLowerCase();
      if (activeTag === 'input' || activeTag === 'textarea' || activeTag === 'select') return;

      if (
        isVocabModalOpen ||
        isAlphabetModalOpen ||
        isSettingsModalOpen ||
        isHistoryModalOpen ||
        isSavedModalOpen ||
        isHelpModalOpen ||
        isIncludeModalOpen ||
        isRecordModalOpen
      ) {
        return;
      }

      if (translationDirection !== 'isl-to-en') return;

      if (e.key === ' ' || e.code === 'Space') {
        e.preventDefault();
        handleAddSpaceSentence();
      } else if (e.key === 'Backspace') {
        e.preventDefault();
        handleBackspaceSentence();
      } else if ((e.key === 's' || e.key === 'S') && !e.ctrlKey && !e.metaKey && !e.altKey) {
        e.preventDefault();
        const meta = activeSpeechMetaRef.current;
        const textToSpeak = (meta.text || currentResult?.translated_text || sentence || '').trim();
        if (textToSpeak) {
          if (isSpeaking) {
            stop();
          } else {
            speak(textToSpeak, meta.langCode || targetLanguage, meta.facialIntent || currentResult?.facial_intent || 'neutral');
          }
        }
      }
    };

    window.addEventListener('keydown', handleGlobalKeyDown);
    return () => window.removeEventListener('keydown', handleGlobalKeyDown);
  }, [
    sentence,
    currentResult?.translated_text,
    currentResult?.facial_intent,
    targetLanguage,
    isSpeaking,
    speak,
    stop,
    handleAddSpaceSentence,
    handleBackspaceSentence,
    translationDirection,
    isVocabModalOpen,
    isAlphabetModalOpen,
    isSettingsModalOpen,
    isHistoryModalOpen,
    isSavedModalOpen,
    isHelpModalOpen,
    isIncludeModalOpen,
    isRecordModalOpen,
  ]);

  return (
    <div className="app-container">
      {/* Responsive Top Navigation */}
      <TopNavbar
        activeTab={activeTab}
        setActiveTab={handleNavSelect}
        isBackendConnected={isBackendConnected}
        backendReady={backendReady}
        fps={currentResult?.fps || 0}
        latencyMs={currentResult?.latency_ms || 0}
        onOpenSettings={() => setIsSettingsModalOpen(true)}
        onOpenVocabulary={() => setIsVocabModalOpen(true)}
        onOpenAlphabetModal={() => setIsAlphabetModalOpen(true)}
        onOpenHistory={() => setIsHistoryModalOpen(true)}
        onOpenSaved={() => setIsSavedModalOpen(true)}
        onOpenHelp={() => setIsHelpModalOpen(true)}
        onOpenIncludeModal={() => setIsIncludeModalOpen(true)}
        onOpenRecordModal={() => setIsRecordModalOpen(true)}
        onOpenEvaluation={() => setActiveTab('evaluation')}
        historyCount={history.length}
        autoSpeakEnabled={autoSpeakEnabled}
        onToggleAutoSpeak={toggleAutoSpeak}
        isSpeaking={isSpeaking}
        translationDirection={translationDirection}
        onToggleDirection={() =>
          setTranslationDirection((prev) => (prev === 'isl-to-en' ? 'en-to-isl' : 'isl-to-en'))
        }
      />

      {/* Main Workspace Layout (Zero-Scroll 100vh Locked Grid) */}
      <main className={`workspace-grid ${translationDirection === 'en-to-isl' ? 'bidirectional-active' : ''} ${activeTab === 'practice' || activeTab === 'evaluation' ? 'practice-mode-active' : ''}`} role="main">
        <Suspense fallback={<div className="workspace-loading" style={{display:'flex',alignItems:'center',justifyContent:'center',height:'100%',color:'var(--color-text-muted)'}}>Loading…</div>}>
        {activeTab === 'evaluation' ? (
          <EvaluationDashboard
            currentResult={currentResult}
            onClose={() => setActiveTab('translator')}
            onOpenFactsheet={() => window.open('docs/showcase/index.html', '_blank')}
          />
        ) : activeTab === 'conversation' ? (
          <ConversationStudio
            currentResult={currentResult}
            onSpeak={speak}
            onClearSentence={handleClearSentence}
            onClose={() => setActiveTab('translator')}
            videoRef={videoRef}
            isCameraActive={cameraStatus === 'detecting' || cameraStatus === 'ready'}
            onStartCamera={startCamera}
            onStopCamera={stopCamera}
          />
        ) : translationDirection === 'isl-to-en' ? (
          <>
            {/* Left Column: Live Camera, Persistent Prediction Bar & Controls */}
            <section className="workspace-camera-section" aria-label="Camera and Sign Recognition View">
              <CameraWorkspace
                videoRef={videoRef}
                cameraStatus={cameraStatus}
                errorMessage={errorMessage}
                currentResult={currentResult}
                latestResultRef={latestResultRef}
                activeModel={activeModel}
                landmarkStyles={landmarkStyles}
                subtitleVisible={subtitleVisible}
                subtitleSize={subtitleSize}
                bufferInsertionMode={bufferInsertionMode}
                showFramingGuide={showFramingGuide}
                onToggleFramingGuide={() => setShowFramingGuide((prev) => !prev)}
                enforceFraming={enforceFraming}
                onToggleEnforceFraming={() => setEnforceFraming((prev) => !prev)}
                onFramingChange={setFramingFeedback}
                onStartCamera={startCamera}
                onRetry={startCamera}
                onOpenVocabulary={() => setIsVocabModalOpen(true)}
                onResolveDisambiguation={handleResolveDisambiguationWithFeedback}
                onAcceptPrediction={acceptPrediction}
              />

              {/* Under-Camera Controls */}
              <CameraControls
                cameraStatus={cameraStatus}
                availableCameras={availableCameras}
                selectedCameraId={selectedCameraId}
                activeModel={activeModel}
                onSwitchModel={switchModel}
                confidenceThreshold={confidenceThreshold}
                onThresholdChange={setConfidenceThreshold}
                autoSpeak={autoSpeakEnabled}
                onToggleAutoSpeak={toggleAutoSpeak}
                landmarkStyles={landmarkStyles}
                subtitleVisible={subtitleVisible}
                bufferInsertionMode={bufferInsertionMode}
                onToggleBufferInsertionMode={() =>
                  handleSetBufferInsertionMode(bufferInsertionMode === 'head_nod' ? 'auto' : 'head_nod')
                }
                showFramingGuide={showFramingGuide}
                onToggleFramingGuide={() => setShowFramingGuide((prev) => !prev)}
                enforceFraming={enforceFraming}
                onToggleEnforceFraming={() => setEnforceFraming((prev) => !prev)}
                onStart={startCamera}
                onPause={pauseDetection}
                onResume={resumeDetection}
                onStop={stopCamera}
                onReset={handleResetSession}
                onSwitchCamera={(id) => setSelectedCameraId(id)}
                onToggleLandmarks={handleToggleLandmarks}
                onToggleFace={handleToggleFace}
                onToggleMirror={handleToggleMirror}
                onToggleSubtitles={() => setSubtitleVisible(!subtitleVisible)}
                onOpenIncludeModal={() => setIsIncludeModalOpen(true)}
                onOpenRecordModal={() => setIsRecordModalOpen(true)}
                onOpenPractice={() => setActiveTab(activeTab === 'practice' ? 'translator' : 'practice')}
                onOpenConversation={() => setActiveTab(activeTab === 'conversation' ? 'translator' : 'conversation')}
                activeTab={activeTab}
                objectDetectionEnabled={objectDetectionEnabled}
                onToggleObjectDetection={() => setObjectDetection(!objectDetectionEnabled)}
                edgeOfflineMode={edgeOfflineMode}
                onToggleEdgeOfflineMode={() => setEdgeOffline(!edgeOfflineMode)}
              />
            </section>

            {/* Right Column: Translation Panel OR Interactive Practice Studio */}
            <aside className="workspace-side-section" aria-label="Translation Output and Candidates">
              {activeTab === 'practice' ? (
                <PracticeStudio
                  currentResult={currentResult}
                  onSpeak={speak}
                  onClose={() => setActiveTab('translator')}
                />
              ) : (
                <TranslationPanel
                  currentResult={currentResult}
                  onClearCurrent={handleResetSession}
                  onOpenHistory={() => setIsHistoryModalOpen(true)}
                  historyCount={history.length}
                  sentence={sentence}
                  translatedText={currentResult?.translated_text}
                  onClearSentence={handleClearSentence}
                  onBackspaceSentence={handleBackspaceSentence}
                  onAddSpaceSentence={handleAddSpaceSentence}
                  isSpeaking={isSpeaking}
                  onSpeak={speak}
                  onStopSpeak={stop}
                  onAcceptPrediction={acceptPrediction}
                  activeDomain={activeDomain}
                  onSetDomain={setDomain}
                  facialMeaningMode={facialMeaningMode}
                  onSetFacialMeaningMode={setFacialMeaningMode}
                  onOverrideFacialIntent={overrideFacialIntent}
                  onActiveSpeechStateChange={handleActiveSpeechStateChange}
                />
              )}
            </aside>
          </>
        ) : (
          <TextToSignWorkspace onSpeak={speak} isSpeaking={isSpeaking} />
        )}
        </Suspense>
      </main>

      {/* Modals */}
      <Suspense fallback={null}>
      <AlphabetModal
        isOpen={isAlphabetModalOpen}
        onClose={() => setIsAlphabetModalOpen(false)}
      />

      <VocabularyModal
        isOpen={isVocabModalOpen}
        onClose={() => setIsVocabModalOpen(false)}
      />

      <SettingsModal
        isOpen={isSettingsModalOpen}
        onClose={() => setIsSettingsModalOpen(false)}
        activeModel={activeModel}
        onSwitchModel={switchModel}
        confidenceThreshold={confidenceThreshold}
        setConfidenceThreshold={setConfidenceThreshold}
        bufferInsertionMode={bufferInsertionMode}
        onSetBufferInsertionMode={handleSetBufferInsertionMode}
        headSensitivity={headSensitivity}
        onSetHeadSensitivity={handleSetHeadSensitivity}
        calibratedRestY={calibratedRestY}
        onSetCalibration={setCalibration}
        currentLandmarks={currentResult?.landmarks}
        activeDomain={activeDomain}
        onSetDomain={setDomain}
        onSendSetMirror={sendSetMirror}
        contextPriorEnabled={contextPriorEnabled}
        onSetContextPrior={(enabled) => {
          setContextPriorEnabled(enabled);
          sendSetContextPrior(enabled);
        }}
        facialMeaningMode={facialMeaningMode}
        onSetFacialMeaningMode={setFacialMeaningMode}
        objectDetectionEnabled={objectDetectionEnabled}
        onToggleObjectDetection={() => setObjectDetection(!objectDetectionEnabled)}
        edgeOfflineMode={edgeOfflineMode}
        onToggleEdgeOfflineMode={() => setEdgeOffline(!edgeOfflineMode)}
        feedbackConsent={feedbackConsent}
        onToggleFeedbackConsent={() => setFeedbackConsent(!feedbackConsent)}
        availableCameras={availableCameras}
        selectedCameraId={selectedCameraId}
        onSelectCamera={setSelectedCameraId}
        landmarkStyles={landmarkStyles}
        setLandmarkStyles={setLandmarkStyles}
        subtitleSize={subtitleSize}
        setSubtitleSize={setSubtitleSize}
        autoSpeakEnabled={autoSpeakEnabled}
        onToggleAutoSpeak={toggleAutoSpeak}
        targetLanguage={targetLanguage}
        onSelectLanguage={setTargetLanguage}
        availableVoices={availableVoices}
        selectedVoice={selectedVoice}
        onSelectVoice={setSelectedVoice}
        onTestSpeak={speak}
        isSpeaking={isSpeaking}
        enforceFraming={enforceFraming}
        onToggleEnforceFraming={() => setEnforceFraming((prev) => !prev)}
        showFramingGuide={showFramingGuide}
        onToggleFramingGuide={() => setShowFramingGuide((prev) => !prev)}
        onOpenEvaluation={() => setActiveTab('evaluation')}
      />

      <HistoryModal
        isOpen={isHistoryModalOpen}
        onClose={() => setIsHistoryModalOpen(false)}
        history={history}
        onClearHistory={clearHistory}
        onToggleBookmark={toggleBookmarkHistory}
      />

      <SavedModal
        isOpen={isSavedModalOpen}
        onClose={() => setIsSavedModalOpen(false)}
        history={history}
        onToggleBookmark={toggleBookmarkHistory}
      />

      <HelpModal
        isOpen={isHelpModalOpen}
        onClose={() => setIsHelpModalOpen(false)}
      />

      <IncludeVideoModal
        isOpen={isIncludeModalOpen}
        onClose={() => setIsIncludeModalOpen(false)}
      />

      <RecordSignModal
        isOpen={isRecordModalOpen}
        onClose={() => setIsRecordModalOpen(false)}
        currentLandmarks={currentResult?.landmarks}
        isCameraActive={cameraStatus === 'detecting'}
      />
      </Suspense>
    </div>
  );
};

export default App;
