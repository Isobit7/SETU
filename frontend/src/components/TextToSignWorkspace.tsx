import React, { useState, useEffect, useRef, useMemo } from 'react';
import { HumanSignAvatar, HUMAN_ISL_DATABASE, type HumanSignPose } from './HumanSignAvatar';
import { ApiService } from '../services/apiService';
import {
  ISL_OMIT_WORDS,
  WORD_SYNONYMS,
  convertEnglishToISLGloss,
} from '../utils/islGloss';
import {
  Play,
  Pause,
  RotateCcw,
  Volume2,
  Mic,
  MicOff,
  Send,
  Maximize2,
  Minimize2,
  ChevronLeft,
  ChevronRight,
} from 'lucide-react';

interface TextToSignWorkspaceProps {
  onSpeak?: (text: string, lang?: string) => void;
  isSpeaking?: boolean;
}

export const TextToSignWorkspace: React.FC<TextToSignWorkspaceProps> = ({ onSpeak, isSpeaking = false }) => {
  const [inputText, setInputText] = useState<string>('Hello! How are you?');
  const [activeTokenIndex, setActiveTokenIndex] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  const [playbackSpeed, setPlaybackSpeed] = useState<number>(1.0);
  const [isListening, setIsListening] = useState<boolean>(false);
  const [speechNotice, setSpeechNotice] = useState<string | null>(null);
  const [isFullscreen, setIsFullscreen] = useState<boolean>(false);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const recognitionRef = useRef<any>(null);

  const [glossTokens, setGlossTokens] = useState<string[]>(
    () => convertEnglishToISLGloss('Hello! How are you?').glossTokens
  );
  const [isGlossLoading, setIsGlossLoading] = useState<boolean>(false);
  const [_glossSource, setGlossSource] = useState<'ai_neural' | 'heuristic'>('ai_neural');

  const handleTextChange = (nextText: string) => {
    setInputText(nextText);
    setActiveTokenIndex(0);
  };

  // Reverse-Gloss Integration: Debounced AI parser with fallback to intelligent local ISL rules
  useEffect(() => {
    const trimmed = inputText.trim();
    if (!trimmed) {
      return;
    }

    let isMounted = true;
    const timer = setTimeout(async () => {
      if (isMounted) setIsGlossLoading(true);
      try {
        const res = await ApiService.toGloss(trimmed);
        if (isMounted && res && Array.isArray(res.gloss_tokens) && res.gloss_tokens.length > 0) {
          const expanded: string[] = [];
          for (const rawToken of res.gloss_tokens) {
            const upper = rawToken.toUpperCase().replace(/\s+/g, '_');
            if (ISL_OMIT_WORDS.has(upper)) continue;
            const mapped = WORD_SYNONYMS[upper] || upper;

            if (HUMAN_ISL_DATABASE[mapped]) {
              expanded.push(mapped);
            } else {
              for (const ch of mapped) {
                if (/^[A-Z0-9]$/.test(ch)) {
                  expanded.push(ch);
                }
              }
            }
          }
          setGlossTokens(expanded.length > 0 ? expanded : convertEnglishToISLGloss(trimmed).glossTokens);
          setGlossSource('ai_neural');
          setIsGlossLoading(false);
          return;
        }
      } catch (err) {
        console.warn('AI reverse gloss endpoint unavailable, using local rules:', err);
      }

      if (isMounted) {
        const local = convertEnglishToISLGloss(trimmed);
        setGlossTokens(local.glossTokens);
        setGlossSource('heuristic');
        setIsGlossLoading(false);
      }
    }, 280);

    return () => {
      isMounted = false;
      clearTimeout(timer);
    };
  }, [inputText]);

  const effectiveGlossTokens = inputText.trim() ? glossTokens : [];
  const hasActiveSequence = effectiveGlossTokens.length > 0;
  const safeTokenIndex = hasActiveSequence ? activeTokenIndex % effectiveGlossTokens.length : 0;
  const activeToken = hasActiveSequence ? effectiveGlossTokens[safeTokenIndex] : '';
  const activeSignData: HumanSignPose = useMemo(() => {
    const clean = activeToken.toUpperCase().replace(/\s+/g, '_');
    return HUMAN_ISL_DATABASE[clean] || HUMAN_ISL_DATABASE[clean.charAt(0)] || HUMAN_ISL_DATABASE['HELLO'];
  }, [activeToken]);

  const isQuestionSentence = useMemo(
    () => /\?\s*$/.test(inputText.trim()) || /\b(WHAT|WHERE|WHEN|WHY|WHO|HOW)\b/i.test(inputText),
    [inputText]
  );
  const isNegationSentence = useMemo(
    () => /\b(NO|NOT|NEVER|CAN'T|CANT|DON'T|DONT|NONE)\b/i.test(inputText),
    [inputText]
  );

  // Cycle through gloss tokens
  useEffect(() => {
    if (!isPlaying || effectiveGlossTokens.length === 0) return;

    const intervalTime = Math.max(500, Math.round(1400 / playbackSpeed));
    const timer = setInterval(() => {
      setActiveTokenIndex((prev) => (prev + 1) % effectiveGlossTokens.length);
    }, intervalTime);

    return () => clearInterval(timer);
  }, [isPlaying, effectiveGlossTokens.length, playbackSpeed]);

  useEffect(() => {
    return () => {
      try {
        recognitionRef.current?.stop();
      } catch {
        // Ignore cleanup errors
      }
    };
  }, []);

  // Voice Input Speech Recognition
  const toggleListening = () => {
    const SpeechRecognition =
      (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;

    if (!SpeechRecognition) {
      setSpeechNotice('Voice dictation requires Google Chrome or Microsoft Edge.');
      setTimeout(() => setSpeechNotice(null), 3500);
      return;
    }

    if (isListening) {
      try {
        recognitionRef.current?.stop();
      } catch {
        // Ignore stop errors
      }
      setIsListening(false);
      return;
    }

    try {
      setSpeechNotice(null);
      const recognition = new SpeechRecognition();
      recognition.lang = 'en-IN';
      recognition.continuous = false;
      recognition.interimResults = false;
      recognitionRef.current = recognition;

      recognition.onstart = () => setIsListening(true);
      recognition.onend = () => {
        recognitionRef.current = null;
        setIsListening(false);
      };
      recognition.onerror = () => {
        recognitionRef.current = null;
        setIsListening(false);
      };

      recognition.onresult = (event: any) => {
        const transcript = event.results[0][0].transcript;
        if (transcript) {
          handleTextChange(transcript);
        }
      };

      recognition.start();
    } catch {
      recognitionRef.current = null;
      setIsListening(false);
    }
  };

  const toggleFullscreen = () => {
    if (!containerRef.current) return;
    if (!document.fullscreenElement) {
      containerRef.current.requestFullscreen().then(() => setIsFullscreen(true)).catch(() => {});
    } else {
      document.exitFullscreen().then(() => setIsFullscreen(false)).catch(() => {});
    }
  };

  const handlePrevSign = () => {
    if (effectiveGlossTokens.length === 0) return;
    setIsPlaying(false);
    setActiveTokenIndex((prev) => (prev - 1 + effectiveGlossTokens.length) % effectiveGlossTokens.length);
  };

  const handleNextSign = () => {
    if (effectiveGlossTokens.length === 0) return;
    setIsPlaying(false);
    setActiveTokenIndex((prev) => (prev + 1) % effectiveGlossTokens.length);
  };

  return (
    <div
      ref={containerRef}
      className={`text-to-sign-container ${isFullscreen ? 'fullscreen-mode' : ''}`}
    >
      {/* Main 2-Column Split Layout */}
      <div className="text-to-sign-grid">
        {/* Left Column: Interactive 3D Sign Language Avatar Viewport */}
        <section className="avatar-viewport-card" aria-label="ISL 3D Sign Language Avatar">
          <div className="avatar-viewport-header">
            <div className="avatar-status-pill">
              <span className="avatar-live-dot" />
              <span>3D Interpreter</span>
            </div>

            <div className="avatar-tools">
              <button
                type="button"
                className="overlay-icon-btn"
                onClick={toggleFullscreen}
                title={isFullscreen ? 'Exit Fullscreen' : 'Fullscreen Avatar'}
                aria-label={isFullscreen ? 'Exit Fullscreen' : 'Fullscreen Avatar'}
              >
                {isFullscreen ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
              </button>
            </div>
          </div>

          {/* 3D Interpreter Canvas Area */}
          <div className="avatar-canvas-wrap">
            <HumanSignAvatar
              currentSign={hasActiveSequence ? activeToken : 'HELLO'}
              isTwoHanded={hasActiveSequence ? activeSignData.isTwoHanded : false}
              enableHeadMovement={true}
              isQuestionSentence={isQuestionSentence}
              isNegationSentence={isNegationSentence}
            />

            {/* Quiet Active Sign Label */}
            <div className="avatar-hud-caption" aria-live="polite">
              <span className="hud-gloss-tag">
                {hasActiveSequence ? activeToken.replace(/_/g, ' ') : 'Awaiting Text'}
              </span>
            </div>
          </div>

          {/* Avatar Playback Controls Bar */}
          <div className="avatar-playback-bar">
            <div className="playback-buttons-left">
              <button
                type="button"
                className="playback-btn primary"
                onClick={() => setIsPlaying(!isPlaying)}
                disabled={!hasActiveSequence}
                title={isPlaying ? 'Pause signing sequence' : 'Play signing sequence'}
                aria-label={isPlaying ? 'Pause' : 'Play'}
              >
                {isPlaying ? <Pause size={15} /> : <Play size={15} />}
                <span>{isPlaying ? 'Pause' : 'Play'}</span>
              </button>

              <button
                type="button"
                className="playback-btn secondary"
                disabled={!hasActiveSequence}
                onClick={() => {
                  setActiveTokenIndex(0);
                  setIsPlaying(true);
                }}
                title="Replay from first sign"
                aria-label="Replay"
              >
                <RotateCcw size={14} />
                <span>Replay</span>
              </button>

              <button
                type="button"
                className="playback-btn secondary"
                disabled={!hasActiveSequence}
                onClick={handlePrevSign}
                title="Previous sign"
                aria-label="Previous sign"
              >
                <ChevronLeft size={14} />
              </button>

              <button
                type="button"
                className="playback-btn secondary"
                disabled={!hasActiveSequence}
                onClick={handleNextSign}
                title="Next sign"
                aria-label="Next sign"
              >
                <ChevronRight size={14} />
              </button>

              {/* Speed Switcher */}
              <div className="speed-pills">
                {[0.5, 0.75, 1.0, 1.25, 1.5].map((speed) => (
                  <button
                    key={speed}
                    type="button"
                    className={`speed-pill ${playbackSpeed === speed ? 'active' : ''}`}
                    onClick={() => setPlaybackSpeed(speed)}
                    title={`Playback speed ${speed}x`}
                  >
                    {speed}x
                  </button>
                ))}
              </div>
            </div>

            {/* Token Step Progress */}
            <div className="gloss-progress-indicator metric-value">
              <span>
                {hasActiveSequence
                  ? `Sign ${safeTokenIndex + 1} of ${effectiveGlossTokens.length}`
                  : 'Sign 0 of 0'}
              </span>
            </div>
          </div>
        </section>

        {/* Right Column: Translation Buffer (Top) & Input Text Box (Bottom) */}
        <aside className="avatar-side-panel" aria-label="English Input and ISL Breakdown">
          {/* 1. Translation / ISL Gloss Sequence Buffer */}
          <div className="gloss-breakdown-card">
            <div className="card-header-clean">
              <span className="card-header-title">ISL Gloss Sequence</span>
              {isGlossLoading && <span className="grammar-tag">Parsing...</span>}
            </div>

            <div className="gloss-tokens-container">
              {effectiveGlossTokens.length > 0 ? (
                effectiveGlossTokens.map((token, idx) => (
                  <button
                    key={`${token}-${idx}`}
                    type="button"
                    className={`gloss-token-pill ${idx === safeTokenIndex ? 'active' : ''}`}
                    onClick={() => {
                      setActiveTokenIndex(idx);
                      setIsPlaying(false);
                    }}
                    title={`Jump to sign ${token}`}
                  >
                    <span className="token-index metric-value">{idx + 1}</span>
                    <span className="token-text">{token}</span>
                  </button>
                ))
              ) : (
                <span className="gloss-empty-hint">Enter English words below to preview the ISL sign sequence</span>
              )}
            </div>
          </div>

          {/* 2. Bottom Input Text Box Composer */}
          <div className="gemini-composer-container">
            <div className="composer-inner-box">
              <textarea
                value={inputText}
                onChange={(e) => handleTextChange(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    setActiveTokenIndex(0);
                    setIsPlaying(true);
                  }
                }}
                placeholder="Type English text to translate into Indian Sign Language"
                rows={3}
                className="gemini-textarea"
                aria-label="English text input"
              />

              <div className="composer-bottom-bar">
                <div className="composer-left-actions">
                  <button
                    type="button"
                    className={`composer-icon-btn ${isListening ? 'active-listening' : ''}`}
                    onClick={toggleListening}
                    title={isListening ? 'Stop Listening' : 'Voice Input'}
                    aria-label="Voice input"
                  >
                    {isListening ? <MicOff size={15} /> : <Mic size={15} />}
                  </button>

                  {onSpeak && (
                    <button
                      type="button"
                      className={`composer-icon-btn ${isSpeaking ? 'active-speaking' : ''}`}
                      onClick={() => onSpeak(inputText, 'en-IN')}
                      title="Speak English Text"
                      aria-label="Speak text"
                      disabled={!inputText.trim()}
                    >
                      <Volume2 size={15} />
                    </button>
                  )}
                </div>

                {speechNotice && (
                  <div style={{ fontSize: '12px', color: 'var(--color-amber, #f59e0b)', padding: '2px 0' }} role="status">
                    {speechNotice}
                  </div>
                )}

                <div className="composer-right-actions">
                  {inputText && (
                    <button
                      type="button"
                      className="composer-clear-btn"
                      onClick={() => handleTextChange('')}
                    >
                      Clear
                    </button>
                  )}

                  <button
                    type="button"
                    className="composer-send-btn"
                    disabled={!inputText.trim()}
                    onClick={() => {
                      setActiveTokenIndex(0);
                      setIsPlaying(true);
                    }}
                    title="Translate to ISL Signs"
                    aria-label="Translate"
                  >
                    <Send size={13} />
                    <span>Translate</span>
                  </button>
                </div>
              </div>
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
};
