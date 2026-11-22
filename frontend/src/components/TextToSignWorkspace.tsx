import React, { useState, useEffect, useRef, useMemo } from 'react';
import { HumanSignAvatar, HUMAN_ISL_DATABASE, type HumanSignPose } from './HumanSignAvatar';
import { ApiService } from '../services/apiService';
import {
  Play,
  Pause,
  RotateCcw,
  Volume2,
  Mic,
  MicOff,
  Send,
  Sparkles,
  Maximize2,
  Minimize2,
  BookOpen,
  Cpu,
  ChevronLeft,
  ChevronRight,
  Layers,
  ZoomIn,
} from 'lucide-react';

interface TextToSignWorkspaceProps {
  onSpeak?: (text: string) => void;
  isSpeaking?: boolean;
}

// Multi-word conversational idioms mapped to authentic ISL gloss token sequences
const ISL_IDIOMS: { pattern: RegExp; tokens: string[] }[] = [
  { pattern: /\b(HOW\s+ARE\s+YOU|HOW\s+ARE\s+U|HOW\s+R\s+U|HOW\s+DO\s+YOU\s+DO)\b/i, tokens: ['HOW_ARE_YOU'] },
  { pattern: /\b(GOOD\s+MORNING)\b/i, tokens: ['GOOD_MORNING'] },
  { pattern: /\b(GOOD\s+NIGHT)\b/i, tokens: ['GOOD_NIGHT'] },
  { pattern: /\b(THANK\s+YOU\s+SO\s+MUCH|THANK\s+YOU\s+VERY\s+MUCH|THANKS\s+A\s+LOT|THANK\s+YOU|THANKS)\b/i, tokens: ['THANK_YOU'] },
  { pattern: /\b(NICE\s+TO\s+MEET\s+YOU|GLAD\s+TO\s+MEET\s+YOU|PLEASURE\s+TO\s+MEET\s+YOU)\b/i, tokens: ['FRIEND', 'HAPPY'] },
  { pattern: /\b(I\s+LOVE\s+YOU|LOVE\s+YOU)\b/i, tokens: ['LOVE'] },
  { pattern: /\b(HELP\s+ME\s+PLEASE|PLEASE\s+HELP\s+ME|CAN\s+YOU\s+HELP\s+ME|HELP\s+ME|HELP\s+PLEASE)\b/i, tokens: ['HELP', 'PLEASE'] },
  { pattern: /\b(I\s+NEED\s+WATER|WANT\s+WATER|GIVE\s+ME\s+WATER|NEED\s+WATER)\b/i, tokens: ['WATER', 'PLEASE'] },
  { pattern: /\b(I\s+AM\s+HUNGRY|NEED\s+FOOD|WANT\s+FOOD|GIVE\s+ME\s+FOOD)\b/i, tokens: ['FOOD', 'WANT'] },
  { pattern: /\b(WHERE\s+IS\s+(THE\s+)?HOSPITAL|WHERE\s+HOSPITAL)\b/i, tokens: ['HOSPITAL', 'WHERE'] },
  { pattern: /\b(WHERE\s+IS\s+(THE\s+)?DOCTOR|WHERE\s+DOCTOR)\b/i, tokens: ['DOCTOR', 'WHERE'] },
  { pattern: /\b(WHERE\s+IS\s+(THE\s+)?HOME|WHERE\s+IS\s+(THE\s+)?HOUSE)\b/i, tokens: ['HOME', 'WHERE'] },
  { pattern: /\b(WHERE\s+IS\s+(THE\s+)?SCHOOL)\b/i, tokens: ['SCHOOL', 'WHERE'] },
  { pattern: /\b(WHAT\s+TIME\s+IS\s+IT|WHAT\s+IS\s+THE\s+TIME|WHAT\s+TIME)\b/i, tokens: ['TIME', 'WHAT'] },
  { pattern: /\b(WHAT\s+IS\s+YOUR\s+NAME|WHAT'S\s+YOUR\s+NAME|YOUR\s+NAME\s+WHAT)\b/i, tokens: ['YOU', 'NAME', 'WHAT'] },
  { pattern: /\b(EXCUSE\s+ME)\b/i, tokens: ['EXCUSE_ME'] },
  { pattern: /\b(YOU\s+ARE\s+WELCOME|YOU'RE\s+WELCOME|NO\s+PROBLEM|DONT\s+MENTION\s+IT)\b/i, tokens: ['WELCOME'] },
  { pattern: /\b(HAPPY\s+BIRTHDAY)\b/i, tokens: ['HAPPY', 'FRIEND'] },
  { pattern: /\b(I\s+AM\s+TIRED|FEELING\s+TIRED)\b/i, tokens: ['ME', 'TIRED'] },
  { pattern: /\b(I\s+AM\s+HAPPY|FEELING\s+HAPPY)\b/i, tokens: ['ME', 'HAPPY'] },
  { pattern: /\b(I\s+AM\s+SAD|FEELING\s+SAD)\b/i, tokens: ['ME', 'SAD'] },
  { pattern: /\b(I\s+HAVE\s+PAIN|IT\s+HURTS)\b/i, tokens: ['ME', 'PAIN'] },
];

// Single word synonyms to canonical ISL sign database tokens
const WORD_SYNONYMS: Record<string, string> = {
  HI: 'HELLO',
  HEY: 'HELLO',
  GREETINGS: 'HELLO',
  NAMASKAR: 'NAMASTE',
  VANAKKAM: 'NAMASTE',
  PRANAM: 'NAMASTE',
  THANKS: 'THANK_YOU',
  THANK: 'THANK_YOU',
  DRINK: 'WATER',
  BEVERAGE: 'WATER',
  EAT: 'FOOD',
  MEAL: 'FOOD',
  HUNGRY: 'FOOD',
  DOC: 'DOCTOR',
  PHYSICIAN: 'DOCTOR',
  NURSE: 'DOCTOR',
  CLINIC: 'HOSPITAL',
  AMBULANCE: 'HOSPITAL',
  HOUSE: 'HOME',
  RESIDENCE: 'HOME',
  CLASS: 'SCHOOL',
  COLLEGE: 'SCHOOL',
  NOW: 'TODAY',
  PRESENT: 'TODAY',
  JOY: 'HAPPY',
  GLAD: 'HAPPY',
  CHEERFUL: 'HAPPY',
  SORROW: 'SAD',
  UNHAPPY: 'SAD',
  CRY: 'SAD',
  EXHAUSTED: 'TIRED',
  HURT: 'PAIN',
  ACHE: 'PAIN',
  PEACEFUL: 'PEACE',
  CALM: 'PEACE',
  MOM: 'FAMILY',
  DAD: 'FAMILY',
  MOTHER: 'FAMILY',
  FATHER: 'FAMILY',
  BROTHER: 'FAMILY',
  SISTER: 'FAMILY',
  PARENTS: 'FAMILY',
  I: 'ME',
  MY: 'ME',
  MINE: 'ME',
  MYSELF: 'ME',
  YOU: 'YOU',
  YOUR: 'YOU',
  YOURS: 'YOU',
  YOURSELF: 'YOU',
  WE: 'WE',
  US: 'WE',
  OUR: 'WE',
};

// Auxiliary English stop words omitted in authentic Indian Sign Language
const ISL_OMIT_WORDS = new Set([
  'IS', 'AM', 'ARE', 'WAS', 'WERE', 'BE', 'BEEN', 'BEING',
  'A', 'AN', 'THE', 'OF', 'TO', 'IN', 'ON', 'AT', 'FOR',
  'DO', 'DOES', 'DID', 'WILL', 'WOULD', 'CAN', 'COULD', 'SHALL', 'SHOULD'
]);

// Intelligent English to ISL Gloss Parser
export function convertEnglishToISLGloss(text: string): { glossTokens: string[]; words: string[] } {
  const trimmed = text.trim();
  if (!trimmed) return { glossTokens: [], words: [] };

  // 1. Check multi-word conversational idioms first
  for (const idiom of ISL_IDIOMS) {
    if (idiom.pattern.test(trimmed)) {
      return { glossTokens: idiom.tokens, words: trimmed.split(/\s+/) };
    }
  }

  // 2. Tokenize words and strip punctuation (preserve question context)
  const clean = trimmed.replace(/[^\w\s]/g, '').toUpperCase();
  const rawWords = clean.split(/\s+/).filter(Boolean);

  if (rawWords.length === 0) return { glossTokens: [], words: [] };

  // 3. Filter English copula and articles
  const filteredWords = rawWords.filter((w) => !ISL_OMIT_WORDS.has(w));
  const activeWords = filteredWords.length > 0 ? filteredWords : rawWords;

  // 4. Reposition Question WH-words to the end of the sentence (ISL SOV Question Grammar)
  const whWords: string[] = [];
  const nonWhWords: string[] = [];
  const WH_SET = new Set(['WHAT', 'WHERE', 'WHEN', 'WHY', 'HOW', 'WHO', 'WHICH']);

  for (const w of activeWords) {
    if (WH_SET.has(w)) {
      whWords.push(w);
    } else {
      nonWhWords.push(w);
    }
  }

  const orderedWords = whWords.length > 0 ? [...nonWhWords, ...whWords] : activeWords;

  // 5. Map each word to authentic ISL Database Signs or Fingerspelling
  const glossTokens: string[] = [];

  for (const rawWord of orderedWords) {
    const mapped = WORD_SYNONYMS[rawWord] || rawWord;

    if (HUMAN_ISL_DATABASE[mapped]) {
      glossTokens.push(mapped);
    } else {
      // Check if it's a known single-character sign
      if (mapped.length === 1 && HUMAN_ISL_DATABASE[mapped]) {
        glossTokens.push(mapped);
      } else {
        // Spell out unfamiliar proper nouns letter by letter
        for (const ch of mapped) {
          if (/^[A-Z]$/.test(ch)) {
            glossTokens.push(ch);
          }
        }
      }
    }
  }

  return {
    glossTokens: glossTokens.length > 0 ? glossTokens : ['HELLO'],
    words: rawWords,
  };
}

export const TextToSignWorkspace: React.FC<TextToSignWorkspaceProps> = ({ onSpeak, isSpeaking = false }) => {
  const [inputText, setInputText] = useState<string>('Hello! How are you?');
  const [activeTokenIndex, setActiveTokenIndex] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  const [playbackSpeed, setPlaybackSpeed] = useState<number>(1.0);
  const [isListening, setIsListening] = useState<boolean>(false);
  const [isFullscreen, setIsFullscreen] = useState<boolean>(false);

  // Innovative Human Signer Controls
  const [viewMode, setViewMode] = useState<'front' | 'first_person'>('front');
  const [showMacroLens, setShowMacroLens] = useState<boolean>(true);

  const containerRef = useRef<HTMLDivElement | null>(null);

  const [glossTokens, setGlossTokens] = useState<string[]>(
    () => convertEnglishToISLGloss('Hello! How are you?').glossTokens
  );
  const [isGlossLoading, setIsGlossLoading] = useState<boolean>(false);
  const [glossSource, setGlossSource] = useState<'ai_neural' | 'heuristic'>('ai_neural');

  // Reverse-Gloss Integration: Debounced AI parser with fallback to intelligent local ISL rules
  useEffect(() => {
    const trimmed = inputText.trim();
    if (!trimmed) {
      setGlossTokens([]);
      return;
    }

    let isMounted = true;
    setIsGlossLoading(true);

    const timer = setTimeout(async () => {
      // Check multi-word idioms locally first for instant, accurate matching
      for (const idiom of ISL_IDIOMS) {
        if (idiom.pattern.test(trimmed)) {
          if (isMounted) {
            setGlossTokens(idiom.tokens);
            setGlossSource('heuristic');
            setIsGlossLoading(false);
          }
          return;
        }
      }

      try {
        const res = await ApiService.toGloss(trimmed);
        if (isMounted && res && Array.isArray(res.gloss_tokens) && res.gloss_tokens.length > 0) {
          const expanded: string[] = [];
          for (const rawToken of res.gloss_tokens) {
            const upper = rawToken.toUpperCase().replace(/\s+/g, '_');
            const mapped = WORD_SYNONYMS[upper] || upper;

            if (HUMAN_ISL_DATABASE[mapped]) {
              expanded.push(mapped);
            } else {
              for (const ch of mapped) {
                if (/^[A-Z]$/.test(ch)) {
                  expanded.push(ch);
                }
              }
            }
          }
          setGlossTokens(expanded.length > 0 ? expanded : res.gloss_tokens);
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

  const activeToken = glossTokens[activeTokenIndex] || 'HELLO';
  const activeSignData: HumanSignPose = useMemo(() => {
    const clean = activeToken.toUpperCase().replace(/\s+/g, '_');
    return HUMAN_ISL_DATABASE[clean] || HUMAN_ISL_DATABASE[clean.charAt(0)] || HUMAN_ISL_DATABASE['HELLO'];
  }, [activeToken]);

  // Cycle through gloss tokens
  useEffect(() => {
    if (!isPlaying || glossTokens.length === 0) return;

    const intervalTime = Math.max(500, Math.round(1400 / playbackSpeed));
    const timer = setInterval(() => {
      setActiveTokenIndex((prev) => (prev + 1) % glossTokens.length);
    }, intervalTime);

    return () => clearInterval(timer);
  }, [isPlaying, glossTokens.length, playbackSpeed]);

  // Reset index when input changes
  useEffect(() => {
    setActiveTokenIndex(0);
  }, [inputText]);

  // Voice Input Speech Recognition
  const toggleListening = () => {
    const SpeechRecognition =
      (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;

    if (!SpeechRecognition) {
      alert('Speech recognition is not supported in this browser. Please use Google Chrome or Edge.');
      return;
    }

    if (isListening) {
      setIsListening(false);
      return;
    }

    try {
      const recognition = new SpeechRecognition();
      recognition.lang = 'en-IN';
      recognition.continuous = false;
      recognition.interimResults = false;

      recognition.onstart = () => setIsListening(true);
      recognition.onend = () => setIsListening(false);
      recognition.onerror = () => setIsListening(false);

      recognition.onresult = (event: any) => {
        const transcript = event.results[0][0].transcript;
        if (transcript) {
          setInputText(transcript);
        }
      };

      recognition.start();
    } catch {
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
    if (glossTokens.length === 0) return;
    setIsPlaying(false);
    setActiveTokenIndex((prev) => (prev - 1 + glossTokens.length) % glossTokens.length);
  };

  const handleNextSign = () => {
    if (glossTokens.length === 0) return;
    setIsPlaying(false);
    setActiveTokenIndex((prev) => (prev + 1) % glossTokens.length);
  };

  return (
    <div
      ref={containerRef}
      className={`text-to-sign-container ${isFullscreen ? 'fullscreen-mode' : ''}`}
    >
      {/* Subheader Banner: Bidirectional Translation Mode Indicator */}
      <div className="bidirectional-subbar">
        <div className="bidirectional-badge">
          <Sparkles size={14} className="sparkle-icon" />
          <span>Natural Human Signer: English Text → Expressive Indian Sign Language (ISL)</span>
        </div>
        <div className="vocab-count-indicator">
          <BookOpen size={13} />
          <span>60+ Conversational ISL Phrases & Signs + 26 Fingerspelling Alphabet</span>
        </div>
      </div>

      {/* Main 2-Column Split Layout */}
      <div className="text-to-sign-grid">
        {/* Left Column: Interactive Lifelike Human Sign Language Avatar Viewport */}
        <section className="avatar-viewport-card" aria-label="ISL Human Sign Language Avatar">
          <div className="avatar-viewport-header">
            <div className="avatar-status-pill">
              <span className="avatar-live-dot" />
              <span>Ananya · Human ISL Interpreter</span>
            </div>

            <div className="avatar-tools" style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <button
                type="button"
                className="perspective-toggle-btn"
                onClick={() => setViewMode((m) => (m === 'front' ? 'first_person' : 'front'))}
                title={viewMode === 'front' ? 'Switch to Signer First-Person POV' : 'Switch to Front Audience View'}
              >
                <Layers size={12} className="text-cyan" />
                <span>{viewMode === 'front' ? 'Front Audience' : 'First-Person POV'}</span>
              </button>

              <button
                type="button"
                className={`lens-toggle-btn ${showMacroLens ? 'active' : ''}`}
                onClick={() => setShowMacroLens((s) => !s)}
                title="Toggle Macro Handshape Zoom Lens"
              >
                <ZoomIn size={12} />
                <span>Macro Lens</span>
              </button>

              <button
                className="overlay-icon-btn"
                onClick={toggleFullscreen}
                title={isFullscreen ? 'Exit Fullscreen' : 'Fullscreen Avatar'}
              >
                {isFullscreen ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
              </button>
            </div>
          </div>

          {/* Lifelike Human Interpreter Canvas Area */}
          <div className="avatar-canvas-wrap" style={{ position: 'relative', width: '100%', minHeight: '480px' }}>
            <HumanSignAvatar
              currentSign={activeToken}
              isTwoHanded={activeSignData.isTwoHanded}
              viewMode={viewMode}
              showMacroLens={showMacroLens}
              onToggleViewMode={() => setViewMode((m) => (m === 'front' ? 'first_person' : 'front'))}
              onToggleMacroLens={() => setShowMacroLens((s) => !s)}
            />

            {/* Persistent Subtitle Dock for Gesture Explanation */}
            <div className="avatar-sign-subtitle-dock">
              <div className="avatar-subtitle-panel">
                <span className="subtitle-category-label">AUTHENTIC ISL GESTURE</span>
                <div className="avatar-subtitle-main">
                  <span className="active-sign-token">{activeSignData.label || activeToken}</span>
                  <span className="sign-description-text">{activeSignData.description || 'Articulated natural hand gesture with facial non-manual marker.'}</span>
                </div>
              </div>
            </div>
          </div>

          {/* Avatar Playback Controls Bar */}
          <div className="avatar-playback-bar">
            <div className="playback-buttons-left">
              <button
                type="button"
                className="playback-btn primary"
                onClick={() => setIsPlaying(!isPlaying)}
                title={isPlaying ? 'Pause signing sequence' : 'Play signing sequence'}
                aria-label={isPlaying ? 'Pause' : 'Play'}
              >
                {isPlaying ? <Pause size={15} /> : <Play size={15} />}
                <span>{isPlaying ? 'Pause' : 'Play'}</span>
              </button>

              <button
                type="button"
                className="playback-btn secondary"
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
                onClick={handlePrevSign}
                title="Previous sign"
                aria-label="Previous sign"
              >
                <ChevronLeft size={14} />
              </button>

              <button
                type="button"
                className="playback-btn secondary"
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
            <div className="gloss-progress-indicator">
              <span>Sign {activeTokenIndex + 1} of {Math.max(1, glossTokens.length)}</span>
            </div>
          </div>
        </section>

        {/* Right Column: Google Gemini / ChatGPT Styled Prompt Composer & Grammar Gloss */}
        <aside className="avatar-side-panel" aria-label="English Input and ISL Breakdown">
          {/* ISL Grammar Gloss Breakdown Card */}
          <div className="gloss-breakdown-card">
            <div className="card-header-clean">
              <span className="card-header-title">ISL Grammatical Sequence</span>
              <span className={`grammar-tag ${glossSource === 'ai_neural' ? 'ai-tag' : ''}`}>
                {isGlossLoading ? (
                  'Parsing...'
                ) : glossSource === 'ai_neural' ? (
                  <>
                    <Cpu size={11} style={{ marginRight: '4px', verticalAlign: 'middle' }} />
                    AI SOV Reordering
                  </>
                ) : (
                  'Topic-Comment Syntax'
                )}
              </span>
            </div>

            <div className="gloss-tokens-container">
              {glossTokens.length > 0 ? (
                glossTokens.map((token, idx) => (
                  <button
                    key={`${token}-${idx}`}
                    type="button"
                    className={`gloss-token-pill ${idx === activeTokenIndex ? 'active' : ''}`}
                    onClick={() => {
                      setActiveTokenIndex(idx);
                      setIsPlaying(false);
                    }}
                    title={`Click to inspect gesture for ${token}`}
                  >
                    <span className="token-index">#{idx + 1}</span>
                    <span className="token-text">{token}</span>
                  </button>
                ))
              ) : (
                <span className="gloss-empty-hint">Type English words to generate natural ISL signs...</span>
              )}
            </div>
          </div>

          {/* Quick Suggestion Chips */}
          <div className="quick-chips-card">
            <span className="chips-label">Quick Conversational Prompts:</span>
            <div className="chips-wrap">
              {[
                'Hello! How are you?',
                'Namaste',
                'Thank you very much',
                'I need water and food',
                'Where is the hospital?',
                'Good morning friend',
                'Can you help me please?',
                'Nice to meet you',
                'I love you',
                'What time is it?',
              ].map((phrase) => (
                <button
                  key={phrase}
                  type="button"
                  className="quick-chip-btn"
                  onClick={() => setInputText(phrase)}
                >
                  {phrase}
                </button>
              ))}
            </div>
          </div>

          {/* Fingerspelling Letter Rail */}
          <div className="fingerspelling-rail-card">
            <div className="card-header-clean">
              <span className="card-header-title">ISL Fingerspelling Reference</span>
              <span className="card-sub-hint">Click any letter to sign</span>
            </div>

            <div className="letters-scroll-row">
              {inputText.replace(/[^a-zA-Z]/g, '').split('').map((char, cIdx) => {
                const upper = char.toUpperCase();
                const isActive = glossTokens[activeTokenIndex] === upper;
                return (
                  <button
                    key={`${upper}-${cIdx}`}
                    type="button"
                    className={`letter-rail-box ${isActive ? 'active-letter' : ''}`}
                    onClick={() => {
                      const foundIdx = glossTokens.indexOf(upper);
                      if (foundIdx !== -1) {
                        setActiveTokenIndex(foundIdx);
                        setIsPlaying(false);
                      }
                    }}
                  >
                    <span className="rail-char">{upper}</span>
                    <span className="rail-sign-type">ISL</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Gemini / ChatGPT Style Prompt Composer Box */}
          <div className="gemini-composer-container">
            <div className="composer-inner-box">
              <textarea
                value={inputText}
                onChange={(e) => setInputText(e.target.value)}
                placeholder="Type English words or sentences to translate into lifelike ISL signs..."
                rows={2}
                className="gemini-textarea"
                aria-label="English text input"
              />

              <div className="composer-bottom-bar">
                <div className="composer-left-actions">
                  <button
                    type="button"
                    className={`composer-icon-btn ${isListening ? 'active-listening' : ''}`}
                    onClick={toggleListening}
                    title={isListening ? 'Stop Listening' : 'Voice Input (Speak in English)'}
                    aria-label="Voice input"
                  >
                    {isListening ? <MicOff size={16} /> : <Mic size={16} />}
                  </button>

                  {onSpeak && (
                    <button
                      type="button"
                      className={`composer-icon-btn ${isSpeaking ? 'active-speaking' : ''}`}
                      onClick={() => onSpeak(inputText)}
                      title="Speak English Text"
                      aria-label="Speak text"
                      disabled={!inputText.trim()}
                    >
                      <Volume2 size={16} />
                    </button>
                  )}
                </div>

                <div className="composer-right-actions">
                  {inputText && (
                    <button
                      type="button"
                      className="composer-clear-btn"
                      onClick={() => setInputText('')}
                    >
                      Clear
                    </button>
                  )}

                  <button
                    type="button"
                    className="composer-send-btn"
                    onClick={() => {
                      setActiveTokenIndex(0);
                      setIsPlaying(true);
                    }}
                    title="Translate to ISL Signs"
                    aria-label="Translate"
                  >
                    <Send size={14} />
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
