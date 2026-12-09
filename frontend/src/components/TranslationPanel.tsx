import React, { useState, useRef, useEffect } from 'react';
import {
  Copy,
  Volume2,
  VolumeX,
  Trash2,
  Check,
  Delete,
  Languages,
} from 'lucide-react';
import type {
  DomainType,
  FacialIntentType,
  FacialMeaningMode,
  RecognitionPayload,
} from '../types';
import { ConceptPictogram } from './ConceptPictogram';
import { ApiService } from '../services/apiService';
import {
  speakSequenceViaNeuralTTSOrBrowser,
  speakViaNeuralTTSOrBrowser,
  stopSharedTTSAudio,
} from '../hooks/useTTS';

interface IndicLangTab {
  key: string;
  label: string;
  native: string;
  code: string;
}

const INDIC_TABS: IndicLangTab[] = [
  { key: 'en', label: 'English', native: 'English', code: 'en-IN' },
  { key: 'hi', label: 'Hindi', native: 'हिन्दी', code: 'hi-IN' },
  { key: 'ta', label: 'Tamil', native: 'தமிழ்', code: 'ta-IN' },
  { key: 'te', label: 'Telugu', native: 'తెలుగు', code: 'te-IN' },
  { key: 'kn', label: 'Kannada', native: 'ಕನ್ನಡ', code: 'kn-IN' },
  { key: 'ml', label: 'Malayalam', native: 'മലയാളം', code: 'ml-IN' },
];

interface TranslationPanelProps {
  currentResult: RecognitionPayload | null;
  onClearCurrent: () => void;
  onOpenHistory?: () => void;
  historyCount: number;
  sentence?: string;
  translatedText?: string;
  onClearSentence?: () => void;
  onBackspaceSentence?: () => void;
  onAddSpaceSentence?: () => void;
  onSpeakSentence?: (text: string, lang?: string, facialIntent?: FacialIntentType) => void;
  isSpeaking?: boolean;
  onSpeak?: (text: string, lang?: string, facialIntent?: FacialIntentType) => void;
  onStopSpeak?: () => void;
  onAcceptPrediction?: (phrase: string) => void;
  activeDomain?: DomainType;
  onSetDomain?: (domain: DomainType) => void;
  facialMeaningMode?: FacialMeaningMode;
  onSetFacialMeaningMode?: (mode: FacialMeaningMode) => void;
  onOverrideFacialIntent?: (intent: FacialIntentType | 'auto') => void;
  targetLanguage?: string;
  onTargetLanguageChange?: (langCode: string) => void;
  onActiveSpeechStateChange?: (meta: { text: string; langCode: string; facialIntent: FacialIntentType }) => void;
}

const DEFAULT_DOMAIN_CARDS: Record<DomainType, string[]> = {
  general: [],
  healthcare: ['DOCTOR', 'PAIN', 'MEDICINE', 'EMERGENCY', 'WATER'],
  banking: ['BANK', 'ACCOUNT', 'MONEY', 'DEPOSIT', 'SIGNATURE'],
};

export const TranslationPanel: React.FC<TranslationPanelProps> = ({
  currentResult,
  onClearCurrent,
  historyCount: _historyCount = 0,
  sentence = '',
  translatedText = '',
  onClearSentence,
  onBackspaceSentence,
  onSpeakSentence,
  isSpeaking: propIsSpeaking,
  onSpeak,
  onStopSpeak,
  onAcceptPrediction,
  activeDomain = 'general',
  onSetDomain: _onSetDomain,
  facialMeaningMode = 'auto',
  onSetFacialMeaningMode: _onSetFacialMeaningMode,
  onOverrideFacialIntent: _onOverrideFacialIntent,
  targetLanguage,
  onTargetLanguageChange,
  onActiveSpeechStateChange,
}) => {
  const [copied, setCopied] = useState<boolean>(false);
  const [localIsSpeaking, setLocalIsSpeaking] = useState<boolean>(false);
  const [isSpeakingAll, setIsSpeakingAll] = useState<boolean>(false);
  const [selectedLang, setSelectedLang] = useState<string>(() => {
    const key = (targetLanguage || 'en-IN').split('-')[0].toLowerCase();
    return INDIC_TABS.some((t) => t.key === key) ? key : 'en';
  });
  const [apiTranslations, setApiTranslations] = useState<Record<string, string>>({});

  useEffect(() => {
    if (!targetLanguage) return;
    const key = targetLanguage.split('-')[0].toLowerCase();
    if (INDIC_TABS.some((t) => t.key === key)) {
      setSelectedLang(key);
    }
  }, [targetLanguage]);

  const lastFetchedSentenceRef = useRef<string>('');

  const speaking = propIsSpeaking !== undefined ? Boolean(propIsSpeaking || isSpeakingAll) : Boolean(localIsSpeaking || isSpeakingAll);

  const isKnown = currentResult?.is_known_sign || false;
  const label = currentResult?.label || 'no_sign';

  const displayText = isKnown && label !== 'Awaiting Sign Input' && label !== 'no_sign'
    ? currentResult?.display_name || (
      (currentResult?.active_model === 'realsign' || currentResult?.active_model === 'unified') && label.length === 1
        ? (/^\d$/.test(label) ? `NUMBER ${label}` : `LETTER ${label.toUpperCase()}`)
        : label.toUpperCase()
    )
    : null;

  // Active sentence buffer (prefers server accumulator stream, falls back to local prop)
  const activeSentence = (currentResult?.sentence_buffer !== undefined && currentResult.sentence_buffer !== '')
    ? currentResult.sentence_buffer
    : sentence;

  // English grammar translation produced by ISLGlossParser
  const activeTranslation = translatedText || currentResult?.translated_text || '';

  const activeApiTranslations = activeSentence.trim() ? apiTranslations : {};
  const activeFacialMode: FacialMeaningMode = currentResult?.facial_meaning_mode || facialMeaningMode || 'auto';
  const activeFacialIntent: FacialIntentType =
    activeFacialMode === 'literal' ? 'neutral' : currentResult?.facial_intent || 'neutral';

  const wsSentenceMatches = (currentResult?.sentence_buffer || '').trim() === activeSentence.trim();

  // Get translation text for any specified language tab
  const hasWsTranslationsForIntent = Boolean(
    currentResult?.translations &&
    Object.keys(currentResult.translations).length > 1 &&
    currentResult?.inference_mode !== 'edge_onnx' &&
    wsSentenceMatches &&
    Boolean(currentResult?.translated_text?.trim()) &&
    (currentResult?.facial_intent || 'neutral') === activeFacialIntent
  );

  const getTranslationForLang = (langKey: string): string => {
    if (langKey === 'en') {
      return hasWsTranslationsForIntent
        ? activeTranslation || currentResult?.translations?.en || activeApiTranslations.en || ''
        : activeApiTranslations.en || (wsSentenceMatches ? activeTranslation : '') || '';
    }
    return hasWsTranslationsForIntent
      ? currentResult?.translations?.[langKey] ||
      currentResult?.translated_indic?.[langKey] ||
      activeApiTranslations[langKey] ||
      ''
      : activeApiTranslations[langKey] ||
      (wsSentenceMatches ? currentResult?.translations?.[langKey] || currentResult?.translated_indic?.[langKey] : '') ||
      '';
  };

  const currentTranslationText = getTranslationForLang(selectedLang);
  const currentTab = INDIC_TABS.find((t) => t.key === selectedLang) || INDIC_TABS[0];
  const hasLocalizedTabText = Boolean(currentTranslationText.trim());
  const speechLangForActiveText = hasLocalizedTabText ? currentTab.code : 'en-IN';
  const activeSpeechText = (
    currentTranslationText.trim() ||
    activeTranslation.trim() ||
    activeSentence.trim() ||
    displayText ||
    ''
  ).trim();

  useEffect(() => {
    onActiveSpeechStateChange?.({
      text: activeSpeechText,
      langCode: speechLangForActiveText,
      facialIntent: activeFacialIntent,
    });
  }, [activeSpeechText, speechLangForActiveText, activeFacialIntent, onActiveSpeechStateChange]);

  // Active HTTP translation fallback when sentence or facial intent changes in Edge/offline state
  useEffect(() => {
    const raw = activeSentence.trim();
    if (!raw) {
      lastFetchedSentenceRef.current = '';
      return;
    }
    const fetchKey = `${raw}::${activeFacialIntent}`;
    const hasWsTranslations = Boolean(
      currentResult?.translations &&
      Object.keys(currentResult.translations).length > 1 &&
      currentResult?.inference_mode !== 'edge_onnx' &&
      (currentResult?.sentence_buffer || '').trim() === raw &&
      Boolean(currentResult?.translated_text?.trim())
    );
    if (hasWsTranslations && (currentResult?.facial_intent || 'neutral') === activeFacialIntent) {
      return;
    }
    if (fetchKey === lastFetchedSentenceRef.current) return;
    lastFetchedSentenceRef.current = fetchKey;

    const controller = new AbortController();
    fetch(`${ApiService.getBaseUrl()}/api/v1/nlp/translate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: raw, facial_intent: activeFacialIntent }),
      signal: controller.signal,
    })
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data?.translations) {
          setApiTranslations(data.translations);
        }
      })
      .catch((err) => {
        if (err.name !== 'AbortError') {
          console.warn('Translation fetch notice:', err);
        }
      });

    return () => controller.abort();
  }, [
    activeSentence,
    activeFacialIntent,
    currentResult?.sentence_buffer,
    currentResult?.translated_text,
    currentResult?.translations,
    currentResult?.facial_intent,
    currentResult?.inference_mode,
  ]);

  const stopSpeakingPlayback = () => {
    setIsSpeakingAll(false);
    if (onStopSpeak) {
      onStopSpeak();
    } else {
      stopSharedTTSAudio();
      if ('speechSynthesis' in window) {
        window.speechSynthesis.cancel();
      }
      setLocalIsSpeaking(false);
    }
  };

  // Unified Text-to-Speech (speaks regional translation or English translation or buffer)
  const handleSpeak = () => {
    if (!activeSpeechText) return;

    if (speaking) {
      stopSpeakingPlayback();
      return;
    }

    if (onSpeak) {
      onSpeak(activeSpeechText, speechLangForActiveText, activeFacialIntent);
      return;
    }

    if (onSpeakSentence) {
      onSpeakSentence(activeSpeechText, speechLangForActiveText, activeFacialIntent);
      return;
    }

    void speakViaNeuralTTSOrBrowser(activeSpeechText, speechLangForActiveText, activeFacialIntent, {
      onStart: () => setLocalIsSpeaking(true),
      onEnd: () => setLocalIsSpeaking(false),
    });
  };

  // Speak translated sentence aloud across ALL 6 languages (English -> Hindi -> Tamil -> Telugu -> Kannada -> Malayalam)
  const handleSpeakAllLanguages = async () => {
    if (!hasSentenceContent) return;
    if (speaking) {
      stopSpeakingPlayback();
      return;
    }

    const resolvedByKey: Record<string, string> = {};
    for (const tab of INDIC_TABS) {
      resolvedByKey[tab.key] = getTranslationForLang(tab.key).trim();
    }

    const rawSource = (activeSentence.trim() || activeTranslation.trim()).trim();
    const missingRegional = INDIC_TABS.some((tab) => !resolvedByKey[tab.key]);
    if (missingRegional && rawSource) {
      try {
        const resp = await fetch(`${ApiService.getBaseUrl()}/api/v1/nlp/translate`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: rawSource, facial_intent: activeFacialIntent }),
        });
        if (resp.ok) {
          const data = await resp.json();
          if (data?.translations) {
            setApiTranslations(data.translations);
            for (const tab of INDIC_TABS) {
              const fetched = String(data.translations[tab.key] || '').trim();
              if (fetched) resolvedByKey[tab.key] = fetched;
            }
          }
        }
      } catch {
        // Proceed with already-available translations
      }
    }

    const items = INDIC_TABS.map((tab) => ({
      text: (resolvedByKey[tab.key] || (tab.key === 'en' ? rawSource : '')).trim(),
      language: tab.code,
      facialIntent: activeFacialIntent,
      onItemStart: () => setSelectedLang(tab.key),
    })).filter((item) => item.text.length > 0);

    if (items.length === 0) return;
    await speakSequenceViaNeuralTTSOrBrowser(items, {
      onStart: () => setIsSpeakingAll(true),
      onEnd: () => setIsSpeakingAll(false),
    });
  };

  // Unified Clipboard copy
  const handleCopy = async () => {
    const displayed = currentTranslationText.trim() || activeTranslation.trim();
    const textToCopy = displayed
      ? (activeSentence.trim() ? `${displayed} (${activeSentence.trim()})` : displayed)
      : (activeSentence.trim() || displayText || '');
    if (!textToCopy) return;
    try {
      await navigator.clipboard.writeText(textToCopy);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch (err) {
      console.error('Failed to copy text:', err);
    }
  };

  // Unified Clear All: clears sentence builder and active live sign
  const handleClear = () => {
    if (onClearSentence) onClearSentence();
    if (onClearCurrent) onClearCurrent();
    stopSpeakingPlayback();
  };

  // Word and character stats
  const wordCount = activeSentence.trim() ? activeSentence.trim().split(/\s+/).filter(Boolean).length : 0;
  const charCount = activeSentence.length;
  const hasSentenceContent = Boolean(activeTranslation.trim() || activeSentence.trim() || currentTranslationText.trim());
  const hasTextToOperate = Boolean(hasSentenceContent || displayText);

  return (
    <div className="unified-translation-container">
      {/* SINGLE UNIFIED TRANSLATION CARD */}
      <div className="unified-card" id="unified-translation-card">
        {/* 1. Indic Multilingual Translation Bar */}
        <div className="indic-multilingual-section">
          <div className="indic-lang-tabs-bar" role="tablist" aria-label="Indic Regional Language Selection">
            {INDIC_TABS.map((tab) => {
              const hasContent = Boolean(getTranslationForLang(tab.key).trim());
              const isSelected = selectedLang === tab.key;
              return (
                <button
                  key={tab.key}
                  role="tab"
                  type="button"
                  aria-selected={isSelected}
                  className={`indic-tab-pill ${isSelected ? 'active' : ''} ${hasContent ? 'has-content' : ''}`}
                  onClick={() => {
                    if (tab.key !== selectedLang && speaking) {
                      stopSpeakingPlayback();
                    }
                    setSelectedLang(tab.key);
                    onTargetLanguageChange?.(tab.code);
                  }}
                  title={`Switch to ${tab.label} (${tab.native})`}
                >
                  <span className="indic-tab-native">{tab.native}</span>
                  {tab.label !== tab.native && <span className="indic-tab-label">{tab.label}</span>}
                  {hasContent && <span className="indic-tab-indicator" />}
                </button>
              );
            })}
          </div>

          {/* Active Language Translation Box */}
          <div className="english-translation-section">
            <div className="translation-section-header">
              <div className="translation-header-left">
                <span className="translation-section-badge">
                  {currentTab.native === currentTab.label
                    ? currentTab.label
                    : `${currentTab.native} (${currentTab.label})`}
                </span>
              </div>
              <div className="translation-header-right">
                {speaking && (
                  <div className="tts-live-waveform-indicator" aria-label="Audio speaking">
                    <span className="soundwave-bar bar-1" />
                    <span className="soundwave-bar bar-2" />
                    <span className="soundwave-bar bar-3" />
                    <span className="soundwave-bar bar-4" />
                    <span className="waveform-label">{currentTab.label}</span>
                  </div>
                )}
              </div>
            </div>

            <div className="english-translation-box" aria-live="polite" aria-atomic="true">
              {currentTranslationText ? (
                <p className="english-translation-text">"{currentTranslationText}"</p>
              ) : activeTranslation ? (
                <div className="indic-translation-fallback">
                  <p className="english-translation-text fallback-en">"{activeTranslation}"</p>
                  {selectedLang !== 'en' && (
                    <span className="indic-pending-notice">
                      (Synthesizing {currentTab.label} translation...)
                    </span>
                  )}
                </div>
              ) : (
                <p className="english-translation-placeholder">
                  Position your hands in camera view to begin signing. Words will automatically assemble with real-time Indic grammar translation.
                </p>
              )}
            </div>
          </div>
        </div>

        {/* 2. Sentence Builder Text Area */}
        <div className="sentence-integrated-section">
          <div className="sentence-section-header">
            <span className="sentence-section-label">Sentence Buffer</span>
            <div className="sentence-header-right">
              <div className="sentence-stats-mini">
                <span>{wordCount} {wordCount === 1 ? 'word' : 'words'}</span>
                <span className="stats-dot">·</span>
                <span>{charCount} chars</span>
              </div>
            </div>
          </div>

          <div
            className="sentence-integrated-box"
            tabIndex={0}
            role="textbox"
            aria-label="Accumulated sentence text"
            aria-multiline="true"
          >
            {activeSentence && activeSentence.length > 0 ? (
              <div className="sentence-content-wrap">
                <span className="sentence-text-string">{activeSentence}</span>
                <span className="sentence-cursor" aria-hidden="true">|</span>
              </div>
            ) : (
              <div className="sentence-calm-empty-state" aria-live="polite">
                <p className="sentence-calm-placeholder">
                  Signed letters and words will assemble here...
                  <span className="sentence-cursor" aria-hidden="true">|</span>
                </p>
                <span className="sentence-shortcut-hint">
                  Press <kbd className="hint-kbd">Space</kbd> for word break · <kbd className="hint-kbd">⌫</kbd> to delete · <kbd className="hint-kbd">S</kbd> to speak
                </span>
              </div>
            )}
          </div>

          {activeDomain !== 'general' &&
            Boolean(currentResult?.domain_suggestions?.length || DEFAULT_DOMAIN_CARDS[activeDomain].length) && (
              <div className="suggestions-quick-bar">
                {(currentResult?.domain_suggestions?.length
                  ? currentResult.domain_suggestions
                  : DEFAULT_DOMAIN_CARDS[activeDomain]
                ).map((token) => (
                  <button
                    key={`dom-${token}`}
                    type="button"
                    className="suggestion-chip-btn domain-chip"
                    onClick={() => onAcceptPrediction?.(token)}
                    title={`Insert ${activeDomain} quick phrase: ${token}`}
                  >
                    <ConceptPictogram concept={token} size={13} />
                    <span>{token.replace(/_/g, ' ')}</span>
                  </button>
                ))}
              </div>
            )}
        </div>

        {/* 3. Action Toolbar: Grouped into Output Actions (Left) and Buffer Editing (Right) */}
        <div className="unified-actions-row" role="toolbar" aria-label="Translation Actions">
          {/* Subgroup 1: Audio & Export Operations */}
          <div className="actions-subgroup-output">
            {/* Speak (Regional Sync) */}
            <button
              className={`action-btn speak-action-btn ${speaking ? 'active-speaking' : ''}`}
              disabled={!hasSentenceContent}
              onClick={handleSpeak}
              title={speaking ? 'Stop audio playback [S]' : `Speak ${currentTab.label} audio (TTS) [S]`}
              aria-label={speaking ? 'Stop speech' : `Speak ${currentTab.label} audio`}
            >
              {speaking ? (
                <>
                  <div className="soundwave-bars" aria-hidden="true">
                    <span className="soundwave-bar" />
                    <span className="soundwave-bar" />
                    <span className="soundwave-bar" />
                    <span className="soundwave-bar" />
                  </div>
                  <VolumeX size={14} />
                  <span>Stop</span>
                </>
              ) : (
                <>
                  <Volume2 size={14} />
                  <span>Speak</span>
                </>
              )}
              <kbd className="action-kbd-badge">S</kbd>
            </button>

            {/* Speak All 6 Languages Sequentially */}
            <button
              type="button"
              className={`action-btn speak-all-action-btn ${isSpeakingAll ? 'active-speaking' : ''}`}
              disabled={!hasSentenceContent}
              onClick={handleSpeakAllLanguages}
              title={isSpeakingAll ? 'Stop speaking all languages' : 'Speak aloud across all 6 languages (English, Hindi, Tamil, Telugu, Kannada, Malayalam)'}
              aria-label={isSpeakingAll ? 'Stop speaking all languages' : 'Speak all 6 languages aloud'}
            >
              <Languages size={14} />
              <span>{isSpeakingAll ? 'Stop' : 'All 6'}</span>
            </button>

            {/* Copy */}
            <button
              className={`action-btn copy-action-btn ${copied ? 'copy-success' : ''}`}
              disabled={!hasTextToOperate}
              onClick={handleCopy}
              title="Copy translation to clipboard [C]"
              aria-label="Copy text"
            >
              {copied ? <Check size={14} className="text-success" /> : <Copy size={14} />}
              <span>{copied ? 'Copied!' : 'Copy'}</span>
              <kbd className="action-kbd-badge">C</kbd>
            </button>
          </div>

          {/* Subgroup 2: Buffer Editing Actions */}
          <div className="actions-subgroup-edit">
            {/* Backspace */}
            <button
              className="action-btn backspace-action-btn"
              disabled={!activeSentence}
              onClick={onBackspaceSentence}
              title="Delete last letter or word [Backspace]"
              aria-label="Backspace last character"
            >
              <Delete size={14} />
              <span>Back</span>
              <kbd className="action-kbd-badge">⌫</kbd>
            </button>

            {/* Clear */}
            <button
              className="action-btn clear-action-btn"
              disabled={!hasTextToOperate}
              onClick={handleClear}
              title="Clear all text from buffer"
              aria-label="Clear all text"
            >
              <Trash2 size={14} />
              <span>Clear</span>
              <kbd className="action-kbd-badge">Del</kbd>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
