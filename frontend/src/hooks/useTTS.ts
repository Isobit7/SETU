import { useState, useEffect, useCallback, useRef } from 'react';
import type { FacialIntentType, TTSState, TTSControls } from '../types';
import { ApiService } from '../services/apiService';

export interface SupportedLanguage {
  code: string;
  label: string;
  nativeName: string;
}

export interface TTSSpeechItem {
  text: string;
  language: string;
  facialIntent?: FacialIntentType;
  onItemStart?: () => void;
}

export const SUPPORTED_LANGUAGES: SupportedLanguage[] = [
  { code: 'en-IN', label: 'Indian English', nativeName: 'English (India)' },
  { code: 'hi-IN', label: 'Hindi', nativeName: 'हिन्दी' },
  { code: 'ta-IN', label: 'Tamil', nativeName: 'தமிழ்' },
  { code: 'te-IN', label: 'Telugu', nativeName: 'తెలుగు' },
  { code: 'kn-IN', label: 'Kannada', nativeName: 'ಕನ್ನಡ' },
  { code: 'ml-IN', label: 'Malayalam', nativeName: 'മലയാളം' },
];

let sharedAudioElement: HTMLAudioElement | null = null;
let sharedAudioUrl: string | null = null;
let sharedAbortController: AbortController | null = null;
let sharedResolvePlayback: (() => void) | null = null;
let sharedSequenceId = 0;

function stopCurrentPlaybackOnly(): void {
  if (sharedAbortController) {
    sharedAbortController.abort();
    sharedAbortController = null;
  }
  if (sharedAudioElement) {
    try {
      sharedAudioElement.onended = null;
      sharedAudioElement.onerror = null;
      sharedAudioElement.pause();
      sharedAudioElement.src = '';
    } catch {
      // Ignore cleanup failures in headless environments
    }
    sharedAudioElement = null;
  }
  if (sharedAudioUrl) {
    try {
      URL.revokeObjectURL(sharedAudioUrl);
    } catch {
      // Ignore revoke errors
    }
    sharedAudioUrl = null;
  }
  if (sharedResolvePlayback) {
    const finish = sharedResolvePlayback;
    sharedResolvePlayback = null;
    finish();
  }
}

export function stopSharedTTSAudio(): void {
  sharedSequenceId += 1;
  stopCurrentPlaybackOnly();
}

export function hasNativeVoiceForLanguage(
  voices: SpeechSynthesisVoice[],
  targetLang: string = 'en-IN'
): boolean {
  if (!voices || voices.length === 0) return false;
  const targetPrefix = targetLang.split(/[-_]/)[0].toLowerCase();
  return voices.some((v) => v.lang.replace('_', '-').toLowerCase().startsWith(targetPrefix));
}

export function getTTSProsody(facialIntent?: FacialIntentType): { pitch: number; rate: number } {
  const prosodyMap: Record<FacialIntentType, { pitch: number; rate: number }> = {
    neutral: { pitch: 1.0, rate: 1.0 },
    question_surprise: { pitch: 1.16, rate: 1.02 },
    happy_polite: { pitch: 1.08, rate: 0.98 },
    angry_negation: { pitch: 0.88, rate: 0.95 },
    distress_pain: { pitch: 1.12, rate: 1.16 },
    sad_unwell: { pitch: 0.90, rate: 0.88 },
  };
  return prosodyMap[facialIntent || 'neutral'] ?? prosodyMap.neutral;
}

async function playSingleTTSItem(
  text: string,
  langToUse: string,
  facialIntent: FacialIntentType | undefined,
  callbacks: { onStart?: () => void; onEnd?: () => void },
  voices: SpeechSynthesisVoice[] | undefined,
  resetSequence: boolean
): Promise<void> {
  const cleanText = text.trim();
  if (!cleanText || typeof window === 'undefined') {
    callbacks.onEnd?.();
    return;
  }

  if (resetSequence) {
    stopSharedTTSAudio();
  } else {
    stopCurrentPlaybackOnly();
  }
  if ('speechSynthesis' in window) {
    try {
      window.speechSynthesis.cancel();
    } catch {
      // Ignore cancel errors
    }
  }

  const knownVoices = voices ?? ('speechSynthesis' in window ? window.speechSynthesis.getVoices() : []);

  // Prefer backend Neural Edge-TTS across all 6 languages (en/hi/ta/te/kn/ml), with browser WebSpeech fallback
  if (typeof fetch === 'function') {
    const controller = new AbortController();
    sharedAbortController = controller;
    try {
      callbacks.onStart?.();
      const resp = await fetch(`${ApiService.getBaseUrl()}/api/v1/nlp/tts`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: cleanText,
          language: langToUse,
          facial_intent: facialIntent || 'neutral',
        }),
        signal: controller.signal,
      });
      if (resp.ok) {
        const blob = await resp.blob();
        if (!controller.signal.aborted && blob.size > 0) {
          const url = URL.createObjectURL(blob);
          const audio = new Audio(url);
          sharedAudioUrl = url;
          sharedAudioElement = audio;
          await new Promise<void>((resolve) => {
            sharedResolvePlayback = resolve;
            const cleanup = () => {
              if (sharedResolvePlayback === resolve) {
                sharedResolvePlayback = null;
              }
              stopCurrentPlaybackOnly();
              resolve();
            };
            audio.onended = cleanup;
            audio.onerror = cleanup;
            audio.play().catch(cleanup);
          });
          callbacks.onEnd?.();
          return;
        }
      }
      if (controller.signal.aborted) {
        callbacks.onEnd?.();
        return;
      }
    } catch (err) {
      if ((err as Error)?.name === 'AbortError') {
        callbacks.onEnd?.();
        return;
      }
      // Fall through to browser Web Speech if offline/unreachable
    }
  }

  if (!('speechSynthesis' in window)) {
    callbacks.onEnd?.();
    return;
  }

  await new Promise<void>((resolve) => {
    sharedResolvePlayback = resolve;
    const finish = () => {
      if (sharedResolvePlayback === resolve) {
        sharedResolvePlayback = null;
      }
      callbacks.onEnd?.();
      resolve();
    };

    const utterance = new SpeechSynthesisUtterance(cleanText);
    const prosody = getTTSProsody(facialIntent);
    utterance.pitch = prosody.pitch;
    utterance.rate = prosody.rate;

    const voiceToUse = selectBestVoice(knownVoices, langToUse);
    if (voiceToUse) {
      utterance.voice = voiceToUse;
      utterance.lang = voiceToUse.lang;
    } else {
      utterance.lang = langToUse;
    }

    utterance.onstart = () => callbacks.onStart?.();
    utterance.onend = finish;
    utterance.onerror = (e) => {
      if (e.error !== 'interrupted' && e.error !== 'canceled') {
        console.warn('SpeechSynthesis error:', e.error);
      }
      finish();
    };
    try {
      window.speechSynthesis.speak(utterance);
    } catch {
      finish();
    }
  });
}

export async function speakViaNeuralTTSOrBrowser(
  text: string,
  langToUse: string,
  facialIntent: FacialIntentType | undefined,
  callbacks: { onStart?: () => void; onEnd?: () => void },
  voices?: SpeechSynthesisVoice[]
): Promise<void> {
  return playSingleTTSItem(text, langToUse, facialIntent, callbacks, voices, true);
}

export async function speakSequenceViaNeuralTTSOrBrowser(
  items: TTSSpeechItem[],
  callbacks: { onStart?: () => void; onEnd?: () => void } = {},
  voices?: SpeechSynthesisVoice[]
): Promise<void> {
  const validItems = items.filter((item) => item.text.trim().length > 0);
  if (validItems.length === 0 || typeof window === 'undefined') return;

  stopSharedTTSAudio();
  if ('speechSynthesis' in window) {
    try {
      window.speechSynthesis.cancel();
    } catch {
      // Ignore cancel errors
    }
  }

  const seqId = sharedSequenceId;
  callbacks.onStart?.();
  try {
    for (const item of validItems) {
      if (seqId !== sharedSequenceId) break;
      item.onItemStart?.();
      await playSingleTTSItem(item.text, item.language, item.facialIntent, {}, voices, false);
    }
  } finally {
    callbacks.onEnd?.();
  }
}

/**
 * Helper to select the most appropriate regional voice.
 * Prioritizes: requested target language (e.g. hi-IN, ta-IN, te-IN, kn-IN, en-IN), then prefix match, then English fallback.
 */
export function selectBestVoice(
  voices: SpeechSynthesisVoice[],
  targetLang: string = 'en-IN'
): SpeechSynthesisVoice | null {
  if (!voices || voices.length === 0) return null;

  const targetPrefix = targetLang.split('-')[0].toLowerCase();

  // 1. Exact language match
  const exact = voices.find(
    (v) => v.lang.replace('_', '-').toLowerCase() === targetLang.toLowerCase()
  );
  if (exact) return exact;

  // 2. Prefix match (e.g. hi, ta, te, kn, en)
  const prefixMatch = voices.find((v) =>
    v.lang.toLowerCase().startsWith(targetPrefix)
  );
  if (prefixMatch) return prefixMatch;

  // 3. Fallback to Indian English
  const inVoice = voices.find(
    (v) => v.lang === 'en-IN' || v.lang.replace('_', '-').toLowerCase() === 'en-in'
  );
  if (inVoice) return inVoice;

  // 4. Any English
  const anyEn = voices.find((v) => v.lang.toLowerCase().startsWith('en'));
  if (anyEn) return anyEn;

  return voices[0] || null;
}

export interface UseTTSReturn extends TTSState, TTSControls {
  targetLanguage: string;
  setTargetLanguage: (lang: string) => void;
  setAutoSpeakEnabled: React.Dispatch<React.SetStateAction<boolean>>;
}

/**
 * Custom hook for browser-native Text-to-Speech (TTS) integration using window.speechSynthesis
 * with full multi-lingual regional Indian language voice synthesis support.
 */
export function useTTS(): UseTTSReturn {
  const [isSpeaking, setIsSpeaking] = useState<boolean>(false);
  const [availableVoices, setAvailableVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [selectedVoice, setSelectedVoice] = useState<SpeechSynthesisVoice | null>(null);
  const [targetLanguage, setTargetLanguageState] = useState<string>(() => {
    if (typeof window === 'undefined') return 'en-IN';
    try {
      return localStorage.getItem('setu_tts_lang') || 'en-IN';
    } catch {
      return 'en-IN';
    }
  });

  // Initialize autoSpeakEnabled from localStorage, defaulting to true
  const [autoSpeakEnabled, setAutoSpeakEnabled] = useState<boolean>(() => {
    if (typeof window === 'undefined') return true;
    try {
      const saved = localStorage.getItem('setu_auto_speak');
      if (saved !== null) {
        return saved === 'true';
      }
    } catch {
      // localStorage may fail in restricted sandboxes
    }
    return true;
  });

  const selectedVoiceRef = useRef<SpeechSynthesisVoice | null>(selectedVoice);
  const availableVoicesRef = useRef<SpeechSynthesisVoice[]>(availableVoices);

  useEffect(() => {
    selectedVoiceRef.current = selectedVoice;
  }, [selectedVoice]);

  useEffect(() => {
    availableVoicesRef.current = availableVoices;
  }, [availableVoices]);

  // Load and listen for system voices
  useEffect(() => {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;

    const updateVoices = () => {
      const voices = window.speechSynthesis.getVoices();
      if (voices && voices.length > 0) {
        setAvailableVoices(voices);
        setSelectedVoice((current) => current || selectBestVoice(voices, targetLanguage));
      }
    };

    updateVoices();

    if (window.speechSynthesis.onvoiceschanged !== undefined) {
      window.speechSynthesis.onvoiceschanged = updateVoices;
    }

    return () => {
      stopSharedTTSAudio();
      if ('speechSynthesis' in window) {
        window.speechSynthesis.cancel();
        if (window.speechSynthesis.onvoiceschanged !== undefined) {
          window.speechSynthesis.onvoiceschanged = null;
        }
      }
    };
  }, [targetLanguage]);

  const setTargetLanguage = useCallback((lang: string) => {
    setTargetLanguageState(lang);
    try {
      localStorage.setItem('setu_tts_lang', lang);
    } catch (e) {
      console.warn('Could not save TTS language:', e);
    }
    const best = selectBestVoice(availableVoicesRef.current, lang);
    if (best) {
      setSelectedVoice(best);
    }
  }, []);

  // Stop active speech
  const stop = useCallback(() => {
    stopSharedTTSAudio();
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      try {
        window.speechSynthesis.cancel();
      } catch (err) {
        console.warn('Speech cancel error:', err);
      }
    }
    setIsSpeaking(false);
  }, []);

  // Speak specified text string with regional voice (browser native or backend neural TTS fallback)
  const speak = useCallback(
    (text: string, language?: string, facialIntent?: FacialIntentType) => {
      if (!text || !text.trim() || typeof window === 'undefined') {
        return;
      }
      const langToUse = language || targetLanguage;
      const voices = availableVoicesRef.current.length > 0 ? availableVoicesRef.current : undefined;
      const preferred = selectedVoiceRef.current;
      const targetPrefix = langToUse.split(/[-_]/)[0].toLowerCase();
      const customVoices =
        preferred && preferred.lang.replace('_', '-').toLowerCase().startsWith(targetPrefix) && voices
          ? [preferred, ...voices.filter((v) => v !== preferred)]
          : voices;

      void speakViaNeuralTTSOrBrowser(
        text,
        langToUse,
        facialIntent,
        {
          onStart: () => setIsSpeaking(true),
          onEnd: () => setIsSpeaking(false),
        },
        customVoices
      ).catch((err) => {
        console.error('Failed to execute speak utterance:', err);
        setIsSpeaking(false);
      });
    },
    [targetLanguage]
  );

  // Toggle autoSpeakEnabled with persistent localStorage
  const toggleAutoSpeak = useCallback(() => {
    setAutoSpeakEnabled((prev) => {
      const next = !prev;
      try {
        localStorage.setItem('setu_auto_speak', String(next));
      } catch (e) {
        console.warn('Could not save auto-speak preference to localStorage:', e);
      }
      return next;
    });
  }, []);

  return {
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
    setAutoSpeakEnabled,
  };
}

