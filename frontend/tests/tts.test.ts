import { describe, expect, it, vi, afterEach } from 'vitest';
import {
  SUPPORTED_LANGUAGES,
  hasNativeVoiceForLanguage,
  selectBestVoice,
  speakViaNeuralTTSOrBrowser,
} from '../src/hooks/useTTS';

function makeVoice(name: string, lang: string): SpeechSynthesisVoice {
  return {
    name,
    lang,
    voiceURI: name,
    default: false,
    localService: true,
  } as SpeechSynthesisVoice;
}

describe('Multilingual TTS routing across all 6 SETU languages', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('lists all 6 supported Indian + English languages', () => {
    const codes = SUPPORTED_LANGUAGES.map((l) => l.code);
    expect(codes).toEqual(['en-IN', 'hi-IN', 'ta-IN', 'te-IN', 'kn-IN', 'ml-IN']);
  });

  it('detects native voice availability accurately instead of masking missing Indic voices', () => {
    const windowsDefaultVoices = [
      makeVoice('Microsoft David', 'en-US'),
      makeVoice('Microsoft Ravi', 'en-IN'),
    ];
    expect(hasNativeVoiceForLanguage(windowsDefaultVoices, 'en-IN')).toBe(true);
    expect(hasNativeVoiceForLanguage(windowsDefaultVoices, 'hi-IN')).toBe(false);
    expect(hasNativeVoiceForLanguage(windowsDefaultVoices, 'ta-IN')).toBe(false);
    expect(hasNativeVoiceForLanguage(windowsDefaultVoices, 'te-IN')).toBe(false);
    expect(hasNativeVoiceForLanguage(windowsDefaultVoices, 'kn-IN')).toBe(false);
    expect(hasNativeVoiceForLanguage(windowsDefaultVoices, 'ml-IN')).toBe(false);
    expect(selectBestVoice(windowsDefaultVoices, 'en-IN')?.lang).toBe('en-IN');
  });

  it('routes missing Indic browser voices to /api/v1/nlp/tts neural synthesis', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      blob: async () => new Blob(['fake-mp3'], { type: 'audio/mpeg' }),
    });
    vi.stubGlobal('fetch', fetchMock);
    vi.stubGlobal('URL', {
      createObjectURL: vi.fn(() => 'blob:mock-tts'),
      revokeObjectURL: vi.fn(),
    });
    const playMock = vi.fn().mockImplementation(function (this: { onended: (() => void) | null }) {
      queueMicrotask(() => this.onended?.());
      return Promise.resolve();
    });
    vi.stubGlobal(
      'Audio',
      vi.fn().mockImplementation(function MockAudio() {
        const audio = { play: null as unknown, pause: vi.fn(), src: '', onended: null, onerror: null };
        audio.play = function () {
          return playMock.call(audio);
        };
        return audio;
      })
    );

    const englishOnlyVoices = [makeVoice('Microsoft Heera', 'en-IN')];
    for (const lang of ['hi-IN', 'ta-IN', 'te-IN', 'kn-IN', 'ml-IN']) {
      await speakViaNeuralTTSOrBrowser(
        'Test phrase',
        lang,
        'distress_pain',
        {},
        englishOnlyVoices
      );
    }

    expect(fetchMock).toHaveBeenCalledTimes(5);
    expect(fetchMock.mock.calls.map((c) => JSON.parse(String(c[1].body)).language)).toEqual([
      'hi-IN',
      'ta-IN',
      'te-IN',
      'kn-IN',
      'ml-IN',
    ]);
    expect(playMock).toHaveBeenCalledTimes(5);
  });
});
