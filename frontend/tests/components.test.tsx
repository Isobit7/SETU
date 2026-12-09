import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

vi.mock('../src/components/HumanSignAvatar', async () => {
  const actual = await vi.importActual<typeof import('../src/components/HumanSignAvatar')>(
    '../src/components/HumanSignAvatar'
  );
  return {
    ...actual,
    HumanSignAvatar: ({ currentSign }: { currentSign: string }) => (
      <div data-testid="mock-avatar">{currentSign}</div>
    ),
  };
});

import { TranslationPanel } from '../src/components/TranslationPanel';
import { TextToSignWorkspace } from '../src/components/TextToSignWorkspace';
import { RecordSignModal } from '../src/components/RecordSignModal';
import { CameraWorkspace } from '../src/components/CameraWorkspace';
import { drawLandmarksOnCanvas } from '../src/utils/landmarksDrawer';

describe('TranslationPanel', () => {
  it('renders clean empty state and disables action buttons when buffer is empty', () => {
    render(
      <TranslationPanel
        currentResult={{
          label: 'no_sign',
          confidence: 0,
          is_known_sign: false,
          hand_detected: false,
          landmarks: { left_hand: [], right_hand: [], pose: [], face: [] },
          predictive_suggestions: ['hello', 'namaste', 'good morning'],
        }}
        sentence=""
        onClearCurrent={vi.fn()}
        historyCount={0}
      />
    );

    expect(screen.getByText(/Position your hands in camera view/i)).toBeInTheDocument();
    expect(screen.getByText(/0 words/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Speak English audio/i })).toBeDisabled();
    expect(screen.getByRole('button', { name: /Speak all 6 languages aloud/i })).toBeDisabled();
    // Idle empty buffer should NOT crowd UI with default +hello/+namaste pills
    expect(screen.queryByText('+ hello')).not.toBeInTheDocument();
  });

  it('hides removed badges and predictive chips while preserving translated text', () => {
    render(
      <TranslationPanel
        currentResult={{
          label: 'hello',
          confidence: 0.92,
          is_known_sign: true,
          hand_detected: true,
          landmarks: { left_hand: [], right_hand: [], pose: [], face: [] },
          sentence_buffer: 'HELLO',
          translated_text: 'Please help, hello!',
          facial_intent: 'distress_pain',
          facial_intent_confidence: 0.88,
          facial_explanation: 'Urgent expression detected from camera',
          predictive_suggestions: ['thank you', 'please', 'help'],
        }}
        sentence="HELLO"
        onClearCurrent={vi.fn()}
        historyCount={0}
      />
    );

    expect(screen.queryByText(/Live Sign/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/SOV → SVO/i)).not.toBeInTheDocument();
    expect(screen.queryByLabelText(/Context domain/i)).not.toBeInTheDocument();
    expect(screen.queryByRole('dialog', { name: /Facial expression tone/i })).not.toBeInTheDocument();
    expect(screen.queryByLabelText(/Camera-detected expression:/i)).not.toBeInTheDocument();
    expect(screen.queryByText('+ thank you')).not.toBeInTheDocument();
    expect(screen.queryByText('+ please')).not.toBeInTheDocument();
    expect(screen.queryByText('+ help')).not.toBeInTheDocument();
    expect(screen.getByText(/"Please help, hello!"/)).toBeInTheDocument();
  });

  it('renders sentence buffer and enables Speak when sentence is present', () => {
    render(
      <TranslationPanel
        currentResult={{
          label: 'hello',
          confidence: 0.92,
          is_known_sign: true,
          hand_detected: true,
          landmarks: { left_hand: [], right_hand: [], pose: [], face: [] },
          sentence_buffer: 'HELLO',
          translated_text: 'Hello!',
        }}
        sentence="HELLO"
      />
    );

    const sentenceBox = screen.getByRole('textbox', { name: /Accumulated sentence text/i });
    expect(within(sentenceBox).getByText('HELLO')).toBeInTheDocument();
    expect(screen.getByText(/"Hello!"/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Speak English audio/i })).toBeEnabled();
    expect(screen.getByRole('button', { name: /Speak all 6 languages aloud/i })).toBeEnabled();
  });

  it('syncs regional tab clicks with targetLanguage and speaks Indic text in the matching language code', () => {
    const onSpeak = vi.fn();
    const onTargetLanguageChange = vi.fn();

    render(
      <TranslationPanel
        currentResult={{
          label: 'hello',
          confidence: 0.95,
          is_known_sign: true,
          hand_detected: true,
          landmarks: { left_hand: [], right_hand: [], pose: [], face: [] },
          sentence_buffer: 'HELLO',
          translated_text: 'Hello!',
          translations: {
            en: 'Hello!',
            hi: 'नमस्ते!',
            ta: 'வணக்கம்!',
            te: 'నమస్కారం!',
            kn: 'ನಮಸ್ಕಾರ!',
            ml: 'നമസ്കാരം!',
          },
        }}
        sentence="HELLO"
        onClearCurrent={vi.fn()}
        historyCount={0}
        onSpeak={onSpeak}
        targetLanguage="en-IN"
        onTargetLanguageChange={onTargetLanguageChange}
      />
    );

    fireEvent.click(screen.getByRole('tab', { name: /Tamil/i }));
    expect(onTargetLanguageChange).toHaveBeenCalledWith('ta-IN');

    fireEvent.click(screen.getByRole('button', { name: /Speak Tamil audio/i }));
    expect(onSpeak).toHaveBeenCalledWith('வணக்கம்!', 'ta-IN', 'neutral');
  });
});

describe('TextToSignWorkspace', () => {
  it('shows only essential controls, gloss sequence, and Awaiting Text when cleared', () => {
    render(<TextToSignWorkspace />);

    expect(screen.getByText(/Sign 1 of/i)).toBeInTheDocument();
    expect(screen.queryByText('Examples')).not.toBeInTheDocument();
    expect(screen.queryByText('SOV Grammar')).not.toBeInTheDocument();
    expect(screen.queryByText(/Head & Face NMM/i)).not.toBeInTheDocument();

    const clearBtn = screen.getByRole('button', { name: 'Clear' });
    fireEvent.click(clearBtn);

    expect(screen.getByText('Sign 0 of 0')).toBeInTheDocument();
    expect(screen.getByText('Awaiting Text')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Translate' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Pause' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Replay' })).toBeDisabled();
  });
});

describe('RecordSignModal', () => {
  it('disables recording start button when label is empty or camera is stopped', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify({ samples: [], total_samples: 0 }), { status: 200 })
    );

    render(<RecordSignModal isOpen={true} onClose={vi.fn()} isCameraActive={false} />);
    await waitFor(() => expect(screen.getByText('0 Recorded Samples')).toBeInTheDocument());
    const startBtn = screen.getByRole('button', { name: /Start Recording/i });
    expect(startBtn).toBeDisabled();

    const input = screen.getByPlaceholderText(/Enter sign name/i);
    fireEvent.change(input, { target: { value: 'DOCTOR' } });
    // Still disabled while camera is inactive
    expect(startBtn).toBeDisabled();
  });

  it('enables recording start button once label is provided and camera is active', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify({ samples: [], total_samples: 0 }), { status: 200 })
    );

    render(<RecordSignModal isOpen={true} onClose={vi.fn()} isCameraActive={true} />);
    await waitFor(() => expect(screen.getByText('0 Recorded Samples')).toBeInTheDocument());
    const input = screen.getByPlaceholderText(/Enter sign name/i);
    fireEvent.change(input, { target: { value: 'HOSPITAL' } });

    expect(screen.getByRole('button', { name: /Start Recording/i })).toBeEnabled();
  });
});

describe('drawLandmarksOnCanvas', () => {
  it('draws a 1:1 aesthetic square face frame without nose reticle or eyebrow arcs', () => {
    const roundRectSpy = vi.fn();
    const arcSpy = vi.fn();
    const arcToSpy = vi.fn();
    const ctx = {
      clearRect: vi.fn(),
      save: vi.fn(),
      restore: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      arc: arcSpy,
      arcTo: arcToSpy,
      roundRect: roundRectSpy,
      rect: vi.fn(),
      stroke: vi.fn(),
      fill: vi.fn(),
      setLineDash: vi.fn(),
      measureText: vi.fn(() => ({ width: 50 })),
      fillText: vi.fn(),
      strokeStyle: '',
      fillStyle: '',
      lineWidth: 1,
      lineCap: 'butt',
      lineJoin: 'miter',
      font: '',
    } as unknown as CanvasRenderingContext2D;

    const face = Array.from({ length: 113 }, (_, idx) => ({
      x: 0.42 + (idx % 6) * 0.03,
      y: 0.25 + (idx % 9) * 0.04,
      z: 0,
    }));

    drawLandmarksOnCanvas(
      ctx,
      640,
      480,
      { face },
      { showLeftHand: true, showRightHand: true, showFace: true, mirrored: true }
    );

    expect(arcSpy).not.toHaveBeenCalled();
    expect(roundRectSpy).toHaveBeenCalledTimes(1);
    const [_x, _y, boxW, boxH] = roundRectSpy.mock.calls[0];
    expect(boxW).toBeCloseTo(boxH, 4);
    expect(boxW).toBeGreaterThan(56);
    expect(arcToSpy).toHaveBeenCalledTimes(4);
  });
});

describe('CameraWorkspace emotion badge', () => {
  it('renders compact live emotion badge when detecting and hides in literal mode', () => {
    const videoRef = { current: null };
    const { rerender } = render(
      <CameraWorkspace
        videoRef={videoRef}
        cameraStatus="detecting"
        errorMessage={null}
        currentResult={{
          type: 'prediction',
          facial_meaning_mode: 'auto',
          facial_emotion: { intent: 'happy_polite', confidence: 0.86, explanation: 'Smile detected' },
        }}
        landmarkStyles={{ showLeftHand: true, showRightHand: true, showFace: true, mirrored: true }}
        onStartCamera={vi.fn()}
        onRetry={vi.fn()}
      />
    );

    const badge = screen.getByTestId('emotion-badge');
    expect(badge).toHaveTextContent('Happy');
    expect(badge).toHaveTextContent('86%');

    rerender(
      <CameraWorkspace
        videoRef={videoRef}
        cameraStatus="detecting"
        errorMessage={null}
        currentResult={{
          type: 'prediction',
          facial_meaning_mode: 'literal',
          facial_emotion: { intent: 'happy_polite', confidence: 0.86 },
        }}
        landmarkStyles={{ showLeftHand: true, showRightHand: true, showFace: true, mirrored: true }}
        onStartCamera={vi.fn()}
        onRetry={vi.fn()}
      />
    );

    expect(screen.queryByTestId('emotion-badge')).not.toBeInTheDocument();
  });
});
