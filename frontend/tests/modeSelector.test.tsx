import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { CameraControls } from '../src/components/CameraControls';
import { LiveDetectionOutput } from '../src/components/LiveDetectionOutput';
import { SettingsModal } from '../src/components/SettingsModal';

const noop = vi.fn();
const defaultLandmarks = {
  showLeftHand: true,
  showRightHand: true,
  showFace: false,
  mirrorVideo: true,
  showBoundingBox: false,
};

describe('Mode selector (Normal, Dynamic, Unified)', () => {
  it('defaults CameraControls to Normal (A–Z) and lists Normal, Dynamic, and Unified options cleanly', () => {
    const onSwitchModel = vi.fn();
    render(
      <CameraControls
        cameraStatus="idle"
        availableCameras={[]}
        selectedCameraId=""
        onSwitchModel={onSwitchModel}
        landmarkStyles={defaultLandmarks}
        subtitleVisible={true}
        onPause={noop}
        onResume={noop}
        onStop={noop}
        onReset={noop}
        onSwitchCamera={noop}
        onToggleLandmarks={noop}
        onToggleMirror={noop}
        onToggleSubtitles={noop}
      />
    );

    const trigger = screen.getByRole('button', { name: /Mode:/i });
    expect(trigger).toHaveTextContent('Normal (A–Z)');

    fireEvent.click(trigger);

    const menuItems = screen.getAllByRole('menuitem');
    const menuText = menuItems.map((el) => el.textContent || '').join(' | ');
    expect(menuText).toContain('Normal — Static Alphabet (A–Z)');
    expect(menuText).toContain('Dynamic (287 Signs & Phrases)');
    expect(menuText).toContain('Unified (Merged A–Z + 0–9 + Dynamic)');
    expect(menuText).toContain('Numbers & Currency');
    expect(menuText).not.toContain('Hindi Vowels');

    fireEvent.click(screen.getByRole('menuitem', { name: /Dynamic \(287 Signs/i }));
    expect(onSwitchModel).toHaveBeenCalledWith('dynamic_unified');

    fireEvent.click(trigger);
    fireEvent.click(screen.getByRole('menuitem', { name: /Unified \(Merged A–Z \+ 0–9 \+ Dynamic\)/i }));
    expect(onSwitchModel).toHaveBeenCalledWith('unified');
  });

  it('defaults SettingsModal vocabulary selector to Normal (realsign) with Dynamic and Unified options', () => {
    const onSwitchModel = vi.fn();
    render(
      <SettingsModal
        isOpen={true}
        onClose={noop}
        onSwitchModel={onSwitchModel}
        confidenceThreshold={0.55}
        setConfidenceThreshold={noop}
        landmarkStyles={defaultLandmarks}
        setLandmarkStyles={noop}
        subtitleSize="medium"
        setSubtitleSize={noop}
      />
    );

    fireEvent.click(screen.getByRole('tab', { name: /Recognition/i }));
    const select = screen.getByLabelText(/Active vocabulary/i) as HTMLSelectElement;
    expect(select.value).toBe('realsign');
    expect(Array.from(select.options).map((o) => o.value)).toEqual([
      'realsign',
      'dynamic_unified',
      'unified',
      'isl_numerals',
    ]);

    fireEvent.change(select, { target: { value: 'dynamic_unified' } });
    expect(onSwitchModel).toHaveBeenCalledWith('dynamic_unified');
  });

  it('displays distinct LiveDetectionOutput badges for Normal, Dynamic, and Unified modes', () => {
    const { rerender } = render(
      <LiveDetectionOutput
        currentResult={{
          type: 'prediction',
          active_model: 'realsign',
          label: 'A',
          confidence: 0.95,
          is_known_sign: true,
        }}
      />
    );
    expect(screen.getByText('Normal (A–Z)')).toBeInTheDocument();

    rerender(
      <LiveDetectionOutput
        currentResult={{
          type: 'prediction',
          active_model: 'dynamic_unified',
          label: 'hello',
          confidence: 0.88,
          is_known_sign: true,
        }}
      />
    );
    expect(screen.getByText('Dynamic (287 Signs)')).toBeInTheDocument();

    rerender(
      <LiveDetectionOutput
        currentResult={{
          type: 'prediction',
          active_model: 'unified',
          unified_branch: 'dynamic',
          label: 'thank_you',
          confidence: 0.91,
          is_known_sign: true,
        }}
      />
    );
    expect(screen.getByText('Unified · Dynamic')).toBeInTheDocument();
  });
});
