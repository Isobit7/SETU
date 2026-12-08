import React from 'react';
import { Sliders } from 'lucide-react';

export interface DisambiguationOption {
  label: string;
  display: string;
  hand: 'left' | 'right';
}

export interface DisambiguationOverlayProps {
  options: DisambiguationOption[];
  onSelect: (label: string) => void;
  active: boolean;
  hoveredHand?: 'left' | 'right' | null;
}

export const DisambiguationOverlay: React.FC<DisambiguationOverlayProps> = ({
  options,
  onSelect,
  active,
  hoveredHand = null,
}) => {
  if (!active || options.length < 2) return null;

  const leftOption = options.find((o) => o.hand === 'left') || options[0];
  const rightOption = options.find((o) => o.hand === 'right') || options[1];

  return (
    <div className="disambiguation-side-layer" role="region" aria-label="Sign Suggestions">
      <button
        type="button"
        className={`disambiguation-side-box box-left ${hoveredHand === 'left' ? 'is-hovered' : ''}`}
        onClick={() => onSelect(leftOption.label)}
        title={`Point on screen or click to choose ${leftOption.display}`}
      >
        <div className="side-box-header">
          <span className="hand-tag">LEFT</span>
          <Sliders size={11} className="disambiguation-sparkle" />
        </div>
        <span className="side-box-sign">{leftOption.display}</span>
        <span className="side-box-hint">Point finger here ←</span>
      </button>

      <button
        type="button"
        className={`disambiguation-side-box box-right ${hoveredHand === 'right' ? 'is-hovered' : ''}`}
        onClick={() => onSelect(rightOption.label)}
        title={`Point on screen or click to choose ${rightOption.display}`}
      >
        <div className="side-box-header">
          <Sliders size={11} className="disambiguation-sparkle" />
          <span className="hand-tag">RIGHT</span>
        </div>
        <span className="side-box-sign">{rightOption.display}</span>
        <span className="side-box-hint">Point finger here →</span>
      </button>
    </div>
  );
};
