import React, { useState } from 'react';
import { HumanSignAvatar } from './HumanSignAvatar';

export interface BoneJoint {
  x: number;
  y: number;
  z: number;
}

export interface SkeletonPose3D {
  head: BoneJoint;
  neck: BoneJoint;
  spine: BoneJoint;
  leftShoulder: BoneJoint;
  leftElbow: BoneJoint;
  leftWrist: BoneJoint;
  rightShoulder: BoneJoint;
  rightElbow: BoneJoint;
  rightWrist: BoneJoint;
  rightFingers: BoneJoint[][];
  leftFingers?: BoneJoint[][];
}

export interface Avatar3DViewerProps {
  currentSign: string;
  isTwoHanded?: boolean;
}

/**
 * Next-Generation Lifelike Human Indian Sign Language Interpreter Avatar ("Ananya").
 * Replaces crude wireframe stick skeleton with an expressive, anatomical human interpreter
 * featuring natural skin gradients, blinking eyes, mouth articulation, 5-finger hands,
 * perspective toggling (Front vs First-Person POV), and floating Macro Zoom Lens.
 */
export const Avatar3DViewer: React.FC<Avatar3DViewerProps> = ({ currentSign, isTwoHanded }) => {
  const [viewMode, setViewMode] = useState<'front' | 'first_person'>('front');
  const [showMacroLens, setShowMacroLens] = useState<boolean>(true);

  return (
    <div style={{ width: '100%', height: '100%', position: 'relative' }}>
      <HumanSignAvatar
        currentSign={currentSign}
        isTwoHanded={isTwoHanded}
        viewMode={viewMode}
        showMacroLens={showMacroLens}
        onToggleViewMode={() => setViewMode((m) => (m === 'front' ? 'first_person' : 'front'))}
        onToggleMacroLens={() => setShowMacroLens((s) => !s)}
      />
    </div>
  );
};
