import React, { useState } from 'react';
import { HumanSignAvatar } from './HumanSignAvatar';
import type { CameraPreset } from './ThreeHumanSignAvatar';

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
  cameraPreset?: CameraPreset;
  minHeight?: number;
  enableHeadMovement?: boolean;
  isQuestionSentence?: boolean;
  isNegationSentence?: boolean;
}

/**
 * Photorealistic 3D Human Indian Sign Language Interpreter Avatar ("Ananya").
 */
export const Avatar3DViewer: React.FC<Avatar3DViewerProps> = ({
  currentSign,
  isTwoHanded,
  cameraPreset,
  minHeight,
  enableHeadMovement = true,
  isQuestionSentence = false,
  isNegationSentence = false,
}) => {
  const [viewMode, setViewMode] = useState<'front' | 'first_person'>('front');
  const [showMacroLens, setShowMacroLens] = useState<boolean>(true);

  return (
    <div style={{ width: '100%', height: '100%', position: 'relative' }}>
      <HumanSignAvatar
        currentSign={currentSign}
        isTwoHanded={isTwoHanded}
        viewMode={viewMode}
        cameraPreset={cameraPreset}
        minHeight={minHeight}
        enableHeadMovement={enableHeadMovement}
        isQuestionSentence={isQuestionSentence}
        isNegationSentence={isNegationSentence}
        showMacroLens={showMacroLens}
        onToggleViewMode={() => setViewMode((m) => (m === 'front' ? 'first_person' : 'front'))}
        onToggleMacroLens={() => setShowMacroLens((s) => !s)}
      />
    </div>
  );
};
