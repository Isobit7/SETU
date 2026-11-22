import React from 'react';
import { ThreeHumanSignAvatar, type ThreeHumanSignAvatarProps } from './ThreeHumanSignAvatar';
export { HUMAN_ISL_DATABASE, type HumanSignPose } from '../data/islDatabase';

export type HumanSignAvatarProps = ThreeHumanSignAvatarProps;

/**
 * Photorealistic 3D Human Sign Language Interpreter Avatar ("Ananya 3D").
 * Renders next-generation Three.js WebGL anatomical human signer with
 * cinematic studio lighting, 360° orbit camera, 15-bone articulated 3D hands,
 * realistic blinking and facial non-manual markers, and gesture trajectory ribbons.
 */
export const HumanSignAvatar: React.FC<HumanSignAvatarProps> = (props) => {
  return <ThreeHumanSignAvatar {...props} />;
};
