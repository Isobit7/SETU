import React, { useRef, useEffect, useState, useCallback } from 'react';
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { Loader2 } from 'lucide-react';
import { HUMAN_ISL_DATABASE, type HumanSignPose } from '../data/islDatabase';
import { loadHumanPackage, HumanAvatar, type HumanPackage } from '../humanforge/runtime';

export type CameraPreset = 'front' | 'tutor_45' | 'side' | 'first_person' | 'hand_zoom';

export interface ThreeHumanSignAvatarProps {
  currentSign: string;
  isTwoHanded?: boolean;
  viewMode?: 'front' | 'first_person';
  cameraPreset?: CameraPreset;
  minHeight?: number;
  enableHeadMovement?: boolean;
  isQuestionSentence?: boolean;
  isNegationSentence?: boolean;
  showMacroLens?: boolean;
  onToggleMacroLens?: () => void;
  onToggleViewMode?: () => void;
}

/**
 * Photorealistic 3D Human Sign Language Interpreter Avatar.
 * Powered by HumanForge:
 * - Real 3D MakeHuman / MPFB2 character mesh with professional business interpreter attire
 * - Complete 52-bone Mixamo skeletal armature with 15 articulated finger bones per hand
 * - High-fidelity PBR skin, realistic hair cards, and eye shader
 * - ARKit-compatible facial blendshapes (natural blinking, eyebrow markers, speech mouthing)
 * - Continuous forward/inverse sign kinematics with smooth slerp co-articulation
 * - Interactive 360° orbit camera, motion ribbons, and Stokoe linguistic HUD
 */
const PRESET_ORBITS: Record<CameraPreset, { yaw: number; pitch: number; distance: number; targetY: number }> = {
  front: { yaw: 0, pitch: 0.05, distance: 1.65, targetY: 1.25 },
  tutor_45: { yaw: -0.55, pitch: 0.12, distance: 1.50, targetY: 1.24 },
  side: { yaw: -1.35, pitch: 0.05, distance: 1.55, targetY: 1.22 },
  first_person: { yaw: 0, pitch: 0.75, distance: 1.15, targetY: 1.10 },
  hand_zoom: { yaw: -0.14, pitch: 0.12, distance: 1.05, targetY: 1.29 },
};

export const ThreeHumanSignAvatar: React.FC<ThreeHumanSignAvatarProps> = ({
  currentSign,
  isTwoHanded: isTwoHandedProp,
  viewMode = 'front',
  cameraPreset,
  minHeight = 460,
  enableHeadMovement = true,
  isQuestionSentence = false,
  isNegationSentence = false,
  showMacroLens: _showMacroLens = true,
  onToggleMacroLens: _onToggleMacroLens,
  onToggleViewMode: _onToggleViewMode,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const derivedPreset: CameraPreset = cameraPreset ?? (viewMode === 'first_person' ? 'first_person' : 'front');
  const [manualPresetState, setManualPresetState] = useState<{ base: CameraPreset; preset: CameraPreset } | null>(null);
  const activePreset: CameraPreset =
    manualPresetState && manualPresetState.base === derivedPreset ? manualPresetState.preset : derivedPreset;
  const [showMotionTrail] = useState<boolean>(true);
  const enableHeadMovementRef = useRef<boolean>(enableHeadMovement);
  useEffect(() => {
    enableHeadMovementRef.current = enableHeadMovement;
  }, [enableHeadMovement]);
  const signBeatRef = useRef<number>(0);

  // Active sign resolution from authentic ISL database
  const activePose: HumanSignPose = React.useMemo(() => {
    const clean = currentSign.toUpperCase().replace(/\s+/g, '_').trim();
    if (HUMAN_ISL_DATABASE[clean]) {
      return HUMAN_ISL_DATABASE[clean];
    }
    if (clean.length === 1 && HUMAN_ISL_DATABASE[clean]) {
      return HUMAN_ISL_DATABASE[clean];
    }
    const firstWord = clean.split('_')[0];
    if (firstWord && HUMAN_ISL_DATABASE[firstWord]) {
      return HUMAN_ISL_DATABASE[firstWord];
    }
    return {
      label: clean ? clean.replace(/_/g, ' ') : 'Neutral Rest Pose',
      description: 'Relaxed neutral signing posture awaiting valid ISL gloss token.',
      rx: 0.16,
      ry: -0.06,
      rz: 0.16,
      rAngle: 0.1,
      rFingers: [0.35, 0.35, 0.35, 0.35, 0.35],
      isTwoHanded: true,
      lx: -0.16,
      ly: -0.06,
      lz: 0.16,
      lAngle: -0.1,
      lFingers: [0.35, 0.35, 0.35, 0.35, 0.35],
      facialExpression: 'neutral',
      mouthShape: 'closed',
    };
  }, [currentSign]);

  const dualHanded = isTwoHandedProp ? true : !!activePose.isTwoHanded;

  // Trail history points for dominant signing hand
  const trailPointsRef = useRef<THREE.Vector3[]>([]);

  // Smooth target kinematics
  const targetKinematicsRef = useRef({
    rx: 0.28,
    ry: 0.35,
    rz: 0.22,
    rAngle: -0.15,
    rFingers: [1, 1, 1, 1, 1],
    rSpread: [0, 0, 0, 0],
    lx: -0.28,
    ly: -0.1,
    lz: 0.15,
    lAngle: 0.1,
    lFingers: [0.3, 0.3, 0.3, 0.3, 0.3],
    lSpread: [0, 0, 0, 0],
    motion: 'static' as NonNullable<HumanSignPose['motion']>,
    headMotion: 'none' as NonNullable<HumanSignPose['headMotion']>,
    isTwoHanded: false,
    eyebrowElevation: 0.3,
    headPitch: 0.03,
    headYaw: 0,
    headTilt: 0,
    mouthShape: 'smile',
  });

  // Current interpolated kinematics
  const currKinematicsRef = useRef({
    rx: 0.28,
    ry: 0.35,
    rz: 0.22,
    rAngle: -0.15,
    rFingers: [1, 1, 1, 1, 1],
    rSpread: [0, 0, 0, 0],
    lx: -0.28,
    ly: -0.1,
    lz: 0.15,
    lAngle: 0.1,
    lFingers: [0.3, 0.3, 0.3, 0.3, 0.3],
    lSpread: [0, 0, 0, 0],
    eyebrowElevation: 0.3,
    headPitch: 0.03,
    headYaw: 0,
    headTilt: 0,
    blink: 0.0,
    mouthOpen: 0.0,
  });

  // Camera Orbit state
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const isDraggingRef = useRef<boolean>(false);
  const previousMousePositionRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });
  const orbitAngleRef = useRef<{ yaw: number; pitch: number; distance: number; targetY: number }>({
    yaw: 0,
    pitch: 0.05,
    distance: 1.65,
    targetY: 1.25,
  });

  // Sync target kinematics when sign or sentence NMM context changes
  useEffect(() => {
    const p = activePose;
    const derivedHeadMotion: NonNullable<HumanSignPose['headMotion']> = p.headMotion
      ?? (p.motion === 'nod'
        ? 'nod'
        : p.motion === 'shake'
        ? 'shake'
        : p.facialExpression === 'questioning' || isQuestionSentence
        ? 'question'
        : isNegationSentence
        ? 'shake'
        : 'none');
    const baseBrow = isQuestionSentence ? Math.max(p.eyebrowElevation ?? 0.3, 0.72) : (p.eyebrowElevation ?? 0.3);
    const gazeYaw = dualHanded ? 0.0 : -0.05; // Subtly orient attention toward active signing hand

    targetKinematicsRef.current = {
      rx: p.rx,
      ry: p.ry,
      rz: p.rz,
      rAngle: p.rAngle,
      rFingers: p.rFingers,
      rSpread: p.rSpread ?? [0, 0, 0, 0],
      lx: dualHanded ? (p.lx ?? -0.22) : -0.25,
      ly: dualHanded ? (p.ly ?? -0.05) : -0.30,
      lz: dualHanded ? (p.lz ?? 0.18) : 0.10,
      lAngle: p.lAngle ?? 0.1,
      lFingers: dualHanded ? (p.lFingers ?? p.rFingers) : [0.25, 0.25, 0.25, 0.25, 0.25],
      lSpread: dualHanded ? (p.lSpread ?? [0, 0, 0, 0]) : [0, 0, 0, 0],
      motion: p.motion ?? 'static',
      headMotion: derivedHeadMotion,
      isTwoHanded: dualHanded,
      eyebrowElevation: baseBrow,
      headPitch: p.headPitch ?? (derivedHeadMotion === 'question' ? 0.07 : 0.03),
      headYaw: p.headYaw ?? gazeYaw,
      headTilt: p.headTilt ?? (derivedHeadMotion === 'question' ? 0.08 : 0),
      mouthShape: p.mouthShape ?? 'smile',
    };
    signBeatRef.current = 1.0;
    trailPointsRef.current = [];
  }, [activePose, dualHanded, isQuestionSentence, isNegationSentence]);

  // Set camera angle preset
  const applyCameraPreset = useCallback((preset: CameraPreset) => {
    setManualPresetState({ base: derivedPreset, preset });
    orbitAngleRef.current = { ...PRESET_ORBITS[preset] };
  }, [derivedPreset]);

  // Sync external cameraPreset or viewMode toggle into Three.js orbit ref
  useEffect(() => {
    orbitAngleRef.current = { ...PRESET_ORBITS[activePreset] };
  }, [activePreset]);

  // Natural Human Blinking Timer
  useEffect(() => {
    let blinkTimer: ReturnType<typeof setTimeout>;
    const scheduleBlink = () => {
      blinkTimer = setTimeout(() => {
        currKinematicsRef.current.blink = 1.0;
        setTimeout(() => {
          currKinematicsRef.current.blink = 0.0;
          scheduleBlink();
        }, 135);
      }, 2500 + Math.random() * 1800);
    };
    scheduleBlink();
    return () => clearTimeout(blinkTimer);
  }, []);

  // WebGL Three.js Scene Setup & Render Loop with HumanForge Avatar
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    let isDisposed = false;
    let animId: number;

    const width = container.clientWidth || 640;
    const height = container.clientHeight || 500;

    // 1. Scene, Camera, Renderer (Seamless dark charcoal studio backdrop)
    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#14181e');
    scene.fog = new THREE.FogExp2('#14181e', 0.18);

    const camera = new THREE.PerspectiveCamera(38, width / height, 0.1, 20);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
    });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.18;
    container.appendChild(renderer.domElement);

    // 2. Realistic Studio Lighting & Environment Reflections
    const pmrem = new THREE.PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;

    const keyLight = new THREE.DirectionalLight('#fff8f0', 2.2);
    keyLight.position.set(1.8, 2.8, 2.5);
    scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight('#cbd5e1', 1.05);
    fillLight.position.set(-2.2, 1.8, 2.0);
    scene.add(fillLight);

    const rimLight = new THREE.DirectionalLight('#a8c1d8', 1.6);
    rimLight.position.set(0, 2.8, -2.8);
    scene.add(rimLight);

    const ambientLight = new THREE.AmbientLight('#1e293b', 0.85);
    scene.add(ambientLight);

    // 3. Seamless Studio Ground (matches backdrop + fog, zero harsh horizon cut or neon ring)
    const groundGeo = new THREE.PlaneGeometry(16, 16);
    const groundMat = new THREE.MeshStandardMaterial({
      color: '#12161c',
      roughness: 0.95,
      metalness: 0.05,
    });
    const ground = new THREE.Mesh(groundGeo, groundMat);
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = 0;
    scene.add(ground);

    // 4. Subtle Motion Trajectory Ribbon Mesh
    const trailMaterial = new THREE.MeshBasicMaterial({
      color: '#a8c1d8',
      transparent: true,
      opacity: 0.36,
    });
    let trailMesh: THREE.Mesh | null = null;

    // 5. Interactive Drag Orbit Listeners
    const onMouseDown = (e: MouseEvent) => {
      isDraggingRef.current = true;
      previousMousePositionRef.current = { x: e.clientX, y: e.clientY };
    };

    const onMouseMove = (e: MouseEvent) => {
      if (!isDraggingRef.current) return;
      const deltaX = e.clientX - previousMousePositionRef.current.x;
      const deltaY = e.clientY - previousMousePositionRef.current.y;

      orbitAngleRef.current.yaw -= deltaX * 0.008;
      orbitAngleRef.current.pitch = Math.max(
        -0.35,
        Math.min(1.15, orbitAngleRef.current.pitch + deltaY * 0.008)
      );

      previousMousePositionRef.current = { x: e.clientX, y: e.clientY };
    };

    const onMouseUp = () => {
      isDraggingRef.current = false;
    };

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      orbitAngleRef.current.distance = Math.max(
        0.75,
        Math.min(3.2, orbitAngleRef.current.distance + e.deltaY * 0.002)
      );
    };

    const domEl = renderer.domElement;
    domEl.addEventListener('mousedown', onMouseDown);
    window.addEventListener('mousemove', onMouseMove);
    window.addEventListener('mouseup', onMouseUp);
    domEl.addEventListener('wheel', onWheel, { passive: false });

    // 6. Load HumanForge Avatar Model
    let avatar: HumanAvatar | null = null;
    const restQuats = new Map<string, THREE.Quaternion>();
    const boneMap = new Map<string, THREE.Bone>();

    loadHumanPackage('/assets/human')
      .then(async (pkg: HumanPackage) => {
        if (isDisposed) return;
        avatar = new HumanAvatar(pkg);
        avatar.textureSize = '1k';

        // Professional dark interpreter blazer look with natural warm skin tone
        await avatar.setConfig({
          gender: 0.0, // Female professional interpreter
          age: 0.22,
          muscle: 0.45,
          weight: 0.48,
          height: 0.52,
          skin: 'young_caucasian_female',
          skinTint: '#f5c6a5', // Natural warm tone
          eyes: 'brownlight',
          hair: 'bob02',
          hairColor: '#1c1510',
          eyebrowColor: '#231812',
          clothes: ['female_casualsuit01', 'shoes01'],
        });

        if (isDisposed) {
          avatar.dispose();
          return;
        }

        scene.add(avatar.group);

        // Cache all Mixamo skeleton bones and rest quaternions
        for (const b of avatar.bones) {
          boneMap.set(b.name, b);
          restQuats.set(b.name, b.quaternion.clone());
        }

        setIsLoading(false);
      })
      .catch((err) => {
        console.error('Failed to load HumanForge avatar package:', err);
        setIsLoading(false);
      });

    // 7. Animation Loop
    let time = 0;

    const animate = () => {
      time += 0.035;

      const target = targetKinematicsRef.current;
      const curr = currKinematicsRef.current;

      // Dynamic sign cycle offsets & expressive head movement (NMMs)
      let mRx = 0, mRy = 0, mRz = 0, mRAngle = 0;
      let mLx = 0, mLy = 0, mLz = 0;
      let mHeadPitch = 0, mHeadYaw = 0, mHeadRoll = 0;
      const m = target.motion;
      if (m === 'wave') {
        mRx = Math.sin(time * 2.6) * 0.08;
        mRAngle = Math.sin(time * 2.6) * 0.32;
      } else if (m === 'circle') {
        mRx = Math.cos(time * 2.2) * 0.05;
        mRy = Math.sin(time * 2.2) * 0.05;
      } else if (m === 'tap') {
        const pulse = Math.abs(Math.sin(time * 2.8));
        mRy = pulse * 0.04;
        mRz = -pulse * 0.04;
      } else if (m === 'outward') {
        const sweep = (Math.sin(time * 1.8) + 1) * 0.5;
        mRz = sweep * 0.09;
        mLz = sweep * 0.05;
      } else if (m === 'upward') {
        mRy = (Math.sin(time * 1.8) + 1) * 0.04;
      } else if (m === 'nod') {
        mRy = Math.sin(time * 2.0) * 0.025;
      } else if (m === 'shake') {
        mRx = Math.sin(time * 3.5) * 0.06;
        mLx = -Math.sin(time * 3.5) * 0.06;
      } else if (m === 'zigzag') {
        mRx = Math.sin(time * 2.4) * 0.06;
        mRy = Math.cos(time * 4.8) * 0.04;
      }

      // Sign transition beat impulse decays smoothly over ~0.4s
      signBeatRef.current *= 0.90;
      const headEnabled = enableHeadMovementRef.current;
      const hm = target.headMotion;
      if (headEnabled) {
        if (hm === 'nod') {
          // Real vertical X-axis affirmative head nod
          mHeadPitch = Math.max(0, Math.sin(time * 2.8)) * 0.22;
        } else if (hm === 'shake') {
          // Real horizontal Y-axis negative head shake
          mHeadYaw = Math.sin(time * 4.0) * 0.28;
          mHeadPitch = 0.03;
        } else if (hm === 'question') {
          // Inquisitive forward lean + gentle lateral head tilt
          mHeadPitch = 0.07 + Math.sin(time * 1.6) * 0.025;
          mHeadRoll = Math.sin(time * 1.4) * 0.03;
        } else {
          // Subtle living beat nod on each new sign + gentle head breathing
          mHeadPitch = signBeatRef.current * 0.08 + Math.sin(time * 1.1) * 0.015;
          mHeadYaw = Math.sin(time * 0.7) * 0.025;
        }
      }

      const lerpSpeed = 0.16;
      curr.rx += (target.rx + mRx - curr.rx) * lerpSpeed;
      curr.ry += (target.ry + mRy - curr.ry) * lerpSpeed;
      curr.rz += (target.rz + mRz - curr.rz) * lerpSpeed;
      curr.rAngle += (target.rAngle + mRAngle - curr.rAngle) * lerpSpeed;

      curr.lx += (target.lx + mLx - curr.lx) * lerpSpeed;
      curr.ly += (target.ly + mLy - curr.ly) * lerpSpeed;
      curr.lz += (target.lz + mLz - curr.lz) * lerpSpeed;
      curr.lAngle += (target.lAngle - curr.lAngle) * lerpSpeed;

      const targetBrow = headEnabled ? target.eyebrowElevation : 0.15;
      const targetPitch = headEnabled ? target.headPitch + mHeadPitch : 0.0;
      const targetYaw = headEnabled ? target.headYaw + mHeadYaw : 0.0;
      const targetTilt = headEnabled ? target.headTilt + mHeadRoll : 0.0;

      curr.eyebrowElevation += (targetBrow - curr.eyebrowElevation) * lerpSpeed;
      curr.headPitch += (targetPitch - curr.headPitch) * 0.20;
      curr.headYaw += (targetYaw - curr.headYaw) * 0.20;
      curr.headTilt += (targetTilt - curr.headTilt) * 0.20;

      for (let f = 0; f < 5; f++) {
        curr.rFingers[f] += ((target.rFingers[f] ?? 1) - curr.rFingers[f]) * 0.22;
        curr.lFingers[f] += ((target.lFingers[f] ?? 1) - curr.lFingers[f]) * 0.22;
      }
      for (let s = 0; s < 4; s++) {
        curr.rSpread[s] += ((target.rSpread[s] ?? 0) - curr.rSpread[s]) * 0.22;
        curr.lSpread[s] += ((target.lSpread[s] ?? 0) - curr.lSpread[s]) * 0.22;
      }

      // Animate HumanForge bones if loaded
      if (avatar && restQuats.size > 0) {
        // --- Natural Breathing & Posture ---
        const breath = Math.sin(time * 1.4) * 0.02;
        const spine1 = boneMap.get('mixamorig:Spine1');
        if (spine1 && restQuats.has('mixamorig:Spine1')) {
          spine1.quaternion
            .copy(restQuats.get('mixamorig:Spine1')!)
            .multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), breath * 0.5));
        }

        // --- Natural Coordinated Neck & Head Motion (Pitch = Nod, Yaw = Shake, Roll = Tilt) ---
        const neck = boneMap.get('mixamorig:Neck');
        if (neck && restQuats.has('mixamorig:Neck')) {
          neck.quaternion
            .copy(restQuats.get('mixamorig:Neck')!)
            .multiply(
              new THREE.Quaternion().setFromEuler(
                new THREE.Euler(curr.headPitch * 0.35 + breath * 0.15, curr.headYaw * 0.35, curr.headTilt * 0.35, 'XYZ')
              )
            );
        }

        const head = boneMap.get('mixamorig:Head');
        if (head && restQuats.has('mixamorig:Head')) {
          head.quaternion
            .copy(restQuats.get('mixamorig:Head')!)
            .multiply(
              new THREE.Quaternion().setFromEuler(
                new THREE.Euler(curr.headPitch * 0.65 + breath * 0.25, curr.headYaw * 0.65, curr.headTilt * 0.65, 'XYZ')
              )
            );
        }

        // --- Facial Non-Manual Markers (ARKit blendshapes) ---
        const blink = curr.blink;
        avatar.setExpression('eye-left-closure', blink);
        avatar.setExpression('eye-right-closure', blink);

        const smileAmt = target.mouthShape === 'smile' ? 0.75 : 0.15;
        avatar.setExpression('mouth-corner-puller', smileAmt);

        const mouthMouthing = target.mouthShape === 'talking' ? Math.sin(time * 8) * 0.45 + 0.45 : 0;
        const openAmt = (target.mouthShape === 'open_round' ? 0.8 : 0.05) + mouthMouthing;
        avatar.setExpression('mouth-open', Math.min(1, openAmt));

        avatar.setExpression('eyebrows-left-up', curr.eyebrowElevation);
        avatar.setExpression('eyebrows-right-up', curr.eyebrowElevation);

        // --- RIGHT ARM & SIGNING HAND (Positioned in front of chest/face) ---
        const rArm = boneMap.get('mixamorig:RightArm');
        const rForeArm = boneMap.get('mixamorig:RightForeArm');
        const rHand = boneMap.get('mixamorig:RightHand');

        if (rArm && restQuats.has('mixamorig:RightArm')) {
          // Arm lifting forward and inward to signing space in front of torso
          const armForward = 0.85 + (curr.ry + 0.1) * 0.90 + curr.rz * 0.60;
          const armInward = -0.35 + (curr.rx - 0.20) * 0.80;
          const armRoll = -0.15 + (curr.rx - 0.20) * 0.50;

          rArm.quaternion
            .copy(restQuats.get('mixamorig:RightArm')!)
            .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(armForward, armInward, armRoll, 'XYZ')));
        }

        if (rForeArm && restQuats.has('mixamorig:RightForeArm')) {
          // Forearm elbow flexion forward towards chest/face
          const elbowFlex = -0.65 - (curr.ry + 0.1) * 0.90 - curr.rz * 0.50;
          const forearmTwist = curr.rAngle * 0.75;

          rForeArm.quaternion
            .copy(restQuats.get('mixamorig:RightForeArm')!)
            .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(elbowFlex, 0, forearmTwist, 'XYZ')));
        }

        if (rHand && restQuats.has('mixamorig:RightHand')) {
          // Wrist articulation
          const wristPitch = curr.rAngle * 0.45;
          rHand.quaternion
            .copy(restQuats.get('mixamorig:RightHand')!)
            .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(wristPitch, 0, 0, 'XYZ')));
        }

        // --- RIGHT HAND FINGERS ARTICULATION (5 Fingers) ---
        // Thumb (Thumb1, Thumb2, Thumb3)
        const tExt = Math.max(0, Math.min(1, curr.rFingers[0]));
        const tCurl = 1 - tExt;
        const rt1 = boneMap.get('mixamorig:RightHandThumb1');
        const rt2 = boneMap.get('mixamorig:RightHandThumb2');
        const rt3 = boneMap.get('mixamorig:RightHandThumb3');
        if (rt1 && restQuats.has('mixamorig:RightHandThumb1')) {
          rt1.quaternion
            .copy(restQuats.get('mixamorig:RightHandThumb1')!)
            .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(tCurl * 0.50, -tCurl * 0.40, -tCurl * 0.60)));
        }
        if (rt2 && restQuats.has('mixamorig:RightHandThumb2')) {
          rt2.quaternion
            .copy(restQuats.get('mixamorig:RightHandThumb2')!)
            .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(tCurl * 0.95, 0, 0)));
        }
        if (rt3 && restQuats.has('mixamorig:RightHandThumb3')) {
          rt3.quaternion
            .copy(restQuats.get('mixamorig:RightHandThumb3')!)
            .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(tCurl * 1.05, 0, 0)));
        }

        // Index, Middle, Ring, Pinky (Curl forward into palm)
        const fingerNames = ['Index', 'Middle', 'Ring', 'Pinky'];
        for (let i = 0; i < 4; i++) {
          const fExt = Math.max(0, Math.min(1, curr.rFingers[i + 1]));
          const fCurl = 1 - fExt;
          const fName = fingerNames[i];

          const b1 = boneMap.get(`mixamorig:RightHand${fName}1`);
          const b2 = boneMap.get(`mixamorig:RightHand${fName}2`);
          const b3 = boneMap.get(`mixamorig:RightHand${fName}3`);

          if (b1 && restQuats.has(`mixamorig:RightHand${fName}1`)) {
            const spreadZ = (curr.rSpread[i] ?? 0) * fExt;
            b1.quaternion
              .copy(restQuats.get(`mixamorig:RightHand${fName}1`)!)
              .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(fCurl * 1.15, 0, spreadZ)));
          }
          if (b2 && restQuats.has(`mixamorig:RightHand${fName}2`)) {
            b2.quaternion
              .copy(restQuats.get(`mixamorig:RightHand${fName}2`)!)
              .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(fCurl * 1.35, 0, 0)));
          }
          if (b3 && restQuats.has(`mixamorig:RightHand${fName}3`)) {
            b3.quaternion
              .copy(restQuats.get(`mixamorig:RightHand${fName}3`)!)
              .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(fCurl * 0.90, 0, 0)));
          }
        }

        // --- LEFT ARM & HAND ---
        const lArm = boneMap.get('mixamorig:LeftArm');
        const lForeArm = boneMap.get('mixamorig:LeftForeArm');
        const lHand = boneMap.get('mixamorig:LeftHand');

        if (targetKinematicsRef.current.isTwoHanded) {
          if (lArm && restQuats.has('mixamorig:LeftArm')) {
            const lArmForward = 0.85 + (curr.ly + 0.1) * 0.90 + curr.lz * 0.60;
            const lArmInward = 0.35 - (curr.lx + 0.20) * 0.80;
            const lArmRoll = 0.15 - (curr.lx + 0.20) * 0.50;

            lArm.quaternion
              .copy(restQuats.get('mixamorig:LeftArm')!)
              .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(lArmForward, lArmInward, lArmRoll, 'XYZ')));
          }

          if (lForeArm && restQuats.has('mixamorig:LeftForeArm')) {
            const lElbow = -0.65 - (curr.ly + 0.1) * 0.90 - curr.lz * 0.50;
            const lForearmTwist = -curr.lAngle * 0.75;

            lForeArm.quaternion
              .copy(restQuats.get('mixamorig:LeftForeArm')!)
              .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(lElbow, 0, lForearmTwist, 'XYZ')));
          }

          if (lHand && restQuats.has('mixamorig:LeftHand')) {
            lHand.quaternion
              .copy(restQuats.get('mixamorig:LeftHand')!)
              .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(curr.lAngle * 0.45, 0, 0, 'XYZ')));
          }

          // Left Hand Fingers
          const ltExt = Math.max(0, Math.min(1, curr.lFingers[0]));
          const ltCurl = 1 - ltExt;
          const lt1 = boneMap.get('mixamorig:LeftHandThumb1');
          const lt2 = boneMap.get('mixamorig:LeftHandThumb2');
          const lt3 = boneMap.get('mixamorig:LeftHandThumb3');
          if (lt1 && restQuats.has('mixamorig:LeftHandThumb1')) {
            lt1.quaternion
              .copy(restQuats.get('mixamorig:LeftHandThumb1')!)
              .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(ltCurl * 0.50, ltCurl * 0.40, ltCurl * 0.60)));
          }
          if (lt2 && restQuats.has('mixamorig:LeftHandThumb2')) {
            lt2.quaternion
              .copy(restQuats.get('mixamorig:LeftHandThumb2')!)
              .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(ltCurl * 0.95, 0, 0)));
          }
          if (lt3 && restQuats.has('mixamorig:LeftHandThumb3')) {
            lt3.quaternion
              .copy(restQuats.get('mixamorig:LeftHandThumb3')!)
              .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(ltCurl * 1.05, 0, 0)));
          }

          for (let i = 0; i < 4; i++) {
            const lfExt = Math.max(0, Math.min(1, curr.lFingers[i + 1]));
            const lfCurl = 1 - lfExt;
            const fName = fingerNames[i];

            const lb1 = boneMap.get(`mixamorig:LeftHand${fName}1`);
            const lb2 = boneMap.get(`mixamorig:LeftHand${fName}2`);
            const lb3 = boneMap.get(`mixamorig:LeftHand${fName}3`);

            if (lb1 && restQuats.has(`mixamorig:LeftHand${fName}1`)) {
              const lSpreadZ = -(curr.lSpread[i] ?? 0) * lfExt;
              lb1.quaternion
                .copy(restQuats.get(`mixamorig:LeftHand${fName}1`)!)
                .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(lfCurl * 1.15, 0, lSpreadZ)));
            }
            if (lb2 && restQuats.has(`mixamorig:LeftHand${fName}2`)) {
              lb2.quaternion
                .copy(restQuats.get(`mixamorig:LeftHand${fName}2`)!)
                .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(lfCurl * 1.35, 0, 0)));
            }
            if (lb3 && restQuats.has(`mixamorig:LeftHand${fName}3`)) {
              lb3.quaternion
                .copy(restQuats.get(`mixamorig:LeftHand${fName}3`)!)
                .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(lfCurl * 0.90, 0, 0)));
            }
          }
        } else {
          // Left arm lowers naturally alongside the left hip (verified against Mixamo A-pose rig)
          if (lArm && restQuats.has('mixamorig:LeftArm')) {
            lArm.quaternion
              .copy(restQuats.get('mixamorig:LeftArm')!)
              .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(0.16, 0, -0.64, 'XYZ')));
          }
          if (lForeArm && restQuats.has('mixamorig:LeftForeArm')) {
            lForeArm.quaternion
              .copy(restQuats.get('mixamorig:LeftForeArm')!)
              .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(0.0, 0, -0.50, 'XYZ')));
          }
          if (lHand && restQuats.has('mixamorig:LeftHand')) {
            lHand.quaternion
              .copy(restQuats.get('mixamorig:LeftHand')!)
              .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(0.08, 0, 0, 'XYZ')));
          }
          // Gently relax left fingers into a natural curved rest posture
          for (let i = 0; i < 4; i++) {
            const fName = fingerNames[i];
            const lb1 = boneMap.get(`mixamorig:LeftHand${fName}1`);
            const lb2 = boneMap.get(`mixamorig:LeftHand${fName}2`);
            if (lb1 && restQuats.has(`mixamorig:LeftHand${fName}1`)) {
              lb1.quaternion
                .copy(restQuats.get(`mixamorig:LeftHand${fName}1`)!)
                .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(0.32, 0, 0)));
            }
            if (lb2 && restQuats.has(`mixamorig:LeftHand${fName}2`)) {
              lb2.quaternion
                .copy(restQuats.get(`mixamorig:LeftHand${fName}2`)!)
                .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(0.40, 0, 0)));
            }
          }
        }

        // Motion Trail Tracking following Right Hand
        if (showMotionTrail && rHand) {
          const worldPos = rHand.getWorldPosition(new THREE.Vector3());
          trailPointsRef.current.push(worldPos);
          if (trailPointsRef.current.length > 24) {
            trailPointsRef.current.shift();
          }

          if (trailPointsRef.current.length >= 4) {
            if (trailMesh) {
              scene.remove(trailMesh);
              trailMesh.geometry.dispose();
            }
            try {
              const curve = new THREE.CatmullRomCurve3(trailPointsRef.current);
              const tubeGeo = new THREE.TubeGeometry(curve, 20, 0.008, 8, false);
              trailMesh = new THREE.Mesh(tubeGeo, trailMaterial);
              scene.add(trailMesh);
            } catch {
              // Ignore degenerate curve
            }
          }
        } else if (trailMesh) {
          scene.remove(trailMesh);
          trailMesh.geometry.dispose();
          trailMesh = null;
        }
      }

      // Camera Orbit Transform
      const { yaw, pitch, distance, targetY } = orbitAngleRef.current;
      camera.position.x = Math.sin(yaw) * Math.cos(pitch) * distance;
      camera.position.y = Math.sin(pitch) * distance + targetY;
      camera.position.z = Math.cos(yaw) * Math.cos(pitch) * distance;
      camera.lookAt(0, targetY, 0);

      renderer.render(scene, camera);
      animId = requestAnimationFrame(animate);
    };

    animId = requestAnimationFrame(animate);

    // Resize observer
    const resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = entry.contentRect.width;
        const h = entry.contentRect.height;
        if (w > 0 && h > 0) {
          camera.aspect = w / h;
          camera.updateProjectionMatrix();
          renderer.setSize(w, h);
        }
      }
    });
    resizeObserver.observe(container);

    return () => {
      isDisposed = true;
      cancelAnimationFrame(animId);
      domEl.removeEventListener('mousedown', onMouseDown);
      window.removeEventListener('mousemove', onMouseMove);
      window.removeEventListener('mouseup', onMouseUp);
      domEl.removeEventListener('wheel', onWheel);
      resizeObserver.disconnect();
      if (trailMesh) trailMesh.geometry.dispose();
      trailMaterial.dispose();
      groundGeo.dispose();
      groundMat.dispose();
      if (avatar) avatar.dispose();
      pmrem.dispose();
      if (renderer.domElement.parentElement) {
        renderer.domElement.parentElement.removeChild(renderer.domElement);
      }
      renderer.dispose();
    };
  }, [showMotionTrail]);

  return (
    <div
      className="human-avatar-stage-wrap"
      style={{
        position: 'relative',
        width: '100%',
        height: '100%',
        minHeight: `${minHeight}px`,
      }}
    >
      {/* Three.js WebGL 3D Mount Container */}
      <div
        ref={mountRef}
        style={{ width: '100%', height: '100%', minHeight: `${minHeight}px`, cursor: 'grab' }}
      />

      {/* Compact 3D Camera Angle Switcher */}
      <div
        style={{
          position: 'absolute',
          bottom: 10,
          right: 10,
          display: 'flex',
          gap: 4,
          padding: '4px',
          borderRadius: 8,
          background: 'rgba(20, 24, 29, 0.78)',
          border: '1px solid rgba(168, 193, 216, 0.18)',
          backdropFilter: 'blur(6px)',
          zIndex: 15,
        }}
      >
        {(
          [
            ['hand_zoom', '3D Hand'],
            ['front', 'Front'],
            ['tutor_45', '45°'],
            ['side', 'Side'],
          ] as Array<[CameraPreset, string]>
        ).map(([presetId, label]) => (
          <button
            key={presetId}
            type="button"
            onClick={() => applyCameraPreset(presetId)}
            style={{
              padding: '3px 8px',
              fontSize: 11,
              fontWeight: activePreset === presetId ? 600 : 500,
              borderRadius: 5,
              border: 'none',
              cursor: 'pointer',
              background: activePreset === presetId ? 'rgba(168, 193, 216, 0.22)' : 'transparent',
              color: activePreset === presetId ? '#E2E8F0' : '#94A3B8',
            }}
          >
            {label}
          </button>
        ))}
      </div>

      {/* Loading Overlay */}
      {isLoading && (
        <div
          style={{
            position: 'absolute',
            inset: 0,
            background: 'rgba(10, 13, 20, 0.85)',
            backdropFilter: 'blur(8px)',
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            gap: 12,
            zIndex: 30,
            color: '#38bdf8',
          }}
        >
          <Loader2 size={32} className="animate-spin text-cyan-400" />
          <span style={{ fontSize: '13px', fontWeight: 600, color: '#e2e8f0' }}>
            Loading 3D Sign Avatar...
          </span>
        </div>
      )}
    </div>
  );
};
