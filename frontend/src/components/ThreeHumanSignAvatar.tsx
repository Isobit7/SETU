import React, { useRef, useEffect, useState, useCallback } from 'react';
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import {
  Eye,
  Layers,
  ZoomIn,
  Sparkles,
  Compass,
  Move,
  Info,
  Maximize2,
  Minimize2,
  Loader2,
} from 'lucide-react';
import { HUMAN_ISL_DATABASE, type HumanSignPose } from '../data/islDatabase';
import { loadHumanPackage, HumanAvatar, type HumanPackage } from '../humanforge/runtime';

export interface ThreeHumanSignAvatarProps {
  currentSign: string;
  isTwoHanded?: boolean;
  viewMode?: 'front' | 'first_person';
  showMacroLens?: boolean;
  onToggleMacroLens?: () => void;
  onToggleViewMode?: () => void;
}

type CameraPreset = 'front' | 'tutor_45' | 'side' | 'first_person' | 'hand_zoom';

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
export const ThreeHumanSignAvatar: React.FC<ThreeHumanSignAvatarProps> = ({
  currentSign,
  isTwoHanded: isTwoHandedProp,
  viewMode = 'front',
  showMacroLens: _showMacroLens = true,
  onToggleMacroLens: _onToggleMacroLens,
  onToggleViewMode,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [activePreset, setActivePreset] = useState<CameraPreset>('front');
  const [showMotionTrail, setShowMotionTrail] = useState<boolean>(true);
  const [showLinguisticHUD, setShowLinguisticHUD] = useState<boolean>(true);
  const [isFullscreen, setIsFullscreen] = useState<boolean>(false);

  // Active sign resolution from authentic ISL database
  const activePose: HumanSignPose = React.useMemo(() => {
    const clean = currentSign.toUpperCase().replace(/\s+/g, '_');
    return (
      HUMAN_ISL_DATABASE[clean] ||
      HUMAN_ISL_DATABASE[clean.charAt(0)] ||
      HUMAN_ISL_DATABASE['HELLO']
    );
  }, [currentSign]);

  const dualHanded = isTwoHandedProp !== undefined ? isTwoHandedProp : !!activePose.isTwoHanded;

  // Trail history points for dominant signing hand
  const trailPointsRef = useRef<THREE.Vector3[]>([]);

  // Smooth target kinematics
  const targetKinematicsRef = useRef({
    rx: 0.28,
    ry: 0.35,
    rz: 0.22,
    rAngle: -0.15,
    rFingers: [1, 1, 1, 1, 1],
    lx: -0.28,
    ly: -0.1,
    lz: 0.15,
    lAngle: 0.1,
    lFingers: [0.3, 0.3, 0.3, 0.3, 0.3],
    isTwoHanded: false,
    eyebrowElevation: 0.3,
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
    lx: -0.28,
    ly: -0.1,
    lz: 0.15,
    lAngle: 0.1,
    lFingers: [0.3, 0.3, 0.3, 0.3, 0.3],
    eyebrowElevation: 0.3,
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

  // Sync target kinematics when sign changes
  useEffect(() => {
    const p = activePose;
    targetKinematicsRef.current = {
      rx: p.rx,
      ry: p.ry,
      rz: p.rz,
      rAngle: p.rAngle,
      rFingers: p.rFingers,
      lx: dualHanded ? (p.lx ?? -0.22) : -0.25,
      ly: dualHanded ? (p.ly ?? -0.05) : -0.30,
      lz: dualHanded ? (p.lz ?? 0.18) : 0.10,
      lAngle: p.lAngle ?? 0.1,
      lFingers: dualHanded ? (p.lFingers ?? p.rFingers) : [0.3, 0.3, 0.3, 0.3, 0.3],
      isTwoHanded: dualHanded,
      eyebrowElevation: p.eyebrowElevation ?? 0.3,
      headTilt: p.headTilt ?? 0,
      mouthShape: p.mouthShape ?? 'smile',
    };
    trailPointsRef.current = [];
  }, [activePose, dualHanded]);

  // Set camera angle preset
  const applyCameraPreset = useCallback((preset: CameraPreset) => {
    setActivePreset(preset);
    if (preset === 'front') {
      orbitAngleRef.current = { yaw: 0, pitch: 0.05, distance: 1.65, targetY: 1.25 };
    } else if (preset === 'tutor_45') {
      orbitAngleRef.current = { yaw: -0.55, pitch: 0.12, distance: 1.55, targetY: 1.22 };
    } else if (preset === 'side') {
      orbitAngleRef.current = { yaw: -1.45, pitch: 0.05, distance: 1.70, targetY: 1.20 };
    } else if (preset === 'first_person') {
      orbitAngleRef.current = { yaw: 0, pitch: 0.75, distance: 1.15, targetY: 1.10 };
    } else if (preset === 'hand_zoom') {
      orbitAngleRef.current = { yaw: -0.25, pitch: 0.10, distance: 0.95, targetY: 1.20 };
    }
  }, []);

  // Sync external viewMode toggle
  useEffect(() => {
    if (viewMode === 'first_person') {
      applyCameraPreset('first_person');
    } else {
      applyCameraPreset('front');
    }
  }, [viewMode, applyCameraPreset]);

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

    // 1. Scene, Camera, Renderer
    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#0a0d14');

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
    renderer.toneMappingExposure = 1.22;
    container.appendChild(renderer.domElement);

    // 2. Realistic Studio Lighting & Environment Reflections
    const pmrem = new THREE.PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;

    const keyLight = new THREE.DirectionalLight('#fff8f0', 2.2);
    keyLight.position.set(1.8, 2.8, 2.5);
    scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight('#93c5fd', 1.1);
    fillLight.position.set(-2.2, 1.8, 2.0);
    scene.add(fillLight);

    const rimLight = new THREE.DirectionalLight('#38bdf8', 2.8);
    rimLight.position.set(0, 2.8, -2.8);
    scene.add(rimLight);

    const ambientLight = new THREE.AmbientLight('#1e293b', 0.85);
    scene.add(ambientLight);

    // 3. Studio Ground & Illuminated Stage Ring
    const groundGeo = new THREE.PlaneGeometry(12, 12);
    const groundMat = new THREE.MeshStandardMaterial({
      color: '#07090e',
      roughness: 0.88,
      metalness: 0.1,
    });
    const ground = new THREE.Mesh(groundGeo, groundMat);
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = 0;
    scene.add(ground);

    const ringGeo = new THREE.RingGeometry(0.72, 0.745, 64);
    const ringMat = new THREE.MeshBasicMaterial({
      color: '#38bdf8',
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.45,
    });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.005;
    scene.add(ring);

    // 4. Motion Trajectory Ribbon Mesh
    const trailMaterial = new THREE.MeshBasicMaterial({
      color: '#38bdf8',
      transparent: true,
      opacity: 0.65,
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

      const lerpSpeed = 0.16;
      curr.rx += (target.rx - curr.rx) * lerpSpeed;
      curr.ry += (target.ry - curr.ry) * lerpSpeed;
      curr.rz += (target.rz - curr.rz) * lerpSpeed;
      curr.rAngle += (target.rAngle - curr.rAngle) * lerpSpeed;

      curr.lx += (target.lx - curr.lx) * lerpSpeed;
      curr.ly += (target.ly - curr.ly) * lerpSpeed;
      curr.lz += (target.lz - curr.lz) * lerpSpeed;
      curr.lAngle += (target.lAngle - curr.lAngle) * lerpSpeed;

      curr.eyebrowElevation += (target.eyebrowElevation - curr.eyebrowElevation) * lerpSpeed;
      curr.headTilt += (target.headTilt - curr.headTilt) * lerpSpeed;

      for (let f = 0; f < 5; f++) {
        curr.rFingers[f] += ((target.rFingers[f] ?? 1) - curr.rFingers[f]) * 0.22;
        curr.lFingers[f] += ((target.lFingers[f] ?? 1) - curr.lFingers[f]) * 0.22;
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

        // --- Head Motion & Tilting ---
        const head = boneMap.get('mixamorig:Head');
        if (head && restQuats.has('mixamorig:Head')) {
          head.quaternion
            .copy(restQuats.get('mixamorig:Head')!)
            .multiply(
              new THREE.Quaternion().setFromEuler(
                new THREE.Euler(breath * 0.3, 0, curr.headTilt, 'XYZ')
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
            b1.quaternion
              .copy(restQuats.get(`mixamorig:RightHand${fName}1`)!)
              .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(fCurl * 1.15, 0, 0)));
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

        if (dualHanded) {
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
              lb1.quaternion
                .copy(restQuats.get(`mixamorig:LeftHand${fName}1`)!)
                .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(lfCurl * 1.15, 0, 0)));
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
          // Left arm rests in relaxed natural posture near hip
          if (lArm && restQuats.has('mixamorig:LeftArm')) {
            lArm.quaternion
              .copy(restQuats.get('mixamorig:LeftArm')!)
              .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(0.12, 0, 0)));
          }
          if (lForeArm && restQuats.has('mixamorig:LeftForeArm')) {
            lForeArm.quaternion
              .copy(restQuats.get('mixamorig:LeftForeArm')!)
              .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(-0.25, 0, 0)));
          }
          if (lHand && restQuats.has('mixamorig:LeftHand')) {
            lHand.quaternion.copy(restQuats.get('mixamorig:LeftHand')!);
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
            if (trailMesh) scene.remove(trailMesh);
            try {
              const curve = new THREE.CatmullRomCurve3(trailPointsRef.current);
              const tubeGeo = new THREE.TubeGeometry(curve, 20, 0.014, 8, false);
              trailMesh = new THREE.Mesh(tubeGeo, trailMaterial);
              scene.add(trailMesh);
            } catch {
              // Ignore degenerate curve
            }
          }
        } else if (trailMesh) {
          scene.remove(trailMesh);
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
      className={`human-avatar-stage-wrap ${isFullscreen ? 'fixed inset-0 z-50 bg-[#0a0d14]' : ''}`}
      style={{
        position: isFullscreen ? 'fixed' : 'relative',
        width: '100%',
        height: '100%',
        minHeight: isFullscreen ? '100vh' : '480px',
      }}
    >
      {/* Three.js WebGL 3D Mount Container */}
      <div
        ref={mountRef}
        style={{ width: '100%', height: '100%', cursor: 'grab' }}
        title="Click & Drag to rotate 3D Avatar (360°), Scroll to zoom"
      />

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
            Loading Photorealistic 3D Human Avatar...
          </span>
        </div>
      )}

      {/* Top Controls: 3D Camera Angles & Presets */}
      <div
        className="avatar-perspective-controls"
        style={{
          position: 'absolute',
          top: 12,
          left: 12,
          zIndex: 15,
          display: 'flex',
          gap: 6,
          flexWrap: 'wrap',
        }}
      >
        <button
          type="button"
          className={`perspective-toggle-btn ${activePreset === 'front' ? 'active' : ''}`}
          onClick={() => applyCameraPreset('front')}
          title="Front Broadcaster View"
        >
          <Eye size={12} className="text-cyan" />
          <span>Front</span>
        </button>

        <button
          type="button"
          className={`perspective-toggle-btn ${activePreset === 'tutor_45' ? 'active' : ''}`}
          onClick={() => applyCameraPreset('tutor_45')}
          title="45° Tutor Depth View (Best for Finger Clearance)"
        >
          <Compass size={12} className="text-cyan" />
          <span>45° Depth</span>
        </button>

        <button
          type="button"
          className={`perspective-toggle-btn ${activePreset === 'first_person' ? 'active' : ''}`}
          onClick={() => {
            applyCameraPreset('first_person');
            if (onToggleViewMode) onToggleViewMode();
          }}
          title="First-Person 'My Hands' View"
        >
          <Layers size={12} className="text-cyan" />
          <span>My View (POV)</span>
        </button>

        <button
          type="button"
          className={`perspective-toggle-btn ${activePreset === 'hand_zoom' ? 'active' : ''}`}
          onClick={() => applyCameraPreset('hand_zoom')}
          title="Close-Up Hand Articulation Zoom"
        >
          <ZoomIn size={12} className="text-cyan" />
          <span>Hand Zoom</span>
        </button>

        <button
          type="button"
          className={`lens-toggle-btn ${showMotionTrail ? 'active' : ''}`}
          onClick={() => setShowMotionTrail((s) => !s)}
          title="Toggle 3D Motion Flow Ribbon"
        >
          <Sparkles size={12} />
          <span>Flow Trail</span>
        </button>

        <button
          type="button"
          className={`lens-toggle-btn ${showLinguisticHUD ? 'active' : ''}`}
          onClick={() => setShowLinguisticHUD((s) => !s)}
          title="Toggle Linguistic Parameter Breakdown Card"
        >
          <Info size={12} />
          <span>Parameters</span>
        </button>

        <button
          type="button"
          className="lens-toggle-btn"
          onClick={() => setIsFullscreen((f) => !f)}
          title={isFullscreen ? 'Exit Fullscreen' : 'Fullscreen Avatar'}
        >
          {isFullscreen ? <Minimize2 size={12} /> : <Maximize2 size={12} />}
          <span>{isFullscreen ? 'Exit' : 'Full'}</span>
        </button>
      </div>

      {/* Floating 360° Orbit Helper Hint */}
      <div
        style={{
          position: 'absolute',
          top: 14,
          right: 14,
          background: 'rgba(15, 23, 42, 0.75)',
          backdropFilter: 'blur(10px)',
          border: '1px solid rgba(255, 255, 255, 0.12)',
          padding: '4px 8px',
          borderRadius: '6px',
          fontSize: '10px',
          color: '#94a3b8',
          display: 'flex',
          alignItems: 'center',
          gap: '4px',
          pointerEvents: 'none',
        }}
      >
        <Move size={11} className="text-cyan" />
        <span>360° Drag & Scroll to Zoom</span>
      </div>

      {/* Linguistic Sign Parameters Breakdown HUD (Stokoe Notation for Comprehensibility) */}
      {showLinguisticHUD && (
        <div
          className="stokoe-parameters-card"
          style={{
            position: 'absolute',
            bottom: 58,
            left: 14,
            background: 'rgba(10, 14, 23, 0.90)',
            backdropFilter: 'blur(16px)',
            border: '1px solid rgba(56, 189, 248, 0.25)',
            boxShadow: '0 8px 24px rgba(0, 0, 0, 0.65)',
            borderRadius: '10px',
            padding: '8px 12px',
            fontSize: '11px',
            color: '#e2e8f0',
            maxWidth: '300px',
            zIndex: 12,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 4 }}>
            <span style={{ fontSize: '10px', fontWeight: 700, color: '#38bdf8', letterSpacing: '0.05em', textTransform: 'uppercase' }}>
              ISL Sign Parameters
            </span>
            <span style={{ fontSize: '9px', background: 'rgba(56, 189, 248, 0.15)', color: '#38bdf8', padding: '1px 5px', borderRadius: '4px' }}>
              {dualHanded ? 'Dual-Handed' : 'Single-Hand'}
            </span>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
            <div>
              <span style={{ color: '#94a3b8' }}>Handshape: </span>
              <strong style={{ color: '#f8fafc' }}>{activePose.rHandShape || 'Articulated Fingers'}</strong>
            </div>
            <div>
              <span style={{ color: '#94a3b8' }}>Expression (NMM): </span>
              <span style={{ color: '#fbbf24', textTransform: 'capitalize' }}>
                {activePose.facialExpression || 'Neutral'} ({activePose.mouthShape || 'smile'})
              </span>
            </div>
            {activePose.description && (
              <div style={{ fontSize: '10px', color: '#94a3b8', borderTop: '1px solid rgba(255,255,255,0.08)', paddingTop: 4, marginTop: 2 }}>
                {activePose.description}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Active Gesture HUD Title Banner */}
      <div className="human-avatar-bottom-tag">
        <div className="avatar-tag-left">
          <span className="interpreter-avatar-beacon" />
          <span className="interpreter-name">HumanForge · Realistic 3D ISL Interpreter</span>
        </div>
        <div className="avatar-tag-right">
          <span className="current-sign-label">{activePose.label || currentSign}</span>
        </div>
      </div>
    </div>
  );
};
