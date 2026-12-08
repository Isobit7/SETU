import { useEffect, useRef, useState, useCallback } from 'react';
import type {
  ActiveModelType,
  BufferInsertionMode,
  CameraStatus,
  DomainType,
  FacialIntentType,
  FacialMeaningMode,
  HeadSensitivityPreset,
  HistoryItem,
  RecognitionPayload,
} from '../types';
import { ApiService } from '../services/apiService';
import {
  edgeOnnxEngine,
  extractDualHand126d,
  translateEdgeTokensLocally,
} from '../services/edgeOnnxInference';

const CALIBRATION_STORAGE_KEY = 'setu_rest_y_calibration';
const CONSENT_STORAGE_KEY = 'setu_feedback_consent';

const DOMAIN_QUICK_SUGGESTIONS: Record<DomainType, string[]> = {
  general: ['HELLO', 'THANK_YOU', 'WATER', 'HELP', 'PLEASE'],
  healthcare: ['DOCTOR', 'PAIN', 'MEDICINE', 'EMERGENCY', 'WATER'],
  banking: ['BANK', 'ACCOUNT', 'MONEY', 'DEPOSIT', 'SIGNATURE'],
};

function readStoredRestY(): number {
  try {
    const raw = window.localStorage.getItem(CALIBRATION_STORAGE_KEY);
    const parsed = raw ? Number(raw) : NaN;
    if (!Number.isNaN(parsed) && parsed >= 0.5 && parsed <= 0.95) return parsed;
  } catch {
    // ignore storage failures
  }
  return 0.88;
}

function readStoredConsent(): boolean {
  try {
    return window.localStorage.getItem(CONSENT_STORAGE_KEY) === 'true';
  } catch {
    return false;
  }
}

const HEAD_THRESHOLD_PRESETS: Record<HeadSensitivityPreset, { scale: number; min_frequency_hz: number }> = {
  relaxed: { scale: 0.85, min_frequency_hz: 0.65 },
  balanced: { scale: 1.15, min_frequency_hz: 0.85 },
  strict: { scale: 1.45, min_frequency_hz: 1.05 },
};

interface UseRecognitionStreamProps {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  fpsLimit?: number;
  confidenceThreshold?: number;
  bufferInsertionMode?: BufferInsertionMode;
  headSensitivity?: HeadSensitivityPreset;
  onPredictionChange?: (pred: RecognitionPayload) => void;
  isFramingGated?: boolean;
}

export function useRecognitionStream({
  videoRef,
  fpsLimit = 28,
  confidenceThreshold = 0.55,
  bufferInsertionMode = 'head_nod',
  headSensitivity = 'balanced',
  onPredictionChange,
  isFramingGated = false,
}: UseRecognitionStreamProps) {
  const [cameraStatus, setCameraStatus] = useState<CameraStatus>('idle');
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [isBackendConnected, setIsBackendConnected] = useState<boolean>(false);
  const [activeModel, setActiveModel] = useState<ActiveModelType>('unified');
  const [currentResult, setCurrentResult] = useState<RecognitionPayload | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const lastFeatureVectorRef = useRef<number[] | null>(null);
  const [selectedCameraId, setSelectedCameraId] = useState<string>('');
  const [availableCameras, setAvailableCameras] = useState<MediaDeviceInfo[]>([]);
  const [activeDomain, setActiveDomain] = useState<DomainType>('general');
  const [objectDetectionEnabled, setObjectDetectionEnabled] = useState<boolean>(false);
  const [edgeOfflineMode, setEdgeOfflineMode] = useState<boolean>(false);
  const [calibratedRestY, setCalibratedRestY] = useState<number>(() => readStoredRestY());
  const [feedbackConsent, setFeedbackConsentState] = useState<boolean>(() => readStoredConsent());
  const [facialMeaningMode, setFacialMeaningModeState] = useState<FacialMeaningMode>('auto');
  const facialMeaningModeRef = useRef<FacialMeaningMode>('auto');

  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimeoutRef = useRef<number | null>(null);
  const reconnectAttemptsRef = useRef<number>(0);
  const isMountedRef = useRef<boolean>(true);
  const isStoppedManuallyRef = useRef<boolean>(false);
  const streamRef = useRef<MediaStream | null>(null);
  const frameCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const animFrameIdRef = useRef<number | null>(null);
  const lastFrameSentTimeRef = useRef<number>(0);
  const waitingForResponseRef = useRef<boolean>(false);
  const isEncodingRef = useRef<boolean>(false);
  const edgeBusyRef = useRef<boolean>(false);
  const edgeTokensRef = useRef<string[]>([]);
  const lastRecordedSignRef = useRef<string>('');
  const candidateStreakRef = useRef<{ sign: string; count: number }>({ sign: '', count: 0 });
  const lastCommittedSignRef = useRef<string>('');
  const lastCommittedTimeRef = useRef<number>(0);
  const hadIdleBaselineRef = useRef<boolean>(true);
  const isPausedRef = useRef<boolean>(false);
  const activeModelRef = useRef<ActiveModelType>('unified');
  const lastUiResultRef = useRef<RecognitionPayload | null>(null);
  const lastUiFlushTimeRef = useRef<number>(0);
  const confidenceThresholdRef = useRef<number>(confidenceThreshold);
  const bufferModeRef = useRef<BufferInsertionMode>(bufferInsertionMode);
  const headSensitivityRef = useRef<HeadSensitivityPreset>(headSensitivity);
  const activeDomainRef = useRef<DomainType>('general');
  const objectDetectionRef = useRef<boolean>(false);
  const edgeOfflineModeRef = useRef<boolean>(false);
  const calibratedRestYRef = useRef<number>(calibratedRestY);
  const feedbackConsentRef = useRef<boolean>(feedbackConsent);
  const onPredictionChangeRef = useRef<((pred: RecognitionPayload) => void) | undefined>(onPredictionChange);
  const isFramingGatedRef = useRef<boolean>(isFramingGated);

  // Latest raw prediction ref
  const latestResultRef = useRef<RecognitionPayload | null>(null);

  useEffect(() => {
    activeModelRef.current = activeModel;
  }, [activeModel]);

  useEffect(() => {
    bufferModeRef.current = bufferInsertionMode;
    headSensitivityRef.current = headSensitivity;
  }, [bufferInsertionMode, headSensitivity]);

  useEffect(() => {
    confidenceThresholdRef.current = confidenceThreshold;
  }, [confidenceThreshold]);

  useEffect(() => {
    onPredictionChangeRef.current = onPredictionChange;
  }, [onPredictionChange]);

  useEffect(() => {
    isFramingGatedRef.current = isFramingGated;
  }, [isFramingGated]);

  // Dynamically push updated confidence threshold to active WebSocket session
  useEffect(() => {
    confidenceThresholdRef.current = confidenceThreshold;
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: 'set_threshold', threshold: confidenceThreshold }));
    }
  }, [confidenceThreshold]);

  const handlePredictionPacket = useCallback((data: RecognitionPayload) => {
    latestResultRef.current = data;
    if (onPredictionChangeRef.current) {
      onPredictionChangeRef.current(data);
    }

    const nowMs = performance.now();
    const prevUi = lastUiResultRef.current;
    const uiChanged =
      !prevUi ||
      prevUi.label !== data.label ||
      prevUi.display_name !== data.display_name ||
      prevUi.is_known_sign !== data.is_known_sign ||
      prevUi.hand_detected !== data.hand_detected ||
      prevUi.sentence_buffer !== data.sentence_buffer ||
      prevUi.translated_text !== data.translated_text ||
      prevUi.guidance !== data.guidance ||
      prevUi.facial_intent !== data.facial_intent ||
      prevUi.facial_explanation !== data.facial_explanation ||
      prevUi.fused_multimodal_text !== data.fused_multimodal_text ||
      Boolean(prevUi.lighting?.enhanced) !== Boolean(data.lighting?.enhanced) ||
      Boolean(prevUi.disambiguation?.active) !== Boolean(data.disambiguation?.active) ||
      prevUi.disambiguation?.hovered_hand !== data.disambiguation?.hovered_hand ||
      Math.round((prevUi.confidence ?? 0) * 50) !== Math.round((data.confidence ?? 0) * 50) ||
      (prevUi.detected_objects?.length ?? 0) !== (data.detected_objects?.length ?? 0) ||
      nowMs - lastUiFlushTimeRef.current >= 220;

    if (uiChanged) {
      lastUiResultRef.current = data;
      lastUiFlushTimeRef.current = nowMs;
      setCurrentResult(data);
    }
    if (data.landmarks) {
      const hPay: { landmarks: { x: number; y: number; z: number }[]; handedness?: string }[] = [];
      if (data.landmarks.left_hand?.length === 21) {
        hPay.push({ landmarks: data.landmarks.left_hand, handedness: 'Left' });
      }
      if (data.landmarks.right_hand?.length === 21) {
        hPay.push({ landmarks: data.landmarks.right_hand, handedness: 'Right' });
      }
      if (hPay.length > 0) {
        lastFeatureVectorRef.current = Array.from(extractDualHand126d(hPay));
      }
    }

    const isHand = data.hand_detected ?? false;
    const noSignProb = data.probabilities?.['no_sign'] ?? 0;
    const isKnown = data.is_known_sign ?? false;
    const label = data.label ?? '';

    if (!isHand || label === 'no_sign' || label === 'unknown' || label === 'Awaiting Sign Input' || label === 'RESTING' || noSignProb > 0.70) {
      hadIdleBaselineRef.current = true;
      candidateStreakRef.current = { sign: '', count: 0 };
      return;
    }

    if (isKnown && label) {
      const requiredStreak = data.required_streak ?? 2;
      const activeMinThreshold = confidenceThresholdRef.current;

      if ((data.confidence || 0) >= activeMinThreshold) {
        if (candidateStreakRef.current.sign === label) {
          candidateStreakRef.current.count += 1;
        } else {
          candidateStreakRef.current = { sign: label, count: 1 };
        }

        if (candidateStreakRef.current.count >= requiredStreak) {
          const now = Date.now();
          const timeSinceLast = now - lastCommittedTimeRef.current;
          const isSameSign = label === lastCommittedSignRef.current;

          const canCommit = isSameSign
            ? timeSinceLast >= 900 && hadIdleBaselineRef.current
            : true;

          if (canCommit && !isFramingGatedRef.current) {
            if (data.require_head_nod_confirm && !data.display_name?.includes('✓')) {
              // Waiting for deliberate head-nod confirmation before adding to session history
            } else {
              lastCommittedSignRef.current = label;
              lastCommittedTimeRef.current = now;
              hadIdleBaselineRef.current = false;

              const cleanText = (data.display_name || label.toUpperCase()).replace('✓ ', '').replace(' (Confirmed)', '').trim();
              const newItem: HistoryItem = {
                id: `${Date.now()}-${Math.random().toString(36).substr(2, 4)}`,
                timestamp: new Date(),
                signKey: label,
                text: cleanText,
                confidence: data.confidence || 0,
              };
              setHistory((prev) => [newItem, ...prev.slice(0, 49)]);
            }
          }
        }
      } else {
        candidateStreakRef.current = { sign: '', count: 0 };
      }
    }
  }, []);

  // Initialize offscreen helper canvas for frame capture at full 640x480 for crisp MediaPipe landmark resolution
  useEffect(() => {
    const canvas = document.createElement('canvas');
    canvas.width = 640;
    canvas.height = 480;
    frameCanvasRef.current = canvas;
  }, []);

  // Fetch available cameras
  const refreshDevices = useCallback(async () => {
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
      const devices = await navigator.mediaDevices.enumerateDevices();
      const videoDevices = devices.filter((d) => d.kind === 'videoinput');
      setAvailableCameras(videoDevices);
      if (videoDevices.length > 0 && !selectedCameraId) {
        setSelectedCameraId(videoDevices[0].deviceId);
      }
    } catch (err) {
      console.warn('Could not enumerate devices:', err);
    }
  }, [selectedCameraId]);

  // Proactively enumerate video devices on mount and listen for hardware changes
  useEffect(() => {
    let active = true;
    const syncDevices = async () => {
      try {
        if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
        const devices = await navigator.mediaDevices.enumerateDevices();
        if (!active) return;
        const videoDevices = devices.filter((d) => d.kind === 'videoinput');
        setAvailableCameras(videoDevices);
        if (videoDevices.length > 0 && !selectedCameraId) {
          setSelectedCameraId(videoDevices[0].deviceId);
        }
      } catch (err) {
        console.warn('Could not enumerate devices:', err);
      }
    };
    void syncDevices();
    if (typeof navigator !== 'undefined' && navigator.mediaDevices && 'addEventListener' in navigator.mediaDevices) {
      const handleDeviceChange = () => void syncDevices();
      navigator.mediaDevices.addEventListener('devicechange', handleDeviceChange);
      return () => {
        active = false;
        navigator.mediaDevices.removeEventListener('devicechange', handleDeviceChange);
      };
    }
    return () => {
      active = false;
    };
  }, [selectedCameraId]);

  const connectWebSocketRef = useRef<() => void>(() => { });

  // Connect WebSocket to FastAPI backend with bounded exponential backoff auto-reconnect
  const connectWebSocket = useCallback(() => {
    if (wsRef.current && (wsRef.current.readyState === WebSocket.OPEN || wsRef.current.readyState === WebSocket.CONNECTING)) {
      return;
    }

    if (reconnectTimeoutRef.current) {
      clearTimeout(reconnectTimeoutRef.current);
      reconnectTimeoutRef.current = null;
    }

    const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${wsProtocol}//${window.location.hostname}:8000/api/v1/ws/recognize?model=${activeModel}&threshold=${confidenceThresholdRef.current}`;

    try {
      const ws = new WebSocket(wsUrl);
      ws.binaryType = 'arraybuffer';
      wsRef.current = ws;

      const scheduleReconnect = () => {
        if (!isMountedRef.current || isStoppedManuallyRef.current) return;
        if (reconnectTimeoutRef.current) {
          clearTimeout(reconnectTimeoutRef.current);
          reconnectTimeoutRef.current = null;
        }
        // Exponential backoff: starting at 1000ms, doubling up to 10000ms max
        const attempt = reconnectAttemptsRef.current;
        const delay = Math.min(1000 * Math.pow(2, attempt), 10000);
        reconnectAttemptsRef.current += 1;
        reconnectTimeoutRef.current = window.setTimeout(() => {
          if (isMountedRef.current && !isStoppedManuallyRef.current) {
            connectWebSocketRef.current();
          }
        }, delay);
      };

      ws.onopen = () => {
        if (!isMountedRef.current) {
          ws.close();
          return;
        }
        waitingForResponseRef.current = false;
        isEncodingRef.current = false;
        setIsBackendConnected(true);
        setErrorMessage(null);
        reconnectAttemptsRef.current = 0;
        if (reconnectTimeoutRef.current) {
          clearTimeout(reconnectTimeoutRef.current);
          reconnectTimeoutRef.current = null;
        }
        // Sync active model, confidence threshold, buffer mode, head-movement thresholds, domain, objects, and calibration
        const ht = HEAD_THRESHOLD_PRESETS[headSensitivityRef.current];
        ws.send(JSON.stringify({ action: 'set_model', model: activeModel }));
        ws.send(JSON.stringify({ action: 'set_threshold', threshold: confidenceThresholdRef.current }));
        ws.send(JSON.stringify({ action: 'set_buffer_mode', mode: bufferModeRef.current }));
        ws.send(JSON.stringify({ action: 'set_head_threshold', scale: ht.scale, min_frequency_hz: ht.min_frequency_hz }));
        ws.send(JSON.stringify({ action: 'set_domain', domain: activeDomainRef.current }));
        ws.send(JSON.stringify({ action: 'set_object_detection', enabled: objectDetectionRef.current }));
        ws.send(JSON.stringify({ action: 'set_calibration', rest_y: calibratedRestYRef.current }));
        ws.send(JSON.stringify({ action: 'set_facial_meaning_mode', mode: facialMeaningModeRef.current }));
      };

      ws.onmessage = (event) => {
        waitingForResponseRef.current = false;
        try {
          const data: RecognitionPayload = JSON.parse(event.data);
          if (data.type === 'prediction') {
            handlePredictionPacket(data);
          } else if (data.type === 'info') {
            if (
              data.sentence_buffer !== undefined ||
              data.translated_text !== undefined ||
              data.facial_intent !== undefined
            ) {
              setCurrentResult((prev) => ({
                ...(prev || { type: 'info' }),
                ...data,
                type: prev?.type || 'prediction',
              }));
            }
          } else if (data.type === 'error') {
            setErrorMessage(data.message || 'Recognition error from backend');
          }
        } catch (e) {
          console.error('Failed to parse WebSocket message:', e);
        }
      };

      ws.onclose = () => {
        if (!isMountedRef.current) return;
        setIsBackendConnected(false);
        waitingForResponseRef.current = false;
        isEncodingRef.current = false;
        wsRef.current = null;
        scheduleReconnect();
      };

      ws.onerror = () => {
        if (!isMountedRef.current) return;
        setIsBackendConnected(false);
        waitingForResponseRef.current = false;
        isEncodingRef.current = false;
        setErrorMessage('Cannot connect to SETU Recognition Backend at ws://localhost:8000. Reconnecting...');
        if (!wsRef.current || wsRef.current.readyState === WebSocket.CLOSED) {
          scheduleReconnect();
        }
      };
    } catch (e) {
      if (isMountedRef.current) {
        setIsBackendConnected(false);
        setErrorMessage(`WebSocket initialization error: ${e}`);
      }
    }
  }, [activeModel, handlePredictionPacket]);

  // Request camera and begin streaming
  const startCamera = useCallback(async () => {
    setErrorMessage(null);
    setCameraStatus('requesting');
    isStoppedManuallyRef.current = false;
    reconnectAttemptsRef.current = 0;

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraStatus('no_camera');
      setErrorMessage('Your browser does not support webcam capture (navigator.mediaDevices is unavailable).');
      return;
    }

    try {
      let stream: MediaStream | null = null;

      // Tier 1: Request HD 720p@30fps for crisp finger contour geometry
      try {
        const tier1Constraints: MediaStreamConstraints = {
          video: selectedCameraId
            ? { deviceId: { ideal: selectedCameraId }, width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } }
            : { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
          audio: false,
        };
        stream = await navigator.mediaDevices.getUserMedia(tier1Constraints);
      } catch (tier1Err) {
        console.warn('Tier 1 camera constraints failed, attempting relaxed 640x480 constraints:', tier1Err);
      }

      // Tier 2: Try basic ideal 640x480 without deviceId or facingMode
      if (!stream) {
        try {
          stream = await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 640 }, height: { ideal: 480 } },
            audio: false,
          });
        } catch (tier2Err) {
          console.warn('Tier 2 camera constraints failed, attempting universal raw video fallback:', tier2Err);
        }
      }

      // Tier 3: Universal unconstrained video fallback (guaranteed to acquire HP True Vision FHD and USB webcams)
      if (!stream) {
        stream = await navigator.mediaDevices.getUserMedia({
          video: true,
          audio: false,
        });
      }

      streamRef.current = stream;

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }

      setCameraStatus('detecting');
      isPausedRef.current = false;
      refreshDevices();

      // Ensure WebSocket connection is live
      if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
        connectWebSocket();
      }
    } catch (err: any) {
      if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
        setCameraStatus('permission_denied');
        setErrorMessage('Camera access was denied. Please click the camera/lock icon in your browser URL bar and choose "Allow".');
      } else if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
        setCameraStatus('no_camera');
        setErrorMessage('No camera device detected. Please verify your webcam is connected and not disabled.');
      } else if (err.name === 'NotReadableError' || err.name === 'TrackStartError') {
        setCameraStatus('error');
        setErrorMessage('Camera is currently in use by another application (e.g. Zoom, Teams, or another browser tab). Please close other apps and retry.');
      } else {
        setCameraStatus('error');
        setErrorMessage(`Camera error: ${err.message || err.name}`);
      }
    }
  }, [connectWebSocket, refreshDevices, selectedCameraId, videoRef]);

  // If browser already has granted camera permission, auto-start camera on mount
  useEffect(() => {
    let isCancelled = false;
    if (typeof navigator !== 'undefined' && 'permissions' in navigator && navigator.permissions.query) {
      navigator.permissions
        .query({ name: 'camera' as any })
        .then((perm) => {
          if (!isCancelled && perm.state === 'granted') {
            startCamera();
          }
        })
        .catch(() => { });
    }
    return () => {
      isCancelled = true;
    };
  }, [startCamera]);

  // Stop camera stream & release resources
  const stopCamera = useCallback(() => {
    isStoppedManuallyRef.current = true;
    if (reconnectTimeoutRef.current) {
      clearTimeout(reconnectTimeoutRef.current);
      reconnectTimeoutRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => {
        track.stop();
        track.enabled = false;
      });
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    if (animFrameIdRef.current) {
      cancelAnimationFrame(animFrameIdRef.current);
      animFrameIdRef.current = null;
    }
    setCameraStatus('stopped');
    latestResultRef.current = null;
    setCurrentResult(null);
    waitingForResponseRef.current = false;
    isEncodingRef.current = false;
  }, [videoRef]);

  // Pause / Resume
  const pauseDetection = useCallback(() => {
    isPausedRef.current = true;
    setCameraStatus('paused');
  }, []);

  const resumeDetection = useCallback(() => {
    isPausedRef.current = false;
    setCameraStatus('detecting');
  }, []);

  // Reset transient buffers
  const resetSession = useCallback(() => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: 'reset' }));
    }
    lastRecordedSignRef.current = '';
    candidateStreakRef.current = { sign: '', count: 0 };
    lastCommittedSignRef.current = '';
    lastCommittedTimeRef.current = 0;
    hadIdleBaselineRef.current = true;
    latestResultRef.current = null;
    setCurrentResult(null);
  }, []);

  // Clear sentence buffer on server or locally in Edge mode
  const clearSentence = useCallback(() => {
    edgeTokensRef.current = [];
    edgeOnnxEngine.resetTracking();
    edgeOnnxEngine.resetFacialSentence();
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: 'clear_sentence' }));
    } else {
      setCurrentResult((prev) =>
        prev
          ? {
            ...prev,
            sentence_buffer: '',
            sentence_tokens: [],
            translated_text: '',
            facial_intent: 'neutral',
            facial_override_active: false,
          }
          : null
      );
    }
  }, []);

  // Backspace last token/character on server or locally in Edge mode
  const backspaceSentence = useCallback(() => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: 'backspace' }));
    } else if (edgeTokensRef.current.length > 0) {
      edgeTokensRef.current = edgeTokensRef.current.slice(0, -1);
      const joined = edgeTokensRef.current.join(' ');
      setCurrentResult((prev) =>
        prev
          ? {
            ...prev,
            sentence_buffer: joined,
            sentence_tokens: [...edgeTokensRef.current],
            translated_text: '',
            translations: undefined,
          }
          : null
      );
    }
  }, []);

  // Finalize current word boundary (Space key) on server or locally in Edge mode
  const addSpaceSentence = useCallback(() => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: 'add_space' }));
    } else if (edgeTokensRef.current.length > 0) {
      const joined = edgeTokensRef.current.join(' ');
      setCurrentResult((prev) =>
        prev
          ? {
            ...prev,
            sentence_buffer: joined,
            sentence_tokens: [...edgeTokensRef.current],
            translated_text: '',
            translations: undefined,
          }
          : null
      );
    }
  }, []);

  // Clear translation history
  const clearHistory = useCallback(() => {
    setHistory([]);
  }, []);

  // Frame streaming loop (WebSocket backend + automatic/explicit Edge ONNX fallback)
  useEffect(() => {
    const intervalMs = 1000 / fpsLimit;

    const processFrame = () => {
      const now = performance.now();
      const video = videoRef.current;
      const canvas = frameCanvasRef.current;
      const ws = wsRef.current;
      const wsReady = Boolean(ws && ws.readyState === WebSocket.OPEN);
      const wsConnecting = Boolean(ws && ws.readyState === WebSocket.CONNECTING);
      const useEdgeMode = edgeOfflineModeRef.current || (!wsReady && !wsConnecting);

      if (cameraStatus === 'detecting' && video && streamRef.current && video.srcObject !== streamRef.current) {
        video.srcObject = streamRef.current;
        void video.play().catch(() => { });
      }

      if (cameraStatus === 'detecting' && !isPausedRef.current && video && video.readyState >= 2) {
        if (!useEdgeMode && canvas && ws) {
          const isStaleLock = waitingForResponseRef.current && (now - lastFrameSentTimeRef.current > 1500);
          if (
            now - lastFrameSentTimeRef.current >= intervalMs &&
            !isEncodingRef.current &&
            ws.bufferedAmount < 65536 &&
            (!waitingForResponseRef.current || isStaleLock)
          ) {
            lastFrameSentTimeRef.current = now;
            waitingForResponseRef.current = true;

            if (video.videoWidth > 0 && video.videoHeight > 0) {
              const maxDim = 640;
              let targetW = 640;
              let targetH = 480;
              if (video.videoWidth >= video.videoHeight) {
                targetW = maxDim;
                targetH = Math.round((video.videoHeight / video.videoWidth) * maxDim);
              } else {
                targetH = maxDim;
                targetW = Math.round((video.videoWidth / video.videoHeight) * maxDim);
              }
              if (canvas.width !== targetW || canvas.height !== targetH) {
                canvas.width = targetW;
                canvas.height = targetH;
              }
            }

            const ctx = canvas.getContext('2d');
            if (ctx) {
              isEncodingRef.current = true;
              ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
              canvas.toBlob(
                (blob) => {
                  isEncodingRef.current = false;
                  try {
                    if (blob && ws.readyState === WebSocket.OPEN) {
                      ws.send(blob);
                      return;
                    }
                  } catch {
                    // Fall through to release in-flight lock on socket send error
                  }
                  waitingForResponseRef.current = false;
                },
                'image/jpeg',
                0.82
              );
            } else {
              waitingForResponseRef.current = false;
            }
          }
        } else if (useEdgeMode && !edgeBusyRef.current && now - lastFrameSentTimeRef.current >= Math.max(intervalMs, 55)) {
          edgeBusyRef.current = true;
          lastFrameSentTimeRef.current = now;
          void edgeOnnxEngine
            .predictVideoFrame(video, {
              activeModel: activeModelRef.current,
              confidenceThreshold: confidenceThresholdRef.current,
              restY: calibratedRestYRef.current,
            })
            .then((edgePayload) => {
              if (!isMountedRef.current) return;
              const stableTok = edgeOnnxEngine.consumeStableToken(edgePayload);
              if (stableTok) {
                edgeTokensRef.current = [...edgeTokensRef.current, stableTok];
              }
              const joined = edgeTokensRef.current.join(' ');
              const localEn = translateEdgeTokensLocally(edgeTokensRef.current);
              edgePayload.translated_text = localEn;
              edgePayload.translations = { ...(edgePayload.translations || {}), en: localEn };
              handlePredictionPacket({
                ...edgePayload,
                active_domain: activeDomainRef.current,
                domain_suggestions: DOMAIN_QUICK_SUGGESTIONS[activeDomainRef.current],
                sentence_tokens: [...edgeTokensRef.current],
                sentence_buffer: joined,
              });
            })
            .catch(() => {
              // Edge WASM runtime warming up or unavailable in test environment
            })
            .finally(() => {
              edgeBusyRef.current = false;
            });
        }
      }

      animFrameIdRef.current = requestAnimationFrame(processFrame);
    };

    animFrameIdRef.current = requestAnimationFrame(processFrame);

    return () => {
      if (animFrameIdRef.current) {
        cancelAnimationFrame(animFrameIdRef.current);
      }
    };
  }, [cameraStatus, fpsLimit, videoRef, handlePredictionPacket]);

  // Switch active classifier model
  const switchModel = useCallback((newModel: ActiveModelType) => {
    setActiveModel(newModel);
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: 'set_model', model: newModel, threshold: confidenceThresholdRef.current }));
    }
  }, []);

  // Resolve low-margin sign choice
  const resolveDisambiguation = useCallback((selectedLabel: string) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: 'resolve_disambiguation', selected: selectedLabel }));
    }
  }, []);

  // Accept predictive phrase suggestion or Domain quick-pick token
  const acceptPrediction = useCallback((phrase: string) => {
    const cleaned = phrase.trim();
    if (!cleaned) return;
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: 'accept_prediction', phrase: cleaned }));
    } else {
      edgeTokensRef.current = [...edgeTokensRef.current, cleaned.toUpperCase()];
      const joined = edgeTokensRef.current.join(' ');
      const localEn = translateEdgeTokensLocally(edgeTokensRef.current);
      setCurrentResult((prev) => ({
        ...(prev || { type: 'prediction' }),
        type: 'prediction',
        sentence_tokens: [...edgeTokensRef.current],
        sentence_buffer: joined,
        translated_text: localEn,
        translations: { en: localEn },
      }));
    }
  }, []);

  const setDomain = useCallback((domain: DomainType) => {
    setActiveDomain(domain);
    activeDomainRef.current = domain;
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: 'set_domain', domain }));
    }
    setCurrentResult((prev) =>
      prev
        ? {
          ...prev,
          active_domain: domain,
          domain_suggestions: DOMAIN_QUICK_SUGGESTIONS[domain],
        }
        : prev
    );
  }, []);

  const setObjectDetection = useCallback((enabled: boolean) => {
    setObjectDetectionEnabled(enabled);
    objectDetectionRef.current = enabled;
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: 'set_object_detection', enabled }));
    }
    setCurrentResult((prev) =>
      prev
        ? {
          ...prev,
          object_detection_enabled: enabled,
          detected_objects: enabled ? prev.detected_objects : [],
        }
        : prev
    );
  }, []);

  const setCalibration = useCallback((restY: number, calibrateFace = false) => {
    const clamped = Number(Math.max(0.5, Math.min(0.95, restY)).toFixed(3));
    setCalibratedRestY(clamped);
    calibratedRestYRef.current = clamped;
    try {
      window.localStorage.setItem(CALIBRATION_STORAGE_KEY, String(clamped));
    } catch {
      // ignore storage failures
    }
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(
        JSON.stringify({ action: 'set_calibration', rest_y: clamped, calibrate_face: calibrateFace })
      );
    }
  }, []);

  const setFacialMeaningMode = useCallback((mode: FacialMeaningMode) => {
    setFacialMeaningModeState(mode);
    facialMeaningModeRef.current = mode;
    edgeOnnxEngine.setFacialMeaningMode(mode);
    const wsOpen = Boolean(wsRef.current && wsRef.current.readyState === WebSocket.OPEN);
    if (wsOpen && wsRef.current) {
      wsRef.current.send(JSON.stringify({ action: 'set_facial_meaning_mode', mode }));
    }
    setCurrentResult((prev) =>
      prev
        ? {
          ...prev,
          facial_meaning_mode: mode,
          ...(!wsOpen ? { translated_text: '', translations: undefined } : {}),
          ...(mode === 'literal'
            ? {
              facial_intent: 'neutral' as FacialIntentType,
              facial_intent_confidence: 1,
              facial_explanation: 'Literal mode active (facial modifier off)',
              facial_override_active: false,
            }
            : {}),
        }
        : prev
    );
  }, []);

  const overrideFacialIntent = useCallback((intent: FacialIntentType | 'auto') => {
    edgeOnnxEngine.overrideFacialIntent(intent);
    if (intent !== 'auto') {
      setFacialMeaningModeState('auto');
      facialMeaningModeRef.current = 'auto';
    }
    const wsOpen = Boolean(wsRef.current && wsRef.current.readyState === WebSocket.OPEN);
    if (wsOpen && wsRef.current) {
      wsRef.current.send(JSON.stringify({ action: 'override_facial_intent', intent }));
    }
    setCurrentResult((prev) => ({
      ...(prev || { type: 'prediction' }),
      type: prev?.type || 'prediction',
      facial_meaning_mode: 'auto',
      facial_intent: intent === 'auto' ? 'neutral' : intent,
      facial_intent_confidence: 1,
      facial_override_active: intent !== 'auto',
      ...(!wsOpen ? { translated_text: '', translations: undefined } : {}),
      facial_explanation:
        intent === 'auto'
          ? 'Returned to automatic live facial detection'
          : `Manual selection: ${intent.replace('_', ' ')}`,
    }));
  }, []);

  const setEdgeOffline = useCallback((enabled: boolean) => {
    setEdgeOfflineMode(enabled);
    edgeOfflineModeRef.current = enabled;
    edgeOnnxEngine.resetTracking();
  }, []);

  const setFeedbackConsent = useCallback((enabled: boolean) => {
    setFeedbackConsentState(enabled);
    feedbackConsentRef.current = enabled;
    try {
      window.localStorage.setItem(CONSENT_STORAGE_KEY, String(enabled));
    } catch {
      // ignore storage failures
    }
  }, []);

  const toggleBookmarkHistory = useCallback((id: string) => {
    setHistory((prev) =>
      prev.map((item) =>
        item.id === id ? { ...item, isBookmarked: !item.isBookmarked } : item
      )
    );
  }, []);

  const sendSetMirror = useCallback((mirrored: boolean) => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ action: 'set_mirror', mirrored }));
    }
  }, []);

  const sendSetContextPrior = useCallback((enabled: boolean) => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ action: 'set_context_prior', enabled }));
    }
  }, []);

  const submitCorrectionFeedback = useCallback(async (label: string, predictedLabel?: string) => {
    if (!feedbackConsentRef.current) {
      return { success: false, message: 'Enable feedback consent ("Improve AI") first.' };
    }
    let feat126 = lastFeatureVectorRef.current;
    if (!feat126 && currentResult?.landmarks) {
      const handsPayload: { landmarks: { x: number; y: number; z: number }[]; handedness?: string }[] = [];
      if (currentResult.landmarks.left_hand?.length === 21) {
        handsPayload.push({ landmarks: currentResult.landmarks.left_hand, handedness: 'Left' });
      }
      if (currentResult.landmarks.right_hand?.length === 21) {
        handsPayload.push({ landmarks: currentResult.landmarks.right_hand, handedness: 'Right' });
      }
      if (handsPayload.length > 0) {
        feat126 = Array.from(extractDualHand126d(handsPayload));
      }
    }
    return ApiService.submitFeedback({
      label,
      predicted_label: predictedLabel,
      feature_vector: feat126 ?? undefined,
      source: 'user_ui_correction',
      user_consent: true,
    });
  }, []);

  // Set buffer insertion mode ('auto' or 'head_nod')
  const setBufferMode = useCallback((mode: 'auto' | 'head_nod') => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: 'set_buffer_mode', mode }));
    }
  }, []);

  // Configure Head-Nod & Head-Shake amplitude/frequency threshold preset
  const setHeadThresholdPreset = useCallback((preset: HeadSensitivityPreset) => {
    headSensitivityRef.current = preset;
    const cfg = HEAD_THRESHOLD_PRESETS[preset];
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(
        JSON.stringify({
          action: 'set_head_threshold',
          scale: cfg.scale,
          min_frequency_hz: cfg.min_frequency_hz,
        })
      );
    }
  }, []);

  // Hands-free or manual Undo last token from sentence buffer
  const undoLastToken = useCallback(() => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: 'undo' }));
    }
  }, []);

  const initRef = useRef({ connectWebSocket, refreshDevices, stopCamera });
  useEffect(() => {
    initRef.current = { connectWebSocket, refreshDevices, stopCamera };
    connectWebSocketRef.current = connectWebSocket;
  }, [connectWebSocket, refreshDevices, stopCamera]);

  // Lifecycle initialization & cleanup
  useEffect(() => {
    isMountedRef.current = true;
    isStoppedManuallyRef.current = false;
    initRef.current.connectWebSocket();
    void initRef.current.refreshDevices();

    return () => {
      isMountedRef.current = false;
      isStoppedManuallyRef.current = true;
      if (reconnectTimeoutRef.current) {
        clearTimeout(reconnectTimeoutRef.current);
        reconnectTimeoutRef.current = null;
      }
      initRef.current.stopCamera();
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
    };
  }, []);

  return {
    cameraStatus,
    errorMessage,
    isBackendConnected,
    activeModel,
    switchModel,
    currentResult,
    latestResultRef,
    history,
    availableCameras,
    selectedCameraId,
    setSelectedCameraId,
    startCamera,
    stopCamera,
    pauseDetection,
    resumeDetection,
    resetSession,
    clearSentence,
    backspaceSentence,
    addSpaceSentence,
    clearHistory,
    setErrorMessage,
    resolveDisambiguation,
    acceptPrediction,
    setBufferMode,
    setHeadThresholdPreset,
    undoLastToken,
    activeDomain,
    setDomain,
    objectDetectionEnabled,
    setObjectDetection,
    calibratedRestY,
    setCalibration,
    facialMeaningMode,
    setFacialMeaningMode,
    overrideFacialIntent,
    edgeOfflineMode,
    setEdgeOffline,
    feedbackConsent,
    setFeedbackConsent,
    sendSetMirror,
    sendSetContextPrior,
    toggleBookmarkHistory,
    submitCorrectionFeedback,
  };
}
