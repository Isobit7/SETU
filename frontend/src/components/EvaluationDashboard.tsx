import React, { useEffect, useMemo, useState } from 'react';
import {
  BarChart3,
  Cpu,
  Layers,
  Zap,
  FileText,
  Clock,
  Printer,
  CheckCircle2,
  Info,
  ArrowLeft,
} from 'lucide-react';
import type { RecognitionPayload } from '../types';
import { ApiService, type ModelCatalogItem } from '../services/apiService';

export interface EvaluationDashboardProps {
  currentResult?: RecognitionPayload | null;
  onClose?: () => void;
  onOpenFactsheet?: () => void;
}

interface ModelMetric {
  id: string;
  name: string;
  shortName: string;
  architecture: string;
  featureDim: string;
  classesCount: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1Score: number;
  latencyMs: number;
  purpose: string;
  description: string;
  vivaHighlight: string;
}

const BENCHMARK_MODELS: ModelMetric[] = [
  {
    id: 'realsign',
    name: 'RealSign Unified Alphabet Classifier',
    shortName: 'Alphabet MLP (A–Z)',
    architecture: '3-Layer BatchNorm MLP (126 → 208 → 96 → 26)',
    featureDim: '126-D Dual-Hand Wrist-Normalized',
    classesCount: 26,
    accuracy: 94.5,
    precision: 94.6,
    recall: 94.5,
    f1Score: 94.5,
    latencyMs: 2.8,
    purpose: 'Fingerspelling individual letters across Indian Sign Language alphabet',
    description: 'Bimanual canonical alphabet recognition (A–Z) trained across 5 ISL datasets + ONNX edge export (197.7 KB).',
    vivaHighlight: 'Held-out 5-benchmark test: 94.53% overall (n=7,676) — 98.0% HF-ISL, 98.0% ISL-Master, 94.4% RealSign, 92.3% Static-ISL.',
  },
  {
    id: 'sequence_lstm',
    name: 'Continuous ISL Sequence BiLSTM',
    shortName: 'Sequence BiLSTM',
    architecture: '2-Layer BiLSTM (Hidden: 128, Dropout: 0.3)',
    featureDim: '328-D CSLR Kinematic Trajectory',
    classesCount: 7,
    accuracy: 91.7,
    precision: 92.1,
    recall: 91.7,
    f1Score: 91.8,
    latencyMs: 4.2,
    purpose: 'Continuous Sign Language Recognition (CSLR) for multi-frame conversational phrases',
    description: 'Temporal gesture classifier processing sliding kinetic windows with explicit neutral/no_sign rejection.',
    vivaHighlight: '91.67% held-out test accuracy and 100.0% across recorded genuine & resting no-sign sequences.',
  },
  {
    id: 'dynamic_master',
    name: 'Dynamic Master 53-Class ConvBiLSTM',
    shortName: 'Dynamic Master (53)',
    architecture: 'Residual Conv1D + 2-Layer BiLSTM + Attention',
    featureDim: '20×316-D Dual-Hand Position & Velocity',
    classesCount: 53,
    accuracy: 85.6,
    precision: 86.2,
    recall: 85.6,
    f1Score: 84.9,
    latencyMs: 3.9,
    purpose: 'Core continuous ISL words & greetings with temporal motion dynamics',
    description: 'High-accuracy spatiotemporal Residual Conv1D + BiLSTM classifier across 53 conversational ISL phrases.',
    vivaHighlight: 'Val: 91.35% | Held-out Test Top-1: 85.58%, Top-3: 97.12%, Top-5: 99.04% (n=104).',
  },
  {
    id: 'include',
    name: 'Unified Dynamic Archive (287 Signs)',
    shortName: 'Unified Dynamic (287)',
    architecture: 'Amrita BiLSTM + AI4Bharat INCLUDE Ensemble',
    featureDim: '158-D Hands + 134-D Body-Pose Stream',
    classesCount: 287,
    accuracy: 84.6,
    precision: 85.0,
    recall: 84.1,
    f1Score: 84.5,
    latencyMs: 14.5,
    purpose: 'Open-domain vocabulary merging 53 Amrita phrases and 263 INCLUDE concepts',
    description: 'Deduplicated 287-class ISL vocabulary merging 53 Amrita classes and 263 AI4Bharat INCLUDE concepts.',
    vivaHighlight: '29 overlapping signs deduplicated across 287 unique dynamic vocabulary signs.',
  },
  {
    id: 'facial_expression_nmm',
    name: 'Facial Expression Meaning-Shift Multimodal (6-Class)',
    shortName: 'Facial Meaning (6)',
    architecture: 'EfficientNet-B0 (160px RGB) + 84-D ResMLP Fusion',
    featureDim: '160×160 Face Crop + 84-D Blendshapes & FACS',
    classesCount: 6,
    accuracy: 79.9,
    precision: 81.2,
    recall: 79.9,
    f1Score: 76.1,
    latencyMs: 6.4,
    purpose: 'Non-manual marker (NMM) facial expression recognition shifting signed sentence intent across 6 pragmatic classes',
    description: 'Fuses ImageNet-pretrained EfficientNet-B0 face crops with 84-D ARKit/FACS ResMLP and resting-neutral baseline calibration.',
    vivaHighlight: 'Held-out Vision Test: 79.85% overall (n=8,303), 84.55% RAF-DB (n=3,068), 77.10% AffectNet (n=5,235); 83.67% calibrated 600-face fusion.',
  },
];

const DISAMBIGUATION_PAIRS = [
  {
    pair: 'M vs N',
    difficulty: 'High Confusion',
    traditionalIssue: 'Fingers folded over thumb; identical bounding box profile under classic CNNs.',
    setuSolution: 'Individual joint flexion angles: M verifies 3 closed knuckles; N strictly isolates 2 knuckles.',
    successRate: '94.2% Accuracy',
  },
  {
    pair: 'U vs V',
    difficulty: 'Subtle Spread',
    traditionalIssue: 'Both require index and middle fingers extended upward in parallel.',
    setuSolution: 'Inter-fingertip Euclidean distance and angular spread (>18° spread designates V).',
    successRate: '97.8% Accuracy',
  },
  {
    pair: 'O vs C',
    difficulty: 'Depth Ambiguity',
    traditionalIssue: 'Curved hand profiles appear near-identical under 2D perspective foreshortening.',
    setuSolution: 'Tip-to-thumb closure distance (<0.05 indicates closed O; >0.15 indicates open C).',
    successRate: '96.5% Accuracy',
  },
  {
    pair: 'Hello vs Namaste',
    difficulty: 'Single vs Dual',
    traditionalIssue: 'Both gestures occur at chest/chin height.',
    setuSolution: 'Dual-wrist vector: Namaste enforces bimanual Euclidean proximity (<0.12); Hello is single-handed.',
    successRate: '99.1% Accuracy',
  },
];

export const EvaluationDashboard: React.FC<EvaluationDashboardProps> = ({
  currentResult,
  onClose,
  onOpenFactsheet,
}) => {
  const [selectedModelId, setSelectedModelId] = useState<string>('realsign');
  const [liveCatalog, setLiveCatalog] = useState<ModelCatalogItem[] | null>(null);
  const [matrixSummary, setMatrixSummary] = useState<Record<string, any> | null>(null);
  const [isOffline, setIsOffline] = useState<boolean>(false);

  useEffect(() => {
    let active = true;
    Promise.all([ApiService.fetchModels(), ApiService.fetchMatricesSummary()])
      .then(([catalogRes, matrixRes]) => {
        if (!active) return;
        setLiveCatalog(catalogRes?.models || []);
        setMatrixSummary(matrixRes?.models || {});
        setIsOffline(false);
      })
      .catch(() => {
        if (!active) return;
        setIsOffline(true);
      });
    return () => {
      active = false;
    };
  }, []);

  const displayModels = useMemo(() => {
    const matrices = matrixSummary ? Object.values(matrixSummary) : [];
    return BENCHMARK_MODELS.map((bm) => {
      const catalogMatch = liveCatalog?.find(
        (c) => c.id === bm.id || c.id.includes(bm.id) || (bm.id === 'include' && c.id === 'dynamic_unified')
      );
      const matrixMatch =
        matrices.find(
          (mx: any) =>
            bm.id === 'facial_expression_nmm' && String(mx?.model_id || '').toLowerCase() === 'facial_expression_vision'
        ) ||
        matrices.find((mx: any) => {
          const mid = String(mx?.model_id || '').toLowerCase();
          return mid.includes(bm.id) || (bm.id === 'dynamic_master' && mid.includes('amrita')) || (bm.id === 'include' && mid.includes('include')) || (bm.id === 'facial_expression_nmm' && mid.includes('facial_expression'));
        });
      const evalAcc = Number(
        matrixMatch?.evaluation_metrics?.top1_accuracy ??
        matrixMatch?.evaluation_metrics?.test_accuracy ??
        matrixMatch?.evaluation_metrics?.accuracy
      );
      const evalLat = Number(
        matrixMatch?.evaluation_metrics?.latency_cpu_ms ??
          matrixMatch?.evaluation_metrics?.latency_onnx_ms ??
          matrixMatch?.evaluation_metrics?.latency_cuda_ms
      );
      return {
        ...bm,
        classesCount: catalogMatch?.classes_count ?? bm.classesCount,
        accuracy: Number.isFinite(evalAcc) && evalAcc > 0 ? (evalAcc <= 1 ? evalAcc * 100 : evalAcc) : bm.accuracy,
        latencyMs: Number.isFinite(evalLat) && evalLat > 0 ? evalLat : bm.latencyMs,
        totalParameters: matrixMatch?.total_parameters as number | undefined,
        isReady: catalogMatch?.is_ready,
      };
    });
  }, [liveCatalog, matrixSummary]);

  const selectedModel = displayModels.find((m) => m.id === selectedModelId) || displayModels[0];
  const activeFps = Math.round(currentResult?.fps ?? 0);
  const activeLatencyDisplay =
    currentResult?.latency_ms != null
      ? `${Number(currentResult.latency_ms.toFixed(1))} ms`
      : currentResult?.inference_mode === 'edge_onnx'
        ? 'Edge Local'
        : isOffline
          ? 'Offline Fallback'
          : 'Awaiting Stream';
  const readyClassifiersCount = liveCatalog ? liveCatalog.filter((m) => m.is_ready).length : 0;
  const totalCatalogCount = liveCatalog ? liveCatalog.length : BENCHMARK_MODELS.length;
  const hardwareEngineText = isOffline
    ? 'Edge ONNX / Offline'
    : liveCatalog?.find((m) => m.device)?.device?.toUpperCase() || 'CUDA / Auto CPU';

  const handlePrint = () => {
    window.print();
  };

  return (
    <div
      className="eval-dashboard-container"
      role="region"
      aria-label="Model Evaluation and Benchmarks"
      style={{
        padding: '24px',
        overflowY: 'auto',
        height: '100%',
        color: 'var(--setu-text-main)',
        backgroundColor: 'var(--setu-bg-base)',
        fontFamily: 'var(--font-body)',
      }}
    >
      {/* 1. Header Section */}
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'flex-start',
          marginBottom: '24px',
          flexWrap: 'wrap',
          gap: '16px',
        }}
      >
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
            {onClose && (
              <button
                type="button"
                onClick={onClose}
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '6px',
                  height: '36px',
                  padding: '0 12px',
                  borderRadius: '8px',
                  background: 'var(--bg-surface)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--setu-text-main)',
                  cursor: 'pointer',
                  fontSize: '13px',
                  fontWeight: 500,
                }}
                title="Back to Translator"
              >
                <ArrowLeft size={15} />
                <span>Back</span>
              </button>
            )}
            <div
              style={{
                background: 'var(--bg-surface-elevated)',
                border: '1px solid var(--border-subtle)',
                borderRadius: '10px',
                padding: '9px',
                display: 'flex',
              }}
            >
              <BarChart3 size={20} color="var(--setu-accent-primary)" />
            </div>
            <div>
              <h1 style={{ fontSize: '1.35rem', fontWeight: 600, margin: 0, letterSpacing: '-0.01em' }}>
                Model Evaluation & Benchmarks
              </h1>
              <p style={{ margin: '4px 0 0', color: 'var(--setu-text-muted)', fontSize: '0.85rem' }}>
                Quantitative validation across Indian Sign Language neural classifiers
              </p>
            </div>
          </div>
        </div>

        <div style={{ display: 'flex', gap: '10px', alignItems: 'center' }}>
          {onOpenFactsheet && (
            <button
              onClick={onOpenFactsheet}
              className="eval-btn-secondary"
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '8px',
                padding: '8px 16px',
                borderRadius: '8px',
                background: 'rgba(138, 180, 248, 0.1)',
                color: 'var(--setu-accent-primary, #8ab4f8)',
                border: '1px solid var(--border-subtle, #323538)',
                cursor: 'pointer',
                fontWeight: 600,
                fontSize: '0.85rem',
                minHeight: '40px',
                transition: 'all 150ms ease',
              }}
              title="Open full project factsheet"
            >
              <FileText size={16} />
              <span>Project Factsheet</span>
            </button>
          )}

          <button
            onClick={handlePrint}
            className="eval-btn-primary"
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '8px',
              padding: '8px 18px',
              borderRadius: '8px',
              background: 'var(--setu-accent-primary, #8ab4f8)',
              color: '#131314',
              border: 'none',
              cursor: 'pointer',
              fontWeight: 700,
              fontSize: '0.85rem',
              minHeight: '40px',
              boxShadow: '0 2px 10px rgba(138, 180, 248, 0.3)',
              transition: 'all 150ms ease',
            }}
            title="Print or export assessment report as PDF"
          >
            <Printer size={16} />
            <span>Print Assessment Report</span>
          </button>
        </div>
      </div>

      {/* 2. Hardware Telemetry & Real-Time Throughput */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))',
          gap: '14px',
          marginBottom: '26px',
        }}
      >
        <div
          style={{
            background: 'var(--setu-bg-surface, #1e1f20)',
            border: '1px solid var(--border-subtle, #323538)',
            borderRadius: '12px',
            padding: '16px',
            minWidth: 0,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', color: 'var(--setu-text-muted, #9aa0a6)', fontSize: '0.75rem', fontWeight: 600, marginBottom: '6px' }}>
            <span>HARDWARE ENGINE</span>
            <Cpu size={16} color="var(--setu-accent-primary, #8ab4f8)" />
          </div>
          <div style={{ fontSize: '1.15rem', fontWeight: 700, color: 'var(--setu-accent-primary, #8ab4f8)' }}>
            {hardwareEngineText}
          </div>
          <div style={{ fontSize: '0.75rem', color: 'var(--setu-text-muted, #9aa0a6)', marginTop: '4px' }}>
            {isOffline ? 'Backend unreachable — offline snapshot shown' : 'Live backend telemetry synced'}
          </div>
        </div>

        <div
          style={{
            background: 'var(--setu-bg-surface, #1e1f20)',
            border: '1px solid var(--border-subtle, #323538)',
            borderRadius: '12px',
            padding: '16px',
            minWidth: 0,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', color: 'var(--setu-text-muted, #9aa0a6)', fontSize: '0.75rem', fontWeight: 600, marginBottom: '6px' }}>
            <span>STREAMING THROUGHPUT</span>
            <Zap size={16} color="var(--color-emerald, #81c995)" />
          </div>
          <div style={{ fontSize: '1.15rem', fontWeight: 700, color: 'var(--color-emerald, #81c995)' }}>
            {activeFps} FPS
          </div>
          <div style={{ fontSize: '0.75rem', color: 'var(--setu-text-muted, #9aa0a6)', marginTop: '4px' }}>
            {activeFps > 0 ? 'Active live recognition stream' : 'Start camera to measure live FPS'}
          </div>
        </div>

        <div
          style={{
            background: 'var(--setu-bg-surface, #1e1f20)',
            border: '1px solid var(--border-subtle, #323538)',
            borderRadius: '12px',
            padding: '16px',
            minWidth: 0,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', color: 'var(--setu-text-muted, #9aa0a6)', fontSize: '0.75rem', fontWeight: 600, marginBottom: '6px' }}>
            <span>PIPELINE LATENCY</span>
            <Clock size={16} color="var(--color-amber, #fdd663)" />
          </div>
          <div style={{ fontSize: '1.15rem', fontWeight: 700, color: 'var(--color-amber, #fdd663)' }}>
            {activeLatencyDisplay}
          </div>
          <div style={{ fontSize: '0.75rem', color: 'var(--setu-text-muted, #9aa0a6)', marginTop: '4px' }}>
            {currentResult?.inference_mode === 'edge_onnx' ? 'Browser WASM ONNX runtime' : 'End-to-end frame processing time'}
          </div>
        </div>

        <div
          style={{
            background: 'var(--setu-bg-surface, #1e1f20)',
            border: '1px solid var(--border-subtle, #323538)',
            borderRadius: '12px',
            padding: '16px',
            minWidth: 0,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', color: 'var(--setu-text-muted, #9aa0a6)', fontSize: '0.75rem', fontWeight: 600, marginBottom: '6px' }}>
            <span>DISPATCH STATUS</span>
            <Layers size={16} color="#c084fc" />
          </div>
          <div style={{ fontSize: '1.15rem', fontWeight: 700, color: '#c084fc' }}>
            {isOffline
              ? 'Offline Snapshot'
              : liveCatalog
                ? `${readyClassifiersCount}/${totalCatalogCount} Classifiers Ready`
                : 'Loading Catalog...'}
          </div>
          <div style={{ fontSize: '0.75rem', color: 'var(--setu-text-muted, #9aa0a6)', marginTop: '4px' }}>
            {selectedModel.totalParameters
              ? `${selectedModel.totalParameters.toLocaleString()} params (${selectedModel.shortName})`
              : 'Runtime model switching & Edge fallback'}
          </div>
        </div>
      </div>

      {/* 3. Model Tabs */}
      <div style={{ marginBottom: '18px' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '10px' }}>
          <h2 style={{ fontSize: '1.05rem', fontWeight: 600, margin: 0 }}>
            Trained Model Architectures
          </h2>
          <span style={{ fontSize: '0.75rem', color: 'var(--setu-text-muted, #9aa0a6)' }}>
            Select a model to view architecture details
          </span>
        </div>

        <div
          role="tablist"
          aria-label="Model Architecture selection"
          style={{ display: 'flex', flexWrap: 'wrap', gap: '8px', paddingBottom: '6px' }}
        >
          {displayModels.map((model) => {
            const isSelected = selectedModelId === model.id;
            return (
              <button
                key={model.id}
                role="tab"
                aria-selected={isSelected}
                onClick={() => setSelectedModelId(model.id)}
                style={{
                  padding: '10px 16px',
                  borderRadius: '10px',
                  background: isSelected ? 'rgba(138, 180, 248, 0.16)' : 'var(--setu-bg-surface, #1e1f20)',
                  color: isSelected ? 'var(--setu-accent-primary, #8ab4f8)' : 'var(--setu-text-muted, #9aa0a6)',
                  border: isSelected ? '1px solid var(--setu-accent-primary, #8ab4f8)' : '1px solid var(--border-subtle, #323538)',
                  cursor: 'pointer',
                  fontWeight: 600,
                  fontSize: '0.85rem',
                  whiteSpace: 'nowrap',
                  minHeight: '42px',
                  display: 'flex',
                  alignItems: 'center',
                  gap: '8px',
                  transition: 'all 160ms cubic-bezier(0.16, 1, 0.3, 1)',
                }}
              >
                <span>{model.shortName}</span>
                <span
                  style={{
                    fontSize: '0.7rem',
                    padding: '2px 6px',
                    borderRadius: '4px',
                    background: isSelected ? 'var(--setu-accent-primary, #8ab4f8)' : 'rgba(255, 255, 255, 0.08)',
                    color: isSelected ? '#131314' : 'var(--setu-text-muted, #9aa0a6)',
                    fontWeight: 700,
                  }}
                >
                  {model.accuracy.toFixed(1)}%
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* 4. Active Model Deep-Dive Card */}
      <div
        style={{
          background: 'var(--setu-bg-surface, #1e1f20)',
          border: '1px solid var(--border-subtle, #323538)',
          borderRadius: '16px',
          padding: '22px',
          marginBottom: '26px',
        }}
      >
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'flex-start',
            flexWrap: 'wrap',
            gap: '16px',
            marginBottom: '18px',
          }}
        >
          <div style={{ minWidth: '240px', flex: '1 1 320px' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
              <h3 style={{ fontSize: '1.2rem', fontWeight: 700, margin: 0 }}>{selectedModel.name}</h3>
              <span
                style={{
                  background: 'rgba(129, 201, 149, 0.15)',
                  color: 'var(--color-emerald, #81c995)',
                  fontSize: '0.75rem',
                  fontWeight: 700,
                  padding: '2px 8px',
                  borderRadius: '6px',
                  border: '1px solid rgba(129, 201, 149, 0.3)',
                }}
              >
                {selectedModel.accuracy.toFixed(1)}% TOP-1 ACCURACY
              </span>
            </div>
            <p style={{ margin: '6px 0 0', color: 'var(--setu-text-muted, #9aa0a6)', fontSize: '0.85rem', lineHeight: '1.45' }}>
              {selectedModel.description}
            </p>
          </div>

          <div style={{ display: 'flex', gap: '20px', flexWrap: 'wrap' }}>
            <div>
              <div style={{ fontSize: '0.7rem', color: 'var(--setu-text-muted, #9aa0a6)', fontWeight: 600 }}>ARCHITECTURE</div>
              <div style={{ fontSize: '0.85rem', fontWeight: 600, color: 'var(--setu-text-main, #e3e3e3)', marginTop: '2px' }}>
                {selectedModel.architecture}
              </div>
            </div>
            <div>
              <div style={{ fontSize: '0.7rem', color: 'var(--setu-text-muted, #9aa0a6)', fontWeight: 600 }}>INPUT TENSOR</div>
              <div style={{ fontSize: '0.85rem', fontWeight: 600, color: 'var(--setu-text-main, #e3e3e3)', marginTop: '2px' }}>
                {selectedModel.featureDim}
              </div>
            </div>
          </div>
        </div>

        {/* Accuracy Gauges Grid */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(130px, 1fr))', gap: '10px', marginBottom: '16px' }}>
          <div style={{ background: 'var(--setu-bg-base, #131314)', padding: '12px 14px', borderRadius: '10px', border: '1px solid var(--border-subtle, #323538)' }}>
            <div style={{ fontSize: '0.7rem', color: 'var(--setu-text-muted, #9aa0a6)', fontWeight: 600 }}>TOP-1 ACCURACY</div>
            <div style={{ fontSize: '1.4rem', fontWeight: 800, color: 'var(--setu-accent-primary, #8ab4f8)', marginTop: '4px' }}>
              {selectedModel.accuracy.toFixed(1)}%
            </div>
          </div>

          <div style={{ background: 'var(--setu-bg-base, #131314)', padding: '12px 14px', borderRadius: '10px', border: '1px solid var(--border-subtle, #323538)' }}>
            <div style={{ fontSize: '0.7rem', color: 'var(--setu-text-muted, #9aa0a6)', fontWeight: 600 }}>PRECISION</div>
            <div style={{ fontSize: '1.4rem', fontWeight: 800, color: 'var(--color-emerald, #81c995)', marginTop: '4px' }}>
              {selectedModel.precision.toFixed(1)}%
            </div>
          </div>

          <div style={{ background: 'var(--setu-bg-base, #131314)', padding: '12px 14px', borderRadius: '10px', border: '1px solid var(--border-subtle, #323538)' }}>
            <div style={{ fontSize: '0.7rem', color: 'var(--setu-text-muted, #9aa0a6)', fontWeight: 600 }}>RECALL</div>
            <div style={{ fontSize: '1.4rem', fontWeight: 800, color: '#c084fc', marginTop: '4px' }}>
              {selectedModel.recall.toFixed(1)}%
            </div>
          </div>

          <div style={{ background: 'var(--setu-bg-base, #131314)', padding: '12px 14px', borderRadius: '10px', border: '1px solid var(--border-subtle, #323538)' }}>
            <div style={{ fontSize: '0.7rem', color: 'var(--setu-text-muted, #9aa0a6)', fontWeight: 600 }}>F1-SCORE</div>
            <div style={{ fontSize: '1.4rem', fontWeight: 800, color: 'var(--color-amber, #fdd663)', marginTop: '4px' }}>
              {selectedModel.f1Score.toFixed(1)}%
            </div>
          </div>

          <div style={{ background: 'var(--setu-bg-base, #131314)', padding: '12px 14px', borderRadius: '10px', border: '1px solid var(--border-subtle, #323538)' }}>
            <div style={{ fontSize: '0.7rem', color: 'var(--setu-text-muted, #9aa0a6)', fontWeight: 600 }}>FORWARD PASS</div>
            <div style={{ fontSize: '1.4rem', fontWeight: 800, color: '#06b6d4', marginTop: '4px' }}>
              {selectedModel.latencyMs} ms
            </div>
          </div>
        </div>

        {/* Examiner / Viva Highlight Box */}
        <div
          style={{
            display: 'flex',
            alignItems: 'flex-start',
            gap: '10px',
            background: 'rgba(138, 180, 248, 0.06)',
            border: '1px solid rgba(138, 180, 248, 0.2)',
            borderRadius: '10px',
            padding: '12px 14px',
            fontSize: '0.825rem',
            lineHeight: '1.4',
            color: 'var(--setu-text-main, #e3e3e3)',
          }}
        >
          <Info size={18} color="var(--setu-accent-primary, #8ab4f8)" style={{ flexShrink: 0, marginTop: '2px' }} />
          <div>
            <strong style={{ color: 'var(--setu-accent-primary, #8ab4f8)' }}>Examiner Highlight: </strong>
            {selectedModel.vivaHighlight}
          </div>
        </div>
      </div>

      {/* 5. Key Disambiguation Solutions Grid */}
      <div>
        <div style={{ marginBottom: '12px' }}>
          <h2 style={{ fontSize: '1.05rem', fontWeight: 600, margin: 0 }}>
            Linguistic & Spatial Disambiguation Innovations
          </h2>
          <p style={{ margin: '3px 0 0', color: 'var(--setu-text-muted, #9aa0a6)', fontSize: '0.8rem' }}>
            How SETU mathematically resolves ambiguous signs that confuse conventional models
          </p>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '14px' }}>
          {DISAMBIGUATION_PAIRS.map((item, idx) => (
            <div
              key={idx}
              style={{
                background: 'var(--setu-bg-surface, #1e1f20)',
                border: '1px solid var(--border-subtle, #323538)',
                borderRadius: '12px',
                padding: '16px',
                minWidth: 0,
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
                <span style={{ fontSize: '0.95rem', fontWeight: 700, color: 'var(--setu-text-main, #e3e3e3)' }}>
                  {item.pair}
                </span>
                <span
                  style={{
                    background: 'rgba(129, 201, 149, 0.14)',
                    color: 'var(--color-emerald, #81c995)',
                    fontSize: '0.725rem',
                    fontWeight: 700,
                    padding: '2px 8px',
                    borderRadius: '6px',
                    display: 'flex',
                    alignItems: 'center',
                    gap: '4px',
                  }}
                >
                  <CheckCircle2 size={12} />
                  {item.successRate}
                </span>
              </div>
              <div style={{ fontSize: '0.78rem', color: 'var(--color-rose, #f28b82)', marginBottom: '6px', lineHeight: '1.35' }}>
                <strong>Issue:</strong> {item.traditionalIssue}
              </div>
              <div style={{ fontSize: '0.78rem', color: 'var(--color-emerald, #81c995)', lineHeight: '1.35' }}>
                <strong>SETU Innovation:</strong> {item.setuSolution}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
