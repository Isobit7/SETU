import React, { useState, useRef, useEffect } from 'react';
import {
  Video,
  History,
  Bookmark,
  Settings,
  HelpCircle,
  Menu,
  X,
  ChevronDown,
  ArrowLeftRight,
  Target,
  Users,
  Sun,
  Moon,
  BarChart3,
  Languages,
  BookOpen,
  FileVideo,
  Type,
} from 'lucide-react';

interface TopNavbarProps {
  activeTab: string;
  setActiveTab: (tab: string) => void;
  isBackendConnected: boolean;
  backendReady?: boolean;
  fps?: number;
  latencyMs?: number;
  onOpenSettings: () => void;
  onOpenVocabulary?: () => void;
  onOpenAlphabetModal?: () => void;
  onOpenHistory?: () => void;
  onOpenSaved?: () => void;
  onOpenHelp: () => void;
  onOpenIncludeModal?: () => void;
  onOpenRecordModal?: () => void;
  onOpenEvaluation?: () => void;
  historyCount?: number;
  autoSpeakEnabled?: boolean;
  onToggleAutoSpeak?: () => void;
  isSpeaking?: boolean;
  translationDirection?: 'isl-to-en' | 'en-to-isl';
  onToggleDirection?: () => void;
}

export const TopNavbar: React.FC<TopNavbarProps> = ({
  activeTab,
  setActiveTab,
  isBackendConnected,
  backendReady = false,
  fps = 0,
  latencyMs = 0,
  onOpenSettings,
  onOpenVocabulary,
  onOpenAlphabetModal,
  onOpenHistory,
  onOpenSaved,
  onOpenHelp,
  onOpenIncludeModal,
  onOpenRecordModal,
  onOpenEvaluation,
  historyCount = 0,
  translationDirection = 'isl-to-en',
  onToggleDirection,
}) => {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [resourcesOpen, setResourcesOpen] = useState(false);

  const resourcesRef = useRef<HTMLDivElement | null>(null);

  // Theme State (Dark & Warm Cream Light)
  const [theme, setTheme] = useState<'dark' | 'light'>(() => {
    if (typeof window === 'undefined') return 'dark';
    try {
      return localStorage.getItem('setu_theme') === 'light' ? 'light' : 'dark';
    } catch {
      return 'dark';
    }
  });

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    try {
      localStorage.setItem('setu_theme', theme);
    } catch {}
  }, [theme]);

  const toggleTheme = () => {
    setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'));
  };

  // Close dropdown when clicking outside
  useEffect(() => {
    const handleClickOutside = (e: MouseEvent) => {
      if (resourcesRef.current && !resourcesRef.current.contains(e.target as Node)) {
        setResourcesOpen(false);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  return (
    <header className="top-navbar" role="banner">
      {/* 1. Left: Brand & Compact 2-Way Translation Switcher */}
      <div className="navbar-brand">
        <div className="brand-logo-wrap" title="SETU: Indian Sign Language Platform">
          <div className="brand-symbol" aria-hidden="true">
            <img src="/logo-square.png" alt="SETU Logo" className="brand-logo-img" />
          </div>
          <div className="brand-text">
            <span className="brand-name">SETU</span>
            <span className="brand-tag">ISL</span>
          </div>
        </div>

        {/* Clean 2-Way Direction Mode Selector */}
        <div className="navbar-mode-segmented" role="group" aria-label="Translation Direction">
          <button
            type="button"
            className={`mode-tab-btn ${translationDirection === 'isl-to-en' && activeTab === 'translator' ? 'active' : ''}`}
            onClick={() => {
              if (activeTab !== 'translator') setActiveTab('translator');
              if (translationDirection !== 'isl-to-en' && onToggleDirection) onToggleDirection();
            }}
            title="Camera Sign Language Recognition (ISL to Text & Speech)"
          >
            <Video size={14} />
            <span>Sign to Text</span>
          </button>
          <button
            type="button"
            className={`mode-tab-btn ${translationDirection === 'en-to-isl' && activeTab === 'translator' ? 'active' : ''}`}
            onClick={() => {
              if (activeTab !== 'translator') setActiveTab('translator');
              if (translationDirection !== 'en-to-isl' && onToggleDirection) onToggleDirection();
            }}
            title="3D Interpreter Sign Synthesis (English Text to ISL)"
          >
            <Languages size={14} />
            <span>Text to Sign</span>
          </button>
        </div>
      </div>

      {/* 2. Right: Consolidated Dropdown + Theme + Status + Settings */}
      <div className="navbar-actions">
        {/* Consolidated "Records & Tools ▾" Dropdown */}
        <div className="nav-dropdown-wrapper" ref={resourcesRef}>
          <button
            className={`nav-link-btn dropdown-trigger ${resourcesOpen ? 'dropdown-active' : ''}`}
            onClick={() => setResourcesOpen(!resourcesOpen)}
            aria-expanded={resourcesOpen}
            aria-haspopup="true"
            title="Explore session history, saved signs, and tools"
          >
            <History size={14} className="nav-icon" />
            <span>Records & Tools</span>
            {historyCount > 0 && <span className="navbar-item-badge">{historyCount}</span>}
            <ChevronDown size={11} className={`chevron-icon ${resourcesOpen ? 'open' : ''}`} />
          </button>

          {resourcesOpen && (
            <div className="navbar-dropdown-menu" role="menu">
              {/* Session History & Saved */}
              <div className="dropdown-section-title">Session & Records</div>

              {onOpenHistory && (
                <button
                  className="dropdown-item"
                  role="menuitem"
                  onClick={() => {
                    onOpenHistory();
                    setResourcesOpen(false);
                  }}
                >
                  <History size={14} className="dropdown-item-icon text-amber" />
                  <div className="dropdown-item-text">
                    <span className="item-title">Session History</span>
                    <span className="item-desc">
                      {historyCount > 0 ? `${historyCount} signs logged` : 'View recorded translations'}
                    </span>
                  </div>
                  {historyCount > 0 && <span className="navbar-item-badge">{historyCount}</span>}
                </button>
              )}

              {onOpenSaved && (
                <button
                  className="dropdown-item"
                  role="menuitem"
                  onClick={() => {
                    onOpenSaved();
                    setResourcesOpen(false);
                  }}
                >
                  <Bookmark size={14} className="dropdown-item-icon text-emerald" />
                  <div className="dropdown-item-text">
                    <span className="item-title">Saved Signs</span>
                    <span className="item-desc">Bookmarked translations</span>
                  </div>
                </button>
              )}

              {/* Creator Tools & Help */}
              <div className="dropdown-section-title">Tools & Support</div>

              <button
                className="dropdown-item"
                role="menuitem"
                onClick={() => {
                  if (onOpenEvaluation) {
                    onOpenEvaluation();
                  } else {
                    setActiveTab('evaluation');
                  }
                  setResourcesOpen(false);
                }}
              >
                <BarChart3 size={14} className="dropdown-item-icon text-cyan" />
                <div className="dropdown-item-text">
                  <span className="item-title">Evaluation & Benchmarks</span>
                  <span className="item-desc">Accuracy metrics and latency logs</span>
                </div>
              </button>

              {onOpenRecordModal && (
                <button
                  className="dropdown-item"
                  role="menuitem"
                  onClick={() => {
                    onOpenRecordModal();
                    setResourcesOpen(false);
                  }}
                >
                  <Video size={14} className="dropdown-item-icon text-danger" />
                  <div className="dropdown-item-text">
                    <span className="item-title">Record Custom Sign</span>
                    <span className="item-desc">Capture custom gestures & poses</span>
                  </div>
                </button>
              )}

              {onOpenIncludeModal && (
                <button
                  className="dropdown-item"
                  role="menuitem"
                  onClick={() => {
                    onOpenIncludeModal();
                    setResourcesOpen(false);
                  }}
                >
                  <FileVideo size={14} className="dropdown-item-icon text-cyan" />
                  <div className="dropdown-item-text">
                    <span className="item-title">Video Sign Recognition</span>
                    <span className="item-desc">Upload video for INCLUDE classification</span>
                  </div>
                </button>
              )}

              {onOpenVocabulary && (
                <button
                  className="dropdown-item"
                  role="menuitem"
                  onClick={() => {
                    onOpenVocabulary();
                    setResourcesOpen(false);
                  }}
                >
                  <BookOpen size={14} className="dropdown-item-icon text-cyan" />
                  <div className="dropdown-item-text">
                    <span className="item-title">ISL Vocabulary</span>
                    <span className="item-desc">Supported sign phrases & categories</span>
                  </div>
                </button>
              )}

              {onOpenAlphabetModal && (
                <button
                  className="dropdown-item"
                  role="menuitem"
                  onClick={() => {
                    onOpenAlphabetModal();
                    setResourcesOpen(false);
                  }}
                >
                  <Type size={14} className="dropdown-item-icon text-cyan" />
                  <div className="dropdown-item-text">
                    <span className="item-title">Fingerspelling Alphabet</span>
                    <span className="item-desc">A-Z handshape reference guide</span>
                  </div>
                </button>
              )}

              <button
                className="dropdown-item"
                role="menuitem"
                onClick={() => {
                  onOpenHelp();
                  setResourcesOpen(false);
                }}
              >
                <HelpCircle size={14} className="dropdown-item-icon text-muted" />
                <div className="dropdown-item-text">
                  <span className="item-title">Help & Signer Guide</span>
                  <span className="item-desc">Framing, lighting, and gestures</span>
                </div>
              </button>
            </div>
          )}
        </div>

        {/* Theme Icon Button (Compact Dark/Light Toggle) */}
        <button
          type="button"
          className="nav-icon-btn"
          onClick={toggleTheme}
          title={theme === 'dark' ? 'Switch to Light (Cream) Mode' : 'Switch to Dark Mode'}
          aria-label="Toggle Theme"
        >
          {theme === 'dark' ? <Moon size={14} /> : <Sun size={14} />}
        </button>

        {/* Minimal Live Status Indicator (Clean Dot with Tooltip) */}
        <div
          className={`connection-pill-minimal ${
            isBackendConnected ? 'connected' : backendReady ? 'ready' : 'disconnected'
          }`}
          title={`SETU AI Engine: ${
            isBackendConnected
              ? 'Active Recognition Stream (CUDA Ready)'
              : backendReady
              ? 'Backend Online & Model Loaded (CUDA Ready)'
              : 'Backend Offline'
          }${fps > 0 ? ` · ${fps} FPS` : ''}${latencyMs > 0 ? ` · ${latencyMs}ms` : ''}`}
        >
          <span className="connection-status-dot" aria-hidden="true" />
          <span className="status-label-minimal metric-value">
            {translationDirection === 'isl-to-en' && isBackendConnected && fps > 0
              ? `${fps} FPS`
              : isBackendConnected || backendReady
              ? 'Ready'
              : 'Offline'}
          </span>
        </div>

        {/* Settings Icon Button */}
        <button
          type="button"
          className="nav-icon-btn settings-trigger-btn"
          onClick={onOpenSettings}
          title="Open Settings & Calibration"
          aria-label="Settings"
        >
          <Settings size={15} />
        </button>

        {/* Mobile Menu Toggle */}
        <button
          className="mobile-menu-toggle"
          onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
          aria-label={mobileMenuOpen ? 'Close menu' : 'Open menu'}
        >
          {mobileMenuOpen ? <X size={18} /> : <Menu size={18} />}
        </button>
      </div>

      {/* Mobile Nav Drawer */}
      {mobileMenuOpen && (
        <div className="mobile-nav-drawer" role="navigation">
          <button
            type="button"
            className={`mobile-nav-item theme-mobile-item ${theme}`}
            onClick={toggleTheme}
          >
            {theme === 'dark' ? <Moon size={16} /> : <Sun size={16} />}
            <span>Theme: {theme === 'dark' ? 'Dark Mode' : 'Light Mode'}</span>
          </button>
          <button
            className="mobile-nav-item"
            onClick={() => {
              setActiveTab('translator');
              if (onToggleDirection) onToggleDirection();
              setMobileMenuOpen(false);
            }}
          >
            <ArrowLeftRight size={16} />
            <span>Switch Mode: {translationDirection === 'isl-to-en' ? 'Sign to Text' : 'Text to Sign'}</span>
          </button>
          <button
            className={`mobile-nav-item ${activeTab === 'practice' ? 'active' : ''}`}
            onClick={() => {
              setActiveTab('practice');
              setMobileMenuOpen(false);
            }}
          >
            <Target size={16} />
            <span>Practice</span>
          </button>
          <button
            className={`mobile-nav-item ${activeTab === 'conversation' ? 'active' : ''}`}
            onClick={() => {
              setActiveTab('conversation');
              setMobileMenuOpen(false);
            }}
          >
            <Users size={16} />
            <span>Conversation</span>
          </button>
          <button
            className="mobile-nav-item"
            onClick={() => {
              if (onOpenEvaluation) {
                onOpenEvaluation();
              } else {
                setActiveTab('evaluation');
              }
              setMobileMenuOpen(false);
            }}
          >
            <BarChart3 size={16} />
            <span>Evaluation & Benchmarks</span>
          </button>
          {onOpenHistory && (
            <button
              className="mobile-nav-item"
              onClick={() => {
                onOpenHistory();
                setMobileMenuOpen(false);
              }}
            >
              <History size={16} />
              <span>History {historyCount > 0 ? `(${historyCount})` : ''}</span>
            </button>
          )}
          {onOpenSaved && (
            <button
              className="mobile-nav-item"
              onClick={() => {
                onOpenSaved();
                setMobileMenuOpen(false);
              }}
            >
              <Bookmark size={16} />
              <span>Saved Signs</span>
            </button>
          )}
          {onOpenRecordModal && (
            <button
              className="mobile-nav-item"
              onClick={() => {
                onOpenRecordModal();
                setMobileMenuOpen(false);
              }}
            >
              <Video size={16} className="text-danger" />
              <span>Record Custom Sign</span>
            </button>
          )}
          <button
            className="mobile-nav-item"
            onClick={() => {
              onOpenHelp();
              setMobileMenuOpen(false);
            }}
          >
            <HelpCircle size={16} />
            <span>Help & Guide</span>
          </button>
          <button
            className="mobile-nav-item"
            onClick={() => {
              onOpenSettings();
              setMobileMenuOpen(false);
            }}
          >
            <Settings size={16} />
            <span>Settings</span>
          </button>
        </div>
      )}
    </header>
  );
};

export default TopNavbar;
