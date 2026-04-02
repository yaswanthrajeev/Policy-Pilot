import React, { useState, useEffect, useCallback } from 'react';
import { Navigate, useNavigate } from 'react-router-dom';
import { useAuth } from '../context/AuthContext';
import Chat from '../components/Chat';
import ProfileSettings from '../components/ProfileSettings';
import './ChatDashboard.css';

const API_URL = 'http://localhost:8000';

const ChatDashboard = () => {
  const [messages, setMessages] = useState([]);
  const [isDocumentUploaded, setIsDocumentUploaded] = useState(false);
  const [systemStatus, setSystemStatus] = useState(null);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [showProfile, setShowProfile] = useState(false);
  const [sessions, setSessions] = useState([]);
  const [currentSessionId, setCurrentSessionId] = useState(null);

  const { isAuthenticated, token, loading, user, logout } = useAuth();
  const navigate = useNavigate();

  useEffect(() => {
    checkSystemStatus();
  }, []);

  useEffect(() => {
    if (isAuthenticated && token) {
      checkUserDocuments();
      fetchSessions();
    } else {
      setSessions([]);
    }
  }, [isAuthenticated, token]);

  const checkSystemStatus = async () => {
    try {
      const response = await fetch(`${API_URL}/status`);
      const status = await response.json();
      setSystemStatus(status);
      if (!isAuthenticated) {
        setIsDocumentUploaded(status.documents_in_store > 0);
      }
    } catch (error) {
      console.error('Failed to check system status:', error);
    }
  };

  const fetchSessions = async () => {
    try {
      const response = await fetch(`${API_URL}/chat/sessions`, {
        headers: { 'Authorization': `Bearer ${token}` }
      });
      if (response.ok) {
        const data = await response.json();
        setSessions(data);
      }
    } catch (error) {
      console.error('Failed to fetch sessions:', error);
    }
  };

  const loadSessionHistory = async (sessionId) => {
    try {
      const response = await fetch(`${API_URL}/chat/history?session_id=${sessionId}`, {
        headers: { 'Authorization': `Bearer ${token}` }
      });
      if (response.ok) {
        const history = await response.json();
        const formattedMessages = [];
        history.forEach(item => {
          formattedMessages.push({
            text: item.question,
            sender: 'user',
            timestamp: item.created_at
          });
          formattedMessages.push({
            text: item.answer,
            sender: 'bot',
            timestamp: item.created_at
          });
        });
        setMessages(formattedMessages);
      }
    } catch (error) {
      console.error('Failed to load session history:', error);
    }
  };

  const handleSessionClick = (sessionId) => {
    setCurrentSessionId(sessionId);
    loadSessionHistory(sessionId);
  };

  const handleDeleteSession = async (e, sessionId) => {
    e.stopPropagation();
    try {
      const response = await fetch(`${API_URL}/chat/sessions/${sessionId}`, {
        method: 'DELETE',
        headers: { 'Authorization': `Bearer ${token}` }
      });
      if (response.ok) {
        setSessions(prev => prev.filter(s => s.session_id !== sessionId));
        if (currentSessionId === sessionId) {
          setCurrentSessionId(null);
          setMessages([]);
        }
      }
    } catch (error) {
      console.error('Failed to delete session:', error);
    }
  };

  const handleNewChat = () => {
    setCurrentSessionId(null);
    setMessages([]);
  };

  const checkUserDocuments = async () => {
    try {
      const response = await fetch(`${API_URL}/documents`, {
        headers: { 'Authorization': `Bearer ${token}` }
      });
      if (response.ok) {
        const documents = await response.json();
        setIsDocumentUploaded(documents.length > 0);
      }
    } catch (error) {
      console.error('Failed to check user documents:', error);
    }
  };

  const handleUploadSuccess = useCallback((response) => {
    setIsDocumentUploaded(true);
    setMessages(prev => [...prev, {
      text: `✅ Successfully uploaded and processed document: ${response.chunks_created} chunks created`,
      sender: 'system',
      timestamp: new Date().toISOString()
    }]);
    checkSystemStatus();
  }, []);

  const handleUploadError = useCallback((error) => {
    setMessages(prev => [...prev, {
      text: `❌ Upload failed: ${error}`,
      sender: 'system',
      timestamp: new Date().toISOString()
    }]);
  }, []);

  const handleNewMessage = (message) => {
    setMessages(prev => [...prev, message]);
    fetchSessions();
  };

  const getInitials = (name, email) => {
    if (name) {
      return name.split(' ').map(n => n[0]).join('').toUpperCase().slice(0, 2);
    }
    return email ? email[0].toUpperCase() : '?';
  };

  const handleLogout = () => {
    logout();
    navigate('/');
  };

  if (loading) {
    return (
      <div className="dashboard-loading">
        <div className="dashboard-spinner"></div>
        <p>Loading your workspace...</p>
      </div>
    );
  }

  if (!isAuthenticated) {
    return <Navigate to="/auth" replace />;
  }

  return (
    <div className="dashboard">
      {/* Sidebar */}
      <aside className={`dashboard-sidebar ${sidebarOpen ? 'open' : 'collapsed'}`}>
        <div className="sidebar-top">
          <button onClick={handleNewChat} className="new-chat-btn" title="Start new conversation">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/>
            </svg>
            New chat
          </button>
        </div>

        <nav className="sidebar-conversations">
          {sessions.length === 0 ? (
            <div className="sidebar-empty">
              <p>No previous chats</p>
            </div>
          ) : (
            sessions.map(session => (
              <button
                key={session.session_id}
                className={`conversation-item ${currentSessionId === session.session_id ? 'active' : ''}`}
                onClick={() => handleSessionClick(session.session_id)}
              >
                <svg className="conversation-icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>
                </svg>
                <span className="conversation-title">{session.title || 'New conversation'}</span>
                <button
                  className="conversation-delete"
                  onClick={(e) => handleDeleteSession(e, session.session_id)}
                  title="Delete conversation"
                >
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                    <polyline points="3 6 5 6 21 6"/>
                    <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>
                  </svg>
                </button>
              </button>
            ))
          )}
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-user" onClick={() => setShowProfile(true)}>
            <div className="sidebar-avatar">
              {user && getInitials(user.full_name, user.email)}
            </div>
            <span className="sidebar-username">
              {user?.full_name || user?.email?.split('@')[0]}
            </span>
          </div>
          <button className="sidebar-logout-btn" onClick={handleLogout} title="Logout">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/>
              <polyline points="16 17 21 12 16 7"/>
              <line x1="21" y1="12" x2="9" y2="12"/>
            </svg>
          </button>
        </div>
      </aside>

      {/* Main Area */}
      <div className="dashboard-main-wrapper">
        {/* Top bar - minimal */}
        <header className="dashboard-topbar">
          <button
            className="sidebar-toggle"
            onClick={() => setSidebarOpen(!sidebarOpen)}
            title="Toggle sidebar"
          >
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <line x1="3" y1="12" x2="21" y2="12"/>
              <line x1="3" y1="6" x2="21" y2="6"/>
              <line x1="3" y1="18" x2="21" y2="18"/>
            </svg>
          </button>
          <span className="topbar-title">PolicyPilot</span>
          {systemStatus && (
            <div className="topbar-status">
              <span className={`status-dot ${systemStatus.status === 'healthy' ? 'online' : ''}`}></span>
            </div>
          )}
        </header>

        {/* Main Chat Area */}
        <main className="dashboard-main">
          <Chat
            messages={messages}
            onNewMessage={handleNewMessage}
            isDocumentUploaded={isDocumentUploaded}
            sessionId={currentSessionId}
            onSessionCreated={(id) => setCurrentSessionId(id)}
            onUploadSuccess={handleUploadSuccess}
            onUploadError={handleUploadError}
          />
        </main>
      </div>

      {/* Profile Settings Overlay */}
      {showProfile && (
        <ProfileSettings onClose={() => setShowProfile(false)} />
      )}
    </div>
  );
};

export default ChatDashboard;
