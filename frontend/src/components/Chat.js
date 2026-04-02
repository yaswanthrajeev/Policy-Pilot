import React, { useState, useRef, useEffect, useCallback } from 'react';
import Message from './Message';
import { useAuth } from '../context/AuthContext';
import './Chat.css';

const API_URL = 'http://localhost:8000';

const Chat = ({ messages, onNewMessage, isDocumentUploaded, sessionId, onSessionCreated, onUploadSuccess, onUploadError }) => {
  const [inputValue, setInputValue] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadFileName, setUploadFileName] = useState(null);
  const messagesEndRef = useRef(null);
  const fileInputRef = useRef(null);
  const textareaRef = useRef(null);
  const { token, isAuthenticated } = useAuth();

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  const handleFileUpload = useCallback(async (file) => {
    if (!file || !file.name.toLowerCase().endsWith('.pdf')) {
      onUploadError?.('Only PDF files are supported');
      return;
    }

    setIsUploading(true);
    setUploadFileName(file.name);

    try {
      const formData = new FormData();
      formData.append('file', file);
      if (sessionId) {
        formData.append('session_id', sessionId);
      }

      const endpoint = isAuthenticated
        ? `${API_URL}/documents/upload`
        : `${API_URL}/upload_pdf`;

      const headers = {};
      if (isAuthenticated && token) {
        headers['Authorization'] = `Bearer ${token}`;
      }

      const response = await fetch(endpoint, {
        method: 'POST',
        body: formData,
        headers
      });

      if (!response.ok) {
        let errorMessage = 'Upload failed';
        const contentType = response.headers.get('content-type');
        if (contentType && contentType.includes('application/json')) {
          const errorData = await response.json();
          errorMessage = errorData.detail || errorMessage;
        }
        throw new Error(errorMessage);
      }

      const result = await response.json();
      onUploadSuccess?.(result);
    } catch (error) {
      onUploadError?.(error.message || 'Failed to upload file');
    } finally {
      setIsUploading(false);
      setUploadFileName(null);
    }
  }, [token, isAuthenticated, onUploadSuccess, onUploadError]);

  const handleSubmit = async (e) => {
    e.preventDefault();

    const query = inputValue.trim();
    if (!query) return;

    const userMessage = {
      text: query,
      sender: 'user',
      timestamp: new Date().toISOString()
    };

    onNewMessage(userMessage);
    setInputValue('');
    setIsLoading(true);

    // Reset textarea height
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
    }

    try {
      const endpoint = isAuthenticated
        ? `${API_URL}/chat/query`
        : `${API_URL}/query`;

      const headers = { 'Content-Type': 'application/json' };
      if (isAuthenticated && token) {
        headers['Authorization'] = `Bearer ${token}`;
      }

      const response = await fetch(endpoint, {
        method: 'POST',
        headers,
        body: JSON.stringify({
          query,
          session_id: sessionId
        }),
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || 'Failed to get response');
      }

      const result = await response.json();

      if (result.session_id && !sessionId) {
        onSessionCreated(result.session_id);
      }

      const botMessage = {
        text: result.answer,
        sender: 'bot',
        timestamp: new Date().toISOString(),
        sources: result.sources || [],
        success: result.success
      };

      onNewMessage(botMessage);
    } catch (error) {
      console.error('Query error:', error);
      onNewMessage({
        text: 'Sorry, I encountered an error processing your question. Please try again.',
        sender: 'bot',
        timestamp: new Date().toISOString(),
        sources: [],
        success: false
      });
    } finally {
      setIsLoading(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  };

  const handleTextareaChange = (e) => {
    setInputValue(e.target.value);
    // Auto-resize textarea
    e.target.style.height = 'auto';
    e.target.style.height = Math.min(e.target.scrollHeight, 200) + 'px';
  };

  return (
    <div className="chat-container">
      <div className="messages-container">
        {messages.length === 0 ? (
          <div className="empty-chat">
            <div className="empty-chat-icon">📚</div>
            <h2>PolicyPilot</h2>
            <p>Ask me anything about government policies, schemes, and programs.</p>
            <div className="empty-chat-hints">
              <button className="hint-chip" onClick={() => setInputValue('What agricultural policies are available?')}>
                🌾 Agricultural policies
              </button>
              <button className="hint-chip" onClick={() => setInputValue('Tell me about education schemes')}>
                📖 Education schemes
              </button>
              <button className="hint-chip" onClick={() => setInputValue('What welfare programs exist?')}>
                🏥 Welfare programs
              </button>
            </div>
          </div>
        ) : (
          messages.map((message, index) => (
            <Message key={index} message={message} />
          ))
        )}

        {isLoading && (
          <div className="loading-message">
            <div className="message bot-message">
              <div className="message-content">
                <div className="typing-indicator">
                  <span></span>
                  <span></span>
                  <span></span>
                </div>
              </div>
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Upload status banner */}
      {isUploading && (
        <div className="upload-banner">
          <div className="upload-banner-spinner"></div>
          <span>Uploading {uploadFileName}...</span>
        </div>
      )}

      {/* Input area */}
      <div className="input-area">
        <form onSubmit={handleSubmit} className="input-form">
          <div className="input-container">
            <button
              type="button"
              className="attach-btn"
              onClick={() => fileInputRef.current?.click()}
              disabled={isUploading || isLoading}
              title="Upload PDF"
            >
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48"/>
              </svg>
            </button>
            <input
              type="file"
              ref={fileInputRef}
              accept=".pdf"
              style={{ display: 'none' }}
              onChange={(e) => {
                if (e.target.files?.[0]) {
                  handleFileUpload(e.target.files[0]);
                  e.target.value = '';
                }
              }}
            />
            <textarea
              ref={textareaRef}
              value={inputValue}
              onChange={handleTextareaChange}
              onKeyDown={handleKeyDown}
              placeholder="Message PolicyPilot..."
              disabled={isLoading}
              rows={1}
              className="message-input"
            />
            <button
              type="submit"
              disabled={!inputValue.trim() || isLoading}
              className="send-button"
            >
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <line x1="22" y1="2" x2="11" y2="13"/>
                <polygon points="22 2 15 22 11 13 2 9 22 2"/>
              </svg>
            </button>
          </div>
          <p className="input-disclaimer">PolicyPilot uses your uploaded documents and scraped policy data to answer questions.</p>
        </form>
      </div>
    </div>
  );
};

export default Chat;
