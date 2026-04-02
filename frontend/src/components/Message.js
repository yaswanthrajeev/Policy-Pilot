import React from 'react';
import ReactMarkdown from 'react-markdown';
import './Message.css';

const Message = ({ message }) => {
  const { text, sender, timestamp, sources, success } = message;
  
  const formatTimestamp = (timestamp) => {
    return new Date(timestamp).toLocaleTimeString([], { 
      hour: '2-digit', 
      minute: '2-digit' 
    });
  };

  return (
    <div className={`message ${sender}-message`}>
      <div className="message-content">
        <div className="message-text">
          {sender === 'bot' ? (
            <ReactMarkdown
              components={{
                // Make links open in new tab
                a: ({ node, ...props }) => (
                  <a {...props} target="_blank" rel="noopener noreferrer" />
                ),
                // Prevent nested <p> tags causing layout issues
                p: ({ node, ...props }) => <p {...props} />,
              }}
            >
              {text}
            </ReactMarkdown>
          ) : (
            text
          )}
        </div>
        
        <div className="message-timestamp">
          {formatTimestamp(timestamp)}
        </div>
      </div>
      
      <div className="message-avatar">
        {sender === 'user' ? '👤' : sender === 'bot' ? '🤖' : 'ℹ️'}
      </div>
    </div>
  );
};

export default Message;
