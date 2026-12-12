
import { useEffect, useRef, useState } from "react";
import {
  BookOpen,
  House,
  FileText,
  Settings,
  UploadCloud,
  Folder,
  Paperclip,
  Send,
  Sparkles,
  Leaf,
  CheckCircle2,
  Loader2,
  MessageSquare,
  X,
  PanelLeftClose,
  PanelLeftOpen,
} from "lucide-react";

import {
  uploadPDF,
  askDocument,
  type UploadResponse,
  type AskResponse,
} from "./services/api";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import "./App.css";

const suggestions = [
  "Summarize this document",
  "What are the key points?",
  "Explain this concept",
  "Find specific information",
];

type ChatMessage = {
  role: "user" | "assistant";
  content: string;
  citations?: AskResponse["citations"];
};

function App() {
  const [question, setQuestion] = useState("");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);

  const [backendStatus, setBackendStatus] = useState("Checking backend...");
  const [uploading, setUploading] = useState(false);
  const [uploadResult, setUploadResult] = useState<UploadResponse | null>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState("");

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [asking, setAsking] = useState(false);
  const [askError, setAskError] = useState("");

  const [chatStarted, setChatStarted] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [openCitations, setOpenCitations] = useState<
    Record<string, boolean>
  >({});

  const fileInputRef = useRef<HTMLInputElement>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  // Check backend health
  useEffect(() => {
    async function checkBackend() {
      try {
        const response = await fetch("http://127.0.0.1:8001/health");

        if (response.ok) {
          setBackendStatus("Backend Online");
        } else {
          setBackendStatus("Backend Offline");
        }
      } catch {
        setBackendStatus("Backend Offline");
      }
    }

    checkBackend();
  }, []);

  // Scroll to latest message
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({
      behavior: "smooth",
      block: "end",
    });
  }, [messages, asking]);

  // Handle PDF selection
  function handleFileChange(
    event: React.ChangeEvent<HTMLInputElement>
  ) {
    const file = event.target.files?.[0];

    if (!file) return;

    setUploadError("");
    setUploadResult(null);

    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setUploadError("Please select a PDF file.");
      setSelectedFile(null);
      return;
    }

    setSelectedFile(file);
  }

  // Upload PDF
  async function handleUpload() {
    if (!selectedFile) {
      setUploadError("Please choose a PDF file first.");
      return;
    }

    setUploading(true);
    setUploadError("");

    try {
      const result = await uploadPDF(selectedFile);

      setUploadResult(result);
      setSessionId(null);
      setOpenCitations({});
      setMessages([]);
      setChatStarted(false);
      setAskError("");
      setQuestion("");
    } catch (error) {
      setUploadError(
        error instanceof Error
          ? error.message
          : "Something went wrong while uploading."
      );
    } finally {
      setUploading(false);
    }
  }

  // Ask a question: PDF mode or general chat mode
  async function handleAsk(
    event?: React.FormEvent<HTMLFormElement>
  ) {
    event?.preventDefault();

    const trimmedQuestion = question.trim();

    if (!trimmedQuestion || asking) return;

    setMessages((previous) => [
      ...previous,
      {
        role: "user",
        content: trimmedQuestion,
      },
    ]);

    setQuestion("");
    setChatStarted(true);
    setAsking(true);
    setAskError("");

    try {
      const result = await askDocument({
        question: trimmedQuestion,
        top_n: 3,

        // Include document_id only when a PDF is active.
        ...(uploadResult
          ? { document_id: uploadResult.document_id }
          : {}),

        // Reuse the current session for follow-up questions.
        session_id: sessionId ?? undefined,
      });

      if (result.session_id) {
        setSessionId(result.session_id);
      }

      setMessages((previous) => [
        ...previous,
        {
          role: "assistant",
          content: result.answer,
          citations: result.citations,
        },
      ]);
    } catch (error) {
      setAskError(
        error instanceof Error
          ? error.message
          : "Unable to get an answer. Please try again."
      );
    } finally {
      setAsking(false);
    }
  }

  // Start a new chat and clear the active PDF context
  function startNewChat() {
    setMessages([]);
    setQuestion("");
    setAskError("");
    setChatStarted(false);
    setSessionId(null);
    setOpenCitations({});

    // Clear active document for this new chat
    setUploadResult(null);
    setSelectedFile(null);
    setUploadError("");

    // Reset file input so the same file can be selected again
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }

  // Handle suggestion buttons
  function handleSuggestion(suggestion: string) {
    setQuestion(suggestion);
  }

  // Render clickable citation markers
  // Render Markdown answers with clickable citation markers
// Render Markdown answers with clickable citation markers
const renderAnswer = (
  content: string,
  citations: AskResponse["citations"]
) => {
  // Unescape Markdown symbols
  const markdownContent = content.replace(
    /\\([\\`*_{}\[\]()#+\-.!>])/g,
    "$1"
  );

  // Convert [1] or [1, 2] into citation links
  const contentWithCitationLinks = markdownContent.replace(
    /\[(\d+(?:,\s*\d+)*)\]/g,
    (_match, numbers: string) =>
      numbers
        .split(",")
        .map((number: string) => {
          const citationNumber = number.trim();
          return `[${citationNumber}](#citation-${citationNumber})`;
        })
        .join(" ")
  );

  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm]}
      components={{
        a: ({ href, children }) => {
          if (href?.startsWith("#citation-")) {
            const citationNumber = href.replace(
              "#citation-",
              ""
            );

            const citation = citations?.find((item) => {
              const marker = String(item.marker)
                .replace(/[\[\]]/g, "")
                .trim();

              return marker === citationNumber;
            });

            if (!citation) {
              return <span>{children}</span>;
            }

            return (
              <button
                type="button"
                className="inline-citation"
                onClick={() => {
                  setOpenCitations((previous) => ({
                    ...previous,
                    [citation.chunk_id]: true,
                  }));

                  setTimeout(() => {
                    document
                      .getElementById(
                        `citation-${citation.chunk_id}`
                      )
                      ?.scrollIntoView({
                        behavior: "smooth",
                        block: "center",
                      });
                  }, 100);
                }}
              >
                {children}
              </button>
            );
          }

          return (
            <a
              href={href}
              target="_blank"
              rel="noopener noreferrer"
            >
              {children}
            </a>
          );
        },

        code: ({ className, children, ...props }) => (
          <code
            className={className ?? "inline-code"}
            {...props}
          >
            {children}
          </code>
        ),
      }}
    >
      {contentWithCitationLinks}
    </ReactMarkdown>
  );
};

  return (
    <div className="app">
      {/* Sidebar */}
      <aside
        className={`sidebar ${
          sidebarOpen ? "" : "sidebar-collapsed"
        }`}
      >
        <div className="sidebar-top">
          <div className="brand">
            <div className="brand-icon">
              <BookOpen size={23} />
              <Sparkles className="brand-sparkle" size={12} />
            </div>

            {sidebarOpen && (
              <div className="brand-text">
                <h2>
                  PaperLens <span>AI</span>
                </h2>
                <p>Read · Ask · Understand</p>
              </div>
            )}
          </div>

          <button
            className="sidebar-toggle"
            onClick={() => setSidebarOpen(!sidebarOpen)}
            title={
              sidebarOpen ? "Collapse sidebar" : "Expand sidebar"
            }
          >
            {sidebarOpen ? (
              <PanelLeftClose size={18} />
            ) : (
              <PanelLeftOpen size={18} />
            )}
          </button>
        </div>

        <button
          className="new-chat-button"
          onClick={startNewChat}
          title="Start a new chat"
        >
          <MessageSquare size={18} />
          {sidebarOpen && <span>New Chat</span>}
        </button>

        <nav className="sidebar-nav">
          <button className="nav-item active">
            <House size={18} />
            {sidebarOpen && <span>Home</span>}
          </button>

          <button
            className="nav-item"
            onClick={() => fileInputRef.current?.click()}
          >
            <FileText size={18} />
            {sidebarOpen && <span>My Documents</span>}
          </button>

          <button className="nav-item">
            <Settings size={18} />
            {sidebarOpen && <span>Settings</span>}
          </button>
        </nav>

        {sidebarOpen && (
          <>
            <div className="sidebar-divider" />

            <div className="documents-section">
              <div className="section-heading">
                <span>Your Documents</span>
                <span className="document-count">
                  {uploadResult ? "1" : "0"}
                </span>
              </div>

              {uploadResult ? (
                <div className="document-item">
                  <div className="document-icon">
                    <FileText size={17} />
                  </div>

                  <div className="document-info">
                    <p className="document-name">
                      {selectedFile?.name ?? "Uploaded PDF"}
                    </p>
                    <span>Uploaded successfully</span>
                  </div>

                  <CheckCircle2
                    className="document-check"
                    size={15}
                  />
                </div>
              ) : (
                <div className="empty-documents">
                  <Folder size={23} />
                  <p>No documents yet</p>
                  <span>Upload a PDF to get started.</span>
                </div>
              )}
            </div>
          </>
        )}

        <div className="sidebar-bottom">
          {sidebarOpen && (
            <div className="rag-card">
              <div className="rag-card-icon">
                <Sparkles size={17} />
              </div>

              <div>
                <h4>Powered by RAG</h4>
                <p>Answers grounded in your documents.</p>
              </div>

              <Leaf className="rag-leaf" size={35} />
            </div>
          )}

          <div className="profile">
            <div className="avatar">A</div>

            {sidebarOpen && (
              <div className="profile-info">
                <p>Ashiq</p>
                <span>Personal Workspace</span>
              </div>
            )}
          </div>
        </div>
      </aside>

      {/* Main content */}
      <main className="main">
        <header className="topbar">
          <div className="topbar-left">
            <span className="topbar-label">Workspace</span>
            <span className="topbar-separator">/</span>
            <span className="topbar-current">
              {chatStarted
                ? uploadResult
                  ? "Document Chat"
                  : "General Chat"
                : "Home"}
            </span>
          </div>

          <div className="topbar-right">
            <div
              className={`status ${
                backendStatus === "Backend Online"
                  ? "status-online"
                  : "status-offline"
              }`}
            >
              <span className="status-dot" />
              {backendStatus}
            </div>
          </div>
        </header>

        {/* Welcome screen */}
        {!chatStarted && (
          <section className="welcome">
            <div className="welcome-content">
              <div className="hero-icon">
                <BookOpen size={32} />
                <Sparkles className="hero-sparkle" size={15} />
              </div>

              <div className="hero-eyebrow">
                YOUR PERSONAL DOCUMENT ASSISTANT
              </div>

              <h1>
                Welcome to <span>PaperLens</span> <em>AI</em>
              </h1>

              <h2>Turn your documents into understanding.</h2>

              <p className="welcome-description">
                Upload a PDF, ask questions, and discover insights
                with accurate answers grounded in your own documents.
                You can also ask general questions without a PDF.
              </p>

              {/* Upload panel */}
              <div className="upload-card">
                <div className="upload-card-top">
                  <div className="upload-icon">
                    <UploadCloud size={30} />
                  </div>

                  <div className="upload-text">
                    <h3>Upload your document</h3>
                    <p>
                      {selectedFile
                        ? selectedFile.name
                        : "Choose a PDF file to begin your conversation"}
                    </p>
                  </div>

                  <button
                    className="browse-button"
                    onClick={() => fileInputRef.current?.click()}
                    disabled={uploading}
                  >
                    <Folder size={17} />
                    Browse Files
                  </button>
                </div>

                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".pdf,application/pdf"
                  onChange={handleFileChange}
                  className="file-input"
                />

                {selectedFile && (
                  <div className="selected-file">
                    <FileText size={16} />
                    <span>{selectedFile.name}</span>

                    <button
                      className="remove-file"
                      onClick={() => {
                        setSelectedFile(null);
                        setUploadResult(null);
                        setUploadError("");

                        if (fileInputRef.current) {
                          fileInputRef.current.value = "";
                        }
                      }}
                      title="Remove file"
                    >
                      <X size={15} />
                    </button>
                  </div>
                )}

                <button
                  className="upload-button"
                  onClick={handleUpload}
                  disabled={!selectedFile || uploading}
                >
                  {uploading ? (
                    <>
                      <Loader2 className="spin" size={18} />
                      Processing Document...
                    </>
                  ) : uploadResult ? (
                    <>
                      <CheckCircle2 size={18} />
                      Document Uploaded
                    </>
                  ) : (
                    <>
                      <UploadCloud size={18} />
                      Upload PDF
                    </>
                  )}
                </button>

                {uploadError && (
                  <div className="error-message">
                    {uploadError}
                  </div>
                )}

                {uploadResult && (
                  <div className="success-message">
                    <CheckCircle2 size={17} />
                    Your document is ready. You can now ask questions.
                  </div>
                )}
              </div>

              {/* Suggestions */}
              <div className="suggestions-section">
                <div className="suggestions-heading">
                  <Sparkles size={15} />
                  <span>WHAT YOU CAN ASK</span>
                </div>

                <div className="suggestions">
                  {suggestions.map((suggestion) => (
                    <button
                      key={suggestion}
                      className="suggestion-chip"
                      onClick={() => handleSuggestion(suggestion)}
                    >
                      <Sparkles size={14} />
                      {suggestion}
                    </button>
                  ))}
                </div>
              </div>

              <div className="welcome-footnote">
                <CheckCircle2 size={15} />
                Answers are grounded in your uploaded documents when a PDF is active.
              </div>
            </div>
          </section>
        )}

        {/* Chat screen */}
        {chatStarted && (
          <section className="chat-area">
            <div className="chat-header">
              <div className="chat-header-icon">
                {uploadResult ? (
                  <FileText size={19} />
                ) : (
                  <MessageSquare size={19} />
                )}
              </div>

              <div className="chat-header-info">
                <h3>
                  {uploadResult
                    ? "Document Conversation"
                    : "General Conversation"}
                </h3>

                <p>
                  {uploadResult
                    ? selectedFile?.name ?? "Your uploaded document"
                    : "General AI conversation"}
                </p>
              </div>

              <button
                className="chat-reset-button"
                onClick={startNewChat}
              >
                New Chat
              </button>
            </div>

            <div className="messages">
              {messages.map((message, index) => (
                <div
                  key={`${message.role}-${index}`}
                  className={`message ${
                    message.role === "user"
                      ? "user-message"
                      : "assistant-message"
                  }`}
                >
                  <div className="message-avatar">
                    {message.role === "user" ? (
                      <span>A</span>
                    ) : (
                      <BookOpen size={17} />
                    )}
                  </div>

                  <div className="message-content">
                    <div className="message-author">
                      {message.role === "user"
                        ? "You"
                        : "PaperLens AI"}
                    </div>

                    <div className="message-text">
                      {renderAnswer(
                        message.content,
                        message.citations
                      )}
                    </div>

                    {/* Expandable citations */}
                    {message.citations &&
                      message.citations.length > 0 && (
                        <div className="citations">
                          <div className="citations-heading">
                            <FileText size={14} />
                            Sources
                          </div>

                          <div className="citations-list">
                            {message.citations.map((citation) => (
                              <details
                                className="citation-item"
                                key={citation.chunk_id}
                                id={`citation-${citation.chunk_id}`}
                                open={
                                  openCitations[citation.chunk_id] ??
                                  false
                                }
                                onToggle={(event) => {
                                  const isOpen =
                                    event.currentTarget.open;

                                  setOpenCitations((previous) => ({
                                    ...previous,
                                    [citation.chunk_id]: isOpen,
                                  }));
                                }}
                              >
                                <summary className="citation-summary">
                                  <FileText size={14} />

                                  <span>
                                    Source {citation.marker} · Page{" "}
                                    {citation.page}
                                  </span>
                                </summary>

                                <div className="citation-content">
                                  {citation.text}
                                </div>
                              </details>
                            ))}
                          </div>
                        </div>
                      )}
                  </div>
                </div>
              ))}

              {/* AI loading indicator */}
              {asking && (
                <div className="message assistant-message">
                  <div className="message-avatar">
                    <BookOpen size={17} />
                  </div>

                  <div className="message-content">
                    <div className="message-author">
                      PaperLens AI
                    </div>

                    <div className="typing-indicator">
                      <span />
                      <span />
                      <span />
                      <p>
                        {uploadResult
                          ? "Thinking about your document..."
                          : "Thinking..."}
                      </p>
                    </div>
                  </div>
                </div>
              )}

              {/* Error message */}
              {askError && (
                <div className="error-message chat-error">
                  {askError}
                </div>
              )}

              <div ref={messagesEndRef} />
            </div>
          </section>
        )}

        {/* Chat input */}
        <div
          className={`chat-input-wrapper ${
            chatStarted ? "chat-input-active" : ""
          }`}
        >
          <form className="chat-input" onSubmit={handleAsk}>
            <button
              type="button"
              className="attachment-button"
              onClick={() => fileInputRef.current?.click()}
              title="Choose a PDF"
            >
              <Paperclip size={20} />
            </button>

            <input
              type="text"
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              placeholder={
                uploadResult
                  ? "Ask a question about your document..."
                  : "Ask PaperLens AI anything..."
              }
              disabled={asking}
            />

            <button
              type="submit"
              className="send-button"
              disabled={!question.trim() || asking}
              title="Send message"
            >
              {asking ? (
                <Loader2 className="spin" size={18} />
              ) : (
                <Send size={18} />
              )}
            </button>
          </form>

          <p className="input-hint">
            PaperLens AI can make mistakes. Verify important information
            with your source document.
          </p>
        </div>
      </main>
    </div>
  );
}

export default App;
