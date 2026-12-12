
const API_BASE_URL = "http://127.0.0.1:8001";

export interface UploadResponse {
  document_id: string;
  filename: string;
  pages: number;
  chunks: number;
  collection: string;
  message: string;
}

export interface Citation {
  marker: number;
  chunk_id: string;
  page: number;
  text: string;
}

export interface AskRequest {
  question: string;
  top_n?: number;
  document_id?: string;
  session_id?: string;
}

export interface AskResponse {
  answer: string;
  answerable: boolean;
  citations: Citation[];
  contexts: {
    chunk_id: string;
    page: number;
    score: number;
    source: string;
    token_count?: number | null;
  }[];
  timings_ms: Record<string, number>;
  usage: {
    prompt_tokens: number;
    completion_tokens: number;
    cost_usd: number;
    model: string;
  };
  config: string;
  session_id: string | null;
}

export async function uploadPDF(file: File): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${API_BASE_URL}/upload`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    throw new Error("PDF upload failed");
  }

  return response.json();
}

export async function askDocument(
  request: AskRequest
): Promise<AskResponse> {
  try {
    const response = await fetch(`${API_BASE_URL}/ask`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(request),
    });

    if (!response.ok) {
      const errorDetails = await response.text();

      throw new Error(
        `API Error ${response.status}: ${errorDetails}`
      );
    }

    return await response.json();
  } catch (error) {
    console.error("Ask API error:", error);

    if (error instanceof Error) {
      throw error;
    }

    throw new Error("Unknown error while communicating with the API");
  }
}
