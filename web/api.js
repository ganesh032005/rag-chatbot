// All calls to the server. Every failure becomes an ApiError with a message people can read.

export class ApiError extends Error {
  constructor(message, status) { super(message); this.status = status; }
}

let onSignedOut = () => {};
export const whenSignedOut = (fn) => { onSignedOut = fn; };

async function fail(response) {
  let message = "Something went wrong. Try again.";
  try {
    const { detail } = await response.json();
    // Validation errors arrive as a list of problems, one per field.
    message = Array.isArray(detail) ? detail[0].msg.replace(/^Value error, /, "") : detail || message;
  } catch {}
  if (response.status === 401 && !response.url.endsWith("/login")) onSignedOut();
  throw new ApiError(message, response.status);
}

async function request(method, path, body, options = {}) {
  const init = { method, ...options };
  if (body instanceof FormData) init.body = body;
  else if (body !== undefined) {
    init.body = JSON.stringify(body);
    init.headers = { "Content-Type": "application/json" };
  }
  let response;
  try {
    response = await fetch(`/api${path}`, init);
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new ApiError("Can't reach the server. Check your connection and try again.", 0);
  }
  if (!response.ok) await fail(response);
  return response;
}

const json = async (...args) => {
  const response = await request(...args);
  return response.status === 204 ? null : response.json();
};

export const api = {
  config: () => json("GET", "/config"),
  me: () => json("GET", "/auth/me"),
  login: (body) => json("POST", "/auth/login", body),
  signup: (body) => json("POST", "/auth/signup", body),
  logout: () => json("POST", "/auth/logout"),
  changePassword: (body) => json("POST", "/auth/password", body),
  deleteAccount: (password) => json("POST", "/auth/delete-account", { password }),
  documents: () => json("GET", "/documents"),
  upload: (files) => {
    const form = new FormData();
    for (const f of files) form.append("files", f);
    return json("POST", "/documents", form);
  },
  deleteDocument: (id) => json("DELETE", `/documents/${id}`),
  conversations: () => json("GET", "/conversations"),
  conversation: (id) => json("GET", `/conversations/${id}`),
  rename: (id, title) => json("PATCH", `/conversations/${id}`, { title }),
  deleteConversation: (id) => json("DELETE", `/conversations/${id}`),
  feedback: (id, value) => json("POST", `/messages/${id}/feedback`, { value }),

  /** Reads the Server-Sent Events of an answer and calls `onEvent(name, data)` for each. */
  async chat(body, onEvent, signal) {
    const response = await request("POST", "/chat", body, { signal });
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value;
      let end;
      while ((end = buffer.indexOf("\n\n")) >= 0) {
        const [event, data] = buffer.slice(0, end).split("\n");
        buffer = buffer.slice(end + 2);
        onEvent(event.slice(7), JSON.parse(data.slice(6)));
      }
    }
  },
};
