export function parseChatCompletionRequest(body) {
  if (!body || typeof body !== "object" || Array.isArray(body)) throw new TypeError("request body must be a JSON object");
  if (typeof body.model !== "string" || !body.model) throw new TypeError("model is required");
  if (!Array.isArray(body.messages) || !body.messages.length) throw new TypeError("messages must be a non-empty array");
  for (const [i, m] of body.messages.entries()) {
    if (!m || !["system", "user", "assistant", "tool"].includes(m.role)) throw new TypeError("messages[" + i + "].role is invalid");
    if (typeof m.content !== "string" && !Array.isArray(m.content)) throw new TypeError("messages[" + i + "].content is invalid");
  }
  const maxTokens = body.max_tokens ?? body.max_completion_tokens ?? 256;
  if (!Number.isSafeInteger(maxTokens) || maxTokens < 1 || maxTokens > 32768) throw new RangeError("max_tokens is outside the supported range");
  return { model: body.model, messages: body.messages, stream: body.stream === true, maxTokens, temperature: body.temperature ?? 0.7, topP: body.top_p ?? 1, user: body.user ?? null };
}
export function openAIError(message, type = "invalid_request_error", code = null, status = 400) {
  return Response.json({ error: { message, type, code } }, { status });
}
