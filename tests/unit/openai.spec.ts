import OpenAI from "../../src/common/translate/openai";

const official = "https://api.openai.com/v1/";
const prompt = "Translate $& to English";
const completed = {
  status: "completed",
  output: [
    { type: "reasoning", summary: [{ text: "private reasoning" }] },
    { type: "message", role: "assistant", content: [
      { type: "output_text", text: "Hello" }, { type: "output_text", text: "\nWorld" },
    ] },
  ],
};

function client(post: jest.Mock, config: object = {}) {
  return new OpenAI({ axios: { post }, config: {
    apiKey: "test-key", apiBase: official, model: "gpt-5.6-luna", prompt: "Translate {text} to {to}",
    temperature: 0, maxTokens: 1200, ...config,
  } });
}

it.each([
  ["gpt-5.6-luna", undefined, "none"], ["gpt-6.1-terra", "high", "high"],
  ["gpt-5.6-luna", "default", undefined], ["gpt-6.1-terra", "none", "none"],
])("routes %s with effort %s to Responses", async (model, reasoningEffort, expected) => {
  const post = jest.fn().mockResolvedValue({ data: completed });
  const result = await client(post, { model, reasoningEffort }).translate("$&", "auto", "en");
  expect(post.mock.calls[0][0]).toBe(official + "responses");
  expect(post.mock.calls[0][1]).toEqual({
    model, input: prompt, store: false, stream: false, max_output_tokens: 1200,
    ...(expected ? { reasoning: { effort: expected } } : {}),
  });
  expect(result.trans.paragraphs).toEqual(["Hello", "World"]);
});

it("keeps Fast and the selected model across translation → Ask AI → translation", async () => {
  const post = jest.fn().mockResolvedValue({ data: completed });
  const t = client(post, { fastMode: true });
  for (const askAI of [false, true, true, false]) {
    await t.translate("$&", "en", "en", { ...t.config, ...(askAI ? { askAI, reasoningEffort: "high" } : {}) });
  }
  expect(post.mock.calls.map(([, b]) => [b.stream, b.service_tier, b.reasoning.effort, b.input, b.instructions])).toEqual(
    [false, true, true, false].map(ask => [false, "fast", ask ? "high" : "none", ask ? "$&" : prompt,
      ask ? "你是一个通用型助手 ，请简短回答用户的问题" : undefined]));
});

it("disables DeepSeek thinking for translation, requests effort for questions and returns only the final answer", async () => {
  const post = jest.fn().mockResolvedValue({ data: { choices: [{ message: { reasoning_content: "hidden", content: "answer" } }] } });
  const t = client(post, { apiBase: "https://api.deepseek.com", model: "deepseek-flash", fastMode: true });
  await t.translate("Hello", "en", "zh-CN");
  const res = await t.translate("why?", "en", "en", { ...t.config, askAI: true, reasoningEffort: "medium" });
  expect(res.trans.paragraphs).toEqual(["answer"]);
  const [normal, ask] = post.mock.calls.map(([, b]) => b);
  expect(normal.thinking).toEqual({ type: "disabled" });
  expect(normal.reasoning_effort).toBeUndefined();
  expect(ask.thinking).toEqual({ type: "enabled" });
  expect(ask.reasoning_effort).toBe("high");
  expect(ask.messages[1]).toEqual({ role: "user", content: "why?" });
  expect(ask.service_tier).toBeUndefined();
  expect(ask.temperature).toBeUndefined();
  expect(ask.stream).toBe(false);
});

it.each([
  [official, "gpt-4o-mini"], ["https://api.openai.com.example/v1/", "gpt-5.6-luna"],
  ["http://localhost:11434/v1/", "gpt-6.1-terra"],
])("keeps the Chat Completions contract for %s %s", async (apiBase, model) => {
  const post = jest.fn().mockResolvedValue({ data: { choices: [{ message: { content: " Hi " } }] } });
  const result = await client(post, { apiBase, model, reasoningEffort: "high" }).translate("$&", "auto", "en");
  expect(post.mock.calls[0][0]).toBe(apiBase + "chat/completions");
  expect(post.mock.calls[0][1]).toEqual({ model, messages: [{ role: "user", content: prompt }],
    temperature: 0, max_tokens: 1200, stream: false });
  expect(result.trans.paragraphs).toEqual(["Hi"]);
});

it("does not present a truncated translation or reasoning as the answer", async () => {
  const post = jest.fn().mockResolvedValueOnce({ data: { ...completed, status: "incomplete",
    incomplete_details: { reason: "max_output_tokens" } } }).mockResolvedValueOnce({ data: {
    status: "completed", output: [completed.output[0]],
  } });
  const translator = client(post);
  await expect(translator.translate("a", "en", "zh-CN")).rejects.toThrow(/max_output_tokens/);
  await expect(translator.translate("a", "en", "zh-CN")).rejects.toThrow(/output_text/);
});

it("reports HTTP status and parameter without echoing headers or API error messages", async () => {
  const post = jest.fn().mockRejectedValue({ config: { headers: { Authorization: "Bearer test-key" } },
    response: { status: 400, data: { error: { code: "unsupported_parameter", param: "reasoning.effort",
      message: "sensitive prompt" } } } });
  await expect(client(post).translate("a", "en", "zh-CN")).rejects.toThrow(
    /^API_SERVER_ERROR \(HTTP 400, code=unsupported_parameter, param=reasoning\.effort\)$/
  );
});
