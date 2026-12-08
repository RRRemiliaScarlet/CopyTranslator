// Keep routing explicit: a third-party service can advertise the same model IDs.
export const responsesModels = ["gpt-5.6-luna", "gpt-6.1-terra"];

export function isOfficialOpenAI(apiBase: string): boolean {
  try {
    const url = new URL(apiBase);
    return url.origin === "https://api.openai.com" &&
      url.pathname.replace(/\/+$/, "") === "/v1" &&
      !url.username && !url.password && !url.search && !url.hash;
  } catch {
    return false; // Also used while the URL is being edited.
  }
}

export const reasoningEfforts = ["default", "none", "low", "medium", "high", "xhigh", "max"] as const;
export type ReasoningEffort = typeof reasoningEfforts[number];
export const defaultEffort: ReasoningEffort = "none";
export const askAiPrompt = "你是一个通用型助手 ，请简短回答用户的问题";
export const deepSeekModels = ["deepseek-flash", "deepseek-v4-pro"];

export function isOfficialDeepSeek(apiBase: string): boolean {
  try {
    const url = new URL(apiBase);
    return url.origin === "https://api.deepseek.com" && /^\/(v1\/?)?$/.test(url.pathname) &&
      !url.username && !url.password && !url.search && !url.hash;
  } catch { return false; }
}
