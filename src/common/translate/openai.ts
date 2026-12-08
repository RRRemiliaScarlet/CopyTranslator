import {
  Language,
  BaseTranslator,
  TranslateQueryResult,
  TranslateError,
} from "./types";
import { OpenAIConfig } from "./types";
import { askAiPrompt, defaultEffort, isOfficialDeepSeek, isOfficialOpenAI, reasoningEfforts, responsesModels } from "./openai-models";
import * as http from "http";
import * as https from "https";

// 默认提示词模板
const DEFAULT_PROMPT = `You are a professional translator. Translate the following text to {to}. Only return the translated text without any explanation or additional information.

Text to translate:
{text}

Translation:`;

// 语言映射表 - 将 Language 映射为语言全名
const langMap: [Language, string][] = [
  ["auto", "auto-detect"],
  ["zh-CN", "Simplified Chinese"],
  ["zh-TW", "Traditional Chinese"],
  ["en", "English"],
  ["ja", "Japanese"],
  ["ko", "Korean"],
  ["fr", "French"],
  ["es", "Spanish"],
  ["ru", "Russian"],
  ["de", "German"],
  ["it", "Italian"],
  ["tr", "Turkish"],
  ["pt", "Portuguese"],
  ["vi", "Vietnamese"],
  ["id", "Indonesian"],
  ["th", "Thai"],
  ["ms", "Malay"],
  ["ar", "Arabic"],
  ["hi", "Hindi"],
  ["nl", "Dutch"],
  ["pl", "Polish"],
  ["sv", "Swedish"],
  ["no", "Norwegian"],
  ["da", "Danish"],
  ["fi", "Finnish"],
  ["cs", "Czech"],
  ["ro", "Romanian"],
  ["hu", "Hungarian"],
  ["el", "Greek"],
  ["uk", "Ukrainian"],
  ["bg", "Bulgarian"],
  ["hr", "Croatian"],
  ["sk", "Slovak"],
  ["sl", "Slovenian"],
  ["et", "Estonian"],
  ["lv", "Latvian"],
  ["lt", "Lithuanian"],
  ["sr", "Serbian"],
  ["he", "Hebrew"],
  ["fa", "Persian"],
  ["bn", "Bengali"],
  ["ta", "Tamil"],
  ["te", "Telugu"],
  ["mr", "Marathi"],
  ["ur", "Urdu"],
  ["gu", "Gujarati"],
  ["kn", "Kannada"],
  ["ml", "Malayalam"],
  ["pa", "Punjabi"],
  ["ne", "Nepali"],
  ["si", "Sinhala"],
  ["km", "Khmer"],
  ["lo", "Lao"],
  ["my", "Burmese"],
  ["ka", "Georgian"],
  ["hy", "Armenian"],
  ["az", "Azerbaijani"],
  ["kk", "Kazakh"],
  ["uz", "Uzbek"],
  ["ky", "Kyrgyz"],
  ["tg", "Tajik"],
  ["mn", "Mongolian"],
  ["am", "Amharic"],
  ["sw", "Swahili"],
  ["af", "Afrikaans"],
  ["sq", "Albanian"],
  ["be", "Belarusian"],
  ["bs", "Bosnian"],
  ["ca", "Catalan"],
  ["cy", "Welsh"],
  ["eo", "Esperanto"],
  ["eu", "Basque"],
  ["fil", "Filipino"],
  ["ga", "Irish"],
  ["gd", "Scottish Gaelic"],
  ["gl", "Galician"],
  ["ha", "Hausa"],
  ["haw", "Hawaiian"],
  ["hmn", "Hmong"],
  ["ht", "Haitian Creole"],
  ["ig", "Igbo"],
  ["is", "Icelandic"],
  ["jw", "Javanese"],
  ["ku", "Kurdish"],
  ["la", "Latin"],
  ["lb", "Luxembourgish"],
  ["mg", "Malagasy"],
  ["mi", "Maori"],
  ["mk", "Macedonian"],
  ["mt", "Maltese"],
  ["ny", "Chichewa"],
  ["ps", "Pashto"],
  ["sm", "Samoan"],
  ["sn", "Shona"],
  ["so", "Somali"],
  ["st", "Sesotho"],
  ["su", "Sundanese"],
  ["sd", "Sindhi"],
  ["xh", "Xhosa"],
  ["yi", "Yiddish"],
  ["yo", "Yoruba"],
  ["zu", "Zulu"],
];

export interface OpenAIChatMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

export interface OpenAIChatRequest {
  model: string;
  messages: OpenAIChatMessage[];
  temperature?: number;
  max_tokens?: number;
  stream?: boolean;
}

export interface OpenAIChatResponse {
  id: string;
  object: string;
  created: number;
  model: string;
  choices: Array<{
    index: number;
    message: OpenAIChatMessage;
    finish_reason: string;
  }>;
  usage?: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
  };
}

interface ResponsesResult {
  status?: string;
  incomplete_details?: { reason?: string };
  output?: Array<{
    type: string;
    role?: string;
    content?: Array<{ type: string; text?: string }>;
  }>;
}

function responsesText(data: ResponsesResult): string {
  if (data?.status === "incomplete" && data.incomplete_details?.reason === "max_output_tokens") {
    throw new Error("输出额度不足 (max_output_tokens)：请增大最大 Token 数或降低推理等级。");
  }
  if (data?.status !== "completed" || !Array.isArray(data.output)) {
    throw new Error("Responses API 未返回完整译文。");
  }
  const parts: string[] = [];
  for (const item of data.output) {
    if (item?.type !== "message" || item.role !== "assistant" || !Array.isArray(item.content)) continue;
    for (const part of item.content) {
      if (part?.type === "refusal") throw new Error("模型拒绝了本次翻译请求。");
      if (part?.type === "output_text" && typeof part.text === "string") parts.push(part.text);
    }
  }
  const text = parts.join("").trim();
  if (!text) throw new Error("Responses API 未返回译文 (output_text)。");
  return text;
}

// Never expose the Axios error object: it contains the Authorization header and prompt.
function httpError(status: number, detail?: { code?: unknown; param?: unknown }): Error {
  const fields = [`HTTP ${status}`];
  for (const [key, value] of [["code", detail?.code], ["param", detail?.param]]) {
    if (typeof value === "string" && /^[a-z][a-z0-9_.]{0,63}$/.test(value)) {
      fields.push(`${key}=${value}`);
    }
  }
  return new Error(`API_SERVER_ERROR (${fields.join(", ")})`);
}

export class OpenAI extends BaseTranslator<OpenAIConfig> {
  readonly supportsAskAI = true;
  name: string = "openai";

  /** Translator lang to language name */
  private static readonly langMap = new Map(langMap);

  /** Language name to translator lang */
  private static readonly langMapReverse = new Map(
    langMap.map(([translatorLang, lang]) => [lang, translatorLang])
  );

  config: OpenAIConfig = {
    apiBase: "https://api.openai.com/v1",
    apiKey: "",
    model: "gpt-3.5-turbo",
    prompt: DEFAULT_PROMPT,
    temperature: 0.3,
    reasoningEffort: defaultEffort,
    maxTokens: 2000,
  };

  constructor(options: { axios: any; config: any }) {
    super({ axios: options.axios });
    
    // 处理从配置系统传来的配置，字符串值需要转换
    if (options.config) {
      this.config.apiBase = options.config.apiBase || this.config.apiBase;
      this.config.apiKey = options.config.apiKey || "";
      this.config.fastMode = options.config.fastMode === true;
      this.config.model = options.config.model || this.config.model;
      
      // 如果用户提供了自定义提示词，使用它；"default" 表示使用默认提示词
      if (options.config.prompt && options.config.prompt !== "default") {
        this.config.prompt = options.config.prompt;
      }
      
      // 将字符串转换为数字
      if (options.config.temperature != null) {
        const temp = parseFloat(options.config.temperature);
        this.config.temperature = isNaN(temp) ? 0.3 : temp;
      }
      if (reasoningEfforts.includes(options.config.reasoningEffort)) {
        this.config.reasoningEffort = options.config.reasoningEffort;
      }
      
      if (options.config.maxTokens) {
        const maxTokens = parseInt(options.config.maxTokens);
        this.config.maxTokens = isNaN(maxTokens) ? 2000 : maxTokens;
      }
      if (options.config.translatorName) {
        this.name = options.config.translatorName;
      }
    }
  }

  /**
   * 构建提示词
   */
  private buildPrompt(text: string, from: Language, to: Language): string {
    const fromLang = OpenAI.langMap.get(from) || from;
    const toLang = OpenAI.langMap.get(to) || to;
    const prompt = this.config.prompt || DEFAULT_PROMPT;

    // 如果源语言是 auto，就不在提示词中指定源语言，让 LLM 自动识别
    const actualPrompt = from === "auto" 
      ? prompt.replace(/from {from} /g, "")
      : prompt;

    return actualPrompt
      .replace(/{from}/g, fromLang)
      .replace(/{to}/g, toLang)
      .replace(/{text}/g, () => text);
  }

  /**
   * 调用 OpenAI 兼容 API
   */
  private async callOpenAI(
    prompt: string,
    config: OpenAIConfig
  ): Promise<string> {
    const model = config.model || "gpt-3.5-turbo";
    const official = isOfficialOpenAI(config.apiBase);
    const fast = official && config.fastMode ? { service_tier: "fast" } : {};
    const deepseek = isOfficialDeepSeek(config.apiBase);
    const effort = config.reasoningEffort ?? defaultEffort;
    const useResponses = official && responsesModels.includes(model);
    const route = useResponses ? "responses" : "chat/completions";
    const url = new URL(`${config.apiBase.trim().replace(/\/+$/, "")}/${route}`);
    const limit = config.maxTokens ?? 2000;
    const isLocal =
      url.hostname === "localhost" ||
      url.hostname === "127.0.0.1" ||
      url.hostname === "[::1]" ||
      /^(?:192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+)$/.test(url.hostname);

    const axiosConfig: any = {
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${config.apiKey}`,
      },
      timeout: 60000, // 设置 60 秒超时，AI 模型响应较慢
    };

    if (isLocal) {
      axiosConfig.httpAgent = http.globalAgent;
      axiosConfig.httpsAgent = https.globalAgent;
      axiosConfig.proxy = false;
    }

    const post = async <T>(body: object): Promise<T> => {
      try {
        return (await this.axios.post<T>(url.href, body, axiosConfig)).data;
      } catch (error) {
        if (error?.response) {
          const status = error.response.status;
          const summary = httpError(status, error.response.data?.error);
          if (deepseek) {
            const hints: Record<number, string> = { 401: "请检查 DeepSeek API Key", 402: "DeepSeek 账户余额不足", 403: "无访问权限", 404: "请刷新模型列表并检查模型 ID 和 API Base", 429: "请求受限，请稍后重试" };
            if (hints[status]) summary.message += `：${hints[status]}`;
          }
          throw summary;
        }
        throw new TranslateError(error?.code === "ECONNABORTED" ? "NETWORK_TIMEOUT" : "NETWORK_ERROR");
      }
    };

    if (useResponses) {
      return responsesText(await post<ResponsesResult>({
        model, input: prompt, max_output_tokens: limit, store: false, stream: false, ...fast,
        ...(config.askAI ? { instructions: askAiPrompt } : {}),
        ...(effort === "default" ? {} : { reasoning: { effort } }),
      }));
    }
    const messages: OpenAIChatMessage[] = [];
    if (config.askAI) messages.push({ role: "system", content: askAiPrompt });
    messages.push({ role: "user", content: prompt });
    const body = {
      model, messages, max_tokens: limit, stream: false, ...fast,
      ...(!deepseek || effort === "none" ? { temperature: config.temperature ?? 0.3 } : {}),
      ...(deepseek && effort !== "default" ? (effort === "none"
        ? { thinking: { type: "disabled" } }
        : { thinking: { type: "enabled" }, reasoning_effort: effort === "low" || effort === "max" ? effort : "high" }) : {}),
    };
    const response = await post<OpenAIChatResponse>(body);
    const text = response?.choices?.[0]?.message?.content;
    if (deepseek && response?.choices?.[0]?.finish_reason === "length") throw new Error("DeepSeek 输出额度不足，请增加最大 Token 数或降低思考等级。");
    if (deepseek && !text) throw new Error("DeepSeek 未返回最终回答，请检查模型或关闭思考后重试。");
    if (typeof text !== "string" || !text.trim()) throw new TranslateError("API_SERVER_ERROR");
    return text.trim();
  }

  /**
   * 执行翻译查询
   */
  protected async query(
    text: string,
    from: Language,
    to: Language,
    config: OpenAIConfig
  ): Promise<TranslateQueryResult> {
    // 检查 API 密钥是否配置
    if (!config.apiKey) {
      console.error("OpenAI API 密钥未配置");
      throw new TranslateError("API_SERVER_ERROR");
    }

    // 构建提示词
    const prompt = config.askAI ? text : this.buildPrompt(text, from, to);

    const translatedText = await this.callOpenAI(prompt, config);
    return {
      text, from, to,
      origin: {
        paragraphs: text.split(/\n+/),
        tts: (await this.textToSpeech(text, from)) || "",
      },
      trans: {
        paragraphs: translatedText.split(/\n+/),
        tts: (await this.textToSpeech(translatedText, to)) || "",
      },
    };
  }

  /**
   * 获取支持的语言列表
   */
  getSupportLanguages(): Language[] {
    return [...OpenAI.langMap.keys()];
  }

  /**
   * 语言检测 - LLM 会在翻译时自动识别，无需单独检测
   */
  async detect(text: string): Promise<Language> {
    return "auto";
  }
}

export default OpenAI;
