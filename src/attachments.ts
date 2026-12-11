export interface TextAttachment {
  readonly id: string;
  readonly name: string;
  readonly size: number;
  readonly content: string;
}

export const ACCEPTED_TEXT_EXTENSIONS = [
  ".txt",
  ".md",
  ".js",
  ".ts",
  ".tsx",
  ".py",
  ".rs",
  ".json",
  ".csv",
  ".html",
  ".htm",
  ".css",
  ".sol",
  ".log",
] as const;

export const ACCEPTED_FILE_INPUT = ACCEPTED_TEXT_EXTENSIONS.join(",");

export function isAcceptedTextFilename(filename: string): boolean {
  const lower = filename.trim().toLowerCase();
  return ACCEPTED_TEXT_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

export function extractReadableHtml(rawHtml: string): string {
  const trimmed = rawHtml.trim();
  if (!trimmed) return "";

  if (typeof DOMParser !== "undefined") {
    try {
      const doc = new DOMParser().parseFromString(trimmed, "text/html");
      const title = doc.title?.trim() || "";
      const metaDesc =
        doc.querySelector('meta[name="description"]')?.getAttribute("content")?.trim() ||
        doc.querySelector('meta[property="og:description"]')?.getAttribute("content")?.trim() ||
        "";
      for (const el of doc.querySelectorAll("script, style, noscript, svg, template, iframe, nav, footer")) {
        el.remove();
      }
      const root = doc.querySelector("article, main") || doc.body;
      const bodyText = (root?.textContent || "")
        .replace(/[ \t]+/g, " ")
        .replace(/\n{3,}/g, "\n\n")
        .trim();
      const parts = [
        title ? `Title: ${title}` : "",
        metaDesc ? `Summary: ${metaDesc}` : "",
        bodyText,
      ].filter(Boolean);
      if (parts.length > 0) return parts.join("\n\n");
    } catch {
      // Fall through to regex extractor.
    }
  }

  const titleMatch = /<title[^>]*>([\s\S]*?)<\/title>/i.exec(trimmed);
  const title = titleMatch ? titleMatch[1].replace(/\s+/g, " ").trim() : "";
  const stripped = trimmed
    .replace(/<(script|style|noscript|svg|template|head)[\s\S]*?<\/\1>/gi, " ")
    .replace(/<[^>]+>/g, " ")
    .replace(/&nbsp;/gi, " ")
    .replace(/&amp;/gi, "&")
    .replace(/&lt;/gi, "<")
    .replace(/&gt;/gi, ">")
    .replace(/[ \t]+/g, " ")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
  return [title ? `Title: ${title}` : "", stripped].filter(Boolean).join("\n\n");
}

export function compactChatHistory<T extends { readonly role: "user" | "assistant"; readonly content: string }>(
  messages: readonly T[],
  contextSize: number,
  currentUserPromptChars: number,
): T[] {
  // Reserve room for system prompt, current prompt, and reply (~2.2 chars/token safe budget for history)
  const totalInputCharBudget = Math.max(1200, Math.floor(contextSize * 2.4));
  let historyBudget = Math.max(0, totalInputCharBudget - currentUserPromptChars - 400);
  const kept: T[] = [];
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const msg = messages[i];
    if (!msg.content.trim()) continue;
    const cost = msg.content.length + 32;
    if (kept.length > 0 && cost > historyBudget) break;
    if (cost <= historyBudget || kept.length === 0) {
      kept.unshift(msg);
      historyBudget -= cost;
    }
    if (kept.length >= 10) break;
  }
  return kept;
}

export function buildPromptWithAttachments(
  userPrompt: string,
  attachments: readonly TextAttachment[],
  contextSize: number,
): string {
  if (attachments.length === 0) return userPrompt;

  // Reserve generous room for system prompt, chat history, and model reply (~2.0 chars/token budget for attachments)
  const totalCharBudget = Math.max(1800, Math.min(16_000, Math.floor(contextSize * 2.0)));
  const perFileBudget = Math.max(600, Math.floor(totalCharBudget / attachments.length));

  const sections: string[] = [];
  let remaining = totalCharBudget;

  for (const file of attachments) {
    if (remaining <= 0) break;
    const limit = Math.min(perFileBudget, remaining);
    const lower = file.name.toLowerCase();
    const isHtml = lower.endsWith(".html") || lower.endsWith(".htm");
    const prepared = (isHtml ? extractReadableHtml(file.content) : file.content).replace(/\r\n/g, "\n").trim();
    const clipped =
      prepared.length > limit
        ? `${prepared.slice(0, limit)}\n[...truncated to fit ${contextSize}-token context window]`
        : prepared;
    remaining -= clipped.length;
    sections.push(
      isHtml
        ? `Webpage excerpt (${file.name}):\n${clipped}`
        : `File: ${file.name}\n\`\`\`\n${clipped}\n\`\`\``,
    );
  }

  return `${sections.join("\n\n")}\n\nUser request:\n${userPrompt}`;
}
