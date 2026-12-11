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
  ".css",
  ".sol",
  ".log",
] as const;

export const ACCEPTED_FILE_INPUT = ACCEPTED_TEXT_EXTENSIONS.join(",");

export function isAcceptedTextFilename(filename: string): boolean {
  const lower = filename.trim().toLowerCase();
  return ACCEPTED_TEXT_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

export function buildPromptWithAttachments(
  userPrompt: string,
  attachments: readonly TextAttachment[],
  contextSize: number,
): string {
  if (attachments.length === 0) return userPrompt;

  // Reserve generous room for system prompt, chat history, and model reply (~1.6 chars/token budget for attachments)
  const totalCharBudget = Math.max(1400, Math.min(12_000, Math.floor(contextSize * 1.6)));
  const perFileBudget = Math.max(500, Math.floor(totalCharBudget / attachments.length));

  const sections: string[] = [];
  let remaining = totalCharBudget;

  for (const file of attachments) {
    if (remaining <= 0) break;
    const limit = Math.min(perFileBudget, remaining);
    const trimmed = file.content.replace(/\r\n/g, "\n");
    const clipped =
      trimmed.length > limit
        ? `${trimmed.slice(0, limit)}\n[...truncated to fit ${contextSize}-token context window]`
        : trimmed;
    remaining -= clipped.length;
    sections.push(`File: ${file.name}\n\`\`\`\n${clipped}\n\`\`\``);
  }

  return `${sections.join("\n\n")}\n\nUser request:\n${userPrompt}`;
}
