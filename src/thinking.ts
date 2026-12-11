export interface ParsedThinkOutput {
  readonly thinking: string;
  readonly answer: string;
  readonly isThinkingOpen: boolean;
}

const OPEN_TAG = "<think>";
const CLOSE_TAG = "</think>";

/**
 * Separates reasoning content from final assistant prose across:
 * 1) Structured `delta.reasoning_content` emitted by llama.cpp / wllama
 * 2) Inline `<think>...</think>` blocks inside `delta.content`
 * 3) Template-preopened blocks where the model begins inside thinking and emits `</think>`
 * 4) Unclosed `<think>...` blocks during live streaming or max-token truncation
 */
export function parseThinkOutput(
  rawContent: string,
  explicitReasoning = "",
): ParsedThinkOutput {
  const thoughtParts: string[] = [];
  const answerParts: string[] = [];
  let isThinkingOpen = false;

  const trimmedExplicit = explicitReasoning.trim();
  if (trimmedExplicit) {
    thoughtParts.push(trimmedExplicit);
  }

  let cursor = 0;
  const source = rawContent;

  // Handle templates that prefill `<think>\n` in the prompt so output starts directly with thought text and a closing `</think>`.
  const firstOpen = source.indexOf(OPEN_TAG);
  const firstClose = source.indexOf(CLOSE_TAG);
  if (firstClose !== -1 && (firstOpen === -1 || firstClose < firstOpen)) {
    const preThought = source.slice(0, firstClose).trim();
    if (preThought) {
      thoughtParts.push(preThought);
    }
    cursor = firstClose + CLOSE_TAG.length;
  }

  while (cursor < source.length) {
    const openIdx = source.indexOf(OPEN_TAG, cursor);
    if (openIdx === -1) {
      answerParts.push(source.slice(cursor));
      break;
    }

    if (openIdx > cursor) {
      answerParts.push(source.slice(cursor, openIdx));
    }

    const innerStart = openIdx + OPEN_TAG.length;
    const closeIdx = source.indexOf(CLOSE_TAG, innerStart);
    if (closeIdx === -1) {
      const pendingThought = source.slice(innerStart).trim();
      if (pendingThought) {
        thoughtParts.push(pendingThought);
      }
      isThinkingOpen = true;
      break;
    }

    const closedThought = source.slice(innerStart, closeIdx).trim();
    if (closedThought) {
      thoughtParts.push(closedThought);
    }
    cursor = closeIdx + CLOSE_TAG.length;
  }

  // If explicit reasoning is streaming in and no answer characters have appeared yet, mark thinking open.
  const combinedThinking = thoughtParts.join("\n\n").trim();
  const combinedAnswer = answerParts.join("").trim();
  if (!isThinkingOpen && trimmedExplicit.length > 0 && combinedAnswer.length === 0) {
    isThinkingOpen = true;
  }

  return {
    thinking: combinedThinking,
    answer: combinedAnswer,
    isThinkingOpen,
  };
}

/**
 * Rough token estimate for displaying "Thought for X tokens" when the runtime
 * does not report a separate reasoning token count.
 */
export function estimateTokenCount(text: string): number {
  const trimmed = text.trim();
  if (!trimmed) return 0;
  return Math.max(1, Math.round(trimmed.length / 4));
}

/**
 * Ensures a finalized assistant reply is never blank when tokens were generated
 * (for example, if a reasoning model spent its entire budget inside <think>).
 */
export function finalizeAssistantOutput(
  parsed: ParsedThinkOutput,
  options: { enableThinking: boolean },
): { text: string; thinking: string } {
  if (parsed.answer.length > 0) {
    return {
      text: parsed.answer,
      thinking: parsed.thinking,
    };
  }

  if (parsed.thinking.length > 0) {
    if (!options.enableThinking) {
      return {
        text: parsed.thinking,
        thinking: "",
      };
    }
    return {
      text: "The model reached the token limit while thinking. Open the Thought block above to read its reasoning, or ask a shorter follow-up.",
      thinking: parsed.thinking,
    };
  }

  return {
    text: "",
    thinking: "",
  };
}
