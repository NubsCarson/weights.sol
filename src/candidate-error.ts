export function getHttpStatusFromError(error: unknown): number | null {
  if (!error) return null;
  if (
    typeof error === "object" &&
    "status" in error &&
    typeof (error as { readonly status?: unknown }).status === "number"
  ) {
    return (error as { readonly status: number }).status;
  }
  const msg = error instanceof Error ? error.message : String(error);
  const match = /\bHTTP\s+(\d{3})\b/i.exec(msg);
  return match ? Number(match[1]) : null;
}

export function pickCandidateError(previousError: unknown, nextError: unknown): unknown {
  if (!previousError) return nextError;
  const nextStatus = getHttpStatusFromError(nextError);
  if (nextStatus === 415) {
    return previousError;
  }
  if (nextStatus === 404) {
    const prevStatus = getHttpStatusFromError(previousError);
    if (prevStatus !== 404) {
      return previousError;
    }
  }
  return nextError;
}
