import { useState } from "react";
import { buildCharacterSystemPrompt, parseElizaCharacterJson } from "../eliza.ts";
import type { ElizaCharacter } from "../types.ts";

interface CharacterPanelProps {
  readonly characters: readonly ElizaCharacter[];
  readonly activeCharacter: ElizaCharacter;
  readonly onSelectCharacter: (name: string) => void;
  readonly onImportCharacter: (character: ElizaCharacter) => void;
}

export function CharacterPanel({
  characters,
  activeCharacter,
  onSelectCharacter,
  onImportCharacter,
}: CharacterPanelProps) {
  const [showImporter, setShowImporter] = useState(false);
  const [showPrompt, setShowPrompt] = useState(false);
  const [rawJson, setRawJson] = useState("");
  const [importError, setImportError] = useState<string | null>(null);
  const [importSuccess, setImportSuccess] = useState<string | null>(null);

  const systemPrompt = buildCharacterSystemPrompt(activeCharacter);
  const bioList = Array.isArray(activeCharacter.bio)
    ? activeCharacter.bio
    : activeCharacter.bio
      ? [activeCharacter.bio]
      : [];

  function applyRawCharacter(text: string) {
    try {
      const parsed = parseElizaCharacterJson(text);
      onImportCharacter(parsed);
      setImportError(null);
      setImportSuccess(`Saved "${parsed.name}" to local storage.`);
      setRawJson("");
      setShowImporter(false);
    } catch (error) {
      setImportSuccess(null);
      setImportError(error instanceof Error ? error.message : "Failed to parse character.json.");
    }
  }

  async function handleFileUpload(file: File | null) {
    if (!file) return;
    const text = await file.text();
    applyRawCharacter(text);
  }

  return (
    <div className="character-panel" aria-label="ElizaOS character settings">
      <div className="character-top">
        <div className="character-select-group">
          <strong>Character:</strong>
          <select
            aria-label="Select ElizaOS character"
            value={activeCharacter.name}
            onChange={(event) => onSelectCharacter(event.target.value)}
          >
            {characters.map((character) => (
              <option key={character.name} value={character.name}>
                {character.name}
              </option>
            ))}
          </select>
          {activeCharacter.adjectives && activeCharacter.adjectives.length > 0 ? (
            <span className="runtime-metrics">
              {activeCharacter.adjectives.slice(0, 4).join(", ")}
            </span>
          ) : null}
        </div>
        <div className="model-actions">
          <button
            type="button"
            className="btn btn-small"
            onClick={() => setShowPrompt((prev) => !prev)}
          >
            {showPrompt ? "Hide System Prompt" : "Inspect Prompt"}
          </button>
          <button
            type="button"
            className="btn btn-small"
            onClick={() => setShowImporter((prev) => !prev)}
          >
            {showImporter ? "Close Import" : "Paste / Drop character.json"}
          </button>
        </div>
      </div>

      {bioList.length > 0 ? <p className="character-bio">{bioList[0]}</p> : null}
      {importSuccess ? <div className="tag tag-ok">{importSuccess}</div> : null}

      {showPrompt ? <pre className="character-prompt-box">{systemPrompt}</pre> : null}

      {showImporter ? (
        <div
          className="character-importer"
          onDragOver={(event) => event.preventDefault()}
          onDrop={(event) => {
            event.preventDefault();
            const file = event.dataTransfer.files?.[0] ?? null;
            void handleFileUpload(file);
          }}
        >
          <div className="runtime-row">
            <span>Drop an elizaOS character.json file or paste JSON below:</span>
            <input
              type="file"
              accept=".json,application/json"
              aria-label="Upload character.json"
              onChange={(event) => void handleFileUpload(event.target.files?.[0] ?? null)}
            />
          </div>
          <textarea
            value={rawJson}
            onChange={(event) => setRawJson(event.target.value)}
            placeholder='{"name":"MyAgent","system":"You are...","bio":["..."],"style":{"all":["..."]}}'
          />
          {importError ? <p className="oom-warning">{importError}</p> : null}
          <div className="model-actions">
            <button
              type="button"
              className="btn btn-primary btn-small"
              onClick={() => applyRawCharacter(rawJson)}
              disabled={!rawJson.trim()}
            >
              Save Character Locally
            </button>
          </div>
        </div>
      ) : null}
    </div>
  );
}
