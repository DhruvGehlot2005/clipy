/** Speechmatics Batch ASR (`/v2/jobs`): submit audio, poll until done, fetch json-v2 transcript. */
import { z } from "zod";
import { readFile } from "node:fs/promises";
import { throwIfAborted } from "../audio.js";
import { groupWordsIntoSegments, toTimeline, type TimedWord } from "../chunking.js";
import type { AudioInput, EngineOutput } from "./common.js";
import { joinUrl, ProviderError, requestJson, sleep } from "./http.js";

export const SPEECHMATICS_BASE_URL = "https://asr.api.speechmatics.com/v2";
export const SPEECHMATICS_DEFAULT_MODEL = "enhanced";

const CreatedJob = z.object({ id: z.string() }).passthrough();

const JobStatus = z
  .object({
    job: z
      .object({
        id: z.string(),
        status: z.string(),
      })
      .passthrough(),
  })
  .passthrough();

const Alternative = z
  .object({
    content: z.string(),
    language: z.string().optional(),
  })
  .passthrough();

const ResultItem = z
  .object({
    type: z.string(),
    start_time: z.number().optional(),
    end_time: z.number().optional(),
    attaches_to: z.string().optional(),
    alternatives: z.array(Alternative).optional(),
  })
  .passthrough();

const Transcript = z
  .object({
    metadata: z
      .object({
        transcription_config: z
          .object({
            language: z.string().optional(),
          })
          .passthrough()
          .optional(),
      })
      .passthrough()
      .optional(),
    results: z.array(ResultItem),
  })
  .passthrough();

export interface SpeechmaticsLimits {
  pollIntervalMs?: number;
  /** Give up after this long; long recordings take a while to process. */
  timeoutMs?: number;
}

function transcriptionLanguageFor(model: string): string {
  return model.startsWith("melia") || model.startsWith("oak") ? "multi" : "auto";
}

function wordsFromResults(results: z.infer<typeof ResultItem>[]): { words: TimedWord[]; language?: string } {
  const words: TimedWord[] = [];
  let detectedLanguage: string | undefined;
  let pendingPrefix = "";

  for (const item of results) {
    const alt = item.alternatives?.[0];
    const content = alt?.content;
    if (!content) continue;
    if (alt.language && alt.language !== "auto" && alt.language !== "multi") {
      detectedLanguage ??= alt.language;
    }

    if (item.type === "punctuation") {
      if (item.attaches_to === "next") {
        pendingPrefix += content;
      } else if (words.length > 0 && item.attaches_to !== "none") {
        const prev = words[words.length - 1];
        prev.text += content;
        if (typeof item.end_time === "number" && Number.isFinite(item.end_time)) {
          prev.end = Math.max(prev.end, item.end_time);
        }
      } else {
        pendingPrefix += (pendingPrefix ? " " : "") + content;
      }
      continue;
    }

    if (item.type !== "word") continue;
    if (typeof item.start_time !== "number" || !Number.isFinite(item.start_time)) continue;
    if (typeof item.end_time !== "number" || !Number.isFinite(item.end_time)) continue;

    const text = pendingPrefix ? `${pendingPrefix}${content}` : content;
    pendingPrefix = "";
    words.push({ start: item.start_time, end: item.end_time, text });
  }

  return { words, language: detectedLanguage };
}

export async function transcribeSpeechmatics(
  input: AudioInput,
  config: { apiKey: string; model?: string; baseUrl?: string },
  limits: SpeechmaticsLimits = {},
): Promise<EngineOutput> {
  const provider = "speechmatics";
  const base = config.baseUrl || SPEECHMATICS_BASE_URL;
  const model = config.model || SPEECHMATICS_DEFAULT_MODEL;
  const auth = { Authorization: `Bearer ${config.apiKey}` };
  const pollMs = limits.pollIntervalMs ?? 3000;
  const timeoutMs = limits.timeoutMs ?? 60 * 60 * 1000;

  throwIfAborted(input.signal);
  const audio = await readFile(input.wavPath);
  const form = new FormData();
  form.append(
    "config",
    JSON.stringify({
      type: "transcription",
      transcription_config: {
        language: transcriptionLanguageFor(model),
        model,
      },
    }),
  );
  form.append("data_file", new Blob([new Uint8Array(audio)], { type: "audio/wav" }), "audio.wav");

  const created = CreatedJob.safeParse(
    await requestJson(provider, joinUrl(base, "jobs"), { method: "POST", headers: auth, body: form }, input.signal),
  );
  if (!created.success) throw new ProviderError(provider, 200, "unexpected answer shape");
  const jobId = created.data.id;
  input.onProgress?.(0.2);

  const started = Date.now();
  for (;;) {
    if (Date.now() - started > timeoutMs) {
      throw new ProviderError(provider, undefined, "timed out waiting for the transcript");
    }
    await sleep(pollMs, input.signal);
    const next = JobStatus.safeParse(
      await requestJson(provider, joinUrl(base, `jobs/${encodeURIComponent(jobId)}`), { headers: auth }, input.signal),
    );
    if (!next.success) throw new ProviderError(provider, 200, "unexpected answer shape");
    const status = next.data.job.status;
    if (status === "done") break;
    if (status === "rejected" || status === "deleted" || status === "expired") {
      throw new ProviderError(provider, undefined, "the provider reported an error for this audio");
    }
    input.onProgress?.(Math.min(0.9, 0.2 + (Date.now() - started) / Math.max(60_000, input.info.durationSec * 300)));
  }

  const transcript = Transcript.safeParse(
    await requestJson(provider, joinUrl(base, `jobs/${encodeURIComponent(jobId)}/transcript?format=json-v2`), { headers: auth }, input.signal),
  );
  if (!transcript.success) throw new ProviderError(provider, 200, "unexpected answer shape");

  const { words, language: wordLanguage } = wordsFromResults(transcript.data.results);
  const metaLanguage = transcript.data.metadata?.transcription_config?.language;
  const language =
    wordLanguage ?? (metaLanguage && metaLanguage !== "auto" && metaLanguage !== "multi" ? metaLanguage : undefined);

  input.onProgress?.(1);
  return {
    segments: toTimeline(groupWordsIntoSegments(words)),
    language,
    engine: `speechmatics:${model}`,
    gaps: [],
  };
}
