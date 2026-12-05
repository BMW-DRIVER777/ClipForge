import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import dotenv from 'dotenv';
import express from 'express';
import multer from 'multer';
import { getAiCapabilities, runTranscriptionPipeline } from './server/ai.ts';
import {
  detectInterestingHighlights,
  extractAudioWav,
  extractWaveform,
  probeVideo,
  runFfmpegExport,
} from './server/ffmpeg.ts';
import {
  cleanupExpiredTempFiles,
  cleanupWorkspaceTempFiles,
  ensureStorageDirs,
  getProjectDir,
  getProjectRecord,
  getWorkspaceDiskUsageBytes,
  isValidUuid,
  MAX_CLIP_DURATION_SEC,
  MAX_SOURCE_DURATION_SEC,
  MAX_UPLOAD_BYTES,
  readWorkspaceStore,
  safeResolve,
  STORAGE_ROOT,
  TEMP_TTL_MS,
  upsertProjectRecord,
  verifyCsrfMiddleware,
  workspaceMiddleware,
  writeWorkspaceStore,
} from './server/storage.ts';
import type { WorkspaceRequest } from './server/storage.ts';
import type {
  AiEngine,
  ExportJobState,
  ProjectRecord,
  ProjectSettings,
  SubtitleCue,
  SubtitleLanguage,
  TranscribeJobState,
} from './server/types.ts';

dotenv.config();

ensureStorageDirs();
const INCOMING_DIR = safeResolve(STORAGE_ROOT, 'incoming');
fs.mkdirSync(INCOMING_DIR, { recursive: true });

const ALLOWED_EXTENSIONS = new Set(['.mp4', '.mov', '.webm']);
const ALLOWED_MIMES = new Set([
  'video/mp4',
  'video/quicktime',
  'video/webm',
  'application/octet-stream',
]);

const upload = multer({
  storage: multer.diskStorage({
    destination: (_req, _file, cb) => cb(null, INCOMING_DIR),
    filename: (_req, file, cb) => {
      const ext = path.extname(file.originalname || '').toLowerCase();
      const safeExt = ALLOWED_EXTENSIONS.has(ext) ? ext : '.mp4';
      cb(null, `${crypto.randomUUID()}${safeExt}`);
    },
  }),
  limits: {
    fileSize: MAX_UPLOAD_BYTES,
    files: 1,
  },
  fileFilter: (_req, file, cb) => {
    const ext = path.extname(file.originalname || '').toLowerCase();
    const mime = (file.mimetype || '').toLowerCase();
    if (!ALLOWED_EXTENSIONS.has(ext)) {
      cb(new Error('Nieobsługiwany format pliku. Dozwolone są wyłącznie pliki MP4, MOV oraz WebM.'));
      return;
    }
    if (mime && !ALLOWED_MIMES.has(mime)) {
      cb(new Error('Nieprawidłowy typ MIME pliku wideo. Prześlij plik MP4, MOV lub WebM.'));
      return;
    }
    cb(null, true);
  },
});

const exportJobs = new Map<string, ExportJobState>();
const transcribeJobs = new Map<string, TranscribeJobState>();

function streamVideoWithRange(req: express.Request, res: express.Response, filePath: string, mimeType: string): void {
  if (!fs.existsSync(filePath)) {
    res.status(404).json({ error: 'Plik wideo nie istnieje lub wygasł.' });
    return;
  }

  const stat = fs.statSync(filePath);
  const fileSize = stat.size;
  const range = req.headers.range;

  res.setHeader('Accept-Ranges', 'bytes');
  res.setHeader('Content-Type', mimeType);
  res.setHeader('Cache-Control', 'no-store');

  if (range) {
    const parts = range.replace(/bytes=/, '').split('-');
    const start = parseInt(parts[0], 10);
    const end = parts[1] ? parseInt(parts[1], 10) : fileSize - 1;

    if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || start >= fileSize || end < start) {
      res.status(416).setHeader('Content-Range', `bytes */${fileSize}`).end();
      return;
    }

    const clampedEnd = Math.min(end, fileSize - 1);
    const chunkSize = clampedEnd - start + 1;
    res.status(206);
    res.setHeader('Content-Range', `bytes ${start}-${clampedEnd}/${fileSize}`);
    res.setHeader('Content-Length', chunkSize);
    fs.createReadStream(filePath, { start, end: clampedEnd }).pipe(res);
    return;
  }

  res.status(200);
  res.setHeader('Content-Length', fileSize);
  fs.createReadStream(filePath).pipe(res);
}

function sanitizeFilenameBase(name: string): string {
  const cleaned = name
    .replace(/\.[^/.]+$/, '')
    .replace(/[^a-zA-Z0-9ąćęłńóśźżĄĆĘŁŃÓŚŹŻ_-]+/g, '_')
    .replace(/^_+|_+$/g, '')
    .slice(0, 60);
  return cleaned || 'clipforge_klip';
}

function normalizeOptionalYouTubeRef(raw: unknown): string | undefined {
  if (typeof raw !== 'string' || !raw.trim()) return undefined;
  try {
    const parsed = new URL(raw.trim());
    if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') return undefined;
    const host = parsed.hostname.toLowerCase();
    const allowedHosts = new Set([
      'youtube.com',
      'www.youtube.com',
      'm.youtube.com',
      'youtu.be',
      'youtube-nocookie.com',
    ]);
    if (!allowedHosts.has(host)) return undefined;
    let id = '';
    if (host === 'youtu.be') {
      id = parsed.pathname.split('/').filter(Boolean)[0] || '';
    } else if (parsed.pathname.startsWith('/shorts/') || parsed.pathname.startsWith('/embed/') || parsed.pathname.startsWith('/live/')) {
      id = parsed.pathname.split('/').filter(Boolean)[1] || '';
    } else {
      id = parsed.searchParams.get('v') || '';
    }
    if (!/^[a-zA-Z0-9_-]{11}$/.test(id)) return undefined;
    return `https://www.youtube.com/watch?v=${id}`;
  } catch {
    return undefined;
  }
}

function clampSettings(raw: Partial<ProjectSettings>, duration: number): ProjectSettings {
  const startTime = Math.max(0, Math.min(duration - 0.5, Number(raw.startTime ?? 0) || 0));
  const maxEnd = Math.min(duration, startTime + MAX_CLIP_DURATION_SEC);
  const rawEnd = Number(raw.endTime ?? Math.min(duration, 30)) || Math.min(duration, 30);
  const endTime = Math.max(startTime + 0.5, Math.min(maxEnd, rawEnd));

  return {
    startTime: Number(startTime.toFixed(2)),
    endTime: Number(endTime.toFixed(2)),
    format: raw.format === '16:9' || raw.format === '1:1' ? raw.format : '9:16',
    resolution: raw.resolution === '720p' ? '720p' : '1080p',
    cropMode: raw.cropMode === 'contain' ? 'contain' : 'cover',
    panX: Math.max(-100, Math.min(100, Number(raw.panX ?? 0) || 0)),
    panY: Math.max(-100, Math.min(100, Number(raw.panY ?? 0) || 0)),
    keepAudio: raw.keepAudio !== false,
    subtitles: {
      enabled: raw.subtitles?.enabled !== false,
      language: raw.subtitles?.language === 'en' ? 'en' : 'pl',
      translateEnToPl: Boolean(raw.subtitles?.translateEnToPl),
      engine: raw.subtitles?.engine === 'gemini' ? 'gemini' : 'local-whisper',
      style:
        raw.subtitles?.style === 'classic' ||
        raw.subtitles?.style === 'minimal' ||
        raw.subtitles?.style === 'bold'
          ? raw.subtitles.style
          : 'viral',
      color: /^#[0-9a-fA-F]{6}$/.test(raw.subtitles?.color || '') ? raw.subtitles!.color : '#FFFFFF',
      highlightColor: /^#[0-9a-fA-F]{6}$/.test(raw.subtitles?.highlightColor || '')
        ? raw.subtitles!.highlightColor
        : '#22C55E',
      fontSize: Math.max(32, Math.min(110, Number(raw.subtitles?.fontSize ?? 64) || 64)),
      position:
        raw.subtitles?.position === 'top' || raw.subtitles?.position === 'middle'
          ? raw.subtitles.position
          : 'bottom',
    },
  };
}

function getSourceFilePath(workspaceId: string, project: ProjectRecord): string {
  const projDir = getProjectDir(workspaceId, project.id);
  const ext = path.extname(project.originalFilename || '.mp4').toLowerCase();
  const safeExt = ALLOWED_EXTENSIONS.has(ext) ? ext : '.mp4';
  return safeResolve(projDir, `source${safeExt}`);
}

async function createApp() {
  const app = express();
  app.set('trust proxy', 1);
  app.use(express.json({ limit: '5mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true, service: 'CLIPFORGE' });
  });

  app.use('/api', workspaceMiddleware);
  app.use('/api', verifyCsrfMiddleware);

  app.get('/api/ai/status', (_req, res) => {
    res.json(getAiCapabilities());
  });

  app.get('/api/workspace', (req: WorkspaceRequest, res) => {
    const workspaceId = req.workspaceId!;
    const store = readWorkspaceStore(workspaceId);
    const enrichedProjects = store.projects.map((p) => {
      const projDir = getProjectDir(workspaceId, p.id);
      const sourceExists = fs.existsSync(getSourceFilePath(workspaceId, p));
      const exportExists = p.lastExportFile ? fs.existsSync(safeResolve(projDir, p.lastExportFile)) : false;
      return {
        ...p,
        sourceAvailable: sourceExists,
        exportAvailable: exportExists,
      };
    });

    res.json({
      generatedCount: store.generatedCount,
      preferences: store.preferences,
      projects: enrichedProjects,
      diskUsageBytes: getWorkspaceDiskUsageBytes(workspaceId),
      limits: {
        maxUploadBytes: MAX_UPLOAD_BYTES,
        maxSourceDurationSec: MAX_SOURCE_DURATION_SEC,
        maxClipDurationSec: MAX_CLIP_DURATION_SEC,
        tempTtlMinutes: Math.round(TEMP_TTL_MS / 60000),
      },
      aiCapabilities: getAiCapabilities(),
    });
  });

  app.put('/api/workspace/preferences', (req: WorkspaceRequest, res) => {
    const workspaceId = req.workspaceId!;
    const store = readWorkspaceStore(workspaceId);
    const body = req.body || {};
    store.preferences = {
      defaultFormat:
        body.defaultFormat === '16:9' || body.defaultFormat === '1:1' ? body.defaultFormat : '9:16',
      defaultResolution: body.defaultResolution === '720p' ? '720p' : '1080p',
      defaultLanguage: body.defaultLanguage === 'en' ? 'en' : 'pl',
      defaultStyle:
        body.defaultStyle === 'classic' || body.defaultStyle === 'minimal' || body.defaultStyle === 'bold'
          ? body.defaultStyle
          : 'viral',
      preferredEngine: body.preferredEngine === 'gemini' ? 'gemini' : 'local-whisper',
    };
    writeWorkspaceStore(store);
    res.json({ preferences: store.preferences });
  });

  app.post('/api/workspace/cleanup', (req: WorkspaceRequest, res) => {
    const workspaceId = req.workspaceId!;
    const result = cleanupWorkspaceTempFiles(workspaceId);
    res.json({
      ...result,
      diskUsageBytes: getWorkspaceDiskUsageBytes(workspaceId),
    });
  });

  app.post('/api/projects/upload', (req: WorkspaceRequest, res) => {
    upload.single('video')(req, res, async (uploadErr) => {
      if (uploadErr) {
        const message =
          uploadErr instanceof multer.MulterError && uploadErr.code === 'LIMIT_FILE_SIZE'
            ? `Plik przekracza maksymalny rozmiar ${Math.round(MAX_UPLOAD_BYTES / (1024 * 1024))} MB.`
            : uploadErr.message || 'Błąd podczas przesyłania pliku.';
        res.status(400).json({ error: message });
        return;
      }

      if (!req.file) {
        res.status(400).json({ error: 'Nie przesłano żadnego pliku wideo.' });
        return;
      }

      const uploadedTempPath = req.file.path;
      const workspaceId = req.workspaceId!;

      try {
        const probe = await probeVideo(uploadedTempPath);
        if (probe.duration < 0.5) {
          throw new Error('Film jest zbyt krótki (minimum 0.5 sekundy).');
        }
        if (probe.duration > MAX_SOURCE_DURATION_SEC) {
          throw new Error(
            `Film przekracza maksymalną długość ${Math.round(MAX_SOURCE_DURATION_SEC / 60)} minut.`
          );
        }

        const projectId = crypto.randomUUID();
        const projDir = getProjectDir(workspaceId, projectId);
        fs.mkdirSync(projDir, { recursive: true });

        const ext = path.extname(req.file.originalname || '.mp4').toLowerCase();
        const safeExt = ALLOWED_EXTENSIONS.has(ext) ? ext : '.mp4';
        const destPath = safeResolve(projDir, `source${safeExt}`);
        fs.renameSync(uploadedTempPath, destPath);

        const waveform = await extractWaveform(destPath, probe.hasAudio, 96);
        const highlights = detectInterestingHighlights(waveform, probe.duration, probe.hasAudio);
        const store = readWorkspaceStore(workspaceId);
        const prefs = store.preferences;

        const firstHighlight = highlights[0];
        const defaultStart = firstHighlight ? firstHighlight.startTime : 0;
        const defaultEnd = firstHighlight
          ? firstHighlight.endTime
          : Number(Math.min(probe.duration, 45).toFixed(2));
        const youtubeUrl = normalizeOptionalYouTubeRef(req.body?.youtubeUrl);
        const now = Date.now();
        const mimeMap: Record<string, string> = {
          '.mp4': 'video/mp4',
          '.mov': 'video/quicktime',
          '.webm': 'video/webm',
        };

        const project: ProjectRecord = {
          id: projectId,
          workspaceId,
          name: sanitizeFilenameBase(req.file.originalname || 'Nowy projekt'),
          originalFilename: req.file.originalname || `video${safeExt}`,
          youtubeUrl,
          fileSize: req.file.size,
          mimeType: mimeMap[safeExt] || 'video/mp4',
          duration: Number(probe.duration.toFixed(2)),
          width: probe.width,
          height: probe.height,
          hasAudio: probe.hasAudio,
          fps: probe.fps,
          waveform,
          highlights,
          settings: {
            startTime: defaultStart,
            endTime: defaultEnd,
            format: prefs.defaultFormat,
            resolution: prefs.defaultResolution,
            cropMode: 'cover',
            panX: 0,
            panY: 0,
            keepAudio: true,
            subtitles: {
              enabled: true,
              language: prefs.defaultLanguage,
              translateEnToPl: false,
              engine: prefs.preferredEngine,
              style: prefs.defaultStyle,
              color: '#FFFFFF',
              highlightColor: '#22C55E',
              fontSize: 64,
              position: 'bottom',
            },
          },
          cues: [],
          createdAt: now,
          updatedAt: now,
        };

        upsertProjectRecord(workspaceId, project);
        res.status(201).json({
          project: {
            ...project,
            sourceAvailable: true,
            exportAvailable: false,
          },
        });
      } catch (err) {
        if (fs.existsSync(uploadedTempPath)) {
          try {
            fs.unlinkSync(uploadedTempPath);
          } catch {
            // ignore
          }
        }
        const message = err instanceof Error ? err.message : 'Nie udało się przetworzyć przesłanego pliku.';
        res.status(400).json({ error: message });
      }
    });
  });

  app.get('/api/projects/:id', (req: WorkspaceRequest, res) => {
    const id = String(req.params.id);
    const workspaceId = req.workspaceId!;
    const project = getProjectRecord(workspaceId, id);
    if (!project) {
      res.status(404).json({ error: 'Projekt nie został znaleziony.' });
      return;
    }
    const projDir = getProjectDir(workspaceId, project.id);
    const sourceAvailable = fs.existsSync(getSourceFilePath(workspaceId, project));
    const exportAvailable = project.lastExportFile
      ? fs.existsSync(safeResolve(projDir, project.lastExportFile))
      : false;
    res.json({
      project: {
        ...project,
        sourceAvailable,
        exportAvailable,
      },
    });
  });

  app.patch('/api/projects/:id', (req: WorkspaceRequest, res) => {
    const id = String(req.params.id);
    const workspaceId = req.workspaceId!;
    const project = getProjectRecord(workspaceId, id);
    if (!project) {
      res.status(404).json({ error: 'Projekt nie został znaleziony.' });
      return;
    }

    const body = req.body || {};
    if (typeof body.name === 'string' && body.name.trim()) {
      project.name = body.name.trim().slice(0, 80);
    }
    if (body.settings && typeof body.settings === 'object') {
      project.settings = clampSettings(body.settings, project.duration);
    }
    if (Array.isArray(body.cues)) {
      const clipDuration = Math.max(0.5, project.settings.endTime - project.settings.startTime);
      project.cues = (body.cues as SubtitleCue[])
        .filter((c) => c && typeof c.text === 'string')
        .slice(0, 500)
        .map((c) => {
          const start = Math.max(0, Math.min(clipDuration, Number(c.start) || 0));
          const end = Math.max(start + 0.1, Math.min(clipDuration, Number(c.end) || start + 1));
          return {
            id: typeof c.id === 'string' && c.id ? c.id : crypto.randomUUID(),
            start: Number(start.toFixed(2)),
            end: Number(end.toFixed(2)),
            text: c.text.slice(0, 240),
            words: Array.isArray(c.words) ? c.words : undefined,
          };
        });
    }
    project.updatedAt = Date.now();
    upsertProjectRecord(workspaceId, project);
    res.json({ project });
  });

  app.delete('/api/projects/:id', (req: WorkspaceRequest, res) => {
    const id = String(req.params.id);
    const workspaceId = req.workspaceId!;
    if (!isValidUuid(id)) {
      res.status(400).json({ error: 'Nieprawidłowy identyfikator projektu.' });
      return;
    }
    const store = readWorkspaceStore(workspaceId);
    const idx = store.projects.findIndex((p) => p.id === id);
    if (idx === -1) {
      res.status(404).json({ error: 'Projekt nie został znaleziony.' });
      return;
    }
    store.projects.splice(idx, 1);
    writeWorkspaceStore(store);

    const projDir = getProjectDir(workspaceId, id);
    if (fs.existsSync(projDir)) {
      fs.rmSync(projDir, { recursive: true, force: true });
    }
    res.json({ deleted: true });
  });

  app.get('/api/projects/:id/source', (req: WorkspaceRequest, res) => {
    const workspaceId = req.workspaceId!;
    const project = getProjectRecord(workspaceId, String(req.params.id));
    if (!project) {
      res.status(404).json({ error: 'Projekt nie został znaleziony.' });
      return;
    }
    const sourcePath = getSourceFilePath(workspaceId, project);
    streamVideoWithRange(req, res, sourcePath, project.mimeType || 'video/mp4');
  });

  app.get('/api/projects/:id/export-preview', (req: WorkspaceRequest, res) => {
    const workspaceId = req.workspaceId!;
    const project = getProjectRecord(workspaceId, String(req.params.id));
    if (!project || !project.lastExportFile) {
      res.status(404).json({ error: 'Brak wygenerowanego pliku MP4.' });
      return;
    }
    const exportPath = safeResolve(getProjectDir(workspaceId, project.id), project.lastExportFile);
    streamVideoWithRange(req, res, exportPath, 'video/mp4');
  });

  app.get('/api/projects/:id/download', (req: WorkspaceRequest, res) => {
    const workspaceId = req.workspaceId!;
    const project = getProjectRecord(workspaceId, String(req.params.id));
    if (!project || !project.lastExportFile) {
      res.status(404).json({ error: 'Brak wygenerowanego pliku MP4 do pobrania.' });
      return;
    }
    const exportPath = safeResolve(getProjectDir(workspaceId, project.id), project.lastExportFile);
    if (!fs.existsSync(exportPath)) {
      res.status(404).json({ error: 'Wygenerowany plik MP4 wygasł lub został usunięty.' });
      return;
    }
    const downloadName = `${sanitizeFilenameBase(project.name)}_${project.settings.format.replace(':', 'x')}.mp4`;
    res.download(exportPath, downloadName);
  });

  app.post('/api/projects/:id/highlights', async (req: WorkspaceRequest, res) => {
    const workspaceId = req.workspaceId!;
    const project = getProjectRecord(workspaceId, String(req.params.id));
    if (!project) {
      res.status(404).json({ error: 'Projekt nie został znaleziony.' });
      return;
    }
    const sourcePath = getSourceFilePath(workspaceId, project);
    if (!fs.existsSync(sourcePath)) {
      res.status(404).json({ error: 'Plik źródłowy wideo wygasł. Prześlij film ponownie.' });
      return;
    }

    const waveform =
      project.waveform && project.waveform.length > 0
        ? project.waveform
        : await extractWaveform(sourcePath, project.hasAudio, 96);
    const highlights = detectInterestingHighlights(waveform, project.duration, project.hasAudio);
    project.waveform = waveform;
    project.highlights = highlights;
    project.updatedAt = Date.now();
    upsertProjectRecord(workspaceId, project);
    res.json({ highlights, project });
  });

  app.post('/api/projects/:id/transcribe', (req: WorkspaceRequest, res) => {
    const workspaceId = req.workspaceId!;
    const project = getProjectRecord(workspaceId, String(req.params.id));
    if (!project) {
      res.status(404).json({ error: 'Projekt nie został znaleziony.' });
      return;
    }

    const sourcePath = getSourceFilePath(workspaceId, project);
    if (!fs.existsSync(sourcePath)) {
      res.status(404).json({ error: 'Plik źródłowy wideo wygasł. Prześlij film ponownie.' });
      return;
    }

    if (!project.hasAudio) {
      res.status(400).json({ error: 'Ten plik wideo nie zawiera ścieżki dźwiękowej do rozpoznania mowy.' });
      return;
    }

    const body = req.body || {};
    const startTime = Math.max(0, Number(body.startTime ?? project.settings.startTime) || 0);
    const endTime = Math.min(project.duration, Number(body.endTime ?? project.settings.endTime) || project.duration);
    const clipDuration = endTime - startTime;
    if (clipDuration < 0.5 || clipDuration > MAX_CLIP_DURATION_SEC) {
      res.status(400).json({
        error: `Długość wybranego fragmentu musi mieścić się między 0.5s a ${MAX_CLIP_DURATION_SEC}s.`,
      });
      return;
    }

    const language: SubtitleLanguage = body.language === 'en' ? 'en' : 'pl';
    const translateEnToPl = Boolean(body.translateEnToPl) && language === 'en';
    const engine: AiEngine = body.engine === 'gemini' ? 'gemini' : 'local-whisper';

    if (engine === 'gemini') {
      const caps = getAiCapabilities();
      if (!caps.gemini.available) {
        res.status(400).json({ error: caps.gemini.reason });
        return;
      }
    }

    const jobId = crypto.randomUUID();
    const job: TranscribeJobState = {
      jobId,
      projectId: project.id,
      workspaceId,
      status: 'extracting_audio',
      stage: 'Wyodrębnianie ścieżki audio z wybranego fragmentu...',
      progress: 6,
      createdAt: Date.now(),
    };
    transcribeJobs.set(jobId, job);

    const projDir = getProjectDir(workspaceId, project.id);
    const wavPath = safeResolve(projDir, `audio_${jobId}.wav`);

    (async () => {
      try {
        await extractAudioWav(sourcePath, startTime, endTime, wavPath);

        const result = await runTranscriptionPipeline({
          wavPath,
          engine,
          language,
          translateEnToPl,
          clipDuration,
          onStatus: (status, stage, progress) => {
            job.status = status;
            job.stage = stage;
            job.progress = progress;
          },
        });

        const latestProject = getProjectRecord(workspaceId, project.id);
        if (latestProject) {
          latestProject.cues = result.cues;
          latestProject.settings.subtitles.enabled = true;
          latestProject.settings.subtitles.language = language;
          latestProject.settings.subtitles.translateEnToPl = translateEnToPl;
          latestProject.settings.subtitles.engine = result.engineUsed;
          latestProject.updatedAt = Date.now();
          upsertProjectRecord(workspaceId, latestProject);
        }

        job.status = 'completed';
        job.progress = 100;
        job.cues = result.cues;
        job.engineUsed = result.engineUsed;
        job.stage =
          result.cues.length > 0
            ? `Wygenerowano ${result.cues.length} segmentów napisów.`
            : 'Nie wykryto wyraźnej mowy w wybranym fragmencie. Możesz dodać napisy ręcznie.';
      } catch (err) {
        job.status = 'error';
        job.error = err instanceof Error ? err.message : 'Błąd podczas generowania napisów AI.';
        job.stage = job.error;
      } finally {
        if (fs.existsSync(wavPath)) {
          try {
            fs.unlinkSync(wavPath);
          } catch {
            // ignore
          }
        }
      }
    })();

    res.status(202).json({ jobId });
  });

  app.get('/api/jobs/transcribe/:jobId', (req: WorkspaceRequest, res) => {
    const job = transcribeJobs.get(String(req.params.jobId));
    if (!job || job.workspaceId !== req.workspaceId) {
      res.status(404).json({ error: 'Zadanie rozpoznawania mowy nie istnieje.' });
      return;
    }
    res.json(job);
  });

  app.post('/api/projects/:id/export', (req: WorkspaceRequest, res) => {
    const workspaceId = req.workspaceId!;
    const project = getProjectRecord(workspaceId, String(req.params.id));
    if (!project) {
      res.status(404).json({ error: 'Projekt nie został znaleziony.' });
      return;
    }

    const sourcePath = getSourceFilePath(workspaceId, project);
    if (!fs.existsSync(sourcePath)) {
      res.status(404).json({ error: 'Plik źródłowy wideo wygasł. Prześlij film ponownie.' });
      return;
    }

    const body = req.body || {};
    const nextSettings = body.settings
      ? clampSettings(body.settings, project.duration)
      : clampSettings(project.settings, project.duration);

    const clipDuration = nextSettings.endTime - nextSettings.startTime;
    if (clipDuration < 0.5 || clipDuration > MAX_CLIP_DURATION_SEC) {
      res.status(400).json({
        error: `Długość eksportowanego klipu musi wynosić od 0.5s do ${MAX_CLIP_DURATION_SEC}s.`,
      });
      return;
    }

    const nextCues: SubtitleCue[] = Array.isArray(body.cues)
      ? (body.cues as SubtitleCue[]).map((c) => ({
          id: c.id || crypto.randomUUID(),
          start: Math.max(0, Math.min(clipDuration, Number(c.start) || 0)),
          end: Math.max(0.1, Math.min(clipDuration, Number(c.end) || 1)),
          text: String(c.text || '').slice(0, 240),
          words: Array.isArray(c.words) ? c.words : undefined,
        }))
      : project.cues;

    project.settings = nextSettings;
    project.cues = nextCues;
    project.updatedAt = Date.now();
    upsertProjectRecord(workspaceId, project);

    const jobId = crypto.randomUUID();
    const outputFilename = `export_${jobId}.mp4`;
    const job: ExportJobState = {
      jobId,
      projectId: project.id,
      workspaceId,
      status: 'processing',
      stage: 'Przygotowanie potoku FFmpeg...',
      progress: 4,
      createdAt: Date.now(),
    };
    exportJobs.set(jobId, job);

    const projDir = getProjectDir(workspaceId, project.id);

    (async () => {
      try {
        const prevExport = project.lastExportFile;
        const result = await runFfmpegExport({
          inputPath: sourcePath,
          projectDir: projDir,
          outputFilename,
          hasAudio: project.hasAudio,
          settings: nextSettings,
          cues: nextCues,
          onProgress: (progress, stage) => {
            job.progress = progress;
            job.stage = stage;
          },
        });

        if (prevExport && prevExport !== outputFilename) {
          const oldPath = safeResolve(projDir, prevExport);
          if (fs.existsSync(oldPath)) {
            try {
              fs.unlinkSync(oldPath);
            } catch {
              // ignore
            }
          }
        }

        const store = readWorkspaceStore(workspaceId);
        const idx = store.projects.findIndex((p) => p.id === project.id);
        if (idx !== -1) {
          store.projects[idx].lastExportFile = outputFilename;
          store.projects[idx].lastExportSize = result.fileSize;
          store.projects[idx].lastExportDuration = Number(clipDuration.toFixed(2));
          store.projects[idx].lastExportAt = Date.now();
          store.projects[idx].updatedAt = Date.now();
        }
        store.generatedCount += 1;
        writeWorkspaceStore(store);

        job.status = 'completed';
        job.progress = 100;
        job.stage = 'Gotowe! Film MP4 wygenerowany.';
        job.fileSize = result.fileSize;
        job.outputUrl = `/api/projects/${project.id}/export-preview?t=${Date.now()}`;
        job.downloadUrl = `/api/projects/${project.id}/download`;
      } catch (err) {
        job.status = 'error';
        job.error = err instanceof Error ? err.message : 'Błąd podczas renderowania wideo.';
        job.stage = job.error;
      }
    })();

    res.status(202).json({ jobId });
  });

  app.get('/api/jobs/export/:jobId', (req: WorkspaceRequest, res) => {
    const job = exportJobs.get(String(req.params.jobId));
    if (!job || job.workspaceId !== req.workspaceId) {
      res.status(404).json({ error: 'Zadanie eksportu nie istnieje.' });
      return;
    }
    res.json(job);
  });

  if (process.env.NODE_ENV === 'production') {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  setInterval(() => {
    cleanupExpiredTempFiles();
  }, 10 * 60 * 1000).unref();

  const port = Number(process.env.PORT) || 3000;
  app.listen(port, '0.0.0.0', () => {
    console.log(`CLIPFORGE server running on http://0.0.0.0:${port}`);
  });
}

createApp().catch((err) => {
  console.error('Failed to start CLIPFORGE server:', err);
  process.exit(1);
});
