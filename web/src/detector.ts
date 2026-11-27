// In-browser drone detector using ONNX Runtime Web (WASM).
// Pre/post-processing mirrors the Python service so client and API agree.
import * as ort from "onnxruntime-web";

export const IMGSZ = 512;
export const CLASSES = ["drone"];

export interface Detection {
  label: string;
  score: number;
  box: [number, number, number, number]; // x1,y1,x2,y2 in source-image pixels
}

// Serve the matching WASM binaries from a pinned CDN (works on GitHub Pages).
ort.env.wasm.wasmPaths =
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

let session: ort.InferenceSession | null = null;

export async function loadModel(url: string): Promise<void> {
  if (session) return;
  session = await ort.InferenceSession.create(url, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
}

export function isReady(): boolean {
  return session !== null;
}

interface Letterbox {
  data: Float32Array;
  scale: number;
  padX: number;
  padY: number;
}

function letterbox(source: CanvasImageSource, sw: number, sh: number): Letterbox {
  const scale = Math.min(IMGSZ / sw, IMGSZ / sh);
  const nw = Math.round(sw * scale);
  const nh = Math.round(sh * scale);
  const padX = Math.floor((IMGSZ - nw) / 2);
  const padY = Math.floor((IMGSZ - nh) / 2);

  const c = document.createElement("canvas");
  c.width = IMGSZ;
  c.height = IMGSZ;
  const ctx = c.getContext("2d")!;
  ctx.fillStyle = "rgb(114,114,114)";
  ctx.fillRect(0, 0, IMGSZ, IMGSZ);
  ctx.drawImage(source, padX, padY, nw, nh);
  const { data } = ctx.getImageData(0, 0, IMGSZ, IMGSZ);

  // HWC uint8 RGBA -> CHW float32 RGB, normalized.
  const chw = new Float32Array(3 * IMGSZ * IMGSZ);
  const plane = IMGSZ * IMGSZ;
  for (let i = 0; i < plane; i++) {
    chw[i] = data[i * 4] / 255;
    chw[plane + i] = data[i * 4 + 1] / 255;
    chw[2 * plane + i] = data[i * 4 + 2] / 255;
  }
  return { data: chw, scale, padX, padY };
}

function iou(a: number[], b: number[]): number {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]);
  const y2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  return inter / (areaA + areaB - inter + 1e-9);
}

function nms(dets: Detection[], iouThres: number): Detection[] {
  const sorted = [...dets].sort((p, q) => q.score - p.score);
  const keep: Detection[] = [];
  for (const d of sorted) {
    if (keep.every((k) => iou(k.box, d.box) <= iouThres)) keep.push(d);
  }
  return keep;
}

export async function detect(
  source: CanvasImageSource,
  sw: number,
  sh: number,
  conf = 0.25,
  iouThres = 0.45
): Promise<Detection[]> {
  if (!session) throw new Error("Model not loaded");
  const lb = letterbox(source, sw, sh);
  const input = new ort.Tensor("float32", lb.data, [1, 3, IMGSZ, IMGSZ]);
  const output = await session.run({ [session.inputNames[0]]: input });
  const out = output[session.outputNames[0]];
  const [, channels, n] = out.dims as number[]; // [1, 4+nc, N]
  const arr = out.data as Float32Array;
  const nc = channels - 4;

  const raw: Detection[] = [];
  for (let i = 0; i < n; i++) {
    let bestC = 0;
    let best = -1;
    for (let c = 0; c < nc; c++) {
      const s = arr[(4 + c) * n + i];
      if (s > best) {
        best = s;
        bestC = c;
      }
    }
    if (best < conf) continue;
    const cx = arr[i];
    const cy = arr[n + i];
    const w = arr[2 * n + i];
    const h = arr[3 * n + i];
    let x1 = (cx - w / 2 - lb.padX) / lb.scale;
    let y1 = (cy - h / 2 - lb.padY) / lb.scale;
    let x2 = (cx + w / 2 - lb.padX) / lb.scale;
    let y2 = (cy + h / 2 - lb.padY) / lb.scale;
    x1 = Math.max(0, Math.min(sw, x1));
    y1 = Math.max(0, Math.min(sh, y1));
    x2 = Math.max(0, Math.min(sw, x2));
    y2 = Math.max(0, Math.min(sh, y2));
    raw.push({ label: CLASSES[bestC] ?? "drone", score: best, box: [x1, y1, x2, y2] });
  }
  return nms(raw, iouThres);
}
