// Threat read-out + offline explainer, mirroring the Python service so the
// static site is fully functional without a backend.
import type { Detection } from "./detector";

export type Level = "clear" | "caution" | "elevated" | "critical";

export interface Threat {
  level: Level;
  score: number;
  count: number;
  headline: string;
  detail: string;
  maxConfidence: number;
  coverage: number; // fraction of frame occupied by nearest drone
}

export function assess(dets: Detection[], w: number, h: number): Threat {
  const drones = dets.filter((d) => d.label === "drone");
  if (drones.length === 0) {
    return {
      level: "clear",
      score: 0,
      count: 0,
      headline: "No drone detected",
      detail: "No airborne drone signature was found in this frame.",
      maxConfidence: 0,
      coverage: 0,
    };
  }
  const frame = Math.max(1, w * h);
  const maxConf = Math.max(...drones.map((d) => d.score));
  const largest = Math.max(
    ...drones.map((d) => ((d.box[2] - d.box[0]) * (d.box[3] - d.box[1])) / frame)
  );
  const proximity = Math.min(1, largest * 12);
  const score =
    0.55 * maxConf + 0.3 * proximity + 0.15 * Math.min(1, drones.length / 3);

  let level: Level;
  let headline: string;
  if (score >= 0.75) [level, headline] = ["critical", "Drone at close range"];
  else if (score >= 0.55) [level, headline] = ["elevated", "Confirmed drone in airspace"];
  else if (score >= 0.35) [level, headline] = ["caution", "Probable drone detected"];
  else [level, headline] = ["caution", "Low-confidence drone signature"];

  const plural = drones.length > 1 ? "drones" : "drone";
  return {
    level,
    score: Math.round(score * 1000) / 1000,
    count: drones.length,
    headline,
    detail: `${drones.length} ${plural} detected, peak confidence ${Math.round(
      maxConf * 100
    )}%. Nearest drone occupies ${(largest * 100).toFixed(1)}% of the frame.`,
    maxConfidence: maxConf,
    coverage: largest,
  };
}

const GUARD = ["jam", "spoof", "disable", "shoot", "destroy", "take down", "takedown", "hack", "kill", "neutralize", "neutralise"];

type Intent =
  | "guard" | "danger" | "bird" | "distance" | "action"
  | "confidence" | "count" | "how" | "explain";

// Classify a question into an intent. Deliberately tolerant of short, casual or
// one-word input ("bird?", "dangerous", "closer", "why") so the assistant can
// lean on the current detection context instead of asking the user to rephrase.
function classify(q: string): Intent {
  const s = q.toLowerCase();
  if (GUARD.some((g) => s.includes(g))) return "guard";
  if (/(danger|threat|risk|harm|safe|hostile|attack|scared|worr)/.test(s)) return "danger";
  if (/(bird|plane|aircraft|balloon|kite|helicopter|false)/.test(s)) return "bird";
  if (/(close|far|distance|range|near|how big|size|away)/.test(s)) return "distance";
  if (/(do|action|should|now|next|respond|report|escalat|handle|protocol)/.test(s)) return "action";
  if (/(confiden|sure|certain|accura|percent|%|reliab|trust)/.test(s)) return "confidence";
  if (/(how many|count|number|several|multiple)/.test(s)) return "count";
  if (/(how (does|do)|work|model|train|onnx|browser|offline|privacy)/.test(s)) return "how";
  return "explain";
}

// Offline, grounded explainer used when no API/LLM is configured. English only;
// full multilingual answers come from the Gemini-backed service when available.
export function localExplain(question: string, t: Threat): string {
  const intent = classify(question);
  const hasDrone = t.count > 0;

  switch (intent) {
    case "guard":
      return (
        "SkyWarden only detects and classifies drones; it does not interdict. " +
        "Jamming, spoofing, or disabling a drone is restricted to authorised operators " +
        "and is illegal for civilians in most jurisdictions. Log the detection, verify it, " +
        "and escalate through your site's authorised response procedure."
      );

    case "danger":
      if (!hasDrone)
        return "Nothing is in the frame right now, so there is no threat to assess. The read-out is CLEAR.";
      return (
        `The read-out is ${t.level.toUpperCase()}. Detection confidence reflects how certain the ` +
        "model is that this is a drone, not whether it intends harm. Treat a larger, closer, " +
        `higher-confidence contact as more time-critical: ${t.detail} Verify the signature and ` +
        "follow your escalation procedure."
      );

    case "bird":
      return (
        "Birds flap and change silhouette frame to frame; multirotor drones hold a rigid cross or " +
        "X planform and tend to hover. Crewed aircraft are larger and follow published corridors. " +
        "This detector is trained to fire only on drones, so birds and aircraft read as 'no drone' " +
        (hasDrone
          ? "In this frame, the current contact matched the drone signature."
          : "Nothing in this frame matched the drone signature.")
      );

    case "distance":
      if (!hasDrone)
        return "No drone is in frame, so there is no range estimate to give.";
      return (
        `Optical size is the only range cue here: the nearest drone fills ${(t.coverage * 100).toFixed(1)}% ` +
        "of the frame. A drone that fills more of the frame is closer and leaves less reaction time. " +
        "This is a relative proxy, not a calibrated distance."
      );

    case "action":
      if (!hasDrone)
        return "No drone detected, so no action is required. Keep monitoring the feed.";
      return (
        `At ${t.level.toUpperCase()}: confirm the contact is a drone, note its heading and the time, ` +
        "log the detection, and escalate through your site's authorised response procedure. " +
        "SkyWarden detects and reports only; it does not interdict."
      );

    case "confidence":
      if (!hasDrone)
        return "No contact in frame. Lower the confidence slider if you expected a drone and want the model to report weaker signatures.";
      return (
        `Peak confidence is ${Math.round(t.maxConfidence * 100)}%. That is the model's certainty that ` +
        "the box contains a drone, set against the confidence slider. Raise the slider to suppress weak " +
        "detections; lower it to surface faint or distant ones."
      );

    case "count":
      return hasDrone
        ? `${t.count} drone${t.count > 1 ? "s" : ""} in this frame. ${t.detail}`
        : "No drones in this frame.";

    case "how":
      return (
        "SkyWarden runs a fine-tuned YOLOv8n detector as ONNX, entirely in your browser via ONNX " +
        "Runtime Web. The image never leaves your device. It letterboxes the frame to 512 px, runs " +
        "one forward pass, then filters boxes by confidence and non-max suppression to produce the read-out."
      );

    case "explain":
    default:
      if (!hasDrone)
        return (
          "No drone was detected in this frame, so no action is required. Birds and distant aircraft " +
          "are reported as 'no drone'. If you expected a drone, lower the confidence threshold or try a clearer frame."
        );
      return (
        `Read-out: ${t.level.toUpperCase()}. ${t.detail} Optical size is a proxy for range: a drone ` +
        "filling more of the frame is closer and leaves less reaction time. Verify the signature, " +
        "track its heading, and follow your escalation procedure. Confidence reflects detection " +
        "certainty, not hostile intent."
      );
  }
}

// Context-aware suggested questions. They adapt to the current read-out so a
// user can keep probing with a click instead of typing.
export function suggestions(t: Threat | null): { q: string; label: string }[] {
  if (!t || t.count === 0)
    return [
      { q: "What can SkyWarden detect?", label: "What can it detect?" },
      { q: "How do I tell a drone from a bird?", label: "Drone vs bird?" },
      { q: "How does detection work?", label: "How it works" },
    ];
  return [
    { q: "Is this drone dangerous?", label: "Is it dangerous?" },
    { q: "How close is the drone?", label: "How close?" },
    { q: "What should I do now?", label: "What now?" },
    { q: "Could this be a bird?", label: "Bird?" },
  ];
}
