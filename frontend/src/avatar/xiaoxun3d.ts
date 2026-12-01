import type { VisemeCue } from "./lipsync";
import lineUrl from "../../../assets/xiaoxun-workshop/3d/vrm-speech-v1/audio/listening-line.wav?url";

export const listeningLine = "嗯，我在听。你慢慢说。";

// Seconds in listening-line.wav, including the 320 ms lead-in. Stops between
// clauses and the two bilabial onsets in 慢慢 let the lips meet again.
export const listeningCues: VisemeCue[] = [
    { start: 0.37, end: 0.47, v: "ee" },  // 嗯
    { start: 0.88, end: 0.90, v: "ou" },  // 我
    { start: 0.93, end: 0.97, v: "oh" },
    { start: 1.09, end: 1.15, v: "aa" },  // 在
    { start: 1.20, end: 1.21, v: "ih" },
    { start: 1.39, end: 1.53, v: "ih" },  // 听
    { start: 1.87, end: 1.94, v: "ih" },  // 你
    { start: 2.04, end: 2.10, v: "aa" },  // 慢
    { start: 2.24, end: 2.36, v: "aa" },  // 慢
    { start: 2.53, end: 2.57, v: "ou" },  // 说
    { start: 2.61, end: 2.70, v: "oh" },
];
export const listeningSpeech = { audioUrl: lineUrl, visemes: listeningCues };
