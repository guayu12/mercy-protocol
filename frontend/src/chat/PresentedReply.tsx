import { useEffect, useRef, type ReactNode } from "react";
import { API_BASE } from "../api";
import type { DisplayDelivery, OutputIdentity } from "./types";

export function sendDelivery(receipt: OutputIdentity & {
  stage: "displayed" | "audio_progress" | "audio_ended"; receipt_key: string; position_ms?: number;
}) {
  // Absence of an accepted callback stays unknown in the ledger.
  void fetch(`${API_BASE}/api/xiaoxun/delivery`, {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify(receipt), cache: "no-store",
  }).catch(() => undefined);
}

export function PresentedReply({delivery, children}: { delivery?: DisplayDelivery; children: ReactNode }) {
  const element = useRef<HTMLParagraphElement>(null);
  useEffect(() => {
    const node = element.current;
    if (!node || !delivery) return;
    let intersecting = false;
    let sent = false;
    const observe = () => {
      if (sent || !intersecting || document.visibilityState !== "visible" || !node.isConnected
          || !node.checkVisibility({checkOpacity: true, checkVisibilityCSS: true})) return;
      sent = true;
      const {corrections: _corrections, ...identity} = delivery;
      sendDelivery({...identity, stage:"displayed"});
    };
    const observer = new IntersectionObserver(([entry]) => {
      intersecting = entry.isIntersecting && entry.intersectionRect.height > 0;
      observe();
    });
    observer.observe(node);
    document.addEventListener("visibilitychange", observe);
    return () => {
      observer.disconnect();
      document.removeEventListener("visibilitychange", observe);
    };
  }, [delivery]);

  const earlier = delivery?.corrections;
  const completed = earlier?.find(item => item.facts.audio_ended);
  const partial = earlier?.find(item => item.facts.audio_progress);
  const previous = completed ?? partial ?? earlier?.find(item => item.facts.displayed) ?? earlier?.[0];
  return <>
    <p ref={element}>{children}</p>
    {previous && <details data-correction-of={previous.output_id}>
      <summary>此前答复的记录</summary>
      <p>当时问的是{previous.questions.map(q => q.subject + " 的草稿" + (q.question === "merge" ? "能否合并" : "怎样转为可审阅")).join("、")}。</p>
      <p>{completed ? "当时那段语音已在浏览器中播完。" : partial ? "有播放进度记录，尚未收到播完回执。" :
        previous.facts.displayed ? "当时的答复已显示，没有收到播放回执。" : "没有收到显示或播放回执。"}</p>
    </details>}
  </>;
}
