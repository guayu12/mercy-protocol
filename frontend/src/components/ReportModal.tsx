import { FileText, Images, Layers, X } from "lucide-react";
import { useEffect, useId, useMemo, useRef, useState } from "react";
import type { Report } from "../chat/types";
import { Stage, type MediaStageData } from "../Stage";
import { ReportFeed } from "./ReportFeed";

interface ReportModalProps {
  open: boolean;
  onClose: () => void;
  reports: Report[];
  stage: MediaStageData | null;
  stageCurrentMediaId: string | null;
  onStageCurrentChange: (mediaId: string) => void;
  onCloseStage: () => void;
}

type ModalTab = "reports" | "stage";

function formatShortTime(timestamp?: number) {
  if (!timestamp) return "";
  const date = new Date(timestamp < 1e12 ? timestamp * 1000 : timestamp);
  return date.toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit" });
}

export function ReportModal({
  open,
  onClose,
  reports,
  stage,
  stageCurrentMediaId,
  onStageCurrentChange,
  onCloseStage,
}: ReportModalProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const modalListRef = useRef<HTMLDivElement>(null);
  const closeBtnRef = useRef<HTMLButtonElement>(null);
  const onCloseRef = useRef(onClose);
  const titleId = useId();
  const [activeTab, setActiveTab] = useState<ModalTab>("reports");
  const [selectedReportId, setSelectedReportId] = useState<string | "all">("all");
  const [renderBody, setRenderBody] = useState(open);

  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);

  useEffect(() => {
    if (open) {
      setRenderBody(true);
      return;
    }
    const timer = window.setTimeout(() => setRenderBody(false), 260);
    return () => window.clearTimeout(timer);
  }, [open]);

  useEffect(() => {
    if (!stage && activeTab === "stage") setActiveTab("reports");
  }, [activeTab, stage]);

  useEffect(() => {
    if (
      selectedReportId !== "all" &&
      !reports.some((report) => report.report_id === selectedReportId)
    ) {
      setSelectedReportId("all");
    }
  }, [reports, selectedReportId]);

  useEffect(() => {
    if (modalListRef.current) {
      modalListRef.current.scrollTop = 0;
    }
  }, [selectedReportId, activeTab]);

  const orderedNavReports = useMemo(() => [...reports].reverse(), [reports]);
  const visibleReports = useMemo(() => {
    if (selectedReportId === "all") return reports;
    return reports.filter((report) => report.report_id === selectedReportId);
  }, [reports, selectedReportId]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open) {
      if (!dialog.open) {
        dialog.showModal();
        closeBtnRef.current?.focus();
      }
    } else if (dialog.open) {
      dialog.close();
    }
  }, [open]);

  // Native close synchronization + Safari/WebKit light-dismiss fallback when closedby is unsupported.
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    const handleClose = () => {
      dialog.returnValue = "";
      onCloseRef.current();
    };
    dialog.addEventListener("close", handleClose);

    if ("closedBy" in HTMLDialogElement.prototype) {
      return () => dialog.removeEventListener("close", handleClose);
    }

    const isOutside = (event: PointerEvent) => {
      const rect = dialog.getBoundingClientRect();
      return (
        event.clientX < rect.left ||
        event.clientX > rect.right ||
        event.clientY < rect.top ||
        event.clientY > rect.bottom
      );
    };
    let pressedOutside = false;
    const handlePointerDown = (event: PointerEvent) => {
      pressedOutside = isOutside(event);
    };
    const handlePointerUp = (event: PointerEvent) => {
      if (pressedOutside && isOutside(event) && dialog.open) {
        dialog.close();
      }
      pressedOutside = false;
    };

    dialog.addEventListener("pointerdown", handlePointerDown);
    dialog.addEventListener("pointerup", handlePointerUp);
    return () => {
      dialog.removeEventListener("close", handleClose);
      dialog.removeEventListener("pointerdown", handlePointerDown);
      dialog.removeEventListener("pointerup", handlePointerUp);
    };
  }, []);

  return (
    <dialog
      ref={dialogRef}
      className="report-modal"
      aria-labelledby={titleId}
      data-testid="chat-report-modal"
      {...({ closedby: "any" } as Record<string, string>)}
    >
      <div className="report-modal-shell">
        <header className="report-modal-head">
          <div className="report-modal-title-group">
            <h1 id={titleId} className="report-modal-title">
              历史报告
            </h1>
            {reports.length > 0 && (
              <span className="report-count-pill">{reports.length} 份报告</span>
            )}
            {stage && (
              <div className="report-modal-tabs" role="tablist" aria-label="查看内容">
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeTab === "reports"}
                  className={activeTab === "reports" ? "active" : ""}
                  onClick={() => setActiveTab("reports")}
                >
                  <FileText size={13} />
                  <span>报告</span>
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeTab === "stage"}
                  className={activeTab === "stage" ? "active" : ""}
                  onClick={() => setActiveTab("stage")}
                >
                  <Images size={13} />
                  <span>展示台</span>
                </button>
              </div>
            )}
          </div>
          <button
            ref={closeBtnRef}
            type="button"
            className="report-modal-close"
            aria-label="关闭历史报告"
            title="关闭"
            autoFocus
            onClick={() => dialogRef.current?.close()}
            data-testid="chat-report-modal-close"
          >
            <X size={16} />
          </button>
        </header>

        <div className="report-modal-body">
          {renderBody && (activeTab === "stage" && stage ? (
            <div className="report-modal-stage-wrap">
              <Stage
                stage={stage}
                currentMediaId={stageCurrentMediaId}
                onCurrentChange={onStageCurrentChange}
                onClose={onCloseStage}
                enlargePortalTarget={dialogRef.current}
              />
            </div>
          ) : (
            <div className={`report-modal-split ${reports.length > 0 ? "has-nav" : ""}`}>
              {reports.length > 0 && (
                <nav className="report-modal-sidebar" aria-label="历史报告目录">
                  <button
                    type="button"
                    className={`report-modal-nav-item is-all ${selectedReportId === "all" ? "active" : ""}`}
                    aria-current={selectedReportId === "all" ? "true" : undefined}
                    onClick={() => setSelectedReportId("all")}
                    data-testid="report-nav-all"
                  >
                    <span className="report-modal-nav-top">
                      <Layers size={12} aria-hidden="true" />
                      <span>全部报告</span>
                      <span className="report-modal-nav-count">{reports.length}</span>
                    </span>
                  </button>
                  {orderedNavReports.map((report) => (
                    <button
                      key={report.report_id}
                      type="button"
                      className={`report-modal-nav-item ${selectedReportId === report.report_id ? "active" : ""}`}
                      aria-current={selectedReportId === report.report_id ? "true" : undefined}
                      onClick={() => setSelectedReportId(report.report_id)}
                      data-testid={`report-nav-${report.report_id}`}
                    >
                      <span className="report-modal-nav-top">
                        <span className="report-modal-nav-id">#{report.report_id}</span>
                        <time>{formatShortTime(report.created_at)}</time>
                      </span>
                      <span className="report-modal-nav-title">
                        {report.title || report.query || "未命名报告"}
                      </span>
                      {!report.complete && (
                        <span className="report-modal-nav-status">正在整理…</span>
                      )}
                    </button>
                  ))}
                </nav>
              )}
              <div className="report-modal-reader">
                <ReportFeed
                  reports={visibleReports}
                  listRef={modalListRef}
                  emptyTitle="暂时还没有历史报告"
                  emptyDescription="对话中生成的报告都会保存在这里，随时可以在任一模式下翻阅。"
                />
              </div>
            </div>
          ))}
        </div>
      </div>
    </dialog>
  );
}
