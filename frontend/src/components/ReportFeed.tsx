import { ArrowDown, FileText } from "lucide-react";
import type { RefObject } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import type { Report } from "../chat/types";
import {
  markdownUrlTransform,
  ReportSources,
  reportImage,
  reportLink,
  reportTextLink,
} from "../reportMarkdown.mjs";

const markdownComponents: Components = {
  a: reportLink,
  img: reportImage,
  code: ({ children, className }) =>
    className ? (
      <code className={className}>{children}</code>
    ) : (
      <code className="inline-code">{children}</code>
    ),
  pre: ({ children }) => <pre className="md-code">{children}</pre>,
  table: ({ children }) => (
    <div className="table-wrap">
      <table className="md-table">{children}</table>
    </div>
  ),
};

const sourcesOnlyMarkdownComponents: Components = {
  ...markdownComponents,
  a: reportTextLink,
  img: reportImage,
};

function formatTimeLabel(timestamp?: number) {
  if (!timestamp) return "";
  const date = new Date(timestamp < 1e12 ? timestamp * 1000 : timestamp);
  return date.toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit" });
}

export interface ReportFeedProps {
  reports: Report[];
  listRef?: RefObject<HTMLDivElement | null>;
  listId?: string;
  onScroll?: () => void;
  hasUnreadReports?: boolean;
  onScrollToLatest?: () => void;
  emptyTitle?: string;
  emptyDescription?: string;
}

export function ReportFeed({
  reports,
  listRef,
  listId,
  onScroll,
  hasUnreadReports = false,
  onScrollToLatest,
  emptyTitle = "报告会出现在这里",
  emptyDescription,
}: ReportFeedProps) {
  return (
    <div
      id={listId}
      className="report-list-scroll"
      ref={listRef}
      onScroll={onScroll}
    >
      <div className="report-inner">
        {reports.length === 0 ? (
          <div className="report-empty">
            <div className="empty-icon">
              <FileText size={22} strokeWidth={1.4} />
            </div>
            <h2>{emptyTitle}</h2>
            {emptyDescription && <p>{emptyDescription}</p>}
          </div>
        ) : (
          reports.map((report) => (
            <article
              className="report-card"
              data-report-id={report.report_id}
              key={report.report_id}
            >
              <div className="report-meta">
                <div className="report-meta-left">
                  <span className="report-id">#{report.report_id}</span>
                  <span>{formatTimeLabel(report.created_at)}</span>
                </div>
                {!report.complete && (
                  <span className="report-progress">正在整理</span>
                )}
              </div>
              {report.query && (
                <div className="report-source-q">来源问题：{report.query}</div>
              )}
              {report.title && <h2 className="report-title">{report.title}</h2>}
              {report.markdown ? (
                <div className="report-markdown">
                  <ReactMarkdown
                    remarkPlugins={[remarkGfm]}
                    components={
                      report.link_policy === "sources_only"
                        ? sourcesOnlyMarkdownComponents
                        : markdownComponents
                    }
                    urlTransform={markdownUrlTransform}
                  >
                    {report.markdown}
                  </ReactMarkdown>
                </div>
              ) : (
                <div className="report-loading">正在整理内容…</div>
              )}
              {report.link_policy === "sources_only" && (
                <ReportSources sources={report.sources} />
              )}
            </article>
          ))
        )}
      </div>
      {hasUnreadReports && onScrollToLatest && (
        <button
          className="unread-pill"
          type="button"
          onClick={onScrollToLatest}
        >
          <ArrowDown size={15} />
          有新报告到达，点击查看
        </button>
      )}
    </div>
  );
}
