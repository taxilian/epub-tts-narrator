// verify-attribution's findings, hosted by the job: the same decisions as the terminal's findings screen
// (finding_flows), each a flow run through the job.
import { useCallback, useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "./api";
import type { Finding } from "./api.gen";
import { FlowButtons, flowForKey, modalOpen, useFlowRunner } from "./flows";
import { isTyping } from "./player";
import { Problem } from "./Problem";

export function Findings({ surface }: { surface: string }) {
  const snapshot = useQuery({ queryKey: ["findings", surface], queryFn: () => api.jobSurface(surface) });
  const [index, setIndex] = useState(0);
  const data = snapshot.data;
  const detail = useQuery({
    queryKey: ["finding", surface, index, data?.version.counter ?? 0],
    queryFn: () => api.finding(surface, index),
    enabled: data !== undefined && data.rows.length > 0,
  });
  const advance = useCallback((flow: string) => {
    if ((flow === "accept" || flow === "leave") && data) setIndex((row) => Math.min(row + 1, data.rows.length - 1));
  }, [data]);
  const runner = useFlowRunner(surface, data?.version ?? null, {
    colour: (roleId) => detail.data?.colours[roleId],
    onResult: (flow, result) => { if (result.kind === "run" && result.ok) advance(flow); },
  });
  const { start } = runner;
  useEffect(() => {
    if (!data) return undefined;
    const onKey = (event: KeyboardEvent) => {
      if (modalOpen() || isTyping(event.target)) return;
      if (event.key === "ArrowDown" || event.key === "j") {
        event.preventDefault();
        setIndex((row) => Math.min(row + 1, data.rows.length - 1));
        return;
      }
      if (event.key === "ArrowUp" || event.key === "k") {
        event.preventDefault();
        setIndex((row) => Math.max(row - 1, 0));
        return;
      }
      const flow = flowForKey(data.flows, event);
      if (flow) {
        event.preventDefault();
        start(flow.id, { index });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [data, index, start]);

  if (snapshot.isError) return <Problem error={snapshot.error} />;
  if (!data) return <p className="quiet">Reading the findings…</p>;
  const name = (roleIds: readonly string[]) => roleIds.map((roleId) => data.names[roleId] ?? roleId).join(" & ") || "nobody";
  return (
    <section className="findings">
      <h2>{data.heading}</h2>
      <div className="findings-body">
        <ol className="finding-list">
          {data.rows.map((row) => (
            <li key={row.index}>
              <button type="button" className={`option${row.index === index ? " chosen" : ""}`}
                      onClick={() => setIndex(row.index)}>
                <span className={`mark status-${row.status}`}>{row.mark}</span> {row.text}
                <div className="quiet">{name(row.saved)}{!row.review_only && ` → ${name(row.proposed)}`}</div>
              </button>
            </li>
          ))}
        </ol>
        <div className="finding-detail">
          {detail.data && <FindingDetail finding={detail.data} name={name} />}
          <FlowButtons flows={data.flows.filter((flow) => flow.scope !== "book")}
                       onStart={(flow) => start(flow, { index })} />
          <div className="buttons">
            <FlowButtons flows={data.flows.filter((flow) => flow.scope === "book")}
                         onStart={(flow) => start(flow, { index })} />
          </div>
        </div>
      </div>
      {runner.element}
    </section>
  );
}

function FindingDetail({ finding, name }: { finding: Finding; name: (roleIds: readonly string[]) => string }) {
  const { detail, view, colours } = finding;
  return (
    <div>
      <h3>Finding {detail.number} of {detail.total} · {detail.status_words}</h3>
      <div className="speaker-context">
        {view.paragraphs.map((paragraph, position) => (
          <p key={paragraph.block_id} className={position === view.target ? "target-paragraph" : undefined}>
            {paragraph.runs.map((run, runIndex) => (
              <span key={runIndex} className={run.target ? "target-run" : undefined}
                    style={{ color: run.speakers[0] ? colours[run.speakers[0]] : undefined }}>{run.text}</span>
            ))}
          </p>
        ))}
      </div>
      <dl className="details">
        <dt>Saved</dt><dd>{name(detail.saved)}</dd>
        {!detail.review_only && <><dt>Proposed</dt><dd>{name(detail.proposed)}</dd></>}
        {detail.will_save.length > 0 && <><dt>Will save</dt><dd>{name(detail.will_save)}</dd></>}
        {detail.new && <><dt>New character</dt><dd>{detail.new.name} — {detail.new.description}</dd></>}
        {detail.direction && <><dt>Direction</dt><dd>{detail.direction}</dd></>}
        {detail.evidence.map((quote, position) => <dd key={position} className="quiet">“{quote}”</dd>)}
      </dl>
    </div>
  );
}
