// What a command asks while it runs (who speaks, a rerun check's lettered answers, a list, a typed line, audio to
// hear), as dialogs, and what it says to the person, as notices. Every word is the command's.
import { useEffect, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { api, type JobAnswer } from "./api";
import type { Job, JobQuestion, PromptView, QuestionBlock } from "./api.gen";
import { FlowDialog, Frame, SpeakerPanel, type SpeakerShape } from "./FlowDialog";
import { words } from "./jobs";
import { useNotify } from "./notices";
import { usePlayer } from "./player";

/** Say what a job tells the person (a retry started, a take used) as it arrives. */
export function useJobNotices(job: Job | undefined): void {
  const notify = useNotify();
  const said = useRef<number | null>(null);
  const notices = job?.notices;
  useEffect(() => {
    if (!notices) return;
    const newest = notices[notices.length - 1]?.seq ?? 0;
    if (said.current !== null) {
      for (const item of notices) if (item.seq > said.current) notify(item.text, item.severity);
    }
    said.current = newest;
  }, [notices, notify]);
}

/** A job's question, asked until it is answered; put aside, a line leads back to it. */
export function JobQuestions({ job }: { job: Job }) {
  const [aside, setAside] = useState<string | null>(null);
  const client = useQueryClient();
  const notify = useNotify();
  const question = job.questions[0];
  if (!question) return null;
  if (aside === question.id) {
    return (
      <div className="banner floating">
        <span>This is waiting for your answer.</span>
        <button type="button" className="primary" onClick={() => setAside(null)}>Answer</button>
      </div>
    );
  }
  const answer = (value: JobAnswer) => {
    api.answerJob(job.job_id, question.id, value).then(
      () => void client.invalidateQueries({ queryKey: ["job", job.job_id] }),
      (error: unknown) => notify(words(error, "The answer was not taken"), "error"));
  };
  return <QuestionDialog key={question.id} question={question} onAnswer={answer} onClose={() => setAside(question.id)} />;
}

/** One of the command's questions: who speaks, a rerun check's lettered answers, a list to choose from, or a typed line. */
function QuestionDialog({ question, onAnswer, onClose }: {
  question: JobQuestion; onAnswer: (answer: JobAnswer) => void; onClose: () => void;
}) {
  if (question.kind === "speaker" && question.view && "paragraphs" in question.view && question.menu
      && question.words && question.together && question.colours) {
    const shape: SpeakerShape = {
      title: "Who speaks this passage?", help: "Closing this leaves the question waiting.", error: null,
      view: question.view, note: question.note ?? "", menu: question.menu, words: question.words,
      together: question.together, colours: question.colours,
    };
    return <SpeakerPanel shape={shape} onAnswer={onAnswer} onCancel={onClose} />;
  }
  if (question.kind === "choice" && question.ask) {
    return <FlowDialog ask={question.ask} onAnswer={(answer) => { if (typeof answer === "string") onAnswer(answer); }}
                       onCancel={onClose} />;
  }
  if (question.kind === "listen") return <Listening audio={question.audio} onAnswer={onAnswer} />;
  if (question.kind === "prompt" && question.view && "question" in question.view) {
    return <PromptDialog view={question.view} onAnswer={onAnswer} onClose={onClose} />;
  }
  if (question.choices && question.blocks) {
    return <LetterDialog question={question} onAnswer={onAnswer} onClose={onClose} />;
  }
  return null;
}

/** Audio the command plays: it plays here, never on the server, and the command goes on once it ended. */
function Listening({ audio, onAnswer }: { audio: string | null; onAnswer: (answer: JobAnswer) => void }) {
  const player = usePlayer();
  const notify = useNotify();
  const started = useRef(false);
  const [blocked, setBlocked] = useState(false);
  const play = () => {
    if (!audio) return;
    setBlocked(false);
    // Playback the browser refused (a page nobody has clicked yet) can be started here by hand.
    player.play([{ audio, label: "the command's audio" }],
                (how) => { if (how === "interrupted") setBlocked(true); else onAnswer(how === "ended" ? "finished" : "stopped"); });
  };
  useEffect(() => {
    if (started.current) return;
    started.current = true;
    if (audio) play();
    else {
      notify("This audio is outside the library, so it cannot play here", "warning");
      onAnswer("failed");
    }
  });
  if (!blocked) return null;
  return (
    <div className="banner">
      <span>The command has audio to play.</span>
      <button type="button" className="primary" onClick={play}>Play</button>
      <button type="button" onClick={() => onAnswer("stopped")}>Skip</button>
    </div>
  );
}

function Blocks({ blocks, details }: { blocks: readonly QuestionBlock[]; details: boolean }) {
  return (
    <>
      {blocks.map((block, index) => {
        if (block.style === "cards") {
          return (
            <div key={index} className="question-cards">
              {(block.cards ?? []).map((card, position) => (
                <div key={position} className="question-card"><Blocks blocks={card} details={details} /></div>
              ))}
            </div>
          );
        }
        if (block.style === "details" && !details) return null;
        return (
          <div key={index} className={`question-${block.style}`}>
            {block.parts.map(([text = "", emphasis = ""], position) => (
              <span key={position} className={emphasis ? `em-${emphasis}` : undefined}>{text}</span>
            ))}
          </div>
        );
      })}
    </>
  );
}

function LetterDialog({ question, onAnswer, onClose }: {
  question: JobQuestion; onAnswer: (answer: JobAnswer) => void; onClose: () => void;
}) {
  const [details, setDetails] = useState(false);
  const choices = question.choices ?? [];
  const blocks = question.blocks ?? [];
  const hasDetails = blocks.some((block) => block.style === "details");
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.target instanceof HTMLInputElement || event.target instanceof HTMLTextAreaElement) return;
      const key = event.key.toLowerCase();
      const choice = choices.find((item) => item.letter === key);
      if (choice) {
        event.preventDefault();
        onAnswer(choice.letter);
      } else if (key === "d" && hasDetails) {
        setDetails((shown) => !shown);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [choices, hasDetails, onAnswer]);
  return (
    <Frame title={question.title ?? ""} wide error={null}
           help={`Press a letter (or its button) to answer${hasDetails ? " · D shows or hides the details" : ""} · `
                 + "closing this leaves the question waiting"}
           onCancel={onClose}>
      <div className="question-body"><Blocks blocks={blocks} details={details} /></div>
      <div className="buttons">
        {hasDetails && <button type="button" onClick={() => setDetails((shown) => !shown)}>Details</button>}
        {question.later && <button type="button" onClick={() => onAnswer(question.later)}>{question.later_words}</button>}
        {choices.filter((choice) => choice.letter !== question.later).map((choice) => (
          <button key={choice.letter} type="button" className={choice.primary ? "primary" : undefined}
                  onClick={() => onAnswer(choice.letter)}>
            {choice.label}<kbd>{choice.letter.toUpperCase()}</kbd>
          </button>
        ))}
      </div>
    </Frame>
  );
}

function PromptDialog({ view, onAnswer, onClose }: {
  view: PromptView; onAnswer: (answer: JobAnswer) => void; onClose: () => void;
}) {
  const [text, setText] = useState("");
  return (
    <Frame title={view.question || "The command asks"} wide error={null}
           help="Closing this leaves the question waiting" onCancel={onClose}>
      {view.context && <pre className="detail">{view.context}</pre>}
      {view.choices.length > 0 ? (
        <div className="buttons">
          {view.choices.map(([letter = "", label = ""]) => (
            <button key={letter} type="button" onClick={() => onAnswer(letter)}>
              {label || letter}<kbd>{letter}</kbd>
            </button>
          ))}
        </div>
      ) : null}
      <form className="buttons" onSubmit={(event) => { event.preventDefault(); onAnswer(text); }}>
        <input className="text" autoFocus value={text} onChange={(event) => setText(event.target.value)} />
        <button type="submit" className="primary">Answer</button>
        <button type="button" onClick={() => onAnswer(null)} title="As if the input ended (Ctrl-D)">End input</button>
      </form>
    </Frame>
  );
}
