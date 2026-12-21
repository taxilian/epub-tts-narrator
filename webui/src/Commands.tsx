// Every CLI command as a form, made from its own options (web/catalog.py): run it as a job, or open its page.
import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { ApiError, api, type FormFields, type FormValue } from "./api";
import type { CommandSpec, FieldSpec, LibraryBook, LibraryRoot } from "./api.gen";
import { matches } from "./FlowDialog";
import { useNotify } from "./notices";
import { Problem } from "./Problem";
import { bookHref, commandHref, jobHref } from "./route";

const GROUPS: Record<CommandSpec["cli"], string> = { analyzer: "Analysis (epub-tts-narrator)", renderer: "Audio (audiobook-render)" };
// Pages of the web interface a command opens instead of running as a job.
const PAGES: Record<string, (book: string | null) => string | null> = {
  read: (book) => (book ? bookHref(book) : null),
};

export function Commands({ command, book }: { command: string | null; book: string | null }) {
  const catalog = useQuery({ queryKey: ["catalog"], queryFn: api.catalog, staleTime: Infinity });
  const library = useQuery({ queryKey: ["library"], queryFn: api.library });
  if (catalog.isError) return <Problem error={catalog.error} />;
  if (library.isError) return <Problem error={library.error} />;
  if (!catalog.data || !library.data) return <p className="quiet">Reading the commands…</p>;
  const spec = catalog.data.commands.find((item) => item.key === command);
  return (
    <main className="commands">
      <CommandList commands={catalog.data.commands} chosen={command} book={book} />
      <section className="command-form">
        {spec ? <CommandForm key={spec.key} spec={spec} books={library.data.books} roots={library.data.roots}
                             book={book} />
          : <p className="quiet">Choose a command. Each runs exactly as on the terminal, with this server's settings.</p>}
      </section>
    </main>
  );
}

function CommandList({ commands, chosen, book }: { commands: readonly CommandSpec[]; chosen: string | null;
                                                   book: string | null }) {
  const [typed, setTyped] = useState("");
  const shown = commands.filter((spec) => matches(`${spec.command} ${spec.help}`, typed));
  return (
    <nav className="command-list">
      <input className="filter" placeholder="Type to narrow the list" value={typed} autoFocus
             onChange={(event) => setTyped(event.target.value)} />
      {(["analyzer", "renderer"] as const).map((cli) => (
        <div key={cli}>
          <h2>{GROUPS[cli]}</h2>
          <ul>
            {shown.filter((spec) => spec.cli === cli).map((spec) => (
              <li key={spec.key}>
                <a className={spec.key === chosen ? "chosen" : undefined} href={commandHref(spec.key, book)}
                   title={spec.help}>
                  {spec.command}{spec.paid && <span className="badge warn">paid</span>}
                </a>
              </li>
            ))}
          </ul>
        </div>
      ))}
    </nav>
  );
}

function fieldName(field: FieldSpec): string {
  if (field.positional) return field.metavar || field.dest.replace(/_/g, " ");
  return field.flags.find((flag) => flag.startsWith("--")) ?? field.flags[0] ?? field.dest;
}

function initialValue(field: FieldSpec, book: string | null): FormValue {
  if (book && (field.path === "book" || field.path === "book_analysis" || field.path === "book_or_epub")) {
    return field.multiple ? [book] : book;
  }
  if (field.kind === "flag") return false;
  return null;
}

/** A file waiting to be sent before the job starts. */
type Pending = Record<string, File>;

function CommandForm({ spec, books, roots, book }: { spec: CommandSpec; books: readonly LibraryBook[];
                                                     roots: readonly LibraryRoot[]; book: string | null }) {
  const [values, setValues] = useState<FormFields>(() =>
    Object.fromEntries(spec.fields.map((field) => [field.dest, initialValue(field, book)])));
  const [files, setFiles] = useState<Pending>({});
  const [error, setError] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  const notify = useNotify();
  const set = (dest: string, value: FormValue) => setValues((current) => ({ ...current, [dest]: value }));
  const required = spec.fields.filter((field) => field.required || field.positional);
  const optional = spec.fields.filter((field) => !(field.required || field.positional));
  const groups = useMemo(() => {
    const taken = new Map<number, string>();
    for (const field of spec.fields) {
      const value = values[field.dest];
      if (field.group !== null && value !== null && value !== false && value !== "" &&
          !(Array.isArray(value) && value.length === 0)) taken.set(field.group, field.dest);
    }
    return taken;
  }, [spec.fields, values]);

  const submit = async () => {
    setError(null);
    setSending(true);
    try {
      const fields: FormFields = { ...values };
      for (const [dest, file] of Object.entries(files)) fields[dest] = (await api.upload(file)).upload_id;
      const started = await api.startJob(spec.key, fields);
      if ("route" in started) {
        const href = PAGES[started.route.page]?.(started.route.book);
        if (href) window.location.hash = href;
        else notify(`${spec.command} is done on its own page in the web interface, which is not built yet; run it `
                    + "from the terminal for now.", "warning");
        return;
      }
      window.location.hash = jobHref(started.job_id);
    } catch (problem) {
      setError(problem instanceof ApiError || problem instanceof Error ? problem.message : "The job did not start");
    } finally {
      setSending(false);
    }
  };

  if (spec.paid) {
    return (
      <>
        <h1>{spec.command}</h1>
        <p>{spec.help}</p>
        <p className="problem">Runpod Pods are a paid resource; start this from the terminal.</p>
      </>
    );
  }
  const row = (field: FieldSpec) => (
    <FieldRow key={field.dest} field={field} value={values[field.dest] ?? null} books={books} roots={roots}
              file={files[field.dest] ?? null} blockedBy={field.group !== null && groups.get(field.group) !== undefined
                && groups.get(field.group) !== field.dest ? groups.get(field.group) ?? null : null}
              onChange={(value) => set(field.dest, value)}
              onFile={(file) => setFiles((current) => {
                const next = Object.fromEntries(Object.entries(current).filter(([dest]) => dest !== field.dest));
                return file ? { ...next, [field.dest]: file } : next;
              })} />
  );
  return (
    <form onSubmit={(event) => { event.preventDefault(); void submit(); }}>
      <h1>{spec.command}</h1>
      <p>{spec.help}</p>
      {required.length > 0 && <fieldset><legend>Needed</legend>{required.map(row)}</fieldset>}
      {optional.length > 0 && <fieldset><legend>Options</legend>{optional.map(row)}</fieldset>}
      {error && <div className="dialog-error" role="alert">{error}</div>}
      <div className="buttons">
        <button type="submit" className="primary" disabled={sending}>{sending ? "Starting…" : "Run"}</button>
      </div>
    </form>
  );
}

interface FieldProps {
  field: FieldSpec;
  value: FormValue;
  books: readonly LibraryBook[];
  roots: readonly LibraryRoot[];
  file: File | null;
  blockedBy: string | null;
  onChange: (value: FormValue) => void;
  onFile: (file: File | null) => void;
}

function FieldRow(props: FieldProps) {
  const { field, blockedBy } = props;
  return (
    <label className={`field${field.danger ? " danger" : ""}`}>
      <span className="field-name">{fieldName(field)}{field.required && " *"}</span>
      <span className="field-input"><FieldInput {...props} /></span>
      {field.help && <span className="quiet field-help">{field.help}</span>}
      {blockedBy && <span className="quiet field-help">Not with {blockedBy.replace(/_/g, "-")}</span>}
    </label>
  );
}

/** The library's books; a book still being analysed is offered only where analysing it again resumes it. */
function bookOptions(books: readonly LibraryBook[], pending = false) {
  return books.filter((book) => pending || book.state === "published").map((book) => (
    <option key={book.book_id} value={book.book_id}>
      {book.title} — {book.root}/{book.book_id.slice(book.book_id.indexOf(":") + 1)}{book.state === "pending" ? " (analysis in progress)" : ""}
    </option>
  ));
}

function FieldInput({ field, value, books, roots, file, blockedBy, onChange, onFile }: FieldProps) {
  const disabled = blockedBy !== null;
  const text = typeof value === "string" || typeof value === "number" ? String(value) : "";
  switch (field.kind) {
    case "flag":
      return <input type="checkbox" disabled={disabled} checked={value === true}
                    onChange={(event) => onChange(event.target.checked)} />;
    case "switch":
      return (
        <select value={value === true ? "on" : value === false ? "off" : ""} disabled={disabled}
                onChange={(event) => onChange(event.target.value === "" ? null : event.target.value === "on")}>
          <option value="">as configured</option>
          <option value="on">on</option>
          <option value="off">off</option>
        </select>
      );
    case "choice":
      return (
        <select value={text} disabled={disabled} onChange={(event) => onChange(event.target.value || null)}>
          <option value="">{field.default !== null ? `default (${String(field.default)})` : "—"}</option>
          {field.choices.map((choice) => <option key={choice} value={choice}>{choice}</option>)}
        </select>
      );
    case "integer":
    case "number":
      return <input type="number" step={field.kind === "integer" ? 1 : "any"} disabled={disabled} value={text}
                    placeholder={field.default !== null ? String(field.default) : ""}
                    onChange={(event) => onChange(event.target.value === "" ? null : event.target.value)} />;
    case "path":
      return <PathInput field={field} value={value} books={books} roots={roots} file={file} disabled={disabled}
                        onChange={onChange} onFile={onFile} />;
    default:
      if (field.multiple) {
        const lines = Array.isArray(value) ? value.join("\n") : "";
        return <textarea rows={2} disabled={disabled} value={lines} placeholder="one per line"
                         onChange={(event) => onChange(event.target.value.split("\n").filter((line) => line.trim()))} />;
      }
      return <input type="text" disabled={disabled} value={text} placeholder={field.default !== null && typeof field.default !== "object"
        ? String(field.default) : ""} onChange={(event) => onChange(event.target.value === "" ? null : event.target.value)} />;
  }
}

function PathInput({ field, value, books, roots, file, disabled, onChange, onFile }: Omit<FieldProps, "blockedBy">
  & { disabled: boolean }) {
  const kind = field.path;
  if (kind === "book" || kind === "book_analysis") {
    if (field.multiple) {
      const chosen = Array.isArray(value) ? value : [];
      return (
        <select multiple disabled={disabled} value={chosen} size={Math.min(6, Math.max(2, books.length))}
                onChange={(event) => onChange([...event.target.selectedOptions].map((option) => option.value))}>
          {bookOptions(books)}
        </select>
      );
    }
    return (
      <select disabled={disabled} value={typeof value === "string" ? value : ""}
              onChange={(event) => onChange(event.target.value || null)}>
        <option value="">—</option>
        {bookOptions(books)}
      </select>
    );
  }
  if (kind === "book_or_epub") {
    return (
      <span className="path-choice">
        <select disabled={disabled || file !== null} value={typeof value === "string" ? value : ""}
                onChange={(event) => onChange(event.target.value || null)}>
          <option value="">a saved book…</option>
          {bookOptions(books, true)}
        </select>
        <span className="quiet">or a new EPUB</span>
        <input type="file" accept=".epub" disabled={disabled}
               onChange={(event) => { onFile(event.target.files?.[0] ?? null); onChange(null); }} />
      </span>
    );
  }
  if (kind === "upload") {
    return <input type="file" disabled={disabled} onChange={(event) => onFile(event.target.files?.[0] ?? null)} />;
  }
  if (kind === "new_book") {
    const [root = "0", name = ""] = typeof value === "string" ? value.split(/:(.*)/s, 2) : [];
    const shown = roots.filter((each) => each.exists);
    return (
      <span className="path-choice">
        {shown.length > 1 && (
          <select disabled={disabled} value={root} onChange={(event) => onChange(`${event.target.value}:${name}`)}>
            {shown.map((each) => <option key={each.index} value={String(each.index)}>{each.name}</option>)}
          </select>
        )}
        <input type="text" disabled={disabled} value={name} placeholder="the new book's folder name"
               onChange={(event) => onChange(event.target.value ? `${root}:${event.target.value}` : null)} />
      </span>
    );
  }
  // An output file: kept with the job, downloaded from its page.
  return <input type="text" disabled={disabled} value={typeof value === "string" ? value : ""}
                placeholder="file name (kept with the job)"
                onChange={(event) => onChange(event.target.value || null)} />;
}
