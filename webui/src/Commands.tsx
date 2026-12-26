// Every CLI command as a form, made from its own options (web/catalog.py). In a book it is about that book: the
// form never asks which one, and a command that is one of the book's views leads there.
import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api, type FormFields, type FormValue } from "./api";
import type { CommandSpec, FieldSpec, Library, LibraryBook, LibraryRoot } from "./api.gen";
import { matches } from "./FlowDialog";
import { InTheWay } from "./InTheWay";
import { useNotify } from "./notices";
import { Problem } from "./Problem";
import { commandHref, jobHref, navigate, viewHref, type View } from "./route";

const GROUPS: Record<CommandSpec["cli"], string> = { analyzer: "Analysis (epub-tts-narrator)", renderer: "Audio (audiobook-render)" };
/** The commands that are a view of a book. */
const VIEW_OF: Readonly<Record<string, View>> = {
  "analyzer:review-ui": "read", "renderer:cast": "cast", "renderer:accents": "accents",
  "renderer:pronunciations": "pronunciations", "analyzer:notes": "notes",
};

/** The field that says which book a command is about: its first book, of those given without an option's name. */
function bookField(spec: CommandSpec): FieldSpec | undefined {
  return spec.fields.find((field) => field.positional
    && (field.path === "book" || field.path === "book_analysis" || field.path === "book_or_epub"));
}

/** Every command, about any book or none. */
export function Commands({ command, library, book }: { command: string | null; library: Library; book: LibraryBook | null }) {
  const catalog = useQuery({ queryKey: ["catalog"], queryFn: api.catalog, staleTime: Infinity });
  if (catalog.isError) return <Problem error={catalog.error} />;
  if (!catalog.data) return <p className="quiet pad">Reading the commands…</p>;
  const offered = catalog.data.commands.filter((item) => !item.paid && (book === null || bookField(item)));
  const spec = offered.find((item) => item.key === command);
  return (
    <main className={spec ? "commands with-form" : "commands"}>
      <CommandList commands={offered} chosen={command} book={book} />
      <section className="command-form">
        {spec ? <CommandForm key={spec.key} spec={spec} library={library} book={book} />
          : <p className="quiet">Choose a command. Each runs exactly as on the terminal, with this studio's settings.</p>}
      </section>
    </main>
  );
}

export function BookCommands({ command, book }: { command: string | null; book: LibraryBook }) {
  const library = useQuery({ queryKey: ["library"], queryFn: api.library });
  if (!library.data) return <p className="quiet pad">Reading the commands…</p>;
  return <Commands command={command} library={library.data} book={book} />;
}

function CommandList({ commands, chosen, book }: { commands: readonly CommandSpec[]; chosen: string | null;
                                                   book: LibraryBook | null }) {
  const [typed, setTyped] = useState("");
  const shown = commands.filter((spec) => matches(`${spec.command} ${spec.help}`, typed));
  const href = (spec: CommandSpec) => {
    const view = VIEW_OF[spec.key];
    return book && view ? viewHref(book.slug, view) : commandHref(spec.key, book?.slug);
  };
  return (
    <nav className="command-list" aria-label="Commands">
      <input className="filter" placeholder="Type to narrow the list" aria-label="Narrow the list of commands" value={typed}
             onChange={(event) => setTyped(event.target.value)} />
      {(["analyzer", "renderer"] as const).map((cli) => (
        <div key={cli}>
          <h2>{GROUPS[cli]}</h2>
          <ul>
            {shown.filter((spec) => spec.cli === cli).map((spec) => (
              <li key={spec.key}>
                <a className={spec.key === chosen ? "chosen" : undefined} href={href(spec)}>
                  {spec.command}<span className="quiet command-help">{spec.help}</span>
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

/** A file waiting to be sent before the command starts. */
type Pending = Record<string, File>;

function CommandForm({ spec, library, book }: { spec: CommandSpec; library: Library; book: LibraryBook | null }) {
  const { books, roots } = library;
  // In a book, its field is filled in and not asked for; any other book (one to copy voices from) is still a choice.
  const about = book ? bookField(spec) : undefined;
  const [values, setValues] = useState<FormFields>(() => Object.fromEntries(spec.fields.map((field): [string, FormValue] =>
    [field.dest, field === about && book ? (field.multiple ? [book.book_id] : book.book_id)
      : field.kind === "flag" ? false : null])));
  const [files, setFiles] = useState<Pending>({});
  const [error, setError] = useState<unknown>(null);
  const [sending, setSending] = useState(false);
  const notify = useNotify();
  const set = (dest: string, value: FormValue) => setValues((current) => ({ ...current, [dest]: value }));
  const asked = spec.fields.filter((field) => field !== about);
  const required = asked.filter((field) => field.required || field.positional);
  const optional = asked.filter((field) => !(field.required || field.positional));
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
        const slug = books.find((item) => item.book_id === started.route.book)?.slug;
        if (slug && started.route.page === "read") navigate(viewHref(slug, "read"));
        else notify(`${spec.command} has no page here yet; run it from the terminal for now.`, "warning");
        return;
      }
      navigate(jobHref(started, books));
    } catch (problem) {
      setError(problem);
    } finally {
      setSending(false);
    }
  };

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
      <a className="back" href={commandHref(null, book?.slug)}>All commands</a>
      <h1>{spec.command}</h1>
      <p>{spec.help}</p>
      {required.length > 0 && <fieldset><legend>Needed</legend>{required.map(row)}</fieldset>}
      {optional.length > 0 && <fieldset><legend>Options</legend>{optional.map(row)}</fieldset>}
      {error !== null && <InTheWay error={error} />}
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
