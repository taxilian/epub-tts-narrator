import { useQuery } from "@tanstack/react-query";
import { api } from "./api";
import type { LibraryBook } from "./api.gen";
import { useNotify } from "./notices";
import { Problem } from "./Problem";
import { bookHref, commandHref, jobHref } from "./route";

function chains(books: readonly LibraryBook[]): LibraryBook[][] {
  const grouped = new Map<string, LibraryBook[]>();
  for (const book of books) {
    const list = grouped.get(book.chain) ?? [];
    list.push(book);
    grouped.set(book.chain, list);
  }
  return [...grouped.values()];
}

function renderState(book: LibraryBook): string {
  if (book.render.published) return "audiobook published";
  return book.render.status ?? "not rendered";
}

export function Library() {
  const library = useQuery({ queryKey: ["library"], queryFn: api.library, refetchInterval: 10_000 });
  const jobs = useQuery({ queryKey: ["jobs"], queryFn: api.jobs });
  const notify = useNotify();
  // The cast or accent plan of a book: its open job when one runs, else a new one.
  const open = (key: string, book: string, field = "bundle") => {
    const running = jobs.data?.jobs.find((job) => job.key === key && job.books.includes(book)
                                         && ["starting", "running", "stopping"].includes(job.state));
    if (running) {
      window.location.hash = jobHref(running.job_id);
      return;
    }
    api.startJob(key, { [field]: book }).then((started) => {
      if ("job_id" in started) window.location.hash = jobHref(started.job_id);
    }, (error: unknown) => notify(error instanceof Error ? error.message : "It did not start", "error"));
  };
  if (library.isPending) return <p className="quiet">Reading the library…</p>;
  if (library.isError) return <Problem error={library.error} />;
  const { roots, books } = library.data;
  return (
    <main className="library">
      <h1>Books <a className="button" href={commandHref("analyzer:analyze")}>Add a book</a></h1>
      {roots.filter((root) => !root.exists).map((root) => (
        <p className="problem" key={root.index}>The book folder “{root.name}” does not exist.</p>
      ))}
      {books.length === 0 && <p className="quiet">No books yet in {roots.map((root) => root.name).join(", ")}.</p>}
      {chains(books).map((chain) => (
        <section className="chain" key={chain[0]?.chain}>
          {chain.length > 1 && <h2>Series: {chain[0]?.title}</h2>}
          <table>
            <thead>
              <tr><th>Book</th><th>Analysis</th><th>Chapters</th><th>Audio</th><th /></tr>
            </thead>
            <tbody>
              {chain.map((book) => (
                <tr key={book.book_id}>
                  <td>
                    <div className="title">{book.title}</div>
                    <div className="quiet">{book.authors.join(", ")} · {book.root}/{book.book_id.slice(book.book_id.indexOf(":") + 1)}</div>
                  </td>
                  <td>{book.state === "published" ? (book.ready ? "saved" : "saved, needs review")
                    : `in progress${book.stage ? ` (${book.stage})` : ""}`}</td>
                  <td>{book.chapters || ""}</td>
                  <td>
                    {renderState(book)}
                    {book.in_use.length > 0 && <div className="badge">in use: {book.in_use.join(", ")}</div>}
                  </td>
                  <td>
                    {book.state === "published" && <a className="button" href={bookHref(book.book_id)}>Open</a>}{" "}
                    {book.state === "published" && <>
                      <button type="button" title="Choose and make the voices (cast BOOK)"
                              onClick={() => open("renderer:cast", book.book_id)}>Cast</button>{" "}
                      <button type="button" title="Review the book's accent plan (accents BOOK)"
                              onClick={() => open("renderer:accents", book.book_id)}>Accents</button>{" "}
                      <button type="button" title="Listen to the book's pronunciations (pronunciations BOOK)"
                              onClick={() => open("renderer:pronunciations", book.book_id)}>Pronunciations</button>{" "}
                      <button type="button" title="The series notes in effect for this book (notes BOOK)"
                              onClick={() => open("analyzer:notes", book.book_id, "directory")}>Notes</button>{" "}
                    </>}
                    <a className="button" href={commandHref(null, book.book_id)}>Commands</a>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      ))}
    </main>
  );
}
