// The library: a short way to switch to another book, or add one. Everything about a book is on its own pages.
import type { Library as LibraryData, LibraryBook } from "./api.gen";
import { lastBook, lastView } from "./remembered";
import { commandHref, SHARED_VOICES, viewHref } from "./route";

function chains(books: readonly LibraryBook[]): LibraryBook[][] {
  const grouped = new Map<string, LibraryBook[]>();
  for (const book of books) grouped.set(book.chain, [...grouped.get(book.chain) ?? [], book]);
  return [...grouped.values()];
}

function stateOf(book: LibraryBook): string {
  if (book.state === "pending") return `analysis in progress${book.stage ? ` (${book.stage})` : ""}`;
  const audio = book.render.published ? "audiobook made" : "no audiobook yet";
  return [`${book.chapters} chapter${book.chapters === 1 ? "" : "s"}`, audio, ...(book.ready ? [] : ["needs review"])].join(" · ");
}

export function Library({ library }: { library: LibraryData }) {
  const { roots, books } = library;
  const last = lastBook();
  const groups = chains(books);
  const series = groups.filter((chain) => chain.length > 1);
  const single = groups.filter((chain) => chain.length === 1).flat();
  return (
    <main className="library">
      <h1>Books <a className="button" href={commandHref("analyzer:analyze")}>Add a book</a></h1>
      <p><a href={viewHref(SHARED_VOICES, "cast")}>Shared voices</a>{" "}
        <span className="quiet">Voices any book can use: make new ones and work on those there are.</span></p>
      {roots.filter((root) => !root.exists).map((root) => (
        <p className="problem" key={root.index}>The book folder “{root.name}” does not exist.</p>
      ))}
      {books.length === 0 && <p className="quiet">No books yet in {roots.map((root) => root.name).join(", ")}.</p>}
      {[single, ...series].filter((chain) => chain.length > 0).map((chain) => (
        <section className="chain" key={chain[0]?.chain}>
          {chain !== single && <h2>Series: {chain[0]?.title}</h2>}
          {chain === single && series.length > 0 && <h2>On their own</h2>}
          <ul className="book-cards">
            {chain.map((book) => (
              <li key={book.book_id}>
                <a className={book.slug === last ? "book-card chosen" : "book-card"}
                   href={viewHref(book.slug, lastView())}>
                  <span className="title">{book.title}</span>
                  {book.authors.length > 0 && <span>{book.authors.join(", ")}</span>}
                  <span className="quiet">{stateOf(book)}</span>
                  {book.in_use.length > 0 && <span className="quiet">in use now: {book.in_use.join(", ")}</span>}
                </a>
              </li>
            ))}
          </ul>
        </section>
      ))}
    </main>
  );
}
