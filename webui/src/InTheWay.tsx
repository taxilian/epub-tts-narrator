// Something else is in the way of what was asked for: what it is, and the way to it (the server's 409, `Blocker`).
import { useQuery } from "@tanstack/react-query";
import { ApiError, api } from "./api";
import { Problem } from "./Problem";
import { activityHref, SHARED_BOOK, viewHref } from "./route";

export function InTheWay({ error }: { error: unknown }) {
  const library = useQuery({ queryKey: ["library"], queryFn: api.library });
  const blocker = error instanceof ApiError ? error.blocker : null;
  const slug = [SHARED_BOOK, ...library.data?.books ?? []].find((book) => book.book_id === blocker?.book)?.slug;
  if (!blocker) return <Problem error={error} />;
  return (
    <div className="banner" role="alert">
      <span>{error instanceof Error ? error.message : ""}</span>
      <a className="button" href={slug && blocker.view ? viewHref(slug, blocker.view) : activityHref(blocker.job_id, slug)}>
        Go to it
      </a>
    </div>
  );
}
