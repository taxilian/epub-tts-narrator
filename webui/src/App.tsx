import { useServerEvents } from "./events";
import { Commands } from "./Commands";
import { Job, Jobs } from "./Job";
import { Library } from "./Library";
import { NoticeProvider } from "./notices";
import { PlayerProvider } from "./player";
import { Read } from "./Read";
import { useRoute } from "./route";

export function App() {
  const route = useRoute();
  useServerEvents();
  return (
    <NoticeProvider>
      <PlayerProvider>
        <div className="app">
          <header className="top">
            <a href="#/" className="brand">Audiobook studio</a>
            <nav className="top-nav">
              <a href="#/" className={route.page === "library" || route.page === "book" ? "chosen" : undefined}>Books</a>
              <a href="#/commands" className={route.page === "commands" ? "chosen" : undefined}>Commands</a>
              <a href="#/jobs" className={route.page === "jobs" || route.page === "job" ? "chosen" : undefined}>Jobs</a>
            </nav>
          </header>
          {route.page === "book" ? <Read book={route.book} />
            : route.page === "commands" ? <Commands command={route.command} book={route.book} />
              : route.page === "jobs" ? <Jobs />
                : route.page === "job" ? <Job job={route.job} />
                  : <Library />}
        </div>
      </PlayerProvider>
    </NoticeProvider>
  );
}
