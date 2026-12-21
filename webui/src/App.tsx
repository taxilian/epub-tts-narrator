import { useServerEvents } from "./events";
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
          </header>
          {route.page === "book" ? <Read book={route.book} /> : <Library />}
        </div>
      </PlayerProvider>
    </NoticeProvider>
  );
}
