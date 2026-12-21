import { Library } from "./Library";
import { Read } from "./Read";
import { useRoute } from "./route";

export function App() {
  const route = useRoute();
  return (
    <div className="app">
      <header className="top">
        <a href="#/" className="brand">Audiobook studio</a>
      </header>
      {route.page === "book" ? <Read book={route.book} /> : <Library />}
    </div>
  );
}
