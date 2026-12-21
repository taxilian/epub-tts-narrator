// Short notices at the foot of the page (a saved edit, a refusal, what went wrong), each fading after a while.
import { createContext, useCallback, useContext, useMemo, useState, type ReactNode } from "react";

export type Severity = "info" | "warning" | "error";
interface Shown { id: number; text: string; severity: Severity }
type Notify = (text: string, severity?: Severity) => void;

const NoticeContext = createContext<Notify | null>(null);

export function useNotify(): Notify {
  const notify = useContext(NoticeContext);
  if (!notify) throw new Error("useNotify outside NoticeProvider");
  return notify;
}

let counter = 0;

export function NoticeProvider({ children }: { children: ReactNode }) {
  const [shown, setShown] = useState<Shown[]>([]);
  const notify = useCallback<Notify>((text, severity = "info") => {
    if (!text) return;
    counter += 1;
    const id = counter;
    setShown((current) => [...current.slice(-3), { id, text, severity }]);
    window.setTimeout(() => setShown((current) => current.filter((row) => row.id !== id)),
                      severity === "info" ? 6000 : 12000);
  }, []);
  const value = useMemo(() => notify, [notify]);
  return (
    <NoticeContext.Provider value={value}>
      {children}
      <div className="notices" aria-live="polite">
        {shown.map((row) => (
          <div key={row.id} className={`notice ${row.severity}`}
               onClick={() => setShown((current) => current.filter((other) => other.id !== row.id))}>
            {row.text}
          </div>
        ))}
      </div>
    </NoticeContext.Provider>
  );
}
