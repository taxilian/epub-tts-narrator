import { ApiError } from "./api";

export function Problem({ error }: { error: unknown }) {
  const text = error instanceof ApiError || error instanceof Error ? error.message : "Something went wrong";
  return <p className="problem" role="alert">{text}</p>;
}
